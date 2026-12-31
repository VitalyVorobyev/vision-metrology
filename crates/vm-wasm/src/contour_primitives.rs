//! Edges → contour graph → line and arc primitives.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_metrology::contour::{
    ContourBuildConfig, ContourPrimitive, ContourSegmentConfig, NodeKind, UnexplainedReason,
    build_graph_from_edgels, segment_contour_edge, simplify_polyline_rdp,
};
use vision_metrology::vm_primitives::edge::{
    Edge2DConfig, Edge2DDetector, Edgel, Hysteresis, SmoothKind,
};
use vision_metrology::{ImageView, Point2f};

use crate::{image_view, in_range, parse_config, to_json};

/// Filter applied before the gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SmoothingDoc {
    /// No pre-smoothing.
    None,
    /// Separable 3-tap binomial `[1, 2, 1] / 4`.
    Binomial3,
}

/// Edge thresholds on the Scharr gradient magnitude.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum HysteresisDoc {
    /// 0.1 and 0.2 of the image's strongest response.
    Auto,
    /// Fixed thresholds: `high` seeds a chain, `low` continues it.
    Manual { low: f32, high: f32 },
}

/// Configuration of the `contour_primitives` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ContourPrimitivesConfig {
    /// Pre-smoothing of the image.
    pub smoothing: SmoothingDoc,
    /// Edge thresholds.
    pub hysteresis: HysteresisDoc,
    /// Thin the edge mask to one pixel before tracing contours.
    pub thin: bool,
    /// Drop connected edge groups with fewer points than this.
    pub min_component_size: usize,
    /// Largest distance of a point from its fitted line, pixels.
    #[schemars(range(min = 0.01))]
    pub max_line_dev: f32,
    /// Largest distance of a point from its fitted arc, pixels.
    #[schemars(range(min = 0.01))]
    pub max_arc_dev: f32,
    /// Fewest points of a primitive.
    pub min_segment_points: usize,
    /// Simplification tolerance of the drawn polylines, pixels; 0 keeps every
    /// point. Fitting always uses every point.
    #[schemars(range(min = 0.0))]
    pub polyline_tolerance: f32,
}

impl Default for ContourPrimitivesConfig {
    fn default() -> Self {
        let edge = Edge2DConfig::default();
        let build = ContourBuildConfig::default();
        let seg = ContourSegmentConfig::default();
        Self {
            smoothing: match edge.smooth_kind {
                SmoothKind::None => SmoothingDoc::None,
                _ => SmoothingDoc::Binomial3,
            },
            hysteresis: match edge.hysteresis {
                Hysteresis::Manual { low, high } => HysteresisDoc::Manual { low, high },
                _ => HysteresisDoc::Auto,
            },
            thin: build.thin,
            min_component_size: build.min_component_size,
            max_line_dev: seg.max_line_dev,
            max_arc_dev: seg.max_arc_dev,
            min_segment_points: seg.min_segment_points,
            // The library has no default; drawing only.
            polyline_tolerance: 0.35,
        }
    }
}

impl ContourPrimitivesConfig {
    fn validate(&self) -> Result<(), String> {
        in_range("max_line_dev", self.max_line_dev, 0.01, 1.0e4)?;
        in_range("max_arc_dev", self.max_arc_dev, 0.01, 1.0e4)?;
        in_range("polyline_tolerance", self.polyline_tolerance, 0.0, 1.0e4)?;
        if let HysteresisDoc::Manual { low, high } = self.hysteresis {
            in_range("hysteresis.low", low, 0.0, 1.0e7)?;
            in_range("hysteresis.high", high, low, 1.0e7)?;
        }
        Ok(())
    }

    // These three name every library field, so a new one fails to compile here.
    fn edge_config(&self) -> Edge2DConfig {
        Edge2DConfig {
            smooth_kind: match self.smoothing {
                SmoothingDoc::None => SmoothKind::None,
                SmoothingDoc::Binomial3 => SmoothKind::Binomial3,
            },
            hysteresis: match self.hysteresis {
                HysteresisDoc::Auto => Hysteresis::Auto,
                HysteresisDoc::Manual { low, high } => Hysteresis::Manual { low, high },
            },
            subpix: Edge2DConfig::default().subpix,
        }
    }

    fn build_config(&self) -> ContourBuildConfig {
        let d = ContourBuildConfig::default();
        ContourBuildConfig {
            connectivity: d.connectivity,
            min_component_size: self.min_component_size,
            record_strengths: d.record_strengths,
            record_geometry: d.record_geometry,
            thin: self.thin,
        }
    }

    fn segment_config(&self) -> ContourSegmentConfig {
        let d = ContourSegmentConfig::default();
        ContourSegmentConfig {
            max_line_dev: self.max_line_dev,
            max_arc_dev: self.max_arc_dev,
            min_segment_points: self.min_segment_points,
            max_arc_radius: d.max_arc_radius,
            min_arc_sweep_rad: d.min_arc_sweep_rad,
        }
    }
}

/// A fitted primitive. `polyline` indexes [`ContourPrimitivesOutput::polylines`].
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrimitiveDto {
    Line {
        polyline: usize,
        p0: [f32; 2],
        p1: [f32; 2],
        rms: f32,
        max_dev: f32,
    },
    /// Angles are from the +x axis towards +y (down), degrees.
    Arc {
        polyline: usize,
        cx: f32,
        cy: f32,
        radius: f32,
        start_angle_deg: f32,
        /// Signed; `±360` for a full circle.
        sweep_angle_deg: f32,
        p0: [f32; 2],
        p1: [f32; 2],
        rms: f32,
        max_dev: f32,
    },
}

/// Points of a contour edge that no line and no arc describes.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UnexplainedDto {
    /// Index in [`ContourPrimitivesOutput::polylines`].
    pub polyline: usize,
    /// `not_finite`, `too_few_points` (fewer than `min_segment_points`) or `no_fit` (over the
    /// limits).
    pub reason: &'static str,
    /// The points, not simplified.
    pub points: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContourPrimitivesOutput {
    /// Number of subpixel edge points.
    pub edgel_count: usize,
    /// One simplified polyline per contour edge.
    pub polylines: Vec<Vec<[f32; 2]>>,
    /// Points where three or more contour edges meet.
    pub junctions: Vec<[f32; 2]>,
    /// Neighbours on one polyline share their end point.
    pub primitives: Vec<PrimitiveDto>,
    /// The rest of the polylines.
    pub unexplained: Vec<UnexplainedDto>,
}

fn xy(p: Point2f) -> [f32; 2] {
    [p.x, p.y]
}

/// Run the chain, also returning the edge points it was built from.
pub fn run_with_edgels(
    img: ImageView<'_, u8>,
    cfg: &ContourPrimitivesConfig,
) -> Result<(ContourPrimitivesOutput, Vec<Edgel>), String> {
    cfg.validate()?;
    let edgels = Edge2DDetector::new()
        .detect(img, &cfg.edge_config())
        .map_err(|e| e.to_string())?;
    let graph = build_graph_from_edgels(img.width(), img.height(), &edgels, &cfg.build_config());
    let segment = cfg.segment_config();

    let mut polylines = Vec::with_capacity(graph.edges.len());
    let mut primitives = Vec::new();
    let mut unexplained = Vec::new();
    for (polyline, edge) in graph.edges.iter().enumerate() {
        let kept = if cfg.polyline_tolerance == 0.0 {
            (0..edge.points.len()).collect()
        } else {
            simplify_polyline_rdp(&edge.points, cfg.polyline_tolerance)
                .map_err(|e| e.to_string())?
        };
        polylines.push(kept.into_iter().map(|i| xy(edge.points[i])).collect());
        let found = segment_contour_edge(edge, &segment).map_err(|e| e.to_string())?;
        unexplained.extend(found.unexplained.iter().map(|u| {
            let (first, last) = u.range;
            let n = edge.points.len();
            let count = (last + n - first) % n + 1;
            let points = edge.points.iter().cycle().skip(first).take(count);
            UnexplainedDto {
                polyline,
                reason: match u.reason {
                    UnexplainedReason::NotFinite => "not_finite",
                    UnexplainedReason::TooFewPoints => "too_few_points",
                    _ => "no_fit",
                },
                points: points.map(|&p| xy(p)).collect(),
            }
        }));
        for primitive in found.primitives {
            match primitive {
                ContourPrimitive::Line(l) => primitives.push(PrimitiveDto::Line {
                    polyline,
                    p0: xy(l.start),
                    p1: xy(l.end),
                    rms: l.rms,
                    max_dev: l.max_dev,
                }),
                ContourPrimitive::Arc(a) => primitives.push(PrimitiveDto::Arc {
                    polyline,
                    cx: a.circle.center.x,
                    cy: a.circle.center.y,
                    radius: a.circle.radius,
                    start_angle_deg: a.start_angle.to_degrees(),
                    sweep_angle_deg: a.sweep_angle.to_degrees(),
                    p0: xy(a.start),
                    p1: xy(a.end),
                    rms: a.rms,
                    max_dev: a.max_dev,
                }),
                // `ContourPrimitive` is non-exhaustive.
                _ => {}
            }
        }
    }
    let output = ContourPrimitivesOutput {
        edgel_count: edgels.len(),
        polylines,
        junctions: graph
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Junction)
            .map(|n| xy(n.p))
            .collect(),
        primitives,
        unexplained,
    };
    Ok((output, edgels))
}

/// Run the chain.
pub fn run(
    img: ImageView<'_, u8>,
    cfg: &ContourPrimitivesConfig,
) -> Result<ContourPrimitivesOutput, String> {
    run_with_edgels(img, cfg).map(|(output, _)| output)
}

/// [`run`] from raw pixels to JSON.
pub fn run_json(
    pixels: &[u8],
    width: u32,
    height: u32,
    config_json: &str,
) -> Result<String, String> {
    let img = image_view(pixels, width, height)?;
    to_json(&run(img, &parse_config(config_json)?)?)
}
