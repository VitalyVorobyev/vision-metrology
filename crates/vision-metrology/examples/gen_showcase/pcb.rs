//! Inputs and operators shared by the gallery, offline regressions and Criterion.
use anyhow::{Context, Result};
use vision_metrology::prelude::*;

pub fn pad_model(image: &Image<u8>) -> Result<(Rect2f, ShapeModel)> {
    // Teach ONE top castellated pad (x=363..388, y=225..256).
    let roi = Rect2f {
        x: 363.0,
        y: 225.0,
        width: 25.0,
        height: 31.0,
    };
    let model_cfg = ShapeModelConfig {
        polarity: Polarity::Match,
        tuning: ShapeModelTuning {
            num_levels: std::num::NonZeroUsize::new(3),
            ..Default::default()
        },
        ..Default::default()
    };
    let model = ShapeModelBuilder::new()
        .build(image, roi, &model_cfg)
        .context("building Pico 2 castellated pad shape model")?;

    Ok((roi, model))
}

pub fn pad_search() -> ShapeSearchConfig {
    ShapeSearchConfig {
        min_score: 0.65,
        max_matches: None,
        max_overlap: 0.25,
        min_contrast: Contrast::Raw(18.0),
        refinement: Refinement::LeastSquares,
        ..Default::default()
    }
}

pub fn trace_graph(image: &Image<u8>, edgels: &[Edgel]) -> ContourGraph {
    let cfg = ContourBuildConfig {
        min_component_size: 16,
        ..Default::default()
    };
    build_graph_from_edgels(image.width(), image.height(), edgels, &cfg)
}

pub fn trace_segments(graph: &ContourGraph) -> Vec<ContourPrimitive> {
    let cfg = ContourSegmentConfig {
        max_line_dev: 0.75,
        max_arc_dev: 0.75,
        min_segment_points: 8,
        ..Default::default()
    };
    graph
        .edges
        .iter()
        .filter(|e| e.points.len() >= cfg.min_segment_points)
        .flat_map(|edge| segment_contour_edge(edge, &cfg))
        .collect()
}

// Hole centres read from the unmarked photo. Adjacent targets are >30 px
// apart so 5 px acceptance disks cannot overlap. Angles follow image axes.
pub fn pads() -> Vec<(Point2f, f32)> {
    let mut truth = Vec::new();
    for (i, x) in [
        182, 214, 246, 278, 310, 343, 375, 407, 440, 472, 504, 536, 569, 601, 634, 666, 699, 732,
        764, 797,
    ]
    .into_iter()
    .enumerate()
    {
        truth.push((Point2f::new(x as f32, 247. - 0.53 * i as f32), 0.));
    }
    for (i, x) in [
        183, 216, 249, 281, 314, 346, 378, 411, 443, 475, 508, 541, 573, 606, 639, 671, 704, 736,
        769, 802,
    ]
    .into_iter()
    .enumerate()
    {
        truth.push((Point2f::new(x as f32, 474. - 0.48 * i as f32), 180.));
    }
    for y in [318., 350., 383.] {
        truth.push((Point2f::new(797., y), 90.));
    }
    truth
}

#[derive(Debug, Default)]
pub struct PadReport {
    pub hits: usize,
    pub missed: Vec<Point2f>,
    pub extra: usize,
    pub worst_px: f32,
    pub worst_deg: f32,
}

pub fn evaluate(matches: &[ShapeMatch], targets: &[(Point2f, f32)]) -> PadReport {
    let mut result = PadReport::default();
    for &(p, deg) in targets {
        let Some(m) = matches.iter().find(|m| (m.position - p).norm() <= 5.) else {
            result.missed.push(p);
            continue;
        };
        result.hits += 1;
        result.worst_px = result.worst_px.max((m.position - p).norm());
        let err = (m.angle().to_degrees() - deg + 180.).rem_euclid(360.) - 180.;
        assert!(err.is_finite());
        result.worst_deg = result.worst_deg.max(err.abs());
    }
    result.extra = matches.len() - result.hits;
    result
}
