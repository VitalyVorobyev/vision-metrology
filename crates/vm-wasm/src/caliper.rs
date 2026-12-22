//! One caliper along a segment: edges, and pairs of opposite edges.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_metrology::measure::diagnostics::explain;
use vision_metrology::measure::{
    Caliper, Derivative, EdgeSelect, MeasureConfig, MeasureEdge, MeasureStrip, PolaritySelect,
    ProfileConfig,
};
use vision_metrology::{EdgePolarity, ImageView, Point2f};

use crate::{image_view, in_range, parse_config, to_json};

/// Which intensity transitions, along the scan, count as edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CaliperPolarity {
    /// Either direction.
    Any,
    /// Dark to bright.
    Rising,
    /// Bright to dark.
    Falling,
}

/// Which of the surviving edges to report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CaliperSelect {
    /// Every edge, in scan order.
    All,
    /// The first along the segment.
    First,
    /// The last along the segment.
    Last,
    /// The one with the largest amplitude.
    Strongest,
}

/// How the profile is differentiated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CaliperDerivative {
    /// Derivative of a Gaussian of `sigma`.
    DerivativeOfGaussian,
    /// Gaussian smoothing over `radius_px` pixels, then central differences.
    SmoothThenCentral { radius_px: f32 },
    /// Derivative sampled from the image itself; slower, without sub-pixel
    /// phase clustering.
    Continuous,
}

/// Configuration of the `caliper` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct CaliperConfig {
    /// Half-width averaged across the segment, pixels, `[0, 500]`; 0 reads a
    /// single line. Widen only while the edge stays perpendicular to the segment.
    #[schemars(range(min = 0.0, max = 500.0))]
    pub half_width: f32,
    /// Gaussian smoothing of the profile, pixels, `[0.1, 20]`.
    #[schemars(range(min = 0.1, max = 20.0))]
    pub sigma: f32,
    /// Smallest derivative response reported as an edge, grey levels per pixel.
    #[schemars(range(min = 0.0))]
    pub threshold: f32,
    /// Edge direction to keep. Pairs ignore it.
    pub polarity: CaliperPolarity,
    /// Edges to report. Pairs ignore it.
    pub select: CaliperSelect,
    /// Derivative operator.
    pub derivative: CaliperDerivative,
    /// Largest angle between the segment and the image gradient at an edge,
    /// degrees, `[0, 180]`; 180 disables the check.
    #[schemars(range(min = 0.0, max = 180.0))]
    pub max_obliquity_deg: f32,
}

impl Default for CaliperConfig {
    fn default() -> Self {
        let d = MeasureConfig::default();
        Self {
            // The library has no default caliper width.
            half_width: 8.0,
            sigma: d.profile.sigma,
            threshold: d.threshold,
            polarity: match d.polarity {
                PolaritySelect::Rising => CaliperPolarity::Rising,
                PolaritySelect::Falling => CaliperPolarity::Falling,
                _ => CaliperPolarity::Any,
            },
            select: match d.select {
                EdgeSelect::First => CaliperSelect::First,
                EdgeSelect::Last => CaliperSelect::Last,
                EdgeSelect::Strongest => CaliperSelect::Strongest,
                _ => CaliperSelect::All,
            },
            derivative: match d.profile.derivative {
                Derivative::SmoothThenCentral { radius_px } => {
                    CaliperDerivative::SmoothThenCentral { radius_px }
                }
                Derivative::Continuous => CaliperDerivative::Continuous,
                _ => CaliperDerivative::DerivativeOfGaussian,
            },
            max_obliquity_deg: d.max_obliquity_deg,
        }
    }
}

impl CaliperConfig {
    fn validate(&self) -> Result<(), String> {
        in_range("half_width", self.half_width, 0.0, 500.0)?;
        in_range("sigma", self.sigma, 0.1, 20.0)?;
        in_range("threshold", self.threshold, 0.0, 1.0e7)?;
        in_range("max_obliquity_deg", self.max_obliquity_deg, 0.0, 180.0)?;
        if let CaliperDerivative::SmoothThenCentral { radius_px } = self.derivative {
            in_range("derivative.radius_px", radius_px, 0.0, 100.0)?;
        }
        Ok(())
    }

    // Names every library field, so a new one fails to compile here.
    fn measure_config(&self) -> MeasureConfig {
        let d = MeasureConfig::default();
        MeasureConfig {
            threshold: self.threshold,
            polarity: match self.polarity {
                CaliperPolarity::Any => PolaritySelect::Any,
                CaliperPolarity::Rising => PolaritySelect::Rising,
                CaliperPolarity::Falling => PolaritySelect::Falling,
            },
            select: match self.select {
                CaliperSelect::All => EdgeSelect::All,
                CaliperSelect::First => EdgeSelect::First,
                CaliperSelect::Last => EdgeSelect::Last,
                CaliperSelect::Strongest => EdgeSelect::Strongest,
            },
            locate: d.locate,
            max_obliquity_deg: self.max_obliquity_deg,
            profile: ProfileConfig {
                sigma: self.sigma,
                derivative: match self.derivative {
                    CaliperDerivative::DerivativeOfGaussian => Derivative::DerivativeOfGaussian,
                    CaliperDerivative::SmoothThenCentral { radius_px } => {
                        Derivative::SmoothThenCentral { radius_px }
                    }
                    CaliperDerivative::Continuous => Derivative::Continuous,
                },
                step: d.profile.step,
                border: d.profile.border,
                off_image: d.profile.off_image,
            },
        }
    }
}

/// One subpixel edge on the segment.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EdgeDto {
    pub x: f32,
    pub y: f32,
    /// Distance from `(x0, y0)` along the segment, pixels.
    pub distance: f32,
    /// Absolute derivative response.
    pub amplitude: f32,
    /// `"rising"` (dark to bright) or `"falling"`.
    pub polarity: &'static str,
}

impl From<&MeasureEdge> for EdgeDto {
    fn from(e: &MeasureEdge) -> Self {
        Self {
            x: e.p.x,
            y: e.p.y,
            distance: e.t,
            amplitude: e.amplitude,
            polarity: match e.polarity {
                EdgePolarity::Rising => "rising",
                EdgePolarity::Falling => "falling",
            },
        }
    }
}

/// Two consecutive edges of opposite polarity: one bar or gap.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PairDto {
    pub first: EdgeDto,
    pub second: EdgeDto,
    /// Midpoint.
    pub center: [f32; 2],
    /// Distance between the edges along the segment, pixels.
    pub width: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CaliperOutput {
    /// Corners of the measured rectangle, for drawing.
    pub corners: [[f32; 2]; 4],
    /// Edges in scan order.
    pub edges: Vec<EdgeDto>,
    /// Pairs over all edges of both polarities.
    pub pairs: Vec<PairDto>,
    /// Why `edges` is empty (`"no_edge"`, `"wrong_polarity"`, ...), else `null`.
    pub rejected: Option<String>,
    /// Intensity averaged across the rectangle, one value per sample.
    pub profile: Vec<f32>,
    /// Derivative of `profile`.
    pub response: Vec<f32>,
    /// Distance between profile samples, pixels.
    pub profile_spacing: f32,
}

/// How far outside the image a segment end may lie, pixels.
const MAX_OVERHANG: f32 = 4096.0;

fn snake_case(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_uppercase() && !out.is_empty() {
            out.push('_');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// Scan from `start` to `end`.
pub fn run(
    img: ImageView<'_, u8>,
    start: [f32; 2],
    end: [f32; 2],
    cfg: &CaliperConfig,
) -> Result<CaliperOutput, String> {
    cfg.validate()?;
    let (w, h) = (img.width() as f32, img.height() as f32);
    for (name, v, size) in [
        ("x0", start[0], w),
        ("y0", start[1], h),
        ("x1", end[0], w),
        ("y1", end[1], h),
    ] {
        // The segment may overhang the image, but not by so much that the
        // profile becomes an unbounded allocation.
        in_range(name, v, -MAX_OVERHANG, size + MAX_OVERHANG)?;
    }
    let (dx, dy) = (end[0] - start[0], end[1] - start[1]);
    let length = dx.hypot(dy);
    if length < 1.0 {
        return Err(format!(
            "the segment must be at least 1 px long, got {length}"
        ));
    }
    let strip = MeasureStrip {
        start: Point2f::new(start[0], start[1]),
        end: Point2f::new(end[0], end[1]),
        half_width: cfg.half_width,
        samples: None,
        across: None,
    };
    let mut caliper = Caliper::strip(strip, cfg.measure_config());
    let trace = explain(&mut caliper, img);
    let pairs = caliper
        .measure_pairs(img)
        .iter()
        .map(|p| PairDto {
            first: (&p.first).into(),
            second: (&p.second).into(),
            center: [p.center.x, p.center.y],
            width: p.width,
        })
        .collect();

    let (nx, ny) = (-dy / length * cfg.half_width, dx / length * cfg.half_width);
    Ok(CaliperOutput {
        corners: [
            [start[0] - nx, start[1] - ny],
            [end[0] - nx, end[1] - ny],
            [end[0] + nx, end[1] + ny],
            [start[0] + nx, start[1] + ny],
        ],
        edges: trace.edges.iter().map(EdgeDto::from).collect(),
        pairs,
        rejected: trace.reject.map(|r| snake_case(&format!("{r:?}"))),
        profile: trace.profile,
        response: trace.response,
        profile_spacing: trace.spacing,
    })
}

/// [`run`] from raw pixels to JSON.
pub fn run_json(
    pixels: &[u8],
    width: u32,
    height: u32,
    start: [f32; 2],
    end: [f32; 2],
    config_json: &str,
) -> Result<String, String> {
    let img = image_view(pixels, width, height)?;
    to_json(&run(img, start, end, &parse_config(config_json)?)?)
}
