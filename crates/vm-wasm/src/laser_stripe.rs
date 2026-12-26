//! A bright laser stripe, one subpixel sample per row or column.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_metrology::laser::{
    CenterSmoothing, CoarseMethod, ColAccess, LaserExtractConfig, LaserExtractTuning,
    LaserExtractor, LaserSample, ScanAxis,
};
use vision_metrology::{Edge1DConfig, ImageView};

use crate::{image_view, in_range, parse_config, to_json};

/// The direction of each one-dimensional scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LaserAxis {
    /// One sample per row; positions are x. For a stripe running top to bottom.
    Rows,
    /// One sample per column; positions are y. For a stripe running left to right.
    Columns,
}

/// Configuration of the `laser_stripe` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct LaserStripeConfig {
    /// Scan direction.
    pub axis: LaserAxis,
    /// Lowest detection score of a valid sample, in grey levels. The score is the
    /// strength of the weaker edge, doubled, reduced by 2% per pixel between the stripe
    /// and where the last scans lead to expect it.
    pub min_score: f32,
    /// How many times as strong as the other pairs of edges on its scan a stripe must be,
    /// `[0, 1000]`; a few stronger ones do no harm. 0 accepts noise as well; 3 keeps scans
    /// without a stripe empty.
    #[schemars(range(min = 0.0, max = 1000.0))]
    pub min_lead: f32,
    /// Smallest stripe width, pixels.
    #[schemars(range(min = 0.0))]
    pub min_width: f32,
    /// Largest stripe width, pixels; at least `min_width`.
    #[schemars(range(min = 0.0))]
    pub max_width: f32,
    /// Gaussian smoothing of each scan, pixels, `[0.3, 20]`.
    #[schemars(range(min = 0.3, max = 20.0))]
    pub sigma: f32,
    /// Largest distance of the centre from where the last scans lead to expect it,
    /// pixels.
    #[schemars(range(min = 0.0))]
    pub max_jump_px: f32,
    /// Half-window of a running median over the centres, scans, `[0, 100]`;
    /// `null` reports the centres as detected.
    pub median_half_window: Option<usize>,
    /// Largest distance of the stripe from the brightest spot of its scan, pixels, for
    /// images with a lit target in view; 8 suits a stripe up to 10 px wide. `null` searches
    /// the whole scan, and takes the edges of such a target for a stripe.
    pub search_half_width: Option<usize>,
}

impl Default for LaserStripeConfig {
    fn default() -> Self {
        let d = LaserExtractConfig::default();
        Self {
            axis: match d.axis {
                ScanAxis::Rows => LaserAxis::Rows,
                ScanAxis::Cols { .. } => LaserAxis::Columns,
            },
            min_score: d.min_score,
            min_lead: d.tuning.min_lead,
            min_width: d.min_width,
            max_width: d.max_width,
            sigma: d.tuning.edge_cfg.sigma,
            max_jump_px: d.tuning.max_jump_px,
            median_half_window: match d.tuning.smoothing {
                CenterSmoothing::Median { half_window } => Some(half_window),
                _ => None,
            },
            search_half_width: match d.tuning.coarse {
                CoarseMethod::NearBrightest { search_half_width } => Some(search_half_width),
                _ => None,
            },
        }
    }
}

impl LaserStripeConfig {
    fn validate(&self) -> Result<(), String> {
        in_range("min_score", self.min_score, -1.0e9, 1.0e9)?;
        in_range("min_lead", self.min_lead, 0.0, 1.0e3)?;
        in_range("min_width", self.min_width, 0.0, 1.0e6)?;
        in_range("max_width", self.max_width, self.min_width, 1.0e6)?;
        in_range("sigma", self.sigma, 0.3, 20.0)?;
        in_range("max_jump_px", self.max_jump_px, 0.0, 1.0e6)?;
        match self.median_half_window {
            Some(n) if n > 100 => Err(format!("median_half_window must be at most 100, got {n}")),
            _ => Ok(()),
        }
    }

    // Names every library field, so a new one fails to compile here.
    fn extract_config(&self) -> LaserExtractConfig {
        let LaserExtractTuning {
            coarse,
            roi_half_width,
            max_jump_px: _,
            max_gap_scans,
            prior_weight,
            min_lead: _,
            edge_cfg,
            smoothing: _,
        } = LaserExtractTuning::default();
        LaserExtractConfig {
            axis: match self.axis {
                LaserAxis::Rows => ScanAxis::Rows,
                LaserAxis::Columns => ScanAxis::Cols {
                    access: ColAccess::Gather,
                },
            },
            min_score: self.min_score,
            min_width: self.min_width,
            max_width: self.max_width,
            tuning: LaserExtractTuning {
                coarse: self.search_half_width.map_or(coarse, |search_half_width| {
                    CoarseMethod::NearBrightest { search_half_width }
                }),
                roi_half_width,
                max_jump_px: self.max_jump_px,
                max_gap_scans,
                prior_weight,
                min_lead: self.min_lead,
                edge_cfg: Edge1DConfig {
                    sigma: self.sigma,
                    derivative: edge_cfg.derivative,
                    border: edge_cfg.border,
                    pos_thresh: edge_cfg.pos_thresh,
                    neg_thresh: edge_cfg.neg_thresh,
                    refine: edge_cfg.refine,
                },
                smoothing: self
                    .median_half_window
                    .map_or(CenterSmoothing::None, |half_window| {
                        CenterSmoothing::Median { half_window }
                    }),
            },
        }
    }
}

/// One scan. The positions are along the scan axis and `null` when not valid.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SampleDto {
    /// Row (axis `rows`) or column (axis `columns`).
    pub scan: usize,
    pub center: Option<f32>,
    /// Rising edge: left or top.
    pub left: Option<f32>,
    /// Falling edge: right or bottom.
    pub right: Option<f32>,
    pub width: Option<f32>,
    pub score: Option<f32>,
    pub valid: bool,
}

impl From<LaserSample> for SampleDto {
    fn from(s: LaserSample) -> Self {
        Self {
            scan: s.scan_i,
            center: s.stripe.map(|s| s.center),
            left: s.stripe.map(|s| s.left),
            right: s.stripe.map(|s| s.right),
            width: s.stripe.map(|s| s.width),
            score: s.stripe.map(|s| s.score),
            valid: s.stripe.is_some(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LaserStripeOutput {
    pub axis: LaserAxis,
    pub scan_count: usize,
    pub valid_count: usize,
    /// Over the valid samples; `null` when there are none.
    pub mean_width: Option<f32>,
    pub samples: Vec<SampleDto>,
}

/// Extract the stripe over the whole image.
pub fn run(img: ImageView<'_, u8>, cfg: &LaserStripeConfig) -> Result<LaserStripeOutput, String> {
    cfg.validate()?;
    let scans = match cfg.axis {
        LaserAxis::Rows => img.height(),
        LaserAxis::Columns => img.width(),
    };
    let line = LaserExtractor::new()
        .extract_line(img, 0..scans, &cfg.extract_config(), None)
        .map_err(|e| e.to_string())?;
    let samples: Vec<SampleDto> = line.samples.into_iter().map(SampleDto::from).collect();
    let widths = || samples.iter().filter_map(|s| s.width);
    let valid_count = widths().count();
    let mean_width = (valid_count > 0).then(|| widths().sum::<f32>() / valid_count as f32);
    Ok(LaserStripeOutput {
        axis: cfg.axis,
        scan_count: samples.len(),
        valid_count,
        mean_width,
        samples,
    })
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
