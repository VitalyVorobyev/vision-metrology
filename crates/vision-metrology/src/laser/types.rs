//! Public data types and configuration for laser stripe extraction.

use vm_primitives::{BorderMode, Edge1DConfig, Point2f, SubpixRefine};

/// Which image axis to scan along when extracting a laser line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScanAxis {
    /// Scan horizontally: one detection per row.
    #[default]
    Rows,
    /// Scan vertically: one detection per column.
    Cols {
        /// Column memory access strategy.
        access: ColAccess,
    },
}

/// Memory access strategy for column-direction laser scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColAccess {
    /// Gather each column into a temporary buffer before detection.
    Gather,
    /// Use a pre-transposed image (row-major layout with axes swapped).
    Transposed,
}

/// Per-scan-line detection result for a laser stripe.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserSample {
    /// Index of the row (or column) this sample was extracted from.
    pub scan_i: usize,
    /// Subpixel center of the stripe along the scan axis.
    pub center: f32,
    /// Stripe width in pixels (distance between opposite-polarity edge peaks).
    pub width: f32,
    /// Sum of the two edge strengths, less the
    /// [`prior_weight`](LaserExtractTuning::prior_weight) penalty, in the
    /// image's intensity units. Higher is better.
    pub score: f32,
    /// Left (or top) edge position in subpixel coordinates.
    pub left: f32,
    /// Right (or bottom) edge position in subpixel coordinates.
    pub right: f32,
    /// `false` when no valid stripe was found on this scan line.
    pub valid: bool,
}

/// Extracted laser line composed of per-scan-line samples and 2-D point list.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserLine {
    /// Scan axis used during extraction.
    pub axis: ScanAxis,
    /// One entry per scanned row or column, including invalid samples.
    pub samples: Vec<LaserSample>,
    /// Valid subpixel stripe centres in image pixel coordinates.
    pub points: Vec<Point2f>,
}

/// Coarse centre-finding method applied before the precise DoG edge-pair search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CoarseMethod {
    /// Use the position of the maximum intensity pixel as the coarse centre.
    Max,
    /// Compute the intensity-weighted centroid within a local window.
    CenterOfMass {
        /// Half-width of the centroid window in pixels.
        half_width: usize,
        /// Threshold as a fraction of the local maximum; pixels below are ignored.
        threshold_frac: f32,
    },
}

/// Smoothing applied to the extracted centre positions.
///
/// Post-processing, not detection: it runs over the finished samples and can
/// only move a centre that was already found. The window is part of the
/// variant, so the strength of the filter is visible at the call site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CenterSmoothing {
    /// Report the centres exactly as detected.
    #[default]
    None,
    /// Running median over each contiguous run of valid samples.
    ///
    /// A median rejects a single-scan outlier without rounding a genuine
    /// corner, which is why it is a median and not a mean. The window is
    /// `2 · half_window + 1` samples and stays symmetric about its sample: near
    /// the ends of a run it shrinks, down to the sample itself at the first and
    /// the last. A sloping stripe therefore keeps its position up to its ends,
    /// but an outlier in the first or last sample stays. A `half_window` of 0
    /// is a no-op.
    Median {
        /// Half the window length, in scan lines.
        half_window: usize,
    },
}

/// Configuration for [`LaserExtractor`](super::LaserExtractor).
///
/// The four fields here decide **what counts as a stripe**; everything about
/// *how* the extractor hunts for it lives in [`LaserExtractTuning`], reachable
/// as `tuning` and defaulted, so the common case stays
/// `LaserExtractConfig { axis, ..Default::default() }`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserExtractConfig {
    /// Which image axis to scan along (rows or columns).
    pub axis: ScanAxis,
    /// Minimum [`LaserSample::score`] to accept a sample as valid, in the
    /// image's intensity units. At `0.0` the
    /// [`prior_weight`](LaserExtractTuning::prior_weight) penalty still
    /// rejects a weak stripe.
    pub min_score: f32,
    /// Minimum accepted stripe width in pixels.
    pub min_width: f32,
    /// Maximum accepted stripe width in pixels.
    pub max_width: f32,
    /// Search behaviour: the knobs a working setup rarely touches.
    pub tuning: LaserExtractTuning,
}

/// Advanced knobs for [`LaserExtractConfig`].
///
/// Separated because they describe the *search*, not the stripe: they trade
/// speed against robustness on a signal that is already being found, and a
/// caller who has not measured the difference should leave them alone.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserExtractTuning {
    /// Coarse centre-finding method used to seed the ROI for each scan line.
    pub coarse: CoarseMethod,
    /// Half-width, in pixels, of the window searched while the stripe is being
    /// followed: around its last centre for the bright spot, then around that
    /// spot for the edge pair, there at least as far as `max_jump_px`.
    ///
    /// A brighter reflection outside the window is ignored; one inside it can be
    /// taken for the stripe. The scan line gives no stripe when the pair in the
    /// window is weak enough to be noise and another on the line is more than
    /// twice as strong, or when another is more than 32 times as strong. When no
    /// stripe is being followed the whole scan line is searched.
    pub roi_half_width: usize,
    /// Maximum allowed position jump between adjacent scan lines (pixels).
    /// Jumps larger than this trigger a gap.
    pub max_jump_px: f32,
    /// Maximum number of consecutive invalid scan lines before the tracker resets
    /// and the whole scan line is searched again.
    pub max_gap_scans: usize,
    /// Penalty on an edge pair for lying away from the predicted centre, in
    /// units of edge strength per pixel:
    /// `score = left strength + right strength - prior_weight * distance`.
    /// `0.0` turns it off. A value that is not finite is an error.
    ///
    /// The predicted centre is the bright spot that `coarse` finds on the
    /// **current** scan line, within `roi_half_width` of the last valid centre
    /// while the stripe is being followed. It is not the previous position.
    ///
    /// Edge strength is in the image's intensity units, so the effect depends
    /// on the stripe's contrast and on the pixel type. The default 0.2 suits
    /// 8-bit values. Where the penalty exceeds the strengths the score is
    /// negative, so even `min_score = 0` rejects a weak stripe. For other
    /// ranges scale `prior_weight` and `min_score` with the intensity: about
    /// `0.2 / 255 = 0.0008` for `f32` images in 0 to 1, and
    /// `0.2 * 257 = 51` for full-range `u16`.
    pub prior_weight: f32,
    /// Configuration forwarded to the 1-D DoG edge detector.
    pub edge_cfg: Edge1DConfig,
    /// Smoothing applied to the output centre positions.
    pub smoothing: CenterSmoothing,
}

impl Default for LaserExtractConfig {
    fn default() -> Self {
        Self {
            axis: ScanAxis::Rows,
            min_score: 0.0,
            min_width: 2.0,
            max_width: 10.0,
            tuning: LaserExtractTuning::default(),
        }
    }
}

impl Default for LaserExtractTuning {
    fn default() -> Self {
        Self {
            coarse: CoarseMethod::CenterOfMass {
                half_width: 8,
                threshold_frac: 0.5,
            },
            roi_half_width: 32,
            max_jump_px: 8.0,
            max_gap_scans: 5,
            prior_weight: 0.2,
            edge_cfg: Edge1DConfig {
                sigma: 1.2,
                border: BorderMode::Clamp,
                pos_thresh: 0.0,
                neg_thresh: 0.0,
                refine: SubpixRefine::Parabolic3,
                ..Edge1DConfig::default()
            },
            smoothing: CenterSmoothing::None,
        }
    }
}
