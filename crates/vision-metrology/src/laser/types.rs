//! Public data types and configuration for laser stripe extraction.

use vm_primitives::{BorderMode, Edge1DConfig, Error, Point2f, SubpixRefine};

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
    /// Sum of the two edge strengths, reduced for the distance from the
    /// expected centre by [`prior_weight`](LaserExtractTuning::prior_weight),
    /// in the image's intensity units. Never negative; higher is better.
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
    /// image's intensity units. `0.0`, or less, accepts every pair of edges
    /// that [`noise_gate`](LaserExtractTuning::noise_gate) does.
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
    /// Half-width, in pixels, of the window searched for the two edges while
    /// the stripe is being followed, about the expected centre. It reaches at
    /// least as far as `max_jump_px` allows a stripe to be.
    ///
    /// It also bounds the first move after the stripe was found, when no slope
    /// is known yet: if nothing lies within `max_jump_px`, a pair anywhere in
    /// the window is taken.
    ///
    /// The scan line gives no stripe when a pair further away than
    /// `max_jump_px` is more than 32 times as strong as the one found, or more
    /// than twice as strong as one that is weak enough to be noise. When no
    /// stripe is being followed the whole scan line is searched.
    pub roi_half_width: usize,
    /// Largest distance of the stripe from its expected centre, in pixels. A
    /// pair of edges further away does not count, however strong it is; with
    /// no other the scan line gives no stripe.
    ///
    /// The expected centre is the stretch between the last valid centre and
    /// where the slope of the last few lines leads from there. A steep stripe
    /// is therefore followed when its slope changes by less than this from
    /// line to line.
    ///
    /// `f32::INFINITY` allows any jump. A negative value or a NaN is an error.
    pub max_jump_px: f32,
    /// Maximum number of consecutive invalid scan lines before the tracker resets
    /// and the whole scan line is searched again.
    pub max_gap_scans: usize,
    /// How much an edge pair loses for lying away from the expected centre, as
    /// a fraction per pixel:
    /// `score = 2 * (strength of the weaker edge) / (1 + prior_weight * distance)`.
    /// At the default 0.02 a pair 50 px away counts half. `0.0` turns it off. A
    /// value that is negative or not finite is an error.
    ///
    /// The distance is that of `max_jump_px`. With no stripe to follow it is
    /// the distance from the bright spot that `coarse` finds.
    pub prior_weight: f32,
    /// How far an edge pair must stand out from the noise of its scan line: the
    /// least sum of its two edge strengths, in standard deviations of the edge
    /// detector's response to that noise. The weaker edge must reach 85 % of
    /// half of it, and the stronger one at most 1.7 times the weaker, or the
    /// pair is a brightness step with a peak of noise beside it. Strengths count
    /// from the slope of the background.
    ///
    /// The noise is estimated on every scan line from the response outside the
    /// pair, and is at least that of rounding for integer images. So the gate
    /// needs no change for the pixel type, the contrast or the exposure. At the
    /// default 7.5 and the default `edge_cfg`, fewer than one line of 100 without
    /// a stripe gives one, and a stripe of σ 1.5 px is found on 9 lines of 10 at
    /// a contrast of 6 times the noise, on a third of them at 4 times. Lines
    /// shorter than about 40 px borrow the estimate from the lines before them,
    /// and need twice that contrast.
    ///
    /// `0.0` turns the gate off, with both conditions on the edges. A value that
    /// is negative or not finite is an error.
    pub noise_gate: f32,
    /// Configuration forwarded to the 1-D DoG edge detector.
    pub edge_cfg: Edge1DConfig,
    /// Smoothing applied to the output centre positions.
    pub smoothing: CenterSmoothing,
}

impl LaserExtractConfig {
    /// # Errors
    /// [`Error::InvalidConfig`] for a setting that no stripe can be judged by.
    pub(super) fn validate(&self) -> Result<(), Error> {
        let t = &self.tuning;
        t.edge_cfg.validate()?;
        let not_negative = |v: f32| v >= 0.0;
        let checks = [
            (!self.min_score.is_nan(), "laser min_score must be a number"),
            (
                not_negative(self.min_width) && not_negative(self.max_width),
                "laser min_width and max_width must be 0 or more",
            ),
            (
                not_negative(t.max_jump_px),
                "laser max_jump_px must be 0 or more",
            ),
            (
                not_negative(t.prior_weight) && t.prior_weight.is_finite(),
                "laser prior_weight must be finite and 0 or more",
            ),
            (
                not_negative(t.noise_gate) && t.noise_gate.is_finite(),
                "laser noise_gate must be finite and 0 or more",
            ),
        ];
        match checks.into_iter().find(|(ok, _)| !ok) {
            Some((_, why)) => Err(Error::InvalidConfig(why)),
            None => Ok(()),
        }
    }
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
            prior_weight: 0.02,
            noise_gate: 7.5,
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
