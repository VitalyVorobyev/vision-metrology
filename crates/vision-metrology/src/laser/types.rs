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

/// What was found on one scan line.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LaserSample {
    /// Index of the scanned row (or column).
    pub scan_i: usize,
    /// The stripe, or `None` when there is none on this line.
    pub stripe: Option<LaserStripe>,
}

impl LaserSample {
    /// The sample of row or column `scan_i`, such as one read back from a file.
    pub fn new(scan_i: usize, stripe: Option<LaserStripe>) -> Self {
        Self { scan_i, stripe }
    }
}

/// The laser stripe on one scan line. Positions are in image pixels along the scan axis.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LaserStripe {
    /// Subpixel center of the stripe.
    pub center: f32,
    /// Stripe width in pixels (distance between opposite-polarity edge peaks).
    pub width: f32,
    /// Twice the strength of the weaker edge, in the image's intensity units.
    /// Never negative; higher is better.
    pub score: f32,
    /// Left (or top) edge position in subpixel coordinates.
    pub left: f32,
    /// Right (or bottom) edge position in subpixel coordinates.
    pub right: f32,
}

impl LaserStripe {
    /// A stripe centred on `center` between the edges `left` and `right`, in pixels along the
    /// scan axis. Its width is `right - left`.
    pub fn new(center: f32, left: f32, right: f32, score: f32) -> Self {
        Self {
            center,
            width: right - left,
            score,
            left,
            right,
        }
    }
}

/// Extracted laser line: what was found on each scan line.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LaserLine {
    /// Scan axis used during extraction.
    pub axis: ScanAxis,
    /// One entry per scanned row or column, including those without a stripe.
    pub samples: Vec<LaserSample>,
}

impl LaserLine {
    /// A line of `samples` scanned along `axis`, such as one read back from a file.
    pub fn new(axis: ScanAxis, samples: Vec<LaserSample>) -> Self {
        Self { axis, samples }
    }

    /// The stripe centres in image pixel coordinates, in the order of
    /// [`samples`](Self::samples). A sample without a stripe has no point.
    ///
    /// Each call makes a new list, so keep it if you need it more than once.
    pub fn points(&self) -> Vec<Point2f> {
        let point = |s: &LaserSample| {
            let center = s.stripe?.center;
            Some(match self.axis {
                ScanAxis::Rows => Point2f::new(center, s.scan_i as f32),
                ScanAxis::Cols { .. } => Point2f::new(s.scan_i as f32, center),
            })
        };
        self.samples.iter().filter_map(point).collect()
    }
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
/// The fields here decide **what counts as a stripe**, and [`LaserExtractTuning`] how it is
/// searched for. The common case is `LaserExtractConfig { axis, ..Default::default() }`.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserExtractConfig {
    /// Which image axis to scan along (rows or columns).
    pub axis: ScanAxis,
    /// Minimum [`LaserStripe::score`] to accept a sample as valid, in the
    /// image's intensity units. `0.0`, or less, accepts every pair of edges.
    pub min_score: f32,
    /// Minimum accepted stripe width in pixels.
    pub min_width: f32,
    /// Maximum accepted stripe width in pixels.
    pub max_width: f32,
    /// The shortest piece of stripe that counts, in scan lines. A piece is a stretch without a
    /// jump, in which it may be missing on up to
    /// [`max_gap_lines`](LaserExtractTuning::max_gap_lines) lines in a row.
    ///
    /// Shorter pieces are not reported, since noise and dirt make many. A stripe that jumps, bends
    /// sharply or flickers needs a little more, and one among many edges as strong as its own, as in
    /// strong noise, up to 4 times as many. A piece that the first or the last line of the scan cuts
    /// off needs about half, and so does every piece in a scan of fewer than `2 * min_lines` lines,
    /// which asks for half of its lines. 0 is the same as 1.
    pub min_lines: usize,
    /// Search behaviour: the knobs a working setup rarely touches.
    pub tuning: LaserExtractTuning,
}

/// Advanced knobs for [`LaserExtractConfig`]: how the stripe is searched for.
#[derive(Debug, Clone, PartialEq)]
pub struct LaserExtractTuning {
    /// The most scan lines in a row on which a piece of the stripe may be missing. After a longer
    /// gap a new piece begins, which needs [`min_lines`](LaserExtractConfig::min_lines) of its own.
    pub max_gap_lines: usize,
    /// Configuration forwarded to the 1-D DoG edge detector.
    pub edge_cfg: Edge1DConfig,
    /// Smoothing applied to the output centre positions.
    pub smoothing: CenterSmoothing,
}

impl LaserExtractConfig {
    /// # Errors
    /// [`Error::InvalidConfig`] for a setting that no stripe can be judged by.
    pub(super) fn validate(&self) -> Result<(), Error> {
        self.tuning.edge_cfg.validate()?;
        let not_negative = |v: f32| v >= 0.0;
        let checks = [
            (!self.min_score.is_nan(), "laser min_score must be a number"),
            (
                not_negative(self.min_width) && not_negative(self.max_width),
                "laser min_width and max_width must be 0 or more",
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
            min_lines: 12,
            tuning: LaserExtractTuning::default(),
        }
    }
}

impl Default for LaserExtractTuning {
    fn default() -> Self {
        Self {
            max_gap_lines: 5,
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
