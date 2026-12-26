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
    /// Twice the strength of the weaker edge, reduced for the distance from
    /// the expected centre by [`prior_weight`](LaserExtractTuning::prior_weight),
    /// in the image's intensity units. Never negative; higher is better.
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

/// How the centre of the brightest spot is found, and whether the stripe must lie near it.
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
    /// Only a pair of edges near the brightest spot counts, for images with a lit
    /// target or part in view, whose edges look like a stripe.
    ///
    /// With no stripe to follow, it is the brightest spot of the whole scan line. While a
    /// stripe is followed, it is that of the window about the expected centre
    /// ([`roi_half_width`](LaserExtractTuning::roi_half_width)). The spot is that of
    /// `CenterOfMass` with a `half_width` of 8 and a `threshold_frac` of 0.5.
    ///
    /// Lines on which something else is brighter than the stripe can give no stripe. The other
    /// methods search the whole line, and take the edges of a visible target for a stripe.
    NearBrightest {
        /// Largest distance of the centre of the stripe from the spot, in pixels. 8 suits a
        /// stripe up to 10 px wide. A wider one that saturates needs half of its width.
        search_half_width: usize,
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
    /// Minimum [`LaserStripe::score`] to accept a sample as valid, in the
    /// image's intensity units. `0.0`, or less, accepts every pair of edges
    /// that [`min_lead`](LaserExtractTuning::min_lead) does.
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
    /// How the brightest spot is found. It decides where faint edges leave the place of the
    /// stripe open, and with [`CoarseMethod::NearBrightest`] also where a stripe may be.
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
    /// than twice as strong as one that does not have a `min_lead` of 3 or more.
    /// When no stripe is being followed the whole scan line is searched, or with
    /// [`CoarseMethod::NearBrightest`] the part near its brightest spot.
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
    /// and the stripe is searched for afresh.
    pub max_gap_scans: usize,
    /// How much an edge pair loses for lying away from the expected centre, as
    /// a fraction per pixel:
    /// `score = 2 * (strength of the weaker edge) / (1 + prior_weight * distance)`.
    /// At the default 0.02 a pair 50 px away counts half. `0.0` turns it off. A
    /// value that is negative or not finite is an error.
    ///
    /// The distance is that of `max_jump_px`. With no stripe to follow, the
    /// strongest pair counts, wherever it is. While a stripe is followed but no
    /// pair has a `min_lead` of 3 or more, it is the distance from the bright spot
    /// near the expected centre that `coarse` finds, and counts 8 times.
    pub prior_weight: f32,
    /// How many times as strong as the other pairs of edges on its scan line a
    /// stripe must be. `0.0`, the default, asks nothing: on a line without a
    /// stripe the best pair of noise then usually counts as one. Set 3 to keep
    /// such lines empty where the noise is even and not much finer than the pixel values.
    ///
    /// The strength of a pair is that of its weaker edge. Noise makes many pairs
    /// of nearly the same strength, so a pair does not count when too many others,
    /// side by side, are stronger than `1 / min_lead` of it: 3 within 32 px (2 where the
    /// line ends nearer than that), or 12 on a line of 640 px, 10 on 512, 5 on 200, 2
    /// under 64 and 1 under 32. Fewer do no harm, however bright they are. Reflections
    /// or grooves that reach these numbers hide the stripe. While a stripe is followed, 0.6 of the lead is enough within `max_jump_px` of the expected
    /// centre. In a fresh search it is enough over the whole line for a pair with
    /// twice the lead within 32 px.
    ///
    /// Pairs of one line are compared, so one value suits every pixel type,
    /// contrast and exposure. A higher value gives fewer false lines and loses
    /// fainter stripes. A value that is negative or not finite is an error.
    pub min_lead: f32,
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
                not_negative(t.min_lead) && t.min_lead.is_finite(),
                "laser min_lead must be finite and 0 or more",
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
            min_lead: 0.0,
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
