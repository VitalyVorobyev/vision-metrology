//! The scan loop, shared by every pixel type and both axes.
//!
//! [`ScanLines`] hides how a line is read; everything decided about a line is decided in
//! [`extract_samples`], so the two axes and both column access modes give the same
//! samples. `extract_line` has checked that the scan range lies inside the image.

use std::ops::Range;

use vm_primitives::{Edge1DDetector, ImageView, Pixel};

use super::coarse::{coarse_center_in_range, roi_bounds};
use super::gather::gather_col_segment;
use super::pairing::{Expected, detect_pair};
use super::postprocess::invalid_sample;
use super::rival::LineCheck;
use super::types::{LaserExtractConfig, LaserSample};

/// Random access to the scan lines of an image.
pub(super) trait ScanLines<P> {
    /// Samples per scan line.
    fn len(&self) -> usize;
    /// Samples `lo..hi` of scan line `scan_i`.
    fn segment(&mut self, scan_i: usize, lo: usize, hi: usize) -> &[P];
    /// The smallest and largest value on scan line `scan_i`; `None` when it is empty.
    fn extremes(&mut self, scan_i: usize) -> Option<(P, P)>;
}

/// Scan lines that are image rows: contiguous, so nothing is copied.
pub(super) struct Rows<'a, P>(pub &'a ImageView<'a, P>);

impl<P: Pixel> ScanLines<P> for Rows<'_, P> {
    fn len(&self) -> usize {
        self.0.width()
    }

    fn segment(&mut self, scan_i: usize, lo: usize, hi: usize) -> &[P] {
        &self.0.row(scan_i)[lo..hi]
    }

    fn extremes(&mut self, scan_i: usize) -> Option<(P, P)> {
        let row = self.0.row(scan_i);
        let first = *row.first()?;
        Some(row.iter().fold((first, first), |(lo, hi), &v| {
            (if v < lo { v } else { lo }, if v > hi { v } else { hi })
        }))
    }
}

/// The reusable buffers of a column scan.
#[derive(Debug, Clone, Default)]
pub(super) struct ColumnScratch<P> {
    segment: Vec<P>,
    lo: Vec<P>,
    hi: Vec<P>,
}

/// Scan lines that are image columns, gathered into a buffer segment by segment.
pub(super) struct Columns<'a, P> {
    img: &'a ImageView<'a, P>,
    first: usize,
    scratch: &'a mut ColumnScratch<P>,
}

impl<'a, P: Pixel> Columns<'a, P> {
    /// Prepare columns `range` of `img`.
    ///
    /// The extremes of all the columns come from one sweep in memory order, which reads the
    /// image much faster than column by column.
    pub(super) fn new(
        img: &'a ImageView<'a, P>,
        range: &Range<usize>,
        scratch: &'a mut ColumnScratch<P>,
    ) -> Self {
        scratch.lo.clear();
        scratch.hi.clear();
        if img.height() > 0 && !range.is_empty() {
            let first = &img.row(0)[range.clone()];
            scratch.lo.extend_from_slice(first);
            scratch.hi.extend_from_slice(first);
            for y in 1..img.height() {
                let row = &img.row(y)[range.clone()];
                for ((lo, hi), &v) in scratch.lo.iter_mut().zip(&mut scratch.hi).zip(row) {
                    *lo = if v < *lo { v } else { *lo };
                    *hi = if v > *hi { v } else { *hi };
                }
            }
        }
        Self {
            img,
            first: range.start,
            scratch,
        }
    }
}

impl<P: Pixel> ScanLines<P> for Columns<'_, P> {
    fn len(&self) -> usize {
        self.img.height()
    }

    fn segment(&mut self, scan_i: usize, lo: usize, hi: usize) -> &[P] {
        gather_col_segment(self.img, scan_i, lo, hi, &mut self.scratch.segment)
    }

    fn extremes(&mut self, scan_i: usize) -> Option<(P, P)> {
        let i = scan_i - self.first;
        Some((*self.scratch.lo.get(i)?, *self.scratch.hi.get(i)?))
    }
}

/// Steps between valid centres that the slope is taken from.
const SLOPE_STEPS: usize = 7;

/// The stripe being followed.
struct Tracker {
    /// Scan line and centre of the last valid sample.
    last: Option<(usize, f32)>,
    /// Moves of the centre per scan line since the stripe was found, the newest last.
    steps: [f32; SLOPE_STEPS],
    known: usize,
}

impl Tracker {
    /// Where the stripe is expected on line `scan_i`: from its last centre to where its
    /// slope leads. `None` when no stripe is being followed.
    fn expected(&self, scan_i: usize, cfg: &LaserExtractConfig) -> Option<Expected> {
        let (last_i, last) = self.last?;
        let lines = scan_i - last_i;
        // `lines - 1` have given no stripe since.
        if lines > cfg.tuning.max_gap_scans.saturating_add(1) {
            return None;
        }
        let ahead = last + self.slope() * lines as f32;
        Some(Expected {
            lo: last.min(ahead),
            hi: last.max(ahead),
            reach: cfg.tuning.max_jump_px,
        })
    }

    /// The median move per line, which one step or outlier does not change; 0 when unknown.
    fn slope(&self) -> f32 {
        let mut steps = self.steps;
        let steps = &mut steps[SLOPE_STEPS - self.known..];
        steps.sort_unstable_by(f32::total_cmp);
        steps.get(self.known / 2).copied().unwrap_or(0.0)
    }

    fn accept(&mut self, scan_i: usize, center: f32, followed: bool) {
        match self.last {
            Some((last_i, last)) if followed => {
                self.steps.rotate_left(1);
                self.steps[SLOPE_STEPS - 1] = (center - last) / (scan_i - last_i) as f32;
                self.known = SLOPE_STEPS.min(self.known + 1);
            }
            _ => self.known = 0,
        }
        self.last = Some((scan_i, center));
    }
}

/// The part of a line of `n` samples searched for the edges of a pair that `expected` allows:
/// `roi_half_width` about it, or enough for a pair `max_jump_px` away where that is further.
fn window(expected: Expected, cfg: &LaserExtractConfig, n: usize) -> Range<usize> {
    let (roi, jump) = (cfg.tuning.roi_half_width, cfg.tuning.max_jump_px);
    let half = if jump > roi as f32 {
        // Saturates for an unlimited jump.
        (jump + cfg.max_width).ceil() as usize
    } else {
        roi
    };
    roi_bounds(expected.lo, half, n).0..roi_bounds(expected.hi, half, n).1
}

/// One sample per scan line of `scan_range`.
///
/// With no stripe to follow, the whole line is searched. While one is followed, only a
/// window about its expected centre is, and only pairs within `max_jump_px` of that count,
/// so a brighter reflection does not take its place. Either way the pair must stand up to
/// the rest of the line ([`LineCheck`]).
pub(super) fn extract_samples<P: Pixel>(
    detector: &mut Edge1DDetector,
    check: &mut LineCheck,
    lines: &mut impl ScanLines<P>,
    scan_range: Range<usize>,
    cfg: &LaserExtractConfig,
) -> Vec<LaserSample> {
    let n = lines.len();
    check.set_kernel(&cfg.tuning.edge_cfg);
    let mut samples = Vec::with_capacity(scan_range.len());
    let mut tr = Tracker {
        last: None,
        steps: [0.0; SLOPE_STEPS],
        known: 0,
    };

    for scan_i in scan_range {
        let followed = tr.expected(scan_i, cfg);
        let (found, around) = if let Some(expected) = followed {
            let mut follow = |expected| {
                let Range { start, end } = window(expected, cfg, n);
                let segment = lines.segment(scan_i, start, end);
                detect_pair(detector, segment, start, expected, cfg)
                    .filter(|p| check.keeps(detector, lines, (scan_i, start), p, expected, cfg))
            };
            let near = follow(expected);
            // No slope yet: a steep stripe may be further away.
            let reach = cfg.tuning.roi_half_width as f32;
            let found = if near.is_none() && tr.known == 0 && reach > expected.reach {
                follow(Expected { reach, ..expected })
            } else {
                near
            };
            (found, Some(0.5 * (expected.lo + expected.hi)))
        } else {
            let line = lines.segment(scan_i, 0, n);
            let spot = coarse_center_in_range(line, &cfg.tuning.coarse, 0, n);
            let found = spot.and_then(|at| {
                let anywhere = Expected {
                    lo: at,
                    hi: at,
                    reach: f32::INFINITY,
                };
                detect_pair(detector, line, 0, anywhere, cfg)
                    .filter(|p| check.stands_out::<P>(detector, line, p, cfg))
            });
            (found, spot)
        };
        match found {
            Some(pair) => {
                tr.accept(scan_i, pair.center, followed.is_some());
                samples.push(pair.sample(scan_i));
            }
            None => samples.push(invalid_sample(scan_i, around)),
        }
    }

    samples
}
