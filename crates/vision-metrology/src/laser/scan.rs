//! The scan loop, shared by every pixel type and both axes.
//!
//! [`ScanLines`] hides how a line is read; everything decided about a line is decided in
//! [`extract_samples`], so the two axes and both column access modes give the same
//! samples. `extract_line` has checked that the scan range lies inside the image.

use std::ops::Range;

use vm_primitives::{Edge1DDetector, ImageView, Pixel};

use super::coarse::{coarse_center_in_range, roi_bounds};
use super::gather::gather_col_segment;
use super::pairing::{Window, detect_pair};
use super::postprocess::invalid_sample;
use super::rival::RivalCheck;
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

struct Tracker {
    last_valid_center: Option<f32>,
    gap_len: usize,
}

impl Tracker {
    /// The last valid centre, while the stripe is being followed.
    fn followed(&self, cfg: &LaserExtractConfig) -> Option<f32> {
        self.last_valid_center
            .filter(|_| self.gap_len <= cfg.tuning.max_gap_scans)
    }

    fn accept(&mut self, samples: &mut Vec<LaserSample>, s: LaserSample) {
        self.last_valid_center = Some(s.center);
        self.gap_len = 0;
        samples.push(s);
    }

    fn miss(&mut self, samples: &mut Vec<LaserSample>, scan_i: usize, predicted: Option<f32>) {
        samples.push(invalid_sample(scan_i, predicted));
        self.gap_len += 1;
    }
}

/// Half-width of the window searched for pairs around the predicted centre.
///
/// `roi_half_width`, or enough for a pair `max_jump_px` away where that is further.
fn search_reach(cfg: &LaserExtractConfig) -> usize {
    let (roi, jump) = (cfg.tuning.roi_half_width, cfg.tuning.max_jump_px);
    if jump > roi as f32 {
        // Saturates for an unlimited jump.
        (jump + cfg.max_width).ceil() as usize
    } else {
        roi
    }
}

/// One sample per scan line of `scan_range`.
///
/// With no stripe to follow, the whole line is searched. While one is followed, only a
/// window around the bright spot near its last centre is, so a brighter reflection
/// elsewhere does not end the track. Such a window always holds some edge pair once the
/// stripe has left it, if only one made of noise, so the pair must also stand up to the
/// rest of the line ([`RivalCheck`]).
pub(super) fn extract_samples<P: Pixel>(
    detector: &mut Edge1DDetector,
    rivals: &mut RivalCheck,
    lines: &mut impl ScanLines<P>,
    scan_range: Range<usize>,
    cfg: &LaserExtractConfig,
) -> Vec<LaserSample> {
    let n = lines.len();
    let tuning = &cfg.tuning;
    let reach = search_reach(cfg);
    rivals.set_kernel(&tuning.edge_cfg);
    let mut samples = Vec::with_capacity(scan_range.len());
    let mut tr = Tracker {
        last_valid_center: None,
        gap_len: 0,
    };

    for scan_i in scan_range {
        let followed = tr.followed(cfg);
        let (lo, hi) = followed.map_or((0, n), |last| roi_bounds(last, tuning.roi_half_width, n));
        let line = lines.segment(scan_i, lo, hi);
        let spot = coarse_center_in_range(line, &tuning.coarse, 0, line.len());
        let Some(predicted) = spot.map(|v| v + lo as f32).or(followed) else {
            tr.miss(&mut samples, scan_i, None);
            continue;
        };

        let (lo, hi) = followed.map_or((0, n), |_| roi_bounds(predicted, reach, n));
        let window = Window {
            offset: lo,
            predicted,
            tracking: followed.is_some(),
        };
        let found = detect_pair(detector, lines.segment(scan_i, lo, hi), window, cfg, scan_i)
            .filter(|(_, strength)| {
                followed.is_none()
                    || !rivals.gives_up(detector, lines, scan_i, lo..hi, *strength, cfg)
            });
        match found {
            Some((s, _)) => tr.accept(&mut samples, s),
            None => tr.miss(&mut samples, scan_i, Some(predicted)),
        }
    }

    samples
}
