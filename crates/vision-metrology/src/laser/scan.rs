//! The scan loop, shared by every pixel type and both axes.
//!
//! [`ScanLines`] hides how a line is read, so the two axes and both column access modes give the
//! same samples. `extract_line` has checked that the scan range lies inside the image.

use std::ops::Range;

use vm_primitives::{Edge1DDetector, ImageView, Pixel};

use super::candidates::candidates;
use super::pairing::Pair;
use super::path::Path;
use super::types::{LaserExtractConfig, LaserSample};

/// The scan lines of an image, read one after another.
pub(super) trait ScanLines<P> {
    /// Scan line `scan_i`.
    fn line(&mut self, scan_i: usize) -> &[P];
}

/// Scan lines that are image rows: contiguous, so nothing is copied.
pub(super) struct Rows<'a, P>(pub &'a ImageView<'a, P>);

impl<P: Pixel> ScanLines<P> for Rows<'_, P> {
    fn line(&mut self, scan_i: usize) -> &[P] {
        self.0.row(scan_i)
    }
}

/// Columns that are copied together. The image is read in rows of as many pixels, which is much
/// faster than column by column.
const BLOCK: usize = 32;

/// Scan lines that are image columns, copied block by block.
pub(super) struct Columns<'a, P> {
    img: &'a ImageView<'a, P>,
    end: usize,
    /// The columns in `block`, one after another.
    held: Range<usize>,
    block: &'a mut Vec<P>,
}

impl<'a, P: Pixel> Columns<'a, P> {
    /// Columns up to `end` of `img`, with `block` as the buffer.
    pub(super) fn new(img: &'a ImageView<'a, P>, end: usize, block: &'a mut Vec<P>) -> Self {
        Self {
            img,
            end,
            held: 0..0,
            block,
        }
    }
}

impl<P: Pixel> ScanLines<P> for Columns<'_, P> {
    fn line(&mut self, scan_i: usize) -> &[P] {
        let len = self.img.height();
        if !self.held.contains(&scan_i) {
            self.held = scan_i..self.end.min(scan_i + BLOCK);
            self.block.resize(self.held.len() * len, P::ZERO);
            for y in 0..len {
                let row = &self.img.row(y)[self.held.clone()];
                for (column, &v) in self.block.chunks_exact_mut(len).zip(row) {
                    column[y] = v;
                }
            }
        }
        let first = (scan_i - self.held.start) * len;
        &self.block[first..first + len]
    }
}

/// The reusable buffers of a scan besides the pixels.
#[derive(Debug, Clone, Default)]
pub(super) struct Scratch {
    detector: Edge1DDetector,
    candidates: Vec<Pair>,
    path: Path,
}

/// One sample per scan line of `scan_range`, chosen over all of them together ([`Path`]).
pub(super) fn extract_samples<P: Pixel>(
    scratch: &mut Scratch,
    lines: &mut impl ScanLines<P>,
    scan_range: Range<usize>,
    cfg: &LaserExtractConfig,
) -> Vec<LaserSample> {
    let Scratch {
        detector,
        candidates: found,
        path,
    } = scratch;
    // Half of a short scan is enough, or it could never hold a stripe.
    let min_lines = cfg.min_lines.min(scan_range.len().div_ceil(2));
    path.reset(min_lines, cfg.tuning.max_gap_lines);
    for scan_i in scan_range.clone() {
        let peaks = detector.detect_validated(lines.line(scan_i), &cfg.tuning.edge_cfg);
        candidates(peaks, cfg, found);
        path.push(found, peaks);
    }
    let first = scan_range.start;
    let empty = |scan_i| LaserSample::new(scan_i, None);
    let mut samples: Vec<LaserSample> = scan_range.map(empty).collect();
    path.trace(|line, pair| samples[line] = LaserSample::new(first + line, Some(pair.stripe())));
    samples
}
