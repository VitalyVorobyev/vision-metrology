use std::ops::Range;

use super::TranslationStatus;
use super::plane::{Plane, Row, all, any, sum};

#[derive(Clone, Copy)]
pub(super) struct Peak {
    pub shift: [i32; 2],
    pub score: f64,
    pub support: usize,
    pub margin: f64,
}

/// Reusable memory of [`search`].
#[derive(Debug, Default)]
pub(super) struct Workspace {
    scores: Vec<([i32; 2], f64, usize)>,
    /// One for each shift along x.
    sums: Vec<Sums>,
}

impl Workspace {
    /// Reserve for searches of up to `side` shifts along x and y, so that none allocates.
    pub fn prepare(&mut self, side: usize) {
        self.scores.clear();
        self.scores.reserve(side * side);
        self.sums.clear();
        self.sums.reserve(side);
    }
}

pub(super) fn search(
    a: &Plane,
    b: &Plane,
    bounds: [i32; 4],
    min_support: usize,
    scratch: &mut Workspace,
) -> Result<Peak, TranslationStatus> {
    let Workspace { scores, sums } = scratch;
    scores.clear();
    let mut best: Option<Peak> = None;
    let mut support = 0;
    for dy in bounds[2]..=bounds[3] {
        let shifts = bounds[0]..=bounds[1];
        sums.clear();
        sums.extend(shifts.clone().map(|_| Sums::default()));
        // All shifts of a row in turn, while the row is in the cache.
        for y in (-dy).max(0)..(b.h as i32 - dy).min(a.h as i32) {
            let (row_a, row_b) = (a.row(y as usize), b.row((y + dy) as usize));
            for (sums, dx) in sums.iter_mut().zip(shifts.clone()) {
                sums.add(&row_a, &row_b, dx);
            }
        }
        for (sums, dx) in sums.iter().zip(shifts) {
            let n = sums.n;
            support = support.max(n);
            if n < min_support {
                continue;
            }
            let Some(score) = sums.correlation() else {
                continue;
            };
            scores.push(([dx, dy], score, n));
            // Scan order (y, x) is the explicit tie break.
            if best.is_none_or(|p| score > p.score) {
                best = Some(Peak {
                    shift: [dx, dy],
                    score,
                    support: n,
                    margin: 0.0,
                });
            }
        }
    }
    let mut best = best.ok_or(if support < min_support {
        TranslationStatus::InsufficientSupport
    } else {
        TranslationStatus::LowTexture
    })?;
    let second = scores
        .iter()
        .filter(|(p, _, _)| {
            let dx = p[0] - best.shift[0];
            let dy = p[1] - best.shift[1];
            dx * dx + dy * dy >= 4
        })
        .map(|(_, s, _)| *s)
        .fold(-1.0, f64::max);
    best.margin = best.score - second;
    Ok(best)
}

/// Sums over the pixels that are valid in both images.
#[derive(Debug, Default)]
struct Sums {
    n: usize,
    /// Of the pixels of each image, and of their squares.
    a: [f64; 2],
    b: [f64; 2],
    products: f64,
}

impl Sums {
    /// Add a row of the previous image and the row it falls on, moved by `dx`.
    fn add(&mut self, a: &Row, b: &Row, dx: i32) {
        let start = (-dx).max(0);
        let end = (b.data.len() as i32 - dx).min(a.data.len() as i32);
        if start >= end {
            return;
        }
        let in_a = start as usize..end as usize;
        let in_b = (start + dx) as usize..(end + dx) as usize;
        let mut of_a = without_ends(a.sums, a.data, &in_a);
        let mut of_b = without_ends(b.sums, b.data, &in_b);
        let (u, v) = (&a.data[in_a.clone()], &b.data[in_b.clone()]);
        // Pixels that are not valid are 0, so the products need no test.
        self.products += sum(u, v, |u, v| f64::from(u) * f64::from(v));
        if a.whole && b.whole {
            self.n += in_a.len();
        } else {
            let valid = a.valid[in_a].chunks(BLOCK).zip(b.valid[in_b].chunks(BLOCK));
            let blocks = u.chunks(BLOCK).zip(v.chunks(BLOCK)).zip(valid);
            for ((u, v), (valid_a, valid_b)) in blocks {
                let both = valid_a.iter().zip(valid_b).map(|(a, b)| u8::from(a & b));
                self.n += usize::from(both.sum::<u8>());
                of_a = without_invalid(of_a, u, valid_a, valid_b);
                of_b = without_invalid(of_b, v, valid_b, valid_a);
            }
        }
        for (sums, row) in [(&mut self.a, of_a), (&mut self.b, of_b)] {
            sums[0] += row[0];
            sums[1] += row[1];
        }
    }

    fn correlation(&self) -> Option<f64> {
        let nf = self.n as f64;
        let ([sa, aa], [sb, bb]) = (self.a, self.b);
        let (va, vb) = (aa - sa * sa / nf, bb - sb * sb / nf);
        if self.n < 2 || va <= 1e-12 || vb <= 1e-12 {
            return None;
        }
        Some(((self.products - sa * sb / nf) / (va * vb).sqrt()).clamp(-1.0, 1.0))
    }
}

/// Pixels of a row that are looked at together. Most masks leave few blocks that have both valid
/// pixels and others. A `u8` counts one.
const BLOCK: usize = 64;

/// The sums of a `row` and of its squares, without its pixels outside of `kept`.
fn without_ends(sums: [f64; 2], row: &[f32], kept: &Range<usize>) -> [f64; 2] {
    let ends = row[..kept.start].iter().chain(&row[kept.end..]);
    ends.fold(sums, |[sum, squares], &v| {
        let v = f64::from(v);
        [sum - v, squares - v * v]
    })
}

/// The same, without the pixels that are not valid in the other image.
fn without_invalid(sums: [f64; 2], row: &[f32], valid: &[bool], other: &[bool]) -> [f64; 2] {
    // Pixels that are not valid in this image are 0.
    if all(other) || !any(valid) {
        return sums;
    }
    let left_out = |v: f32, other: bool| if other { 0.0 } else { f64::from(v) };
    let square = |v: f32, other: bool| left_out(v, other) * left_out(v, other);
    [
        sums[0] - sum(row, other, left_out),
        sums[1] - sum(row, other, square),
    ]
}
