//! The region an offset sweeps, as convex pieces, and where a straight span runs inside it.
//!
//! `offset.rs` asks one question of every span of an offset: which part of it lies strictly
//! inside the region swept by the rest of the curve? That region is a union of convex
//! pieces: one stadium per source segment (the points nearer to it than `|d|`) and, with
//! miter joins, one kite per mitred corner. A convex piece meets a straight span in a
//! single interval, so the answer is a union of intervals. A uniform grid over the pieces'
//! boxes keeps the work near linear on a curve: each span meets only the pieces near it.

use crate::curve::stations::{V2, cross, dot, perp, sub};

/// A convex piece of the swept region.
pub(super) enum Piece {
    /// The points nearer than `r` to the segment `a`–`b`.
    Stadium { a: V2, b: V2, r: f64 },
    /// A convex quadrilateral, entered only deeper than `margin` past every edge: the
    /// corner a miter adds beyond its vertex's disc.
    Kite { q: [V2; 4], margin: f64 },
}

/// `t ∈ (lo, hi)` where `lo < f0 + t·f1 < hi`, inside `[from, to]`.
fn clip(from: f64, to: f64, f0: f64, f1: f64, lo: f64, hi: f64) -> Option<(f64, f64)> {
    let (a, b) = if f1 == 0.0 {
        if f0 > lo && f0 < hi {
            (from, to)
        } else {
            return None;
        }
    } else {
        let (t0, t1) = ((lo - f0) / f1, (hi - f0) / f1);
        (from.max(t0.min(t1)), to.min(t0.max(t1)))
    };
    (a < b).then_some((a, b))
}

/// `t ∈ [0, 1]` where `p + t·dir` is nearer than `r` to `c`.
fn disc(p: V2, dir: V2, c: V2, r: f64) -> Option<(f64, f64)> {
    let pc = sub(p, c);
    let a = dot(dir, dir);
    let c2 = dot(pc, pc) - r * r;
    if a == 0.0 {
        return (c2 < 0.0).then_some((0.0, 1.0));
    }
    let b = dot(pc, dir);
    let disc = b * b - a * c2;
    if disc <= 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let (t0, t1) = ((-b - root) / a, (-b + root) / a);
    let (t0, t1) = (t0.max(0.0), t1.min(1.0));
    (t0 < t1).then_some((t0, t1))
}

fn hull(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (a, b) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (a, None) => a,
        (None, b) => b,
    }
}

impl Piece {
    /// `[min x, min y, max x, max y]`.
    fn bbox(&self) -> [f64; 4] {
        match self {
            Piece::Stadium { a, b, r } => [
                a[0].min(b[0]) - r,
                a[1].min(b[1]) - r,
                a[0].max(b[0]) + r,
                a[1].max(b[1]) + r,
            ],
            Piece::Kite { q, .. } => q.iter().fold(
                [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
                |[x0, y0, x1, y1], p| [x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1])],
            ),
        }
    }

    /// The open interval of `t ∈ [0, 1]` where `p + t·dir` is strictly inside the piece,
    /// deeper than `slack`. The piece is convex, so this is one interval or none.
    pub(super) fn inside(&self, p: V2, dir: V2, slack: f64) -> Option<(f64, f64)> {
        match *self {
            Piece::Stadium { a, b, r } => {
                let r = r - slack;
                if r <= 0.0 {
                    return None;
                }
                let ab = sub(b, a);
                let len = ab[0].hypot(ab[1]);
                // The two end discs and the band between them overlap, so the hull of their
                // intervals is their union.
                let mut span = hull(disc(p, dir, a, r), disc(p, dir, b, r));
                if len > 0.0 {
                    let u = [ab[0] / len, ab[1] / len];
                    let w = perp(u);
                    let pa = sub(p, a);
                    let band = clip(0.0, 1.0, dot(pa, u), dot(dir, u), 0.0, len)
                        .and_then(|(t0, t1)| clip(t0, t1, dot(pa, w), dot(dir, w), -r, r));
                    span = hull(span, band);
                }
                span
            }
            Piece::Kite { q, margin } => {
                let margin = margin + slack;
                let mut twice = 0.0;
                for k in 0..4 {
                    twice += cross(q[k], q[(k + 1) % 4]);
                }
                if twice == 0.0 {
                    return None;
                }
                let sign = twice.signum();
                let mut span = Some((0.0, 1.0));
                for k in 0..4 {
                    let e = sub(q[(k + 1) % 4], q[k]);
                    let norm = e[0].hypot(e[1]);
                    if norm == 0.0 {
                        continue;
                    }
                    let (g0, g1) = (sign * cross(e, sub(p, q[k])), sign * cross(e, dir));
                    span = span.and_then(|(t0, t1)| clip(t0, t1, g0, g1, margin * norm, f64::MAX));
                }
                span
            }
        }
    }
}

/// The pieces, bucketed on a uniform grid by their boxes.
pub(super) struct Swept {
    pieces: Vec<Piece>,
    boxes: Vec<[f64; 4]>,
    origin: V2,
    cell: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
    /// The last query that visited each piece, so a piece in several cells is seen once.
    seen: Vec<u32>,
    query: u32,
}

impl Swept {
    pub(super) fn new(pieces: Vec<Piece>) -> Self {
        let boxes: Vec<[f64; 4]> = pieces.iter().map(Piece::bbox).collect();
        let all = boxes.iter().fold(
            [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
            |[x0, y0, x1, y1], b| [x0.min(b[0]), y0.min(b[1]), x1.max(b[2]), y1.max(b[3])],
        );
        let n = boxes.len().max(1) as f64;
        let (w, h) = ((all[2] - all[0]).max(0.0), (all[3] - all[1]).max(0.0));
        let mean = boxes
            .iter()
            .map(|b| (b[2] - b[0]).max(b[3] - b[1]))
            .sum::<f64>()
            / n;
        // Cells a quarter of a typical piece, about two a piece at least, and at most 2048
        // along an axis. A query visits the pieces of every cell its box covers.
        let cell = (0.25 * mean)
            .max((w * h / (2.0 * n)).sqrt())
            .max(w.max(h) / 2048.0);
        let cell = if cell.is_finite() && cell > 0.0 {
            cell
        } else {
            1.0
        };
        let origin = if boxes.is_empty() {
            [0.0, 0.0]
        } else {
            [all[0], all[1]]
        };
        let nx = (w / cell) as usize + 1;
        let ny = (h / cell) as usize + 1;
        let mut grid = Self {
            seen: vec![u32::MAX; pieces.len()],
            pieces,
            origin,
            cell,
            nx,
            ny,
            cells: vec![Vec::new(); nx * ny],
            query: 0,
            boxes: Vec::new(),
        };
        for (id, b) in boxes.iter().enumerate() {
            let ([x0, y0], [x1, y1]) = grid.range(*b);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    grid.cells[y * nx + x].push(id as u32);
                }
            }
        }
        grid.boxes = boxes;
        grid
    }

    /// The cells a box covers, clamped to the grid.
    fn range(&self, b: [f64; 4]) -> ([usize; 2], [usize; 2]) {
        let at = |v: f64, o: f64, n: usize| (((v - o) / self.cell).max(0.0) as usize).min(n - 1);
        (
            [
                at(b[0], self.origin[0], self.nx),
                at(b[1], self.origin[1], self.ny),
            ],
            [
                at(b[2], self.origin[0], self.nx),
                at(b[3], self.origin[1], self.ny),
            ],
        )
    }

    /// Call `f(id, piece)` once for every piece whose box meets the box of `p`–`q`.
    pub(super) fn near(&mut self, p: V2, q: V2, mut f: impl FnMut(usize, &Piece)) {
        if self.pieces.is_empty() {
            return;
        }
        self.query = self.query.wrapping_add(1);
        if self.query == u32::MAX {
            self.seen.fill(u32::MAX);
            self.query = 0;
        }
        let b = [
            p[0].min(q[0]),
            p[1].min(q[1]),
            p[0].max(q[0]),
            p[1].max(q[1]),
        ];
        let ([x0, y0], [x1, y1]) = self.range(b);
        for y in y0..=y1 {
            for x in x0..=x1 {
                for &id in &self.cells[y * self.nx + x] {
                    let id = id as usize;
                    if self.seen[id] != self.query {
                        self.seen[id] = self.query;
                        let o = self.boxes[id];
                        if o[0] <= b[2] && b[0] <= o[2] && o[1] <= b[3] && b[1] <= o[3] {
                            f(id, &self.pieces[id]);
                        }
                    }
                }
            }
        }
    }
}
