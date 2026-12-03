//! Validity: every span split where it enters or leaves the region swept by the rest of
//! the curve, and the invalid runs gathered into defects.

use vm_primitives::Point2f;

use super::build::{Origin, Raw, Source};
use super::swept::{Piece, Swept};
use super::{OffsetCurve, OffsetDefect, OffsetDefectKind};
use crate::curve::point;
use crate::curve::stations::{cross, dot, lerp, sub};

/// The output as it is assembled: points, and per span its validity and whether it folds.
#[derive(Default)]
struct Out {
    pts: Vec<Point2f>,
    s: Vec<f32>,
    valid: Vec<bool>,
    fold: Vec<bool>,
}

/// Merge `intervals` and walk `[0, 1]`: `(end, valid)` for each piece in order.
fn pieces_of(intervals: &mut [(f64, f64)]) -> Vec<(f64, bool)> {
    // Ends this close to a span's end, or to each other, are one.
    const SNAP: f64 = 1e-9;
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for &(a, b) in intervals.iter() {
        let a = if a < SNAP { 0.0 } else { a };
        let b = if b > 1.0 - SNAP { 1.0 } else { b };
        if b - a <= SNAP {
            continue;
        }
        match merged.last_mut() {
            Some(last) if a <= last.1 + SNAP => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let mut out = Vec::with_capacity(2 * merged.len() + 1);
    let mut t = 0.0;
    for (a, b) in merged {
        if a > t {
            out.push((a, true));
        }
        out.push((b, false));
        t = b;
    }
    if t < 1.0 {
        out.push((1.0, true));
    }
    out
}

/// Split every span where it enters or leaves the region swept by the rest of the curve,
/// tag the pieces, and gather the invalid runs into defects.
pub(super) fn classify(src: &Source, raw: Raw, d: f64) -> OffsetCurve {
    let segments = src.segments();
    let margin = src.margin;
    // Piece `k` is segment `k`'s stadium; the kites follow. A distance within the margin
    // of zero sweeps nothing.
    let r = (d.abs() - margin).max(0.0);
    let mut pieces: Vec<Piece> = Vec::with_capacity(segments + raw.kites.len());
    pieces.extend((0..segments).map(|k| Piece::Stadium {
        a: src.v[k],
        b: src.v[(k + 1) % src.v.len()],
        r,
    }));
    let mut kite_at = vec![usize::MAX; src.v.len()];
    for &(i, q) in &raw.kites {
        kite_at[i] = pieces.len();
        pieces.push(Piece::Kite { q, margin });
    }
    let mut swept = Swept::new(pieces);

    let n = raw.pts.len();
    let mut out = Out::default();
    let mut intervals = Vec::new();
    for (j, span) in raw.spans.iter().enumerate() {
        let (p, q) = (raw.pts[j], raw.pts[(j + 1) % n]);
        let (sp, sq) = (raw.s[j], if j + 1 == n { src.total } else { raw.s[j + 1] });
        out.pts.push(point(p));
        out.s.push(sp as f32);
        intervals.clear();
        if span.fold {
            intervals.push((0.0, 1.0));
        } else {
            let dir = sub(q, p);
            // A span's own sources are at exactly |d| from it. A corner's chord cuts
            // inside its arc by its sagitta, the join's own approximation, so only what
            // comes nearer than that counts against it.
            let (own, slack): ([usize; 3], f64) = match span.from {
                Origin::Segment(k) => {
                    let after = (k + 1) % src.v.len();
                    ([k, kite_at[k], kite_at[after]], 0.0)
                }
                Origin::Corner(i) => {
                    let (k0, k1) = src.around(i);
                    let norm = dir[0].hypot(dir[1]);
                    let reach = if norm > 0.0 {
                        cross(dir, sub(src.v[i], p)).abs() / norm
                    } else {
                        d.abs()
                    };
                    ([k0, k1, kite_at[i]], (d.abs() - reach).max(0.0))
                }
            };
            swept.near(p, q, |id, piece| {
                if !own.contains(&id) {
                    intervals.extend(piece.inside(p, dir, slack));
                }
            });
        }
        let parts = pieces_of(&mut intervals);
        for (k, &(t, valid)) in parts.iter().enumerate() {
            if k + 1 < parts.len() {
                let x = lerp(p, q, t);
                // Along a segment that runs forwards, the foot of the point on it.
                let s = match span.from {
                    Origin::Segment(k) if !span.fold => {
                        let foot = src.s[k] + dot(sub(x, src.v[k]), src.t[k]);
                        foot.clamp(sp, sq)
                    }
                    _ => sp + t * (sq - sp),
                };
                out.pts.push(point(x));
                out.s.push(s as f32);
            }
            out.valid.push(valid);
            out.fold.push(span.fold);
        }
    }
    if !src.closed {
        out.pts.push(point(raw.pts[n - 1]));
        out.s.push(raw.s[n - 1] as f32);
    }
    let defects = defects(&out, src.closed, src.total as f32);
    OffsetCurve {
        points: out.pts,
        source_s: out.s,
        valid: out.valid,
        defects,
        closed: src.closed,
    }
}

/// The maximal runs of invalid spans, round the seam when closed.
fn defects(out: &Out, closed: bool, total: f32) -> Vec<OffsetDefect> {
    let spans = out.valid.len();
    let n = out.pts.len();
    if closed && out.valid.iter().all(|&v| !v) {
        return vec![OffsetDefect {
            kind: OffsetDefectKind::Collapse,
            start: 0,
            end: 0,
            s_start: 0.0,
            s_end: total,
        }];
    }
    let first = if closed {
        out.valid.iter().position(|&v| v).map_or(0, |i| i + 1)
    } else {
        0
    };
    let mut found = Vec::new();
    // (first span, last span, folds) of the run in progress.
    let mut run: Option<(usize, usize, bool)> = None;
    let mut close = |(a, b, fold): (usize, usize, bool)| {
        let end = if closed { (b + 1) % n } else { b + 1 };
        found.push(OffsetDefect {
            kind: if fold {
                OffsetDefectKind::Fold
            } else {
                OffsetDefectKind::SelfIntersection
            },
            start: a,
            end,
            s_start: out.s[a],
            s_end: if closed && end == 0 {
                total
            } else {
                out.s[end]
            },
        });
    };
    for step in 0..spans {
        let j = (first + step) % spans;
        if out.valid[j] {
            if let Some(r) = run.take() {
                close(r);
            }
        } else {
            run = Some(run.map_or((j, j, out.fold[j]), |(a, _, f)| (a, j, f || out.fold[j])));
        }
    }
    if let Some(r) = run {
        close(r);
    }
    found
}
