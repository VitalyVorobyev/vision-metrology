//! The `f64` kernels under [`Curve`](super::Curve): cumulative chord length, arc-length
//! resampling, chord tangents and the curvature of a tangent field.
//!
//! Each kernel is written once, over a [`Stations`] parameterisation or a point getter.
//! [`Curve`](super::Curve) is one parameterisation; `uniform.rs` holds the other, the
//! slice-level entries for a caller that keeps its own `f64` scratch. Everything here
//! accumulates in `f64` (invariant 20).

/// A point or a vector, `[x, y]`.
pub(crate) type V2 = [f64; 2];

/// The most stations one resampling may place.
pub(crate) const MAX_STATIONS: usize = 1 << 22;

#[inline]
pub(crate) fn sub(a: V2, b: V2) -> V2 {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(crate) fn dot(a: V2, b: V2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// `a × b = a.x·b.y − a.y·b.x`: positive when `b` turns from `a` towards `a`'s normal.
#[inline]
pub(crate) fn cross(a: V2, b: V2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// The normal `t.perp() = (−t_y, t_x)`.
#[inline]
pub(crate) fn perp(t: V2) -> V2 {
    [-t[1], t[0]]
}

#[inline]
pub(crate) fn lerp(a: V2, b: V2, f: f64) -> V2 {
    [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]
}

/// The station count for an open curve of `length` at `spacing`: `round(L/spacing) + 1`,
/// at least 2. `None` past [`MAX_STATIONS`].
pub(crate) fn station_count(length: f64, spacing: f64) -> Option<usize> {
    let n = (length / spacing).round() + 1.0;
    if n > MAX_STATIONS as f64 {
        return None;
    }
    Some((n as usize).max(2))
}

/// Resample a polyline of `len ≥ 2` vertices `src(i)`, whose cumulative lengths are
/// `cum`, to `n ≥ 2` stations uniform in arc length, handing each to `push` in order.
/// The first and last stations are the polyline's ends exactly; zero-length segments are
/// skipped.
pub(crate) fn resample_by(
    len: usize,
    src: impl Fn(usize) -> V2,
    cum: &[f64],
    n: usize,
    mut push: impl FnMut(V2),
) {
    debug_assert!(n >= 2 && len >= 2 && cum.len() == len);
    let last = len - 1;
    let total = cum[last];
    let mut seg = 0;
    push(src(0));
    for i in 1..n - 1 {
        let s = i as f64 * (total / (n - 1) as f64);
        // The segment whose end reaches `s`.
        while seg + 1 < last && cum[seg + 1] < s {
            seg += 1;
        }
        let span = cum[seg + 1] - cum[seg];
        let f = if span > 0.0 {
            ((s - cum[seg]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        push(lerp(src(seg), src(seg + 1), f));
    }
    push(src(last));
}

/// Vertices with an arc-length parameter: what the tangent kernel needs from a curve.
pub(crate) trait Stations {
    /// The vertex count.
    fn len(&self) -> usize;
    /// Whether the last vertex joins the first.
    fn closed(&self) -> bool;
    /// The total arc length, the closing segment included.
    fn length(&self) -> f64;
    /// Vertex `i`'s arc length.
    fn s(&self, i: usize) -> f64;
    /// The ends of the first and of the last segment of an open curve: the one-sided
    /// chords of its two end vertices.
    fn end_chords(&self) -> [(V2, V2); 2];
    /// The point at arc length `s`, clamped to the ends when open and wrapped when closed,
    /// and `(s − p)(q − s)` for the segment `p..q` it falls in.
    ///
    /// `near` is a segment to start looking from, and holds the one found afterwards. It
    /// changes the time only.
    fn at(&self, s: f64, near: &mut usize) -> (V2, f64);
}

/// Fill `tan` with each vertex's unit tangent: the chord from arc length `s − r` to
/// `s + r`.
///
/// On an open curve `r = min(window, s, L − s)` shrinks near the ends so the chord stays
/// symmetric, which makes it exact on a circle, and the two end vertices (and any
/// duplicates of them, at arc length 0 or `L`) take the one-sided chord to their
/// neighbour. A clamped full-window chord would tilt an end normal by about `κ·window/2`,
/// and a width measured along it by `1/cos` of that. On a closed curve the chord wraps
/// the seam, with `r = min(window, L/4)`.
///
/// A vertex whose chord has no length takes the tangent of the nearest vertex before it
/// that has one (on an open curve a leading run takes the first one after it); `(1, 0)`
/// when none has one.
///
/// `station` is handed, for each vertex in turn, the arc length at which the curve that the
/// polyline samples has the direction of its chord. Exact on a circle while the turn
/// between vertices is small. A chord of a circle is parallel to the tangent halfway along
/// its arc, so an end segment's chord belongs to the segment's middle. A symmetric chord
/// belongs to its vertex if both its ends are on the circle. But between vertices `p` and
/// `q` the polyline runs inside the circle by `κ/2·(s − p)(q − s)`: where that differs
/// between the ends the chord is tilted, by `κ·Δ/(4r)` for the difference `Δ` of the
/// products.
#[inline]
pub(crate) fn chord_tangents_on<S: Stations>(
    c: &S,
    window: f64,
    tan: &mut Vec<V2>,
    mut station: impl FnMut(f64),
) {
    let (n, length, closed) = (c.len(), c.length(), c.closed());
    let [first, last] = c.end_chords();
    let half = |(a, b): (V2, V2)| 0.5 * (b[0] - a[0]).hypot(b[1] - a[1]);
    let (mut near_a, mut near_b) = (0, 0);
    tan.clear();
    for i in 0..n {
        let s = c.s(i);
        let (a, b) = if !closed && (i == 0 || s <= 0.0) {
            station(half(first));
            first
        } else if !closed && (i == n - 1 || s >= length) {
            station(length - half(last));
            last
        } else {
            let r = if closed {
                window.min(0.25 * length)
            } else {
                window.min(s).min(length - s)
            };
            let (a, inside_a) = c.at(s - r, &mut near_a);
            let (b, inside_b) = c.at(s + r, &mut near_b);
            station(s + (inside_b - inside_a) / (4.0 * r));
            (a, b)
        };
        let d = sub(b, a);
        let norm = d[0].hypot(d[1]);
        tan.push(if norm > 1e-12 {
            [d[0] / norm, d[1] / norm]
        } else {
            [f64::NAN, f64::NAN]
        });
    }
    // Degenerate chords: the previous good tangent (around the seam when closed), then
    // the next one for a leading run.
    let mut prev: Option<V2> = if closed {
        tan.iter().rev().copied().find(|t| !t[0].is_nan())
    } else {
        None
    };
    for t in tan.iter_mut() {
        if t[0].is_nan() {
            if let Some(p) = prev {
                *t = p;
            }
        } else {
            prev = Some(*t);
        }
    }
    let first = tan.iter().copied().find(|t| !t[0].is_nan());
    for t in tan.iter_mut() {
        if t[0].is_nan() {
            *t = first.unwrap_or([1.0, 0.0]);
        }
    }
}

/// Fill `kappa` with each vertex's signed curvature: the turn between its neighbours'
/// tangents (its own and one neighbour's at the ends of an open curve, around the seam on
/// a closed one) over the arc length `span(a, b)` between the points those two tangents
/// belong to. Positive turns towards `+n`, the side the centre of curvature is on.
///
/// A tangent belongs to the point where the curve has the direction of its chord. For a
/// symmetric chord on even stations that is the vertex; for an end segment it is the
/// segment's middle, and a span taken to the end vertex itself would halve the curvature
/// there.
///
/// A vertex whose neighbours have one tangent chord between them (duplicate points) takes
/// the curvature of the nearest vertex before it that has one, or for a leading run the
/// first one after it; 0 when none has one.
pub(crate) fn curvature_by(
    tan: &[V2],
    closed: bool,
    span: impl Fn(usize, usize) -> f64,
    kappa: &mut Vec<f64>,
) {
    let n = tan.len();
    kappa.clear();
    let mut leading = 0;
    for i in 0..n {
        let (a, b) = if closed {
            ((i + n - 1) % n, (i + 1) % n)
        } else {
            (i.saturating_sub(1), (i + 1).min(n - 1))
        };
        let (ta, tb) = (tan[a], tan[b]);
        let turn = cross(ta, tb).atan2(dot(ta, tb));
        let len = span(a, b);
        if len > 0.0 {
            kappa.push(turn / len);
        } else {
            leading += usize::from(leading == i);
            kappa.push(kappa.last().copied().unwrap_or(0.0));
        }
    }
    if let Some(&first) = kappa.get(leading) {
        kappa[..leading].fill(first);
    }
}
