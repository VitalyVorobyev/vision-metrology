//! The station kernels on plain `f64` slices, for a caller that keeps its own scratch:
//! the ribbon and edge trackers, whose stations are uniform in arc length.
//!
//! Station `i` of a uniform polyline sits at arc length `i·h`, and a point between
//! stations is linear between them. A closed one has a last interval, of the same
//! length, from its last station back to its first. These are the same kernels
//! [`Curve`](super::Curve) runs (`stations.rs`), under that parameterisation.

use super::stations::{Stations, V2, chord_tangents_on, curvature_by, lerp, resample_by, sub};

/// Fill `cum` with the cumulative chord length of `pts` (`cum[0] = 0`) and return the
/// total.
pub(crate) fn arc_lengths(pts: &[V2], cum: &mut Vec<f64>) -> f64 {
    cum.clear();
    let mut acc = 0.0;
    cum.push(acc);
    for w in pts.windows(2) {
        let d = sub(w[1], w[0]);
        acc += d[0].hypot(d[1]);
        cum.push(acc);
    }
    acc
}

/// [`resample_by`] from one `f64` slice into another.
pub(crate) fn resample(src: &[V2], cum: &[f64], n: usize, out: &mut Vec<V2>) {
    out.clear();
    resample_by(src.len(), |i| src[i], cum, n, |p| out.push(p));
}

/// Stations `h` apart: station `i` sits at arc length `i·h`, and a point between stations
/// is linear between them. When `closed`, the last station is `h` before the first.
struct Uniform<'a> {
    pts: &'a [V2],
    h: f64,
    closed: bool,
}

impl Stations for Uniform<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.pts.len()
    }
    #[inline]
    fn closed(&self) -> bool {
        self.closed
    }
    #[inline]
    fn length(&self) -> f64 {
        let intervals = self.pts.len() - usize::from(!self.closed);
        self.h * intervals as f64
    }
    #[inline]
    fn s(&self, i: usize) -> f64 {
        i as f64 * self.h
    }
    #[inline]
    fn end_chords(&self) -> [(V2, V2); 2] {
        let n = self.pts.len();
        [
            (self.pts[0], self.pts[1]),
            (self.pts[n - 2], self.pts[n - 1]),
        ]
    }
    #[inline]
    fn at(&self, s: f64, _: &mut usize) -> (V2, f64) {
        let inside = |f: f64| f * (1.0 - f) * self.h * self.h;
        if self.closed {
            let n = self.pts.len();
            let u = (s / self.h).rem_euclid(n as f64);
            let k = (u.floor() as usize).min(n - 1);
            let f = u - k as f64;
            return (lerp(self.pts[k], self.pts[(k + 1) % n], f), inside(f));
        }
        let last = self.pts.len() - 1;
        let u = (s / self.h).clamp(0.0, last as f64);
        let k = (u.floor() as usize).min(last - 1);
        let f = u - k as f64;
        (lerp(self.pts[k], self.pts[k + 1], f), inside(f))
    }
}

/// [`chord_tangents_on`] for open stations `h` apart.
pub(crate) fn chord_tangents(pts: &[V2], h: f64, window: f64, tan: &mut Vec<V2>) {
    let closed = false;
    chord_tangents_on(&Uniform { pts, h, closed }, window, tan, |_| ());
}

/// [`chord_tangents_on`] for a closed loop of at least three stations `h` apart: every
/// chord is centred, across the seam where it must.
pub(crate) fn chord_tangents_closed(pts: &[V2], h: f64, window: f64, tan: &mut Vec<V2>) {
    let closed = true;
    chord_tangents_on(&Uniform { pts, h, closed }, window, tan, |_| ());
}

/// [`curvature_by`] for open stations `h` apart, whose end tangents belong to the middle
/// of the end segments.
pub(crate) fn curvature(tan: &[V2], h: f64, kappa: &mut Vec<f64>) {
    let last = tan.len() - 1;
    let ends = |a, b| 0.5 * (f64::from(u8::from(a == 0)) + f64::from(u8::from(b == last)));
    curvature_by(tan, false, |a, b| ((b - a) as f64 - ends(a, b)) * h, kappa);
}

/// [`curvature_by`] for a closed loop of stations `h` apart: every station's neighbours
/// are two intervals apart, around the seam.
pub(crate) fn curvature_closed(tan: &[V2], h: f64, kappa: &mut Vec<f64>) {
    curvature_by(tan, true, |_, _| 2.0 * h, kappa);
}
