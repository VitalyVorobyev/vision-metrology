//! 1-D Gaussian smoothing of polylines along arc length.
//!
//! Past an end, the polyline continues as its own copy turned by half a turn about the end
//! vertex. The mean over any window centred on an end vertex is then the vertex itself, and
//! a straight line continues as a straight line.

use vm_primitives::Point2f;

/// A polyline and its continuation past both ends.
struct Extended<'a> {
    points: &'a [Point2f],
    /// Arc length at each vertex; the last is `length`.
    s: &'a [f64],
    length: f64,
}

impl Extended<'_> {
    fn point(&self, k: usize) -> (f64, f64) {
        (f64::from(self.points[k].x), f64::from(self.points[k].y))
    }

    /// Arc length and position of vertex `j`, where `0..n` are the polyline's own.
    ///
    /// Half a turn about each end in turn moves the polyline by twice its chord, so the
    /// continuation repeats, moved, every `2(n − 1)` vertices.
    #[inline]
    fn vertex(&self, j: isize) -> (f64, f64, f64) {
        let last = self.points.len() - 1;
        if let Some(k) = usize::try_from(j).ok().filter(|&k| k <= last) {
            let (x, y) = self.point(k);
            return (self.s[k], x, y);
        }
        let period = 2 * last as isize;
        let (turns, r) = (j.div_euclid(period) as f64, j.rem_euclid(period) as usize);
        let ((ax, ay), (bx, by)) = (self.point(0), self.point(last));
        let (s, x, y) = if r <= last {
            let (x, y) = self.point(r);
            (self.s[r], x, y)
        } else {
            let (x, y) = self.point(2 * last - r);
            let s = 2.0 * self.length - self.s[2 * last - r];
            (s, 2.0 * bx - x, 2.0 * by - y)
        };
        (
            s + 2.0 * turns * self.length,
            x + 2.0 * turns * (bx - ax),
            y + 2.0 * turns * (by - ay),
        )
    }

    /// The point at arc length `s` of the straight line between the ends.
    fn chord(&self, s: f64) -> Point2f {
        let t = s / self.length;
        let ((ax, ay), (bx, by)) = (self.point(0), self.point(self.points.len() - 1));
        Point2f::new((ax + t * (bx - ax)) as f32, (ay + t * (by - ay)) as f32)
    }
}

/// Smooth a polyline with 1-D Gaussian convolution along arc length.
///
/// Output vertex `i` is the weighted average of all vertices within `3 * sigma` of arc
/// length from input vertex `i`, before and after it, with the weight
/// `exp(-0.5 * d^2 / sigma^2)` for a vertex at distance `d`. Arc length is the cumulative
/// chord length in pixels.
///
/// The end vertices do not move, so they are not smoothed either. Where the window reaches
/// past an end, the polyline continues as its own copy turned by half a turn about that
/// end. A straight, evenly spaced polyline therefore comes back unchanged, end to end. With
/// a `sigma` above twice the length nothing but the chord between the ends is left. For a
/// closed contour, the vertex where it starts stays where it is.
///
/// The time grows with the number of vertices times the number in a window.
///
/// # Arguments
/// - `points`: input polyline vertices in order, in pixels.
/// - `sigma`: Gaussian standard deviation in pixels of arc length.
///
/// # Returns
/// One vertex for each input vertex, in the same order. The input comes back unchanged when
/// it has fewer than 3 vertices, no length or a coordinate that is not finite, and when
/// `sigma` is not positive.
pub fn smooth_polyline(points: &[Point2f], sigma: f32) -> Vec<Point2f> {
    let n = points.len();
    let mut s = Vec::with_capacity(n);
    let mut length = 0.0f64;
    for (i, p) in points.iter().enumerate() {
        if i > 0 {
            let q = points[i - 1];
            length += f64::from(p.x - q.x).hypot(f64::from(p.y - q.y));
        }
        s.push(length);
    }
    if n < 3 || !(sigma > 0.0 && length > 0.0 && length.is_finite()) {
        return points.to_vec();
    }

    let line = Extended {
        points,
        s: &s,
        length,
    };
    let sigma = f64::from(sigma);
    if sigma > 2.0 * length {
        return s.iter().map(|&s| line.chord(s)).collect();
    }
    let (radius, inv_2sigma2) = (3.0 * sigma, 0.5 / (sigma * sigma));
    let mut out = Vec::with_capacity(n);
    out.push(points[0]);
    for i in 1..n - 1 {
        // The sums are of offsets from the vertex, which keeps their digits far from the
        // origin. The vertex itself has weight 1 and offset 0.
        let (at, p) = (s[i], points[i]);
        let (mut sw, mut sx, mut sy) = (1.0f64, 0.0f64, 0.0f64);
        let mut add = |j: isize| {
            let (sj, x, y) = line.vertex(j);
            let ds = sj - at;
            let inside = ds.abs() <= radius;
            if inside {
                let w = f64::from(((-inv_2sigma2 * ds * ds) as f32).exp());
                sw += w;
                sx += w * (x - f64::from(p.x));
                sy += w * (y - f64::from(p.y));
            }
            inside
        };
        let i = i as isize;
        (1..).take_while(|k| add(i - k)).for_each(drop);
        (1..).take_while(|k| add(i + k)).for_each(drop);
        out.push(Point2f::new(
            (f64::from(p.x) + sx / sw) as f32,
            (f64::from(p.y) + sy / sw) as f32,
        ));
    }
    out.push(points[n - 1]);
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use vm_primitives::Point2f;

    use super::smooth_polyline;

    /// Build a horizontal straight line of `n` points at y = 0.
    fn hline(n: usize) -> Vec<Point2f> {
        (0..n).map(|i| Point2f::new(i as f32, 0.0)).collect()
    }

    /// The largest distance between matching points.
    fn moved(a: &[Point2f], b: &[Point2f]) -> f32 {
        assert_eq!(a.len(), b.len());
        let d = a.iter().zip(b).map(|(a, b)| (*a - *b).norm());
        d.fold(0.0, |m, d| {
            assert!(d.is_finite());
            m.max(d)
        })
    }

    #[test]
    fn a_straight_line_comes_back_unchanged_end_to_end() {
        for (origin, tol) in [(0.0f32, 2e-5), (4000.0, 1e-3)] {
            for (n, sigma) in [(100, 2.0), (100, 5.0), (100, 30.0), (100, 190.0), (3, 1.0)] {
                let pts: Vec<_> = (0..n)
                    .map(|i| Point2f::new(origin + i as f32, 0.5 * i as f32 - origin))
                    .collect();
                let d = moved(&smooth_polyline(&pts, sigma), &pts);
                assert!(d <= tol, "{n} points, sigma {sigma}, at {origin}: {d}");
            }
        }
    }

    /// The window is cut on neither side, however many vertices it holds.
    #[test]
    fn dense_sampling_does_not_move_the_line() {
        for n in [2000usize, 6000] {
            let pts: Vec<_> = (0..n)
                .map(|i| Point2f::new(60.0 * i as f32 / (n - 1) as f32, 7.0))
                .collect();
            let d = moved(&smooth_polyline(&pts, 5.0), &pts);
            assert!(d < 1e-3, "{n} points: {d}");
        }
    }

    /// Smoothing pulls a circle in by `r (1 − exp(−σ²/2r²))`, up to its ends no more.
    #[test]
    fn the_ends_of_an_arc_stay_and_the_rest_moves_by_the_known_amount() {
        let (r, sigma) = (50.0f32, 4.0f32);
        let pts: Vec<_> = (0..=120)
            .map(|i| {
                let (sin, cos) = (i as f32 / r).sin_cos();
                Point2f::new(300.0 + r * cos, 200.0 + r * sin)
            })
            .collect();
        let got = smooth_polyline(&pts, sigma);
        assert_eq!((got[0], got[120]), (pts[0], pts[120]));
        let sunk = r * (1.0 - (-0.5 * (sigma / r).powi(2)).exp());
        for (i, p) in got.iter().enumerate() {
            let d = r - (*p - Point2f::new(300.0, 200.0)).norm();
            assert!((-1e-3..1.02 * sunk).contains(&d), "vertex {i}: {d}");
            if (15..=105).contains(&i) {
                // The cut at 3 sigma takes 3 % off the variance of the kernel.
                assert!(
                    (0.95 * sunk..sunk).contains(&d),
                    "vertex {i}: {d} vs {sunk}"
                );
            }
        }
        // Both directions give the same curve.
        let back: Vec<_> = pts.iter().rev().copied().collect();
        let mut back = smooth_polyline(&back, sigma);
        back.reverse();
        assert!(moved(&back, &got) < 1e-4);
    }

    #[test]
    fn a_sigma_beyond_the_length_leaves_the_chord() {
        let pts: Vec<_> = (0..40)
            .map(|i| Point2f::new(i as f32, (i as f32 * 0.4).sin()))
            .collect();
        let chord = |p: &Point2f| {
            let (a, b) = (pts[0], pts[39]);
            let (d, q) = (b - a, *p - a);
            (d.x * q.y - d.y * q.x).abs() / d.norm()
        };
        for sigma in [80.0f32, 200.0, 1e30, f32::MAX, f32::INFINITY] {
            let got = smooth_polyline(&pts, sigma);
            assert_eq!((got[0], got[39]), (pts[0], pts[39]));
            let off = got.iter().map(chord).fold(0.0, f32::max);
            assert!(off < 5e-3, "sigma {sigma}: {off}");
        }
    }

    #[test]
    fn unusable_input_comes_back_unchanged() {
        let same = |pts: &[Point2f], sigma: f32| {
            let got = smooth_polyline(pts, sigma);
            assert_eq!(format!("{got:?}"), format!("{pts:?}"), "sigma {sigma}");
        };
        let mut pts = hline(20);
        for sigma in [0.0, -1.0, f32::NAN] {
            same(&pts, sigma);
        }
        same(&pts[..2], 3.0);
        same(&[pts[4]; 6], 3.0);
        pts[7].y = f32::NAN;
        same(&pts, 3.0);
        pts[7].y = f32::INFINITY;
        same(&pts, 3.0);
    }

    #[test]
    fn empty_input_returns_empty() {
        let result = smooth_polyline(&[], 2.0);
        assert!(result.is_empty());
    }

    #[test]
    fn single_point_returns_unchanged() {
        let pts = vec![Point2f::new(3.0, 7.0)];
        let result = smooth_polyline(&pts, 1.0);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], pts[0]);
    }

    #[test]
    fn zero_sigma_returns_clone() {
        let pts = hline(20);
        let result = smooth_polyline(&pts, 0.0);
        assert_eq!(result.len(), pts.len());
        for (a, b) in pts.iter().zip(result.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn noisy_sine_rms_decreases_after_smoothing() {
        // A noisy sine wave: after smoothing with sigma=3 the RMS error
        // versus the clean sine should decrease compared to the noisy version.
        //
        // Geometry: 200 points on y = sin(x * 2π / 40) + noise,
        // where noise is a deterministic per-pixel splitmix64 hash value in
        // [-0.3, 0.3].
        let n = 200usize;
        let period = 40.0f32;
        let noise_amp = 0.3f32;

        let noisy: Vec<Point2f> = (0..n)
            .map(|i| {
                let x = i as f32;
                let clean_y = (x * 2.0 * core::f32::consts::PI / period).sin();
                // Splitmix64-based deterministic hash.
                let h = splitmix64(i as u64);
                let noise = (h as f32 / u64::MAX as f32) * 2.0 * noise_amp - noise_amp;
                Point2f::new(x, clean_y + noise)
            })
            .collect();

        let clean: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 2.0 * core::f32::consts::PI / period).sin())
            .collect();

        // RMS of noisy signal vs clean.
        let rms_noisy: f32 = (noisy
            .iter()
            .zip(clean.iter())
            .map(|(p, &cy)| (p.y - cy).powi(2))
            .sum::<f32>()
            / n as f32)
            .sqrt();

        let smoothed = smooth_polyline(&noisy, 3.0);

        let rms_smooth: f32 = (smoothed
            .iter()
            .zip(clean.iter())
            .map(|(p, &cy)| (p.y - cy).powi(2))
            .sum::<f32>()
            / n as f32)
            .sqrt();

        assert!(
            rms_smooth < rms_noisy,
            "smoothed RMS ({rms_smooth:.4}) should be less than noisy RMS ({rms_noisy:.4})"
        );
    }

    /// Splitmix64 hash for deterministic noise generation.
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
}
