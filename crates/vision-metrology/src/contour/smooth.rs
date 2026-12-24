//! 1-D Gaussian smoothing of polylines along arc length.
//!
//! Past an end, the polyline continues as its own copy turned by half a turn about the end
//! vertex. The mean over any window centred on an end vertex is then the vertex itself, and
//! a straight line continues as a straight line.

use vm_primitives::{Error, Point2f};

/// A window of more vertices than this is summed over runs of them.
const DENSE: usize = 1024;

/// The arc length of a run, as a fraction of sigma. A run counts as its vertices at their
/// mean position. That widens the kernel's variance by a 200 000th at most.
const RUN: f64 = 1.0 / 128.0;

/// A vertex, or the sum of several: arc length, x and y.
type Sxy = [f64; 3];

/// The polyline with as much of its continuation as reaches `radius` past both ends, and
/// the index of its first own vertex. `s` is the arc length at each own vertex.
///
/// Half a turn about each end in turn moves the polyline by twice its chord, so the
/// continuation repeats, moved, every `2(n − 1)` vertices.
fn extended(points: &[Point2f], s: &[f64], radius: f64) -> (Vec<Sxy>, usize) {
    let last = points.len() - 1;
    let own = |k: usize| [s[k], f64::from(points[k].x), f64::from(points[k].y)];
    let (a, b) = (own(0), own(last));
    // Vertex `j` past an end, mirrored through it: `2·end − vertex`.
    let turned = |end: Sxy, v: Sxy| std::array::from_fn(|c| 2.0 * end[c] - v[c]);
    let shifted = |v: Sxy, turns: f64| std::array::from_fn(|c| v[c] + 2.0 * turns * (b[c] - a[c]));
    // The `k`-th vertex before the first (`near = a`) or after the last (`near = b`).
    let past = |k: usize, before: bool| -> Sxy {
        let (turns, r) = ((k / (2 * last)) as f64, k % (2 * last));
        let k = if r <= last { r } else { 2 * last - r };
        match (before, r <= last) {
            (true, true) => shifted(turned(a, own(k)), -turns),
            (true, false) => shifted(own(k), -turns - 1.0),
            (false, true) => shifted(turned(b, own(last - k)), turns),
            (false, false) => shifted(own(last - k), turns + 1.0),
        }
    };
    let mut all: Vec<Sxy> = (1..)
        .map(|k| past(k, true))
        .take_while(|v| v[0] >= -radius)
        .collect();
    all.reverse();
    let first = all.len();
    all.extend((0..=last).map(own));
    all.extend(
        (1..)
            .map(|k| past(k, false))
            .take_while(|v| v[0] <= b[0] + radius),
    );
    (all, first)
}

/// Sums over runs of vertices no longer than a given arc.
struct Runs {
    /// The first vertex of each run, then the vertex count.
    starts: Vec<usize>,
    /// The sum of the vertices before each one, then of all.
    sums: Vec<Sxy>,
}

impl Runs {
    fn new(all: &[Sxy], arc: f64) -> Self {
        let mut starts = vec![0];
        let mut sums = Vec::with_capacity(all.len() + 1);
        let mut sum = [0.0; 3];
        for (j, v) in all.iter().enumerate() {
            sums.push(sum);
            sum = std::array::from_fn(|c| sum[c] + v[c]);
            if v[0] - all[starts[starts.len() - 1]][0] > arc {
                starts.push(j);
            }
        }
        sums.push(sum);
        starts.push(all.len());
        Self { starts, sums }
    }

    /// The vertices `lo..hi` as runs: how many vertices each has, and their mean.
    fn within(&self, lo: usize, hi: usize) -> impl Iterator<Item = (f64, Sxy)> + '_ {
        let first = self.starts.partition_point(|&at| at <= lo);
        let (mut from, mut run) = (lo, first);
        std::iter::from_fn(move || {
            (from < hi).then(|| {
                let to = self.starts[run].min(hi);
                let count = (to - from) as f64;
                let mean = std::array::from_fn(|c| (self.sums[to][c] - self.sums[from][c]) / count);
                (from, run) = (to, run + 1);
                (count, mean)
            })
        })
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
/// The time grows with the number of vertices times the number in a window, up to about a
/// thousand. A wider window is summed over short runs of vertices, in bounded time per
/// vertex; that moves a point by about 0.001 px at most.
///
/// # Arguments
/// - `points`: input polyline vertices in order, in pixels.
/// - `sigma`: Gaussian standard deviation in pixels of arc length.
///
/// # Returns
/// One vertex for each input vertex, in the same order. The input comes back unchanged when
/// it has fewer than 3 vertices, no length or a coordinate that is not finite.
///
/// # Errors
/// [`Error::InvalidConfig`] when `sigma` is not positive, or NaN.
pub fn smooth_polyline(points: &[Point2f], sigma: f32) -> Result<Vec<Point2f>, Error> {
    if sigma.is_nan() || sigma <= 0.0 {
        return Err(Error::InvalidConfig(
            "smooth_polyline: sigma must be positive",
        ));
    }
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
    if n < 3 || !(length > 0.0 && length.is_finite()) {
        return Ok(points.to_vec());
    }
    let sigma = f64::from(sigma);
    if sigma > 2.0 * length {
        let (a, b) = (points[0], points[n - 1]);
        let between = |a: f32, b: f32, t: f64| (f64::from(a) + t * f64::from(b - a)) as f32;
        let chord = |s: &f64| {
            let t = s / length;
            Point2f::new(between(a.x, b.x, t), between(a.y, b.y, t))
        };
        return Ok(s.iter().map(chord).collect());
    }

    let radius = 3.0 * sigma;
    let decay = -0.5 / (sigma * sigma);
    let weight = |ds: f64| f64::from(((decay * ds * ds) as f32).exp());
    let (all, first) = extended(points, &s, radius);
    let mut runs = None;
    let (mut lo, mut hi) = (0, 0);
    let mut out = Vec::with_capacity(n);
    out.push(points[0]);
    for at in &all[first + 1..first + n - 1] {
        // The window moves on with the vertex.
        while all[lo][0] < at[0] - radius {
            lo += 1;
        }
        while hi < all.len() && all[hi][0] <= at[0] + radius {
            hi += 1;
        }
        // The sums are of offsets from the vertex, which keeps their digits far from the
        // origin.
        let (mut sw, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
        if hi - lo <= DENSE {
            for v in &all[lo..hi] {
                let w = weight(v[0] - at[0]);
                sw += w;
                sx += w * (v[1] - at[1]);
                sy += w * (v[2] - at[2]);
            }
        } else {
            let runs = runs.get_or_insert_with(|| Runs::new(&all, RUN * sigma));
            for (count, v) in runs.within(lo, hi) {
                let w = count * weight(v[0] - at[0]);
                sw += w;
                sx += w * (v[1] - at[1]);
                sy += w * (v[2] - at[2]);
            }
        }
        out.push(Point2f::new(
            (at[1] + sx / sw) as f32,
            (at[2] + sy / sw) as f32,
        ));
    }
    out.push(points[n - 1]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use vm_primitives::{Error, Point2f};

    use super::{extended, smooth_polyline};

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
                let d = moved(&smooth_polyline(&pts, sigma).expect("a valid sigma"), &pts);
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
            let d = moved(&smooth_polyline(&pts, 5.0).expect("a valid sigma"), &pts);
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
        let got = smooth_polyline(&pts, sigma).expect("a valid sigma");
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
        let mut back = smooth_polyline(&back, sigma).expect("a valid sigma");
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
            let got = smooth_polyline(&pts, sigma).expect("a valid sigma");
            assert_eq!((got[0], got[39]), (pts[0], pts[39]));
            let off = got.iter().map(chord).fold(0.0, f32::max);
            assert!(off < 5e-3, "sigma {sigma}: {off}");
        }
    }

    /// A window of many vertices, summed over runs, against the plain sum.
    #[test]
    fn a_wide_window_gives_the_plain_sum() {
        // Uneven spacing, with a dense stretch and repeated vertices.
        let mut x = 0.0f32;
        let pts: Vec<_> = (0..3000)
            .map(|i| {
                x += match i % 1000 {
                    0..300 => 0.05,
                    k if k % 7 == 0 => 0.0,
                    _ => 1.2,
                };
                Point2f::new(
                    1000.0 + x,
                    700.0 + 40.0 * (x * 0.01).sin() + (x * 1.3).sin(),
                )
            })
            .collect();
        let mut s = vec![0.0f64];
        for w in pts.windows(2) {
            let d = w[1] - w[0];
            s.push(s[s.len() - 1] + f64::from(d.x).hypot(f64::from(d.y)));
        }
        for sigma in [300.0f32, 1500.0, 5000.0] {
            let wide = f64::from(sigma);
            let (all, first) = extended(&pts, &s, 3.0 * wide);
            let got = smooth_polyline(&pts, sigma).expect("a valid sigma");
            for i in (1..2999).step_by(97) {
                let at = all[first + i];
                let mut sum = [0.0f64; 3];
                for v in &all {
                    let d = (v[0] - at[0]) / wide;
                    if d.abs() <= 3.0 {
                        let w = (-0.5 * d * d).exp();
                        sum = [sum[0] + w, sum[1] + w * v[1], sum[2] + w * v[2]];
                    }
                }
                let (x, y) = (sum[1] / sum[0], sum[2] / sum[0]);
                let off = (f64::from(got[i].x) - x).hypot(f64::from(got[i].y) - y);
                assert!(off < 2e-3, "sigma {sigma}, vertex {i}: {off}");
            }
        }
    }

    #[test]
    fn unusable_input_comes_back_unchanged() {
        let same = |pts: &[Point2f], sigma: f32| {
            let got = smooth_polyline(pts, sigma).expect("a valid sigma");
            assert_eq!(format!("{got:?}"), format!("{pts:?}"), "sigma {sigma}");
        };
        let mut pts = hline(20);
        same(&pts[..2], 3.0);
        same(&[pts[4]; 6], 3.0);
        pts[7].y = f32::NAN;
        same(&pts, 3.0);
        pts[7].y = f32::INFINITY;
        same(&pts, 3.0);
    }

    #[test]
    fn empty_input_returns_empty() {
        let result = smooth_polyline(&[], 2.0).expect("a valid sigma");
        assert!(result.is_empty());
    }

    #[test]
    fn single_point_returns_unchanged() {
        let pts = vec![Point2f::new(3.0, 7.0)];
        let result = smooth_polyline(&pts, 1.0).expect("a valid sigma");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], pts[0]);
    }

    #[test]
    fn a_sigma_that_smooths_nothing_is_refused() {
        for sigma in [0.0, -1.0, f32::NAN] {
            for pts in [hline(20), vec![]] {
                let got = smooth_polyline(&pts, sigma);
                assert!(
                    matches!(got, Err(Error::InvalidConfig(_))),
                    "{sigma}: {got:?}"
                );
            }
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

        let smoothed = smooth_polyline(&noisy, 3.0).expect("a valid sigma");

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
