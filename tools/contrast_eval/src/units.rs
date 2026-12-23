//! The candidate units. Each is one number per image; a threshold is `f` times it.

use vision_metrology::{AsImageView, Image, Pixel};
use vm_primitives::{Edge2DConfig, Edge2DDetector, Hysteresis, SmoothKind};

/// Scharr's response to an ideal unit step, as in `Contrast::FractionOfRange`.
const STEP_GAIN: f32 = 16.0;

/// Order of the values `measure` returns. `raw` is the comparison: its unit is 1.
pub const NAMES: [&str; 9] = [
    "raw",
    "range",
    "p99.9-p0.1",
    "p99-p1",
    "grad_p90",
    "grad_p95",
    "grad_p99",
    "noise_median",
    "noise_mean",
];

/// Value at quantile `q` of `v`. Reorders `v`.
pub fn quantile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let k = (q * (v.len() - 1) as f64).round() as usize;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// Standard deviation of one gradient component for white noise of σ = 1.
fn noise_gain(smooth: SmoothKind) -> f32 {
    // Impulse response of (binomial, then) Scharr; the gain is its L2 norm.
    let img = Image::from_fn(15, 15, |x, y| if (x, y) == (7, 7) { 1.0f32 } else { 0.0 });
    let mut det = Edge2DDetector::new();
    let (_, g) = det.detect_with_gradients(&img, &config(smooth)).unwrap();
    g.gx.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn config(smooth: SmoothKind) -> Edge2DConfig {
    Edge2DConfig {
        smooth_kind: smooth,
        // Only the gradient planes are used: no edgel survives.
        hysteresis: Hysteresis::Manual {
            low: f32::MAX,
            high: f32::MAX,
        },
        ..Edge2DConfig::default()
    }
}

/// All candidate units of one image (or crop), in Scharr response units.
pub fn measure<P: Pixel>(img: impl AsImageView<Pixel = P>, smooth: SmoothKind) -> [f32; 9] {
    let img = img.as_view();
    let (w, h) = (img.width(), img.height());
    let rows: Vec<Vec<f32>> = (0..h)
        .map(|y| img.row(y).iter().map(|p| p.to_f32()).collect())
        .collect();
    let mut px: Vec<f32> = rows.concat();
    let mut span = |lo: f64, hi: f64| STEP_GAIN * (quantile(&mut px, hi) - quantile(&mut px, lo));
    let (range, p999, p99) = (span(0.0, 1.0), span(0.001, 0.999), span(0.01, 0.99));

    let mut det = Edge2DDetector::new();
    let (_, g) = det.detect_with_gradients(img, &config(smooth)).unwrap();
    let mut mag = g.mag.to_vec();
    let g = [0.90, 0.95, 0.99].map(|q| quantile(&mut mag, q));

    // Immerkaer's noise estimate: the 3x3 mask [1 -2 1; -2 4 -2; 1 -2 1] has norm 6 and
    // cancels planes and straight axis-aligned edges.
    let mut lap = Vec::with_capacity(w * h);
    for y in 1..h.saturating_sub(1) {
        let (a, b, c) = (&rows[y - 1], &rows[y], &rows[y + 1]);
        for x in 1..w - 1 {
            let d = |r: &[f32]| r[x - 1] - 2.0 * r[x] + r[x + 1];
            lap.push((d(a) - 2.0 * d(b) + d(c)).abs());
        }
    }
    let gain = noise_gain(smooth);
    let mean = lap.iter().map(|&v| f64::from(v)).sum::<f64>() / lap.len().max(1) as f64;
    let mean = (mean * (std::f64::consts::PI / 2.0).sqrt() / 6.0) as f32;
    let median = quantile(&mut lap, 0.5) / (0.6745 * 6.0);
    [
        1.0,
        range,
        p999,
        p99,
        g[0],
        g[1],
        g[2],
        gain * median,
        gain * mean,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step of 100 with Gaussian-like noise: every unit reads what it claims.
    #[test]
    fn units_measure_what_they_say() {
        let mut state = 1u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let img = Image::from_fn(256, 256, |x, _| {
            let noise: f32 = (0..12).map(|_| unit()).sum::<f32>() - 6.0;
            2.0 * noise + if x < 128 { 50.0 } else { 150.0 }
        });
        let u = measure(&img, SmoothKind::Binomial3);
        assert!(
            (u[2] / 16.0 - 100.0).abs() < 14.0,
            "p99.9-p0.1 {}",
            u[2] / 16.0
        );
        let gain = noise_gain(SmoothKind::Binomial3);
        for s in [u[7] / gain, u[8] / gain] {
            assert!((s - 2.0).abs() < 0.15, "sigma {s}");
        }
        assert!((noise_gain(SmoothKind::None) - 236f32.sqrt()).abs() < 1e-3);

        // One hot pixel moves the range and nothing else.
        let mut hot = img.clone();
        hot.data_mut()[1000] = 10_000.0;
        let v = measure(&hot, SmoothKind::Binomial3);
        assert!(v[1] > 50.0 * u[1]);
        for k in [2, 3, 4, 5, 6, 7] {
            assert!(
                (v[k] / u[k] - 1.0).abs() < 0.01,
                "{}: {} {}",
                NAMES[k],
                v[k],
                u[k]
            );
        }
    }
}
