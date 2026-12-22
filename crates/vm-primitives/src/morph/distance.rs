//! Chamfer distance transform on binary images.
//!
//! Implements the classic 3-4 chamfer approximation (Borgefors 1986):
//! - Distance to a horizontal/vertical neighbor costs **3** (≈1.0 px scaled by 3).
//! - Distance to a diagonal neighbor costs **4** (≈√2 px scaled by 3).
//!
//! The raw output is divided by 3.0 to convert to pixel units.
//!
//! # Accuracy
//! The error grows with the distance: a value is between 0.943 and 1.054 times the
//! Euclidean distance, so −5.7 % to +5.4 %. The shortest path to an offset `(a, b)` with
//! `a ≥ b ≥ 0` takes `b` diagonal and `a − b` straight steps, so it reads
//! `(4b + 3(a − b)) / 3 = a + b/3`. At the angle `θ` from the nearer axis that is
//! `cos θ + sin θ / 3` times the true distance:
//!
//! | Direction | Read / true | Example offset | True | Read |
//! |---|---|---|---|---|
//! | Along an axis | 1, exact | `(100, 0)` | 100 | 100 |
//! | `tan θ = 1/3`, the largest | `√10 / 3` = 1.054 | `(90, 30)` | 94.9 | 100 |
//! | Diagonal, the smallest | `2√2 / 3` = 0.943 | `(100, 100)` | 141.4 | 133.3 |
//!
//! Foreground pixels (`src > 0`) get distance 0; background pixels get the
//! approximate Euclidean distance to the nearest foreground pixel.
//!
//! # Example
//! ```
//! use vm_primitives::{Image, chamfer_distance};
//!
//! let mut data = vec![0u8; 7 * 7];
//! data[3 * 7 + 3] = 255; // single foreground pixel at center
//! let img = Image::from_vec(7, 7, data).unwrap();
//! let dist = chamfer_distance(&img.as_view());
//! // Center pixel: distance = 0
//! assert_eq!(*dist.as_view().get(3, 3).unwrap(), 0.0);
//! // Horizontal neighbor: distance ≈ 1.0
//! assert!((*dist.as_view().get(4, 3).unwrap() - 1.0).abs() < 0.1);
//! ```

use crate::raster::{AsImageView, Image};

const INF: f32 = f32::MAX / 2.0;

/// Chamfer 3-4 distance transform.
///
/// Returns an `Image<f32>` where each pixel value is the approximate Euclidean
/// distance (in pixels) to the nearest foreground (`> 0`) pixel in `src`.
/// Foreground pixels have distance `0.0`. The others are between 5.7 % below and
/// 5.4 % above the true distance, whatever its size; along a row or a column they
/// are exact.
///
/// An image without foreground has no distance to report: every pixel is then one
/// very large finite value, above `1e37`.
pub fn chamfer_distance(src: impl AsImageView<Pixel = u8>) -> Image<f32> {
    let src = src.as_view();
    let w = src.width();
    let h = src.height();
    let mut dist = vec![INF; w * h];

    // Seed: foreground pixels have distance 0.
    for y in 0..h {
        for x in 0..w {
            if *src.get(x, y).expect("in-bounds") > 0 {
                dist[y * w + x] = 0.0;
            }
        }
    }

    // Forward pass (top-left → bottom-right).
    // Neighbors examined: (-1,-1)×4, (0,-1)×3, (1,-1)×4, (-1,0)×3
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let mut d = dist[idx];
            if y > 0 {
                if x > 0 {
                    d = d.min(dist[(y - 1) * w + (x - 1)] + 4.0);
                }
                d = d.min(dist[(y - 1) * w + x] + 3.0);
                if x + 1 < w {
                    d = d.min(dist[(y - 1) * w + (x + 1)] + 4.0);
                }
            }
            if x > 0 {
                d = d.min(dist[y * w + (x - 1)] + 3.0);
            }
            dist[idx] = d;
        }
    }

    // Backward pass (bottom-right → top-left).
    // Neighbors examined: (1,1)×4, (0,1)×3, (-1,1)×4, (1,0)×3
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let idx = y * w + x;
            let mut d = dist[idx];
            if y + 1 < h {
                if x + 1 < w {
                    d = d.min(dist[(y + 1) * w + (x + 1)] + 4.0);
                }
                d = d.min(dist[(y + 1) * w + x] + 3.0);
                if x > 0 {
                    d = d.min(dist[(y + 1) * w + (x - 1)] + 4.0);
                }
            }
            if x + 1 < w {
                d = d.min(dist[y * w + (x + 1)] + 3.0);
            }
            dist[idx] = d;
        }
    }

    // Scale from chamfer units (×3) back to pixels.
    let data: Vec<f32> = dist.iter().map(|&v| v / 3.0).collect();
    Image::from_vec(w, h, data).expect("dimensions unchanged")
}

#[cfg(test)]
mod tests {
    use crate::raster::Image;

    use super::chamfer_distance;

    #[test]
    fn foreground_pixel_has_zero_distance() {
        // A single foreground pixel at (3, 3) in a 7×7 image.
        let mut data = vec![0u8; 7 * 7];
        data[3 * 7 + 3] = 255;
        let img = Image::from_vec(7, 7, data).unwrap();
        let d = chamfer_distance(img.as_view());
        assert_eq!(*d.as_view().get(3, 3).unwrap(), 0.0);
    }

    #[test]
    fn horizontal_neighbor_approx_one_pixel() {
        let mut data = vec![0u8; 7 * 7];
        data[3 * 7 + 3] = 255;
        let img = Image::from_vec(7, 7, data).unwrap();
        let d = chamfer_distance(img.as_view());
        // Horizontal neighbor is 1 px away; chamfer error < 0.1.
        let dist = *d.as_view().get(4, 3).unwrap();
        assert!((dist - 1.0).abs() < 0.1, "expected ~1.0, got {dist}");
    }

    #[test]
    fn diagonal_neighbor_approx_sqrt2() {
        let mut data = vec![0u8; 9 * 9];
        data[4 * 9 + 4] = 255;
        let img = Image::from_vec(9, 9, data).unwrap();
        let d = chamfer_distance(img.as_view());
        let dist = *d.as_view().get(5, 5).unwrap();
        let expected = std::f32::consts::SQRT_2;
        assert!(
            (dist - expected).abs() < 0.1,
            "expected ~{expected:.3}, got {dist}"
        );
    }

    /// The documented accuracy, over every offset up to 120 px, and that it is attained.
    #[test]
    fn the_relative_error_is_the_documented_one() {
        let n = 121;
        let seed = Image::from_fn(n, n, |x, y| u8::from(x == 0 && y == 0));
        let d = chamfer_distance(&seed);
        let at = |x: usize, y: usize| f64::from(d.data()[y * n + x]);
        let (mut low, mut high) = (f64::MAX, 0.0f64);
        for y in 0..n {
            for x in 0..n {
                let (long, short) = (x.max(y) as f64, x.min(y) as f64);
                assert!((at(x, y) - (long + short / 3.0)).abs() < 1e-4, "({x},{y})");
                if (x, y) != (0, 0) {
                    let ratio = at(x, y) / long.hypot(short);
                    (low, high) = (low.min(ratio), high.max(ratio));
                }
            }
        }
        assert!((low - 8f64.sqrt() / 3.0).abs() < 1e-6, "{low}");
        assert!((high - 10f64.sqrt() / 3.0).abs() < 1e-6, "{high}");
        assert!((at(100, 100) - 133.333).abs() < 1e-3);
        assert!((at(90, 30) - 100.0).abs() < 1e-3);
    }

    #[test]
    fn one_pixel_wide_and_empty_images() {
        for (w, h) in [(1, 200), (200, 1)] {
            let seed = Image::from_fn(w, h, |x, y| u8::from(x + y == 0));
            let d = chamfer_distance(&seed);
            assert!(d.data().iter().enumerate().all(|(i, &v)| v == i as f32));
        }
        for (w, h) in [(0, 0), (0, 4), (4, 0)] {
            let d = chamfer_distance(Image::new_fill(w, h, 0u8));
            assert_eq!((d.width(), d.height()), (w, h));
        }
    }

    #[test]
    fn no_foreground_gives_one_huge_finite_value() {
        let d = chamfer_distance(Image::new_fill(9, 6, 0u8));
        assert!(d.data()[0] > 1e37 && d.data()[0].is_finite());
        assert!(d.data().iter().all(|&v| v == d.data()[0]));
    }

    #[test]
    fn all_foreground_gives_zero_everywhere() {
        let data = vec![255u8; 5 * 5];
        let img = Image::from_vec(5, 5, data).unwrap();
        let d = chamfer_distance(img.as_view());
        assert!(d.data().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn monotone_from_single_foreground() {
        // Distances should increase monotonically moving away from the foreground pixel.
        let mut data = vec![0u8; 7 * 7];
        data[3 * 7 + 3] = 255;
        let img = Image::from_vec(7, 7, data).unwrap();
        let d = chamfer_distance(img.as_view());
        let v = d.as_view();
        // Along the top row (y=0), x=3 should be closer than x=0.
        assert!(*v.get(3, 0).unwrap() < *v.get(0, 0).unwrap());
    }
}
