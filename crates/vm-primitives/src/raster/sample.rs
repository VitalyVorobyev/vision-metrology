use super::border::{BorderMode, map_index};
use super::image::ImageView;
use super::pixel::Pixel;

/// Sample image `img` at continuous position `(x, y)` using nearest-neighbor interpolation.
///
/// Rounds `(x, y)` to the nearest integer index, a tie away from zero, and applies `border` for
/// out-of-bounds coordinates.
///
/// # Panics
/// Panics when the image is empty and `border` is not [`BorderMode::Constant`].
pub fn sample_nearest<T: Copy>(img: &ImageView<'_, T>, x: f32, y: f32, border: BorderMode<T>) -> T {
    let xi = x.round() as isize;
    let yi = y.round() as isize;

    if img.width() == 0 || img.height() == 0 {
        if let BorderMode::Constant(v) = border {
            return v;
        }
        panic!("cannot sample an empty image with non-constant border");
    }

    match border {
        BorderMode::Constant(v) => {
            if xi < 0 || yi < 0 || xi >= img.width() as isize || yi >= img.height() as isize {
                return v;
            }
            // SAFETY: Bounds are checked immediately above.
            unsafe { *img.get_unchecked(xi as usize, yi as usize) }
        }
        mode @ (BorderMode::Clamp | BorderMode::Reflect101) => {
            let mx =
                map_index(xi, img.width(), &mode).expect("valid mapped index for non-empty image");
            let my =
                map_index(yi, img.height(), &mode).expect("valid mapped index for non-empty image");
            // SAFETY: `map_index` returns indices in `[0, len)` for non-empty images.
            unsafe { *img.get_unchecked(mx, my) }
        }
    }
}

/// Keep a coordinate where an index and its right-hand neighbour fit an `isize`, with room
/// for the border arithmetic. A NaN stays one. An `f32` this large is a whole number, so the
/// interpolation weight is 0 either way.
#[inline]
fn indexable(v: f32) -> f32 {
    const LIMIT: f32 = (isize::MAX / 2) as f32;
    v.clamp(-LIMIT, LIMIT)
}

/// Sample image `img` at continuous position `(x, y)` using bilinear interpolation.
///
/// Uses floor-based 2×2 neighborhood. Pixel type `T` is converted to `f32`
/// via `Into<f32>` before blending. Applies `border` for out-of-bounds pixels.
///
/// # Panics
/// Panics when the image is empty and `border` is not [`BorderMode::Constant`].
pub fn sample_bilinear<T: Pixel>(
    img: &ImageView<'_, T>,
    x: f32,
    y: f32,
    border: BorderMode<T>,
) -> f32 {
    if img.width() == 0 || img.height() == 0 {
        if let BorderMode::Constant(v) = border {
            return v.to_f32();
        }
        panic!("cannot sample an empty image with non-constant border");
    }

    let (x, y) = (indexable(x), indexable(y));
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let dx = x - x0 as f32;
    let dy = y - y0 as f32;

    let p00 = sample_at_f32(img, x0, y0, &border);
    let p10 = sample_at_f32(img, x1, y0, &border);
    let p01 = sample_at_f32(img, x0, y1, &border);
    let p11 = sample_at_f32(img, x1, y1, &border);

    let top = p00 * (1.0 - dx) + p10 * dx;
    let bottom = p01 * (1.0 - dx) + p11 * dx;
    top * (1.0 - dy) + bottom * dy
}

/// Sample image `img` at continuous position `(x, y)` with a cubic through four pixels on each
/// axis.
///
/// It reads the 4×4 pixels around the position and puts the cubic polynomial through each four
/// of them (Lagrange interpolation), so it reproduces any image that is a cubic polynomial in
/// `x` and in `y`, and returns the pixel itself at a pixel centre. It keeps fine texture
/// sharper than [`sample_bilinear`]. In return:
/// - **It overshoots.** Beside a step the result lies up to 6.4 % of the step's height outside
///   the pixel values, and up to 13 % beside the corner of a square. Do not use it for masks
///   and labels, nor where a threshold must not see values that the image does not have.
/// - **Its slope jumps a little at pixel centres,** as that of the bilinear one does.
///
/// Out-of-bounds pixels are taken from `border`. A NaN among the 16 pixels gives NaN.
///
/// # Panics
/// Panics when the image is empty and `border` is not [`BorderMode::Constant`].
///
/// # Example
/// ```
/// use vm_primitives::{BorderMode, Image, sample_bicubic};
///
/// // x³ is reproduced between the pixels.
/// let img = Image::from_fn(8, 4, |x, _| (x * x * x) as f32);
/// let v = sample_bicubic(&img.as_view(), 3.5, 1.5, BorderMode::Clamp);
/// assert_eq!(v, 3.5 * 3.5 * 3.5);
/// ```
pub fn sample_bicubic<T: Pixel>(
    img: &ImageView<'_, T>,
    x: f32,
    y: f32,
    border: BorderMode<T>,
) -> f32 {
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        if let BorderMode::Constant(v) = border {
            return v.to_f32();
        }
        panic!("cannot sample an empty image with non-constant border");
    }

    let (x, y) = (indexable(x), indexable(y));
    let (x0, y0) = (x.floor() as isize, y.floor() as isize);
    let (wx, wy) = (cubic_weights(x - x0 as f32), cubic_weights(y - y0 as f32));
    let blend = |p: [f32; 4], w: &[f32; 4]| p[0] * w[0] + p[1] * w[1] + p[2] * w[2] + p[3] * w[3];

    if x0 >= 1 && y0 >= 1 && x0 + 2 < w as isize && y0 + 2 < h as isize {
        let (x0, y0) = (x0 as usize, y0 as usize);
        let rows = [y0 - 1, y0, y0 + 1, y0 + 2].map(|y| {
            let r = &img.row(y)[x0 - 1..x0 + 3];
            blend([r[0], r[1], r[2], r[3]].map(T::to_f32), &wx)
        });
        return blend(rows, &wy);
    }
    let at = |x, y| sample_at_f32(img, x, y, &border);
    let rows = [y0 - 1, y0, y0 + 1, y0 + 2]
        .map(|y| blend([x0 - 1, x0, x0 + 1, x0 + 2].map(|x| at(x, y)), &wx));
    blend(rows, &wy)
}

/// The Lagrange weights of the pixels at −1, 0, 1 and 2 for a position `t` in `0..1`.
///
/// Not the Catmull–Rom weights, which are as cheap and have a continuous slope but reproduce
/// polynomials up to degree two only.
#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    let (a, b, c) = (t + 1.0, t - 1.0, t - 2.0);
    [
        t * b * c * (-1.0 / 6.0),
        a * b * c * 0.5,
        a * t * c * -0.5,
        a * t * b * (1.0 / 6.0),
    ]
}

fn sample_at_f32<T: Pixel>(
    img: &ImageView<'_, T>,
    x: isize,
    y: isize,
    border: &BorderMode<T>,
) -> f32 {
    match border {
        BorderMode::Constant(c) => {
            if x < 0 || y < 0 || x >= img.width() as isize || y >= img.height() as isize {
                c.to_f32()
            } else {
                // SAFETY: Bounds are checked immediately above.
                unsafe { img.get_unchecked(x as usize, y as usize).to_f32() }
            }
        }
        BorderMode::Clamp => {
            let xi = map_index(x, img.width(), border).expect("mapped x index should exist");
            let yi = map_index(y, img.height(), border).expect("mapped y index should exist");
            // SAFETY: `map_index` returns indices in `[0, len)` for non-empty images.
            unsafe { img.get_unchecked(xi, yi).to_f32() }
        }
        BorderMode::Reflect101 => {
            let xi = map_index(x, img.width(), border).expect("mapped x index should exist");
            let yi = map_index(y, img.height(), border).expect("mapped y index should exist");
            // SAFETY: `map_index` returns indices in `[0, len)` for non-empty images.
            unsafe { img.get_unchecked(xi, yi).to_f32() }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{sample_bicubic, sample_bilinear, sample_nearest};
    use crate::raster::{BorderMode, Image};

    #[test]
    fn nearest_on_3x3_with_clamp_and_constant() {
        let img = Image::from_vec(
            3,
            3,
            vec![
                0u8, 1, 2, // row 0
                10, 11, 12, // row 1
                20, 21, 22, // row 2
            ],
        )
        .expect("valid image");
        let view = img.as_view();

        assert_eq!(sample_nearest(&view, 1.2, 1.6, BorderMode::Clamp), 21);
        assert_eq!(sample_nearest(&view, -2.0, 1.0, BorderMode::Clamp), 10);
        assert_eq!(sample_nearest(&view, 9.0, 9.0, BorderMode::Clamp), 22);

        assert_eq!(
            sample_nearest(&view, -0.6, 1.0, BorderMode::Constant(99u8)),
            99
        );
        assert_eq!(
            sample_nearest(&view, 0.49, 0.49, BorderMode::Constant(99u8)),
            0
        );
    }

    #[test]
    fn bilinear_on_2x2_center_and_border_modes() {
        let img = Image::from_vec(2, 2, vec![0u8, 10, 20, 30]).expect("valid image");
        let view = img.as_view();

        let center = sample_bilinear(&view, 0.5, 0.5, BorderMode::Clamp);
        assert!((center - 15.0).abs() < 1e-6);

        let neg_clamp = sample_bilinear(&view, -0.25, -0.25, BorderMode::Clamp);
        assert!((neg_clamp - 0.0).abs() < 1e-6);

        let neg_constant = sample_bilinear(&view, -0.25, -0.25, BorderMode::Constant(100u8));
        // floor-based bilinear at (-0.25, -0.25):
        // p00/p10/p01 are constant(100), p11 is image(0) -> 43.75
        assert!((neg_constant - 43.75).abs() < 1e-6);
    }

    /// 4x3 ramp where every pixel equals `10*y + x`, so any interpolation
    /// result is predictable in closed form.
    fn ramp() -> Image<u8> {
        let (w, h) = (4usize, 3usize);
        let data: Vec<u8> = (0..w * h).map(|i| (10 * (i / w) + (i % w)) as u8).collect();
        Image::from_vec(w, h, data).expect("valid image")
    }

    #[test]
    fn nearest_rounds_half_away_from_zero() {
        // `f32::round` is half-away-from-zero, so 0.5 lands on pixel 1 and
        // 1.5 on pixel 2. Pinning this stops the convention drifting.
        let img = ramp();
        let v = img.as_view();
        assert_eq!(sample_nearest(&v, 0.5, 0.0, BorderMode::Clamp), 1);
        assert_eq!(sample_nearest(&v, 1.5, 0.0, BorderMode::Clamp), 2);
        assert_eq!(sample_nearest(&v, 0.49, 0.0, BorderMode::Clamp), 0);
    }

    #[test]
    fn nearest_reflect101_mirrors_without_repeating_the_edge() {
        // Row 0 of the ramp is [0, 1, 2, 3]. Reflect101 around index 0 gives
        // the virtual sequence ... 2 1 0 1 2 3 2 1 ...
        let img = ramp();
        let v = img.as_view();
        assert_eq!(sample_nearest(&v, -1.0, 0.0, BorderMode::Reflect101), 1);
        assert_eq!(sample_nearest(&v, -2.0, 0.0, BorderMode::Reflect101), 2);
        // And around the far edge (width 4, last index 3).
        assert_eq!(sample_nearest(&v, 4.0, 0.0, BorderMode::Reflect101), 2);
        assert_eq!(sample_nearest(&v, 5.0, 0.0, BorderMode::Reflect101), 1);
    }

    #[test]
    fn bilinear_reproduces_a_linear_ramp_exactly() {
        // Bilinear interpolation is exact for functions linear in x and y, so
        // sampling the ramp anywhere inside must return 10*y + x to rounding.
        let img = ramp();
        let v = img.as_view();
        for yi in 0..21 {
            for xi in 0..31 {
                let (x, y) = (xi as f32 / 10.0, yi as f32 / 10.0);
                let got = sample_bilinear(&v, x, y, BorderMode::Clamp);
                let want = 10.0 * y + x;
                assert!(
                    (got - want).abs() < 1e-4,
                    "at ({x}, {y}): got {got}, want {want}"
                );
            }
        }
    }

    #[test]
    fn bilinear_agrees_with_nearest_at_pixel_centres() {
        let img = ramp();
        let v = img.as_view();
        for y in 0..3 {
            for x in 0..4 {
                let b = sample_bilinear(&v, x as f32, y as f32, BorderMode::Clamp);
                let n = f32::from(sample_nearest(&v, x as f32, y as f32, BorderMode::Clamp));
                assert!((b - n).abs() < 1e-6, "mismatch at ({x}, {y}): {b} vs {n}");
            }
        }
    }

    #[test]
    fn clamp_saturates_far_outside_the_image() {
        let img = ramp();
        let v = img.as_view();
        // Far out in every direction returns the corresponding corner.
        assert_eq!(sample_nearest(&v, -50.0, -50.0, BorderMode::Clamp), 0);
        assert_eq!(sample_nearest(&v, 50.0, -50.0, BorderMode::Clamp), 3);
        assert_eq!(sample_nearest(&v, -50.0, 50.0, BorderMode::Clamp), 20);
        assert_eq!(sample_nearest(&v, 50.0, 50.0, BorderMode::Clamp), 23);
        assert!((sample_bilinear(&v, -50.0, -50.0, BorderMode::Clamp) - 0.0).abs() < 1e-6);
        assert!((sample_bilinear(&v, 50.0, 50.0, BorderMode::Clamp) - 23.0).abs() < 1e-6);
    }

    #[test]
    fn constant_border_applies_outside_only() {
        let img = ramp();
        let v = img.as_view();
        assert_eq!(
            sample_nearest(&v, -1.0, 0.0, BorderMode::Constant(77u8)),
            77
        );
        assert_eq!(sample_nearest(&v, 4.0, 0.0, BorderMode::Constant(77u8)), 77);
        assert_eq!(
            sample_nearest(&v, 0.0, -1.0, BorderMode::Constant(77u8)),
            77
        );
        assert_eq!(sample_nearest(&v, 0.0, 3.0, BorderMode::Constant(77u8)), 77);
        // Just inside is unaffected.
        assert_eq!(sample_nearest(&v, 3.0, 2.0, BorderMode::Constant(77u8)), 23);
    }

    #[test]
    fn empty_image_returns_the_constant() {
        let img = Image::from_vec(0, 0, Vec::<u8>::new()).expect("valid empty image");
        let v = img.as_view();
        assert_eq!(sample_nearest(&v, 0.0, 0.0, BorderMode::Constant(5u8)), 5);
        assert!((sample_bilinear(&v, 0.0, 0.0, BorderMode::Constant(5u8)) - 5.0).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "cannot sample an empty image")]
    fn empty_image_panics_under_clamp() {
        // Documented behaviour: there is no pixel to clamp to.
        let img = Image::from_vec(0, 0, Vec::<u8>::new()).expect("valid empty image");
        let _ = sample_nearest(&img.as_view(), 0.0, 0.0, BorderMode::Clamp);
    }

    #[test]
    #[should_panic(expected = "cannot sample an empty image")]
    fn empty_image_panics_under_clamp_bilinear() {
        let img = Image::from_vec(0, 0, Vec::<u8>::new()).expect("valid empty image");
        let _ = sample_bilinear(&img.as_view(), 0.0, 0.0, BorderMode::Clamp);
    }

    #[test]
    fn single_pixel_image_is_sampled_everywhere_under_clamp() {
        // Degenerate but legal: every coordinate maps to the one pixel.
        let img = Image::from_vec(1, 1, vec![42u8]).expect("valid image");
        let v = img.as_view();
        for &(x, y) in &[(0.0f32, 0.0f32), (-3.0, 2.0), (7.5, -7.5)] {
            assert_eq!(sample_nearest(&v, x, y, BorderMode::Clamp), 42);
            assert!((sample_bilinear(&v, x, y, BorderMode::Clamp) - 42.0).abs() < 1e-6);
            assert_eq!(sample_nearest(&v, x, y, BorderMode::Reflect101), 42);
        }
    }

    /// Exact on cubics in `x` and `y`, also where the coordinate is far from the origin.
    #[test]
    fn bicubic_reproduces_cubic_polynomials() {
        let f = |x: f32, y: f32| {
            let (x, y) = ((x - 5.0) / 5.0, (y - 4.0) / 4.0);
            let (px, py) = (x * x * x - 0.5 * x * x + x, 2.0 * y * y * y + y * y - 1.0);
            100.0 + 10.0 * px * py + 3.0 * px - 7.0 * py
        };
        for shift in [0usize, 3000] {
            let img = Image::from_fn(11 + shift, 9, |x, y| f(x as f32 - shift as f32, y as f32));
            let v = img.as_view();
            for (i, j) in (0..32 * 24).map(|k| (k % 32, k / 32)) {
                // Eighths, so that the position itself is exact.
                let (x, y) = (1.0 + i as f32 / 4.0 + 0.125, 1.0 + j as f32 / 4.0);
                let got = sample_bicubic(&v, x + shift as f32, y, BorderMode::Clamp);
                assert!((got - f(x, y)).abs() < 1e-4, "({x}, {y}): {got}");
            }
        }
    }

    #[test]
    fn bicubic_returns_the_pixel_at_its_centre_and_the_border_outside() {
        let img = ramp();
        let v = img.as_view();
        for (x, y) in (0..12).map(|k| ((k % 4) as f32, (k / 4) as f32)) {
            assert_eq!(sample_bicubic(&v, x, y, BorderMode::Clamp), 10.0 * y + x);
        }
        assert_eq!(sample_bicubic(&v, -50.0, 50.0, BorderMode::Clamp), 20.0);
        assert_eq!(sample_bicubic(&v, 50.0, 1.0, BorderMode::Constant(9)), 9.0);
        assert!(sample_bicubic(&v, f32::NAN, 1.0, BorderMode::Clamp).is_nan());
    }

    /// The overshoot that the documentation states.
    #[test]
    fn bicubic_overshoots_by_the_stated_share() {
        let edge = Image::from_fn(12, 12, |x, _| if x < 6 { 0.0f32 } else { 1.0 });
        let corner = Image::from_fn(12, 12, |x, y| f32::from(x > 5 && y > 5));
        let most = |img: &Image<f32>| {
            let at = |k: usize| 5.0 + k as f32 / 100.0;
            (0..300 * 300)
                .map(|k| (at(k % 300), at(k / 300)))
                .map(|(x, y)| sample_bicubic(&img.as_view(), x, y, BorderMode::Clamp))
                .fold(0.0, f32::max)
        };
        assert!((most(&edge) - 1.064).abs() < 5e-4, "{}", most(&edge));
        assert!((most(&corner) - 1.132).abs() < 5e-4, "{}", most(&corner));
    }

    /// Halfway between the pixels of a sine of 8 px period, bilinear is off by
    /// `1 − cos(π/8)` = 7.6 % of the amplitude and the cubic by 0.9 %.
    #[test]
    fn bicubic_is_nearer_to_a_smooth_image() {
        let f = |x: f32| 100.0 + 80.0 * (x * std::f32::consts::TAU / 8.0).sin();
        let img = Image::from_fn(40, 5, |x, _| f(x as f32));
        let worst = |sample: fn(&crate::ImageView<'_, f32>, f32, f32, BorderMode<f32>) -> f32| {
            (0..320)
                .map(|k| 2.0 + k as f32 / 10.0)
                .map(|x| (sample(&img.as_view(), x, 2.0, BorderMode::Clamp) - f(x)).abs())
                .fold(0.0, f32::max)
        };
        let (linear, cubic) = (worst(sample_bilinear), worst(sample_bicubic));
        assert!(cubic < 0.12 * linear, "{cubic} against {linear}");
    }

    #[test]
    #[should_panic(expected = "cannot sample an empty image")]
    fn empty_image_panics_under_clamp_bicubic() {
        let img = Image::from_vec(0, 0, Vec::<u8>::new()).expect("valid empty image");
        let _ = sample_bicubic(&img.as_view(), 0.0, 0.0, BorderMode::Clamp);
    }
}
