//! Reading an image along a caliper: the averaged profile and the gradient at a point.

use vm_primitives::{
    BorderMode, ImageView, Pixel, Point2f, Vec2f, Vec2fExt, sample_bilinear, sample_bilinear_at,
};

use super::caliper::Input;
use super::placement::StripGeometry;

/// Fill `profile` with the mean of `across` points `point(i, s)`, `s` spread evenly over
/// `±half_width`, sampled bilinearly. Returns `false` when any point fell outside the image.
pub(super) fn fill_profile<P: Pixel>(
    profile: &mut [f32],
    img: &ImageView<'_, P>,
    half_width: f32,
    across: usize,
    border: BorderMode<f32>,
    point: impl Fn(usize, f32) -> Point2f,
) -> bool {
    let across_denom = (across.saturating_sub(1)).max(1) as f32;
    let (w, h) = (img.width() as f32, img.height() as f32);
    let border = border.map(P::from_f32_sat);
    let mut inside = true;
    for (i, out) in profile.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for j in 0..across {
            let s = if across == 1 {
                0.0
            } else {
                -half_width + 2.0 * half_width * j as f32 / across_denom
            };
            let q = point(i, s);
            if q.x < 0.0 || q.y < 0.0 || q.x > w - 1.0 || q.y > h - 1.0 {
                inside = false;
            }
            acc += sample_bilinear_at(img, q, border);
        }
        *out = acc / across as f32;
    }
    inside
}

/// [`fill_profile`] for a strip: points and bilinear weights in `f64`, the mean over the
/// lines across accumulated in `f64` and stored as `f32`.
pub(super) fn fill_strip_profile<P: Pixel>(
    profile: &mut [f32],
    img: &ImageView<'_, P>,
    g: StripGeometry,
    half_width: f32,
    across: usize,
    border: BorderMode<f32>,
) -> bool {
    let n = profile.len();
    let (wf, hf) = ((img.width() - 1) as f64, (img.height() - 1) as f64);
    let border = border.map(P::from_f32_sat);
    let mut inside = true;
    for (i, out) in profile.iter_mut().enumerate() {
        let t = g.along(i, n);
        let mut acc = 0.0f64;
        for j in 0..across {
            let o = StripGeometry::across(f64::from(half_width), j, across);
            let (x, y) = g.point(t, o);
            acc += if x >= 0.0 && y >= 0.0 && x <= wf && y <= hf {
                bilinear_inside(img, x, y)
            } else {
                inside = false;
                f64::from(sample_bilinear(img, x as f32, y as f32, border))
            };
        }
        *out = (acc / across as f64) as f32;
    }
    inside
}

/// Bilinear interpolation at a point inside `[0, w − 1] × [0, h − 1]`, in `f64`; the
/// right and bottom neighbours are clamped to the last column and row.
fn bilinear_inside<P: Pixel>(img: &ImageView<'_, P>, x: f64, y: f64) -> f64 {
    let (w, h) = (img.width(), img.height());
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (dx, dy) = (x - x0 as f64, y - y0 as f64);
    let at = |xx: usize, yy: usize| f64::from(img.row(yy)[xx].to_f32());
    (1.0 - dx) * (1.0 - dy) * at(x0, y0)
        + dx * (1.0 - dy) * at(x1, y0)
        + (1.0 - dx) * dy * at(x0, y1)
        + dx * dy * at(x1, y1)
}

/// Unit image-gradient direction at `p`, by central differences on bilinear
/// samples. `None` when the gradient is too weak to have a direction.
pub(super) fn local_gradient<P: Pixel>(input: Input<'_, P>, p: Point2f) -> Option<Vec2f> {
    let img = input.image;
    // The four bilinear probes at ±1 px can reach beyond a narrow Gaussian.
    if let Some(mask) = input.mask {
        let x = (p.x.floor() as usize).min(mask.width().checked_sub(1)?);
        let y = (p.y.floor() as usize).min(mask.height().checked_sub(1)?);
        let right = x.saturating_add(2).min(mask.width() - 1);
        let bottom = y.saturating_add(2).min(mask.height() - 1);
        if (y.saturating_sub(1)..=bottom)
            .any(|j| mask.row(j)[x.saturating_sub(1)..=right].contains(&0))
        {
            return None;
        }
    }
    let at = |x: f32, y: f32| sample_bilinear(img, x, y, BorderMode::Clamp);
    let gx = 0.5 * (at(p.x + 1.0, p.y) - at(p.x - 1.0, p.y));
    let gy = 0.5 * (at(p.x, p.y + 1.0) - at(p.x, p.y - 1.0));
    let g = Vec2f::new(gx, gy);
    (g.norm() > 1e-6).then(|| g.normalized_or_zero())
}
