//! The subpixel pose of a template that a correlation search has placed to the pixel.
//!
//! Two steps. A quadratic surface through the 3x3 scores around the pixel, with its cross term:
//! a parabola along each axis alone misplaces a peak that is elongated obliquely. Then
//! inverse-compositional Lucas-Kanade from there, because the peak of a sampled correlation is
//! pulled to the pixel grid. Both ignore a gain and an offset of the scene.
//!
//! How the two compare with a parabola per axis is in `docs/evidence/reduced-photographs.md`.

use nalgebra::{Matrix2, Matrix3, Matrix4, Vector2, Vector3, Vector4};
use vm_primitives::{ImageView, Pixel};

/// Furthest that either step may go, in pixels: along each axis of the peak or of the image,
/// and for a turn as the rms distance that it moves the template's pixels. The true place is
/// rarely more than 1 px from the best whole pixel, so a longer step means that the template
/// does not fix the pose.
const MAX_STEP_PX: f64 = 1.0;

/// A last step of Lucas-Kanade that is longer than this, in pixels, was no convergence. The third
/// one is mostly under 0.01 px, and a wild pixel beside the window throws it out.
const SETTLED_PX: f64 = 0.5;

/// A direction is not fixed by the template if its share of the information is below this: the
/// ratio of the curvatures of the score, or the determinant of the normal matrix relative to
/// its diagonal. That one is 1 when the regressors are independent and 0 when one follows
/// from the others, as on a single slanted edge.
const MIN_INDEPENDENCE: f64 = 1e-6;

/// A pose is fixed by the image if its standard deviation is at most this in every direction, in
/// pixels, or in rms movement of the pixels for a turn.
const MAX_SIGMA_PX: f64 = 0.15;

/// The standard deviation reported for a direction about which the image says nothing.
const UNKNOWN_SIGMA_PX: f64 = 100.0;

/// The residual counts as at least this share of the scene's contrast: `f32` rounding in an
/// image without noise is no information.
const MIN_RESIDUAL: f64 = 1e-4;

/// A direction needs this many times the energy that rounding to whole grey levels gives the
/// gradient. The rounding of an edge without noise repeats along the edge, and so does its match.
/// Values that are not whole do not show how they were rounded, so they have no such floor.
const MIN_ABOVE_ROUNDING: f64 = 4.0;

/// The gradient across a sharp edge has a part along it of up to 2%, which changes with the
/// phase of the pixels. So a direction needs more than this share of the largest energy.
const MIN_SHARE: f64 = 1e-3;

/// Error of four-point interpolation as a share of the fourth difference. It is 3/128 half way
/// between two pixels. Twice that, because it is not random: along an edge it repeats, and an
/// edge sharper than the pixels would seem fixed along itself. With it the stated deviation is
/// also that of the errors on photographs.
const INTERPOLATION_ERROR: f32 = 2.0 * 3.0 / 128.0;

/// Reach of [`slope`]: pixels on either side.
const REACH: usize = 3;

/// Border of [`Patch`]: two steps, twice a step for the corners of a turned template, which lie
/// √3 times the rms distance out, three taps, and [`REACH`].
const MARGIN: i64 = 8 + REACH as i64;

/// Where a search placed the template: its first pixel there if it were upright, and the
/// angle about its centre, in radians.
#[derive(Clone, Copy)]
pub(super) struct Placement {
    pub origin: (i64, i64),
    pub angle: f64,
}

/// What a refinement may change.
#[derive(Clone, Copy)]
pub(super) struct Free {
    pub x: bool,
    pub y: bool,
    pub angle: bool,
}

/// Move of the template's centre in pixels of the scene, and turn in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Offset {
    pub x: f64,
    pub y: f64,
    pub angle: f64,
}

/// What [`Refiner::refine`] measured.
#[derive(Clone, Copy, Debug)]
pub(super) struct Refined {
    pub offset: Offset,
    /// Of x and y in pixels and the angle in radians, in the frame of the scene. What was not
    /// free has none.
    pub covariance: Matrix3<f64>,
    /// Whether the image fixes the pose in every direction that was free.
    pub fixed: bool,
    /// Whether Lucas-Kanade stayed near the peak and came to rest. If not, the covariance is
    /// not that of the error of `offset`.
    pub settled: bool,
}

/// A template prepared for [`Refiner::refine`]. All grey values are divided by its contrast.
pub(super) struct Refiner {
    size: (usize, usize),
    /// Per pixel, row by row, each with its mean removed: the value, its x and y gradients, and
    /// its gradient along a turn, per pixel of rms movement.
    regressors: [Vec<f32>; 4],
    /// How the regressors respond to a gain, a shift and a turn.
    normal: Matrix4<f64>,
    /// Sums of the products of the regressors.
    gram: Matrix4<f64>,
    /// The same sums, each product times the square of the error of [`Patch::sample`] there.
    interpolation: Matrix4<f64>,
    /// Texture that this much of `gram` or less holds is no texture.
    rounding: f64,
    /// Rms distance of the pixels from the centre.
    radius: f64,
    contrast: f64,
}

impl Refiner {
    /// `variance` is that of `pixels`, which hold `size.0 x size.1` values and are not all equal.
    pub fn new<P: Pixel>(pixels: &[P], size: (usize, usize), variance: f64) -> Self {
        let contrast = variance.sqrt();
        let first = value(pixels[0]);
        let t: Vec<f32> = pixels
            .iter()
            .map(|&v| ((value(v) - first) / contrast) as f32)
            .collect();
        let radius = ((size.0 * size.0 + size.1 * size.1 - 2) as f64 / 12.0).sqrt();
        let mut regressors = [const { Vec::new() }; 4];
        let mut responses = [const { Vec::new() }; 4];
        for y in 0..size.1 {
            for x in 0..size.0 {
                let value = t[y * size.0 + x];
                for (all, (gx, gy)) in [
                    (&mut regressors, scharr(&t, size, x, y)),
                    (&mut responses, slope(&t, size, x, y)),
                ] {
                    let row = [value, gx, gy, turn((x, y), size, (gx, gy), radius)];
                    all.iter_mut().zip(row).for_each(|(all, v)| all.push(v));
                }
            }
        }
        for r in &mut regressors {
            let mean = r.iter().map(|&v| f64::from(v)).sum::<f64>() / r.len() as f64;
            r.iter_mut()
                .for_each(|v| *v = (f64::from(*v) - mean) as f32);
        }
        let normal = Matrix4::from_fn(|i, j| dot(&regressors[i], &responses[j]));
        let gram = Matrix4::from_fn(|i, j| dot(&regressors[i], &regressors[j]));
        let error: Vec<f32> = (0..t.len())
            .map(|i| interpolation_error(&t, size, i % size.0, i / size.0))
            .collect();
        let weighted: [Vec<f32>; 4] = std::array::from_fn(|k| {
            (regressors[k].iter().zip(&error))
                .map(|(r, e)| r * e)
                .collect()
        });
        let interpolation = Matrix4::from_fn(|i, j| dot(&weighted[i], &weighted[j]));
        // Rounding has a variance of 1/12, of which Scharr's gradient passes on the sum of its
        // squared weights.
        let whole = pixels.iter().all(|&v| value(v).fract() == 0.0);
        let passed = 2.0 * (3.0 * 3.0 + 10.0 * 10.0 + 3.0 * 3.0) / (32.0 * 32.0);
        let rounding = f64::from(whole) * pixels.len() as f64 * passed / 12.0 / variance;
        Self {
            size,
            regressors,
            normal,
            gram,
            interpolation,
            rounding: MIN_ABOVE_ROUNDING * rounding,
            radius,
            contrast,
        }
    }

    /// How far the template lies from `at`, and how well the image fixes that.
    ///
    /// First the peak of the surface through the scores there, then `iters` steps of
    /// Lucas-Kanade from it. The result is the peak if they lead further than
    /// [`MAX_STEP_PX`] away. With no steps at all, the surface is fitted once
    /// more around the first peak, which removes most of its pull to the pixel grid.
    ///
    /// # Lucas-Kanade
    /// With the pose off by `e`, `scene = gain * template + gain * e . gradient + offset` to
    /// first order. That is linear in `gain`, `gain * e` and `offset`, and every regressor
    /// belongs to the template. So the normal matrix is built once and an iteration costs one
    /// resampling of the scene and four sums. Centring the regressors removes `offset`.
    ///
    /// Two gradients serve two purposes. The equations are weighted with the smooth Scharr
    /// gradient, which is robust to noise. How they respond to `e` is the real slope of the
    /// texture, for which Scharr is too small on fine detail: with it on both sides, the steps
    /// overshoot and oscillate on sharp texture. So the normal matrix pairs the Scharr gradient
    /// with [`slope`]. That changes the speed of convergence and not the solution, where the
    /// residual vanishes.
    pub fn refine<P: Pixel>(
        &self,
        scene: &ImageView<'_, P>,
        at: Placement,
        free: Free,
        iters: u32,
    ) -> Refined {
        let patch = Patch::cut(scene, at, self.size, self.contrast);
        let mut sampled = Vec::new();
        let peak = self.peak(&patch, at.angle, Offset::default(), free, &mut sampled);
        if iters == 0 {
            let peak = self.peak(&patch, at.angle, peak, free, &mut sampled);
            return self.judged(&patch, at.angle, peak, free, &mut sampled);
        }
        let Some(inverse) = self.inverse(free) else {
            return self.judged(&patch, at.angle, peak, free, &mut sampled);
        };
        let mut p = peak;
        let mut last = 0.0;
        for _ in 0..iters {
            patch.sample(p, at.angle, self.size, &mut sampled);
            let fit = inverse * Vector4::from_fn(|k, _| dot(&self.regressors[k], &sampled));
            let gain = fit[0];
            let turn = fit[3] / (gain * self.radius);
            // Inverse-compositional update: the step is in the frame of the template.
            let angle = p.angle - turn;
            let (sin, cos) = (at.angle + angle).sin_cos();
            let (ex, ey) = (fit[1] / gain, fit[2] / gain);
            p = Offset {
                x: p.x - (cos * ex - sin * ey),
                y: p.y - (sin * ex + cos * ey),
                angle,
            };
            last = ex.hypot(ey).max((turn * self.radius).abs());
            let near = |moved: f64| moved.abs() <= MAX_STEP_PX;
            if !(gain > 0.0
                && near(p.x - peak.x)
                && near(p.y - peak.y)
                && near(p.angle * self.radius))
            {
                // Too far, or NaN.
                return Refined {
                    settled: false,
                    ..self.judged(&patch, at.angle, peak, free, &mut sampled)
                };
            }
        }
        Refined {
            settled: last <= SETTLED_PX,
            ..self.judged(&patch, at.angle, p, free, &mut sampled)
        }
    }

    /// `offset` with the covariance of a least-squares fit there.
    ///
    /// The fit solves `S . (scene - gain * template) = 0` for the regressors `S`. Noise of
    /// variance `s²` in the images moves the left side by `s² S S`, and the pose moves it by
    /// `N = S . slope`, so the covariance of the pose is `s² N⁻¹ (S S) N⁻ᵀ`. The square of
    /// [`interpolation_error`] adds to `s²` at each pixel.
    ///
    /// **The slope is that of the scene, and not of the template.** `S` holds the noise of the
    /// template. Its product with the template's own slope is large where the template holds
    /// nothing but noise, and a straight edge would seem to be fixed along itself, to a few
    /// hundredths of a pixel. The noise of the scene is another one, so there `N` is near 0.
    fn judged(
        &self,
        patch: &Patch,
        angle: f64,
        offset: Offset,
        free: Free,
        sampled: &mut Vec<f32>,
    ) -> Refined {
        let (w, h) = self.size;
        let wide = (w + 2 * REACH, h + 2 * REACH);
        patch.sample(offset, angle, wide, sampled);
        // The pixels around the window only serve the slope. A wild one there, or a NaN, counts as
        // one that is a little out of the range of the window.
        let around = |i: usize| {
            let (x, y) = (i % wide.0, i / wide.0);
            x < REACH || y < REACH || x >= w + REACH || y >= h + REACH
        };
        let (low, high) = (sampled.iter().enumerate())
            .filter(|(i, _)| !around(*i))
            .fold((f32::MAX, f32::MIN), |(low, high), (_, &v)| {
                (low.min(v), high.max(v))
            });
        let range = high - low;
        for (i, v) in sampled.iter_mut().enumerate() {
            if around(i) {
                *v = v.max(low - range).min(high + range);
            }
        }
        let mut columns = [const { Vec::new() }; 4];
        let inside = patch.inside(offset, angle, self.size);
        for y in 0..h {
            for x in 0..w {
                let at = (y + REACH) * wide.0 + x + REACH;
                let (gx, gy) = if inside(x, y) {
                    slope(sampled, wide, x + REACH, y + REACH)
                } else {
                    (0.0, 0.0)
                };
                let turn = turn((x, y), self.size, (gx, gy), self.radius);
                let row = [sampled[at], gx, gy, turn];
                columns.iter_mut().zip(row).for_each(|(all, v)| all.push(v));
            }
        }
        let n = (w * h) as f64;
        let mut response = Matrix4::from_fn(|i, j| dot(&self.regressors[i], &columns[j]));
        let gain = response[(0, 0)] / self.gram[(0, 0)];
        let scene = &columns[0];
        let contrast = dot(scene, scene) - total(scene).powi(2) / n;
        let left = contrast - gain * response[(0, 0)];
        let freedom = 2 + [free.x, free.y, free.angle]
            .map(usize::from)
            .iter()
            .sum::<usize>();
        let noise = (left / (n - freedom as f64).max(1.0)).max(MIN_RESIDUAL.powi(2) * contrast / n);
        response.column_mut(0).unscale_mut(gain);
        let free = [free.x, free.y, free.angle];
        let spread = noise * self.gram + gain * gain * self.interpolation;
        let covariance = covariance(&response, &self.gram, self.rounding, &spread, free);
        let sigma = covariance.symmetric_eigenvalues().max().sqrt();
        let (sin, cos) = (angle + offset.angle).sin_cos();
        // From the template's axes and pixels of a turn to those of the scene and radians.
        let map = Matrix3::new(cos, -sin, 0.0, sin, cos, 0.0, 0.0, 0.0, 1.0 / self.radius);
        Refined {
            offset,
            covariance: map * covariance * map.transpose(),
            settled: true,
            fixed: gain > 0.0 && sigma <= MAX_SIGMA_PX,
        }
    }

    /// The inverse of the normal matrix with what is not free left out, or `None` if it is
    /// singular. A regressor that is 0 everywhere is left out too.
    fn inverse(&self, free: Free) -> Option<Matrix4<f64>> {
        let mut normal = self.normal;
        for (k, free) in [(1, free.x), (2, free.y), (3, free.angle)] {
            if !free || normal[(k, k)] == 0.0 {
                normal.fill_row(k, 0.0);
                normal.fill_column(k, 0.0);
                normal[(k, k)] = 1.0;
            }
        }
        let independence = normal.determinant() / normal.diagonal().product();
        let inverse = normal.try_inverse()?;
        (independence > MIN_INDEPENDENCE).then(|| {
            let mut inverse = inverse;
            for (k, free) in [(1, free.x), (2, free.y), (3, free.angle)] {
                if !free {
                    inverse[(k, k)] = 0.0;
                }
            }
            inverse
        })
    }

    /// The maximum of the quadratic surface through the nine scores one pixel around `from`,
    /// along the template's own axes. A direction along which it has no maximum is left alone.
    fn peak(
        &self,
        patch: &Patch,
        angle: f64,
        from: Offset,
        free: Free,
        sampled: &mut Vec<f32>,
    ) -> Offset {
        let (w, h) = self.size;
        // One pixel more on every side holds all nine windows.
        patch.sample(from, angle, (w + 2, h + 2), sampled);
        // The sum and the sum of squares of each row, for the three windows along it, which share
        // all but their ends.
        let rows: Vec<[(f64, f64); 3]> = sampled
            .chunks_exact(w + 2)
            .map(|row| {
                let next = |(sum, squares): (f64, f64), x: usize| {
                    let (old, new) = (f64::from(row[x]), f64::from(row[x + w]));
                    (sum + new - old, squares + new * new - old * old)
                };
                let first = (total(&row[..w]), dot(&row[..w], &row[..w]));
                let second = next(first, 0);
                [first, second, next(second, 1)]
            })
            .collect();
        let score = |x: usize, y: usize| {
            let (sum, squares) = rows[y..y + h]
                .iter()
                .fold((0.0, 0.0), |a, r| (a.0 + r[x].0, a.1 + r[x].1));
            let product: f64 = self.regressors[0]
                .chunks_exact(w)
                .zip(sampled.chunks_exact(w + 2).skip(y))
                .map(|(t, s)| dot(&s[x..x + w], t))
                .sum();
            product / (squares - sum * sum / (w * h) as f64).sqrt()
        };
        let s: [[f64; 3]; 3] = std::array::from_fn(|y| std::array::from_fn(|x| score(x, y)));
        let along = |a: f64, b: f64, c: f64| (0.5 * (c - a), a - 2.0 * b + c);
        let (gx, xx) = along(s[1][0], s[1][1], s[1][2]);
        let (gy, yy) = along(s[0][1], s[1][1], s[2][1]);
        let xy = 0.25 * (s[2][2] - s[2][0] - s[0][2] + s[0][0]);
        // A held axis is an axis of the scene, and is held only while the angle is 0.
        let (fx, fy) = (f64::from(free.x), f64::from(free.y));
        let hessian = Matrix2::new(xx * fx, xy * fx * fy, xy * fx * fy, yy * fy);
        let gradient = Vector2::new(gx * fx, gy * fy);
        if !hessian.iter().chain(&gradient).all(|v| v.is_finite()) {
            return from;
        }
        let eigen = hessian.symmetric_eigen();
        let steepest = eigen.eigenvalues.min();
        let mut step = Vector2::zeros();
        for (curvature, axis) in eigen
            .eigenvalues
            .iter()
            .zip(eigen.eigenvectors.column_iter())
        {
            if steepest < 0.0 && *curvature < MIN_INDEPENDENCE * steepest {
                let reach = -gradient.dot(&axis) / curvature;
                step += axis * reach.clamp(-MAX_STEP_PX, MAX_STEP_PX);
            }
        }
        let (sin, cos) = angle.sin_cos();
        Offset {
            x: from.x + cos * step.x - sin * step.y,
            y: from.y + sin * step.x + cos * step.y,
            angle: from.angle,
        }
    }
}

/// The covariance of the free ones of `(x, y, turn)`, all in pixels, with the gain eliminated.
/// `response[(i, j)]` is how equation `i` answers to a unit of the gain or the pose, `gram` the
/// texture that the equations hold, and `spread` the covariance of their errors. Directions in
/// which `gram` holds no more than `rounding` count for nothing.
///
/// A direction without information, or whose response has the sign of a minimum of the score, has
/// a standard deviation of [`UNKNOWN_SIGMA_PX`].
fn covariance(
    response: &Matrix4<f64>,
    gram: &Matrix4<f64>,
    rounding: f64,
    spread: &Matrix4<f64>,
    free: [bool; 3],
) -> Matrix3<f64> {
    let nothing =
        Matrix3::from_diagonal(&free.map(|f| f64::from(f) * UNKNOWN_SIGMA_PX.powi(2)).into());
    let share = |k: usize| response[(k, 0)] / response[(0, 0)];
    let is_free = |i: usize, j: usize| f64::from(free[i] && free[j]);
    let b = Matrix3::from_fn(|i, j| {
        is_free(i, j) * (response[(i + 1, j + 1)] - share(i + 1) * response[(0, j + 1)])
    });
    let without_gain = |m: &Matrix4<f64>| {
        Matrix3::from_fn(|i, j| {
            let (a, c) = (share(i + 1), share(j + 1));
            let (i, j) = (i + 1, j + 1);
            is_free(i - 1, j - 1) * (m[(i, j)] - a * m[(0, j)] - c * m[(i, 0)] + a * c * m[(0, 0)])
        })
    };
    let (g, spread) = (without_gain(gram), without_gain(spread));
    let b = 0.5 * (b + b.transpose());
    let finite = |m: &Matrix3<f64>| m.iter().all(|v| v.is_finite());
    if !(finite(&b) && finite(&g) && finite(&spread)) {
        return nothing;
    }
    let mut b = b.symmetric_eigen();
    b.eigenvalues.apply(|v| *v = v.max(0.0));
    let b = b.recompose();
    // Only the directions of the equations that hold texture.
    let g = g.symmetric_eigen();
    let least = rounding.max(MIN_SHARE * g.eigenvalues.max());
    let mut textured = Matrix3::zeros();
    for (energy, axis) in g.eigenvalues.iter().zip(g.eigenvectors.column_iter()) {
        if *energy > least {
            textured += axis * axis.transpose();
        }
    }
    let rest = Matrix3::identity() - textured;
    let spread = textured * spread * textured + rest * spread.trace();
    // The spread is 0 only where the scene is flat under the template.
    let Some(weight) = spread.try_inverse() else {
        return nothing;
    };
    let information = b * textured * weight * textured * b;
    if !finite(&information) {
        return nothing;
    }
    let information = (0.5 * (information + information.transpose())).symmetric_eigen();
    let mut covariance = Matrix3::zeros();
    for (value, axis) in
        (information.eigenvalues.iter()).zip(information.eigenvectors.column_iter())
    {
        let axis = Vector3::from_fn(|k, _| axis[k] * f64::from(free[k]));
        covariance += axis * axis.transpose() / value.max(UNKNOWN_SIGMA_PX.powi(-2));
    }
    covariance
}

/// The error to expect of [`Patch::sample`] at a pixel of the template.
fn interpolation_error(tpl: &[f32], (tw, th): (usize, usize), x: usize, y: usize) -> f32 {
    let fourth = |at: usize, len: usize, value: &dyn Fn(usize) -> f32| {
        let t = |d: isize| value(at.saturating_add_signed(d).min(len - 1));
        t(-2) - 4.0 * t(-1) + 6.0 * t(0) - 4.0 * t(1) + t(2)
    };
    let along_x = fourth(x, tw, &|x| tpl[y * tw + x]);
    let along_y = fourth(y, th, &|y| tpl[y * tw + x]);
    INTERPOLATION_ERROR * along_x.hypot(along_y)
}

/// The gradient along a turn, per pixel of rms movement: a turn moves the pixel at `(u, v)`
/// from the centre by `(-v, u)` per radian.
fn turn((x, y): (usize, usize), size: (usize, usize), (gx, gy): (f32, f32), radius: f64) -> f32 {
    let (u, v) = (x as f64 - half(size.0), y as f64 - half(size.1));
    ((f64::from(gy) * u - f64::from(gx) * v) / radius) as f32
}

fn value<P: Pixel>(v: P) -> f64 {
    f64::from(v.to_f32())
}

/// The centre of `n` pixels.
fn half(n: usize) -> f64 {
    0.5 * (n as f64 - 1.0)
}

/// The part of a scene under a template and around it, the border pixels repeated outside.
struct Patch {
    data: Vec<f32>,
    width: usize,
    /// The template's centre at the start.
    centre: (f64, f64),
    /// The first and the last pixel of the scene, in x and in y.
    scene: [(f64, f64); 2],
}

impl Patch {
    fn cut<P: Pixel>(
        scene: &ImageView<'_, P>,
        at: Placement,
        (w, h): (usize, usize),
        contrast: f64,
    ) -> Self {
        let (sin, cos) = at.angle.sin_cos();
        let (sin, cos) = (sin.abs(), cos.abs());
        let (hw, hh) = (half(w), half(h));
        // From the upright template's first pixel to the turned one's.
        let left = (cos * hw + sin * hh - hw).ceil() as i64 + MARGIN;
        let top = (sin * hw + cos * hh - hh).ceil() as i64 + MARGIN;
        let taps = |first: i64, count: i64, len: usize| -> Vec<usize> {
            (first..first + count)
                .map(|i| i.clamp(0, len as i64 - 1) as usize)
                .collect()
        };
        let xs = taps(at.origin.0 - left, w as i64 + 2 * left, scene.width());
        let ys = taps(at.origin.1 - top, h as i64 + 2 * top, scene.height());
        // An offset taken off first keeps the digits of a small contrast.
        let middle = value(scene.row(ys[ys.len() / 2])[xs[xs.len() / 2]]);
        let mut data = Vec::with_capacity(xs.len() * ys.len());
        for &y in &ys {
            let row = scene.row(y);
            data.extend(
                xs.iter()
                    .map(|&x| ((value(row[x]) - middle) / contrast) as f32),
            );
        }
        Self {
            data,
            width: xs.len(),
            centre: (left as f64 + hw, top as f64 + hh),
            scene: [
                (at.origin.0 - left, scene.width()),
                (at.origin.1 - top, scene.height()),
            ]
            .map(|(first, len)| (-first as f64, (len as i64 - 1 - first) as f64)),
        }
    }

    /// Whether the slope at pixel `(x, y)` of the template there is that of the scene. Next to
    /// the image edge it is that of the repeated border, which follows the template.
    fn inside(
        &self,
        offset: Offset,
        angle: f64,
        size: (usize, usize),
    ) -> impl Fn(usize, usize) -> bool {
        let (cx, cy) = (self.centre.0 + offset.x, self.centre.1 + offset.y);
        let (sin, cos) = (angle + offset.angle).sin_cos();
        let reach = REACH as f64 * (sin.abs() + cos.abs());
        let within =
            move |v: f64, (first, last): (f64, f64)| v - reach >= first && v + reach <= last;
        let scene = self.scene;
        move |x, y| {
            let (u, v) = (x as f64 - half(size.0), y as f64 - half(size.1));
            within(cx + cos * u - sin * v, scene[0]) && within(cy + sin * u + cos * v, scene[1])
        }
    }

    /// The patch on a grid of `w x h` pixels about the template's centre, moved by `offset` and
    /// turned by `angle` besides, with four-point Lagrange interpolation.
    ///
    /// The error of bilinear interpolation, and of Catmull-Rom, has a third-order term that is
    /// odd in the fraction of the shift. It pulls the refined shift by up to 0.015 px on fine
    /// texture; these weights have no such term.
    fn sample(&self, offset: Offset, angle: f64, (w, h): (usize, usize), out: &mut Vec<f32>) {
        out.clear();
        let (cx, cy) = (self.centre.0 + offset.x, self.centre.1 + offset.y);
        let (sin, cos) = (angle + offset.angle).sin_cos();
        let (hw, hh) = (half(w), half(h));
        // The first of the four taps lies one pixel before the base pixel.
        let split = |v: f64| {
            let base = v.floor();
            (base as usize - 1, lagrange((v - base) as f32))
        };
        if sin == 0.0 && cos == 1.0 {
            // One fraction for all pixels: rows first, then columns.
            let ((x0, wx), (y0, wy)) = (split(cx - hw), split(cy - hh));
            let rows: Vec<f32> = (y0..y0 + h + 3)
                .flat_map(|y| {
                    let row = &self.data[y * self.width + x0..][..w + 3];
                    row.windows(4).map(|t| blend(wx, [t[0], t[1], t[2], t[3]]))
                })
                .collect();
            for y in 0..h {
                let [a, b, c, d] = [0, 1, 2, 3].map(|k| &rows[(y + k) * w..][..w]);
                out.extend((0..w).map(|x| blend(wy, [a[x], b[x], c[x], d[x]])));
            }
            return;
        }
        for y in 0..h {
            let v = y as f64 - hh;
            let (row_x, row_y) = (cx - cos * hw - sin * v, cy - sin * hw + cos * v);
            out.extend((0..w).map(|x| {
                let ((x0, wx), (y0, wy)) =
                    (split(row_x + cos * x as f64), split(row_y + sin * x as f64));
                let rows = [0, 1, 2, 3].map(|k| {
                    let t = &self.data[(y0 + k) * self.width + x0..][..4];
                    blend(wx, [t[0], t[1], t[2], t[3]])
                });
                blend(wy, rows)
            }));
        }
    }
}

/// Weights of the pixels at -1, 0, 1 and 2 for the value at `f`, from 0 to 1.
pub(super) fn lagrange(f: f32) -> [f32; 4] {
    [
        -f * (1.0 - f) * (2.0 - f) / 6.0,
        (1.0 + f) * (1.0 - f) * (2.0 - f) / 2.0,
        (1.0 + f) * f * (2.0 - f) / 2.0,
        -(1.0 + f) * f * (1.0 - f) / 6.0,
    ]
}

/// The derivative of [`lagrange`] by `f`.
pub(super) fn lagrange_slope(f: f32) -> [f32; 4] {
    [
        (-3.0 * f * f + 6.0 * f - 2.0) / 6.0,
        (3.0 * f * f - 4.0 * f - 1.0) / 2.0,
        (-3.0 * f * f + 2.0 * f + 2.0) / 2.0,
        (3.0 * f * f - 1.0) / 6.0,
    ]
}

fn blend(w: [f32; 4], v: [f32; 4]) -> f32 {
    v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + v[3] * w[3]
}

/// Sum of the products in `f64`, in lanes that the compiler can vectorize.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    const LANES: usize = 8;
    let mut sums = [0.0f64; LANES];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let rest: f64 = (a_rest.iter().zip(b_rest))
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    for (a, b) in a.iter().zip(b) {
        for k in 0..LANES {
            sums[k] += f64::from(a[k]) * f64::from(b[k]);
        }
    }
    sums.iter().sum::<f64>() + rest
}

fn total(a: &[f32]) -> f64 {
    a.iter().map(|&v| f64::from(v)).sum()
}

/// Derivative of the template at pixel `(x, y)` in grey levels per pixel, by
/// the 7-point central difference, clamped at the window border. For periods
/// of 4 px and longer it is at most 7% low, where Scharr's is up to 36% low.
fn slope(tpl: &[f32], (tw, th): (usize, usize), x: usize, y: usize) -> (f32, f32) {
    const WEIGHTS: [f32; 3] = [3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0];

    let at = |x: usize, y: usize| tpl[y * tw + x];
    let (mut dx, mut dy) = (0.0, 0.0);
    for (k, w) in (1..).zip(WEIGHTS) {
        dx += w * (at((x + k).min(tw - 1), y) - at(x.saturating_sub(k), y));
        dy += w * (at(x, (y + k).min(th - 1)) - at(x, y.saturating_sub(k)));
    }
    (dx, dy)
}

/// The same by the 3x3 Scharr kernel, the one of `vm_primitives::edge`, which is private there.
pub(super) fn scharr(tpl: &[f32], (tw, th): (usize, usize), x: usize, y: usize) -> (f32, f32) {
    /// Response of the kernel to a ramp of one grey level per pixel.
    const RAMP_GAIN: f32 = 32.0;

    let (xs, ys) = (
        [x.saturating_sub(1), x, (x + 1).min(tw - 1)],
        [y.saturating_sub(1), y, (y + 1).min(th - 1)],
    );
    let at = |i: usize, j: usize| tpl[ys[j] * tw + xs[i]];
    let smooth = |a: f32, b: f32, c: f32| 3.0 * a + 10.0 * b + 3.0 * c;
    let gx = smooth(at(2, 0), at(2, 1), at(2, 2)) - smooth(at(0, 0), at(0, 1), at(0, 2));
    let gy = smooth(at(0, 2), at(1, 2), at(2, 2)) - smooth(at(0, 0), at(1, 0), at(2, 0));
    (gx / RAMP_GAIN, gy / RAMP_GAIN)
}

#[cfg(test)]
mod tests {
    use super::turn;

    #[test]
    fn a_turn_moves_the_pixels_about_the_centre_of_the_template() {
        let at = |pixel, gradient| turn(pixel, (5, 3), gradient, 2.0);
        assert_eq!(at((2, 1), (1.0, 1.0)), 0.0);
        assert_eq!(at((4, 1), (3.0, 1.0)), 1.0);
        assert_eq!(at((2, 2), (1.0, 3.0)), -0.5);
    }
}
