//! A rectangle fitted to the points of its four sides at once.

use nalgebra::Vector2;
use vm_primitives::{Error, Line2f, OrientedRect2f, Point2f, Vec2f};

use super::joint::{Params, Parts, Row, axes, first_error};
use super::{Fit, FitConfig, fit_line};

/// What [`fit_rect`] found: the rectangle, and each side alone.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RectFit {
    /// The rectangle through all points. An error when a side could not be fitted, or when the
    /// points do not run around a rectangle.
    ///
    /// `inliers` counts through the points of all sides, side 0 first.
    pub rect: Result<Fit<OrientedRect2f>, Error>,
    /// Each side fitted alone, or why not. A side at an angle to the rectangle is a corner that
    /// is not square.
    pub sides: [Result<Fit<Line2f>, Error>; 4],
}

/// Fit a rectangle to points whose side is known, with four right angles.
///
/// `sides[k]` holds the points of side `k` as [`OrientedRect2f`] numbers them: starting
/// anywhere, and going around in the sense from +x to +y. All points share one centre, one angle
/// and two sizes, in one least-squares problem over their distances from the sides, so a short
/// side takes its direction from the long ones. The distance is from the infinite side: leave
/// out points near the corners.
///
/// Each side is also fitted alone, with the same settings. That is where a missing side or a
/// corner that is not square shows; the rectangle only answers with larger residuals. With a
/// side missing there is no rectangle, and the other sides are still there.
///
/// With [`FitConfig::ransac`], each side finds its own consensus and needs
/// [`RansacConfig::min_inliers`](super::RansacConfig::min_inliers) points.
///
/// # Errors
/// [`Error::InvalidConfig`] for a setting that no fit accepts. Points that give no rectangle are
/// an error in [`RectFit::rect`].
///
/// # Example
/// ```
/// use vision_metrology::fit::{FitConfig, fit_rect};
/// use vision_metrology::{OrientedRect2f, Point2f, Vec2f};
///
/// let truth = OrientedRect2f {
///     center: Point2f::new(100.0, 80.0),
///     half_size: Vec2f::new(40.0, 15.0),
///     angle: 0.3,
/// };
/// // Points at 20 to 80 % of each side, which runs from corner k - 1 to corner k.
/// let corners = truth.corners();
/// let sides: Vec<Vec<Point2f>> = (0..4)
///     .map(|k| {
///         let (a, b) = (corners[(k + 3) % 4], corners[k]);
///         (0..7).map(|i| a + (b - a) * (0.2 + 0.1 * i as f32)).collect()
///     })
///     .collect();
///
/// let found = fit_rect([&sides[0], &sides[1], &sides[2], &sides[3]], &FitConfig::default())?;
/// let rect = found.rect?;
/// assert!((rect.model.half_size - truth.half_size).norm() < 1e-3);
/// assert!((rect.model.angle - truth.angle).abs() < 1e-4);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn fit_rect(sides: [&[Point2f]; 4], cfg: &FitConfig) -> Result<RectFit, Error> {
    cfg.validate()?;
    let fits = sides.map(|s| fit_line(s, cfg));
    let rect = joint(sides, &fits, cfg);
    Ok(RectFit { rect, sides: fits })
}

fn joint(
    sides: [&[Point2f]; 4],
    fits: &[Result<Fit<Line2f>, Error>; 4],
    cfg: &FitConfig,
) -> Result<Fit<OrientedRect2f>, Error> {
    first_error::<_, ()>(fits, &[])?;
    let [Ok(a), Ok(b), Ok(c), Ok(d)] = fits else {
        return Err(Error::Degenerate("rectangle fit: a side is missing"));
    };
    let fits = [a, b, c, d];
    let keep = fits.map(|f| cfg.ransac.is_some().then_some(f.inliers.as_slice()));
    let parts = Parts::new(sides, keep);
    let start = start(fits, &parts)?;
    parts.refine(start, cfg, row, |x| {
        let (hx, hy) = (x[2] as f32, x[3] as f32);
        if !(hx > 0.0 && hy > 0.0) {
            return Err(NOT_AROUND);
        }
        Ok(OrientedRect2f {
            center: parts.center(x),
            half_size: Vec2f::new(hx, hy),
            angle: vm_primitives::wrap_angle(x[4] as f32),
        })
    })
}

const NOT_AROUND: Error =
    Error::Degenerate("rectangle fit: the sides do not run around from +x to +y");

/// Centre, half sizes and angle from the four lines.
fn start(sides: [&Fit<Line2f>; 4], parts: &Parts) -> Result<Params, Error> {
    let p = sides.map(|s| parts.local(s.model.p));
    let (across, up) = (p[0] - p[2], p[1] - p[3]);
    let area = across.perp(&up);
    if area.is_nan() || area <= 0.0 {
        return Err(NOT_AROUND);
    }
    // Where each side runs, as far as the middles of the others tell.
    let runs = [up, -across, -up, across];
    let mut u = Vector2::zeros();
    for ((side, run), k) in sides.into_iter().zip(runs).zip(0..) {
        let dir = Vector2::new(f64::from(side.model.dir.x), f64::from(side.model.dir.y));
        let dir = if dir.dot(&run) < 0.0 { -dir } else { dir };
        // Its outward normal, turned back by k quarters.
        let normal = Vector2::new(dir.y, -dir.x);
        let turned = match k {
            0 => normal,
            1 => Vector2::new(normal.y, -normal.x),
            2 => -normal,
            _ => Vector2::new(-normal.y, normal.x),
        };
        // The precision of its angle.
        let (lo, hi) = side.extent();
        u += turned * ((hi - lo).powi(2) * side.n_used as f64);
    }
    let angle = u.y.atan2(u.x);
    let (u, v) = axes(angle);
    let (e, w, n, s) = (u.dot(&p[0]), u.dot(&p[2]), v.dot(&p[1]), v.dot(&p[3]));
    let center = u * (0.5 * (e + w)) + v * (0.5 * (n + s));
    Ok(Params::from([
        center.x,
        center.y,
        0.5 * (e - w),
        0.5 * (n - s),
        angle,
    ]))
}

fn row(x: &Params, side: usize, p: Vector2<f64>) -> Row {
    let (u, v) = axes(x[4]);
    let normal = [u, v, -u, -v][side];
    let d = p - Vector2::new(x[0], x[1]);
    let along = Vector2::new(-normal.y, normal.x).dot(&d);
    let (size, dx, dy) = if side.is_multiple_of(2) {
        (x[2], -1.0, 0.0)
    } else {
        (x[3], 0.0, -1.0)
    };
    (
        normal.dot(&d) - size,
        Params::from([-normal.x, -normal.y, dx, dy, along]),
    )
}
