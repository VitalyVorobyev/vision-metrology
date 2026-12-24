//! Refinement of a shape of five parameters over points that are assigned to its parts: the
//! core of the rectangle and the slot fit.

use nalgebra::{SMatrix, SVector, Vector2};
use vm_primitives::{Error, Point2f};

use super::uncertainty::{PACKED, Used, pack, unpack};
use super::{Fit, FitConfig, FitStatus};

/// Parts of a shape: four sides, or two sides and two ends.
pub(super) const PARTS: usize = 4;

/// Two coordinates of the centre, two lengths and an angle.
pub(super) type Params = SVector<f64, 5>;

/// Residual of a point and its derivatives by [`Params`].
pub(super) type Row = (f64, Params);

/// The points of all parts in `f64` from a common origin, so that a distant shape loses no
/// digits.
pub(super) struct Parts {
    origin: Vector2<f64>,
    points: Vec<(Vector2<f64>, usize)>,
    /// Which of the caller's points they are, counted through all parts.
    index: Vec<u32>,
}

impl Parts {
    /// `keep` lists the points to take of each part; all of them when it is `None`.
    pub(super) fn new(parts: [&[Point2f]; PARTS], keep: [Option<&[u32]>; PARTS]) -> Self {
        let to = |p: Point2f| Vector2::new(f64::from(p.x), f64::from(p.y));
        let first = parts.iter().find_map(|p| p.first()).copied();
        let origin = first.map_or_else(Vector2::zeros, to);
        let (mut points, mut index, mut base) = (Vec::new(), Vec::new(), 0u32);
        for (k, (part, keep)) in parts.into_iter().zip(keep).enumerate() {
            let mut take = |i: u32, p: Point2f| {
                points.push((to(p) - origin, k));
                index.push(base + i);
            };
            match keep {
                None => (0u32..).zip(part).for_each(|(i, &p)| take(i, p)),
                Some(keep) => keep.iter().for_each(|&i| take(i, part[i as usize])),
            }
            base += part.len() as u32;
        }
        Self {
            origin,
            points,
            index,
        }
    }

    /// `p` from the common origin.
    pub(super) fn local(&self, p: Point2f) -> Vector2<f64> {
        Vector2::new(f64::from(p.x), f64::from(p.y)) - self.origin
    }

    /// The centre held in the first two of `params`, in the coordinates of the caller.
    pub(super) fn center(&self, params: &Params) -> Point2f {
        Point2f::new(
            (self.origin.x + params[0]) as f32,
            (self.origin.y + params[1]) as f32,
        )
    }

    /// Gauss-Newton from `start`, with the weights of `cfg.loss`. `row` returns the residual of a
    /// point of a part, and `model` the shape of the final parameters.
    pub(super) fn refine<M>(
        &self,
        start: Params,
        cfg: &FitConfig,
        row: impl Fn(&Params, usize, Vector2<f64>) -> Row,
        model: impl FnOnce(&Params) -> Result<M, Error>,
    ) -> Result<Fit<M>, Error> {
        let residual = |x: &Params, &(p, part): &(Vector2<f64>, usize)| row(x, part, p).0;
        let max_resid = self
            .points
            .iter()
            .fold(0.0, |m: f64, p| m.max(residual(&start, p).abs()));
        let mut x = start;
        let mut status = FitStatus::NotConverged;
        let (mut normal, mut weight) = ([0.0; PACKED], 0.0);
        for iter in 0..cfg.max_iters {
            if cfg.settled(iter, status) {
                break;
            }
            let loss = cfg.loss.annealed(iter, max_resid as f32);
            let mut n = SMatrix::<f64, 5, 5>::zeros();
            let mut g = Params::zeros();
            let mut weights = [0.0; PARTS];
            for &(p, part) in &self.points {
                let (r, j) = row(&x, part, p);
                let w = loss.weight(r as f32);
                weights[part] += w;
                n += j * j.transpose() * w;
                g -= j * (w * r);
            }
            if weights.iter().any(|&w| w <= 0.0) {
                return Err(Error::Degenerate(
                    "fit: the robust loss leaves no point on one side",
                ));
            }
            let Some(step) = n.cholesky().map(|c| c.solve(&g)) else {
                return Err(Error::Degenerate("fit: the points do not fix the shape"));
            };
            (normal, weight) = (pack(&n), weights.iter().sum());
            x += step;
            // The angle moves the outline by its lever.
            let lever = x[2].abs() + x[3].abs();
            let moved =
                step[0].hypot(step[1]) + step[2].abs() + step[3].abs() + step[4].abs() * lever;
            let center = self.center(&x);
            let magnitude = center.x.abs() + center.y.abs();
            status = if loss == cfg.loss {
                FitStatus::after(moved, cfg.tol, f64::from(magnitude) + lever)
            } else {
                FitStatus::NotConverged
            };
            if moved < f64::from(cfg.tol) && loss == cfg.loss {
                break;
            }
        }
        let residuals = self.points.iter().map(|p| residual(&x, p) as f32);
        let used = Used::collect(cfg.loss, Some(&self.index), residuals, 5)?;
        Fit::robust(model(&x)?, status, used, (normal, 5), weight)
    }
}

/// The covariance for a point variance of 1.
pub(super) fn inverse<M>(_: &M, normal: &[f64; PACKED]) -> Option<SMatrix<f64, 5, 5>> {
    unpack::<5>(normal).cholesky().map(|c| c.inverse())
}

/// The unit vector at an angle, and the one turned from it by +90°.
pub(super) fn axes(angle: f64) -> (Vector2<f64>, Vector2<f64>) {
    let (s, c) = angle.sin_cos();
    (Vector2::new(c, s), Vector2::new(-s, c))
}

/// The error of the first part that could not be fitted alone.
pub(super) fn first_error<A, B>(
    a: &[Result<A, Error>],
    b: &[Result<B, Error>],
) -> Result<(), Error> {
    let a = a.iter().filter_map(|r| r.as_ref().err());
    let b = b.iter().filter_map(|r| r.as_ref().err());
    a.chain(b).next().map_or(Ok(()), |e| Err(e.clone()))
}
