//! The covariance of a fitted primitive: what a fit keeps for it, and how it is read.

use nalgebra::{Matrix2, Matrix3, SMatrix};
use vm_primitives::{Circle2f, Ellipse2f, Error, Line2f, OrientedRect2f, Point2f, Slot2f};

use super::{Fit, FitStatus, RobustLoss};

/// Entries of the upper triangle of the largest matrix kept, 5×5, row by row.
pub(crate) const PACKED: usize = 15;

/// What a [`Fit`] keeps to state its covariance. Nothing is inverted before somebody asks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Evidence {
    matrix: Matrix,
    /// The variance of one point, in squared units of the points.
    variance: Option<f64>,
    /// Where the points used begin and end along a line, from its point `p`.
    extent: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Matrix {
    /// A fit that did not converge, or states its covariance elsewhere.
    None,
    /// The normal equations at the final weights, as the fitter of the model packs them.
    Normal([f64; PACKED]),
    /// The covariance itself, packed.
    Covariance([f64; PACKED]),
}

impl Evidence {
    pub(crate) const NONE: Self = Self {
        matrix: Matrix::None,
        variance: None,
        extent: [0.0; 2],
    };

    /// Of a fit of `params` parameters to `n` points with this mean squared residual, which for
    /// a robust loss is [`Used::mean_sq`].
    #[inline]
    pub(crate) fn new(
        status: FitStatus,
        normal: [f64; PACKED],
        (n, params): (usize, usize),
        mean_sq: f64,
    ) -> Self {
        let variance = (n > params).then(|| mean_sq * n as f64 / (n - params) as f64);
        Self {
            matrix: if status == FitStatus::Converged {
                Matrix::Normal(normal)
            } else {
                Matrix::None
            },
            // NaN and infinity say that there is none.
            variance: variance.filter(|v| v.is_finite()),
            extent: [0.0; 2],
        }
    }

    /// `invert` turns the packed normal equations into the covariance for a point variance of 1.
    fn covariance<const P: usize>(
        &self,
        invert: impl Fn(&[f64; PACKED]) -> Option<SMatrix<f64, P, P>>,
    ) -> Option<SMatrix<f64, P, P>> {
        let variance = self.variance?;
        let unit = match &self.matrix {
            Matrix::None => return None,
            Matrix::Normal(n) => invert(n)?,
            Matrix::Covariance(c) => unpack(c),
        };
        // An undetermined parameter stays so when the points have no noise.
        let scale = |u: f64| if u.is_infinite() { u } else { u * variance };
        Some(unit.map(scale)).filter(|c| c.iter().all(|v| !v.is_nan()))
    }
}

pub(super) fn pack<const P: usize>(m: &SMatrix<f64, P, P>) -> [f64; PACKED] {
    let mut out = [0.0; PACKED];
    let mut k = 0;
    for i in 0..P {
        for j in i..P {
            out[k] = m[(i, j)];
            k += 1;
        }
    }
    out
}

pub(super) fn unpack<const P: usize>(packed: &[f64; PACKED]) -> SMatrix<f64, P, P> {
    SMatrix::from_fn(|i, j| {
        let (i, j) = (i.min(j), i.max(j));
        packed[i * P - i * (i + 1) / 2 + j]
    })
}

/// The points that a robust fit used, with the sums of their residuals `r` at the final model.
///
/// A point of weight zero took no part in the fit, and counts nowhere.
pub(super) struct Used {
    /// Indices into the input, ascending.
    pub(super) inliers: Vec<u32>,
    pub(super) sum_sq: f64,
    pub(super) max_dev: f32,
    influence: Influence,
}

/// `Σψ²`, `Σψ′` and `Σψ′²` over residuals, with the influence `ψ = w·r` of a loss.
#[derive(Default)]
pub(super) struct Influence {
    pub(super) square: f64,
    pub(super) slope: f64,
    pub(super) slope_sq: f64,
}

impl Influence {
    /// The mean squared residual that turns the inverse of the weighted normal equations
    /// `N = Σ w J Jᵀ` into the covariance of an M-estimator: `K · Σw · Σψ² / (Σψ′)²`, with
    /// Huber's factor `K = 1 + p/n · var(ψ′) / mean(ψ′)²` for few residuals. The weighted
    /// residuals would ignore that the loss made them smaller.
    ///
    /// `weight` is the `Σw` of those equations, `n` the number of residuals and `params` the size
    /// `p` of the equations. NaN when the loss cuts so deep into the noise that there is none.
    pub(super) fn mean_sq(&self, weight: f64, n: usize, params: usize) -> f64 {
        let (n, slope) = (n as f64, self.slope);
        if slope > 0.0 {
            let spread = n * self.slope_sq / (slope * slope) - 1.0;
            let k = 1.0 + params as f64 / n * spread;
            k * weight * self.square / (slope * slope)
        } else {
            f64::NAN
        }
    }
}

impl Used {
    /// `residuals` runs parallel to `consensus`, or to the whole input when there is none. An
    /// error when fewer points have a weight than the `need` that determine the model.
    pub(super) fn collect(
        loss: RobustLoss,
        consensus: Option<&[u32]>,
        residuals: impl ExactSizeIterator<Item = f32>,
        need: usize,
    ) -> Result<Self, Error> {
        // One loop per loss: its match and its constant leave the loop.
        let influence = |r| {
            let w = loss.weight(r);
            (w, loss.slope(w))
        };
        let mut used = match loss {
            RobustLoss::None => Self::sum(residuals, influence),
            RobustLoss::Huber { .. } => Self::sum(residuals, influence),
            RobustLoss::Tukey { .. } => Self::sum(residuals, influence),
        };
        if used.inliers.len() < need {
            return Err(Error::Degenerate(
                "fit: the robust loss leaves fewer points than the model needs",
            ));
        }
        if let Some(consensus) = consensus {
            for i in &mut used.inliers {
                *i = consensus[*i as usize];
            }
        }
        Ok(used)
    }

    /// `influence` returns the weight and the slope `ψ′` for a residual.
    fn sum(
        residuals: impl ExactSizeIterator<Item = f32>,
        influence: impl Fn(f32) -> (f64, f64),
    ) -> Self {
        let mut inliers = vec![0u32; residuals.len()];
        let mut n = 0;
        let (mut sum_sq, mut max_sq) = (0.0f64, 0.0f64);
        let (mut square, mut slope, mut slope_sq) = (0.0f64, 0.0f64, 0.0f64);
        for (i, r) in (0u32..).zip(residuals) {
            let r = r.abs();
            let (w, s) = influence(r);
            let taken = w > 0.0;
            // Written always and kept when taken: no branch.
            if let Some(slot) = inliers.get_mut(n) {
                *slot = i;
            }
            n += usize::from(taken);
            let sq = f64::from(r) * f64::from(r);
            let sq = if taken { sq } else { 0.0 };
            sum_sq += sq;
            max_sq = if sq > max_sq { sq } else { max_sq };
            square += w * w * sq;
            slope += s;
            slope_sq += s * s;
        }
        inliers.truncate(n);
        Self {
            inliers,
            sum_sq,
            // Exact: the square of an `f32` fits an `f64`.
            max_dev: max_sq.sqrt() as f32,
            influence: Influence {
                square,
                slope,
                slope_sq,
            },
        }
    }

    /// [`Influence::mean_sq`] over the points used.
    pub(super) fn mean_sq(&self, weight: f64, params: usize) -> f64 {
        self.influence.mean_sq(weight, self.inliers.len(), params)
    }
}

/// The span of `pts` along `line`, from its point `p`.
pub(super) fn extent(line: &Line2f, pts: &[Point2f]) -> [f32; 2] {
    // An `f32` as an integer of the same order, and back. Unlike a float minimum, an integer
    // one vectorises, and every plain line fit pays for this pass.
    let key = |bits: i32| bits ^ ((bits >> 31) & i32::MAX);
    let (lo, hi) = pts.iter().fold((i32::MAX, i32::MIN), |(lo, hi), q| {
        let t = (q.x - line.p.x) * line.dir.x + (q.y - line.p.y) * line.dir.y;
        let t = key(t.to_bits().cast_signed());
        (lo.min(t), hi.max(t))
    });
    [lo, hi].map(|t| f32::from_bits(key(t).cast_unsigned()))
}

macro_rules! with_covariance {
    ($model:ty, $matrix:ty, $invert:expr, $(#[$doc:meta])+) => {
        impl Fit<$model> {
            $(#[$doc])+
            ///
            /// It describes random errors of the points that are independent from point to point,
            /// to first order. The size of those errors is taken from the residuals, with
            /// `n_used` less the number of parameters as the degrees of freedom, and corrected for
            /// what a robust loss does to them; or from
            /// [`with_point_sigma`](Self::with_point_sigma).
            ///
            /// **It does not cover bias**: an edge that every caliper reads 0.1 px too far out, or
            /// a part that does not have this shape. **It is too small when neighbouring points
            /// share pixels**: by a factor of 1.1 when calipers stand side by side, 1.6 when they
            /// overlap by half their width, and 2.5 when by three quarters. Leave a gap of a
            /// third of the width, or two pixels, between them.
            ///
            /// With outliers among few points a robust fit now and then keeps one of them and lands
            /// far off, and nothing in this matrix shows it. It happens to fewer than one fit in a
            /// hundred for a half circle through 10 points of which 2 are outliers, but to one in ten
            /// for an ellipse through 12 points on two thirds of it. Look at `max_dev` and `n_used`,
            /// or use more points.
            ///
            /// `None` when the fit did not converge, when it used no more points than it has
            /// parameters, or when a Tukey radius lies inside the noise.
            pub fn covariance(&self) -> Option<$matrix> {
                self.evidence.covariance(|n| $invert(&self.model, n))
            }

            /// The standard deviation of one point across the shape, in the units of the points,
            /// that [`covariance`](Self::covariance) uses.
            pub fn point_sigma(&self) -> Option<f64> {
                self.evidence.variance.map(f64::sqrt)
            }

            /// The same fit with the standard deviation of one point known, in the units of the
            /// points, instead of estimated from the residuals.
            ///
            /// Use it for a fit through few points, whose residuals say little about their
            /// noise: through three points on a circle they are zero.
            ///
            /// # Errors
            /// [`Error::InvalidConfig`] for a negative or non-finite `sigma`.
            pub fn with_point_sigma(mut self, sigma: f64) -> Result<Self, Error> {
                if !(sigma.is_finite() && sigma >= 0.0) {
                    return Err(Error::InvalidConfig(
                        "fit: the point sigma must be finite and not negative",
                    ));
                }
                self.evidence.variance = Some(sigma * sigma);
                Ok(self)
            }
        }
    };
}

with_covariance! {
    Line2f, Matrix2<f64>, super::line::inverse,
    /// Covariance of `(angle, offset)`: the direction of the line in radians, and its
    /// displacement along its normal at `model.p`, the centroid of the points used. There the
    /// two are independent. At the distance `t` along the line, the variance across it is
    /// `offset + t² · angle`.
}
with_covariance! {
    Circle2f, Matrix3<f64>, super::circle::inverse,
    /// Covariance of `(cx, cy, r)`, in squared units of the points.
    ///
    /// On an arc the centre and the radius move together, so read the uncertainty of an edge
    /// position from the whole matrix. When the standard deviation of the radius exceeds
    /// about a tenth of the arc's sagitta, the errors are no longer normal and the matrix is
    /// only a guide.
}
with_covariance! {
    Ellipse2f, SMatrix<f64, 5, 5>, super::ellipse::inverse,
    /// Covariance of `(cx, cy, a, b, angle)`: the centre, the semi-major and the semi-minor
    /// axis, and the direction of the major axis in radians.
    ///
    /// A circle has no major axis. For equal axes the variance of the angle is infinite and its
    /// covariances are 0; the rest of the matrix holds. When the axes differ by less than
    /// about three of their standard deviations, the angle is not measured, and `a` comes out too
    /// large and `b` too small because the longer one is called `a`: fit a circle.
}
with_covariance! {
    OrientedRect2f, SMatrix<f64, 5, 5>, super::joint::inverse,
    /// Covariance of `(cx, cy, hx, hy, angle)`: the centre, the two half sizes, and the
    /// direction in radians.
}
with_covariance! {
    Slot2f, SMatrix<f64, 5, 5>, super::joint::inverse,
    /// Covariance of `(cx, cy, half_length, radius, angle)`, the angle in radians.
}

impl Fit<Line2f> {
    /// Where the points used begin and end along the line: the smallest and the largest distance
    /// from `model.p` in the direction `model.dir`.
    pub fn extent(&self) -> (f64, f64) {
        let [lo, hi] = self.evidence.extent;
        (f64::from(lo), f64::from(hi))
    }

    /// A line that was not fitted here, such as a datum with a known position or a result read
    /// back from a file.
    ///
    /// `extent` and `covariance` are as [`extent`](Self::extent) and
    /// [`covariance`](Self::covariance) return them; a covariance of zeros says that the line is
    /// exact. `dir` is made unit length. The residuals are 0 and no points are listed.
    ///
    /// # Errors
    /// [`Error::Degenerate`] for a number that is not finite, a direction without a length, an
    /// extent that ends before it begins, or a covariance that is not symmetric or is negative
    /// in some direction. Rounding to fewer than 8 digits can make it so.
    pub fn known(
        model: Line2f,
        extent: (f64, f64),
        covariance: Option<Matrix2<f64>>,
    ) -> Result<Self, Error> {
        let norm = model.dir.norm();
        let numbers = [model.p.x, model.p.y, extent.0 as f32, extent.1 as f32];
        let finite = numbers.iter().all(|v| v.is_finite());
        if !(finite && norm.is_finite() && norm > 0.0 && extent.0 <= extent.1) {
            return Err(Error::Degenerate(
                "a known line needs a finite point, a direction and an extent",
            ));
        }
        let model = Line2f {
            p: model.p,
            dir: model.dir / norm,
        };
        let mut fit = Self::stated(model, covariance)?;
        fit.evidence.extent = [extent.0 as f32, extent.1 as f32];
        Ok(fit)
    }

    #[inline]
    pub(super) fn with_extent(mut self, extent: [f32; 2]) -> Self {
        self.evidence.extent = extent;
        self
    }
}

impl Fit<Circle2f> {
    /// A circle that was not fitted here, such as a nominal one or a result read back from a
    /// file.
    ///
    /// `covariance` is as [`covariance`](Self::covariance) returns it; zeros say that the
    /// circle is exact. The residuals are 0 and no points are listed.
    ///
    /// # Errors
    /// [`Error::Degenerate`] for a number that is not finite, a radius that is not positive, or
    /// a covariance that is not symmetric or is negative in some direction. Rounding to fewer than
    /// 8 digits can make it so, for a short arc.
    pub fn known(model: Circle2f, covariance: Option<Matrix3<f64>>) -> Result<Self, Error> {
        let numbers = [model.center.x, model.center.y, model.radius];
        if !(numbers.iter().all(|v| v.is_finite()) && model.radius > 0.0) {
            return Err(Error::Degenerate(
                "a known circle needs a finite centre and a positive radius",
            ));
        }
        Self::stated(model, covariance)
    }
}

/// Whether `c` can be a covariance: finite, symmetric and with no negative variance in any
/// direction, up to rounding.
pub(crate) fn is_covariance<const P: usize>(c: &SMatrix<f64, P, P>) -> bool {
    /// Rounding allowed in a correlation.
    const SLACK: f64 = 1e-6;
    if !(c.iter().all(|v| v.is_finite()) && (0..P).all(|i| c[(i, i)] >= 0.0)) {
        return false;
    }
    // As correlations, so that parameters of different units count alike.
    let r = SMatrix::<f64, P, P>::from_fn(|i, j| match c[(i, j)] {
        _ if i == j => 1.0,
        0.0 => 0.0,
        v => v / c[(i, i)].sqrt() / c[(j, j)].sqrt(),
    });
    let symmetric = r
        .iter()
        .zip(r.transpose().iter())
        .all(|(a, b)| (a - b).abs() <= SLACK);
    symmetric && (r + SMatrix::identity() * SLACK).cholesky().is_some()
}

impl<M> Fit<M> {
    /// The fit of points of which `factor` neighbours count as one independent one. Without a
    /// covariance when they are then no more than the `params` parameters and one.
    #[cfg(feature = "profile")]
    pub(crate) fn correlated(mut self, factor: f64, params: usize) -> Self {
        let independent = self.n_used as f64 / factor;
        let enough = independent > params as f64 + 1.0;
        self.evidence.variance = self
            .evidence
            .variance
            .filter(|_| enough)
            .map(|v| v * factor);
        self
    }

    /// `model` as given, with no points behind it.
    fn stated<const P: usize>(
        model: M,
        covariance: Option<SMatrix<f64, P, P>>,
    ) -> Result<Self, Error> {
        if covariance.is_some_and(|c| !is_covariance(&c)) {
            return Err(Error::Degenerate(
                "a covariance must be finite, symmetric and positive semidefinite",
            ));
        }
        Ok(Self {
            model,
            status: FitStatus::Converged,
            rms: 0.0,
            max_dev: 0.0,
            n_used: 0,
            inliers: Vec::new(),
            evidence: covariance.map_or(Evidence::NONE, |c| Evidence {
                matrix: Matrix::Covariance(pack(&c)),
                variance: Some(1.0),
                extent: [0.0; 2],
            }),
        })
    }
}
