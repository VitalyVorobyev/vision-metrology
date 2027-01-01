//! Dimensions between fitted features, each with its standard deviation, and their check
//! against a tolerance.
//!
//! The functions take [`Fit`]s, whose [`covariance`](Fit::covariance) they propagate, and
//! return a [`Measured`] in the units of the fit: pixels, or millimetres when the points were
//! mapped onto the measuring plane before the fit.
//!
//! | Dimension | Function |
//! |---|---|
//! | Between points | [`point_point_distance`] |
//! | Between a point or a circle and a line | [`point_line_distance`], [`line_circle_distance`] |
//! | Between circles | [`circle_circle_distance`], [`concentricity`] |
//! | Between nearly parallel edges, such as a slot | [`gap`] |
//! | Corner and angle of two lines | [`line_line_intersection`], [`line_line_angle`] |
//! | Orientation of an edge | [`parallelism`], [`perpendicularity`] |
//! | Diameter | [`diameter`] |
//! | Of an outline from a nominal one | [`contour_deviation`], of points instead of fits |
//! | Pass or fail | [`Tolerance::check`], after [`Measured::with_allowance`] |
//!
//! # What the standard deviation says
//! It is the random error of the points carried through the fit and the dimension, to first
//! order. It is `None` when one of the features has no covariance. **It is not a full
//! uncertainty**: a biased edge, a lens or a scale error is not in it, and calipers that overlap
//! make it too small ([`Fit::covariance`]).
//!
//! **The features must be independent.** Two that share points, or two dimensions from the
//! same edge, vary together, and the library does not know it.
//!
//! **First order fails near zero** for a value that cannot be negative: a distance between
//! points, a concentricity, a zone. Within about two standard deviations of zero the value reads
//! too large on average, by up to 1.25 standard deviations for two points that coincide.
//!
//! # Fits that are not converged
//! [`Fit::status`] travels with the value, as [`Measured::status`], and a value of such a fit is
//! [`Verdict::Uncertain`] where it would pass.
//!
//! # Example
//! ```
//! use vision_metrology::fit::{FitConfig, fit_line};
//! use vision_metrology::relate::{GapReference, Tolerance, Verdict, gap};
//! use vision_metrology::Point2f;
//!
//! // The two edges of a slot, 40 px apart, each read by 20 calipers.
//! let edge = |y: f32| -> Vec<Point2f> {
//!     (0..20)
//!         .map(|i| Point2f::new(10.0 * i as f32, y + if i % 4 < 2 { 0.05 } else { -0.05 }))
//!         .collect()
//! };
//! let cfg = FitConfig::default();
//! let lower = fit_line(&edge(100.0), &cfg)?;
//! let upper = fit_line(&edge(140.0), &cfg)?;
//!
//! let slot = gap(&lower, &upper, GapReference::Mean, 0.05)?;
//! let width = slot.width.expect("the edges face each other").middle;
//! assert!((width.value - 40.0).abs() < 1e-3);
//!
//! let limits = Tolerance { lower: Some(39.9), upper: Some(40.1) };
//! assert_eq!(limits.check(width, 2.0)?, Verdict::Pass);
//! # Ok::<(), vision_metrology::Error>(())
//! ```

mod contour;
mod contour_fit;
mod distance;
pub(crate) mod edge;
mod gap;
mod orientation;
mod tolerance;

pub use contour::{
    ContourAlignment, ContourDeviation, ContourDeviationConfig, ContourMotion, ContourRange,
    ContourStation, contour_deviation,
};
pub use distance::{
    Concentricity, circle_circle_distance, concentricity, diameter, line_circle_distance,
    line_line_angle, line_line_intersection, point_line_distance, point_point_distance,
};
pub use gap::{Gap, GapReference, GapReject, GapWidth, gap};
pub use orientation::{Orientation, parallelism, perpendicularity};
pub use tolerance::{Tolerance, Verdict};

use nalgebra::Matrix2;
use vm_primitives::{Circle2f, Ellipse2f, Error, OrientedRect2f, Point2f, Slot2f};

use crate::fit::{Fit, FitStatus};

/// A dimension and its standard deviation.
///
/// Built with the literal for a value that was measured elsewhere, to check it against a
/// [`Tolerance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measured {
    /// The dimension, in the units of the features: a length, or an angle in radians.
    pub value: f64,
    /// One standard deviation, in the same units. `None` when a feature has no covariance, and
    /// NaN when a [`MeasuredPoint`] was given a matrix that cannot be one.
    pub sigma: Option<f64>,
    /// [`FitStatus::Converged`], or why one of the features is not to be relied on. Such a value
    /// never passes [`Tolerance::check`].
    pub status: FitStatus,
}

impl Measured {
    /// `variance` may come out a rounding error below zero.
    pub(crate) fn new(value: f64, variance: Option<f64>, status: FitStatus) -> Self {
        Self {
            value,
            // `if` and not `max`, which would turn a NaN into a perfect 0.
            sigma: variance.map(|v| if v < 0.0 { 0.0 } else { v.sqrt() }),
            status,
        }
    }

    /// The same value with `allowance` added to its standard deviation, in quadrature.
    ///
    /// An allowance is one standard deviation of an error that `sigma` does not hold, such as the
    /// light on an edge or the calibration, in the same units. Add it before
    /// [`Tolerance::check`]. A value without a `sigma` stays without one.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a negative or non-finite `allowance`.
    pub fn with_allowance(self, allowance: f64) -> Result<Self, Error> {
        if !(allowance.is_finite() && allowance >= 0.0) {
            return Err(Error::InvalidConfig(
                "an allowance must be finite and not negative",
            ));
        }
        let sigma = self.sigma.map(|sigma| sigma.hypot(allowance));
        Ok(Self { sigma, ..self })
    }
}

/// A point, and the covariance of its two coordinates.
///
/// The centre of a fitted circle, ellipse, rectangle or slot converts into one, and so does a plain
/// [`Point2f`], which has no covariance. Built with the literal for a point from elsewhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasuredPoint {
    /// First coordinate, in the units of the features.
    pub x: f64,
    /// Second coordinate.
    pub y: f64,
    /// Covariance of `(x, y)`, in squared units. `None` when it is not known. One that is not
    /// finite, not symmetric or negative in some direction gives a sigma of NaN, which
    /// [`Tolerance::check`] refuses.
    pub covariance: Option<Matrix2<f64>>,
    /// The status of the features it was found from, see [`Measured::status`].
    pub status: FitStatus,
}

impl From<Point2f> for MeasuredPoint {
    fn from(p: Point2f) -> Self {
        Self {
            x: f64::from(p.x),
            y: f64::from(p.y),
            covariance: None,
            status: FitStatus::Converged,
        }
    }
}

macro_rules! centre_of {
    ($($model:ty),+) => {$(
        /// The centre.
        impl From<&Fit<$model>> for MeasuredPoint {
            fn from(fit: &Fit<$model>) -> Self {
                Self {
                    covariance: fit.covariance().map(|c| c.fixed_view::<2, 2>(0, 0).into()),
                    status: fit.status,
                    ..fit.model.center.into()
                }
            }
        }
    )+};
}
centre_of!(Circle2f, Ellipse2f, OrientedRect2f, Slot2f);
