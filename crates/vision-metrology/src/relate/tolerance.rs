//! One value against its limits.

use vm_primitives::Error;

use super::Measured;
use crate::fit::FitStatus;

/// The limits of a dimension, in its units. A limit is itself allowed.
///
/// One side may be open: a flatness has no lower limit. Built with the literal.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Tolerance {
    /// Smallest value allowed. `None` for no limit.
    pub lower: Option<f64>,
    /// Largest value allowed. `None` for no limit.
    pub upper: Option<f64>,
}

/// The outcome of [`Tolerance::check`]. These are all there are, so a `match` needs no wildcard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Within the limits, by at least `k` standard deviations.
    Pass,
    /// Outside a limit, by more than `k` standard deviations.
    Fail,
    /// Too near a limit for this measurement to tell, or from a fit that is not converged.
    Uncertain,
}

impl Verdict {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Uncertain => "uncertain",
        }
    }
}

impl Tolerance {
    /// Both limits, infinite where there is none, or the error of [`check`](Self::check).
    pub(super) fn limits(&self) -> Result<(f64, f64), Error> {
        let limits = [self.lower, self.upper];
        if limits == [None; 2] {
            return Err(Error::InvalidConfig("tolerance: no limit is set"));
        }
        let ordered = self.lower.zip(self.upper).is_none_or(|(lo, hi)| lo <= hi);
        if !(limits.iter().flatten().all(|l| l.is_finite()) && ordered) {
            return Err(Error::InvalidConfig(
                "tolerance: the limits must be finite, and the lower not above the upper",
            ));
        }
        Ok((
            self.lower.unwrap_or(f64::NEG_INFINITY),
            self.upper.unwrap_or(f64::INFINITY),
        ))
    }

    /// Compare `measured` with the limits, and leave out the zone of `k` standard deviations on
    /// either side of each limit, where the verdict is [`Verdict::Uncertain`].
    ///
    /// This is the idea of ISO 14253-1: only a value clear of the limit by its uncertainty
    /// proves conformity or its absence. It is not a statement of conformity to that standard,
    /// because `sigma` holds random errors only.
    ///
    /// With `k = 2` and many points, about 1 in 40 parts that lie exactly on a limit pass. With few
    /// it is more, because `sigma` is then itself uncertain: 1 in 7 for one point more than the fit
    /// has parameters, 1 in 17 for four more. Student's t gives the `k` that restores 1 in 40:
    /// 12.7, 4.3, 2.8 and 2.2 for 1, 2, 4 and 10 points more.
    ///
    /// A `sigma` of 0, which points without noise state, leaves no zone at all.
    ///
    /// With `k = 0` it is a plain comparison, and `sigma` is not read.
    ///
    /// A value whose [`status`](Measured::status) is not converged is `Uncertain` where it would
    /// pass, at any `k`: `sigma` does not hold the error of such a fit. A `Fail` stays one.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] for a negative or non-finite `k`, for limits that are not
    ///   finite or in the wrong order, and for no limit at all.
    /// - [`Error::Degenerate`] for a value that is not finite, and with `k` above 0 for a
    ///   `sigma` that is missing, negative or not finite. Neither passes.
    pub fn check(&self, measured: Measured, k: f64) -> Result<Verdict, Error> {
        if !(k.is_finite() && k >= 0.0) {
            return Err(Error::InvalidConfig(
                "tolerance: k must be finite and not negative",
            ));
        }
        let (lower, upper) = self.limits()?;
        let value = measured.value;
        if !value.is_finite() {
            return Err(Error::Degenerate(
                "tolerance: the measured value is not finite",
            ));
        }
        let guard = if k > 0.0 {
            match measured.sigma {
                Some(s) if s.is_finite() && s >= 0.0 => k * s,
                _ => {
                    return Err(Error::Degenerate(
                        "tolerance: k above 0 needs a value with a finite sigma",
                    ));
                }
            }
        } else {
            0.0
        };
        Ok(if value < lower - guard || value > upper + guard {
            Verdict::Fail
        } else if value >= lower + guard && value <= upper - guard {
            if measured.status == FitStatus::Converged {
                Verdict::Pass
            } else {
                Verdict::Uncertain
            }
        } else {
            Verdict::Uncertain
        })
    }
}
