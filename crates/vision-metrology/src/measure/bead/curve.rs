//! What the bead tracker adds to [`crate::curve`]'s station kernels: its prior's
//! validation, and the guards that keep a correction from folding the curve.
//!
//! Everything here is `f64` (invariant 20). A station polyline is uniform: station `i`
//! sits at arc length `i·h`, and a point between stations is linear between them.

use vm_primitives::{Error, Point2f};

use crate::curve::stations::{self, V2, dot, sub};
use crate::measure::stations::FOLD;

/// Copy `prior` to `out` in `f64`, after checking it has two finite points or more.
pub(super) fn load_prior(prior: &[Point2f], out: &mut Vec<V2>) -> Result<(), Error> {
    if prior.len() < 2 {
        return Err(Error::InsufficientData {
            need: 2,
            got: prior.len(),
        });
    }
    if prior.iter().any(|p| !(p.x.is_finite() && p.y.is_finite())) {
        return Err(Error::Degenerate("bead prior has a non-finite point"));
    }
    out.clear();
    out.extend(prior.iter().map(|p| [f64::from(p.x), f64::from(p.y)]));
    Ok(())
}

/// The station count for a curve of `length` px at `spacing` px: `round(L/spacing) + 1`,
/// at least 2.
pub(super) fn station_count(length: f64, spacing: f64) -> Result<usize, Error> {
    stations::station_count(length, spacing).ok_or(Error::InvalidConfig(
        "bead prior needs more than 2^22 stations at this spacing",
    ))
}

/// The largest `α ≤ 1` for which moving each station by `α·d[i]` along `normals[i]`
/// cannot fold the curve:
/// - no station moves more than [`FOLD`] of the way to its centre of curvature,
///   `1 − κᵢ·α·dᵢ ≥ 1 − FOLD`, with `κ` from the chord tangents;
/// - every segment keeps at least `1 − FOLD` of its length along its old direction.
pub(super) fn step_scale(pts: &[V2], normals: &[V2], kappa: &[f64], d: &[f64]) -> f64 {
    let mut alpha: f64 = 1.0;
    for (&k, &di) in kappa.iter().zip(d) {
        if k * di > FOLD {
            alpha = alpha.min(FOLD / (k * di));
        }
    }
    for i in 0..pts.len().saturating_sub(1) {
        let seg = sub(pts[i + 1], pts[i]);
        let (a, b) = (normals[i], normals[i + 1]);
        let delta = [d[i + 1] * b[0] - d[i] * a[0], d[i + 1] * b[1] - d[i] * a[1]];
        let along = dot(seg, delta);
        if along < 0.0 {
            alpha = alpha.min(FOLD * dot(seg, seg) / -along);
        }
    }
    alpha
}
