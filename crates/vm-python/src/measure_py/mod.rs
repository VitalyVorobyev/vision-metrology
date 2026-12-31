//! Python bindings for `measure`: calipers, the metrology model, the ribbon tracker and the edge
//! tracker.
//!
//! A measurement that found nothing is a result with its reason, never an exception: a
//! caliper returns [`CaliperEdges`] with a `reject`, a capper a [`RibbonEnd`] with one, and
//! `MetrologyModel.apply` one entry per object, in order, a [`MetrologyResult`] or a
//! [`MetrologyError`] with the message. Where Rust has the reason in the `Err` of a `Result`,
//! Python has it in the field.

// Reported residuals and rejections: invariant 21.

use crate::error::ConfigError;
use crate::types::ShapeMatch;
use std::num::NonZeroUsize;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use vision_metrology::measure::{MeasureArc, MeasureRadial, MeasureRect, MeasureStrip};
use vm_primitives::{Point2f, Similarity2f, Vec2f, similarity_from_parts, wrap_angle};

mod caliper;
mod edge_track;
mod model;
mod ribbon;
mod ribbon_cap;
mod ribbon_trace;

pub use caliper::{Caliper, CaliperEdges, CaliperPairs, CaliperTrace};
pub use edge_track::{EdgeTrace, EdgeTracker, TrackedEdge};
pub use model::{
    CaliperDiagnostics, CaliperPlacement, MetrologyError, MetrologyModel, MetrologyObject,
    MetrologyResult, MetrologyShape, ObjectTrace,
};
pub use ribbon::{RibbonPass, RibbonSolve, RibbonTracker, TrackedRibbon};
pub use ribbon_cap::{RibbonCap, RibbonCapTrace, RibbonCapper, RibbonEnd, RibbonEnds};
pub use ribbon_trace::{RibbonPassTrace, RibbonStationTrace, RibbonTrace};

/// `Translation(position) ∘ sR ∘ Translation(−origin)`, as a similarity.
///
/// Mirrors `vision_metrology::matching::matcher::pose_from` (private to that
/// crate) — this is `ShapeMatch::pose`'s own construction, so a caller who
/// hands this binding a `ShapeMatch`'s `(x, y, angle, scale)` plus the taught
/// model's `origin` gets exactly the fixture `ShapeMatch::pose` would build.
///
/// `ConfigError` for a scale that is not finite and positive: no similarity has one.
fn pose_from(position: Point2f, angle: f32, scale: f32, origin: Point2f) -> PyResult<Similarity2f> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(ConfigError::new_err(format!(
            "scale must be finite and positive, got {scale}"
        )));
    }
    let (sn, cs) = wrap_angle(angle).sin_cos();
    let t = Vec2f::new(
        position.x - scale * (cs * origin.x - sn * origin.y),
        position.y - scale * (sn * origin.x + cs * origin.y),
    );
    Ok(similarity_from_parts(t, wrap_angle(angle), scale))
}

/// Where a model is placed: `x` is a `ShapeMatch`, or a number with `y` and the rest of a pose.
///
/// `around_origin` says whether the model was drawn about `(0, 0)`, and is asked only when a
/// pose comes without its `origin`.
fn fixture_from(
    x: &Bound<'_, PyAny>,
    y: Option<f32>,
    angle: Option<f32>,
    scale: Option<f32>,
    origin: Option<(f32, f32)>,
    around_origin: impl FnOnce() -> bool,
) -> PyResult<Similarity2f> {
    if let Ok(found) = x.cast::<ShapeMatch>() {
        if y.is_some() || angle.is_some() || scale.is_some() || origin.is_some() {
            return Err(PyTypeError::new_err(
                "a ShapeMatch holds the whole pose: leave out y, angle, scale and origin",
            ));
        }
        return Ok(found.borrow().reference_pose);
    }
    let (Ok(x), Some(y)) = (x.extract::<f32>(), y) else {
        return Err(PyTypeError::new_err(format!(
            "the place must be one ShapeMatch from ShapeMatcher.find, or the numbers x and y; \
             got {}{}",
            x.get_type().name()?,
            if y.is_some() { "" } else { " without y" },
        )));
    };
    let (angle, scale) = (angle.unwrap_or(0.0), scale.unwrap_or(1.0));
    let unmoved = (x, y, angle, scale) == (0.0, 0.0, 0.0, 1.0);
    let at = origin.unwrap_or((0.0, 0.0));
    let fixture = pose_from(Point2f::new(x, y), angle, scale, Point2f::new(at.0, at.1))?;
    if origin.is_none() && !unmoved && !around_origin() {
        return Err(ConfigError::new_err(
            "origin is missing: the objects of this model do not lie around (0, 0). Pass the \
             ShapeMatch itself, or by name the point of the model that lands at (x, y), such as \
             origin=model.origin of the ShapeModel; origin=(0, 0) keeps the coordinates as they are",
        ));
    }
    Ok(fixture)
}

fn rect_from(center: (f32, f32), angle: f32, half_len: f32, half_width: f32) -> MeasureRect {
    MeasureRect {
        center: Point2f::new(center.0, center.1),
        angle,
        half_len,
        half_width,
    }
}

fn arc_from(
    center: (f32, f32),
    radius: f32,
    angle_start: f32,
    angle_extent: f32,
    half_width: f32,
) -> MeasureArc {
    MeasureArc {
        center: Point2f::new(center.0, center.1),
        radius,
        angle_start,
        angle_extent,
        half_width,
    }
}

fn radial_from(
    center: (f32, f32),
    radius: f32,
    angle: f32,
    half_len: f32,
    half_width: f32,
) -> MeasureRadial {
    MeasureRadial {
        center: Point2f::new(center.0, center.1),
        radius,
        angle,
        half_len,
        half_width,
    }
}

/// A strip; `samples` and `across` must be at least 1 when given.
fn strip_from(
    start: (f32, f32),
    end: (f32, f32),
    half_width: f32,
    samples: Option<usize>,
    across: Option<usize>,
) -> PyResult<MeasureStrip> {
    let count = |name: &str, v: Option<usize>| match v {
        None => Ok(None),
        Some(n) => NonZeroUsize::new(n)
            .map(Some)
            .ok_or_else(|| ConfigError::new_err(format!("{name} must be at least 1"))),
    };
    Ok(MeasureStrip {
        start: Point2f::new(start.0, start.1),
        end: Point2f::new(end.0, end.1),
        half_width,
        samples: count("samples", samples)?,
        across: count("across", across)?,
    })
}
