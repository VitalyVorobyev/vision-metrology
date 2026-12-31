//! The metrology model: shapes, objects, results, traces and placements.

use pyo3::prelude::*;

use vision_metrology::measure::diagnostics::{
    CaliperPlacement as NativeCaliperPlacement, CaliperShape as NativeCaliperShape,
    explain_model as native_explain_model, layout as native_layout,
};
use vision_metrology::measure::{
    BelowThreshold, MetrologyFit, MetrologyModel as NativeMetrologyModel,
    MetrologyObject as NativeMetrologyObject, MetrologyShape as NativeMetrologyShape,
};
use vm_primitives::{Point2f, Vec2f};

use super::caliper::CaliperTrace;
use super::fixture_from;
use crate::config::{FitConfig, MeasureConfig};
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::error::value_error;
use crate::fit_py::{Circle, Ellipse, Line, RectFit, SlotFit};
use crate::repr::{PyRepr, boolean, class_repr};
use crate::shared::Shared;
use crate::types::MeasureEdge;

/// A nominal shape to measure, in model space.
///
/// Constructed with one static method per kind, matching
/// `vision_metrology::measure::MetrologyShape`. Fields that a kind does not have are 0.
#[pyclass(get_all, from_py_object)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MetrologyShape {
    kind: &'static str,
    a: (f32, f32),
    b: (f32, f32),
    center: (f32, f32),
    radius: f32,
    arc: Option<(f32, f32)>,
    semi_axes: (f32, f32),
    half_size: (f32, f32),
    half_length: f32,
    angle: f32,
}

#[pymethods]
impl MetrologyShape {
    /// A line segment from `a` to `b`; calipers scan perpendicular to it.
    #[staticmethod]
    pub fn line(a: (f32, f32), b: (f32, f32)) -> Self {
        Self {
            kind: "line",
            a,
            b,
            ..Self::default()
        }
    }

    /// A circle (or arc, when `arc = (start, extent)` in radians is given);
    /// calipers scan radially.
    #[staticmethod]
    #[pyo3(signature = (center, radius, arc=None))]
    pub fn circle(center: (f32, f32), radius: f32, arc: Option<(f32, f32)>) -> Self {
        Self {
            kind: "circle",
            center,
            radius,
            arc,
            ..Self::default()
        }
    }

    /// An ellipse; calipers scan across its outline.
    #[staticmethod]
    #[pyo3(signature = (center, semi_axes, angle=0.0))]
    pub fn ellipse(center: (f32, f32), semi_axes: (f32, f32), angle: f32) -> Self {
        Self {
            kind: "ellipse",
            center,
            semi_axes,
            angle,
            ..Self::default()
        }
    }

    /// A rectangle; calipers keep clear of its corners.
    #[staticmethod]
    #[pyo3(signature = (center, half_size, angle=0.0))]
    pub fn rectangle(center: (f32, f32), half_size: (f32, f32), angle: f32) -> Self {
        Self {
            kind: "rectangle",
            center,
            half_size,
            angle,
            ..Self::default()
        }
    }

    /// A slot: two parallel sides closed by two half circles.
    #[staticmethod]
    #[pyo3(signature = (center, half_length, radius, angle=0.0))]
    pub fn slot(center: (f32, f32), half_length: f32, radius: f32, angle: f32) -> Self {
        Self {
            kind: "slot",
            center,
            half_length,
            radius,
            angle,
            ..Self::default()
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl PyRepr for MetrologyShape {
    fn py_repr(&self) -> String {
        let center = self.center.py_repr();
        let angle = self.angle.py_repr();
        let arguments = match self.kind {
            "line" => format!("{}, {}", self.a.py_repr(), self.b.py_repr()),
            "ellipse" => format!("{center}, {}, angle={angle}", self.semi_axes.py_repr()),
            "rectangle" => format!("{center}, {}, angle={angle}", self.half_size.py_repr()),
            "slot" => format!(
                "{center}, {}, {}, angle={angle}",
                self.half_length.py_repr(),
                self.radius.py_repr()
            ),
            _ => format!(
                "{center}, {}, arc={}",
                self.radius.py_repr(),
                self.arc.py_repr()
            ),
        };
        format!("MetrologyShape.{}({arguments})", self.kind)
    }
}

impl MetrologyShape {
    fn to_native(self) -> NativeMetrologyShape {
        let center = Point2f::new(self.center.0, self.center.1);
        let angle = self.angle;
        match self.kind {
            "line" => NativeMetrologyShape::Line {
                a: Point2f::new(self.a.0, self.a.1),
                b: Point2f::new(self.b.0, self.b.1),
            },
            "ellipse" => NativeMetrologyShape::Ellipse {
                center,
                semi_axes: Vec2f::new(self.semi_axes.0, self.semi_axes.1),
                angle,
            },
            "rectangle" => NativeMetrologyShape::Rectangle {
                center,
                half_size: Vec2f::new(self.half_size.0, self.half_size.1),
                angle,
            },
            "slot" => NativeMetrologyShape::Slot {
                center,
                half_length: self.half_length,
                radius: self.radius,
                angle,
            },
            _ => NativeMetrologyShape::Circle {
                center,
                radius: self.radius,
                arc: self.arc,
            },
        }
    }
}

/// One nominal primitive plus how to measure it — mirrors
/// `vision_metrology::measure::MetrologyObject`.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Clone)]
pub struct MetrologyObject {
    pub shape: MetrologyShape,
    pub n_calipers: usize,
    /// Half the length of each caliper's scan, in pixels of model space: how far to either
    /// side of nominal it searches.
    pub caliper_half_len: f32,
    /// Half the width each caliper averages over, in pixels of model space.
    pub caliper_half_width: f32,
    /// Clearance between a caliper and a corner, in pixels of model space.
    pub corner_margin: f32,
    /// The least share of the calipers, in `[0, 1]`, that the fit must use.
    pub min_share: f32,
    pub measure: MeasureConfig,
    pub fit: FitConfig,
}

#[pymethods]
impl MetrologyObject {
    /// A sensible default for `shape`: 32 calipers, +/-10 px search, +/-5 px
    /// averaging, 3 px clear of corners, strongest edge per caliper, half of them used.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (shape, n_calipers=None, caliper_half_len=None, caliper_half_width=None, measure=None, fit=None, corner_margin=None, min_share=None))]
    pub fn new(
        shape: MetrologyShape,
        n_calipers: Option<usize>,
        caliper_half_len: Option<f32>,
        caliper_half_width: Option<f32>,
        measure: Option<MeasureConfig>,
        fit: Option<FitConfig>,
        corner_margin: Option<f32>,
        min_share: Option<f32>,
    ) -> Self {
        Self {
            shape,
            n_calipers: n_calipers.unwrap_or(32),
            caliper_half_len: caliper_half_len.unwrap_or(10.0),
            caliper_half_width: caliper_half_width.unwrap_or(5.0),
            corner_margin: corner_margin.unwrap_or(3.0),
            min_share: min_share.unwrap_or(0.5),
            measure: measure.unwrap_or_else(|| MeasureConfig {
                select: "strongest".to_string(),
                ..MeasureConfig::default()
            }),
            fit: fit.unwrap_or_default(),
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(MetrologyObject(
    shape,
    n_calipers,
    caliper_half_len,
    caliper_half_width,
    measure,
    fit,
    corner_margin,
    min_share
));

impl MetrologyObject {
    fn to_native(&self) -> PyResult<NativeMetrologyObject> {
        Ok(NativeMetrologyObject {
            shape: self.shape.to_native(),
            n_calipers: self.n_calipers,
            caliper_half_len: self.caliper_half_len,
            caliper_half_width: self.caliper_half_width,
            corner_margin: self.corner_margin,
            min_share: self.min_share,
            measure: self.measure.to_native()?,
            fit: self.fit.to_native()?,
        })
    }
}

/// The fit plus the caliper edges it came from — mirrors
/// `vision_metrology::measure::MetrologyResult`.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct MetrologyResult {
    /// `"line"`, `"circle"`, `"ellipse"`, `"rectangle"` or `"slot"`.
    pub kind: &'static str,
    pub line: Option<Line>,
    pub circle: Option<Circle>,
    pub ellipse: Option<Ellipse>,
    pub rectangle: Option<RectFit>,
    pub slot: Option<SlotFit>,
    pub rms: f32,
    pub max_dev: f32,
    /// How many calipers were placed: the object's `n_calipers`.
    pub n_placed: usize,
    /// How many of them the fit used.
    pub n_used: usize,
    /// Whether the fit ended at the best one — "converged", "not_converged",
    /// "axis_limit", "incomplete" or "low_coverage".
    pub status: &'static str,
    pub hits: Vec<MeasureEdge>,
    /// Indices into `hits` of the edges the fit used. Empty for an incomplete shape.
    pub inliers: Vec<u32>,
}

#[pymethods]
impl MetrologyResult {
    fn __repr__(&self) -> String {
        format!(
            "MetrologyResult(kind='{}', rms={:.4}, max_dev={:.4}, n_used={}, n_placed={}, status='{}')",
            self.kind, self.rms, self.max_dev, self.n_used, self.n_placed, self.status
        )
    }
}

impl From<vision_metrology::measure::MetrologyResult> for MetrologyResult {
    fn from(r: vision_metrology::measure::MetrologyResult) -> Self {
        let rms = r.rms();
        let max_dev = r.max_dev();
        let n_used = r.n_used();
        let status = r.status().as_str();
        let mut out = Self {
            kind: "line",
            line: None,
            circle: None,
            ellipse: None,
            rectangle: None,
            slot: None,
            rms,
            max_dev,
            n_placed: r.n_placed,
            n_used,
            status,
            hits: r.hits.into_iter().map(MeasureEdge::from).collect(),
            inliers: Vec::new(),
        };
        match r.fit {
            MetrologyFit::Line(f) => {
                out.inliers.clone_from(&f.inliers);
                out.line = Some(f.into());
            }
            MetrologyFit::Circle(f) => {
                out.kind = "circle";
                out.inliers.clone_from(&f.inliers);
                out.circle = Some(f.into());
            }
            MetrologyFit::Ellipse(f) => {
                out.kind = "ellipse";
                out.inliers.clone_from(&f.inliers);
                out.ellipse = Some(f.into());
            }
            MetrologyFit::Rectangle(f) => {
                out.kind = "rectangle";
                if let Ok(rect) = &f.rect {
                    out.inliers.clone_from(&rect.inliers);
                }
                out.rectangle = Some(f.into());
            }
            MetrologyFit::Slot(f) => {
                out.kind = "slot";
                if let Ok(slot) = &f.slot {
                    out.inliers.clone_from(&slot.inliers);
                }
                out.slot = Some(f.into());
            }
            _ => unreachable!("unhandled MetrologyFit variant"),
        }
        out
    }
}

/// A `MetrologyObject` that could not be measured; carries the native
/// `Error`'s message, and why no caliper could have found an edge, if none could.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct MetrologyError {
    pub message: String,
}

#[pymethods]
impl MetrologyError {
    fn __repr__(&self) -> String {
        format!("MetrologyError({:?})", self.message)
    }
}

/// One object's `apply` outcome as a Python object: a `MetrologyResult`, or a
/// `MetrologyError` with the message of the native error and that of `below`.
fn outcome_to_py(
    py: Python<'_>,
    outcome: Result<vision_metrology::measure::MetrologyResult, vm_primitives::Error>,
    below: Option<BelowThreshold>,
) -> PyResult<Py<PyAny>> {
    Ok(match outcome {
        Ok(res) => Py::new(py, MetrologyResult::from(res))?.into(),
        Err(e) => {
            let hint = below.map(|b| format!(": {b}")).unwrap_or_default();
            error_to_py(py, format!("{e}{hint}"))?
        }
    })
}

fn error_to_py(py: Python<'_>, message: String) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, MetrologyError { message })?.into())
}

/// One object of a `MetrologyModel`, measured and explained — mirrors
/// `vision_metrology::measure::diagnostics::ObjectTrace`.
///
/// `result` is what `apply` returns for the object (a `MetrologyResult` or a
/// `MetrologyError`); `calipers` holds one `CaliperDiagnostics` per caliper, in
/// caliper order.
#[pyclass(get_all, skip_from_py_object)]
pub struct ObjectTrace {
    pub object_index: usize,
    pub result: Py<PyAny>,
    pub calipers: Vec<Py<CaliperDiagnostics>>,
}

/// One caliper of an `ObjectTrace` — mirrors
/// `vision_metrology::measure::diagnostics::CaliperDiagnostics`.
///
/// `placement` is where the caliper sat, as `MetrologyModel.layout` reports it;
/// `trace` is what it computed. The caliper hit when `trace.edges` is not empty,
/// and its first edge is the one the fit used.
#[pyclass(get_all, skip_from_py_object)]
pub struct CaliperDiagnostics {
    pub placement: CaliperPlacement,
    pub trace: Py<CaliperTrace>,
}

#[pymethods]
impl CaliperDiagnostics {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "CaliperDiagnostics(caliper_index={}, kind='{}', hit={})",
            self.placement.caliper_index,
            self.placement.kind,
            boolean(self.trace.borrow(py).reject.is_none())
        )
    }
}

#[pymethods]
impl ObjectTrace {
    fn __repr__(&self) -> String {
        format!(
            "ObjectTrace(object_index={}, calipers={})",
            self.object_index,
            self.calipers.len()
        )
    }
}

/// Where one caliper of a `MetrologyModel` sits at a fixture pose, without
/// measuring — mirrors `vision_metrology::measure::diagnostics::CaliperPlacement`.
///
/// `kind` is `"rect"` for a straight edge or `"radial"` for a round one; `radius`
/// is only set for `"radial"` placements, where `center` is the *circle's*
/// own centre (not the caliper's own position on the circle — see the Rust
/// `CaliperShape::Radial` docs). Built to be handed straight to
/// `Caliper.rect` / `Caliper.radial`:
/// `Caliper.rect(p.center, p.angle, p.half_len, p.half_width, config)` or
/// `Caliper.radial(p.center, p.radius, p.angle, p.half_len, p.half_width,
/// config)`.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaliperPlacement {
    pub object_index: usize,
    pub caliper_index: usize,
    pub kind: &'static str,
    pub center: (f32, f32),
    pub angle: f32,
    pub half_len: f32,
    pub half_width: f32,
    pub radius: Option<f32>,
}

#[pymethods]
impl CaliperPlacement {
    fn __repr__(&self) -> String {
        format!(
            "CaliperPlacement(object_index={}, caliper_index={}, kind='{}', center={:?}, angle={:.4})",
            self.object_index, self.caliper_index, self.kind, self.center, self.angle
        )
    }
}

impl CaliperPlacement {
    fn new(object_index: usize, caliper_index: usize, shape: NativeCaliperShape) -> Self {
        match shape {
            NativeCaliperShape::Rect(r) => Self {
                object_index,
                caliper_index,
                kind: "rect",
                center: (r.center.x, r.center.y),
                angle: r.angle,
                half_len: r.half_len,
                half_width: r.half_width,
                radius: None,
            },
            NativeCaliperShape::Radial(r) => Self {
                object_index,
                caliper_index,
                kind: "radial",
                center: (r.center.x, r.center.y),
                angle: r.angle,
                half_len: r.half_len,
                half_width: r.half_width,
                radius: Some(r.radius),
            },
            _ => unreachable!("unhandled CaliperShape variant"),
        }
    }
}

/// Whether the box around the nominal shapes holds `(0, 0)`. It does where they were drawn
/// about the model's own origin, and never where they were drawn in an image.
fn surrounds_origin(objects: &[NativeMetrologyObject]) -> bool {
    let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
    let mut cover = |p: Point2f, r: f32| {
        for (k, v) in [p.x, p.y].into_iter().enumerate() {
            low[k] = low[k].min(v - r);
            high[k] = high[k].max(v + r);
        }
    };
    for o in objects {
        match o.shape {
            NativeMetrologyShape::Line { a, b } => {
                cover(a, 0.0);
                cover(b, 0.0);
            }
            NativeMetrologyShape::Circle { center, radius, .. } => cover(center, radius),
            NativeMetrologyShape::Ellipse {
                center, semi_axes, ..
            } => cover(center, semi_axes.max()),
            NativeMetrologyShape::Rectangle {
                center, half_size, ..
            } => cover(center, half_size.norm()),
            NativeMetrologyShape::Slot {
                center,
                half_length,
                radius,
                ..
            } => cover(center, half_length + radius),
            _ => unreachable!("unhandled MetrologyShape variant"),
        }
    }
    low.iter().all(|&v| v <= 0.0) && high.iter().all(|&v| v >= 0.0)
}

/// A set of nominal primitives measured together at a fixture pose.
///
/// Mirrors `vision_metrology::measure::MetrologyModel`: `add` a
/// `MetrologyObject` per nominal primitive, then `apply` it to an image at a `ShapeMatch`.
#[pyclass]
#[derive(Default)]
pub struct MetrologyModel {
    inner: Shared<NativeMetrologyModel>,
}

#[pymethods]
impl MetrologyModel {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an object. Returns its index, which indexes into
    /// `apply`'s result. Raises `ConfigError` for an object that no image can be measured
    /// with.
    pub fn add(&self, py: Python<'_>, object: MetrologyObject) -> PyResult<usize> {
        let native = object.to_native()?;
        self.inner
            .with(py, |model| model.add(native))
            .map_err(value_error)
    }

    /// How many objects have been added.
    #[getter]
    pub fn num_objects(&self, py: Python<'_>) -> usize {
        self.inner.with(py, |model| model.objects().len())
    }

    /// Measure every object where the part is.
    ///
    /// `apply(image, match)` takes one of the matches that `ShapeMatcher.find` returns, with
    /// its whole pose, for objects drawn in the image that the model was taught from.
    /// `apply(image, x, y, angle, scale, origin=...)` takes a pose from elsewhere, and
    /// `angle` is then the turn of the part: that of a match less the
    /// `ShapeModel.reference_angle`. a model point `p` lands at `(x, y) + scale·R(angle)·(p − origin)`. Without
    /// an `origin` it is `(0, 0)`, which is refused with `ConfigError` when the objects do not
    /// lie around `(0, 0)`: they were then drawn in an image, and would land beside the part.
    /// At `x = y = angle = 0` and scale 1 the objects are measured where they were drawn.
    ///
    /// Returns one entry per object, in `add` order: either a `MetrologyResult`
    /// or a `MetrologyError` naming why that object could not be measured, so
    /// one failed object does not hide the others. Raises `ConfigError` for a `scale` that is
    /// not finite and positive.
    #[pyo3(signature = (image, x, y=None, angle=None, scale=None, *, origin=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        y: Option<f32>,
        angle: Option<f32>,
        scale: Option<f32>,
        origin: Option<(f32, f32)>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let any = any_image_from_numpy(py, image)?;
        let around_origin = || {
            self.inner
                .with(py, |model| surrounds_origin(model.objects()))
        };
        let fixture = fixture_from(x, y, angle, scale, origin, around_origin)?;
        let outcomes = self.inner.with(py, |model| {
            let outcomes = with_any_image!(any, view => model.apply(view, &fixture));
            let below = |(i, outcome)| (outcome, model.below_threshold(i));
            outcomes
                .into_iter()
                .enumerate()
                .map(below)
                .collect::<Vec<_>>()
        });
        outcomes
            .into_iter()
            .map(|(outcome, below)| outcome_to_py(py, outcome, below))
            .collect()
    }

    /// Measure every object as `apply` does and keep each caliper's
    /// trace, in one pass: one `ObjectTrace` per object, in `add` order.
    /// Same fixture semantics as `apply`, and each `result` is what `apply` returns.
    #[pyo3(signature = (image, x, y=None, angle=None, scale=None, *, origin=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn explain(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        y: Option<f32>,
        angle: Option<f32>,
        scale: Option<f32>,
        origin: Option<(f32, f32)>,
    ) -> PyResult<Vec<ObjectTrace>> {
        let any = any_image_from_numpy(py, image)?;
        let around_origin = || {
            self.inner
                .with(py, |model| surrounds_origin(model.objects()))
        };
        let fixture = fixture_from(x, y, angle, scale, origin, around_origin)?;
        let traces = self.inner.with(
            py,
            |model| with_any_image!(any, view => native_explain_model(model, view, &fixture)),
        );
        traces
            .into_iter()
            .enumerate()
            .map(|(object_index, t)| {
                let calipers = t
                    .calipers
                    .into_iter()
                    .enumerate()
                    .map(|(caliper_index, c)| {
                        let placement =
                            CaliperPlacement::new(object_index, caliper_index, c.placement);
                        let trace = Py::new(py, CaliperTrace::from_native(py, c.trace))?;
                        Py::new(py, CaliperDiagnostics { placement, trace })
                    })
                    .collect::<PyResult<_>>()?;
                Ok(ObjectTrace {
                    object_index,
                    result: outcome_to_py(py, t.result, t.below_threshold)?,
                    calipers,
                })
            })
            .collect()
    }

    /// Where every caliper of every added object sits at the fixture pose,
    /// without measuring — same fixture semantics as `apply`.
    ///
    /// This is what an overlay should call to draw caliper boxes: it needs no
    /// image, uses the same placement code `apply` does internally (so a
    /// caller can never draw a caliper somewhere the actual measurement did
    /// not look), and works even for objects that will go on to reject every
    /// caliper. One entry per object, in `add` order: a list of
    /// `CaliperPlacement`s, or the `MetrologyError` that `apply` returns for it.
    #[pyo3(signature = (x, y=None, angle=None, scale=None, *, origin=None))]
    pub fn layout(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: Option<f32>,
        angle: Option<f32>,
        scale: Option<f32>,
        origin: Option<(f32, f32)>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let around_origin = || {
            self.inner
                .with(py, |model| surrounds_origin(model.objects()))
        };
        let fixture = fixture_from(x, y, angle, scale, origin, around_origin)?;
        let placed = self.inner.with(py, |model| native_layout(model, &fixture));
        let object = |placed: Result<Vec<_>, vm_primitives::Error>| match placed {
            Ok(calipers) => {
                let calipers = calipers
                    .into_iter()
                    .map(|p: NativeCaliperPlacement| {
                        CaliperPlacement::new(p.object_index, p.caliper_index, p.shape)
                    })
                    .collect::<Vec<_>>();
                Ok(calipers.into_pyobject(py)?.unbind())
            }
            Err(e) => error_to_py(py, e.to_string()),
        };
        placed.into_iter().map(object).collect()
    }
}
