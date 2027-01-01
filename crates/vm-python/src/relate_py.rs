//! Python bindings for `relate`: dimensions between fitted features and their tolerances.

use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit::FitStatus;
use vision_metrology::relate as native;

use crate::convert::In2;
use crate::error::{ConfigError, value_error};
use crate::fit_py::{Circle, Ellipse, Line, Rectangle, Slot, covariance_from, matrix};
use crate::repr::{PyRepr, class_repr};

/// A dimension, its standard deviation and the status of the fits it is from.
#[pyclass(from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Measured {
    pub(crate) inner: native::Measured,
}

#[pymethods]
impl Measured {
    #[new]
    #[pyo3(signature = (value, sigma=None, status="converged"))]
    fn new(value: f64, sigma: Option<f64>, status: &str) -> PyResult<Self> {
        let inner = native::Measured {
            value,
            sigma,
            status: status_from(status)?,
        };
        Ok(Self { inner })
    }

    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    #[getter]
    fn sigma(&self) -> Option<f64> {
        self.inner.sigma
    }

    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    /// The same value with `allowance` added to `sigma` in quadrature.
    fn with_allowance(&self, allowance: f64) -> PyResult<Self> {
        self.inner
            .with_allowance(allowance)
            .map(Into::into)
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl PyRepr for Measured {
    fn py_repr(&self) -> String {
        let (value, sigma) = (self.value().py_repr(), self.sigma().py_repr());
        let status = match self.inner.status {
            FitStatus::Converged => String::new(),
            other => format!(", status='{}'", other.as_str()),
        };
        format!("Measured(value={value}, sigma={sigma}{status})")
    }
}

impl From<native::Measured> for Measured {
    fn from(inner: native::Measured) -> Self {
        Self { inner }
    }
}

/// The status that a fit names `name`.
fn status_from(name: &str) -> PyResult<FitStatus> {
    use FitStatus::{AxisLimit, Converged, Incomplete, LowCoverage, NotConverged};
    let all = [Converged, NotConverged, AxisLimit, Incomplete, LowCoverage];
    let named = all.into_iter().find(|s| s.as_str() == name);
    named.ok_or_else(|| {
        let names = all.map(FitStatus::as_str).join("', '");
        ConfigError::new_err(format!("unknown status '{name}'; expected '{names}'"))
    })
}

/// A point and the covariance of its two coordinates.
#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct MeasuredPoint {
    pub(crate) inner: native::MeasuredPoint,
}

#[pymethods]
impl MeasuredPoint {
    #[new]
    #[pyo3(signature = (x, y, covariance=None))]
    fn new(x: f64, y: f64, covariance: Option<In2<'_, f64>>) -> PyResult<Self> {
        let covariance = covariance_from(covariance)?;
        Ok(Self {
            inner: native::MeasuredPoint {
                x,
                y,
                covariance,
                status: FitStatus::Converged,
            },
        })
    }

    #[getter]
    fn x(&self) -> f64 {
        self.inner.x
    }

    #[getter]
    fn y(&self) -> f64 {
        self.inner.y
    }

    #[getter]
    fn covariance(&self, py: Python<'_>) -> Option<Py<PyArray2<f64>>> {
        self.inner.covariance.map(|c| matrix(py, &c))
    }

    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl PyRepr for MeasuredPoint {
    fn py_repr(&self) -> String {
        let covariance = self.inner.covariance.map_or("None".into(), |c| {
            format!(
                "array([[{:?}, {:?}], [{:?}, {:?}]])",
                c[(0, 0)],
                c[(0, 1)],
                c[(1, 0)],
                c[(1, 1)]
            )
        });
        format!(
            "MeasuredPoint(x={}, y={}, covariance={covariance})",
            self.inner.x.py_repr(),
            self.inner.y.py_repr()
        )
    }
}

/// What a point argument may be: a point, a shape with a centre, or `(x, y)`.
#[derive(FromPyObject)]
pub enum PointArg<'py> {
    Point(PyRef<'py, MeasuredPoint>),
    Circle(PyRef<'py, Circle>),
    Ellipse(PyRef<'py, Ellipse>),
    Rectangle(PyRef<'py, Rectangle>),
    Slot(PyRef<'py, Slot>),
    Pair((f64, f64)),
}

impl From<PointArg<'_>> for native::MeasuredPoint {
    fn from(p: PointArg<'_>) -> Self {
        match p {
            PointArg::Point(p) => p.inner,
            PointArg::Circle(c) => (&c.fit).into(),
            PointArg::Ellipse(e) => (&e.fit).into(),
            PointArg::Rectangle(r) => (&r.fit).into(),
            PointArg::Slot(s) => (&s.fit).into(),
            PointArg::Pair((x, y)) => Self {
                x,
                y,
                covariance: None,
                status: FitStatus::Converged,
            },
        }
    }
}

/// How far a circle is off a reference circle.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Concentricity {
    pub distance: Measured,
    pub zone_diameter: Measured,
}

class_repr!(Concentricity(distance, zone_diameter));

#[pymethods]
impl Concentricity {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// The width of a `Gap` over the stretch where both edges have points.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct GapWidth {
    pub middle: Measured,
    pub smallest: Measured,
    pub largest: Measured,
    pub length: f64,
}

class_repr!(GapWidth(middle, smallest, largest, length));

#[pymethods]
impl GapWidth {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// Two edges measured against each other.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct Gap {
    pub angle: Measured,
    pub width: Option<GapWidth>,
    pub reject: Option<String>,
}

class_repr!(Gap(angle, width, reject));

#[pymethods]
impl Gap {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// The orientation of an edge.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Orientation {
    pub zone: Measured,
    pub angle: Measured,
}

class_repr!(Orientation(zone, angle));

#[pymethods]
impl Orientation {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl From<native::Orientation> for Orientation {
    fn from(o: native::Orientation) -> Self {
        Self {
            zone: o.zone.into(),
            angle: o.angle.into(),
        }
    }
}

/// The limits of a dimension.
#[pyclass(get_all, set_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}

class_repr!(Tolerance(lower, upper));

impl Tolerance {
    pub(crate) fn native(&self) -> native::Tolerance {
        native::Tolerance {
            lower: self.lower,
            upper: self.upper,
        }
    }
}

#[pymethods]
impl Tolerance {
    #[new]
    #[pyo3(signature = (lower=None, upper=None))]
    fn new(lower: Option<f64>, upper: Option<f64>) -> Self {
        Self { lower, upper }
    }

    /// Compare a measured value with the limits: `"pass"`, `"fail"` or `"uncertain"`.
    fn check(&self, measured: Measured, k: f64) -> PyResult<&'static str> {
        self.native()
            .check(measured.inner, k)
            .map(native::Verdict::as_str)
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// Distance between two points.
#[pyfunction]
fn point_point_distance(a: PointArg<'_>, b: PointArg<'_>) -> Measured {
    native::point_point_distance(a, b).into()
}

/// Distance of a point from an infinite line.
#[pyfunction]
fn point_line_distance(point: PointArg<'_>, line: &Line) -> Measured {
    native::point_line_distance(point, &line.fit).into()
}

/// Where two infinite lines cross.
#[pyfunction]
fn line_line_intersection(a: &Line, b: &Line) -> Option<MeasuredPoint> {
    native::line_line_intersection(&a.fit, &b.fit).map(|inner| MeasuredPoint { inner })
}

/// The smaller angle between two lines.
#[pyfunction]
fn line_line_angle(a: &Line, b: &Line) -> Measured {
    native::line_line_angle(&a.fit, &b.fit).into()
}

/// Distance from a line to the outline of a circle.
#[pyfunction]
fn line_circle_distance(line: &Line, circle: &Circle) -> Measured {
    native::line_circle_distance(&line.fit, &circle.fit).into()
}

/// Smallest distance between the outlines of two circles.
#[pyfunction]
fn circle_circle_distance(a: &Circle, b: &Circle) -> Measured {
    native::circle_circle_distance(&a.fit, &b.fit).into()
}

/// How far the centre of a circle is from that of a reference.
#[pyfunction]
fn concentricity(feature: &Circle, reference: &Circle) -> Concentricity {
    let c = native::concentricity(&feature.fit, &reference.fit);
    Concentricity {
        distance: c.distance.into(),
        zone_diameter: c.zone_diameter.into(),
    }
}

/// Diameter of a fitted circle.
#[pyfunction]
fn diameter(circle: &Circle) -> Measured {
    native::diameter(&circle.fit).into()
}

/// The width between two nearly parallel edges.
#[pyfunction]
fn gap(first: &Line, second: &Line, reference: &str, max_angle: f64) -> PyResult<Gap> {
    let reference = match reference {
        "mean" => native::GapReference::Mean,
        "first" => native::GapReference::First,
        "second" => native::GapReference::Second,
        other => {
            return Err(ConfigError::new_err(format!(
                "unknown gap reference '{other}'; expected 'mean', 'first', or 'second'"
            )));
        }
    };
    let g = native::gap(&first.fit, &second.fit, reference, max_angle).map_err(value_error)?;
    let (width, reject) = match g.width {
        Ok(w) => (
            Some(GapWidth {
                middle: w.middle.into(),
                smallest: w.smallest.into(),
                largest: w.largest.into(),
                length: w.length,
            }),
            None,
        ),
        Err(why) => (None, Some(why.as_str().to_string())),
    };
    Ok(Gap {
        angle: g.angle.into(),
        width,
        reject,
    })
}

/// How far an edge is from parallel to a reference.
#[pyfunction]
fn parallelism(measured: &Line, reference: &Line, length: f64) -> PyResult<Orientation> {
    native::parallelism(&measured.fit, &reference.fit, length)
        .map(Orientation::from)
        .map_err(value_error)
}

/// How far an edge is from square to a reference.
#[pyfunction]
fn perpendicularity(measured: &Line, reference: &Line, length: f64) -> PyResult<Orientation> {
    native::perpendicularity(&measured.fit, &reference.fit, length)
        .map(Orientation::from)
        .map_err(value_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Measured>()?;
    m.add_class::<MeasuredPoint>()?;
    m.add_class::<Concentricity>()?;
    m.add_class::<Gap>()?;
    m.add_class::<GapWidth>()?;
    m.add_class::<Orientation>()?;
    m.add_class::<Tolerance>()?;
    m.add_function(wrap_pyfunction!(point_point_distance, m)?)?;
    m.add_function(wrap_pyfunction!(point_line_distance, m)?)?;
    m.add_function(wrap_pyfunction!(line_line_intersection, m)?)?;
    m.add_function(wrap_pyfunction!(line_line_angle, m)?)?;
    m.add_function(wrap_pyfunction!(line_circle_distance, m)?)?;
    m.add_function(wrap_pyfunction!(circle_circle_distance, m)?)?;
    m.add_function(wrap_pyfunction!(concentricity, m)?)?;
    m.add_function(wrap_pyfunction!(diameter, m)?)?;
    m.add_function(wrap_pyfunction!(gap, m)?)?;
    m.add_function(wrap_pyfunction!(parallelism, m)?)?;
    m.add_function(wrap_pyfunction!(perpendicularity, m)?)?;
    Ok(())
}
