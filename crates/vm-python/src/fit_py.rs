//! Fitted lines, circles, ellipses, rectangles and slots.
//!
//! Each class holds the native fit, so that `relate` can propagate its covariance.

use nalgebra::SMatrix;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit::{self, Fit};
use vm_primitives::{Circle2f, Ellipse2f, Error, Line2f, OrientedRect2f, Point2f, Slot2f, Vec2f};

use crate::config::FitConfig;
use crate::convert::{Coords, In2, refuse_masked, rows_from_numpy};
use crate::error::value_error;
use crate::repr::{PyRepr, opt};

/// A matrix as a new `(N, N)` float64 array.
pub(crate) fn matrix<const N: usize>(py: Python<'_>, m: &SMatrix<f64, N, N>) -> Py<PyArray2<f64>> {
    Array2::from_shape_fn((N, N), |(r, c)| m[(r, c)])
        .into_pyarray(py)
        .unbind()
}

/// The `(N, N)` covariance argument of a constructor.
pub(crate) fn covariance_from<const N: usize>(
    array: Option<In2<'_, f64>>,
) -> PyResult<Option<SMatrix<f64, N, N>>> {
    let Some(array) = array else { return Ok(None) };
    let rows = rows_from_numpy::<N, f64>(&array, "covariance")?;
    if rows.len() != N {
        return Err(PyValueError::new_err(format!(
            "covariance must be shape ({N}, {N}), got ({}, {N})",
            rows.len()
        )));
    }
    Ok(Some(SMatrix::from_fn(|r, c| rows[r][c])))
}

/// A class around a `Fit`, with the getters that every one of them has.
macro_rules! fit_class {
    ($(#[$doc:meta])+ $name:ident($model:ty) { $($own:tt)* }) => {
        $(#[$doc])+
        #[pyclass(skip_from_py_object)]
        #[derive(Debug, Clone)]
        pub struct $name {
            pub(crate) fit: Fit<$model>,
            /// Without a status for a part of a contour, which does not say.
            pub(crate) status: Option<&'static str>,
        }

        impl From<Fit<$model>> for $name {
            fn from(fit: Fit<$model>) -> Self {
                Self { status: Some(fit.status.as_str()), fit }
            }
        }

        #[pymethods]
        impl $name {
            /// RMS distance of the points used from the shape, in the units of the points.
            #[getter]
            fn rms(&self) -> f32 {
                self.fit.rms
            }

            /// Largest distance of a point used from the shape.
            #[getter]
            fn max_dev(&self) -> f32 {
                self.fit.max_dev
            }

            /// How many input points the fit used.
            #[getter]
            fn n_used(&self) -> usize {
                self.fit.n_used
            }

            /// Covariance of the parameters, or `None` when the fit cannot state one.
            #[getter]
            fn covariance(&self, py: Python<'_>) -> Option<Py<PyArray2<f64>>> {
                self.fit.covariance().map(|c| matrix(py, &c))
            }

            /// The standard deviation of one point that `covariance` uses.
            #[getter]
            fn point_sigma(&self) -> Option<f64> {
                self.fit.point_sigma()
            }

            /// The same fit with the standard deviation of one point known.
            fn with_point_sigma(&self, sigma: f64) -> PyResult<Self> {
                let fit = self.fit.clone().with_point_sigma(sigma).map_err(value_error)?;
                Ok(Self { fit, status: self.status })
            }

            $($own)*
        }
    };
}

fit_class! {
    /// A fitted line.
    Line(Line2f) {
        /// X coordinate of a point on the line.
        #[getter]
        fn px(&self) -> f32 {
            self.fit.model.p.x
        }

        /// Y coordinate of a point on the line.
        #[getter]
        fn py(&self) -> f32 {
            self.fit.model.p.y
        }

        /// X component of the unit direction vector.
        #[getter]
        fn dx(&self) -> f32 {
            self.fit.model.dir.x
        }

        /// Y component of the unit direction vector.
        #[getter]
        fn dy(&self) -> f32 {
            self.fit.model.dir.y
        }

        /// How the fit ended, or `None` on a part of a contour.
        #[getter]
        fn status(&self) -> Option<&'static str> {
            self.status
        }

        /// Where the points used begin and end along the line, from `(px, py)`.
        #[getter]
        fn extent(&self) -> (f64, f64) {
            self.fit.extent()
        }

        /// A line that was not fitted here, such as a datum.
        #[staticmethod]
        #[pyo3(signature = (p, direction, extent, covariance=None))]
        fn known(
            p: (f32, f32),
            direction: (f32, f32),
            extent: (f64, f64),
            covariance: Option<In2<'_, f64>>,
        ) -> PyResult<Self> {
            let model = Line2f {
                p: Point2f::new(p.0, p.1),
                dir: Vec2f::new(direction.0, direction.1),
            };
            let covariance = covariance_from(covariance)?;
            Fit::<Line2f>::known(model, extent, covariance).map(Self::from).map_err(value_error)
        }

        fn __repr__(&self) -> String {
            format!(
                "Line(p=({:.3},{:.3}), dir=({:.4},{:.4}), rms={:.4}, max_dev={:.4}, n_used={}, status={})",
                self.px(), self.py(), self.dx(), self.dy(),
                self.fit.rms, self.fit.max_dev, self.fit.n_used, opt(&self.status)
            )
        }
    }
}

fit_class! {
    /// A fitted circle.
    Circle(Circle2f) {
        /// X coordinate of the centre.
        #[getter]
        fn cx(&self) -> f32 {
            self.fit.model.center.x
        }

        /// Y coordinate of the centre.
        #[getter]
        fn cy(&self) -> f32 {
            self.fit.model.center.y
        }

        /// Radius.
        #[getter]
        fn r(&self) -> f32 {
            self.fit.model.radius
        }

        /// How the fit ended, or `None` on a part of a contour.
        #[getter]
        fn status(&self) -> Option<&'static str> {
            self.status
        }

        /// A circle that was not fitted here, such as a nominal one.
        #[staticmethod]
        #[pyo3(signature = (center, radius, covariance=None))]
        fn known(
            center: (f32, f32),
            radius: f32,
            covariance: Option<In2<'_, f64>>,
        ) -> PyResult<Self> {
            let model = Circle2f { center: Point2f::new(center.0, center.1), radius };
            let covariance = covariance_from(covariance)?;
            Fit::<Circle2f>::known(model, covariance).map(Self::from).map_err(value_error)
        }

        fn __repr__(&self) -> String {
            format!(
                "Circle(cx={:.3}, cy={:.3}, r={:.3}, rms={:.4}, max_dev={:.4}, n_used={}, status={})",
                self.cx(), self.cy(), self.r(),
                self.fit.rms, self.fit.max_dev, self.fit.n_used, opt(&self.status)
            )
        }
    }
}

fit_class! {
    /// A fitted ellipse in geometric form.
    Ellipse(Ellipse2f) {
        /// X coordinate of the centre.
        #[getter]
        fn cx(&self) -> f32 {
            self.fit.model.center.x
        }

        /// Y coordinate of the centre.
        #[getter]
        fn cy(&self) -> f32 {
            self.fit.model.center.y
        }

        /// Semi-major axis.
        #[getter]
        fn a(&self) -> f32 {
            self.fit.model.semi_major()
        }

        /// Semi-minor axis.
        #[getter]
        fn b(&self) -> f32 {
            self.fit.model.semi_minor()
        }

        /// Direction of the major axis in radians.
        #[getter]
        fn angle(&self) -> f32 {
            self.fit.model.angle
        }

        /// How the fit ended.
        #[getter]
        fn status(&self) -> &'static str {
            self.fit.status.as_str()
        }

        fn __repr__(&self) -> String {
            format!(
                "Ellipse(cx={:.3}, cy={:.3}, a={:.3}, b={:.3}, angle={:.4}, rms={:.4}, max_dev={:.4}, n_used={}, status='{}')",
                self.cx(), self.cy(), self.a(), self.b(), self.angle(),
                self.fit.rms, self.fit.max_dev, self.fit.n_used, self.status()
            )
        }
    }
}

fit_class! {
    /// A fitted rectangle.
    Rectangle(OrientedRect2f) {
        /// X coordinate of the centre.
        #[getter]
        fn cx(&self) -> f32 {
            self.fit.model.center.x
        }

        /// Y coordinate of the centre.
        #[getter]
        fn cy(&self) -> f32 {
            self.fit.model.center.y
        }

        /// Half the size along `angle`.
        #[getter]
        fn hx(&self) -> f32 {
            self.fit.model.half_size.x
        }

        /// Half the size across `angle`.
        #[getter]
        fn hy(&self) -> f32 {
            self.fit.model.half_size.y
        }

        /// Direction of `hx` in radians.
        #[getter]
        fn angle(&self) -> f32 {
            self.fit.model.angle
        }

        /// The four corners.
        #[getter]
        fn corners(&self) -> Vec<(f32, f32)> {
            self.fit.model.corners().iter().map(|p| (p.x, p.y)).collect()
        }

        /// How the fit ended.
        #[getter]
        fn status(&self) -> &'static str {
            self.fit.status.as_str()
        }

        fn __repr__(&self) -> String {
            format!(
                "Rectangle(cx={:.3}, cy={:.3}, hx={:.3}, hy={:.3}, angle={:.4}, rms={:.4}, max_dev={:.4}, n_used={}, status='{}')",
                self.cx(), self.cy(), self.hx(), self.hy(), self.angle(),
                self.fit.rms, self.fit.max_dev, self.fit.n_used, self.status()
            )
        }
    }
}

fit_class! {
    /// A fitted slot.
    Slot(Slot2f) {
        /// X coordinate of the centre.
        #[getter]
        fn cx(&self) -> f32 {
            self.fit.model.center.x
        }

        /// Y coordinate of the centre.
        #[getter]
        fn cy(&self) -> f32 {
            self.fit.model.center.y
        }

        /// Distance from the centre to that of a round end.
        #[getter]
        fn half_length(&self) -> f32 {
            self.fit.model.half_length
        }

        /// Radius of the ends, half the width.
        #[getter]
        fn radius(&self) -> f32 {
            self.fit.model.radius
        }

        /// Direction of the slot in radians.
        #[getter]
        fn angle(&self) -> f32 {
            self.fit.model.angle
        }

        /// The centres of the two round ends.
        #[getter]
        fn end_centers(&self) -> Vec<(f32, f32)> {
            self.fit.model.end_centers().iter().map(|p| (p.x, p.y)).collect()
        }

        /// How the fit ended.
        #[getter]
        fn status(&self) -> &'static str {
            self.fit.status.as_str()
        }

        fn __repr__(&self) -> String {
            format!(
                "Slot(cx={:.3}, cy={:.3}, half_length={:.3}, radius={:.3}, angle={:.4}, rms={:.4}, max_dev={:.4}, n_used={}, status='{}')",
                self.cx(), self.cy(), self.half_length(), self.radius(), self.angle(),
                self.fit.rms, self.fit.max_dev, self.fit.n_used, self.status()
            )
        }
    }
}

/// The value and the text of the error, one of them `None`.
fn split<M, T: From<Fit<M>>>(part: Result<Fit<M>, Error>) -> (Option<T>, Option<String>) {
    match part {
        Ok(fit) => (Some(fit.into()), None),
        Err(e) => (None, Some(e.to_string())),
    }
}

fn split_all<M, T: From<Fit<M>>, const N: usize>(
    parts: [Result<Fit<M>, Error>; N],
) -> (Vec<Option<T>>, Vec<Option<String>>) {
    parts.into_iter().map(split).unzip()
}

/// What `fit_rect` found: the rectangle, and each side alone.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct RectFit {
    pub rect: Option<Rectangle>,
    pub rect_error: Option<String>,
    pub sides: Vec<Option<Line>>,
    pub side_errors: Vec<Option<String>>,
}

impl From<fit::RectFit> for RectFit {
    fn from(f: fit::RectFit) -> Self {
        let (rect, rect_error) = split(f.rect);
        let (sides, side_errors) = split_all(f.sides);
        Self {
            rect,
            rect_error,
            sides,
            side_errors,
        }
    }
}

#[pymethods]
impl RectFit {
    fn __repr__(&self) -> String {
        let rect = self
            .rect
            .as_ref()
            .map_or("None".into(), Rectangle::__repr__);
        let found = self.sides.iter().flatten().count();
        format!(
            "RectFit(rect={rect}, rect_error={}, sides_found={found}, side_errors={})",
            self.rect_error.py_repr(),
            self.side_errors.py_repr()
        )
    }
}

/// What `fit_slot` found: the slot, and each side and end alone.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct SlotFit {
    pub slot: Option<Slot>,
    pub slot_error: Option<String>,
    pub sides: Vec<Option<Line>>,
    pub side_errors: Vec<Option<String>>,
    pub ends: Vec<Option<Circle>>,
    pub end_errors: Vec<Option<String>>,
}

impl From<fit::SlotFit> for SlotFit {
    fn from(f: fit::SlotFit) -> Self {
        let (slot, slot_error) = split(f.slot);
        let (sides, side_errors) = split_all(f.sides);
        let (ends, end_errors) = split_all(f.ends);
        Self {
            slot,
            slot_error,
            sides,
            side_errors,
            ends,
            end_errors,
        }
    }
}

#[pymethods]
impl SlotFit {
    fn __repr__(&self) -> String {
        let slot = self.slot.as_ref().map_or("None".into(), Slot::__repr__);
        let sides = self.sides.iter().flatten().count();
        let ends = self.ends.iter().flatten().count();
        format!(
            "SlotFit(slot={slot}, slot_error={}, sides_found={sides}, side_errors={}, \
             ends_found={ends}, end_errors={})",
            self.slot_error.py_repr(),
            self.side_errors.py_repr(),
            self.end_errors.py_repr()
        )
    }
}

/// The points of `N` parts of a shape: a list of `(M, 2)` arrays, or one `(N, M, 2)` array.
pub struct Parts<'py, const N: usize>(Vec<Coords<'py>>);

impl<'a, 'py, const N: usize> FromPyObject<'a, 'py> for Parts<'py, N> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        refuse_masked(&obj)?;
        let parts = obj
            .try_iter()?
            .map(|part| part?.extract())
            .collect::<PyResult<Vec<_>>>()?;
        if parts.len() != N {
            return Err(PyValueError::new_err(format!(
                "expected {N} arrays of points, got {}",
                parts.len()
            )));
        }
        Ok(Self(parts))
    }
}

impl<const N: usize> Parts<'_, N> {
    fn points(&self, name: &str) -> PyResult<[Vec<Point2f>; N]> {
        let mut out = [const { Vec::new() }; N];
        for (points, part) in out.iter_mut().zip(&self.0) {
            *points = part.points(name)?;
        }
        Ok(out)
    }
}

/// Fit a rectangle to the points of its four sides.
#[pyfunction]
#[pyo3(signature = (sides, config=None))]
pub fn fit_rect(
    py: Python<'_>,
    sides: Parts<'_, 4>,
    config: Option<FitConfig>,
) -> PyResult<RectFit> {
    let cfg = config.unwrap_or_default().to_native()?;
    let sides = sides.points("sides")?;
    py.detach(|| fit::fit_rect(sides.each_ref().map(Vec::as_slice), &cfg))
        .map(RectFit::from)
        .map_err(value_error)
}

/// Fit a slot to the points of its two sides and two ends.
#[pyfunction]
#[pyo3(signature = (sides, ends, config=None))]
pub fn fit_slot(
    py: Python<'_>,
    sides: Parts<'_, 2>,
    ends: Parts<'_, 2>,
    config: Option<FitConfig>,
) -> PyResult<SlotFit> {
    let cfg = config.unwrap_or_default().to_native()?;
    let (sides, ends) = (sides.points("sides")?, ends.points("ends")?);
    let run = || {
        fit::fit_slot(
            sides.each_ref().map(Vec::as_slice),
            ends.each_ref().map(Vec::as_slice),
            &cfg,
        )
    };
    py.detach(run).map(SlotFit::from).map_err(value_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Line>()?;
    m.add_class::<Circle>()?;
    m.add_class::<Ellipse>()?;
    m.add_class::<Rectangle>()?;
    m.add_class::<Slot>()?;
    m.add_class::<RectFit>()?;
    m.add_class::<SlotFit>()?;
    m.add_function(wrap_pyfunction!(fit_rect, m)?)?;
    m.add_function(wrap_pyfunction!(fit_slot, m)?)?;
    Ok(())
}
