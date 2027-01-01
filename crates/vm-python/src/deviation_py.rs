//! Python bindings for `relate::contour_deviation`: an outline against a nominal contour.

use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::relate as native;

use crate::convert::points_from_float_array;
use crate::curve_py::Curve;
use crate::error::{ConfigError, value_error};
use crate::fit_py::matrix;
use crate::relate_py::{Measured, Tolerance};
use crate::repr::{PyRepr, class_repr};

/// A stretch of a contour outside its limits.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct ContourRange {
    pub s_start: f64,
    pub s_end: f64,
    pub peak: f64,
}

class_repr!(ContourRange(s_start, s_end, peak));

#[pymethods]
impl ContourRange {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// The motion that a best fit took out.
#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct ContourMotion {
    inner: native::ContourMotion,
}

#[pymethods]
impl ContourMotion {
    /// Rotation in radians.
    #[getter]
    fn angle(&self) -> f32 {
        self.inner.transform.rotation.angle()
    }

    #[getter]
    fn shift(&self) -> (f32, f32) {
        (self.inner.shift.x, self.inner.shift.y)
    }

    #[getter]
    fn largest(&self) -> f64 {
        self.inner.largest
    }

    /// `(3, 3)`: measured points onto the nominal contour.
    fn matrix(&self, py: Python<'_>) -> Py<PyArray2<f64>> {
        matrix(py, &self.inner.transform.to_homogeneous().cast::<f64>())
    }

    fn __repr__(&self) -> String {
        format!(
            "ContourMotion(angle={}, shift={}, largest={})",
            self.angle().py_repr(),
            self.shift().py_repr(),
            self.largest().py_repr()
        )
    }
}

/// The deviation of an outline from a nominal contour.
#[pyclass(skip_from_py_object)]
pub struct ContourDeviation {
    inner: native::ContourDeviation,
}

impl ContourDeviation {
    fn column(
        &self,
        py: Python<'_>,
        value: impl Fn(&native::ContourStation) -> Option<f64>,
    ) -> Py<PyArray1<f64>> {
        let stations = self.inner.stations.iter();
        let column: Vec<f64> = stations.map(|s| value(s).unwrap_or(f64::NAN)).collect();
        column.into_pyarray(py).unbind()
    }
}

#[pymethods]
impl ContourDeviation {
    /// `(N,)`: per station, its arc length on the nominal contour.
    #[getter]
    fn s(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.column(py, |s| s.s)
    }

    /// `(N,)`: per station, the signed deviation, NaN where nothing was measured.
    #[getter]
    fn deviation(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.column(py, |s| s.deviation)
    }

    #[getter]
    fn smallest(&self) -> Measured {
        self.inner.smallest.into()
    }

    #[getter]
    fn largest(&self) -> Measured {
        self.inner.largest.into()
    }

    #[getter]
    fn zone(&self) -> Measured {
        self.inner.zone.into()
    }

    #[getter]
    fn rms(&self) -> f64 {
        self.inner.rms
    }

    #[getter]
    fn seen(&self) -> f64 {
        self.inner.seen
    }

    #[getter]
    fn longest_unseen(&self) -> f64 {
        self.inner.longest_unseen
    }

    #[getter]
    fn motion(&self) -> Option<ContourMotion> {
        self.inner.motion.map(|inner| ContourMotion { inner })
    }

    /// The stretches of the contour outside `limits`.
    fn outside(&self, limits: &Tolerance) -> PyResult<Vec<ContourRange>> {
        let ranges = self.inner.outside(&limits.native()).map_err(value_error)?;
        let range = |r: native::ContourRange| ContourRange {
            s_start: r.s_start,
            s_end: r.s_end,
            peak: r.peak,
        };
        Ok(ranges.into_iter().map(range).collect())
    }

    /// Compare every station with `limits`: `"pass"`, `"fail"` or `"uncertain"`.
    fn check(&self, limits: &Tolerance, k: f64) -> PyResult<&'static str> {
        self.inner
            .check(&limits.native(), k)
            .map(native::Verdict::as_str)
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "ContourDeviation({} stations, smallest={}, largest={}, seen={})",
            self.inner.stations.len(),
            self.smallest().py_repr(),
            self.largest().py_repr(),
            self.seen().py_repr()
        )
    }
}

/// The signed deviation of measured edge points from a nominal contour.
#[pyfunction]
#[pyo3(signature = (nominal, stations, measured, max_unseen, point_sigma = None, alignment = "as_placed"))]
fn contour_deviation(
    py: Python<'_>,
    nominal: &Curve,
    stations: &Bound<'_, PyAny>,
    measured: &Bound<'_, PyAny>,
    max_unseen: f64,
    point_sigma: Option<f64>,
    alignment: &str,
) -> PyResult<ContourDeviation> {
    let mut cfg = native::ContourDeviationConfig::new(max_unseen);
    cfg.point_sigma = point_sigma;
    cfg.alignment = match alignment {
        "as_placed" => native::ContourAlignment::AsPlaced,
        "best_fit" => native::ContourAlignment::BestFit,
        other => {
            return Err(ConfigError::new_err(format!(
                "unknown alignment '{other}'; expected 'as_placed' or 'best_fit'"
            )));
        }
    };
    let stations = points_from_float_array(stations, "stations")?;
    let measured = points_from_float_array(measured, "measured")?;
    let measured: Vec<_> = measured.into_iter().map(Some).collect();
    let nominal = nominal.native();
    py.detach(|| native::contour_deviation(nominal, &stations, &measured, &cfg))
        .map(|inner| ContourDeviation { inner })
        .map_err(value_error)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ContourDeviation>()?;
    m.add_class::<ContourMotion>()?;
    m.add_class::<ContourRange>()?;
    m.add_function(wrap_pyfunction!(contour_deviation, m)?)?;
    Ok(())
}
