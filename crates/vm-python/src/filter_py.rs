//! Python bindings for `vm_primitives::filter`: exact box, binomial, and 2-D median on `uint8`,
//! and Gaussian on `float32`.
//!
//! The border is a string (`"clamp"`, `"reflect101"` or `"constant"`); `"constant"` takes its
//! fill value from `value`, and the other two ignore it.

use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::filter::{
    FilterWorkspace as NativeFilterWorkspace, binomial as native_binomial,
    box_mean as native_box_mean, gaussian as native_gaussian, median as native_median,
};

use crate::config::parse_border;
use crate::convert::{image_from_numpy, image_from_numpy_u8};

fn to_array<'py, T: numpy::Element>(
    py: Python<'py>,
    w: usize,
    h: usize,
    data: Vec<T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    Ok(numpy::ndarray::Array2::from_shape_vec((h, w), data)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?
        .into_pyarray(py))
}

/// Box mean of width `2·radius + 1` on a `uint8` image, rounded half up. Exact in integers.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn box_mean<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let image = image_from_numpy_u8(py, &img)?;
    let border = parse_border(border, value)?;
    let out = native_box_mean(&image.as_view(), radius, border)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    to_array(py, out.width(), out.height(), out.data().to_vec())
}

/// Binomial smoothing of even `order` (2 to 12) on a `uint8` image. Exact in integers.
#[pyfunction]
#[pyo3(signature = (img, order, border="clamp", value=0))]
pub fn binomial<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
    order: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let image = image_from_numpy_u8(py, &img)?;
    let border = parse_border(border, value)?;
    let out = native_binomial(&image.as_view(), order, border)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    to_array(py, out.width(), out.height(), out.data().to_vec())
}

/// Gaussian of standard deviation `sigma` (pixels) on a `float32` image. Below σ = 8 this is the
/// exact FIR truncated at `ceil(3σ)`; from σ = 8 on, a three-box cascade.
#[pyfunction]
#[pyo3(signature = (img, sigma, border="clamp", value=0.0))]
pub fn gaussian<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, f32>,
    sigma: f64,
    border: &str,
    value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let image = image_from_numpy(py, &img)?;
    let border = parse_border(border, value)?;
    let out = native_gaussian(&image.as_view(), sigma, border)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    to_array(py, out.width(), out.height(), out.data().to_vec())
}

/// 2-D `(2·radius + 1)²` median filter on a `uint8` image, exact in integers.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn median<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let image = image_from_numpy_u8(py, &img)?;
    let border = parse_border(border, value)?;
    let out = native_median(&image.as_view(), radius, border)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    to_array(py, out.width(), out.height(), out.data().to_vec())
}

/// Reusable scratch buffers for `box_mean`, `binomial`, `gaussian`, and `median` across frames.
#[pyclass]
#[derive(Default)]
pub struct FilterWorkspace {
    inner: NativeFilterWorkspace,
}

#[pymethods]
impl FilterWorkspace {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: NativeFilterWorkspace::new(),
        }
    }

    /// Box mean of width `2·radius + 1` on a `uint8` image, rounded half up.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn box_mean<'py>(
        &mut self,
        py: Python<'py>,
        img: PyReadonlyArray2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let image = image_from_numpy_u8(py, &img)?;
        let border = parse_border(border, value)?;
        let out = self
            .inner
            .box_mean(&image.as_view(), radius, border)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        to_array(py, out.width(), out.height(), out.data().to_vec())
    }

    /// Binomial smoothing of even `order` (2 to 12) on a `uint8` image.
    #[pyo3(signature = (img, order, border="clamp", value=0))]
    pub fn binomial<'py>(
        &mut self,
        py: Python<'py>,
        img: PyReadonlyArray2<'py, u8>,
        order: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let image = image_from_numpy_u8(py, &img)?;
        let border = parse_border(border, value)?;
        let out = self
            .inner
            .binomial(&image.as_view(), order, border)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        to_array(py, out.width(), out.height(), out.data().to_vec())
    }

    /// Gaussian of standard deviation `sigma` (pixels) on a `float32` image.
    #[pyo3(signature = (img, sigma, border="clamp", value=0.0))]
    pub fn gaussian<'py>(
        &mut self,
        py: Python<'py>,
        img: PyReadonlyArray2<'py, f32>,
        sigma: f64,
        border: &str,
        value: f32,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let image = image_from_numpy(py, &img)?;
        let border = parse_border(border, value)?;
        let out = self
            .inner
            .gaussian(&image.as_view(), sigma, border)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        to_array(py, out.width(), out.height(), out.data().to_vec())
    }

    /// 2-D `(2·radius + 1)²` median filter on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn median<'py>(
        &mut self,
        py: Python<'py>,
        img: PyReadonlyArray2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let image = image_from_numpy_u8(py, &img)?;
        let border = parse_border(border, value)?;
        let out = self
            .inner
            .median(&image.as_view(), radius, border)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        to_array(py, out.width(), out.height(), out.data().to_vec())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FilterWorkspace>()?;
    m.add_function(pyo3::wrap_pyfunction!(box_mean, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(binomial, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(gaussian, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(median, m)?)?;
    Ok(())
}
