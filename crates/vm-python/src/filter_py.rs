//! Python bindings for `vm_primitives::filter`: exact box, binomial, 2-D median, and
//! grayscale morphology on `uint8`, and Gaussian on `float32`.
//!
//! The border is a string (`"clamp"`, `"reflect101"` or `"constant"`); `"constant"` takes its
//! fill value from `value`, and the other two ignore it.

use crate::convert::In2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::filter::{
    FilterWorkspace as NativeFilterWorkspace, binomial_with_border as native_binomial,
    black_hat_with_border as native_black_hat, box_mean_with_border as native_box_mean,
    close_gray_with_border as native_close_gray, dilate_gray_with_border as native_dilate_gray,
    erode_gray_with_border as native_erode_gray, gaussian_with_border as native_gaussian,
    median_with_border as native_median, morph_gradient_with_border as native_morph_gradient,
    open_gray_with_border as native_open_gray, top_hat_with_border as native_top_hat,
};
use vm_primitives::{BorderMode, Error, Image, ImageView};

use crate::config::parse_border;
use crate::convert::{any_image_from_numpy, image_from_numpy, with_any_image};
use crate::shared::Shared;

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

fn run_u8<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    border: &str,
    value: u8,
    f: impl FnOnce(&ImageView<'_, u8>, BorderMode<u8>) -> Result<Image<u8>, Error> + Send,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let (image, border) = u8_input(py, img, border, value)?;
    let out = py.detach(|| f(&image.as_view(), border));
    u8_output(py, out)
}

fn u8_input(
    py: Python<'_>,
    img: In2<'_, u8>,
    border: &str,
    value: u8,
) -> PyResult<(Image<u8>, BorderMode<u8>)> {
    Ok((image_from_numpy(py, &img)?, parse_border(border, value)?))
}

fn u8_output(py: Python<'_>, out: Result<Image<u8>, Error>) -> PyResult<Bound<'_, PyArray2<u8>>> {
    let out = out.map_err(|e| PyValueError::new_err(format!("{e}")))?;
    to_array(py, out.width(), out.height(), out.data().to_vec())
}

/// Box mean of width `2·radius + 1` on a `uint8` image, rounded half up. Exact in integers.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn box_mean<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| native_box_mean(v, radius, b))
}

/// Binomial smoothing of even `order` (2 to 12) on a `uint8` image. Exact in integers.
#[pyfunction]
#[pyo3(signature = (img, order, border="clamp", value=0))]
pub fn binomial<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    order: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| native_binomial(v, order, b))
}

/// Gaussian of standard deviation `sigma` (pixels) on a `uint8`, `uint16`, or `float32` image.
/// Below σ = 8 this is the exact FIR truncated at `ceil(3σ)`; from σ = 8 on, a three-box cascade.
#[pyfunction]
#[pyo3(signature = (img, sigma, border="clamp", value=0.0))]
pub fn gaussian<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    sigma: f32,
    border: &str,
    value: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let any = any_image_from_numpy(py, img)?;
    let border = parse_border(border, value)?;
    let out = py
        .detach(|| with_any_image!(any, view => native_gaussian(view, sigma, border)))
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    to_array(py, out.width(), out.height(), out.data().to_vec())
}

/// 2-D `(2·radius + 1)²` median filter on a `uint8` image, exact in integers.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn median<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| native_median(v, radius, b))
}

/// Grayscale `(2·radius + 1)²` erosion (box minimum) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn erode_gray<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| {
        native_erode_gray(v, radius, b)
    })
}

/// Grayscale `(2·radius + 1)²` dilation (box maximum) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn dilate_gray<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| {
        native_dilate_gray(v, radius, b)
    })
}

/// Grayscale morphological opening (`dilate(erode(img))`) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn open_gray<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| {
        native_open_gray(v, radius, b)
    })
}

/// Grayscale morphological closing (`erode(dilate(img))`) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn close_gray<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| {
        native_close_gray(v, radius, b)
    })
}

/// Grayscale morphological gradient (`dilate - erode`) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn morph_gradient<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| {
        native_morph_gradient(v, radius, b)
    })
}

/// White top-hat (`img - open(img)`) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn top_hat<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| native_top_hat(v, radius, b))
}

/// Black top-hat (`close(img) - img`) on a `uint8` image.
#[pyfunction]
#[pyo3(signature = (img, radius, border="clamp", value=0))]
pub fn black_hat<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    border: &str,
    value: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    run_u8(py, img, border, value, |v, b| {
        native_black_hat(v, radius, b)
    })
}

/// Reusable scratch buffers for all `filter` operators across frames.
#[pyclass]
#[derive(Default)]
pub struct FilterWorkspace {
    inner: Shared<NativeFilterWorkspace>,
}

#[pymethods]
impl FilterWorkspace {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Shared::new(NativeFilterWorkspace::new()),
        }
    }

    /// Box mean of width `2·radius + 1` on a `uint8` image, rounded half up.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn box_mean<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.box_mean_with_border(*v, radius, b)
        })
    }

    /// Binomial smoothing of even `order` (2 to 12) on a `uint8` image.
    #[pyo3(signature = (img, order, border="clamp", value=0))]
    pub fn binomial<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        order: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.binomial_with_border(*v, order, b)
        })
    }

    /// Gaussian of standard deviation `sigma` (pixels) on a `uint8`, `uint16`, or `float32` image.
    #[pyo3(signature = (img, sigma, border="clamp", value=0.0))]
    pub fn gaussian<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
        sigma: f32,
        border: &str,
        value: f32,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let any = any_image_from_numpy(py, img)?;
        let border = parse_border(border, value)?;
        let out = self
            .inner
            .with(
                py,
                |ws| with_any_image!(any, view => ws.gaussian_with_border(view, sigma, border)),
            )
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        to_array(py, out.width(), out.height(), out.data().to_vec())
    }

    /// 2-D `(2·radius + 1)²` median filter on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn median<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.median_with_border(*v, radius, b)
        })
    }

    /// Grayscale `(2·radius + 1)²` erosion (box minimum) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn erode_gray<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.erode_gray_with_border(*v, radius, b)
        })
    }

    /// Grayscale `(2·radius + 1)²` dilation (box maximum) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn dilate_gray<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.dilate_gray_with_border(*v, radius, b)
        })
    }

    /// Grayscale morphological opening (`dilate(erode(img))`) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn open_gray<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.open_gray_with_border(*v, radius, b)
        })
    }

    /// Grayscale morphological closing (`erode(dilate(img))`) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn close_gray<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.close_gray_with_border(*v, radius, b)
        })
    }

    /// Grayscale morphological gradient (`dilate - erode`) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn morph_gradient<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.morph_gradient_with_border(*v, radius, b)
        })
    }

    /// White top-hat (`img - open(img)`) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn top_hat<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.top_hat_with_border(*v, radius, b)
        })
    }

    /// Black top-hat (`close(img) - img`) on a `uint8` image.
    #[pyo3(signature = (img, radius, border="clamp", value=0))]
    pub fn black_hat<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        border: &str,
        value: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.run(py, img, border, value, move |ws, v, b| {
            ws.black_hat_with_border(*v, radius, b)
        })
    }
}

impl FilterWorkspace {
    fn run<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        border: &str,
        value: u8,
        f: impl FnOnce(
            &mut NativeFilterWorkspace,
            &ImageView<'_, u8>,
            BorderMode<u8>,
        ) -> Result<Image<u8>, Error>
        + Send,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let (image, border) = u8_input(py, img, border, value)?;
        let out = self.inner.with(py, |ws| f(ws, &image.as_view(), border));
        u8_output(py, out)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FilterWorkspace>()?;
    m.add_function(pyo3::wrap_pyfunction!(box_mean, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(binomial, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(gaussian, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(median, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(erode_gray, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(dilate_gray, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(open_gray, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(close_gray, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(morph_gradient, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(top_hat, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(black_hat, m)?)?;
    Ok(())
}
