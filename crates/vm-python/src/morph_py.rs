//! Python bindings for `morph`: binary morphology, distance transforms, thinning.
//!
//! Every function here operates on `uint8` binary images (`> 0` is
//! foreground) — the underlying Rust functions are genuinely `u8`-only
//! (`erode_binary`, `chamfer_distance`, ...), so there is no dtype
//! dispatch to add.

use crate::convert::In2;
use crate::error::ConfigError;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::morph::{
    StructuringElement, chamfer_distance as native_chamfer_distance, close_binary, dilate_binary,
    erode_binary, euclidean_distance as native_euclidean_distance, open_binary, thin_binary,
};

use crate::convert::{image_from_numpy, image_to_numpy};

fn parse_se(shape: &str, radius: usize) -> PyResult<StructuringElement> {
    match shape {
        "square" => Ok(StructuringElement::Square(radius)),
        "disk" => Ok(StructuringElement::Disk(radius)),
        other => Err(ConfigError::new_err(format!(
            "shape must be 'square' or 'disk', got '{other}'"
        ))),
    }
}

macro_rules! morph_fn {
    ($name:ident, $native:ident, $py_name:literal) => {
        #[pyfunction]
        #[pyo3(name = $py_name, signature = (img, shape="square", radius=1))]
        pub fn $name<'py>(
            py: Python<'py>,
            img: In2<'py, u8>,
            shape: &str,
            radius: usize,
        ) -> PyResult<Bound<'py, PyArray2<u8>>> {
            let image = image_from_numpy(py, &img)?;
            let se = parse_se(shape, radius)?;
            let out = py.detach(|| $native(&image.as_view(), &se));
            Ok(numpy::ndarray::Array2::from_shape_vec(
                (out.height(), out.width()),
                out.data().to_vec(),
            )
            .map_err(|e| PyValueError::new_err(format!("{e}")))?
            .into_pyarray(py))
        }
    };
}

morph_fn!(erode, erode_binary, "erode");
morph_fn!(dilate, dilate_binary, "dilate");
morph_fn!(open_, open_binary, "open");
morph_fn!(close_, close_binary, "close");

/// Zhang-Suen skeletonisation of a binary image.
#[pyfunction]
pub fn thin<'py>(py: Python<'py>, img: In2<'py, u8>) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let image = image_from_numpy(py, &img)?;
    let out = py.detach(|| thin_binary(image.as_view()));
    Ok(
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?
            .into_pyarray(py),
    )
}

/// 3-4 chamfer approximation to the Euclidean distance transform, within 5.7 %.
#[pyfunction]
pub fn chamfer_distance<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let image = image_from_numpy(py, &img)?;
    let out = py.detach(|| native_chamfer_distance(image.as_view()));
    Ok(
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?
            .into_pyarray(py),
    )
}

/// Exact Euclidean distance to the nearest non-zero pixel.
#[pyfunction]
pub fn euclidean_distance<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let image = image_from_numpy(py, &img)?;
    let out = py.detach(|| native_euclidean_distance(&image));
    image_to_numpy(py, out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(erode, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(dilate, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(open_, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(close_, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(thin, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(chamfer_distance, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(euclidean_distance, m)?)?;
    Ok(())
}
