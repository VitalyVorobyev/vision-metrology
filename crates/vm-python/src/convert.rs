//! Conversion between numpy arrays and the library's types.
//!
//! ## Array arguments
//! Every array argument is read through [`InArray`], which accepts any memory layout. The
//! data is borrowed when it is C-ordered and aligned; otherwise numpy makes a C-ordered
//! copy first. The slice of the wrapped array is private to `InArray`, so no binding can
//! read a Fortran-ordered or strided buffer as row-major. Images are then copied into an
//! owned `Image`. The GIL is held for the whole call, conversion and algorithm alike.
//!
//! ## Dtype dispatch
//! Every algorithm in this library that is generic over `vm_primitives::Pixel`
//! (sealed over `u8`/`u16`/`f32`) is bound the same way here: [`AnyImage`] holds
//! whichever concrete `Image<P>` the input array's dtype selected, and
//! [`with_any_image!`] runs one generic function body against it — the same
//! trick as matching on a closed enum, since a generic closure over `P` cannot
//! be written directly in stable Rust. An unsupported dtype is a `ValueError`
//! naming the three that are.

use std::borrow::Cow;

use numpy::ndarray::{Dimension, Ix1, Ix2, IxDyn};
use numpy::{
    Element, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use vm_primitives::{Image, Point2f, Rect2f};

/// Build a native [`Rect2f`] from an `(x, y, width, height)` Python tuple.
#[inline]
pub(crate) fn to_rect(roi: (f32, f32, f32, f32)) -> Rect2f {
    Rect2f {
        x: roi.0,
        y: roi.1,
        width: roi.2,
        height: roi.3,
    }
}

/// A numpy array argument of element type `T` and dimension `D`, in any memory layout.
pub struct InArray<'py, T: Element, D: Dimension>(PyReadonlyArray<'py, T, D>);

pub type In1<'py, T> = InArray<'py, T, Ix1>;
pub type In2<'py, T> = InArray<'py, T, Ix2>;
pub type InDyn<'py, T> = InArray<'py, T, IxDyn>;

impl<'a, 'py, T: Element, D: Dimension> FromPyObject<'a, 'py> for InArray<'py, T, D> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        match obj.extract::<PyReadonlyArray<'py, T, D>>() {
            Ok(array) => Ok(Self(array)),
            Err(e) => Err(mismatch::<T, D>(&obj).unwrap_or_else(|| e.into())),
        }
    }
}

impl<T: Element + Copy, D: Dimension> InArray<'_, T, D> {
    pub fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    /// The elements in row-major (C) order, whatever the array's memory layout.
    pub fn row_major(&self) -> PyResult<Cow<'_, [T]>> {
        // `as_slice` also accepts Fortran order, so the order is checked first. It fails
        // for unaligned data, which the copy repairs.
        if self.0.is_c_contiguous()
            && let Ok(slice) = self.0.as_slice()
        {
            return Ok(Cow::Borrowed(slice));
        }
        // numpy copies any layout into an aligned, C-ordered array. rust-numpy's own views
        // are not used: they divide byte strides by the item size, which misreads a field
        // of a record array.
        let copy = PyArrayMethods::cast_array::<T>(&*self.0, false)?;
        Ok(Cow::Owned(copy.readonly().as_slice()?.to_vec()))
    }
}

/// Why `obj`, a numpy array, is not a `D`-dimensional array of `T`; `None` otherwise.
fn mismatch<T: Element, D: Dimension>(obj: &Bound<'_, PyAny>) -> Option<PyErr> {
    let array = obj.cast::<PyUntypedArray>().ok()?;
    if let Some(ndim) = D::NDIM
        && array.ndim() != ndim
    {
        return Some(PyTypeError::new_err(format!(
            "expected a {ndim}-D array, got shape {}",
            shape_text(array.shape())
        )));
    }
    let wanted = T::get_dtype(obj.py());
    (!array.dtype().is_equiv_to(&wanted)).then(|| {
        PyTypeError::new_err(format!(
            "expected a {wanted} array, got dtype {}",
            array.dtype()
        ))
    })
}

/// A shape as Python writes it: `(8, 8, 3)`, `(5,)`.
pub(crate) fn shape_text(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => {
            let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
            format!("({})", dims.join(", "))
        }
    }
}

/// Copy a 2-D array into an owned `Image<T>`, one row per image row.
pub(crate) fn image_from_numpy<T: Element + Copy>(
    _py: Python<'_>,
    array: &In2<'_, T>,
) -> PyResult<Image<T>> {
    let (h, w) = (array.shape()[0], array.shape()[1]);
    Image::from_vec(w, h, array.row_major()?.into_owned())
        .map_err(|e| PyValueError::new_err(format!("image error: {e}")))
}

/// The rows of an `(N, K)` array. `name` is the argument's name for the error message.
pub(crate) fn rows_from_numpy<const K: usize, T: Element + Copy>(
    array: &In2<'_, T>,
    name: &str,
) -> PyResult<Vec<[T; K]>> {
    if array.shape()[1] != K {
        return Err(PyValueError::new_err(format!(
            "{name} must be shape (N, {K}), got {}",
            shape_text(array.shape())
        )));
    }
    Ok(array.row_major()?.as_chunks::<K>().0.to_vec())
}

/// The `(x, y)` rows of an `(N, 2)` `float32` array as points.
pub(crate) fn points_from_numpy(array: &In2<'_, f32>, name: &str) -> PyResult<Vec<Point2f>> {
    let rows = rows_from_numpy::<2, f32>(array, name)?;
    Ok(rows.iter().map(|&[x, y]| Point2f::new(x, y)).collect())
}

/// As [`points_from_numpy`], for an argument that may also be `float64`, which is rounded
/// to `float32`.
pub(crate) fn points_from_float_array(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<Point2f>> {
    if let Ok(a) = obj.extract::<In2<'_, f32>>() {
        points_from_numpy(&a, name)
    } else if let Ok(a) = obj.extract::<In2<'_, f64>>() {
        let rows = rows_from_numpy::<2, f64>(&a, name)?;
        Ok(rows
            .iter()
            .map(|&[x, y]| Point2f::new(x as f32, y as f32))
            .collect())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be a 2-D (N, 2) float32 or float64 numpy array"
        )))
    }
}

/// An image of one of the three dtypes every generic detector accepts.
pub enum AnyImage {
    U8(Image<u8>),
    U16(Image<u16>),
    F32(Image<f32>),
}

/// Dispatch a numpy array of unknown dtype to the matching `Image<P>` variant.
///
/// Tries `uint8`, then `uint16`, then `float32`; numpy's own `FromPyObject`
/// for `PyReadonlyArray2<T>` does the dtype check, so this only has to try
/// each in turn. Anything else is a `ValueError`: one naming the shape for an
/// array that is not 2-D, else one naming the three dtypes that work.
pub(crate) fn any_image_from_numpy<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
) -> PyResult<AnyImage> {
    if let Ok(a) = img.extract::<In2<'py, u8>>() {
        return Ok(AnyImage::U8(image_from_numpy(py, &a)?));
    }
    if let Ok(a) = img.extract::<In2<'py, u16>>() {
        return Ok(AnyImage::U16(image_from_numpy(py, &a)?));
    }
    if let Ok(a) = img.extract::<In2<'py, f32>>() {
        return Ok(AnyImage::F32(image_from_numpy(py, &a)?));
    }
    if let Ok(a) = img.cast::<PyUntypedArray>()
        && a.ndim() != 2
    {
        return Err(PyValueError::new_err(format!(
            "expected a 2-D array, got shape {}",
            shape_text(a.shape())
        )));
    }
    Err(PyValueError::new_err(
        "unsupported array dtype: expected uint8, uint16 or float32",
    ))
}

/// Run `$body` with `$view` bound to the `ImageView<'_, P>` inside an
/// `AnyImage`, once per pixel type.
///
/// `$body` is written once in source but expanded three times — each
/// expansion is monomorphized independently against its own concrete `P`,
/// which is what lets this stand in for a generic closure over `Pixel`.
macro_rules! with_any_image {
    ($any:expr, $view:ident => $body:expr) => {
        match $any {
            $crate::convert::AnyImage::U8(img) => {
                let $view = img.as_view();
                $body
            }
            $crate::convert::AnyImage::U16(img) => {
                let $view = img.as_view();
                $body
            }
            $crate::convert::AnyImage::F32(img) => {
                let $view = img.as_view();
                $body
            }
        }
    };
}
pub(crate) use with_any_image;
