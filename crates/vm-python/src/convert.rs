//! Conversion between numpy arrays and the library's types.
//!
//! ## Array arguments
//! Every array argument is read through [`InArray`], which accepts any memory layout and
//! either byte order, and refuses a `numpy.ma` masked array. The slice of the wrapped array
//! is private to `InArray`, so no binding can read a Fortran-ordered or strided buffer as
//! row-major.
//!
//! ## The GIL
//! A call reads its arrays with the GIL held, into memory that only Rust owns, and then
//! releases the GIL to work. Every way out of this module returns owned data (an `Image`, a
//! `Vec`), so no reference into NumPy's memory can be captured by the released part: another
//! thread that writes to an array during a call changes nothing that the call reads.
//!
//! ## Dtype dispatch
//! Every algorithm in this library that is generic over `vm_primitives::Pixel`
//! (sealed over `u8`/`u16`/`f32`) is bound the same way here: [`AnyImage`] holds
//! whichever concrete `Image<P>` the input array's dtype selected, and
//! [`with_any_image!`] runs one generic function body against it — the same
//! trick as matching on a closed enum, since a generic closure over `P` cannot
//! be written directly in stable Rust. An unsupported dtype is a `ValueError`
//! naming the three that are.

use crate::error::value_error_in;
use numpy::ndarray::{Dimension, Ix1, Ix2, IxDyn};
use numpy::{
    Element, IntoPyArray, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;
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

/// A numpy array argument of element type `T` and dimension `D`, in any memory layout and
/// byte order.
pub struct InArray<'py, T: Element, D: Dimension>(PyReadonlyArray<'py, T, D>);

pub type In1<'py, T> = InArray<'py, T, Ix1>;
pub type In2<'py, T> = InArray<'py, T, Ix2>;
pub type InDyn<'py, T> = InArray<'py, T, IxDyn>;

impl<'a, 'py, T: Element, D: Dimension> FromPyObject<'a, 'py> for InArray<'py, T, D> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        refuse_masked(&obj)?;
        let error = match obj.extract::<PyReadonlyArray<'py, T, D>>() {
            Ok(array) => return Ok(Self(array)),
            Err(e) => e,
        };
        if let Some(native) = native_order::<T>(&obj)?
            && let Ok(array) = native.extract::<PyReadonlyArray<'py, T, D>>()
        {
            return Ok(Self(array));
        }
        Err(mismatch::<T, D>(&obj).unwrap_or_else(|| error.into()))
    }
}

/// A `TypeError` for a `numpy.ma` masked array. It is an `ndarray` whose data would be read
/// without its mask, so the masked elements would count like any other.
pub(crate) fn refuse_masked(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    static MASKED: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    if obj.cast::<PyUntypedArray>().is_ok()
        && obj.is_instance(MASKED.import(obj.py(), "numpy.ma", "MaskedArray")?)?
    {
        return Err(PyTypeError::new_err(
            "a numpy.ma masked array is not accepted, because the mask would be ignored: \
             pass `a.filled(value)` to replace the masked elements, or `a.data` to use them \
             all",
        ));
    }
    Ok(())
}

/// A C-ordered copy in native byte order of an array of `T` stored in the other one; `None`
/// for anything else.
fn native_order<'py, T: Element>(obj: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(array) = obj.cast::<PyUntypedArray>() else {
        return Ok(None);
    };
    let (got, wanted) = (array.dtype(), T::get_dtype(obj.py()));
    let swapped = got.is_native_byteorder() == Some(false)
        && got.kind() == wanted.kind()
        && got.itemsize() == wanted.itemsize();
    swapped
        .then(|| obj.call_method1("astype", (wanted, "C")))
        .transpose()
}

impl<T: Element + Copy, D: Dimension> InArray<'_, T, D> {
    pub fn shape(&self) -> Vec<usize> {
        self.0.shape().to_vec()
    }

    /// What was received, for an error about the shape: `dtype float64 and shape (8, 8)`.
    pub fn received(&self) -> String {
        dtype_and_shape(self.0.as_untyped())
    }

    /// A copy of the elements in row-major (C) order, whatever the array's memory layout.
    pub fn row_major(&self) -> PyResult<Vec<T>> {
        // `as_slice` also accepts Fortran order, so the order is checked first. It fails
        // for unaligned data, which the copy repairs.
        if self.0.is_c_contiguous()
            && let Ok(slice) = self.0.as_slice()
        {
            return Ok(slice.to_vec());
        }
        // numpy copies any layout into an aligned, C-ordered array. rust-numpy's own views
        // are not used: they divide byte strides by the item size, which misreads a field
        // of a record array.
        let copy = PyArrayMethods::cast_array::<T>(&*self.0, false)?;
        Ok(copy.readonly().as_slice()?.to_vec())
    }
}

impl<D: Dimension> InArray<'_, bool, D> {
    /// The elements in row-major order. They are read as bytes, any but 0 meaning true, as
    /// in numpy: a `bool` view of other data holds values that no Rust `bool` may hold.
    pub fn truths(&self) -> PyResult<Vec<bool>> {
        let py = self.0.py();
        let bytes = self
            .0
            .call_method1("view", (u8::get_dtype(py),))?
            .extract::<InArray<'_, u8, D>>()?;
        Ok(bytes.row_major()?.into_iter().map(|b| b != 0).collect())
    }
}

/// Why `obj`, a numpy array, is not a `D`-dimensional array of `T`; `None` otherwise.
fn mismatch<T: Element, D: Dimension>(obj: &Bound<'_, PyAny>) -> Option<PyErr> {
    let array = obj.cast::<PyUntypedArray>().ok()?;
    let wanted = T::get_dtype(obj.py());
    let wrong_ndim = D::NDIM.is_some_and(|ndim| array.ndim() != ndim);
    (wrong_ndim || !array.dtype().is_equiv_to(&wanted)).then(|| {
        let ndim = D::NDIM.map_or_else(String::new, |ndim| format!("{ndim}-D "));
        PyTypeError::new_err(format!(
            "expected a {ndim}{wanted} array, got {}",
            dtype_and_shape(array)
        ))
    })
}

/// What an array argument was, for an error message: `dtype float64 and shape (8, 8)`.
fn dtype_and_shape(array: &Bound<'_, PyUntypedArray>) -> String {
    format!(
        "dtype {} and shape {}",
        array.dtype(),
        shape_text(array.shape())
    )
}

/// [`dtype_and_shape`] of an array, else the type's name.
fn received(obj: &Bound<'_, PyAny>) -> String {
    match obj.cast::<PyUntypedArray>() {
        Ok(array) => dtype_and_shape(array),
        Err(_) => obj
            .get_type()
            .name()
            .map_or_else(|_| "another type".into(), |name| name.to_string()),
    }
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
    Image::from_vec(w, h, array.row_major()?).map_err(|e| value_error_in("image error", e))
}

/// An image as a new `(height, width)` array.
pub(crate) fn image_to_numpy<T: Element + Copy>(
    py: Python<'_>,
    image: Image<T>,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    let shape = (image.height(), image.width());
    numpy::ndarray::Array2::from_shape_vec(shape, image.data().to_vec())
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// A mask argument: a 2-D `uint8` array, of which every value but 0 is in the mask, or a
/// `bool` array, such as `image > 100`. Another dtype is a `TypeError`.
pub enum MaskIn<'py> {
    U8(In2<'py, u8>),
    Bool(In2<'py, bool>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for MaskIn<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        refuse_masked(&obj)?;
        if let Ok(array) = obj.extract::<In2<'py, u8>>() {
            return Ok(Self::U8(array));
        }
        if let Ok(array) = obj.extract::<In2<'py, bool>>() {
            return Ok(Self::Bool(array));
        }
        Err(PyTypeError::new_err(format!(
            "expected a 2-D uint8 or bool array, got {}",
            received(&obj)
        )))
    }
}

/// The mask as an image that is not 0 where it is set.
pub(crate) fn mask_from_numpy(mask: &MaskIn<'_>) -> PyResult<Image<u8>> {
    let (shape, values) = match mask {
        MaskIn::U8(array) => (array.shape(), array.row_major()?),
        MaskIn::Bool(array) => {
            let truths = array.truths()?.into_iter();
            (array.shape(), truths.map(|t| u8::from(t) * 255).collect())
        }
    };
    Image::from_vec(shape[1], shape[0], values).map_err(|e| value_error_in("image error", e))
}

/// [`mask_from_numpy`] of an optional argument.
pub(crate) fn optional_mask(mask: Option<MaskIn<'_>>) -> PyResult<Option<Image<u8>>> {
    mask.as_ref().map(mask_from_numpy).transpose()
}

/// The rows of an `(N, K)` array. `name` is the argument's name for the error message.
pub(crate) fn rows_from_numpy<const K: usize, T: Element + Copy>(
    array: &In2<'_, T>,
    name: &str,
) -> PyResult<Vec<[T; K]>> {
    if array.shape()[1] != K {
        return Err(PyValueError::new_err(format!(
            "{name} must be shape (N, {K}), got {}",
            shape_text(&array.shape())
        )));
    }
    Ok(array.row_major()?.as_chunks::<K>().0.to_vec())
}

/// An `(N, K)` argument of coordinates: `float32`, or `float64`, which is rounded to
/// `float32`. Another dtype is a `TypeError`.
pub enum Coords<'py> {
    F32(In2<'py, f32>),
    F64(In2<'py, f64>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for Coords<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        refuse_masked(&obj)?;
        if let Ok(array) = obj.extract::<In2<'py, f32>>() {
            return Ok(Self::F32(array));
        }
        if let Ok(array) = obj.extract::<In2<'py, f64>>() {
            return Ok(Self::F64(array));
        }
        Err(PyTypeError::new_err(format!(
            "expected a 2-D float32 or float64 array, got {}",
            received(&obj)
        )))
    }
}

impl Coords<'_> {
    /// The rows of the `(N, K)` array. `name` is the argument's name for the error message.
    pub fn rows<const K: usize>(&self, name: &str) -> PyResult<Vec<[f32; K]>> {
        match self {
            Self::F32(array) => rows_from_numpy::<K, f32>(array, name),
            Self::F64(array) => rows_from_numpy::<K, f64>(array, name)?
                .into_iter()
                .map(|row| narrow(row, name))
                .collect(),
        }
    }

    /// The `(x, y)` rows of an `(N, 2)` array as points.
    pub fn points(&self, name: &str) -> PyResult<Vec<Point2f>> {
        let rows = self.rows::<2>(name)?;
        Ok(rows.iter().map(|&[x, y]| Point2f::new(x, y)).collect())
    }
}

/// Round a row to `float32`. NaN and infinity stay what they are, for the operator to
/// report; a finite value that would become infinite is a `ValueError`.
fn narrow<const K: usize>(row: [f64; K], name: &str) -> PyResult<[f32; K]> {
    if let Some(v) = row
        .iter()
        .find(|v| v.is_finite() && (**v as f32).is_infinite())
    {
        return Err(PyValueError::new_err(format!(
            "{name} holds {v:e}, which overflows float32"
        )));
    }
    Ok(row.map(|v| v as f32))
}

/// As [`Coords::points`], for an argument whose wrong dtype is a `ValueError`.
pub(crate) fn points_from_float_array(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<Point2f>> {
    refuse_masked(obj)?;
    match obj.extract::<Coords<'_>>() {
        Ok(array) => array.points(name),
        Err(_) => Err(PyValueError::new_err(format!(
            "{name} must be a 2-D (N, 2) float32 or float64 numpy array, got {}",
            received(obj)
        ))),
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
/// each in turn. Anything else is a `ValueError` naming what was received and
/// what is expected: a 2-D array, or one of the three dtypes.
pub(crate) fn any_image_from_numpy<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
) -> PyResult<AnyImage> {
    refuse_masked(img)?;
    if let Ok(a) = img.extract::<In2<'py, u8>>() {
        return Ok(AnyImage::U8(image_from_numpy(py, &a)?));
    }
    if let Ok(a) = img.extract::<In2<'py, u16>>() {
        return Ok(AnyImage::U16(image_from_numpy(py, &a)?));
    }
    if let Ok(a) = img.extract::<In2<'py, f32>>() {
        return Ok(AnyImage::F32(image_from_numpy(py, &a)?));
    }
    let wrong_ndim = img.cast::<PyUntypedArray>().is_ok_and(|a| a.ndim() != 2);
    let expected = if wrong_ndim {
        "expected a 2-D array"
    } else {
        "expected a uint8, uint16 or float32 array"
    };
    Err(PyValueError::new_err(format!(
        "{expected}, got {}",
        received(img)
    )))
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
