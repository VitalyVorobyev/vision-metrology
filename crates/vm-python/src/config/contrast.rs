//! Python-visible [`Contrast`]: a threshold and its unit.

use pyo3::prelude::*;
use vision_metrology::Contrast as Native;

use crate::convert::{any_image_from_numpy, with_any_image};
use crate::repr::PyRepr;

/// An edge threshold and its unit — mirrors `vision_metrology::Contrast`.
///
/// A plain `float` does not stand in for it: which unit it means is the ambiguity the type
/// removes. Construct it with one of the static methods.
#[pyclass(frozen, eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contrast(Native);

#[pymethods]
impl Contrast {
    /// A response in the operator's own unit, on the image's pixel values.
    #[staticmethod]
    pub fn raw(value: f32) -> Self {
        Self(Native::Raw(value))
    }

    /// Grey levels of an 8-bit image: `value * full_scale / 255` in pixel values.
    #[staticmethod]
    #[pyo3(signature = (value, full_scale=255.0))]
    pub fn gray_levels(value: f32, full_scale: f32) -> Self {
        Self(Native::GrayLevels {
            levels: value,
            full_scale,
        })
    }

    /// A fraction of the image's own range, its largest value less its smallest.
    #[staticmethod]
    pub fn fraction_of_range(value: f32) -> Self {
        Self(Native::FractionOfRange(value))
    }

    /// The Scharr response this threshold is for the matcher on `img` (`uint8`, `uint16` or
    /// `float32`).
    pub fn resolve_for(&self, py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<f32> {
        let any = any_image_from_numpy(py, img)?;
        Ok(py.detach(|| with_any_image!(any, view => self.0.resolve_for(view))))
    }

    /// The derivative response this threshold is for a caliper or a tracker on `img`.
    pub fn resolve_slope_for(&self, py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<f32> {
        let any = any_image_from_numpy(py, img)?;
        Ok(py.detach(|| with_any_image!(any, view => self.0.resolve_slope_for(view))))
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl PyRepr for Contrast {
    fn py_repr(&self) -> String {
        let (unit, value) = match self.0 {
            Native::GrayLevels { levels, full_scale } if full_scale != 255.0 => {
                let (levels, full_scale) = (levels.py_repr(), full_scale.py_repr());
                return format!("Contrast.gray_levels({levels}, full_scale={full_scale})");
            }
            Native::GrayLevels { levels, .. } => ("gray_levels", levels),
            Native::Raw(v) => ("raw", v),
            Native::FractionOfRange(v) => ("fraction_of_range", v),
            _ => unreachable!("unhandled Contrast variant"),
        };
        format!("Contrast.{unit}({})", value.py_repr())
    }
}

impl From<Native> for Contrast {
    fn from(c: Native) -> Self {
        Self(c)
    }
}

impl From<Contrast> for Native {
    fn from(c: Contrast) -> Self {
        c.0
    }
}
