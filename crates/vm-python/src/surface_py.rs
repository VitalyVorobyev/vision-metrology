//! Python bindings for `vision_metrology::surface`: a reference learned from good parts, and the
//! inspector that compares images with it.

use numpy::PyArray2;
use pyo3::prelude::*;
use vision_metrology::surface::{
    InspectConfig as NativeConfig, Inspection as NativeInspection, LightFit as NativeLight,
    Limit as NativeLimit, ReferenceModel as NativeModel, SurfaceInspector as NativeInspector,
};
use vm_primitives::{Image, ImageView};

use crate::convert::{In2, any_image_from_numpy, image_from_numpy, with_any_image};
use crate::error::value_error;
use crate::filter_py::image_to_array;
use crate::repr::{PyRepr, class_repr};
use crate::shared::Shared;

/// By how much a pixel must deviate from the reference to be marked: by more than both values.
#[pyclass(get_all, set_all, eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limit {
    pub absolute: f32,
    pub relative: f32,
}

#[pymethods]
impl Limit {
    #[new]
    #[pyo3(signature = (absolute=0.0, relative=5.0))]
    fn new(absolute: f32, relative: f32) -> Self {
        Self { absolute, relative }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(Limit(absolute, relative));

impl From<NativeLimit> for Limit {
    fn from(l: NativeLimit) -> Self {
        Self {
            absolute: l.absolute,
            relative: l.relative,
        }
    }
}

impl From<Limit> for NativeLimit {
    fn from(l: Limit) -> Self {
        Self {
            absolute: l.absolute,
            relative: l.relative,
        }
    }
}

/// Settings of a :class:`SurfaceInspector`.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct InspectConfig {
    pub bright: Option<Limit>,
    pub dark: Option<Limit>,
    pub shift_tolerance: f32,
    pub fit_light: bool,
    pub min_images: u32,
}

#[pymethods]
impl InspectConfig {
    #[new]
    #[pyo3(signature = (
        *,
        bright = Some(NativeLimit::default().into()),
        dark = Some(NativeLimit::default().into()),
        shift_tolerance = 0.0,
        fit_light = false,
        min_images = 3,
    ))]
    fn new(
        bright: Option<Limit>,
        dark: Option<Limit>,
        shift_tolerance: f32,
        fit_light: bool,
        min_images: u32,
    ) -> Self {
        Self {
            bright,
            dark,
            shift_tolerance,
            fit_light,
            min_images,
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(InspectConfig(
    bright,
    dark,
    shift_tolerance,
    fit_light,
    min_images
));

impl From<&InspectConfig> for NativeConfig {
    fn from(c: &InspectConfig) -> Self {
        Self {
            bright: c.bright.map(Into::into),
            dark: c.dark.map(Into::into),
            shift_tolerance: c.shift_tolerance,
            fit_light: c.fit_light,
            min_images: c.min_images,
        }
    }
}

impl From<&NativeConfig> for InspectConfig {
    fn from(c: &NativeConfig) -> Self {
        Self {
            bright: c.bright.map(Into::into),
            dark: c.dark.map(Into::into),
            shift_tolerance: c.shift_tolerance,
            fit_light: c.fit_light,
            min_images: c.min_images,
        }
    }
}

fn mask_image(py: Python<'_>, mask: Option<In2<'_, u8>>) -> PyResult<Option<Image<u8>>> {
    mask.map(|m| image_from_numpy(py, &m)).transpose()
}

fn view(mask: &Option<Image<u8>>) -> Option<ImageView<'_, u8>> {
    mask.as_ref().map(Image::as_view)
}

/// What good parts look like: the mean and the spread of every pixel over the images it learned
/// from.
#[pyclass]
pub struct ReferenceModel {
    inner: Shared<NativeModel>,
}

impl From<NativeModel> for ReferenceModel {
    fn from(model: NativeModel) -> Self {
        Self {
            inner: Shared::new(model),
        }
    }
}

#[pymethods]
impl ReferenceModel {
    #[new]
    fn new(width: usize, height: usize) -> PyResult<Self> {
        Ok(NativeModel::new(width, height).map_err(value_error)?.into())
    }

    /// Learn from one image of a good part; with a mask, only where it is not 0.
    #[pyo3(signature = (image, mask=None))]
    fn add<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        mask: Option<In2<'py, u8>>,
    ) -> PyResult<()> {
        let image = any_image_from_numpy(py, image)?;
        let mask = mask_image(py, mask)?;
        self.inner
            .with(
                py,
                |model| with_any_image!(image, v => model.add(v, view(&mask))),
            )
            .map_err(value_error)
    }

    /// Add what another model learned, as if its images had been added here.
    fn merge(&self, py: Python<'_>, other: &Self) -> PyResult<()> {
        // A copy, so that the two locks are never held together: `a.merge(a)` is allowed, and so
        // are `a.merge(b)` and `b.merge(a)` at once.
        let other = other.inner.with(py, |o| o.clone());
        self.inner
            .with(py, |model| model.merge(&other))
            .map_err(value_error)
    }

    #[getter]
    fn width(&self, py: Python<'_>) -> usize {
        self.inner.with(py, |m| m.width())
    }

    #[getter]
    fn height(&self, py: Python<'_>) -> usize {
        self.inner.with(py, |m| m.height())
    }

    #[getter]
    fn images(&self, py: Python<'_>) -> u32 {
        self.inner.with(py, |m| m.images())
    }

    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        image_to_array(py, self.inner.with(py, |m| m.mean()))
    }

    fn spread<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        image_to_array(py, self.inner.with(py, |m| m.spread()))
    }

    fn count<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        image_to_array(py, self.inner.with(py, |m| m.count()))
    }

    /// Write the model to a file that `load` reads.
    fn save(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        self.inner.with(py, |m| m.save(path)).map_err(value_error)
    }

    /// Read a model written by `save`.
    #[staticmethod]
    fn load(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let model = py.detach(|| NativeModel::load(path)).map_err(value_error)?;
        Ok(model.into())
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        self.inner.with(py, |m| {
            format!(
                "ReferenceModel(width={}, height={}, images={})",
                m.width(),
                m.height(),
                m.images()
            )
        })
    }
}

/// How the light of an image differs from that of the reference.
#[pyclass(get_all, frozen, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct LightFit {
    pub gain: f32,
    pub offset: f32,
    pub rms: f32,
    pub used: usize,
}

#[pymethods]
impl LightFit {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(LightFit(gain, offset, rms, used));

impl From<NativeLight> for LightFit {
    fn from(l: NativeLight) -> Self {
        Self {
            gain: l.gain,
            offset: l.offset,
            rms: l.rms,
            used: l.used,
        }
    }
}

/// What a :class:`SurfaceInspector` found in one image.
#[pyclass(get_all, frozen, skip_from_py_object)]
pub struct Inspection {
    pub deviation: Py<PyArray2<f32>>,
    pub bright: Py<PyArray2<u8>>,
    pub dark: Py<PyArray2<u8>>,
    pub mask: Py<PyArray2<u8>>,
    pub judged: usize,
    pub light: Option<LightFit>,
}

#[pymethods]
impl Inspection {
    fn __repr__(&self) -> String {
        format!(
            "Inspection(judged={}, light={})",
            self.judged,
            self.light.py_repr()
        )
    }
}

/// Compares images with a :class:`ReferenceModel` and marks what deviates.
#[pyclass]
pub struct SurfaceInspector {
    inner: Shared<NativeInspector>,
}

#[pymethods]
impl SurfaceInspector {
    #[new]
    #[pyo3(signature = (reference, config=None))]
    fn new(
        py: Python<'_>,
        reference: &ReferenceModel,
        config: Option<InspectConfig>,
    ) -> PyResult<Self> {
        let config = config
            .as_ref()
            .map_or_else(NativeConfig::default, Into::into);
        let inner = reference
            .inner
            .with(py, |model| NativeInspector::new(model, &config))
            .map_err(value_error)?;
        Ok(Self {
            inner: Shared::new(inner),
        })
    }

    #[getter]
    fn config(&self, py: Python<'_>) -> InspectConfig {
        self.inner.with(py, |i| i.config().into())
    }

    fn region<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u8>>> {
        image_to_array(py, self.inner.with(py, |i| i.region().clone()))
    }

    /// Compare an image with the reference; with a mask, only where it is not 0.
    #[pyo3(signature = (image, mask=None))]
    fn inspect<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        mask: Option<In2<'py, u8>>,
    ) -> PyResult<Inspection> {
        let image = any_image_from_numpy(py, image)?;
        let mask = mask_image(py, mask)?;
        let (out, both) = self
            .inner
            .with(py, |inspector| {
                with_any_image!(image, v => inspector.inspect(v, view(&mask))).map(|out| {
                    let both = out.mask();
                    (out, both)
                })
            })
            .map_err(value_error)?;
        let NativeInspection {
            deviation,
            bright,
            dark,
            judged,
            light,
            ..
        } = out;
        Ok(Inspection {
            deviation: image_to_array(py, deviation)?.unbind(),
            bright: image_to_array(py, bright)?.unbind(),
            dark: image_to_array(py, dark)?.unbind(),
            mask: image_to_array(py, both)?.unbind(),
            judged,
            light: light.map(Into::into),
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Limit>()?;
    m.add_class::<InspectConfig>()?;
    m.add_class::<ReferenceModel>()?;
    m.add_class::<SurfaceInspector>()?;
    m.add_class::<Inspection>()?;
    m.add_class::<LightFit>()
}
