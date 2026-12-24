//! Python bindings for `vm_primitives::prep`: arithmetic, contrast, shading, luma and checks.
//!
//! What numpy does as well is not bound: a lookup table (`lut[img]`), one colour channel
//! (`img[..., 0]`) and a histogram (`np.histogram`).

use numpy::{PyArray2, PyUntypedArray, PyUntypedArrayMethods, ndarray::Ix3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::prep::{
    self, ChannelOrder, ColorView, ImageOp, ShadingCorrection as NativeCorrection, ShadingModel,
};
use vm_primitives::{Error, Image, ImageView, Pixel};

use crate::convert::{
    AnyImage, In2, InArray, any_image_from_numpy, image_from_numpy, image_to_numpy, refuse_masked,
    shape_text, with_any_image,
};
use crate::error::{ConfigError, value_error};
use crate::repr::opt;

fn parse_op(op: &str) -> PyResult<ImageOp> {
    Ok(match op {
        "add" => ImageOp::Add,
        "subtract" => ImageOp::Subtract,
        "abs_diff" => ImageOp::AbsDiff,
        "multiply" => ImageOp::Multiply,
        "min" => ImageOp::Min,
        "max" => ImageOp::Max,
        other => {
            return Err(ConfigError::new_err(format!(
                "op must be 'add', 'subtract', 'abs_diff', 'multiply', 'min' or 'max', got \
                 '{other}'"
            )));
        }
    })
}

/// Run `f` without the GIL and return its image as an array of its own type.
fn image_out<'py, T: Pixel + numpy::Element>(
    py: Python<'py>,
    f: impl FnOnce() -> Result<Image<T>, Error> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let out = py.detach(f).map_err(value_error)?;
    Ok(image_to_numpy(py, out)?.into_any())
}

fn mask_from_numpy(py: Python<'_>, mask: Option<In2<'_, u8>>) -> PyResult<Option<Image<u8>>> {
    mask.map(|m| image_from_numpy(py, &m)).transpose()
}

/// Combine two images of one size and dtype, or an image and a number, pixel by pixel.
#[pyfunction]
pub fn combine_images<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    op: &str,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let op = parse_op(op)?;
    let a = any_image_from_numpy(py, a)?;
    // A numpy array of one pixel is a number to Python too, and an image here.
    if b.cast::<PyUntypedArray>().is_err() {
        let value = b.extract::<f32>()?;
        return with_any_image!(a, a => image_out(py, || {
            prep::combine_with_value(a, op, value)
        }));
    }
    match (a, any_image_from_numpy(py, b)?) {
        (AnyImage::U8(a), AnyImage::U8(b)) => image_out(py, || prep::combine_images(&a, op, &b)),
        (AnyImage::U16(a), AnyImage::U16(b)) => image_out(py, || prep::combine_images(&a, op, &b)),
        (AnyImage::F32(a), AnyImage::F32(b)) => image_out(py, || prep::combine_images(&a, op, &b)),
        _ => Err(PyValueError::new_err("a and b must have the same dtype")),
    }
}

/// `gain * pixel + offset`, in the dtype of the image or in `dtype`.
#[pyfunction]
#[pyo3(signature = (img, gain, offset=0.0, dtype=None))]
pub fn linear_map<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    gain: f32,
    offset: f32,
    dtype: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let img = any_image_from_numpy(py, img)?;
    let name: String = match (dtype, &img) {
        (Some(dtype), _) => numpy::PyArrayDescr::new(py, dtype)?
            .getattr("name")?
            .extract()?,
        (None, AnyImage::U8(_)) => "uint8".into(),
        (None, AnyImage::U16(_)) => "uint16".into(),
        (None, AnyImage::F32(_)) => "float32".into(),
    };
    with_any_image!(img, v => match name.as_str() {
        "uint8" => image_out(py, || prep::linear_map::<_, u8>(v, gain, offset)),
        "uint16" => image_out(py, || prep::linear_map::<_, u16>(v, gain, offset)),
        "float32" => image_out(py, || prep::linear_map::<_, f32>(v, gain, offset)),
        other => Err(ConfigError::new_err(format!(
            "dtype must be uint8, uint16 or float32, got {other}"
        ))),
    })
}

/// Map the values between two percentiles to 0 to 255.
#[pyfunction]
#[pyo3(signature = (img, low_percent=1.0, high_percent=99.0, mask=None))]
pub fn stretch_contrast<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    low_percent: f32,
    high_percent: f32,
    mask: Option<In2<'py, u8>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (img, mask) = (any_image_from_numpy(py, img)?, mask_from_numpy(py, mask)?);
    let mask = mask.as_ref().map(Image::as_view);
    with_any_image!(img, v => image_out(py, || {
        prep::stretch_contrast(v, low_percent, high_percent, mask.as_ref())
    }))
}

/// One grey value per pixel from an `(H, W, 3)` colour image.
#[pyfunction]
#[pyo3(signature = (img, order="rgb", weights=None))]
pub fn to_luma<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    order: &str,
    weights: Option<[f32; 3]>,
) -> PyResult<Bound<'py, PyAny>> {
    let order = match order {
        "rgb" => ChannelOrder::Rgb,
        "bgr" => ChannelOrder::Bgr,
        other => {
            return Err(ConfigError::new_err(format!(
                "order must be 'rgb' or 'bgr', got '{other}'"
            )));
        }
    };
    let weights = weights.unwrap_or(prep::LUMA_BT601);
    refuse_masked(img)?;
    if let Ok(a) = img.extract::<InArray<'py, u8, Ix3>>() {
        return luma_of(py, &a, order, weights);
    }
    if let Ok(a) = img.extract::<InArray<'py, u16, Ix3>>() {
        return luma_of(py, &a, order, weights);
    }
    if let Ok(a) = img.extract::<InArray<'py, f32, Ix3>>() {
        return luma_of(py, &a, order, weights);
    }
    let got = match img.cast::<PyUntypedArray>() {
        Ok(a) => format!("dtype {} and shape {}", a.dtype(), shape_text(a.shape())),
        Err(_) => img.get_type().name()?.to_string(),
    };
    Err(PyValueError::new_err(format!(
        "expected an (H, W, 3) uint8, uint16 or float32 array, got {got}"
    )))
}

fn luma_of<'py, T: Pixel + numpy::Element>(
    py: Python<'py>,
    img: &InArray<'py, T, Ix3>,
    order: ChannelOrder,
    weights: [f32; 3],
) -> PyResult<Bound<'py, PyAny>> {
    let shape = img.shape();
    let [h, w, 3] = shape[..] else {
        return Err(PyValueError::new_err(format!(
            "a colour image must be shape (H, W, 3), got {}",
            shape_text(&shape)
        )));
    };
    let data = img.row_major()?;
    image_out(py, || {
        ColorView::from_slice(w, h, 3 * w, &data, order)?.luma(weights)
    })
}

/// What `check_image` found.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct ImageCheck {
    pub pixels: usize,
    pub clipped_dark: f32,
    pub clipped_bright: f32,
    pub mean: f32,
    pub percentile_1: f32,
    pub median: f32,
    pub percentile_99: f32,
    pub sharpness: Option<f32>,
}

#[pymethods]
impl ImageCheck {
    fn __repr__(&self) -> String {
        format!(
            "ImageCheck(pixels={}, clipped_dark={:?}, clipped_bright={:?}, mean={:.2}, \
             median={:?}, sharpness={})",
            self.pixels,
            self.clipped_dark,
            self.clipped_bright,
            self.mean,
            self.median,
            opt(&self.sharpness)
        )
    }
}

/// Exposure and sharpness of an image, to check before measuring in it.
#[pyfunction]
#[pyo3(signature = (img, levels, mask=None))]
pub fn check_image<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    levels: (f32, f32),
    mask: Option<In2<'py, u8>>,
) -> PyResult<ImageCheck> {
    let (img, mask) = (any_image_from_numpy(py, img)?, mask_from_numpy(py, mask)?);
    let mask = mask.as_ref().map(Image::as_view);
    let c = py
        .detach(|| with_any_image!(img, v => prep::check_image(v, levels.into(), mask.as_ref())))
        .map_err(value_error)?;
    Ok(ImageCheck {
        pixels: c.pixels,
        clipped_dark: c.clipped_dark,
        clipped_bright: c.clipped_bright,
        mean: c.mean,
        percentile_1: c.percentile_1,
        median: c.median,
        percentile_99: c.percentile_99,
        sharpness: c.sharpness,
    })
}

/// Takes the unevenness of lighting and lens out of images.
#[pyclass(frozen, skip_from_py_object)]
pub struct ShadingCorrection {
    inner: NativeCorrection,
}

#[pymethods]
impl ShadingCorrection {
    /// From an image of an even surface, and one with the light off.
    #[staticmethod]
    #[pyo3(signature = (flat, dark=None, *, max_gain=10.0))]
    pub fn from_flat<'py>(
        py: Python<'py>,
        flat: &Bound<'py, PyAny>,
        dark: Option<&Bound<'py, PyAny>>,
        max_gain: f32,
    ) -> PyResult<Self> {
        fn run<P: Pixel + Sync>(
            py: Python<'_>,
            flat: &Image<P>,
            dark: Option<&Image<P>>,
            max_gain: f32,
        ) -> Result<NativeCorrection, Error> {
            let dark: Option<ImageView<'_, P>> = dark.map(Image::as_view);
            py.detach(|| NativeCorrection::from_flat(flat, dark.as_ref(), max_gain))
        }
        let flat = any_image_from_numpy(py, flat)?;
        let dark = dark.map(|d| any_image_from_numpy(py, d)).transpose()?;
        let inner = match (&flat, &dark) {
            (AnyImage::U8(f), None) => run(py, f, None, max_gain),
            (AnyImage::U16(f), None) => run(py, f, None, max_gain),
            (AnyImage::F32(f), None) => run(py, f, None, max_gain),
            (AnyImage::U8(f), Some(AnyImage::U8(d))) => run(py, f, Some(d), max_gain),
            (AnyImage::U16(f), Some(AnyImage::U16(d))) => run(py, f, Some(d), max_gain),
            (AnyImage::F32(f), Some(AnyImage::F32(d))) => run(py, f, Some(d), max_gain),
            _ => {
                return Err(PyValueError::new_err(
                    "flat and dark must have the same dtype",
                ));
            }
        };
        let inner = inner.map_err(value_error)?;
        Ok(Self { inner })
    }

    /// From the image itself: all pixels that `mask` keeps are taken for even background.
    #[staticmethod]
    #[pyo3(signature = (img, background="plane", *, sigma=None, mask=None, max_gain=10.0))]
    pub fn from_image<'py>(
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
        background: &str,
        sigma: Option<f32>,
        mask: Option<In2<'py, u8>>,
        max_gain: f32,
    ) -> PyResult<Self> {
        let background = match (background, sigma) {
            ("plane", None) => ShadingModel::Plane,
            ("quadric", None) => ShadingModel::Quadric,
            ("gaussian", Some(sigma)) => ShadingModel::Gaussian { sigma },
            ("gaussian", None) => {
                return Err(ConfigError::new_err("background 'gaussian' needs a sigma"));
            }
            ("plane" | "quadric", Some(_)) => {
                return Err(ConfigError::new_err(
                    "sigma is for background 'gaussian' only",
                ));
            }
            (other, _) => {
                return Err(ConfigError::new_err(format!(
                    "background must be 'plane', 'quadric' or 'gaussian', got '{other}'"
                )));
            }
        };
        let (img, mask) = (any_image_from_numpy(py, img)?, mask_from_numpy(py, mask)?);
        let mask = mask.as_ref().map(Image::as_view);
        let inner = py.detach(|| {
            with_any_image!(img, v => {
                NativeCorrection::from_image(v, background, mask.as_ref(), max_gain)
            })
        });
        let inner = inner.map_err(value_error)?;
        Ok(Self { inner })
    }

    /// The grey level that an even surface gets.
    #[getter]
    pub fn level(&self) -> f32 {
        self.inner.level()
    }

    /// The number of pixels whose gain was cut to `max_gain`.
    #[getter]
    pub fn limited(&self) -> usize {
        self.inner.limited()
    }

    /// The gain of every pixel, a new array at each access.
    #[getter]
    pub fn gain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        image_to_numpy(py, self.inner.gain().clone())
    }

    /// The corrected image, in the dtype of `img`.
    pub fn apply<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        with_any_image!(any_image_from_numpy(py, img)?, v => {
            image_out(py, || self.inner.apply(v))
        })
    }

    fn __repr__(&self) -> String {
        let gain = self.inner.gain();
        format!(
            "ShadingCorrection(shape=({}, {}), level={:.2}, limited={})",
            gain.height(),
            gain.width(),
            self.inner.level(),
            self.inner.limited()
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ImageCheck>()?;
    m.add_class::<ShadingCorrection>()?;
    m.add_function(pyo3::wrap_pyfunction!(combine_images, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(linear_map, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(stretch_contrast, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(to_luma, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(check_image, m)?)?;
    Ok(())
}
