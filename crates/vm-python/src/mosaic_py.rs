//! Python bindings for `metric::mosaic` and `corr::masked_zncc`.

use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::corr;
use vision_metrology::metric::{self, CameraModel as NativeCameraModel, Pose3};
use vision_metrology::{Image, Pixel};

use crate::convert::{AnyImage, In2, any_image_from_numpy, image_from_numpy};
use crate::error::value_error;
use crate::filter_py::image_to_array;
use crate::metric_py::{CameraModel, PlaneGrid, camera_from_py, pose_from_numpy};
use crate::repr::{PyRepr, class_repr};

/// Cameras with their `(4, 4)` poses.
pub(crate) fn cameras_from_py(
    cameras: Vec<(CameraModel, In2<'_, f64>)>,
) -> PyResult<Vec<(NativeCameraModel, Pose3)>> {
    (cameras.into_iter())
        .map(|(camera, pose)| Ok((camera_from_py(camera)?, pose_from_numpy(&pose)?)))
        .collect()
}

/// One camera's view of the plane in a :class:`Mosaic`.
#[pyclass(get_all, frozen, skip_from_py_object)]
pub struct MosaicView {
    pub image: Py<PyAny>,
    pub mask: Py<PyArray2<u8>>,
    pub off_axis: Py<PyArray2<f32>>,
}

#[pymethods]
impl MosaicView {
    fn __repr__(&self) -> &'static str {
        "MosaicView(image, mask, off_axis)"
    }
}

/// Several cameras' views of one plane on one grid.
#[pyclass(get_all, frozen, skip_from_py_object)]
pub struct Mosaic {
    pub image: Py<PyAny>,
    pub source: Py<PyArray2<u8>>,
    pub views: Vec<Py<MosaicView>>,
}

#[pymethods]
impl Mosaic {
    fn __repr__(&self) -> String {
        format!("Mosaic(views={})", self.views.len())
    }
}

fn mosaic_of<P: Pixel + numpy::Element>(
    py: Python<'_>,
    cameras: &[(NativeCameraModel, Pose3)],
    images: &[Image<P>],
    grid: &metric::PlaneGrid,
    fill: f32,
) -> PyResult<Mosaic> {
    let fill = P::from_f32_sat(fill);
    let out = py
        .detach(|| metric::mosaic(cameras, images, grid, fill))
        .map_err(value_error)?;
    let views = (out.views.into_iter())
        .map(|view| {
            let view = MosaicView {
                image: image_to_array(py, view.image)?.into_any().unbind(),
                mask: image_to_array(py, view.mask)?.unbind(),
                off_axis: image_to_array(py, view.off_axis)?.unbind(),
            };
            Py::new(py, view)
        })
        .collect::<PyResult<_>>()?;
    Ok(Mosaic {
        image: image_to_array(py, out.image)?.into_any().unbind(),
        source: image_to_array(py, out.source)?.unbind(),
        views,
    })
}

/// Draw the images of several cameras on one grid of the plane, each pixel from one camera.
#[pyfunction]
#[pyo3(signature = (cameras, images, grid, fill=0.0))]
fn mosaic<'py>(
    py: Python<'py>,
    cameras: Vec<(CameraModel, In2<'py, f64>)>,
    images: Vec<Bound<'py, PyAny>>,
    grid: PlaneGrid,
    fill: f32,
) -> PyResult<Mosaic> {
    let cameras = cameras_from_py(cameras)?;
    let grid = grid.into();
    let (mut u8s, mut u16s, mut f32s) = (Vec::new(), Vec::new(), Vec::new());
    for image in &images {
        match any_image_from_numpy(py, image)? {
            AnyImage::U8(image) => u8s.push(image),
            AnyImage::U16(image) => u16s.push(image),
            AnyImage::F32(image) => f32s.push(image),
        }
    }
    match (u8s.len(), u16s.len(), f32s.len()) {
        (_, 0, 0) => mosaic_of(py, &cameras, &u8s, &grid, fill),
        (0, _, 0) => mosaic_of(py, &cameras, &u16s, &grid, fill),
        (0, 0, _) => mosaic_of(py, &cameras, &f32s, &grid, fill),
        _ => Err(PyValueError::new_err("the images must have the same dtype")),
    }
}

/// How well two images agree over the pixels that both have.
#[pyclass(get_all, frozen, skip_from_py_object)]
pub struct MaskedZncc {
    pub zncc: Option<f64>,
    pub pixels: usize,
}

#[pymethods]
impl MaskedZncc {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(MaskedZncc(zncc, pixels));

/// The correlation of two images as they lie, where both masks are not 0.
#[pyfunction]
#[pyo3(signature = (a, b, mask_a=None, mask_b=None))]
fn masked_zncc<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    mask_a: Option<In2<'py, u8>>,
    mask_b: Option<In2<'py, u8>>,
) -> PyResult<MaskedZncc> {
    let mask = |m: Option<In2<'py, u8>>| m.map(|m| image_from_numpy(py, &m)).transpose();
    let (mask_a, mask_b) = (mask(mask_a)?, mask(mask_b)?);
    let masks = [&mask_a, &mask_b].map(|m| m.as_ref().map(Image::as_view));
    let [on_a, on_b] = masks.each_ref().map(Option::as_ref);
    let got = match (any_image_from_numpy(py, a)?, any_image_from_numpy(py, b)?) {
        (AnyImage::U8(a), AnyImage::U8(b)) => py.detach(|| corr::masked_zncc(&a, &b, on_a, on_b)),
        (AnyImage::U16(a), AnyImage::U16(b)) => py.detach(|| corr::masked_zncc(&a, &b, on_a, on_b)),
        (AnyImage::F32(a), AnyImage::F32(b)) => py.detach(|| corr::masked_zncc(&a, &b, on_a, on_b)),
        _ => return Err(PyValueError::new_err("a and b must have the same dtype")),
    };
    let got = got.map_err(value_error)?;
    Ok(MaskedZncc {
        zncc: got.zncc,
        pixels: got.pixels,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Mosaic>()?;
    m.add_class::<MosaicView>()?;
    m.add_class::<MaskedZncc>()?;
    m.add_function(wrap_pyfunction!(mosaic, m)?)?;
    m.add_function(wrap_pyfunction!(masked_zncc, m)?)
}
