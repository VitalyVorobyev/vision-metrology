//! Python bindings for the thresholds, the mask operations, and the selection and measurement
//! of regions in `segment`.

use numpy::PyArray2;
use pyo3::prelude::*;
use vision_metrology::segment::{self, Foreground, GrayFeatureConfig, LocalContrastConfig, MaskOp};
use vm_primitives::Image;

use crate::convert::{In2, any_image_from_numpy, image_from_numpy, image_to_numpy, with_any_image};
use crate::error::{ConfigError, value_error};
use crate::repr::opt;
use crate::segment::{LabelsAndCount, labels_from_numpy, labels_to_py, parse_connectivity};

type Mask<'py> = Bound<'py, PyArray2<u8>>;

/// 255 where `low <= pixel <= high`, 0 elsewhere.
#[pyfunction]
pub fn threshold_band<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    low: f32,
    high: f32,
) -> PyResult<Mask<'py>> {
    let img = any_image_from_numpy(py, img)?;
    let out = py.detach(|| with_any_image!(img, v => segment::threshold_band(v, low, high)));
    image_to_numpy(py, out.map_err(value_error)?)
}

/// The regions above `low` that are above `high` somewhere.
#[pyfunction]
#[pyo3(signature = (img, low, high, connectivity=8))]
pub fn threshold_hysteresis<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    low: f32,
    high: f32,
    connectivity: u8,
) -> PyResult<Mask<'py>> {
    let img = any_image_from_numpy(py, img)?;
    let connectivity = parse_connectivity(connectivity)?;
    let out = py.detach(
        || with_any_image!(img, v => segment::threshold_hysteresis(v, low, high, connectivity)),
    );
    image_to_numpy(py, out.map_err(value_error)?)
}

/// The pixels that stand out from the mean of their neighbourhood.
#[pyfunction]
#[pyo3(signature = (img, radius=15, deviations=0.2, min_contrast=10.0, foreground="bright"))]
pub fn threshold_local_contrast<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    radius: usize,
    deviations: f32,
    min_contrast: f32,
    foreground: &str,
) -> PyResult<Mask<'py>> {
    let foreground = match foreground {
        "bright" => Foreground::Bright,
        "dark" => Foreground::Dark,
        other => {
            return Err(ConfigError::new_err(format!(
                "foreground must be 'bright' or 'dark', got '{other}'"
            )));
        }
    };
    let cfg = LocalContrastConfig {
        radius,
        deviations,
        min_contrast,
        foreground,
    };
    let img = any_image_from_numpy(py, img)?;
    let out = py.detach(|| with_any_image!(img, v => segment::threshold_local_contrast(v, &cfg)));
    image_to_numpy(py, out.map_err(value_error)?)
}

/// Join two masks: "intersect", "union", "subtract" or "xor".
#[pyfunction]
pub fn combine_masks<'py>(
    py: Python<'py>,
    a: In2<'py, u8>,
    op: &str,
    b: In2<'py, u8>,
) -> PyResult<Mask<'py>> {
    let op = match op {
        "intersect" => MaskOp::Intersect,
        "union" => MaskOp::Union,
        "subtract" => MaskOp::Subtract,
        "xor" => MaskOp::Xor,
        other => {
            return Err(ConfigError::new_err(format!(
                "op must be 'intersect', 'union', 'subtract' or 'xor', got '{other}'"
            )));
        }
    };
    let (a, b) = (image_from_numpy(py, &a)?, image_from_numpy(py, &b)?);
    let out = py.detach(|| segment::combine_masks(&a, op, &b));
    image_to_numpy(py, out.map_err(value_error)?)
}

/// 255 where a mask is 0, and 0 elsewhere.
#[pyfunction]
pub fn invert_mask<'py>(py: Python<'py>, mask: In2<'py, u8>) -> PyResult<Mask<'py>> {
    let mask = image_from_numpy(py, &mask)?;
    let out: Image<u8> = py.detach(|| segment::invert_mask(&mask));
    image_to_numpy(py, out)
}

/// Fill the background that the regions of a mask enclose.
#[pyfunction]
#[pyo3(signature = (mask, max_area=None, connectivity=8))]
pub fn fill_holes<'py>(
    py: Python<'py>,
    mask: In2<'py, u8>,
    max_area: Option<u32>,
    connectivity: u8,
) -> PyResult<Mask<'py>> {
    let mask = image_from_numpy(py, &mask)?;
    let connectivity = parse_connectivity(connectivity)?;
    let out = py.detach(|| segment::fill_holes(&mask, max_area, connectivity));
    image_to_numpy(py, out)
}

/// Keep the regions with the given labels, numbered anew without gaps.
#[pyfunction]
pub fn keep_regions<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    keep: Vec<u32>,
) -> PyResult<LabelsAndCount<'py>> {
    let map = labels_from_numpy(&label_img, 0, None)?;
    labels_to_py(py, move || Ok(segment::keep_regions(&map, keep)))
}

/// Remove the regions that touch the border, and number the rest without gaps.
#[pyfunction]
pub fn remove_border_regions<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
) -> PyResult<LabelsAndCount<'py>> {
    let map = labels_from_numpy(&label_img, 0, None)?;
    labels_to_py(py, move || Ok(segment::remove_border_regions(&map)))
}

/// The grey values of one region.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct GrayFeatures {
    pub label: u32,
    pub pixel_count: u32,
    pub mean: f32,
    pub deviation: f32,
    pub min: f32,
    pub max: f32,
    pub weighted_centroid: Option<(f32, f32)>,
    pub contrast: Option<f32>,
}

#[pymethods]
impl GrayFeatures {
    fn __repr__(&self) -> String {
        format!(
            "GrayFeatures(label={}, pixels={}, mean={:.2}, deviation={:.2}, contrast={})",
            self.label,
            self.pixel_count,
            self.mean,
            self.deviation,
            opt(&self.contrast)
        )
    }
}

/// Mean, deviation, range, weighted centroid and contrast of each region.
#[pyfunction]
#[pyo3(signature = (label_img, n_labels, img, min_area=1, ring_gap=2, ring_width=3))]
pub fn gray_features<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    img: &Bound<'py, PyAny>,
    min_area: u32,
    ring_gap: usize,
    ring_width: usize,
) -> PyResult<Vec<GrayFeatures>> {
    let map = labels_from_numpy(&label_img, n_labels, Some(n_labels))?;
    let img = any_image_from_numpy(py, img)?;
    let cfg = GrayFeatureConfig {
        min_area,
        ring_gap,
        ring_width,
    };
    let found = py
        .detach(|| with_any_image!(img, v => segment::gray_features(&map, v, &cfg)))
        .map_err(value_error)?;
    let to_py = |f: segment::GrayFeatures| GrayFeatures {
        label: f.label,
        pixel_count: f.pixel_count,
        mean: f.mean,
        deviation: f.deviation,
        min: f.min,
        max: f.max,
        weighted_centroid: f.weighted_centroid.map(|c| (c.x, c.y)),
        contrast: f.contrast,
    };
    Ok(found.into_iter().map(to_py).collect())
}

/// The largest circle inside one region.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct InscribedCircle {
    pub label: u32,
    pub cx: f32,
    pub cy: f32,
    pub r: f32,
}

#[pymethods]
impl InscribedCircle {
    fn __repr__(&self) -> String {
        format!(
            "InscribedCircle(label={}, cx={:?}, cy={:?}, r={:.2})",
            self.label, self.cx, self.cy, self.r
        )
    }
}

/// The largest circle inside each region.
#[pyfunction]
#[pyo3(signature = (label_img, n_labels, min_area=1))]
pub fn inscribed_circles<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    min_area: u32,
) -> PyResult<Vec<InscribedCircle>> {
    let map = labels_from_numpy(&label_img, n_labels, Some(n_labels))?;
    let found = py.detach(|| segment::inscribed_circles(&map, min_area));
    let to_py = |c: segment::InscribedCircle| InscribedCircle {
        label: c.label,
        cx: c.circle.center.x,
        cy: c.circle.center.y,
        r: c.circle.radius,
    };
    Ok(found.into_iter().map(to_py).collect())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GrayFeatures>()?;
    m.add_class::<InscribedCircle>()?;
    m.add_function(pyo3::wrap_pyfunction!(threshold_band, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(threshold_hysteresis, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(threshold_local_contrast, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(combine_masks, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(invert_mask, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(fill_holes, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(keep_regions, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(remove_border_regions, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(gray_features, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(inscribed_circles, m)?)?;
    Ok(())
}
