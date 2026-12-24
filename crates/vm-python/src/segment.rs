//! Python bindings for segmentation operations.

use crate::error::{ConfigError, value_error, value_error_in};
use numpy::{IntoPyArray, PyArray2};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use vision_metrology::segment::{
    AdaptiveThreshConfig, LabelMap, RegionGrowConfig, adaptive_threshold, blob_features,
    component_stats, grow_regions, label_connected_components, otsu_threshold, threshold_binary,
    watershed,
};
use vm_primitives::{Connectivity, Error, Image};

use crate::contour_py::ContourGraph;
use crate::convert::{In2, any_image_from_numpy, image_from_numpy, image_to_numpy, with_any_image};
use crate::types::ComponentStats;

/// A label image, 0 for background and regions from 1, and the number of regions.
pub(crate) type LabelsAndCount<'py> = (Bound<'py, PyArray2<i32>>, u32);

/// Minimum-area enclosing rectangle of a connected component in pixel-center coordinates.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct MinAreaRect {
    /// Center X coordinate.
    pub cx: f32,
    /// Center Y coordinate.
    pub cy: f32,
    /// Extent along major axis (`width >= height`).
    pub width: f32,
    /// Extent along minor axis.
    pub height: f32,
    /// Major-axis angle (radians) in `(-pi/2, pi/2]`.
    pub angle: f32,
    /// Four CCW corners `(x, y)` in pixel-center coordinates.
    pub corners: Vec<(f32, f32)>,
}

#[pymethods]
impl MinAreaRect {
    fn __repr__(&self) -> String {
        format!(
            "MinAreaRect(cx={:.1}, cy={:.1}, w={:.1}, h={:.1}, angle={:.3})",
            self.cx, self.cy, self.width, self.height, self.angle
        )
    }
}

/// Extended shape and moment descriptors for a labeled connected component.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct BlobFeatures {
    /// Component label (1-based).
    pub label: u32,
    /// Foreground pixel count.
    pub pixel_count: u32,
    /// Centroid X coordinate.
    pub cx: f32,
    /// Centroid Y coordinate.
    pub cy: f32,
    /// First column of the bounding box.
    pub bbox_x: f32,
    /// First row of the bounding box.
    pub bbox_y: f32,
    /// Number of columns of the bounding box.
    pub bbox_w: f32,
    /// Number of rows of the bounding box.
    pub bbox_h: f32,
    /// Central moment mu20 (unit-square corrected).
    pub mu20: f64,
    /// Central moment mu11.
    pub mu11: f64,
    /// Central moment mu02 (unit-square corrected).
    pub mu02: f64,
    /// Principal axis angle (radians) in `[-pi/2, pi/2]`.
    pub orientation: f32,
    /// Equivalent ellipse semi-major axis (pixels).
    pub semi_major: f32,
    /// Equivalent ellipse semi-minor axis (pixels).
    pub semi_minor: f32,
    /// Elongation (`semi_major / semi_minor`).
    pub elongation: f32,
    /// Cauchy–Crofton perimeter estimate (pixels).
    pub perimeter: f32,
    /// Isoperimetric circularity (`4*pi*area / perimeter^2`), clamped to `[0, 1]`.
    pub circularity: f32,
    /// Counter-clockwise convex hull vertices `(x, y)`.
    pub convex_hull: Vec<(f32, f32)>,
    /// Pixel-footprint convex hull area.
    pub convex_area: f32,
    /// Solidity (`pixel_count / convex_area`), clamped to `[0, 1]`.
    pub solidity: f32,
    /// Minimum-area enclosing rectangle.
    pub min_area_rect: MinAreaRect,
    /// Rectangularity (`pixel_count / (width * height)`), clamped to `[0, 1]`.
    pub rectangularity: f32,
}

#[pymethods]
impl BlobFeatures {
    fn __repr__(&self) -> String {
        format!(
            "BlobFeatures(label={}, pixels={}, circ={:.3}, elong={:.2}, sol={:.3})",
            self.label, self.pixel_count, self.circularity, self.elongation, self.solidity
        )
    }
}

/// An `int` for an integer image and a `float` for a `float32` one.
pub(crate) fn otsu_threshold_impl<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    with_any_image!(any_image_from_numpy(py, img)?, v => {
        py.detach(|| otsu_threshold(v)).into_bound_py_any(py)
    })
}

pub(crate) fn threshold_binary_impl<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    threshold: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    // The threshold in the type of the image, or an error.
    let out = with_any_image!(any_image_from_numpy(py, img)?, v => {
        let threshold = threshold.extract()?;
        py.detach(|| threshold_binary(v, threshold))
    });
    image_to_numpy(py, out)
}

/// `4` or `8` as a [`Connectivity`]; anything else is a `ConfigError`.
pub(crate) fn parse_connectivity(connectivity: u8) -> PyResult<Connectivity> {
    match connectivity {
        4 => Ok(Connectivity::C4),
        8 => Ok(Connectivity::C8),
        other => Err(ConfigError::new_err(format!(
            "connectivity must be 4 or 8, got {other}"
        ))),
    }
}

/// The labels of the map that `run` makes, as an `int32` array, and their number.
pub(crate) fn labels_to_py(
    py: Python<'_>,
    run: impl FnOnce() -> Result<LabelMap, Error> + Send,
) -> PyResult<LabelsAndCount<'_>> {
    let (map, flat) = py
        .detach(|| {
            let map = run()?;
            let flat: Vec<i32> = map.labels().data().iter().map(|&v| v as i32).collect();
            Ok::<_, Error>((map, flat))
        })
        .map_err(value_error)?;
    let arr = numpy::ndarray::Array2::from_shape_vec((map.height(), map.width()), flat)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok((arr.into_pyarray(py), map.count()))
}

pub(crate) fn label_components_impl<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    connectivity: u8,
) -> PyResult<LabelsAndCount<'py>> {
    let image = image_from_numpy(py, &img)?;
    let conn = parse_connectivity(connectivity)?;

    labels_to_py(py, move || Ok(label_connected_components(&image, conn)))
}

/// A label map from an `int32` array: 0 is background, any positive value a region.
///
/// `max_label` is the highest label the caller can use; `None` allows any. A negative or
/// too large label is a `ValueError` naming the first one in row-major order.
pub(crate) fn labels_from_numpy(
    label_img: &In2<'_, i32>,
    n_labels: u32,
    max_label: Option<u32>,
) -> PyResult<LabelMap> {
    let (h, w) = (label_img.shape()[0], label_img.shape()[1]);
    let labels = label_img.row_major()?;
    // A negative label wraps to a value above `i32::MAX`, so one unsigned limit covers both
    // ends. The maximum is taken without an early exit, which the compiler vectorizes; the
    // first label out of range is looked up only when there is one.
    let limit = max_label.map_or(i32::MAX as u32, |m| m.min(i32::MAX as u32));
    let largest = labels.iter().fold(0u32, |m, &v| m.max(v as u32));
    if largest > limit
        && let Some(i) = labels.iter().position(|&v| v as u32 > limit)
    {
        let (v, x, y) = (labels[i], i % w, i / w);
        let regions = match max_label {
            Some(_) => format!("1..={n_labels} for regions (n_labels = {n_labels})"),
            None => "a positive label for each region".into(),
        };
        return Err(PyValueError::new_err(format!(
            "label_img holds label {v} at (x={x}, y={y}): expected 0 for background and \
             {regions}"
        )));
    }
    let data: Vec<u32> = labels.iter().map(|&v| v as u32).collect();
    Image::from_vec(w, h, data)
        .map(LabelMap::new)
        .map_err(|e| value_error_in("image error", e))
}

pub(crate) fn component_stats_impl<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    min_area: u32,
) -> PyResult<Bound<'py, PyList>> {
    let map = labels_from_numpy(&label_img, n_labels, Some(n_labels))?;
    let stats = py.detach(|| component_stats(&map, min_area));

    let list = PyList::empty(py);
    for s in &stats {
        let obj = Py::new(
            py,
            ComponentStats {
                label: s.label,
                pixel_count: s.pixel_count,
                cx: s.centroid.x,
                cy: s.centroid.y,
                bbox_x: s.bbox.x,
                bbox_y: s.bbox.y,
                bbox_w: s.bbox.width,
                bbox_h: s.bbox.height,
            },
        )?;
        list.append(obj)?;
    }
    Ok(list)
}

pub(crate) fn blob_features_impl<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    min_area: u32,
) -> PyResult<Bound<'py, PyList>> {
    let map = labels_from_numpy(&label_img, n_labels, Some(n_labels))?;
    let blobs = py.detach(|| blob_features(&map, min_area));

    let list = PyList::empty(py);
    for b in blobs {
        let rect = MinAreaRect {
            cx: b.min_area_rect.center.x,
            cy: b.min_area_rect.center.y,
            width: b.min_area_rect.width,
            height: b.min_area_rect.height,
            angle: b.min_area_rect.angle,
            corners: b.min_area_rect.corners.iter().map(|p| (p.x, p.y)).collect(),
        };
        let obj = Py::new(
            py,
            BlobFeatures {
                label: b.label,
                pixel_count: b.pixel_count,
                cx: b.centroid.x,
                cy: b.centroid.y,
                bbox_x: b.bbox.x,
                bbox_y: b.bbox.y,
                bbox_w: b.bbox.width,
                bbox_h: b.bbox.height,
                mu20: b.mu20,
                mu11: b.mu11,
                mu02: b.mu02,
                orientation: b.orientation,
                semi_major: b.semi_major,
                semi_minor: b.semi_minor,
                elongation: b.elongation,
                perimeter: b.perimeter,
                circularity: b.circularity,
                convex_hull: b.convex_hull.iter().map(|p| (p.x, p.y)).collect(),
                convex_area: b.convex_area,
                solidity: b.solidity,
                min_area_rect: rect,
                rectangularity: b.rectangularity,
            },
        )?;
        list.append(obj)?;
    }
    Ok(list)
}

pub(crate) fn adaptive_threshold_impl<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    offset: f32,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let image = image_from_numpy(py, &img)?;
    let cfg = AdaptiveThreshConfig { radius, offset };
    let out = py
        .detach(|| adaptive_threshold(&image, &cfg))
        .map_err(value_error)?;
    let arr =
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
}

pub(crate) fn watershed_impl<'py>(
    py: Python<'py>,
    relief: In2<'py, f32>,
    markers: Vec<(usize, usize)>,
) -> PyResult<LabelsAndCount<'py>> {
    let image = image_from_numpy(py, &relief)?;
    let (w, h) = (image.width(), image.height());
    for &(mx, my) in &markers {
        if mx >= w || my >= h {
            return Err(ConfigError::new_err(format!(
                "watershed marker ({mx}, {my}) is outside the {w}x{h} relief"
            )));
        }
    }
    labels_to_py(py, move || watershed(&image, &markers))
}

pub(crate) fn grow_regions_impl<'py>(
    py: Python<'py>,
    graph: &ContourGraph,
    max_gap: f32,
    min_area: u32,
) -> PyResult<LabelsAndCount<'py>> {
    let cfg = RegionGrowConfig { max_gap, min_area };
    let graph = graph.native();
    labels_to_py(py, || grow_regions(graph, &cfg))
}

/// Python-facing segmentation helper.
#[pyclass]
pub struct Segmenter {}

#[pymethods]
impl Segmenter {
    #[new]
    pub fn new() -> Self {
        Self {}
    }

    /// The Otsu threshold of an image.
    pub fn otsu_threshold<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        otsu_threshold_impl(py, img)
    }

    /// Apply a global threshold: pixels > `threshold` become 255, else 0.
    pub fn threshold_binary<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
        threshold: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        threshold_binary_impl(py, img, threshold)
    }

    /// Label connected components in a binary image.
    #[pyo3(signature = (img, connectivity=8))]
    pub fn label_components<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        connectivity: u8,
    ) -> PyResult<LabelsAndCount<'py>> {
        label_components_impl(py, img, connectivity)
    }

    /// Compute per-component statistics from a label image.
    #[pyo3(signature = (label_img, n_labels, min_area=1))]
    pub fn component_stats<'py>(
        &self,
        py: Python<'py>,
        label_img: In2<'py, i32>,
        n_labels: u32,
        min_area: u32,
    ) -> PyResult<Bound<'py, PyList>> {
        component_stats_impl(py, label_img, n_labels, min_area)
    }

    /// Compute extended shape and moment descriptors from a label image.
    #[pyo3(signature = (label_img, n_labels, min_area=1))]
    pub fn blob_features<'py>(
        &self,
        py: Python<'py>,
        label_img: In2<'py, i32>,
        n_labels: u32,
        min_area: u32,
    ) -> PyResult<Bound<'py, PyList>> {
        blob_features_impl(py, label_img, n_labels, min_area)
    }

    /// Adaptive local-mean threshold on a `uint8` image (`pixel > local_mean - offset`).
    #[pyo3(signature = (img, radius=15, offset=0.0))]
    pub fn adaptive_threshold<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        offset: f32,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        adaptive_threshold_impl(py, img, radius, offset)
    }

    /// Marker-based watershed segmentation on a `float32` relief.
    pub fn watershed<'py>(
        &self,
        py: Python<'py>,
        relief: In2<'py, f32>,
        markers: Vec<(usize, usize)>,
    ) -> PyResult<LabelsAndCount<'py>> {
        watershed_impl(py, relief, markers)
    }

    /// Grow interior regions separated by contour edgels in `graph`.
    #[pyo3(signature = (graph, max_gap=2.0, min_area=50))]
    pub fn grow_regions<'py>(
        &self,
        py: Python<'py>,
        graph: &ContourGraph,
        max_gap: f32,
        min_area: u32,
    ) -> PyResult<LabelsAndCount<'py>> {
        grow_regions_impl(py, graph, max_gap, min_area)
    }
}
