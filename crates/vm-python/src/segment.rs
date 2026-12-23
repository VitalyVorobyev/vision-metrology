//! Python bindings for segmentation operations.

use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use vision_metrology::contour::Connectivity;
use vision_metrology::segment::{
    AdaptiveThreshConfig, CcLabel, RegionGrowConfig, adaptive_threshold, blob_features,
    component_stats, grow_regions, label_connected_components, otsu_threshold, threshold_binary,
    watershed,
};
use vm_primitives::Image;

use crate::contour_py::ContourGraph;
use crate::convert::{In2, image_from_numpy};
use crate::types::ComponentStats;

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
    /// Bounding box top-left X.
    pub bbox_x: f32,
    /// Bounding box top-left Y.
    pub bbox_y: f32,
    /// Bounding box width span.
    pub bbox_w: f32,
    /// Bounding box height span.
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

pub(crate) fn otsu_threshold_impl(py: Python<'_>, img: In2<'_, u8>) -> PyResult<u8> {
    let image = image_from_numpy(py, &img)?;
    Ok(py.detach(|| otsu_threshold(image.as_view())))
}

pub(crate) fn threshold_binary_impl<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    threshold: u8,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let image = image_from_numpy(py, &img)?;
    let out = py.detach(|| threshold_binary(&image, threshold));
    let arr =
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
}

/// `4` or `8` as a [`Connectivity`]; anything else is a `ValueError`.
pub(crate) fn parse_connectivity(connectivity: u8) -> PyResult<Connectivity> {
    match connectivity {
        4 => Ok(Connectivity::C4),
        8 => Ok(Connectivity::C8),
        other => Err(PyValueError::new_err(format!(
            "connectivity must be 4 or 8, got {other}"
        ))),
    }
}

pub(crate) fn label_components_impl<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    connectivity: Option<u8>,
) -> PyResult<(Bound<'py, PyArray2<i32>>, u32)> {
    let image = image_from_numpy(py, &img)?;
    let conn = parse_connectivity(connectivity.unwrap_or(8))?;

    let (ccl, flat) = py.detach(|| {
        let ccl = label_connected_components(image.as_view(), conn);
        let flat: Vec<i32> = ccl.label_map.data().iter().map(|&v| v as i32).collect();
        (ccl, flat)
    });
    let arr = numpy::ndarray::Array2::from_shape_vec((image.height(), image.width()), flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    Ok((arr.into_pyarray(py), ccl.num_labels))
}

/// A label map from an `int32` array: 0 is background, any positive value a region.
///
/// `max_label` is the highest label the caller can use; `None` allows any. A negative or
/// too large label is a `ValueError` naming the first one in row-major order.
pub(crate) fn ccl_from_numpy(
    label_img: &In2<'_, i32>,
    n_labels: u32,
    max_label: Option<u32>,
) -> PyResult<CcLabel> {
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
        let hint = if v < 0 {
            "; `watershed` and `grow_regions` number regions from 0 and mark boundaries -1, \
             so pass `np.where(labels >= 0, labels + 1, 0)`"
        } else {
            ""
        };
        let regions = match max_label {
            Some(_) => format!("1..={n_labels} for regions (n_labels = {n_labels})"),
            None => "a positive label for each region".into(),
        };
        return Err(PyValueError::new_err(format!(
            "label_img holds label {v} at (x={x}, y={y}): expected 0 for background and \
             {regions}{hint}"
        )));
    }
    let data: Vec<u32> = labels.iter().map(|&v| v as u32).collect();
    let label_map = Image::from_vec(w, h, data)
        .map_err(|e| PyValueError::new_err(format!("image error: {e}")))?;
    Ok(CcLabel {
        label_map,
        num_labels: n_labels,
    })
}

pub(crate) fn component_stats_impl<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    min_area: Option<u32>,
) -> PyResult<Bound<'py, PyList>> {
    let ccl = ccl_from_numpy(&label_img, n_labels, Some(n_labels))?;
    let stats = py.detach(|| component_stats(&ccl, min_area.unwrap_or(1)));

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
    min_area: Option<u32>,
) -> PyResult<Bound<'py, PyList>> {
    let ccl = ccl_from_numpy(&label_img, n_labels, Some(n_labels))?;
    let blobs = py.detach(|| blob_features(&ccl, min_area.unwrap_or(1)));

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
    let out = py.detach(|| adaptive_threshold(image.as_view(), &cfg));
    let arr =
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
}

pub(crate) fn watershed_impl<'py>(
    py: Python<'py>,
    gradient: In2<'py, f32>,
    markers: Vec<(usize, usize)>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let image = image_from_numpy(py, &gradient)?;
    let (w, h) = (image.width(), image.height());
    for &(mx, my) in &markers {
        if mx >= w || my >= h {
            return Err(PyValueError::new_err(format!(
                "watershed marker ({mx}, {my}) out of bounds for {w}x{h} gradient image"
            )));
        }
    }
    let out = py.detach(|| watershed(image.as_view(), &markers));
    let arr =
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
}

pub(crate) fn grow_regions_impl<'py>(
    py: Python<'py>,
    graph: &ContourGraph,
    max_gap: f32,
    min_area: u32,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let cfg = RegionGrowConfig { max_gap, min_area };
    let graph = graph.native();
    let out = py.detach(|| grow_regions(graph, &cfg));
    let arr =
        numpy::ndarray::Array2::from_shape_vec((out.height(), out.width()), out.data().to_vec())
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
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

    /// Compute the Otsu threshold for an 8-bit image.
    pub fn otsu_threshold(&self, py: Python<'_>, img: In2<'_, u8>) -> PyResult<u8> {
        otsu_threshold_impl(py, img)
    }

    /// Apply a global threshold: pixels > `threshold` become 255, else 0.
    pub fn threshold_binary<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        threshold: u8,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        threshold_binary_impl(py, img, threshold)
    }

    /// Label connected components in a binary image.
    pub fn label_components<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        connectivity: Option<u8>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, u32)> {
        label_components_impl(py, img, connectivity)
    }

    /// Compute per-component statistics from a label image.
    pub fn component_stats<'py>(
        &self,
        py: Python<'py>,
        label_img: In2<'py, i32>,
        n_labels: u32,
        min_area: Option<u32>,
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
        blob_features_impl(py, label_img, n_labels, Some(min_area))
    }

    /// Adaptive local-mean threshold on a `uint8` image (`pixel > local_mean - offset`).
    #[pyo3(signature = (img, radius=15, offset=5.0))]
    pub fn adaptive_threshold<'py>(
        &self,
        py: Python<'py>,
        img: In2<'py, u8>,
        radius: usize,
        offset: f32,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        adaptive_threshold_impl(py, img, radius, offset)
    }

    /// Marker-based watershed segmentation on a `float32` gradient image.
    pub fn watershed<'py>(
        &self,
        py: Python<'py>,
        gradient: In2<'py, f32>,
        markers: Vec<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        watershed_impl(py, gradient, markers)
    }

    /// Grow interior regions separated by contour edgels in `graph`.
    #[pyo3(signature = (graph, max_gap=2.0, min_area=50))]
    pub fn grow_regions<'py>(
        &self,
        py: Python<'py>,
        graph: &ContourGraph,
        max_gap: f32,
        min_area: u32,
    ) -> PyResult<Bound<'py, PyArray2<i32>>> {
        grow_regions_impl(py, graph, max_gap, min_area)
    }
}
