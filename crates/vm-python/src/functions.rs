//! Declarative module-level APIs.

use crate::convert::{Coords, In2};
use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3::wrap_pyfunction;

use crate::config::{Edge2DConfig, FitConfig, LsdConfig};
use crate::contour_py::ContourGraph;
use crate::detector::detect_edges_impl;
use crate::fit_py::{Circle, Ellipse, Line};
use crate::segment::{
    LabelsAndCount, adaptive_threshold_impl, blob_features_impl, component_stats_impl,
    grow_regions_impl, label_components_impl, otsu_threshold_impl, threshold_binary_impl,
    watershed_impl,
};
use crate::shape::{Fitter, detect_line_segments_impl};

/// Detect edges in a `uint8`, `uint16` or `float32` image.
#[pyfunction]
#[pyo3(signature = (img, config=None))]
pub fn detect_edges<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    config: Option<Edge2DConfig>,
) -> PyResult<Bound<'py, PyList>> {
    detect_edges_impl(py, img, config.unwrap_or_default())
}

/// Detect line segments in a `uint8`, `uint16` or `float32` image.
#[pyfunction]
#[pyo3(signature = (img, config=None))]
pub fn detect_line_segments<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    config: Option<LsdConfig>,
) -> PyResult<Bound<'py, PyList>> {
    detect_line_segments_impl(py, img, config.unwrap_or_default())
}

#[pyfunction]
#[pyo3(signature = (pts, config=None))]
pub fn fit_ellipse(
    py: Python<'_>,
    pts: Coords<'_>,
    config: Option<FitConfig>,
) -> PyResult<Ellipse> {
    Fitter::new(config).fit_ellipse(py, pts)
}

#[pyfunction]
#[pyo3(signature = (pts, config=None))]
pub fn fit_circle(py: Python<'_>, pts: Coords<'_>, config: Option<FitConfig>) -> PyResult<Circle> {
    Fitter::new(config).fit_circle(py, pts)
}

#[pyfunction]
#[pyo3(signature = (pts, config=None))]
pub fn fit_line(py: Python<'_>, pts: Coords<'_>, config: Option<FitConfig>) -> PyResult<Line> {
    Fitter::new(config).fit_line(py, pts)
}

#[pyfunction]
pub fn otsu_threshold<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    otsu_threshold_impl(py, img)
}

#[pyfunction]
pub fn threshold_binary<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    threshold: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    threshold_binary_impl(py, img, threshold)
}

#[pyfunction]
#[pyo3(signature = (img, connectivity=8))]
pub fn label_components<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    connectivity: u8,
) -> PyResult<LabelsAndCount<'py>> {
    label_components_impl(py, img, connectivity)
}

#[pyfunction]
#[pyo3(signature = (label_img, n_labels, min_area=1))]
pub fn component_stats<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    min_area: u32,
) -> PyResult<Bound<'py, PyList>> {
    component_stats_impl(py, label_img, n_labels, min_area)
}

#[pyfunction]
#[pyo3(signature = (label_img, n_labels, min_area=1))]
pub fn blob_features<'py>(
    py: Python<'py>,
    label_img: In2<'py, i32>,
    n_labels: u32,
    min_area: u32,
) -> PyResult<Bound<'py, PyList>> {
    blob_features_impl(py, label_img, n_labels, min_area)
}

#[pyfunction]
#[pyo3(signature = (img, radius=15, offset=0.0))]
pub fn adaptive_threshold<'py>(
    py: Python<'py>,
    img: In2<'py, u8>,
    radius: usize,
    offset: f32,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    adaptive_threshold_impl(py, img, radius, offset)
}

#[pyfunction]
pub fn watershed<'py>(
    py: Python<'py>,
    relief: In2<'py, f32>,
    markers: Vec<(usize, usize)>,
) -> PyResult<LabelsAndCount<'py>> {
    watershed_impl(py, relief, markers)
}

#[pyfunction]
#[pyo3(signature = (graph, max_gap=2.0, min_area=50))]
pub fn grow_regions<'py>(
    py: Python<'py>,
    graph: &ContourGraph,
    max_gap: f32,
    min_area: u32,
) -> PyResult<LabelsAndCount<'py>> {
    grow_regions_impl(py, graph, max_gap, min_area)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(detect_edges, m)?)?;
    m.add_function(wrap_pyfunction!(detect_line_segments, m)?)?;
    m.add_function(wrap_pyfunction!(fit_ellipse, m)?)?;
    m.add_function(wrap_pyfunction!(fit_circle, m)?)?;
    m.add_function(wrap_pyfunction!(fit_line, m)?)?;
    m.add_function(wrap_pyfunction!(crate::match_py::find_shape_model, m)?)?;
    m.add_function(wrap_pyfunction!(otsu_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(threshold_binary, m)?)?;
    m.add_function(wrap_pyfunction!(label_components, m)?)?;
    m.add_function(wrap_pyfunction!(component_stats, m)?)?;
    m.add_function(wrap_pyfunction!(blob_features, m)?)?;
    m.add_function(wrap_pyfunction!(adaptive_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(watershed, m)?)?;
    m.add_function(wrap_pyfunction!(grow_regions, m)?)?;
    crate::boundary_py::register(m)?;
    crate::contour_py::register(m)?;
    crate::morph_py::register(m)?;
    crate::prep_py::register(m)?;
    crate::regions_py::register(m)?;
    crate::filter_py::register(m)?;
    crate::edge1d_py::register(m)?;
    crate::laser_py::register(m)?;
    crate::pose_py::register(m)?;
    crate::fit_py::register(m)?;
    crate::relate_py::register(m)?;
    Ok(())
}
