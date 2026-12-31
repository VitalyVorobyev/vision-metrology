//! Python bindings for `contour`: edgel graph construction, smoothing, RDP simplification,
//! and contour-to-primitive (line/arc) segmentation.

use crate::convert::Coords;
use crate::error::value_error;
use crate::repr::{PyRepr, boolean, class_repr};
use numpy::{IntoPyArray, PyArray2, ndarray};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use vision_metrology::contour::{
    ChainConfig, ContourBuildConfig, ContourChain as NativeChain,
    ContourGraph as NativeContourGraph, ContourPrimitive as NativePrimitive,
    ContourSegmentConfig as NativeSegmentConfig, ContourSegments as NativeSegments,
    UnexplainedReason, build_graph_from_detector_output,
    build_graph_from_edgels as native_build_graph_from_edgels, segment_contour_edge,
    segment_polyline as native_segment_polyline,
    simplify_polyline_rdp as native_simplify_polyline_rdp,
    smooth_polyline as native_smooth_polyline,
};
use vision_metrology::fit::Fit;
use vm_primitives::edge::{
    Edge2DConfig as NativeEdge2DConfig, Edge2DDetector as NativeEdge2DDetector,
    Edgel as NativeEdgel,
};
use vm_primitives::{Circle2f, Error, Line2f, Point2f, Vec2f};

use crate::config::Edge2DConfig;
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::curve_py::Curve;
use crate::fit_py::{Circle, Line};
use crate::segment::parse_connectivity;
use crate::types::Edgel;

fn points_to_pyarray<'py>(py: Python<'py>, pts: &[Point2f]) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let mut flat = Vec::with_capacity(pts.len() * 2);
    for p in pts {
        flat.push(p.x);
        flat.push(p.y);
    }
    let arr = ndarray::Array2::from_shape_vec((pts.len(), 2), flat)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
}

/// Configuration for contour primitive segmentation (`segment_polyline` / `ContourGraph.segment_primitives`).
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct ContourSegmentConfig {
    /// Maximum allowed orthogonal point deviation for a line segment (pixels).
    pub max_line_dev: f32,
    /// Maximum allowed radial point deviation for a circular arc (pixels).
    pub max_arc_dev: f32,
    /// Minimum support of each emitted line or arc.
    pub min_segment_points: usize,
    /// Largest circle radius accepted as an arc; flatter segments stay lines.
    pub max_arc_radius: f32,
    /// Minimum absolute angular sweep (radians) required to classify a segment as an arc.
    pub min_arc_sweep_rad: f32,
}

impl Default for ContourSegmentConfig {
    fn default() -> Self {
        let d = NativeSegmentConfig::default();
        Self {
            max_line_dev: d.max_line_dev,
            max_arc_dev: d.max_arc_dev,
            min_segment_points: d.min_segment_points,
            max_arc_radius: d.max_arc_radius,
            min_arc_sweep_rad: d.min_arc_sweep_rad,
        }
    }
}

#[pymethods]
impl ContourSegmentConfig {
    #[new]
    #[pyo3(signature = (
        max_line_dev=1.0,
        max_arc_dev=1.0,
        min_segment_points=8,
        max_arc_radius=1e4,
        min_arc_sweep_rad=None
    ))]
    fn new(
        max_line_dev: f32,
        max_arc_dev: f32,
        min_segment_points: usize,
        max_arc_radius: f32,
        min_arc_sweep_rad: Option<f32>,
    ) -> Self {
        let d = Self::default();
        Self {
            max_line_dev,
            max_arc_dev,
            min_segment_points,
            max_arc_radius,
            min_arc_sweep_rad: min_arc_sweep_rad.unwrap_or(d.min_arc_sweep_rad),
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(ContourSegmentConfig(
    max_line_dev,
    max_arc_dev,
    min_segment_points,
    max_arc_radius,
    min_arc_sweep_rad
));

impl ContourSegmentConfig {
    fn to_native(&self) -> PyResult<NativeSegmentConfig> {
        let cfg = NativeSegmentConfig {
            max_line_dev: self.max_line_dev,
            max_arc_dev: self.max_arc_dev,
            min_segment_points: self.min_segment_points,
            max_arc_radius: self.max_arc_radius,
            min_arc_sweep_rad: self.min_arc_sweep_rad,
        };
        cfg.validate().map_err(value_error)?;
        Ok(cfg)
    }
}

/// Fitted line or circular-arc primitive extracted from a contour polyline.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct ContourPrimitive {
    /// Primitive kind: `"line"` or `"arc"`.
    pub kind: String,
    /// Start endpoint `(x, y)` in pixel-center coordinates.
    pub start: (f32, f32),
    /// End endpoint `(x, y)` in pixel-center coordinates.
    pub end: (f32, f32),
    /// Root-mean-square residual deviation (pixels).
    pub rms: f32,
    /// Maximum residual deviation (pixels).
    pub max_dev: f32,
    /// Inclusive endpoint index range `(first, last)` in the input polyline.
    pub range: (usize, usize),
    /// Fitted line when `kind == "line"`, else `None`.
    pub line: Option<Line>,
    /// Fitted circle when `kind == "arc"`, else `None`.
    pub circle: Option<Circle>,
    /// Start angle on the circle (radians) when `kind == "arc"`, else `None`.
    pub start_angle: Option<f32>,
    /// Signed angular sweep (radians) when `kind == "arc"`, else `None`.
    pub sweep_angle: Option<f32>,
}

#[pymethods]
impl ContourPrimitive {
    fn __repr__(&self) -> String {
        format!(
            "ContourPrimitive(kind='{}', rms={:.4}, max_dev={:.4}, range={:?})",
            self.kind, self.rms, self.max_dev, self.range
        )
    }
}

/// A stretch of a contour that no line and no arc describes.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct UnexplainedStretch {
    /// Inclusive endpoint index range `(first, last)` in the input polyline.
    pub range: (usize, usize),
    /// `"not_finite"`, `"too_few_points"` or `"no_fit"`.
    pub reason: String,
}

#[pymethods]
impl UnexplainedStretch {
    fn __repr__(&self) -> String {
        format!(
            "UnexplainedStretch(range={:?}, reason='{}')",
            self.range, self.reason
        )
    }
}

/// A contour as lines, arcs and what is left.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct ContourSegments {
    /// The pieces in the order of the contour.
    pub primitives: Vec<ContourPrimitive>,
    /// The stretches without a piece, in the order of the contour.
    pub unexplained: Vec<UnexplainedStretch>,
}

#[pymethods]
impl ContourSegments {
    fn __repr__(&self) -> String {
        format!(
            "ContourSegments({} primitives, {} unexplained)",
            self.primitives.len(),
            self.unexplained.len()
        )
    }
}

fn convert_segments(
    found: NativeSegments,
    pts: &[Point2f],
    closed: bool,
) -> Result<ContourSegments, Error> {
    // Match segment_polyline's treatment of a repeated closing vertex.
    let mut n = pts.len();
    if closed && n > 2 && (pts[n - 1] - pts[0]).norm() < 1e-4 {
        n -= 1;
    }
    let primitives = found.primitives.into_iter();
    let unexplained = found.unexplained.into_iter();
    Ok(ContourSegments {
        primitives: primitives
            .map(|p| convert_primitive(p, n))
            .collect::<Result<_, Error>>()?,
        unexplained: unexplained
            .map(|u| UnexplainedStretch {
                range: u.range,
                reason: match u.reason {
                    UnexplainedReason::NotFinite => "not_finite",
                    UnexplainedReason::TooFewPoints => "too_few_points",
                    UnexplainedReason::NoFit => "no_fit",
                    _ => unreachable!("unexpected UnexplainedReason variant"),
                }
                .to_string(),
            })
            .collect(),
    })
}

/// A fit with the statistics of a part of a contour, which states no covariance.
fn part<M>(
    fit: Result<Fit<M>, Error>,
    rms: f32,
    max_dev: f32,
    n_used: usize,
) -> Result<Fit<M>, Error> {
    let mut fit = fit?;
    (fit.rms, fit.max_dev, fit.n_used) = (rms, max_dev, n_used);
    Ok(fit)
}

fn convert_primitive(p: NativePrimitive, n: usize) -> Result<ContourPrimitive, Error> {
    let support = |(a, b): (usize, usize)| {
        if a <= b { b - a + 1 } else { n - a + b + 1 }
    };
    Ok(match p {
        NativePrimitive::Line(l) => {
            let along = |q: Point2f| f64::from(l.line.dir.dot(&(q - l.line.p)));
            let (a, b) = (along(l.start), along(l.end));
            let line = Fit::<Line2f>::known(l.line, (a.min(b), a.max(b)), None);
            let fit = part(line, l.rms, l.max_dev, support(l.range))?;
            ContourPrimitive {
                kind: "line".to_string(),
                start: (l.start.x, l.start.y),
                end: (l.end.x, l.end.y),
                rms: l.rms,
                max_dev: l.max_dev,
                range: l.range,
                line: Some(Line { fit, status: None }),
                circle: None,
                start_angle: None,
                sweep_angle: None,
            }
        }
        NativePrimitive::Arc(a) => {
            let circle = Fit::<Circle2f>::known(a.circle, None);
            let fit = part(circle, a.rms, a.max_dev, support(a.range))?;
            ContourPrimitive {
                kind: "arc".to_string(),
                start: (a.start.x, a.start.y),
                end: (a.end.x, a.end.y),
                rms: a.rms,
                max_dev: a.max_dev,
                range: a.range,
                line: None,
                circle: Some(Circle { fit, status: None }),
                start_angle: Some(a.start_angle),
                sweep_angle: Some(a.sweep_angle),
            }
        }
        _ => unreachable!("unexpected ContourPrimitive variant"),
    })
}

/// A junction-aware graph of subpixel edgel chains.
#[pyclass]
pub struct ContourGraph {
    inner: NativeContourGraph,
}

impl ContourGraph {
    pub(crate) fn native(&self) -> &NativeContourGraph {
        &self.inner
    }
}

#[pymethods]
impl ContourGraph {
    #[getter]
    pub fn num_nodes(&self) -> usize {
        self.inner.nodes.len()
    }

    #[getter]
    pub fn num_edges(&self) -> usize {
        self.inner.edges.len()
    }

    #[getter]
    pub fn num_junctions(&self) -> usize {
        self.inner.num_junctions()
    }

    /// Every edge's polyline, as `(N, 2)` `float32` arrays in edge order.
    pub fn polylines<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f32>>>> {
        self.inner
            .edges
            .iter()
            .map(|e| points_to_pyarray(py, &e.points))
            .collect()
    }

    /// Arc length of each edge, in pixels, in the same order as `polylines`.
    pub fn edge_lengths(&self) -> Vec<f32> {
        self.inner.edges.iter().map(|e| e.length).collect()
    }

    /// Mean gradient strength along each edge, in the same order as `polylines`.
    /// Populated when built with `record_strengths=True` (`0.0` otherwise).
    pub fn edge_scores(&self) -> Vec<f32> {
        self.inner.edges.iter().map(|e| e.score).collect()
    }

    /// Whether each edge is a closed loop, in the same order as `polylines`.
    pub fn edge_is_loops(&self) -> Vec<bool> {
        self.inner.edges.iter().map(|e| e.is_loop).collect()
    }

    /// Join the edges through junctions and small gaps into chains that follow one boundary.
    #[pyo3(signature = (max_gap=6.0, min_radius=16.0))]
    pub fn chains(
        &self,
        py: Python<'_>,
        max_gap: f32,
        min_radius: f32,
    ) -> PyResult<Vec<ContourChain>> {
        let cfg = ChainConfig {
            max_gap,
            min_radius,
        };
        let chains = py.detach(|| self.inner.chains(&cfg)).map_err(value_error)?;
        Ok(chains
            .into_iter()
            .map(|inner| ContourChain { inner })
            .collect())
    }

    /// Edge `index` as a `Curve`, closed when it is a loop.
    pub fn edge_curve(&self, index: usize) -> PyResult<Curve> {
        let edge = self.inner.edges.get(index).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "edge {index} of a graph with {}",
                self.inner.edges.len()
            ))
        })?;
        edge.to_curve().map(Curve::from).map_err(value_error)
    }

    /// Segment every edge polyline into straight lines and circular arcs, in edge order.
    #[pyo3(signature = (config=None))]
    pub fn segment_primitives(
        &self,
        py: Python<'_>,
        config: Option<ContourSegmentConfig>,
    ) -> PyResult<Vec<ContourSegments>> {
        let cfg = config.unwrap_or_default().to_native()?;
        py.detach(|| {
            self.inner
                .edges
                .iter()
                .map(|e| {
                    let found = segment_contour_edge(e, &cfg)?;
                    convert_segments(found, &e.points, e.is_loop)
                })
                .collect::<Result<_, Error>>()
        })
        .map_err(value_error)
    }
}

/// Edges of a `ContourGraph` that follow each other along one boundary.
#[pyclass(skip_from_py_object)]
pub struct ContourChain {
    inner: NativeChain,
}

#[pymethods]
impl ContourChain {
    /// The edges in order, as indices into `ContourGraph.polylines()`.
    #[getter]
    fn edges(&self) -> Vec<usize> {
        self.inner.edges.iter().map(|e| e.id).collect()
    }

    /// Per edge: the chain runs through it backwards.
    #[getter]
    fn reversed(&self) -> Vec<bool> {
        self.inner.edges.iter().map(|e| e.reversed).collect()
    }

    /// Per edge: where it begins in `points`.
    #[getter]
    fn starts(&self) -> Vec<usize> {
        self.inner.edges.iter().map(|e| e.start).collect()
    }

    /// Per edge: the distance from the end of the edge before, in pixels.
    #[getter]
    fn gaps(&self) -> Vec<f32> {
        self.inner.edges.iter().map(|e| e.gap).collect()
    }

    /// `(N, 2)`: the points of the edges in order.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        points_to_pyarray(py, &self.inner.points)
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.closed
    }

    /// The chain as a `Curve`.
    fn to_curve(&self) -> PyResult<Curve> {
        self.inner.to_curve().map(Curve::from).map_err(value_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "ContourChain({} edges, {} points, closed={})",
            self.inner.edges.len(),
            self.inner.points.len(),
            boolean(self.inner.closed)
        )
    }
}

/// Run the 2-D edge detector on `img` (`uint8`, `uint16`, or `float32`) and build a contour graph in one step.
#[pyfunction]
#[pyo3(signature = (
    img,
    edge_config=None,
    connectivity=8,
    min_component_size=None,
    record_geometry=None,
    thin=None,
    record_strengths=None
))]
#[allow(clippy::too_many_arguments)]
pub fn build_contour_graph(
    py: Python<'_>,
    img: &Bound<'_, PyAny>,
    edge_config: Option<Edge2DConfig>,
    connectivity: u8,
    min_component_size: Option<usize>,
    record_geometry: Option<bool>,
    thin: Option<bool>,
    record_strengths: Option<bool>,
) -> PyResult<ContourGraph> {
    let any = any_image_from_numpy(py, img)?;
    let edge_cfg: NativeEdge2DConfig = edge_config.unwrap_or_default().to_native()?;
    let contour_cfg = parse_contour_config(
        connectivity,
        min_component_size,
        record_geometry,
        thin,
        record_strengths,
    )?;
    let inner = py
        .detach(|| {
            let mut detector = NativeEdge2DDetector::new();
            with_any_image!(any, view => {
                build_graph_from_detector_output(view, &mut detector, &edge_cfg, &contour_cfg)
            })
        })
        .map_err(value_error)?;
    Ok(ContourGraph { inner })
}

/// Gaussian-smooth a polyline in arc-length space.
#[pyfunction]
pub fn smooth_polyline<'py>(
    py: Python<'py>,
    points: Coords<'py>,
    sigma: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let pts = points.points("points")?;
    let smoothed = py
        .detach(|| native_smooth_polyline(&pts, sigma))
        .map_err(value_error)?;
    points_to_pyarray(py, &smoothed)
}

/// Iterative Ramer–Douglas–Peucker polyline simplification returning sorted kept vertex indices.
#[pyfunction]
pub fn simplify_polyline_rdp(
    py: Python<'_>,
    points: Coords<'_>,
    epsilon: f32,
) -> PyResult<Vec<usize>> {
    let pts = points.points("points")?;
    py.detach(|| native_simplify_polyline_rdp(&pts, epsilon))
        .map_err(value_error)
}

/// Segment an `(N, 2)` float polyline into straight lines and circular arcs. Every point is in
/// one piece or in one unexplained stretch.
#[pyfunction]
#[pyo3(signature = (points, is_closed=false, config=None))]
pub fn segment_polyline(
    py: Python<'_>,
    points: Coords<'_>,
    is_closed: bool,
    config: Option<ContourSegmentConfig>,
) -> PyResult<ContourSegments> {
    let pts = points.points("points")?;
    let cfg = config.unwrap_or_default().to_native()?;
    py.detach(|| {
        let found = native_segment_polyline(&pts, is_closed, &cfg)?;
        convert_segments(found, &pts, is_closed)
    })
    .map_err(value_error)
}

fn parse_contour_config(
    connectivity: u8,
    min_component_size: Option<usize>,
    record_geometry: Option<bool>,
    thin: Option<bool>,
    record_strengths: Option<bool>,
) -> PyResult<ContourBuildConfig> {
    Ok(ContourBuildConfig {
        connectivity: parse_connectivity(connectivity)?,
        min_component_size: min_component_size.unwrap_or(2),
        record_strengths: record_strengths.unwrap_or(false),
        record_geometry: record_geometry.unwrap_or(false),
        thin: thin.unwrap_or(true),
    })
}

/// Build a junction-aware [`ContourGraph`] from raw 2-D [`Edgel`] detections and image bounds.
#[pyfunction]
#[pyo3(signature = (
    width,
    height,
    edgels,
    connectivity=8,
    min_component_size=None,
    record_geometry=None,
    thin=None,
    record_strengths=None
))]
#[allow(clippy::too_many_arguments)]
pub fn build_graph_from_edgels(
    py: Python<'_>,
    width: usize,
    height: usize,
    edgels: Vec<PyRef<'_, Edgel>>,
    connectivity: u8,
    min_component_size: Option<usize>,
    record_geometry: Option<bool>,
    thin: Option<bool>,
    record_strengths: Option<bool>,
) -> PyResult<ContourGraph> {
    let contour_cfg = parse_contour_config(
        connectivity,
        min_component_size,
        record_geometry,
        thin,
        record_strengths,
    )?;
    if width == 0 || height == 0 || edgels.is_empty() {
        return Ok(ContourGraph {
            inner: native_build_graph_from_edgels(width, height, &[], &contour_cfg),
        });
    }
    let max_x = (width - 1) as isize;
    let max_y = (height - 1) as isize;
    let native_edgels: Vec<NativeEdgel> = edgels
        .into_iter()
        .map(|e| {
            let ix = (e.x.round() as isize).clamp(0, max_x) as usize;
            let iy = (e.y.round() as isize).clamp(0, max_y) as usize;
            NativeEdgel::new(
                Point2f::new(e.x, e.y),
                Vec2f::new(e.nx, e.ny),
                e.strength,
                (ix, iy),
            )
        })
        .collect();
    Ok(ContourGraph {
        inner: py
            .detach(|| native_build_graph_from_edgels(width, height, &native_edgels, &contour_cfg)),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ContourGraph>()?;
    m.add_class::<ContourChain>()?;
    m.add_class::<ContourSegmentConfig>()?;
    m.add_class::<ContourPrimitive>()?;
    m.add_class::<ContourSegments>()?;
    m.add_class::<UnexplainedStretch>()?;
    m.add_function(pyo3::wrap_pyfunction!(build_contour_graph, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(build_graph_from_edgels, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(smooth_polyline, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(simplify_polyline_rdp, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(segment_polyline, m)?)?;
    Ok(())
}
