//! Python bindings for `curve`: `Curve`, its frames and its point queries.
//!
//! Points go in and out as `(N, 2)` arrays of `(x, y)` rows, `float32` out. A native
//! `Error` is a `ValueError`.

use numpy::ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::curve::{self, Side};
use vision_metrology::metric::{CameraModel as NativeCameraModel, Plane3 as NativePlane3};
use vm_primitives::{Point2f, Vec2f};

use crate::metric_py::{CameraModel, Plane3, pose_from_numpy};

fn native_err(e: vm_primitives::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn rows<T: Copy>(a: ArrayView2<'_, T>, f32_of: impl Fn(T) -> f32) -> PyResult<Vec<Point2f>> {
    if a.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "points must have shape (N, 2), got {:?}",
            a.shape()
        )));
    }
    Ok(a.rows()
        .into_iter()
        .map(|r| Point2f::new(f32_of(r[0]), f32_of(r[1])))
        .collect())
}

/// An `(N, 2)` `float32` or `float64` array of `(x, y)` rows, in any memory layout;
/// `float64` is rounded to `float32`.
fn points_from_numpy(points: &Bound<'_, PyAny>) -> PyResult<Vec<Point2f>> {
    if let Ok(a) = points.extract::<PyReadonlyArray2<'_, f32>>() {
        rows(a.as_array(), |v| v)
    } else if let Ok(a) = points.extract::<PyReadonlyArray2<'_, f64>>() {
        rows(a.as_array(), |v| v as f32)
    } else {
        Err(PyValueError::new_err(
            "points must be a 2-D (N, 2) float32 or float64 numpy array",
        ))
    }
}

fn pairs(py: Python<'_>, n: usize, xy: impl Iterator<Item = (f32, f32)>) -> Py<PyArray2<f32>> {
    let data: Vec<f32> = xy.flat_map(|(x, y)| [x, y]).collect();
    Array2::from_shape_vec((n, 2), data)
        .expect("two values per row")
        .into_pyarray(py)
        .unbind()
}

fn vectors(py: Python<'_>, v: &[Vec2f]) -> Py<PyArray2<f32>> {
    pairs(py, v.len(), v.iter().map(|v| (v.x, v.y)))
}

fn side_str(side: Side) -> &'static str {
    match side {
        Side::Positive => "positive",
        Side::Negative => "negative",
        Side::On => "on",
    }
}

/// The tangent, normal and signed curvature at every vertex of a `Curve`.
#[pyclass(skip_from_py_object)]
pub struct CurveFrames {
    inner: curve::CurveFrames,
}

#[pymethods]
impl CurveFrames {
    /// `(N, 2)`: unit tangents.
    #[getter]
    fn tangents(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        vectors(py, &self.inner.tangents)
    }

    /// `(N, 2)`: unit normals, `(-t_y, t_x)`.
    #[getter]
    fn normals(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        vectors(py, &self.inner.normals)
    }

    /// `(N,)`: signed curvature, positive towards the normal.
    #[getter]
    fn curvature(&self, py: Python<'_>) -> Py<PyArray1<f32>> {
        self.inner.curvature.clone().into_pyarray(py).unbind()
    }
}

/// A point of a `Curve` at an arc length, with the polyline's tangent and normal there.
#[pyclass(skip_from_py_object)]
pub struct CurvePoint {
    #[pyo3(get)]
    s: f32,
    #[pyo3(get)]
    point: (f32, f32),
    #[pyo3(get)]
    tangent: (f32, f32),
    #[pyo3(get)]
    normal: (f32, f32),
}

#[pymethods]
impl CurvePoint {
    fn __repr__(&self) -> String {
        format!(
            "CurvePoint(s={}, point={:?}, tangent={:?}, normal={:?})",
            self.s, self.point, self.tangent, self.normal
        )
    }
}

/// The point of a `Curve` nearest to a query. `side` is "positive" (the side the normal
/// points to), "negative" or "on".
#[pyclass(skip_from_py_object)]
pub struct NearestPoint {
    inner: curve::NearestPoint,
}

#[pymethods]
impl NearestPoint {
    #[getter]
    fn s(&self) -> f32 {
        self.inner.s
    }

    #[getter]
    fn point(&self) -> (f32, f32) {
        (self.inner.point.x, self.inner.point.y)
    }

    #[getter]
    fn distance(&self) -> f32 {
        self.inner.distance
    }

    #[getter]
    fn side(&self) -> &'static str {
        side_str(self.inner.side)
    }

    #[getter]
    fn ambiguous(&self) -> bool {
        self.inner.ambiguous
    }

    /// The distance with the side's sign: positive on the normal's side.
    #[getter]
    fn signed_distance(&self) -> f32 {
        self.inner.signed_distance()
    }

    fn __repr__(&self) -> String {
        format!(
            "NearestPoint(s={}, point={:?}, distance={}, side='{}', ambiguous={})",
            self.inner.s,
            self.point(),
            self.inner.distance,
            self.side(),
            if self.inner.ambiguous {
                "True"
            } else {
                "False"
            }
        )
    }
}

fn parse_join(join: &str, max_angle: f32, miter_limit: f32) -> PyResult<curve::Join> {
    match join {
        "round" => Ok(curve::Join::Round { max_angle }),
        "miter" => Ok(curve::Join::Miter { limit: miter_limit }),
        other => Err(PyValueError::new_err(format!(
            "join must be 'round' or 'miter', got '{other}'"
        ))),
    }
}

fn defect_kind_str(kind: curve::OffsetDefectKind) -> &'static str {
    match kind {
        curve::OffsetDefectKind::Fold => "fold",
        curve::OffsetDefectKind::SelfIntersection => "self_intersection",
        curve::OffsetDefectKind::Collapse => "collapse",
        _ => "other",
    }
}

/// One invalid stretch of an `OffsetCurve`. `kind` is "fold", "self_intersection" or
/// "collapse"; `start` and `end` are output point indices, `s_start` and `s_end` source
/// arc lengths (on a closed curve a stretch across the seam ends below where it starts).
#[pyclass(skip_from_py_object)]
pub struct OffsetDefect {
    #[pyo3(get)]
    kind: &'static str,
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    s_start: f32,
    #[pyo3(get)]
    s_end: f32,
}

#[pymethods]
impl OffsetDefect {
    fn __repr__(&self) -> String {
        format!(
            "OffsetDefect(kind='{}', start={}, end={}, s_start={}, s_end={})",
            self.kind, self.start, self.end, self.s_start, self.s_end
        )
    }
}

/// A signed offset of a `Curve`, with every span tagged valid or invalid and the invalid
/// stretches listed in `defects`. Nothing is removed or repaired.
#[pyclass(skip_from_py_object)]
pub struct OffsetCurve {
    inner: curve::OffsetCurve,
}

#[pymethods]
impl OffsetCurve {
    /// `(N, 2)`: the offset polyline; a closed one does not repeat its first point.
    #[getter]
    fn points(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        let p = &self.inner.points;
        pairs(py, p.len(), p.iter().map(|p| (p.x, p.y)))
    }

    /// `(N,)`: per point, the arc length of the source point it is the offset of.
    #[getter]
    fn source_s(&self, py: Python<'_>) -> Py<PyArray1<f32>> {
        self.inner.source_s.clone().into_pyarray(py).unbind()
    }

    /// `(M,)` bool: per span (point `i` to `i + 1`, the last back to 0 when closed),
    /// whether it is valid.
    #[getter]
    fn valid(&self, py: Python<'_>) -> Py<PyArray1<bool>> {
        self.inner.valid.clone().into_pyarray(py).unbind()
    }

    /// The invalid stretches, in order along the offset.
    #[getter]
    fn defects(&self) -> Vec<OffsetDefect> {
        self.inner
            .defects
            .iter()
            .map(|d| OffsetDefect {
                kind: defect_kind_str(d.kind),
                start: d.start,
                end: d.end,
                s_start: d.s_start,
                s_end: d.s_end,
            })
            .collect()
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.closed
    }

    /// Whether every span is valid.
    fn is_valid(&self) -> bool {
        self.inner.is_valid()
    }

    /// The valid stretches as separate open offsets; a valid closed offset whole.
    fn valid_pieces(&self) -> Vec<OffsetCurve> {
        self.inner
            .valid_pieces()
            .into_iter()
            .map(|inner| OffsetCurve { inner })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.points.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "OffsetCurve({} points, closed={}, defects={})",
            self.inner.points.len(),
            if self.inner.closed { "True" } else { "False" },
            self.inner.defects.len()
        )
    }
}

/// An ordered run of points in a plane, open or closed, in the caller's unit.
#[pyclass(skip_from_py_object)]
pub struct Curve {
    inner: curve::Curve,
}

#[pymethods]
impl Curve {
    /// `points` is `(N, 2)`. A closed curve joins its last point to its first; a last
    /// point equal to the first is dropped.
    #[new]
    #[pyo3(signature = (points, closed = false))]
    fn new(points: &Bound<'_, PyAny>, closed: bool) -> PyResult<Self> {
        let points = points_from_numpy(points)?;
        let inner = if closed {
            curve::Curve::closed(points)
        } else {
            curve::Curve::open(points)
        };
        Ok(Self {
            inner: inner.map_err(native_err)?,
        })
    }

    /// `(N, 2)`: the vertices.
    #[getter]
    fn points(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        let p = self.inner.points();
        pairs(py, p.len(), p.iter().map(|p| (p.x, p.y)))
    }

    #[getter]
    fn closed(&self) -> bool {
        self.inner.is_closed()
    }

    /// The total length, the closing chord included on a closed curve.
    #[getter]
    fn length(&self) -> f32 {
        self.inner.length()
    }

    /// `(N,)`: each vertex's arc length from the first.
    fn arc_lengths(&self, py: Python<'_>) -> Py<PyArray1<f32>> {
        self.inner.arc_lengths().into_pyarray(py).unbind()
    }

    /// The curve resampled at about `spacing` along its length.
    fn resample(&self, spacing: f32) -> PyResult<Self> {
        let inner = self.inner.resample(spacing).map_err(native_err)?;
        Ok(Self { inner })
    }

    /// The curve resampled to `count` points uniform along its length.
    fn resample_count(&self, count: usize) -> PyResult<Self> {
        let inner = self.inner.resample_count(count).map_err(native_err)?;
        Ok(Self { inner })
    }

    /// Tangent, normal and signed curvature at every vertex, over the half-window
    /// `window` of arc length.
    fn frames(&self, window: f32) -> PyResult<CurveFrames> {
        let inner = self.inner.frames(window).map_err(native_err)?;
        Ok(CurveFrames { inner })
    }

    /// The point at arc length `s`, or `None` outside an open curve. A closed curve
    /// wraps.
    fn at(&self, s: f32) -> Option<CurvePoint> {
        self.inner.at(s).map(|p| CurvePoint {
            s: p.s,
            point: (p.point.x, p.point.y),
            tangent: (p.tangent.x, p.tangent.y),
            normal: (p.normal.x, p.normal.y),
        })
    }

    /// The point of the curve nearest to `point`; `tolerance` is the distance margin
    /// within which another branch makes the answer ambiguous.
    fn nearest(&self, point: (f32, f32), tolerance: f32) -> PyResult<NearestPoint> {
        let inner = self
            .inner
            .nearest(Point2f::new(point.0, point.1), tolerance)
            .map_err(native_err)?;
        Ok(NearestPoint { inner })
    }

    /// The signed area of a closed curve; `None` for an open one.
    fn signed_area(&self) -> Option<f32> {
        self.inner.signed_area()
    }

    /// The same curve run the other way.
    fn reversed(&self) -> Self {
        Self {
            inner: self.inner.reversed(),
        }
    }

    /// The curve offset by the signed `distance` along its normal, positive towards
    /// the "positive" side. `join` is "round" (arcs of chords turning at most
    /// `max_angle` radians) or "miter" (bevelled past `miter_limit` times the distance).
    /// Raises `ValueError` for a non-finite distance or a join setting out of range.
    #[pyo3(signature = (distance, join = "round", max_angle = 5f32.to_radians(), miter_limit = 2.0))]
    fn offset(
        &self,
        distance: f32,
        join: &str,
        max_angle: f32,
        miter_limit: f32,
    ) -> PyResult<OffsetCurve> {
        let cfg = curve::OffsetConfig {
            join: parse_join(join, max_angle, miter_limit)?,
        };
        let inner = self.inner.offset(distance, &cfg).map_err(native_err)?;
        Ok(OffsetCurve { inner })
    }

    /// This pixel curve on a calibrated plane, in the plane's millimetres. `pose` is
    /// the `(4, 4)` camera-from-reference transform. Raises `ValueError` when a vertex
    /// does not map onto the plane.
    fn to_plane(
        &self,
        camera: CameraModel,
        pose: PyReadonlyArray2<'_, f64>,
        plane: Plane3,
    ) -> PyResult<Self> {
        let camera: NativeCameraModel = camera.into();
        let pose = pose_from_numpy(&pose)?;
        let plane: NativePlane3 = plane.into();
        let inner = self
            .inner
            .to_plane(&camera, &pose, &plane)
            .map_err(native_err)?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.points().len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Curve({} points, closed={}, length={})",
            self.inner.points().len(),
            if self.inner.is_closed() {
                "True"
            } else {
                "False"
            },
            self.inner.length()
        )
    }
}
