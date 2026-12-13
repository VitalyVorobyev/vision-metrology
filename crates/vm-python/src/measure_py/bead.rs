//! `BeadTracker`, `TrackedBead`, `BeadPass` and `BeadSolve`.

use numpy::ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use vision_metrology::measure::diagnostics::explain_bead_with_mask;
use vision_metrology::measure::{
    BeadPass as NativeBeadPass, BeadPathScore, BeadReject, BeadSide, BeadSolve as NativeBeadSolve,
    BeadTracker as NativeBeadTracker, TrackedBead as NativeTrackedBead,
};
use vm_primitives::Point2f;

use super::bead_cap::BeadEnds;
use super::bead_trace::BeadTrace;
use crate::config::BeadConfig;
use crate::convert::{any_image_from_numpy, image_from_numpy_u8, with_any_image};

/// The rows of an `(N, 2)` array as points, in any memory layout.
fn rows_to_points<T: Copy>(
    a: ArrayView2<'_, T>,
    f32_of: impl Fn(T) -> f32,
) -> PyResult<Vec<Point2f>> {
    if a.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "prior must have shape (N, 2), got {:?}",
            a.shape()
        )));
    }
    Ok(a.rows()
        .into_iter()
        .map(|r| Point2f::new(f32_of(r[0]), f32_of(r[1])))
        .collect())
}

/// The prior: an `(N, 2)` `float32` or `float64` array of `(x, y)` rows, in any memory
/// layout; `float64` is rounded to `float32`.
pub(super) fn prior_from_numpy(prior: &Bound<'_, PyAny>) -> PyResult<Vec<Point2f>> {
    if let Ok(a) = prior.extract::<PyReadonlyArray2<'_, f32>>() {
        rows_to_points(a.as_array(), |v| v)
    } else if let Ok(a) = prior.extract::<PyReadonlyArray2<'_, f64>>() {
        rows_to_points(a.as_array(), |v| v as f32)
    } else {
        Err(PyValueError::new_err(
            "prior must be a 2-D (N, 2) float32 or float64 numpy array",
        ))
    }
}

/// A wall side's name: "first" (the −n side) or "second" (the +n side).
pub(super) fn side_name(s: BeadSide) -> &'static str {
    match s {
        BeadSide::First => "first",
        BeadSide::Second => "second",
    }
}

/// A coupled path's score as `(margin, evidence)`; both `None` with per-station pairing,
/// and the margin `None` without a station with a wall.
fn path_parts(p: Option<BeadPathScore>) -> (Option<f32>, Option<f32>) {
    (p.and_then(|p| p.margin), p.map(|p| p.evidence))
}

/// Reject counts as a dict, in the fixed reason order.
fn rejects_dict<'py>(py: Python<'py>, rejects: &[(BeadReject, usize)]) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    for &(r, n) in rejects {
        d.set_item(r.as_str(), n)?;
    }
    Ok(d.unbind())
}

/// `(N, 2)` rows as a `float32` array.
pub(super) fn rows(py: Python<'_>, xy: Vec<f32>) -> PyResult<Py<PyArray2<f32>>> {
    let n = xy.len() / 2;
    let arr =
        Array2::from_shape_vec((n, 2), xy).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).unbind())
}

/// One pass's solve and the correction it applied — mirrors
/// `vision_metrology::measure::BeadSolve`.
///
/// Lengths are in px. `step_scale` is the fraction of the solved correction applied, below
/// 1 when the full step would fold the curve; `irls_iters` counts the reweighted solves
/// after the first, least-squares one.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct BeadSolve {
    pub correction_rms: f32,
    pub correction_max: f32,
    pub residual_rms: f32,
    pub residual_max: f32,
    pub step_scale: f32,
    pub irls_iters: usize,
}

impl From<NativeBeadSolve> for BeadSolve {
    fn from(s: NativeBeadSolve) -> Self {
        Self {
            correction_rms: s.correction_rms,
            correction_max: s.correction_max,
            residual_rms: s.residual_rms,
            residual_max: s.residual_max,
            step_scale: s.step_scale,
            irls_iters: s.irls_iters,
        }
    }
}

#[pymethods]
impl BeadSolve {
    fn __repr__(&self) -> String {
        format!(
            "BeadSolve(correction_max={:.4}, residual_rms={:.4}, step_scale={:.3})",
            self.correction_max, self.residual_rms, self.step_scale
        )
    }
}

/// One tracking pass — mirrors `vision_metrology::measure::BeadPass`.
///
/// `longest_gap` is in px; `solve` is `None` when the pass found too few pairs to solve
/// and left the curve where it was; `rejects` counts the stations rejected, by reason.
/// With coupled pairing, `path_margin` is the pass's whole-call margin (the first pass's
/// window is the prior's, so its margin flags a competing line) and `path_evidence` the
/// path's mean gain per px over absence; both are `None` with per-station pairing.
#[pyclass(get_all, skip_from_py_object)]
pub struct BeadPass {
    pub n_valid: usize,
    pub support: f32,
    pub longest_gap: f32,
    pub solve: Option<BeadSolve>,
    pub rejects: Py<PyDict>,
    pub path_margin: Option<f32>,
    pub path_evidence: Option<f32>,
}

impl BeadPass {
    fn from_native(py: Python<'_>, p: &NativeBeadPass) -> PyResult<Self> {
        let (path_margin, path_evidence) = path_parts(p.path);
        Ok(Self {
            path_margin,
            path_evidence,
            n_valid: p.n_valid,
            support: p.support,
            longest_gap: p.longest_gap,
            solve: p.solve.map(BeadSolve::from),
            rejects: rejects_dict(py, &p.rejects)?,
        })
    }
}

#[pymethods]
impl BeadPass {
    fn __repr__(&self) -> String {
        format!(
            "BeadPass(n_valid={}, support={:.3}, solve={:?})",
            self.n_valid,
            self.support,
            self.solve.map(|s| s.correction_max)
        )
    }
}

/// A tracked bead — mirrors `vision_metrology::measure::TrackedBead`, as arrays.
///
/// Every array has one row per station of the refined curve. `centerline` is the next
/// call's prior as it stands. `normals` are the unit normals the final strips scanned
/// along; `offset`, `width`, `confidence`, `center`, `first` and `second` (the edges on
/// the −n and +n sides) come from the final stage and are NaN where it rejected, and
/// `reject` names the reason there (`None` at a hit). The statistics over the hits are
/// `None` when there are none.
///
/// With coupled pairing, `margin` is each station's max-marginal margin (NaN where the
/// path found no wall), `wall` the one wall of a `"one_sided"` station (NaN elsewhere)
/// and `wall_side` its side, `"first"` or `"second"`; `path_margin` and `path_evidence`
/// score the final stage's path. With per-station pairing they are NaN and `None`.
///
/// `ends` is `None` unless `BeadConfig.ends` is set; then it holds the measured rim of
/// each end, as `BeadEnds`.
#[pyclass(get_all, skip_from_py_object)]
pub struct TrackedBead {
    pub centerline: Py<PyArray2<f32>>,
    pub spacing: f32,
    pub normals: Py<PyArray2<f32>>,
    pub offset: Py<PyArray1<f32>>,
    pub width: Py<PyArray1<f32>>,
    pub confidence: Py<PyArray1<f32>>,
    pub center: Py<PyArray2<f32>>,
    pub first: Py<PyArray2<f32>>,
    pub second: Py<PyArray2<f32>>,
    pub reject: Vec<Option<&'static str>>,
    pub margin: Py<PyArray1<f32>>,
    pub wall: Py<PyArray2<f32>>,
    pub wall_side: Vec<Option<&'static str>>,
    pub path_margin: Option<f32>,
    pub path_evidence: Option<f32>,
    pub support: f32,
    pub longest_gap: f32,
    pub n_used: usize,
    pub center_rms: Option<f32>,
    pub center_max_dev: Option<f32>,
    pub width_mean: Option<f32>,
    pub width_std: Option<f32>,
    pub width_min: Option<f32>,
    pub width_max: Option<f32>,
    pub rejects: Py<PyDict>,
    /// "converged", "pass_limit" or "too_few_valid".
    pub stop: &'static str,
    pub passes: Vec<Py<BeadPass>>,
    pub ends: Option<Py<BeadEnds>>,
}

impl TrackedBead {
    pub(super) fn from_native(py: Python<'_>, b: NativeTrackedBead) -> PyResult<Self> {
        let n = b.samples.len();
        let (mut normals, mut center, mut first, mut second) = (
            Vec::with_capacity(2 * n),
            Vec::with_capacity(2 * n),
            Vec::with_capacity(2 * n),
            Vec::with_capacity(2 * n),
        );
        let (mut offset, mut width, mut confidence) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut reject = Vec::with_capacity(n);
        let (mut margin, mut wall, mut wall_side) = (
            Vec::with_capacity(n),
            Vec::with_capacity(2 * n),
            Vec::with_capacity(n),
        );
        for s in &b.samples {
            normals.extend([s.normal.x, s.normal.y]);
            margin.push(s.margin.unwrap_or(f32::NAN));
            match &s.wall {
                Some(w) => {
                    wall.extend([w.edge.p.x, w.edge.p.y]);
                    wall_side.push(Some(side_name(w.side)));
                }
                None => {
                    wall.extend([f32::NAN, f32::NAN]);
                    wall_side.push(None);
                }
            }
            match &s.hit {
                Ok(h) => {
                    center.extend([h.pair.center.x, h.pair.center.y]);
                    first.extend([h.pair.first.p.x, h.pair.first.p.y]);
                    second.extend([h.pair.second.p.x, h.pair.second.p.y]);
                    offset.push(h.offset);
                    width.push(h.pair.width);
                    confidence.push(h.confidence);
                    reject.push(None);
                }
                Err(r) => {
                    for v in [&mut center, &mut first, &mut second] {
                        v.extend([f32::NAN, f32::NAN]);
                    }
                    offset.push(f32::NAN);
                    width.push(f32::NAN);
                    confidence.push(f32::NAN);
                    reject.push(Some(r.as_str()));
                }
            }
        }
        let centerline = b.centerline.iter().flat_map(|p| [p.x, p.y]).collect();
        let stats = b.summary.stats;
        let passes = b
            .track
            .passes
            .iter()
            .map(|p| Py::new(py, BeadPass::from_native(py, p)?))
            .collect::<PyResult<_>>()?;
        let (path_margin, path_evidence) = path_parts(b.summary.path);
        let ends = b
            .ends
            .as_ref()
            .map(|e| Py::new(py, BeadEnds::from_native(py, e)?))
            .transpose()?;
        Ok(Self {
            ends,
            margin: margin.into_pyarray(py).unbind(),
            wall: rows(py, wall)?,
            wall_side,
            path_margin,
            path_evidence,
            centerline: rows(py, centerline)?,
            spacing: b.spacing,
            normals: rows(py, normals)?,
            offset: offset.into_pyarray(py).unbind(),
            width: width.into_pyarray(py).unbind(),
            confidence: confidence.into_pyarray(py).unbind(),
            center: rows(py, center)?,
            first: rows(py, first)?,
            second: rows(py, second)?,
            reject,
            support: b.summary.support,
            longest_gap: b.summary.longest_gap,
            n_used: stats.map_or(0, |s| s.n_used),
            center_rms: stats.map(|s| s.center_rms),
            center_max_dev: stats.map(|s| s.center_max_dev),
            width_mean: stats.map(|s| s.width_mean),
            width_std: stats.map(|s| s.width_std),
            width_min: stats.map(|s| s.width_min),
            width_max: stats.map(|s| s.width_max),
            rejects: rejects_dict(py, &b.summary.rejects)?,
            stop: b.track.stop.as_str(),
            passes,
        })
    }
}

#[pymethods]
impl TrackedBead {
    fn __repr__(&self) -> String {
        format!(
            "TrackedBead(stations={}, support={:.3}, stop='{}', width_mean={:?})",
            self.reject.len(),
            self.support,
            self.stop,
            self.width_mean
        )
    }
}

/// Tracks a bead along a prior curve and measures it — mirrors
/// `vision_metrology::measure::BeadTracker`.
///
/// `BeadTracker(config)` raises `ValueError` for an invalid config. `track(image, prior)`
/// takes a `uint8`, `uint16` or `float32` image and an `(N, 2)` `float32` or `float64`
/// prior, and raises `ValueError` for a prior with fewer than two points, a non-finite
/// point or no length; a bead that is not there is a `TrackedBead` with every station
/// rejected. `explain(image, prior)` takes the same arguments and raises the same way.
#[pyclass]
pub struct BeadTracker {
    inner: NativeBeadTracker,
    config: BeadConfig,
}

#[pymethods]
impl BeadTracker {
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<BeadConfig>) -> PyResult<Self> {
        let config = config.unwrap_or_default();
        let inner = NativeBeadTracker::new(config.to_native()?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner, config })
    }

    /// The config the tracker runs with; assigning one validates it as the constructor
    /// does.
    #[getter]
    pub fn config(&self) -> BeadConfig {
        self.config.clone()
    }

    #[setter]
    pub fn set_config(&mut self, config: BeadConfig) -> PyResult<()> {
        self.inner
            .set_config(config.to_native()?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.config = config;
        Ok(())
    }

    /// Track the bead on `image` from `prior` and measure it along the refined curve.
    /// A same-sized uint8 mask excludes zeros and requires continuous derivatives
    /// in both stages.
    #[pyo3(signature = (image, prior, *, mask=None))]
    pub fn track(
        &mut self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        prior: &Bound<'_, PyAny>,
        mask: Option<PyReadonlyArray2<'_, u8>>,
    ) -> PyResult<TrackedBead> {
        let prior = prior_from_numpy(prior)?;
        let mask = mask.map(|m| image_from_numpy_u8(py, &m)).transpose()?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let bead =
            with_any_image!(any, view => self.inner.track_with_mask(view, &prior, mask.as_ref()))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        TrackedBead::from_native(py, bead)
    }

    /// Track as `track` does and keep every station's evidence — see `BeadTrace`. A
    /// rejected station is part of the trace, never an exception.
    #[pyo3(signature = (image, prior, *, mask=None))]
    pub fn explain(
        &mut self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        prior: &Bound<'_, PyAny>,
        mask: Option<PyReadonlyArray2<'_, u8>>,
    ) -> PyResult<BeadTrace> {
        let prior = prior_from_numpy(prior)?;
        let mask = mask.map(|m| image_from_numpy_u8(py, &m)).transpose()?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let trace = with_any_image!(any, view => explain_bead_with_mask(&mut self.inner, view, &prior, mask.as_ref()))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        BeadTrace::from_native(py, trace)
    }
}
