//! `RibbonTracker`, `TrackedRibbon`, `RibbonPass` and `RibbonSolve`.

use crate::convert::{
    MaskIn, any_image_from_numpy, optional_mask, points_from_float_array, with_any_image,
};
use crate::error::value_error;
use crate::repr::opt;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use vision_metrology::curve::Curve;
use vision_metrology::measure::diagnostics::explain_ribbon;
use vision_metrology::measure::{
    RibbonPass as NativeRibbonPass, RibbonPathScore, RibbonReject, RibbonSide,
    RibbonSolve as NativeRibbonSolve, RibbonTracker as NativeRibbonTracker,
    TrackedRibbon as NativeTrackedRibbon,
};

use super::caliper::hint;
use super::ribbon_cap::RibbonEnds;
use super::ribbon_trace::RibbonTrace;
use crate::config::RibbonConfig;
use crate::shared::Shared;

/// A wall side's name: "first" (the −n side) or "second" (the +n side).
pub(super) fn side_name(s: RibbonSide) -> &'static str {
    match s {
        RibbonSide::First => "first",
        RibbonSide::Second => "second",
    }
}

/// A coupled path's score as `(margin, evidence)`; both `None` with per-station pairing,
/// and the margin `None` without a station with a wall.
fn path_parts(p: Option<RibbonPathScore>) -> (Option<f32>, Option<f32>) {
    (p.and_then(|p| p.margin), p.map(|p| p.evidence))
}

/// Reject counts as a dict, in the fixed reason order.
fn rejects_dict<'py>(py: Python<'py>, rejects: &[(RibbonReject, usize)]) -> PyResult<Py<PyDict>> {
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
/// `vision_metrology::measure::RibbonSolve`.
///
/// Lengths are in px. `step_scale` is the fraction of the solved correction applied, below
/// 1 when the full step would fold the curve; `irls_iters` counts the reweighted solves
/// after the first, least-squares one.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct RibbonSolve {
    pub correction_rms: f32,
    pub correction_max: f32,
    pub residual_rms: f32,
    pub residual_max: f32,
    pub step_scale: f32,
    pub irls_iters: usize,
}

impl From<NativeRibbonSolve> for RibbonSolve {
    fn from(s: NativeRibbonSolve) -> Self {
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
impl RibbonSolve {
    fn __repr__(&self) -> String {
        format!(
            "RibbonSolve(correction_max={:.4}, residual_rms={:.4}, step_scale={:.3})",
            self.correction_max, self.residual_rms, self.step_scale
        )
    }
}

/// One tracking pass — mirrors `vision_metrology::measure::RibbonPass`.
///
/// `longest_gap` is in px; `solve` is `None` when the pass found too few pairs to solve
/// and left the curve where it was; `rejects` counts the stations rejected, by reason.
/// With coupled pairing, `path_margin` is the pass's whole-call margin (the first pass's
/// window is the prior's, so its margin flags a competing line) and `path_evidence` the
/// path's mean gain per px over absence; both are `None` with per-station pairing.
#[pyclass(get_all, skip_from_py_object)]
pub struct RibbonPass {
    pub n_valid: usize,
    pub support: f32,
    pub longest_gap: f32,
    pub solve: Option<RibbonSolve>,
    pub rejects: Py<PyDict>,
    pub path_margin: Option<f32>,
    pub path_evidence: Option<f32>,
}

impl RibbonPass {
    fn from_native(py: Python<'_>, p: &NativeRibbonPass) -> PyResult<Self> {
        let (path_margin, path_evidence) = path_parts(p.path);
        Ok(Self {
            path_margin,
            path_evidence,
            n_valid: p.n_valid,
            support: p.support,
            longest_gap: p.longest_gap,
            solve: p.solve.map(RibbonSolve::from),
            rejects: rejects_dict(py, &p.rejects)?,
        })
    }
}

#[pymethods]
impl RibbonPass {
    fn __repr__(&self) -> String {
        format!(
            "RibbonPass(n_valid={}, support={:.3}, solve={})",
            self.n_valid,
            self.support,
            opt(&self.solve.map(|s| s.correction_max))
        )
    }
}

/// A tracked ribbon — mirrors `vision_metrology::measure::TrackedRibbon`, as arrays.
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
/// `ends` is `None` unless `RibbonConfig.ends` is set; then it holds the measured rim of
/// each end, as `RibbonEnds`. `hint` is set when no station could have had an edge: what the
/// strips read differs by less than the threshold.
#[pyclass(get_all, skip_from_py_object)]
pub struct TrackedRibbon {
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
    pub passes: Vec<Py<RibbonPass>>,
    pub ends: Option<Py<RibbonEnds>>,
    pub hint: Option<String>,
}

impl TrackedRibbon {
    pub(super) fn from_native(py: Python<'_>, b: NativeTrackedRibbon) -> PyResult<Self> {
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
            .map(|p| Py::new(py, RibbonPass::from_native(py, p)?))
            .collect::<PyResult<_>>()?;
        let (path_margin, path_evidence) = path_parts(b.summary.path);
        let ends = b
            .ends
            .as_ref()
            .map(|e| Py::new(py, RibbonEnds::from_native(py, e)?))
            .transpose()?;
        Ok(Self {
            ends,
            hint: hint(b.summary.below_threshold),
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
impl TrackedRibbon {
    fn __repr__(&self) -> String {
        format!(
            "TrackedRibbon(stations={}, support={:.3}, stop='{}', width_mean={})",
            self.reject.len(),
            self.support,
            self.stop,
            opt(&self.width_mean)
        )
    }
}

/// Tracks a ribbon along a prior curve and measures it — mirrors
/// `vision_metrology::measure::RibbonTracker`.
///
/// `RibbonTracker(config)` raises `ConfigError` for an invalid config. `track(image, prior)`
/// takes a `uint8`, `uint16` or `float32` image and an `(N, 2)` `float32` or `float64`
/// prior, and raises `ValueError` for a prior with fewer than two points, a non-finite
/// point or no length; a ribbon that is not there is a `TrackedRibbon` with every station
/// rejected. `explain(image, prior)` takes the same arguments and raises the same way.
#[pyclass]
pub struct RibbonTracker {
    state: Shared<(NativeRibbonTracker, RibbonConfig)>,
}

#[pymethods]
impl RibbonTracker {
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<RibbonConfig>) -> PyResult<Self> {
        let config = config.unwrap_or_default();
        let inner = NativeRibbonTracker::new(config.to_native()?).map_err(value_error)?;
        Ok(Self {
            state: Shared::new((inner, config)),
        })
    }

    /// The config the tracker runs with; assigning one validates it as the constructor
    /// does.
    #[getter]
    pub fn config(&self, py: Python<'_>) -> RibbonConfig {
        self.state.with(py, |(_, config)| config.clone())
    }

    #[setter]
    pub fn set_config(&self, py: Python<'_>, config: RibbonConfig) -> PyResult<()> {
        self.state.with(py, |(inner, current)| {
            inner.set_config(config.to_native()?).map_err(value_error)?;
            *current = config;
            Ok(())
        })
    }

    /// Track the ribbon on `image` from `prior` and measure it along the refined curve.
    /// A same-sized uint8 mask excludes zeros and requires continuous derivatives
    /// in both stages.
    #[pyo3(signature = (image, prior, mask=None))]
    pub fn track(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        prior: &Bound<'_, PyAny>,
        mask: Option<MaskIn<'_>>,
    ) -> PyResult<TrackedRibbon> {
        let prior = Curve::open(points_from_float_array(prior, "prior")?).map_err(value_error)?;
        let mask = optional_mask(mask)?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let ribbon = self
            .state
            .with(
                py,
                |(tracker, _)| with_any_image!(any, view => tracker.track(view, &prior, mask)),
            )
            .map_err(value_error)?;
        TrackedRibbon::from_native(py, ribbon)
    }

    /// Track as `track` does and keep every station's evidence — see `RibbonTrace`. A
    /// rejected station is part of the trace, never an exception.
    #[pyo3(signature = (image, prior, mask=None))]
    pub fn explain(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        prior: &Bound<'_, PyAny>,
        mask: Option<MaskIn<'_>>,
    ) -> PyResult<RibbonTrace> {
        let prior = Curve::open(points_from_float_array(prior, "prior")?).map_err(value_error)?;
        let mask = optional_mask(mask)?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let trace = self
            .state
            .with(py, |(tracker, _)| {
                with_any_image!(any, view => {
                    explain_ribbon(tracker, view, &prior, mask)
                })
            })
            .map_err(value_error)?;
        RibbonTrace::from_native(py, trace)
    }
}
