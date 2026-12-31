//! `EdgeTracker`, `TrackedEdge` and `EdgeTrace`.

use crate::convert::{
    MaskIn, any_image_from_numpy, optional_mask, points_from_float_array, with_any_image,
};
use crate::error::value_error;
use crate::repr::opt;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use vision_metrology::curve::Curve;
use vision_metrology::measure::diagnostics::{EdgeTrace as NativeEdgeTrace, explain_edge};
use vision_metrology::measure::{
    EdgeTracker as NativeEdgeTracker, TrackedEdge as NativeTrackedEdge,
};
use vm_primitives::Image;

use super::caliper::{CaliperTrace, hint};
use super::ribbon::rows;
use crate::config::EdgeTrackConfig;
use crate::shared::Shared;

/// A tracked edge — mirrors `vision_metrology::measure::TrackedEdge`, as arrays.
///
/// Every array and list has one entry per station. `curve` is the refined curve, `(N, 2)`:
/// each station displaced by `smoothed` along its normal, bridged across the stations
/// that observed nothing. `closed` says whether its last point joins its first, as the
/// prior's did. `points`, `tangents` and `normals` are the prior's stations and
/// their unit frames. The native observations are separate: `edge` is each observed edge
/// point, `offset` its signed distance from the station along the normal, `strength` its
/// derivative response per px, `residual` its offset minus the smoothed one and `weight`
/// its weight in the smoothing; all NaN where the station observed nothing, and `reject`
/// names the reason there (`None` at an observation). `margin` is each observation's
/// ambiguity margin, always finite; NaN where the station observed nothing or has no
/// competing answer.
///
/// The summary: `n_observed`, `support` (the observed fraction), `longest_gap` (px of
/// curve without an observation), `residual_rms` and `residual_max` (px), `margin` (the
/// lower quartile of the stations' margins, `None` when no station has one), `rejects`
/// (counts by reason), and `reject`, `None` or why the run as a whole is not to be
/// trusted: "too_few_observed" or "gap_too_long". `hint` is set when no station could have
/// had an edge: what the strips read differs by less than the threshold.
#[pyclass(get_all, skip_from_py_object)]
pub struct TrackedEdge {
    pub curve: Py<PyArray2<f32>>,
    pub closed: bool,
    pub spacing: f32,
    pub points: Py<PyArray2<f32>>,
    pub tangents: Py<PyArray2<f32>>,
    pub normals: Py<PyArray2<f32>>,
    pub observed: Py<PyArray1<bool>>,
    pub edge: Py<PyArray2<f32>>,
    pub offset: Py<PyArray1<f32>>,
    pub strength: Py<PyArray1<f32>>,
    pub residual: Py<PyArray1<f32>>,
    pub weight: Py<PyArray1<f32>>,
    pub smoothed: Py<PyArray1<f32>>,
    pub margins: Py<PyArray1<f32>>,
    pub station_reject: Vec<Option<&'static str>>,
    pub n_observed: usize,
    pub support: f32,
    pub longest_gap: f32,
    pub residual_rms: f32,
    pub residual_max: f32,
    pub margin: Option<f32>,
    pub irls_iters: usize,
    pub rejects: Py<PyDict>,
    pub reject: Option<&'static str>,
    pub hint: Option<String>,
}

impl TrackedEdge {
    fn from_native(py: Python<'_>, e: NativeTrackedEdge) -> PyResult<Self> {
        let n = e.stations.len();
        let mut cols: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(2 * n));
        let mut scalars: [Vec<f32>; 6] = std::array::from_fn(|_| Vec::with_capacity(n));
        let mut observed = Vec::with_capacity(n);
        let mut station_reject = Vec::with_capacity(n);
        for s in &e.stations {
            let hit = s.hit.ok();
            let nan = [f32::NAN; 2];
            let pairs = [
                [s.point.x, s.point.y],
                [s.tangent.x, s.tangent.y],
                [s.normal.x, s.normal.y],
                hit.map_or(nan, |h| [h.edge.p.x, h.edge.p.y]),
            ];
            for (col, p) in cols.iter_mut().zip(pairs) {
                col.extend(p);
            }
            let values = [
                hit.map_or(f32::NAN, |h| h.offset),
                hit.map_or(f32::NAN, |h| h.strength),
                hit.map_or(f32::NAN, |h| h.residual),
                hit.map_or(f32::NAN, |h| h.weight),
                s.smoothed,
                s.margin.unwrap_or(f32::NAN),
            ];
            for (col, v) in scalars.iter_mut().zip(values) {
                col.push(v);
            }
            observed.push(hit.is_some());
            station_reject.push(s.hit.err().map(|r| r.as_str()));
        }
        let rejects = PyDict::new(py);
        for &(r, count) in &e.summary.rejects {
            rejects.set_item(r.as_str(), count)?;
        }
        let curve = e.curve.points().iter().flat_map(|p| [p.x, p.y]).collect();
        let [points, tangents, normals, edge] = cols;
        let [offset, strength, residual, weight, smoothed, margins] =
            scalars.map(|v| v.into_pyarray(py).unbind());
        let sum = &e.summary;
        Ok(Self {
            curve: rows(py, curve)?,
            closed: e.curve.is_closed(),
            spacing: e.spacing,
            points: rows(py, points)?,
            tangents: rows(py, tangents)?,
            normals: rows(py, normals)?,
            observed: observed.into_pyarray(py).unbind(),
            edge: rows(py, edge)?,
            offset,
            strength,
            residual,
            weight,
            smoothed,
            margins,
            station_reject,
            n_observed: sum.n_observed,
            support: sum.support,
            longest_gap: sum.longest_gap,
            residual_rms: sum.residual_rms,
            residual_max: sum.residual_max,
            margin: sum.margin,
            irls_iters: sum.irls_iters,
            rejects: rejects.unbind(),
            reject: sum.reject.map(|r| r.as_str()),
            hint: hint(sum.below_threshold),
        })
    }
}

#[pymethods]
impl TrackedEdge {
    fn __repr__(&self) -> String {
        format!(
            "TrackedEdge(stations={}, support={:.3}, longest_gap={:.1}, reject={})",
            self.station_reject.len(),
            self.support,
            self.longest_gap,
            opt(&self.reject)
        )
    }
}

/// An edge tracker's run, explained — mirrors
/// `vision_metrology::measure::diagnostics::EdgeTrace`.
///
/// `result` is what `track` returns for the same arguments. The rest has one entry per
/// station, parallel to `result`'s arrays: `windows` is `(N, 2)` of the offsets
/// `(lo, hi)` a candidate had to fall in, `strip_starts` and `strip_ends` are `(N, 2)`
/// (each strip scans from its −n end to its +n end), and `calipers` holds everything each
/// strip's caliper computed.
#[pyclass(get_all, skip_from_py_object)]
pub struct EdgeTrace {
    pub result: Py<TrackedEdge>,
    pub windows: Py<PyArray2<f32>>,
    pub strip_starts: Py<PyArray2<f32>>,
    pub strip_ends: Py<PyArray2<f32>>,
    pub calipers: Vec<Py<CaliperTrace>>,
}

impl EdgeTrace {
    fn from_native(py: Python<'_>, t: NativeEdgeTrace) -> PyResult<Self> {
        let n = t.stations.len();
        let mut cols: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(2 * n));
        let mut calipers = Vec::with_capacity(n);
        for s in t.stations {
            let pairs = [
                [s.window.0, s.window.1],
                [s.strip.start.x, s.strip.start.y],
                [s.strip.end.x, s.strip.end.y],
            ];
            for (col, p) in cols.iter_mut().zip(pairs) {
                col.extend(p);
            }
            calipers.push(Py::new(py, CaliperTrace::from_native(py, s.caliper))?);
        }
        let [windows, strip_starts, strip_ends] = cols;
        Ok(Self {
            result: Py::new(py, TrackedEdge::from_native(py, t.result)?)?,
            windows: rows(py, windows)?,
            strip_starts: rows(py, strip_starts)?,
            strip_ends: rows(py, strip_ends)?,
            calipers,
        })
    }
}

#[pymethods]
impl EdgeTrace {
    fn __repr__(&self) -> String {
        format!("EdgeTrace(stations={})", self.calipers.len())
    }
}

/// Follows one edge along a prior curve, open or closed — mirrors
/// `vision_metrology::measure::EdgeTracker`.
///
/// `EdgeTracker(config)` takes an `EdgeTrackConfig`, which has no default because the
/// polarity has none, and raises `ConfigError` for an invalid one. `track(image, prior,
/// mask=None, closed=False)` takes a `uint8`, `uint16` or `float32` image, an `(N, 2)`
/// `float32` or `float64` polyline, and optionally a `uint8` mask the image's size whose
/// zeros carry no evidence. With `closed=True` the prior's last point joins its first
/// (a last point equal to the first is dropped), the stations go once round, and the
/// refined curve is closed. It raises `ValueError` for a prior with fewer than two points
/// (three when closed), a non-finite point or no length, and for a mask of another size;
/// an edge that is not there is a `TrackedEdge` with its stations rejected. `explain`
/// takes the same arguments and raises the same way.
#[pyclass]
pub struct EdgeTracker {
    state: Shared<(NativeEdgeTracker, EdgeTrackConfig)>,
}

/// The prior as a curve, open or closed, and the mask as an image.
fn arguments(
    prior: &Bound<'_, PyAny>,
    mask: Option<MaskIn<'_>>,
    closed: bool,
) -> PyResult<(Curve, Option<Image<u8>>)> {
    let points = points_from_float_array(prior, "prior")?;
    let prior = if closed {
        Curve::closed(points)
    } else {
        Curve::open(points)
    }
    .map_err(value_error)?;
    let mask = optional_mask(mask)?;
    Ok((prior, mask))
}

#[pymethods]
impl EdgeTracker {
    #[new]
    pub fn new(config: EdgeTrackConfig) -> PyResult<Self> {
        let inner = NativeEdgeTracker::new(config.to_native()?).map_err(value_error)?;
        Ok(Self {
            state: Shared::new((inner, config)),
        })
    }

    /// The config the tracker runs with; assigning one validates it as the constructor
    /// does.
    #[getter]
    pub fn config(&self, py: Python<'_>) -> EdgeTrackConfig {
        self.state.with(py, |(_, config)| config.clone())
    }

    #[setter]
    pub fn set_config(&self, py: Python<'_>, config: EdgeTrackConfig) -> PyResult<()> {
        self.state.with(py, |(inner, current)| {
            inner.set_config(config.to_native()?).map_err(value_error)?;
            *current = config;
            Ok(())
        })
    }

    /// Track the edge on `image` along `prior`, a closed loop when `closed`.
    #[pyo3(signature = (image, prior, mask=None, closed=false))]
    pub fn track(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        prior: &Bound<'_, PyAny>,
        mask: Option<MaskIn<'_>>,
        closed: bool,
    ) -> PyResult<TrackedEdge> {
        let (prior, mask) = arguments(prior, mask, closed)?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let edge = self
            .state
            .with(
                py,
                |(tracker, _)| with_any_image!(any, view => tracker.track(view, &prior, mask)),
            )
            .map_err(value_error)?;
        TrackedEdge::from_native(py, edge)
    }

    /// Track as `track` does and keep every station's evidence — see `EdgeTrace`.
    #[pyo3(signature = (image, prior, mask=None, closed=false))]
    pub fn explain(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        prior: &Bound<'_, PyAny>,
        mask: Option<MaskIn<'_>>,
        closed: bool,
    ) -> PyResult<EdgeTrace> {
        let (prior, mask) = arguments(prior, mask, closed)?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let trace = self
            .state
            .with(py, |(tracker, _)| {
                with_any_image!(any, view => explain_edge(tracker, view, &prior, mask))
            })
            .map_err(value_error)?;
        EdgeTrace::from_native(py, trace)
    }
}
