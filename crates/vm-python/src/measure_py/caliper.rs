//! `Caliper` and `CaliperTrace`.

use crate::error::value_error;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyIterator, PyList};
use vm_primitives::Error;

use numpy::{IntoPyArray, PyArray1};
use vision_metrology::measure::diagnostics::{
    CaliperTrace as NativeCaliperTrace, explain as native_explain,
};
use vision_metrology::measure::{BelowThreshold, Caliper as NativeCaliper, RejectReason};

use super::{arc_from, radial_from, rect_from, strip_from};
use crate::config::MeasureConfig;
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::repr::opt;
use crate::shared::Shared;
use crate::types::{LevelEdge, MeasureEdge, MeasurePair};

/// A reusable caliper: place it on a rectangle, arc, radial path or strip, then
/// measure frame after frame.
///
/// Construct with `rect`, `arc`,
/// `radial` or `strip`; the matching
/// `move_to_rect`, `move_to_arc`, `move_to_radial` and `move_to_strip` reposition the
/// caliper, keeping its config and scratch buffers. Each of them raises `ConfigError` for a
/// placement and a config that no image can be measured with, such as a NaN or a negative
/// width, and leaves the caliper as it was.
#[pyclass]
pub struct Caliper {
    inner: Shared<NativeCaliper>,
}

/// The native caliper, or the `ConfigError` for a placement or a config it refuses.
fn caliper(native: Result<NativeCaliper, Error>) -> PyResult<Shared<NativeCaliper>> {
    native.map(Shared::new).map_err(value_error)
}

#[pymethods]
impl Caliper {
    /// A rectangular caliper: scans along `angle`, averages across it.
    #[staticmethod]
    #[pyo3(signature = (center, angle, half_len, half_width, config=None))]
    pub fn rect(
        center: (f32, f32),
        angle: f32,
        half_len: f32,
        half_width: f32,
        config: Option<MeasureConfig>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: caliper(NativeCaliper::rect(
                rect_from(center, angle, half_len, half_width),
                config.unwrap_or_default().to_native()?,
            ))?,
        })
    }

    /// An annular caliper: scans along a circular arc, averages radially.
    #[staticmethod]
    #[pyo3(signature = (center, radius, angle_start, angle_extent, half_width, config=None))]
    pub fn arc(
        center: (f32, f32),
        radius: f32,
        angle_start: f32,
        angle_extent: f32,
        half_width: f32,
        config: Option<MeasureConfig>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: caliper(NativeCaliper::arc(
                arc_from(center, radius, angle_start, angle_extent, half_width),
                config.unwrap_or_default().to_native()?,
            ))?,
        })
    }

    /// A radial caliper: scans outward from `center`, averaging along the
    /// arc — the geometry to measure a circular edge without bias.
    #[staticmethod]
    #[pyo3(signature = (center, radius, angle, half_len, half_width, config=None))]
    pub fn radial(
        center: (f32, f32),
        radius: f32,
        angle: f32,
        half_len: f32,
        half_width: f32,
        config: Option<MeasureConfig>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: caliper(NativeCaliper::radial(
                radial_from(center, radius, angle, half_len, half_width),
                config.unwrap_or_default().to_native()?,
            ))?,
        })
    }

    /// A strip from `start` to `end`: scans along it, averages across it.
    ///
    /// `samples` points along the strip include both endpoints; `across` lines are
    /// spread evenly over `±half_width`. Left as `None`, they follow the config's
    /// `step` along and about one line per pixel across. An edge's `t` is its
    /// distance from `start`.
    #[staticmethod]
    #[pyo3(signature = (start, end, half_width=0.0, samples=None, across=None, config=None))]
    pub fn strip(
        start: (f32, f32),
        end: (f32, f32),
        half_width: f32,
        samples: Option<usize>,
        across: Option<usize>,
        config: Option<MeasureConfig>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: caliper(NativeCaliper::strip(
                strip_from(start, end, half_width, samples, across)?,
                config.unwrap_or_default().to_native()?,
            ))?,
        })
    }

    /// Move to a new rectangle, keeping the config and buffers.
    pub fn move_to_rect(
        &self,
        py: Python<'_>,
        center: (f32, f32),
        angle: f32,
        half_len: f32,
        half_width: f32,
    ) -> PyResult<()> {
        let rect = rect_from(center, angle, half_len, half_width);
        self.inner
            .with(py, |caliper| caliper.set_rect(rect))
            .map_err(value_error)
    }

    /// Move to a new arc, keeping the config and buffers.
    pub fn move_to_arc(
        &self,
        py: Python<'_>,
        center: (f32, f32),
        radius: f32,
        angle_start: f32,
        angle_extent: f32,
        half_width: f32,
    ) -> PyResult<()> {
        let arc = arc_from(center, radius, angle_start, angle_extent, half_width);
        self.inner
            .with(py, |caliper| caliper.set_arc(arc))
            .map_err(value_error)
    }

    /// Move to a new radial placement, keeping the config and buffers.
    pub fn move_to_radial(
        &self,
        py: Python<'_>,
        center: (f32, f32),
        radius: f32,
        angle: f32,
        half_len: f32,
        half_width: f32,
    ) -> PyResult<()> {
        let radial = radial_from(center, radius, angle, half_len, half_width);
        self.inner
            .with(py, |caliper| caliper.set_radial(radial))
            .map_err(value_error)
    }

    /// Move to a new strip, keeping the config and buffers.
    #[pyo3(signature = (start, end, half_width=0.0, samples=None, across=None))]
    pub fn move_to_strip(
        &self,
        py: Python<'_>,
        start: (f32, f32),
        end: (f32, f32),
        half_width: f32,
        samples: Option<usize>,
        across: Option<usize>,
    ) -> PyResult<()> {
        let strip = strip_from(start, end, half_width, samples, across)?;
        self.inner
            .with(py, |caliper| caliper.set_strip(strip))
            .map_err(value_error)
    }

    /// Extract edges under the current placement.
    ///
    /// The result is empty when nothing was found, and its `reject` names the gate that
    /// fired.
    pub fn measure(&self, py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<CaliperEdges> {
        let any = any_image_from_numpy(py, img)?;
        let (found, hint) = self.inner.with(py, |caliper| {
            let found: Result<Vec<_>, _> = with_any_image!(any, view => {
                caliper
                    .measure(view)
                    .map(|edges| edges.iter().copied().map(MeasureEdge::from).collect())
            });
            (found, hint(caliper.below_threshold()))
        });
        let (edges, reject) = parts(found);
        Ok(CaliperEdges {
            edges,
            reject,
            hint,
        })
    }

    /// Extract opposite-polarity edge pairs — one per bar or gap crossed.
    ///
    /// The result is empty when no edge was found, and its `reject` names the gate as in
    /// `measure`. Empty with `reject` of `None` means edges of which no two form a pair.
    pub fn measure_pairs(&self, py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<CaliperPairs> {
        let any = any_image_from_numpy(py, img)?;
        let (found, hint) = self.inner.with(py, |caliper| {
            let found: Result<Vec<_>, _> = with_any_image!(any, view => {
                caliper
                    .measure_pairs(view)
                    .map(|pairs| pairs.iter().copied().map(MeasurePair::from).collect())
            });
            (found, hint(caliper.below_threshold()))
        });
        let (pairs, reject) = parts(found);
        Ok(CaliperPairs {
            pairs,
            reject,
            hint,
        })
    }

    /// The averaged 1-D profile from the last `measure` call.
    pub fn profile(&self, py: Python<'_>) -> Vec<f32> {
        self.inner.with(py, |caliper| caliper.profile().to_vec())
    }

    /// Distance between profile samples, in pixels, at the current placement: the
    /// scan's extent divided by `samples - 1`, which differs from the config's `step`
    /// whenever the extent is not a whole number of steps. It converts a `LevelEdge.x`
    /// to pixels along the scan: index `x` sits `x * spacing` from the first sample.
    pub fn spacing(&self, py: Python<'_>) -> f32 {
        self.inner.with(py, |caliper| caliper.spacing())
    }

    /// Measure and keep every intermediate — see `CaliperTrace`.
    pub fn explain(&self, py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<CaliperTrace> {
        let any = any_image_from_numpy(py, img)?;
        let trace = self.inner.with(
            py,
            |caliper| with_any_image!(any, view => native_explain(caliper, view)),
        );
        Ok(CaliperTrace::from_native(py, trace))
    }

    /// The level crossings behind the last `measure` call's edges: one for
    /// `Locate.midpoint_crossing`, one per edge for `Locate.half_contrast`, none for
    /// `Locate.gradient_peak`. `x` is in profile samples.
    pub fn levels(&self, py: Python<'_>) -> Vec<LevelEdge> {
        self.inner.with(py, |caliper| {
            caliper
                .levels()
                .iter()
                .copied()
                .map(LevelEdge::from)
                .collect()
        })
    }
}

/// The text of a diagnosis, for the `hint` of a result.
pub(super) fn hint(below: Option<BelowThreshold>) -> Option<String> {
    below.map(|b| b.to_string())
}

/// What was found, and why nothing was.
fn parts<T>(found: Result<Vec<T>, RejectReason>) -> (Vec<T>, Option<&'static str>) {
    match found {
        Ok(items) => (items, None),
        Err(reason) => (Vec::new(), Some(reason.as_str())),
    }
}

macro_rules! caliper_result {
    ($(#[$meta:meta])* $name:ident, $items:ident: $item:ty) => {
        $(#[$meta])*
        #[pyclass(get_all, frozen, sequence, skip_from_py_object)]
        #[derive(Clone)]
        pub struct $name {
            pub $items: Vec<$item>,
            pub reject: Option<&'static str>,
            pub hint: Option<String>,
        }

        #[pymethods]
        impl $name {
            fn __len__(&self) -> usize {
                self.$items.len()
            }

            fn __getitem__(&self, index: isize) -> PyResult<$item> {
                let n = self.$items.len();
                let at = if index < 0 { index + n as isize } else { index };
                let item = usize::try_from(at).ok().and_then(|i| self.$items.get(i));
                item.copied().ok_or_else(|| {
                    PyIndexError::new_err(match (self.reject, &self.hint) {
                        (Some(reason), Some(hint)) => {
                            format!("the caliper found nothing: {reason}: {hint}")
                        }
                        (Some(reason), None) => format!("the caliper found nothing: {reason}"),
                        (None, _) => format!("index {index} of {n}"),
                    })
                })
            }

            fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
                PyList::new(py, self.$items.iter().copied())?.try_iter()
            }

            /// As a list of its items: the same number of them, with the same values.
            fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                let py = other.py();
                if let Ok(other) = other.cast::<Self>() {
                    return (self.$items == other.get().$items).into_py_any(py);
                }
                let Ok(other) = other.cast::<PyList>() else {
                    return Ok(py.NotImplemented());
                };
                let same = |(a, b): (&$item, Bound<'_, PyAny>)| {
                    b.cast::<$item>().is_ok_and(|b| *a == *b.borrow())
                };
                let equal = self.$items.len() == other.len()
                    && self.$items.iter().zip(other.iter()).all(same);
                equal.into_py_any(py)
            }

            fn __repr__(&self) -> String {
                let hint = self.hint.as_ref().map(|h| format!(", hint={h:?}"));
                format!(
                    concat!(stringify!($name), "({} ", stringify!($items), ", reject={}{})"),
                    self.$items.len(),
                    opt(&self.reject),
                    hint.unwrap_or_default()
                )
            }
        }
    };
}

caliper_result!(
    /// What `Caliper.measure` found: a sequence of `MeasureEdge`s in scan order. When it is
    /// empty, `reject` names the gate that fired: `"profile_too_short"`, `"no_edge"`,
    /// `"wrong_polarity"`, `"too_oblique"`, `"off_image"`, `"incomplete_sequence"`,
    /// `"low_contrast"` or `"no_crossing"`. `hint` is set when no edge could pass the
    /// threshold in what was read, and says what to state then.
    CaliperEdges,
    edges: MeasureEdge
);
caliper_result!(
    /// What `Caliper.measure_pairs` found: a sequence of `MeasurePair`s in scan order.
    /// `reject` and `hint` are as in `CaliperEdges`, and `reject` is `None` for edges of which no two form a pair.
    CaliperPairs,
    pairs: MeasurePair
);

/// Everything one caliper measurement computed — mirrors
/// `vision_metrology::measure::diagnostics::CaliperTrace`.
///
/// `profile`, `smoothed` and `response` are `float32` arrays of `samples` entries;
/// `candidates` are the edges that passed threshold, polarity and the obliquity gate,
/// before `select`; `edges`, `reject` and `hint` are those of `measure`.
#[pyclass(get_all)]
pub struct CaliperTrace {
    /// Distance between profile samples, in pixels, as `Caliper.spacing()` reports it.
    pub spacing: f32,
    pub samples: usize,
    pub across: usize,
    pub threshold: f32,
    pub profile: Py<PyArray1<f32>>,
    pub smoothed: Py<PyArray1<f32>>,
    pub response: Py<PyArray1<f32>>,
    pub candidates: Vec<MeasureEdge>,
    pub levels: Vec<LevelEdge>,
    pub edges: Vec<MeasureEdge>,
    pub reject: Option<&'static str>,
    pub hint: Option<String>,
}

impl CaliperTrace {
    pub(super) fn from_native(py: Python<'_>, trace: NativeCaliperTrace) -> Self {
        Self {
            spacing: trace.spacing,
            samples: trace.samples,
            across: trace.across,
            threshold: trace.threshold,
            profile: trace.profile.into_pyarray(py).unbind(),
            smoothed: trace.smoothed.into_pyarray(py).unbind(),
            response: trace.response.into_pyarray(py).unbind(),
            candidates: trace
                .candidates
                .into_iter()
                .map(MeasureEdge::from)
                .collect(),
            levels: trace.levels.into_iter().map(LevelEdge::from).collect(),
            edges: trace.edges.into_iter().map(MeasureEdge::from).collect(),
            reject: trace.reject.map(|r| r.as_str()),
            hint: hint(trace.below_threshold),
        }
    }
}

#[pymethods]
impl CaliperTrace {
    fn __repr__(&self) -> String {
        format!(
            "CaliperTrace(samples={}, candidates={}, edges={}, reject={})",
            self.samples,
            self.candidates.len(),
            self.edges.len(),
            opt(&self.reject)
        )
    }
}
