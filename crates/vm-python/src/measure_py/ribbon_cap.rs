//! `RibbonCapper`, `RibbonCap`, `RibbonEnd`, `RibbonEnds` and `RibbonCapTrace`: a ribbon's
//! measured ends.

use crate::convert::In2;
use crate::error::{ConfigError, value_error};
use crate::repr::{boolean, opt};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use vision_metrology::measure::diagnostics::RibbonCapTrace as NativeRibbonCapTrace;
use vision_metrology::measure::{
    RibbonCap as NativeRibbonCap, RibbonCapReject, RibbonCapper as NativeRibbonCapper,
    RibbonEnd as NativeRibbonEnd, RibbonEnds as NativeRibbonEnds, RibbonPolarity,
};
use vm_primitives::{Point2f, Vec2f};

use super::ribbon::rows;
use crate::config::RibbonCapConfig;
use crate::convert::{any_image_from_numpy, image_from_numpy, with_any_image};
use crate::shared::Shared;

create_exception!(
    vision_metrology,
    RibbonCapRejected,
    PyException,
    "A ribbon's end was not measured; `args[0]` names why: \"no_walls\", \"geometry\", \
     \"unobserved\", \"weak\" or \"open\"."
);

fn xy(p: impl Into<[f32; 2]>) -> (f32, f32) {
    let [x, y] = p.into();
    (x, y)
}

/// A measured end's rim — mirrors `vision_metrology::measure::RibbonCap`.
///
/// `rim` is `(K, 2)`, one point per ray, from the wall on the `−n` side round the end to
/// the wall on the `+n` side, its first and last points the walls' own; `rim_evidence` is each point's saturated evidence in
/// `(−1, 1)`, NaN where the point was not observed (off the image, under the mask, or on
/// an edge whose peak could not be located). `center` is the middle of the chord between
/// the walls' last points and `outward` the unit direction the end faces, both `(x, y)`;
/// `half_chord` and `extent` (how far the rim reaches past the chord along `outward`) are
/// in px; `evidence` is the mean evidence over the observed points and `coverage` the
/// fraction of points observed.
#[pyclass(get_all, skip_from_py_object)]
pub struct RibbonCap {
    pub rim: Py<PyArray2<f32>>,
    pub rim_evidence: Py<PyArray1<f32>>,
    pub center: (f32, f32),
    pub outward: (f32, f32),
    pub half_chord: f32,
    pub extent: f32,
    pub evidence: f32,
    pub coverage: f32,
}

impl RibbonCap {
    pub(super) fn from_native(py: Python<'_>, c: &NativeRibbonCap) -> PyResult<Self> {
        let rim = c.rim.iter().flat_map(|p| [p.x, p.y]).collect();
        let evidence: Vec<f32> = c
            .rim_evidence
            .iter()
            .map(|e| e.unwrap_or(f32::NAN))
            .collect();
        Ok(Self {
            rim: rows(py, rim)?,
            rim_evidence: evidence.into_pyarray(py).unbind(),
            center: xy(c.center.coords),
            outward: xy(c.outward),
            half_chord: c.half_chord,
            extent: c.extent,
            evidence: c.evidence,
            coverage: c.coverage,
        })
    }
}

#[pymethods]
impl RibbonCap {
    fn __repr__(&self) -> String {
        format!(
            "RibbonCap(center=({:.3}, {:.3}), extent={:.3}, evidence={:.3}, coverage={:.3})",
            self.center.0, self.center.1, self.extent, self.evidence, self.coverage
        )
    }
}

/// The cap as `(cap, reject)`: one of them is `None`.
fn cap_parts(
    py: Python<'_>,
    cap: &Result<NativeRibbonCap, RibbonCapReject>,
) -> PyResult<(Option<Py<RibbonCap>>, Option<&'static str>)> {
    Ok(match cap {
        Ok(c) => (Some(Py::new(py, RibbonCap::from_native(py, c)?)?), None),
        Err(r) => (None, Some(r.as_str())),
    })
}

/// One end of a tracked ribbon — mirrors `vision_metrology::measure::RibbonEnd`.
///
/// `station` is the index, into the tracked ribbon's arrays, of the station whose walls the
/// rim starts from, `None` when the ribbon has no walls to start from. `cap` is the measured
/// rim, or `None` with `reject` naming why: `"no_walls"`, `"geometry"`, `"unobserved"`,
/// `"weak"` or `"open"` (the walls go on past the search, as when a prior stops short).
///
/// The ribbon's outline at this end is its walls up to `station` and the rim from there:
/// the stations beyond it stay in the tracked ribbon's arrays, noise pairs past the end
/// included, and their walls lie along the rim's first and last rays.
#[pyclass(get_all, skip_from_py_object)]
pub struct RibbonEnd {
    pub station: Option<usize>,
    pub cap: Option<Py<RibbonCap>>,
    pub reject: Option<&'static str>,
}

impl RibbonEnd {
    fn from_native(py: Python<'_>, e: &NativeRibbonEnd) -> PyResult<Self> {
        let (cap, reject) = cap_parts(py, &e.cap)?;
        Ok(Self {
            station: e.station,
            cap,
            reject,
        })
    }
}

#[pymethods]
impl RibbonEnd {
    fn __repr__(&self) -> String {
        format!(
            "RibbonEnd(station={}, measured={}, reject={})",
            opt(&self.station),
            boolean(self.cap.is_some()),
            opt(&self.reject)
        )
    }
}

/// Both ends of a tracked ribbon — mirrors `vision_metrology::measure::RibbonEnds`. `start` is
/// the end at the prior's first point, `end` the one at its last.
#[pyclass(get_all, skip_from_py_object)]
pub struct RibbonEnds {
    pub start: Py<RibbonEnd>,
    pub end: Py<RibbonEnd>,
}

impl RibbonEnds {
    pub(super) fn from_native(py: Python<'_>, e: &NativeRibbonEnds) -> PyResult<Self> {
        Ok(Self {
            start: Py::new(py, RibbonEnd::from_native(py, &e.start)?)?,
            end: Py::new(py, RibbonEnd::from_native(py, &e.end)?)?,
        })
    }
}

#[pymethods]
impl RibbonEnds {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "RibbonEnds(start={}, end={})",
            self.start.borrow(py).__repr__(),
            self.end.borrow(py).__repr__()
        )
    }
}

/// One end's measurement, explained — mirrors
/// `vision_metrology::measure::diagnostics::RibbonCapTrace`.
///
/// `station` is the end station; `center`, `outward` and `half_chord` the rays' frame.
/// `radii` holds the search radii in px; `response` is `(rays, len(radii))`, each ray's
/// edge response at each radius (ribbon to background positive), and `evidence` the same
/// shape, whether each sample counted as evidence. `cap` and `reject` are the end's result
/// as `RibbonEnd` carries it. When the walls' geometry was degenerate the frame is zero and
/// the arrays are empty.
#[pyclass(get_all, skip_from_py_object)]
pub struct RibbonCapTrace {
    pub station: usize,
    pub center: (f32, f32),
    pub outward: (f32, f32),
    pub half_chord: f32,
    pub rays: usize,
    pub radii: Py<PyArray1<f32>>,
    pub response: Py<PyArray2<f32>>,
    pub evidence: Py<PyArray2<bool>>,
    pub cap: Option<Py<RibbonCap>>,
    pub reject: Option<&'static str>,
}

impl RibbonCapTrace {
    pub(super) fn from_native(py: Python<'_>, t: NativeRibbonCapTrace) -> PyResult<Self> {
        let (cap, reject) = cap_parts(py, &t.cap)?;
        let shape = (t.rays, t.radii.len());
        let shape_error = |e: numpy::ndarray::ShapeError| PyValueError::new_err(e.to_string());
        let response = Array2::from_shape_vec(shape, t.response).map_err(shape_error)?;
        let evidence = Array2::from_shape_vec(shape, t.evidence).map_err(shape_error)?;
        Ok(Self {
            station: t.station,
            center: xy(t.center.coords),
            outward: xy(t.outward),
            half_chord: t.half_chord,
            rays: t.rays,
            radii: t.radii.into_pyarray(py).unbind(),
            response: response.into_pyarray(py).unbind(),
            evidence: evidence.into_pyarray(py).unbind(),
            cap,
            reject,
        })
    }
}

#[pymethods]
impl RibbonCapTrace {
    fn __repr__(&self) -> String {
        format!(
            "RibbonCapTrace(station={}, rays={}, reject={})",
            self.station,
            self.rays,
            opt(&self.reject)
        )
    }
}

/// Measures one end of a ribbon from its walls' last points — mirrors
/// `vision_metrology::measure::RibbonCapper`.
///
/// `RibbonCapper(config=None)` raises `ConfigError` for an invalid config.
/// `measure(image, walls, heading, polarity="light", mask=None)` takes a `uint8`,
/// `uint16` or `float32` image, `walls` as `((x, y), (x, y))` (the last wall points on the
/// `−n` and `+n` sides), `heading` as `(x, y)` (along the ribbon towards the end), the ribbon's
/// polarity, `"light"` or `"dark"`, and optionally a `uint8` mask whose zeros carry no
/// evidence. It returns a `RibbonCap`, and raises `RibbonCapRejected` when the end was not
/// measured, its `args[0]` naming why: `"geometry"`, `"unobserved"`, `"weak"` or
/// `"open"`.
#[pyclass]
pub struct RibbonCapper {
    state: Shared<(NativeRibbonCapper, RibbonCapConfig)>,
}

#[pymethods]
impl RibbonCapper {
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<RibbonCapConfig>) -> PyResult<Self> {
        let config =
            config.unwrap_or_else(|| RibbonCapConfig::new(None, None, None, None, None, None));
        let inner = NativeRibbonCapper::new(config.to_native()?).map_err(value_error)?;
        Ok(Self {
            state: Shared::new((inner, config)),
        })
    }

    /// The config the capper runs with; assigning one validates it as the constructor
    /// does.
    #[getter]
    pub fn config(&self, py: Python<'_>) -> RibbonCapConfig {
        self.state.with(py, |(_, config)| config.clone())
    }

    #[setter]
    pub fn set_config(&self, py: Python<'_>, config: RibbonCapConfig) -> PyResult<()> {
        self.state.with(py, |(inner, current)| {
            inner.set_config(config.to_native()?).map_err(value_error)?;
            *current = config;
            Ok(())
        })
    }

    /// Measure the end of the ribbon whose last wall points are `walls`, heading towards the
    /// end along `heading`.
    #[pyo3(signature = (image, walls, heading, polarity="light", mask=None))]
    pub fn measure(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        walls: ((f32, f32), (f32, f32)),
        heading: (f32, f32),
        polarity: &str,
        mask: Option<In2<'_, u8>>,
    ) -> PyResult<RibbonCap> {
        let polarity = match polarity {
            "light" => RibbonPolarity::Light,
            "dark" => RibbonPolarity::Dark,
            other => {
                return Err(ConfigError::new_err(format!(
                    "polarity must be one of 'light', 'dark', got '{other}'"
                )));
            }
        };
        let walls = [
            Point2f::new(walls.0.0, walls.0.1),
            Point2f::new(walls.1.0, walls.1.1),
        ];
        let heading = Vec2f::new(heading.0, heading.1);
        let mask = mask.map(|m| image_from_numpy(py, &m)).transpose()?;
        let mask = mask.as_ref().map(|m| m.as_view());
        let any = any_image_from_numpy(py, image)?;
        let cap = self
            .state
            .with(py, |(capper, _)| {
                with_any_image!(
                    any, view => capper.measure(view, mask.as_ref(), walls, heading, polarity)
                )
            })
            .map_err(|r| RibbonCapRejected::new_err(r.as_str()))?;
        RibbonCap::from_native(py, &cap)
    }
}
