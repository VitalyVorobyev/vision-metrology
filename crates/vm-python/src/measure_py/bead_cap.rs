//! `BeadCapper`, `BeadCap`, `BeadEnd`, `BeadEnds` and `BeadCapTrace`: a bead's measured ends.

use crate::convert::In2;
use crate::error::{ConfigError, value_error};
use crate::repr::{boolean, opt};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use vision_metrology::measure::diagnostics::BeadCapTrace as NativeBeadCapTrace;
use vision_metrology::measure::{
    BeadCap as NativeBeadCap, BeadCapReject, BeadCapper as NativeBeadCapper,
    BeadEnd as NativeBeadEnd, BeadEnds as NativeBeadEnds, BeadPolarity,
};
use vm_primitives::{Point2f, Vec2f};

use super::bead::rows;
use crate::config::BeadCapConfig;
use crate::convert::{any_image_from_numpy, image_from_numpy, with_any_image};
use crate::shared::Shared;

create_exception!(
    vision_metrology,
    BeadCapRejected,
    PyException,
    "A bead's end was not measured; `args[0]` names why: \"no_walls\", \"geometry\", \
     \"unobserved\", \"weak\" or \"open\"."
);

fn xy(p: impl Into<[f32; 2]>) -> (f32, f32) {
    let [x, y] = p.into();
    (x, y)
}

/// A measured end's rim — mirrors `vision_metrology::measure::BeadCap`.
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
pub struct BeadCap {
    pub rim: Py<PyArray2<f32>>,
    pub rim_evidence: Py<PyArray1<f32>>,
    pub center: (f32, f32),
    pub outward: (f32, f32),
    pub half_chord: f32,
    pub extent: f32,
    pub evidence: f32,
    pub coverage: f32,
}

impl BeadCap {
    pub(super) fn from_native(py: Python<'_>, c: &NativeBeadCap) -> PyResult<Self> {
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
impl BeadCap {
    fn __repr__(&self) -> String {
        format!(
            "BeadCap(center=({:.3}, {:.3}), extent={:.3}, evidence={:.3}, coverage={:.3})",
            self.center.0, self.center.1, self.extent, self.evidence, self.coverage
        )
    }
}

/// The cap as `(cap, reject)`: one of them is `None`.
fn cap_parts(
    py: Python<'_>,
    cap: &Result<NativeBeadCap, BeadCapReject>,
) -> PyResult<(Option<Py<BeadCap>>, Option<&'static str>)> {
    Ok(match cap {
        Ok(c) => (Some(Py::new(py, BeadCap::from_native(py, c)?)?), None),
        Err(r) => (None, Some(r.as_str())),
    })
}

/// One end of a tracked bead — mirrors `vision_metrology::measure::BeadEnd`.
///
/// `station` is the index, into the tracked bead's arrays, of the station whose walls the
/// rim starts from, `None` when the bead has no walls to start from. `cap` is the measured
/// rim, or `None` with `reject` naming why: `"no_walls"`, `"geometry"`, `"unobserved"`,
/// `"weak"` or `"open"` (the walls go on past the search, as when a prior stops short).
///
/// The bead's outline at this end is its walls up to `station` and the rim from there:
/// the stations beyond it stay in the tracked bead's arrays, noise pairs past the end
/// included, and their walls lie along the rim's first and last rays.
#[pyclass(get_all, skip_from_py_object)]
pub struct BeadEnd {
    pub station: Option<usize>,
    pub cap: Option<Py<BeadCap>>,
    pub reject: Option<&'static str>,
}

impl BeadEnd {
    fn from_native(py: Python<'_>, e: &NativeBeadEnd) -> PyResult<Self> {
        let (cap, reject) = cap_parts(py, &e.cap)?;
        Ok(Self {
            station: e.station,
            cap,
            reject,
        })
    }
}

#[pymethods]
impl BeadEnd {
    fn __repr__(&self) -> String {
        format!(
            "BeadEnd(station={}, measured={}, reject={})",
            opt(&self.station),
            boolean(self.cap.is_some()),
            opt(&self.reject)
        )
    }
}

/// Both ends of a tracked bead — mirrors `vision_metrology::measure::BeadEnds`. `start` is
/// the end at the prior's first point, `end` the one at its last.
#[pyclass(get_all, skip_from_py_object)]
pub struct BeadEnds {
    pub start: Py<BeadEnd>,
    pub end: Py<BeadEnd>,
}

impl BeadEnds {
    pub(super) fn from_native(py: Python<'_>, e: &NativeBeadEnds) -> PyResult<Self> {
        Ok(Self {
            start: Py::new(py, BeadEnd::from_native(py, &e.start)?)?,
            end: Py::new(py, BeadEnd::from_native(py, &e.end)?)?,
        })
    }
}

#[pymethods]
impl BeadEnds {
    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "BeadEnds(start={}, end={})",
            self.start.borrow(py).__repr__(),
            self.end.borrow(py).__repr__()
        )
    }
}

/// One end's measurement, explained — mirrors
/// `vision_metrology::measure::diagnostics::BeadCapTrace`.
///
/// `station` is the end station; `center`, `outward` and `half_chord` the rays' frame.
/// `radii` holds the search radii in px; `response` is `(rays, len(radii))`, each ray's
/// edge response at each radius (bead to background positive), and `evidence` the same
/// shape, whether each sample counted as evidence. `cap` and `reject` are the end's result
/// as `BeadEnd` carries it. When the walls' geometry was degenerate the frame is zero and
/// the arrays are empty.
#[pyclass(get_all, skip_from_py_object)]
pub struct BeadCapTrace {
    pub station: usize,
    pub center: (f32, f32),
    pub outward: (f32, f32),
    pub half_chord: f32,
    pub rays: usize,
    pub radii: Py<PyArray1<f32>>,
    pub response: Py<PyArray2<f32>>,
    pub evidence: Py<PyArray2<bool>>,
    pub cap: Option<Py<BeadCap>>,
    pub reject: Option<&'static str>,
}

impl BeadCapTrace {
    pub(super) fn from_native(py: Python<'_>, t: NativeBeadCapTrace) -> PyResult<Self> {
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
impl BeadCapTrace {
    fn __repr__(&self) -> String {
        format!(
            "BeadCapTrace(station={}, rays={}, reject={})",
            self.station,
            self.rays,
            opt(&self.reject)
        )
    }
}

/// Measures one end of a bead from its walls' last points — mirrors
/// `vision_metrology::measure::BeadCapper`.
///
/// `BeadCapper(config=None)` raises `ConfigError` for an invalid config.
/// `measure(image, walls, heading, polarity="light", mask=None)` takes a `uint8`,
/// `uint16` or `float32` image, `walls` as `((x, y), (x, y))` (the last wall points on the
/// `−n` and `+n` sides), `heading` as `(x, y)` (along the bead towards the end), the bead's
/// polarity, `"light"` or `"dark"`, and optionally a `uint8` mask whose zeros carry no
/// evidence. It returns a `BeadCap`, and raises `BeadCapRejected` when the end was not
/// measured, its `args[0]` naming why: `"geometry"`, `"unobserved"`, `"weak"` or
/// `"open"`.
#[pyclass]
pub struct BeadCapper {
    state: Shared<(NativeBeadCapper, BeadCapConfig)>,
}

#[pymethods]
impl BeadCapper {
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<BeadCapConfig>) -> PyResult<Self> {
        let config =
            config.unwrap_or_else(|| BeadCapConfig::new(None, None, None, None, None, None));
        let inner = NativeBeadCapper::new(config.to_native()?).map_err(value_error)?;
        Ok(Self {
            state: Shared::new((inner, config)),
        })
    }

    /// The config the capper runs with; assigning one validates it as the constructor
    /// does.
    #[getter]
    pub fn config(&self, py: Python<'_>) -> BeadCapConfig {
        self.state.with(py, |(_, config)| config.clone())
    }

    #[setter]
    pub fn set_config(&self, py: Python<'_>, config: BeadCapConfig) -> PyResult<()> {
        self.state.with(py, |(inner, current)| {
            inner.set_config(config.to_native()?).map_err(value_error)?;
            *current = config;
            Ok(())
        })
    }

    /// Measure the end of the bead whose last wall points are `walls`, heading towards the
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
    ) -> PyResult<BeadCap> {
        let polarity = match polarity {
            "light" => BeadPolarity::Light,
            "dark" => BeadPolarity::Dark,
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
            .map_err(|r| BeadCapRejected::new_err(r.as_str()))?;
        BeadCap::from_native(py, &cap)
    }
}
