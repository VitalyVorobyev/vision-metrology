//! Python bindings for `LsdDetector` and the `fit` module.

use crate::convert::Coords;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use vision_metrology::fit::{Fit, FitConfig as NativeFitConfig, fit_circle, fit_ellipse, fit_line};
use vision_metrology::lsd::LsdDetector as NativeLsdDetector;
use vm_primitives::{Error, Point2f};

use crate::config::{FitConfig, LsdConfig};
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::shared::Shared;
use crate::types::{Circle, Ellipse, Line, LineSegment};

fn segments_to_pylist<'py>(
    py: Python<'py>,
    segs: &[vision_metrology::lsd::LineSegment2f],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for s in segs {
        let dx = s.p2.x - s.p1.x;
        let dy = s.p2.y - s.p1.y;
        let length = (dx * dx + dy * dy).sqrt();
        let obj = Py::new(
            py,
            LineSegment {
                x1: s.p1.x,
                y1: s.p1.y,
                x2: s.p2.x,
                y2: s.p2.y,
                width: s.width,
                nfa: s.nfa,
                angle: s.angle,
                length,
            },
        )?;
        list.append(obj)?;
    }
    Ok(list)
}

/// Python-facing Line Segment Detector.
#[pyclass]
pub struct LsdDetector {
    state: Shared<(NativeLsdDetector, LsdConfig)>,
}

#[pymethods]
impl LsdDetector {
    /// Create a new LSD detector with optional explicit config.
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<LsdConfig>) -> Self {
        Self {
            state: Shared::new((NativeLsdDetector::new(), config.unwrap_or_default())),
        }
    }

    /// Detect line segments in a 2-D `uint8`, `uint16` or `float32` numpy array. The list is
    /// empty when there are none; a config that means nothing raises `ValueError`.
    pub fn detect<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let any = any_image_from_numpy(py, img)?;
        let segs = self.state.with(py, |(det, cfg)| {
            let cfg = cfg.to_native()?;
            with_any_image!(any, view => det.detect(view, &cfg)).map_err(value_error)
        })?;
        segments_to_pylist(py, &segs)
    }

    /// Return a copy of the current detector config.
    pub fn config(&self, py: Python<'_>) -> LsdConfig {
        self.state.with(py, |(_, cfg)| cfg.clone())
    }

    /// Replace detector configuration.
    pub fn set_config(&self, py: Python<'_>, config: LsdConfig) {
        self.state.with(py, |(_, cfg)| *cfg = config);
    }
}

/// Python-facing primitive fitter.
///
/// Stateless — the Rust fitters own no scratch — but kept as a class so a
/// config can be set once and reused, matching the other bindings.
#[pyclass]
pub struct Fitter {
    cfg: Shared<FitConfig>,
}

#[pymethods]
impl Fitter {
    /// Create a fitter with an optional explicit config.
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<FitConfig>) -> Self {
        Self {
            cfg: Shared::new(config.unwrap_or_default()),
        }
    }

    /// Fit an ellipse to an `(N, 2)` float array. Raises `ValueError` when the points do not
    /// determine one: too few, or on a line.
    pub fn fit_ellipse(&self, py: Python<'_>, pts: Coords<'_>) -> PyResult<Ellipse> {
        let f = self.fit(py, pts, fit_ellipse)?;
        Ok(Ellipse {
            cx: f.model.center.x,
            cy: f.model.center.y,
            a: f.model.semi_major(),
            b: f.model.semi_minor(),
            angle: f.model.angle,
            rms: f.rms,
            max_dev: f.max_dev,
            n_used: f.n_used,
            status: f.status.as_str(),
        })
    }

    /// Fit a circle to an `(N, 2)` float array. Raises `ValueError` when the points do not
    /// determine one: too few, or on a line.
    pub fn fit_circle(&self, py: Python<'_>, pts: Coords<'_>) -> PyResult<Circle> {
        let f = self.fit(py, pts, fit_circle)?;
        Ok(Circle {
            cx: f.model.center.x,
            cy: f.model.center.y,
            r: f.model.radius,
            rms: f.rms,
            max_dev: f.max_dev,
            n_used: f.n_used,
            status: Some(f.status.as_str()),
        })
    }

    /// Fit a line to an `(N, 2)` float array by total least squares. Raises `ValueError` when
    /// the points do not determine one: fewer than two, or all in one place.
    pub fn fit_line(&self, py: Python<'_>, pts: Coords<'_>) -> PyResult<Line> {
        let f = self.fit(py, pts, fit_line)?;
        Ok(Line {
            px: f.model.p.x,
            py: f.model.p.y,
            dx: f.model.dir.x,
            dy: f.model.dir.y,
            rms: f.rms,
            max_dev: f.max_dev,
            n_used: f.n_used,
            status: Some(f.status.as_str()),
        })
    }

    /// Return a copy of the current config.
    pub fn config(&self, py: Python<'_>) -> FitConfig {
        self.cfg.with(py, |cfg| cfg.clone())
    }

    /// Replace the config.
    pub fn set_config(&self, py: Python<'_>, config: FitConfig) {
        self.cfg.with(py, |cfg| *cfg = config);
    }
}

impl Fitter {
    fn fit<M: Send>(
        &self,
        py: Python<'_>,
        pts: Coords<'_>,
        run: fn(&[Point2f], &NativeFitConfig) -> Result<Fit<M>, Error>,
    ) -> PyResult<Fit<M>> {
        let points = pts.points("pts")?;
        let cfg = self.config(py).to_native()?;
        py.detach(|| run(&points, &cfg)).map_err(value_error)
    }
}

fn value_error(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(crate) fn detect_line_segments_impl<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    config: LsdConfig,
) -> PyResult<Bound<'py, PyList>> {
    let det = LsdDetector::new(Some(config));
    det.detect(py, img)
}
