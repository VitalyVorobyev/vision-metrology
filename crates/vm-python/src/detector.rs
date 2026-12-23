//! Python binding for `Edge2DDetector`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use vm_primitives::edge::Edge2DDetector;

use crate::config::EdgeConfig;
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::shared::Shared;
use crate::types::Edgel;

fn edgels_to_pylist<'py>(
    py: Python<'py>,
    edgels: &[vm_primitives::edge::Edgel],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for e in edgels {
        let obj = Py::new(
            py,
            Edgel {
                x: e.p.x,
                y: e.p.y,
                nx: e.n.x,
                ny: e.n.y,
                strength: e.strength,
            },
        )?;
        list.append(obj)?;
    }
    Ok(list)
}

/// Python-facing 2-D edge detector.
#[pyclass]
pub struct EdgeDetector {
    state: Shared<(Edge2DDetector, EdgeConfig)>,
}

#[pymethods]
impl EdgeDetector {
    /// Create a detector with an optional explicit configuration.
    #[new]
    #[pyo3(signature = (config=None))]
    pub fn new(config: Option<EdgeConfig>) -> PyResult<Self> {
        let config = config.unwrap_or_default();
        config.to_native()?;
        Ok(Self {
            state: Shared::new((Edge2DDetector::new(), config)),
        })
    }

    /// Detect edges in a 2-D `uint8`, `uint16` or `float32` numpy array.
    pub fn detect<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let any = any_image_from_numpy(py, img)?;
        let edgels = self.state.with(py, |(det, cfg)| {
            let cfg = cfg.to_native()?;
            with_any_image!(any, view => det.detect(view, &cfg))
                .map_err(|e| PyValueError::new_err(e.to_string()))
        })?;
        edgels_to_pylist(py, &edgels)
    }

    /// Return a copy of the current detector config.
    pub fn config(&self, py: Python<'_>) -> EdgeConfig {
        self.state.with(py, |(_, cfg)| cfg.clone())
    }

    /// Replace detector configuration.
    pub fn set_config(&self, py: Python<'_>, config: EdgeConfig) -> PyResult<()> {
        config.to_native()?;
        self.state.with(py, |(_, cfg)| *cfg = config);
        Ok(())
    }
}

pub(crate) fn detect_edges_impl<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    config: EdgeConfig,
) -> PyResult<Bound<'py, PyList>> {
    let det = EdgeDetector::new(Some(config))?;
    det.detect(py, img)
}
