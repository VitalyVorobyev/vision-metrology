//! Settings of the pieces of a laser profile.

use pyo3::prelude::*;
use vision_metrology::profile::PieceConfig as NativePieceConfig;

use super::FitConfig;
use crate::repr::{PyRepr, class_repr};

#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct PieceConfig {
    pub fit: FitConfig,
    pub min_points: usize,
    pub max_hole: f32,
    pub min_used: f32,
    pub correlation: Option<f64>,
}

#[pymethods]
impl PieceConfig {
    #[new]
    #[pyo3(signature = (fit=None, min_points=None, max_hole=None, min_used=None, correlation=None))]
    fn new(
        fit: Option<FitConfig>,
        min_points: Option<usize>,
        max_hole: Option<f32>,
        min_used: Option<f32>,
        correlation: Option<f64>,
    ) -> Self {
        let d = Self::default();
        Self {
            fit: fit.unwrap_or(d.fit),
            min_points: min_points.unwrap_or(d.min_points),
            max_hole: max_hole.unwrap_or(d.max_hole),
            min_used: min_used.unwrap_or(d.min_used),
            correlation,
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(PieceConfig(
    fit,
    min_points,
    max_hole,
    min_used,
    correlation
));

impl Default for PieceConfig {
    fn default() -> Self {
        let d = NativePieceConfig::default();
        Self {
            fit: FitConfig::default(),
            min_points: d.min_points,
            max_hole: d.max_hole,
            min_used: d.min_used,
            correlation: d.correlation,
        }
    }
}

impl PieceConfig {
    pub fn to_native(&self) -> PyResult<NativePieceConfig> {
        Ok(NativePieceConfig {
            fit: self.fit.to_native()?,
            min_points: self.min_points,
            max_hole: self.max_hole,
            min_used: self.min_used,
            correlation: self.correlation,
        })
    }
}
