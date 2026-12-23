//! Python-visible [`BeadCapConfig`](vision_metrology::measure::BeadCapConfig) mirror: how a
//! bead's end is measured. `BeadConfig.ends` holds one, or `None` to leave the ends
//! unmeasured; `BeadCapper(config)` measures one end on its own.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::measure::{
    BeadCapConfig as NativeBeadCapConfig, BeadCapTuning as NativeBeadCapTuning,
};

/// The search grid and the rim's smoothness — mirrors
/// `vision_metrology::measure::BeadCapTuning`.
///
/// `rays` is the number of rays over the half turn, at least 3; `step_px` the radial
/// step in px; `stiffness` the dimensionless cost of bending the rim; `max_slope` the
/// steepest radius change, in px per px of arc.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct BeadCapTuning {
    pub rays: i64,
    pub step_px: f32,
    pub stiffness: f32,
    pub max_slope: f32,
}

#[pymethods]
impl BeadCapTuning {
    #[new]
    #[pyo3(signature = (rays=None, step_px=None, stiffness=None, max_slope=None))]
    pub fn new(
        rays: Option<i64>,
        step_px: Option<f32>,
        stiffness: Option<f32>,
        max_slope: Option<f32>,
    ) -> Self {
        let d = Self::from_native(&NativeBeadCapTuning::default());
        Self {
            rays: rays.unwrap_or(d.rays),
            step_px: step_px.unwrap_or(d.step_px),
            stiffness: stiffness.unwrap_or(d.stiffness),
            max_slope: max_slope.unwrap_or(d.max_slope),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "BeadCapTuning(rays={}, step_px={}, stiffness={}, max_slope={})",
            self.rays, self.step_px, self.stiffness, self.max_slope
        )
    }
}

impl BeadCapTuning {
    fn from_native(n: &NativeBeadCapTuning) -> Self {
        Self {
            rays: n.rays as i64,
            step_px: n.step_px,
            stiffness: n.stiffness,
            max_slope: n.max_slope,
        }
    }

    fn to_native(&self) -> PyResult<NativeBeadCapTuning> {
        let rays = usize::try_from(self.rays).map_err(|_| {
            PyValueError::new_err(format!("rays must be at least 3, got {}", self.rays))
        })?;
        Ok(NativeBeadCapTuning {
            rays,
            step_px: self.step_px,
            stiffness: self.stiffness,
            max_slope: self.max_slope,
        })
    }
}

/// How a bead's end is measured — mirrors `vision_metrology::measure::BeadCapConfig`.
///
/// The rim is searched over rays from the middle of the chord between the walls' last
/// points, out to `reach` half chords, for the outward edge from bead to background.
/// `sigma` is the derivative's scale in px; `saturation` the edge response, in input units
/// per px, at which evidence reaches half its full weight; `min_evidence` in `[0, 1)` and
/// `min_coverage` in `(0, 1]` decide when the rim is measured. `tuning` is a copy: change
/// it by assigning a whole new value.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct BeadCapConfig {
    pub sigma: f32,
    pub saturation: f32,
    pub reach: f32,
    pub min_evidence: f32,
    pub min_coverage: f32,
    pub tuning: BeadCapTuning,
}

#[pymethods]
impl BeadCapConfig {
    #[new]
    #[pyo3(signature = (
        sigma=None, saturation=None, reach=None, min_evidence=None, min_coverage=None,
        tuning=None
    ))]
    pub fn new(
        sigma: Option<f32>,
        saturation: Option<f32>,
        reach: Option<f32>,
        min_evidence: Option<f32>,
        min_coverage: Option<f32>,
        tuning: Option<BeadCapTuning>,
    ) -> Self {
        let d = Self::from_native(&NativeBeadCapConfig::default());
        Self {
            sigma: sigma.unwrap_or(d.sigma),
            saturation: saturation.unwrap_or(d.saturation),
            reach: reach.unwrap_or(d.reach),
            min_evidence: min_evidence.unwrap_or(d.min_evidence),
            min_coverage: min_coverage.unwrap_or(d.min_coverage),
            tuning: tuning.unwrap_or(d.tuning),
        }
    }

    pub(crate) fn __repr__(&self) -> String {
        format!(
            "BeadCapConfig(sigma={}, saturation={}, reach={}, min_evidence={}, \
             min_coverage={}, rays={})",
            self.sigma,
            self.saturation,
            self.reach,
            self.min_evidence,
            self.min_coverage,
            self.tuning.rays
        )
    }
}

impl BeadCapConfig {
    pub(crate) fn from_native(n: &NativeBeadCapConfig) -> Self {
        Self {
            sigma: n.sigma,
            saturation: n.saturation,
            reach: n.reach,
            min_evidence: n.min_evidence,
            min_coverage: n.min_coverage,
            tuning: BeadCapTuning::from_native(&n.tuning),
        }
    }

    /// The native config; the numeric ranges are checked by the native capper or tracker.
    pub fn to_native(&self) -> PyResult<NativeBeadCapConfig> {
        Ok(NativeBeadCapConfig {
            sigma: self.sigma,
            saturation: self.saturation,
            reach: self.reach,
            min_evidence: self.min_evidence,
            min_coverage: self.min_coverage,
            tuning: self.tuning.to_native()?,
        })
    }
}
