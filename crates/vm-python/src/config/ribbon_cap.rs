//! Python-visible [`RibbonCapConfig`](vision_metrology::measure::RibbonCapConfig) mirror: how a
//! ribbon's end is measured. `RibbonConfig.ends` holds one, or `None` to leave the ends
//! unmeasured; `RibbonCapper(config)` measures one end on its own.

use super::Contrast;
use crate::error::ConfigError;
use crate::repr::{PyRepr, class_repr};
use pyo3::prelude::*;
use vision_metrology::measure::{
    RibbonCapConfig as NativeRibbonCapConfig, RibbonCapTuning as NativeRibbonCapTuning,
};

/// The search grid and the rim's smoothness — mirrors
/// `vision_metrology::measure::RibbonCapTuning`.
///
/// `rays` is the number of rays over the half turn, at least 3; `step_px` the radial
/// step in px; `stiffness` the dimensionless cost of bending the rim; `max_slope` the
/// steepest radius change, in px per px of arc.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct RibbonCapTuning {
    pub rays: i64,
    pub step_px: f32,
    pub stiffness: f32,
    pub max_slope: f32,
}

#[pymethods]
impl RibbonCapTuning {
    #[new]
    #[pyo3(signature = (rays=None, step_px=None, stiffness=None, max_slope=None))]
    pub fn new(
        rays: Option<i64>,
        step_px: Option<f32>,
        stiffness: Option<f32>,
        max_slope: Option<f32>,
    ) -> Self {
        let d = Self::from_native(&NativeRibbonCapTuning::default());
        Self {
            rays: rays.unwrap_or(d.rays),
            step_px: step_px.unwrap_or(d.step_px),
            stiffness: stiffness.unwrap_or(d.stiffness),
            max_slope: max_slope.unwrap_or(d.max_slope),
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(RibbonCapTuning(rays, step_px, stiffness, max_slope));

impl RibbonCapTuning {
    fn from_native(n: &NativeRibbonCapTuning) -> Self {
        Self {
            rays: n.rays as i64,
            step_px: n.step_px,
            stiffness: n.stiffness,
            max_slope: n.max_slope,
        }
    }

    fn to_native(&self) -> PyResult<NativeRibbonCapTuning> {
        let rays = usize::try_from(self.rays).map_err(|_| {
            ConfigError::new_err(format!("rays must be at least 3, got {}", self.rays))
        })?;
        Ok(NativeRibbonCapTuning {
            rays,
            step_px: self.step_px,
            stiffness: self.stiffness,
            max_slope: self.max_slope,
        })
    }
}

/// How a ribbon's end is measured — mirrors `vision_metrology::measure::RibbonCapConfig`.
///
/// The rim is searched over rays from the middle of the chord between the walls' last
/// points, out to `reach` half chords, for the outward edge from ribbon to background.
/// `sigma` is the derivative's scale in px; `saturation` the edge response, in pixel values
/// per px, at which evidence reaches half its full weight; `min_evidence` in `[0, 1)` and
/// `min_coverage` in `(0, 1]` decide when the rim is measured. `tuning` is a copy: change
/// it by assigning a whole new value.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct RibbonCapConfig {
    pub sigma: f32,
    pub saturation: Contrast,
    pub reach: f32,
    pub min_evidence: f32,
    pub min_coverage: f32,
    pub tuning: RibbonCapTuning,
}

#[pymethods]
impl RibbonCapConfig {
    #[new]
    #[pyo3(signature = (
        sigma=None, saturation=None, reach=None, min_evidence=None, min_coverage=None,
        tuning=None
    ))]
    pub fn new(
        sigma: Option<f32>,
        saturation: Option<Contrast>,
        reach: Option<f32>,
        min_evidence: Option<f32>,
        min_coverage: Option<f32>,
        tuning: Option<RibbonCapTuning>,
    ) -> Self {
        let d = Self::from_native(&NativeRibbonCapConfig::default());
        Self {
            sigma: sigma.unwrap_or(d.sigma),
            saturation: saturation.unwrap_or(d.saturation.into()),
            reach: reach.unwrap_or(d.reach),
            min_evidence: min_evidence.unwrap_or(d.min_evidence),
            min_coverage: min_coverage.unwrap_or(d.min_coverage),
            tuning: tuning.unwrap_or(d.tuning),
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(RibbonCapConfig(
    sigma,
    saturation,
    reach,
    min_evidence,
    min_coverage,
    tuning
));

impl RibbonCapConfig {
    pub(crate) fn from_native(n: &NativeRibbonCapConfig) -> Self {
        Self {
            sigma: n.sigma,
            saturation: n.saturation.into(),
            reach: n.reach,
            min_evidence: n.min_evidence,
            min_coverage: n.min_coverage,
            tuning: RibbonCapTuning::from_native(&n.tuning),
        }
    }

    /// The native config; the numeric ranges are checked by the native capper or tracker.
    pub fn to_native(&self) -> PyResult<NativeRibbonCapConfig> {
        Ok(NativeRibbonCapConfig {
            sigma: self.sigma,
            saturation: self.saturation.into(),
            reach: self.reach,
            min_evidence: self.min_evidence,
            min_coverage: self.min_coverage,
            tuning: self.tuning.to_native()?,
        })
    }
}
