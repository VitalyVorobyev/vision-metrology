//! Python-visible [`EdgeTrackConfig`](vision_metrology::measure::EdgeTrackConfig) mirror:
//! the config, its caliper, expectation, coupling and tuning.
//!
//! The string fields are checked when the config is used (`EdgeTracker(config)` or
//! assigning `EdgeTracker.config`), which raises `ValueError` naming the allowed values;
//! so do the numeric ranges the native tracker validates.

use std::num::NonZeroUsize;

use crate::repr::opt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::fit::RobustLoss as NativeRobustLoss;
use vision_metrology::measure::{
    EdgeCaliper as NativeEdgeCaliper, EdgeCoupling as NativeEdgeCoupling,
    EdgeExpectation as NativeEdgeExpectation, EdgeSelection as NativeEdgeSelection,
    EdgeTrackConfig as NativeEdgeTrackConfig, EdgeTrackTuning as NativeEdgeTrackTuning,
    PolaritySelect as NativePolaritySelect,
};

use super::measure::{DERIVATIVES, OFF_IMAGES, Profile, profile_names};
use super::{BORDER_MODES, check_name, not_one_of};

const POLARITIES: &[&str] = &["any", "rising", "falling"];
const SELECTIONS: &[&str] = &["coupled", "independent"];
const LOSSES: &[&str] = &["none", "huber", "tukey"];

/// The strip caliper an `EdgeTracker` measures each station with — mirrors
/// `vision_metrology::measure::EdgeCaliper`.
///
/// `half_width` is the strip's half-width along the curve, px; `threshold` the minimum
/// `|derivative response|` for an edge, in input units per px of scan at any `step`; `max_obliquity_deg` the
/// largest angle between the strip and the gradient at an edge. `sigma` and `step` are
/// px; `border_mode` is "clamp", "reflect101" or "constant"; `derivative` is "derivative_of_gaussian",
/// "smooth_then_central" or "continuous" (the default); `off_image` is "fill" or "reject".
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct EdgeCaliper {
    pub half_width: f32,
    pub threshold: f32,
    pub max_obliquity_deg: f32,
    pub sigma: f32,
    pub step: f32,
    pub border_mode: String,
    pub border_constant: f32,
    pub derivative: String,
    pub kernel_radius_px: f32,
    pub off_image: String,
}

#[pymethods]
impl EdgeCaliper {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        half_width=None, threshold=None, max_obliquity_deg=None, sigma=None, step=None,
        border_mode=None, border_constant=None, derivative=None, kernel_radius_px=None,
        off_image=None
    ))]
    pub fn new(
        half_width: Option<f32>,
        threshold: Option<f32>,
        max_obliquity_deg: Option<f32>,
        sigma: Option<f32>,
        step: Option<f32>,
        border_mode: Option<String>,
        border_constant: Option<f32>,
        derivative: Option<String>,
        kernel_radius_px: Option<f32>,
        off_image: Option<String>,
    ) -> PyResult<Self> {
        for (name, value, allowed) in [
            ("border_mode", border_mode.as_deref(), BORDER_MODES),
            ("derivative", derivative.as_deref(), DERIVATIVES),
            ("off_image", off_image.as_deref(), OFF_IMAGES),
        ] {
            if let Some(v) = value {
                check_name(name, v, allowed)?;
            }
        }
        let d = Self::from_native(&NativeEdgeCaliper::default());
        Ok(Self {
            half_width: half_width.unwrap_or(d.half_width),
            threshold: threshold.unwrap_or(d.threshold),
            max_obliquity_deg: max_obliquity_deg.unwrap_or(d.max_obliquity_deg),
            sigma: sigma.unwrap_or(d.sigma),
            step: step.unwrap_or(d.step),
            border_mode: border_mode.unwrap_or(d.border_mode),
            border_constant: border_constant.unwrap_or(d.border_constant),
            derivative: derivative.unwrap_or(d.derivative),
            kernel_radius_px: kernel_radius_px.unwrap_or(d.kernel_radius_px),
            off_image: off_image.unwrap_or(d.off_image),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "EdgeCaliper(half_width={}, threshold={}, sigma={}, step={}, derivative='{}')",
            self.half_width, self.threshold, self.sigma, self.step, self.derivative
        )
    }
}

impl EdgeCaliper {
    fn from_native(c: &NativeEdgeCaliper) -> Self {
        let (border_mode, border_constant, derivative, kernel_radius_px, off_image) =
            profile_names(&c.profile);
        Self {
            half_width: c.half_width,
            threshold: c.threshold,
            max_obliquity_deg: c.max_obliquity_deg,
            sigma: c.profile.sigma,
            step: c.profile.step,
            border_mode: border_mode.into(),
            border_constant,
            derivative: derivative.into(),
            kernel_radius_px,
            off_image: off_image.into(),
        }
    }

    fn to_native(&self) -> PyResult<NativeEdgeCaliper> {
        Ok(NativeEdgeCaliper {
            half_width: self.half_width,
            threshold: self.threshold,
            max_obliquity_deg: self.max_obliquity_deg,
            profile: Profile {
                sigma: self.sigma,
                step: self.step,
                border_mode: &self.border_mode,
                border_constant: self.border_constant,
                derivative: &self.derivative,
                kernel_radius_px: self.kernel_radius_px,
                off_image: &self.off_image,
            }
            .to_native()?,
        })
    }
}

/// Where along the normal the edge is expected — mirrors
/// `vision_metrology::measure::EdgeExpectation`.
///
/// `offset` is the expected offset from the prior along `+n`, px; `width` the scoring
/// width, px: the distance at which a candidate has lost about 40% of `weight`; `weight`
/// is the largest penalty, in units of a saturated edge's score.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct EdgeExpectation {
    pub offset: f32,
    pub width: f32,
    pub weight: f32,
}

#[pymethods]
impl EdgeExpectation {
    #[new]
    #[pyo3(signature = (offset=None, width=None, weight=None))]
    pub fn new(offset: Option<f32>, width: Option<f32>, weight: Option<f32>) -> Self {
        let d = NativeEdgeExpectation::default();
        Self {
            offset: offset.unwrap_or(d.offset),
            width: width.unwrap_or(d.width),
            weight: weight.unwrap_or(d.weight),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "EdgeExpectation(offset={}, width={}, weight={})",
            self.offset, self.width, self.weight
        )
    }
}

/// The costs of an `EdgeTracker`'s coupled selection — mirrors
/// `vision_metrology::measure::EdgeCoupling`.
///
/// `absent_level` is a derivative response in input units per px: an edge weaker than it
/// loses to absence. `stiffness` and `switch_cost` are dimensionless; `max_slope` is px
/// of offset per px of curve; `bin_px` is the offset grid, px.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct EdgeCoupling {
    pub absent_level: f32,
    pub stiffness: f32,
    pub max_slope: f32,
    pub switch_cost: f32,
    pub bin_px: f32,
}

#[pymethods]
impl EdgeCoupling {
    #[new]
    #[pyo3(signature = (
        absent_level=None, stiffness=None, max_slope=None, switch_cost=None, bin_px=None
    ))]
    pub fn new(
        absent_level: Option<f32>,
        stiffness: Option<f32>,
        max_slope: Option<f32>,
        switch_cost: Option<f32>,
        bin_px: Option<f32>,
    ) -> Self {
        let d = NativeEdgeCoupling::default();
        Self {
            absent_level: absent_level.unwrap_or(d.absent_level),
            stiffness: stiffness.unwrap_or(d.stiffness),
            max_slope: max_slope.unwrap_or(d.max_slope),
            switch_cost: switch_cost.unwrap_or(d.switch_cost),
            bin_px: bin_px.unwrap_or(d.bin_px),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "EdgeCoupling(absent_level={}, stiffness={}, max_slope={}, switch_cost={}, \
             bin_px={})",
            self.absent_level, self.stiffness, self.max_slope, self.switch_cost, self.bin_px
        )
    }
}

/// How an `EdgeTracker` smooths and when it rejects a run — mirrors
/// `vision_metrology::measure::EdgeTrackTuning`.
///
/// `tension_px` and `bending_px` are the smoothing lengths, px; `loss` is "none", "huber"
/// or "tukey" with `loss_scale` in px; `tangent_window_px` is the half-window of the
/// station tangents; `min_support` the least fraction of stations that must observe the
/// edge; `max_gap` the longest unobserved run allowed, px, or `None` for no limit;
/// `margin_tol_px` how far apart two answers must be to count as different.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct EdgeTrackTuning {
    pub tension_px: f32,
    pub bending_px: f32,
    pub loss: String,
    pub loss_scale: f32,
    pub irls_iters: i64,
    pub tangent_window_px: f32,
    pub min_support: f32,
    pub max_gap: Option<f32>,
    pub margin_tol_px: f32,
}

#[pymethods]
impl EdgeTrackTuning {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        tension_px=None, bending_px=None, loss=None, loss_scale=None, irls_iters=None,
        tangent_window_px=None, min_support=None, max_gap=None, margin_tol_px=None
    ))]
    pub fn new(
        tension_px: Option<f32>,
        bending_px: Option<f32>,
        loss: Option<String>,
        loss_scale: Option<f32>,
        irls_iters: Option<i64>,
        tangent_window_px: Option<f32>,
        min_support: Option<f32>,
        max_gap: Option<f32>,
        margin_tol_px: Option<f32>,
    ) -> PyResult<Self> {
        if let Some(l) = loss.as_deref() {
            check_name("loss", l, LOSSES)?;
        }
        let d = Self::from_native(&NativeEdgeTrackTuning::default());
        Ok(Self {
            tension_px: tension_px.unwrap_or(d.tension_px),
            bending_px: bending_px.unwrap_or(d.bending_px),
            loss: loss.unwrap_or(d.loss),
            loss_scale: loss_scale.unwrap_or(d.loss_scale),
            irls_iters: irls_iters.unwrap_or(d.irls_iters),
            tangent_window_px: tangent_window_px.unwrap_or(d.tangent_window_px),
            min_support: min_support.unwrap_or(d.min_support),
            max_gap,
            margin_tol_px: margin_tol_px.unwrap_or(d.margin_tol_px),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "EdgeTrackTuning(tension_px={}, bending_px={}, loss='{}', loss_scale={}, \
             min_support={}, max_gap={})",
            self.tension_px,
            self.bending_px,
            self.loss,
            self.loss_scale,
            self.min_support,
            opt(&self.max_gap)
        )
    }
}

impl EdgeTrackTuning {
    fn from_native(n: &NativeEdgeTrackTuning) -> Self {
        let (loss, loss_scale) = match n.loss {
            NativeRobustLoss::None => ("none", 1.0),
            NativeRobustLoss::Huber { k } => ("huber", k),
            NativeRobustLoss::Tukey { c } => ("tukey", c),
            _ => unreachable!("unhandled RobustLoss variant"),
        };
        Self {
            tension_px: n.tension_px,
            bending_px: n.bending_px,
            loss: loss.into(),
            loss_scale,
            irls_iters: n.irls_iters.get() as i64,
            tangent_window_px: n.tangent_window_px,
            min_support: n.min_support,
            max_gap: n.max_gap,
            margin_tol_px: n.margin_tol_px,
        }
    }

    fn to_native(&self) -> PyResult<NativeEdgeTrackTuning> {
        let irls_iters = usize::try_from(self.irls_iters)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "irls_iters must be at least 1, got {}",
                    self.irls_iters
                ))
            })?;
        Ok(NativeEdgeTrackTuning {
            tension_px: self.tension_px,
            bending_px: self.bending_px,
            loss: match self.loss.as_str() {
                "none" => NativeRobustLoss::None,
                "huber" => NativeRobustLoss::Huber { k: self.loss_scale },
                "tukey" => NativeRobustLoss::Tukey { c: self.loss_scale },
                other => return Err(not_one_of("loss", other, LOSSES)),
            },
            irls_iters,
            tangent_window_px: self.tangent_window_px,
            min_support: self.min_support,
            max_gap: self.max_gap,
            margin_tol_px: self.margin_tol_px,
        })
    }
}

/// What an `EdgeTracker` follows and how — mirrors
/// `vision_metrology::measure::EdgeTrackConfig`.
///
/// `polarity` is required: "rising", "falling" or "any", along each scan from −n to +n.
/// With "any" on a thin bar or a line, which of its two walls is followed is arbitrary.
/// `spacing` is the station spacing along the prior and `max_offset` the search
/// half-width along the normal, both px. `saturation` is the derivative response, in
/// input units per px, at which an edge's score is half its ceiling. `expected` is an
/// `EdgeExpectation`, by default one on the prior; `None` removes it, and with it what
/// keeps a parallel edge from taking the curve. `selection` is "coupled" (default), which chooses all
/// stations together with `coupling`'s costs, or "independent", each station's best
/// candidate on its own.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct EdgeTrackConfig {
    pub polarity: String,
    pub spacing: f32,
    pub max_offset: f32,
    pub caliper: EdgeCaliper,
    pub saturation: f32,
    pub expected: Option<EdgeExpectation>,
    pub selection: String,
    pub coupling: EdgeCoupling,
    pub tuning: EdgeTrackTuning,
}

#[pymethods]
impl EdgeTrackConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        polarity, spacing=None, max_offset=None, caliper=None, saturation=None,
        expected=Some(EdgeExpectation::new(None, None, None)), selection=None, coupling=None,
        tuning=None
    ))]
    pub fn new(
        polarity: String,
        spacing: Option<f32>,
        max_offset: Option<f32>,
        caliper: Option<EdgeCaliper>,
        saturation: Option<f32>,
        expected: Option<EdgeExpectation>,
        selection: Option<String>,
        coupling: Option<EdgeCoupling>,
        tuning: Option<EdgeTrackTuning>,
    ) -> PyResult<Self> {
        check_name("polarity", &polarity, POLARITIES)?;
        if let Some(v) = selection.as_deref() {
            check_name("selection", v, SELECTIONS)?;
        }
        let d = Self::defaults();
        Ok(Self {
            polarity,
            spacing: spacing.unwrap_or(d.spacing),
            max_offset: max_offset.unwrap_or(d.max_offset),
            caliper: caliper.unwrap_or(d.caliper),
            saturation: saturation.unwrap_or(d.saturation),
            expected,
            selection: selection.unwrap_or(d.selection),
            coupling: coupling.unwrap_or(d.coupling),
            tuning: tuning.unwrap_or(d.tuning),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "EdgeTrackConfig(polarity='{}', spacing={}, max_offset={}, selection='{}', \
             expected={})",
            self.polarity,
            self.spacing,
            self.max_offset,
            self.selection,
            opt(&self.expected.map(|e| e.offset))
        )
    }
}

impl EdgeTrackConfig {
    /// The native defaults of every field but the polarity, which has none: the
    /// constructor replaces the placeholder here.
    fn defaults() -> Self {
        let n = NativeEdgeTrackConfig::new(NativePolaritySelect::Any);
        Self {
            polarity: String::new(),
            spacing: n.spacing,
            max_offset: n.max_offset,
            caliper: EdgeCaliper::from_native(&n.caliper),
            saturation: n.saturation,
            expected: n.expected.map(|_| EdgeExpectation::new(None, None, None)),
            selection: "coupled".into(),
            coupling: EdgeCoupling::new(None, None, None, None, None),
            tuning: EdgeTrackTuning::from_native(&n.tuning),
        }
    }
}

impl EdgeTrackConfig {
    pub fn to_native(&self) -> PyResult<NativeEdgeTrackConfig> {
        let polarity = match self.polarity.as_str() {
            "any" => NativePolaritySelect::Any,
            "rising" => NativePolaritySelect::Rising,
            "falling" => NativePolaritySelect::Falling,
            other => return Err(not_one_of("polarity", other, POLARITIES)),
        };
        let c = &self.coupling;
        let selection = match self.selection.as_str() {
            "independent" => NativeEdgeSelection::Independent,
            "coupled" => NativeEdgeSelection::Coupled(NativeEdgeCoupling {
                absent_level: c.absent_level,
                stiffness: c.stiffness,
                max_slope: c.max_slope,
                switch_cost: c.switch_cost,
                bin_px: c.bin_px,
            }),
            other => return Err(not_one_of("selection", other, SELECTIONS)),
        };
        Ok(NativeEdgeTrackConfig {
            polarity,
            spacing: self.spacing,
            max_offset: self.max_offset,
            caliper: self.caliper.to_native()?,
            saturation: self.saturation,
            expected: self.expected.map(|e| NativeEdgeExpectation {
                offset: e.offset,
                width: e.width,
                weight: e.weight,
            }),
            selection,
            tuning: self.tuning.to_native()?,
        })
    }
}
