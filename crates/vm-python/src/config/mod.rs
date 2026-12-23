//! Python-visible configuration objects and conversion to native Rust configs.
//!
//! ## Design notes
//!
//! - **Sentinels.** Every "auto"/"unlimited" native `Option<T>` /
//!   `Option<NonZeroUsize>` maps to a Python `None`, one-to-one.
//! - **`Hysteresis`.** `Edge2DConfig::hysteresis: Hysteresis::{Auto, Manual}`
//!   is *not* exposed as its own enum type. `EdgeConfig.low_thresh` /
//!   `.high_thresh: Optional[float]` mirror it with the two-field sentinel
//!   pattern familiar from `argparse`-style optional pairs: both `None` is
//!   `Auto`; setting either selects `Manual`, and a threshold left at `None`
//!   defaults to `0.0`. This keeps `EdgeConfig()` a flat kwarg bag instead of
//!   introducing a second small type for a single either/or choice.
//! - **`Contrast`.** `matching::Contrast::{Raw, FractionOfRange}` *is* exposed
//!   as its own small tagged pyclass — `Contrast.raw(v)` /
//!   `Contrast.fraction_of_range(f)` — rather than collapsed onto a bare
//!   `float`. Unlike `Hysteresis`, a bare float would have to silently pick
//!   one variant, and picking the wrong one changes behaviour by up to 257x
//!   between `uint8` and `uint16` images (see [`Contrast`]'s own docs, and
//!   `matching::Contrast` in Rust). `min_contrast` parameters default to
//!   `Contrast.raw(...)` at the value the native `Default` uses.
//! - **Nested tuning.** `ShapeSearchConfig.tuning: ShapeSearchTuning` mirrors
//!   the Rust split one-to-one: the top-level fields say *what* is being
//!   searched for, `tuning`'s six fields say *how hard* the search works.

mod bead;
mod bead_cap;
mod bead_coupling;
mod corr;
mod edge;
mod edge_track;
mod fit;
mod lsd;
mod matching;
mod measure;
mod scale;

pub use bead::{BeadCaliper, BeadConfig, BeadTuning};
pub use bead_cap::{BeadCapConfig, BeadCapTuning};
pub use bead_coupling::BeadCoupling;
pub use corr::{
    CorrConfig, CorrSearchTuning, CorrTemplateConfig, CorrTemplateTuning, DisplacementConfig,
    Refine,
};
pub use edge::EdgeConfig;
pub use edge_track::{
    EdgeCaliper, EdgeCoupling, EdgeExpectation, EdgeTrackConfig, EdgeTrackTuning,
};
pub use fit::FitConfig;
pub use lsd::LsdConfig;
pub use matching::{Contrast, ShapeModelConfig, ShapeSearchConfig, ShapeSearchTuning};
pub use measure::{Locate, MeasureConfig};
pub use scale::{LogPolarScaleConfig, MomentScaleConfig, ScaleInvariantConfig};

mod translation;
pub use translation::{RegionCheck, TranslationConfig, TranslationTuning};

mod similarity;
pub use similarity::SimilarityConfig;

mod rig;
pub use rig::{MotionNoise, RigPoseConfig, RigPoseTuning, RigSmootherConfig};

pub(crate) const BORDER_MODES: &[&str] = &["clamp", "reflect101", "constant"];

/// An optional number for a `repr`, as Python prints it.
pub(crate) fn optional(value: Option<impl std::fmt::Debug>) -> String {
    value.map_or_else(|| "None".to_string(), |v| format!("{v:?}"))
}

/// The `ValueError` for a `name` whose `value` is not one of `allowed`.
pub(crate) fn not_one_of(name: &str, value: &str, allowed: &[&str]) -> pyo3::PyErr {
    pyo3::exceptions::PyValueError::new_err(format!(
        "{name} must be one of {allowed:?}, got '{value}'"
    ))
}

/// `Ok` when `value` is one of `allowed`; otherwise the `ValueError` naming them.
pub(crate) fn check_name(name: &str, value: &str, allowed: &[&str]) -> pyo3::PyResult<()> {
    if allowed.contains(&value) {
        Ok(())
    } else {
        Err(not_one_of(name, value, allowed))
    }
}

/// `value` as a `NonZeroUsize`, or a `ValueError` naming `name`.
pub(crate) fn positive(name: &str, value: usize) -> pyo3::PyResult<std::num::NonZeroUsize> {
    std::num::NonZeroUsize::new(value).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("{name} must be at least 1"))
    })
}

/// Parse `"clamp"`, `"reflect101"`, or `"constant"` into [`vm_primitives::BorderMode`].
pub(crate) fn parse_border<T: Copy>(
    mode: &str,
    constant: T,
) -> pyo3::PyResult<vm_primitives::BorderMode<T>> {
    match mode {
        "clamp" => Ok(vm_primitives::BorderMode::Clamp),
        "reflect101" => Ok(vm_primitives::BorderMode::Reflect101),
        "constant" => Ok(vm_primitives::BorderMode::Constant(constant)),
        other => Err(not_one_of("border_mode", other, BORDER_MODES)),
    }
}

/// Convert [`vm_primitives::PreSmooth`] to its canonical Python string representation.
pub(crate) fn pre_smooth_to_str(smooth: vm_primitives::PreSmooth) -> String {
    match smooth {
        vm_primitives::PreSmooth::None => "none".to_string(),
        vm_primitives::PreSmooth::Binomial121 => "binomial121".to_string(),
        vm_primitives::PreSmooth::Binomial5 => "binomial5".to_string(),
        vm_primitives::PreSmooth::Binomial7 => "binomial7".to_string(),
        vm_primitives::PreSmooth::BinomialOrder(o) => {
            format!("binomial_order:{}", smooth.effective_order().unwrap_or(o))
        }
        _ => "none".to_string(),
    }
}

/// Parse a Python `pre_smooth` string into [`vm_primitives::PreSmooth`].
pub(crate) fn parse_pre_smooth(s: &str) -> pyo3::PyResult<vm_primitives::PreSmooth> {
    match s {
        "none" => Ok(vm_primitives::PreSmooth::None),
        "binomial121" | "binomial3" => Ok(vm_primitives::PreSmooth::Binomial121),
        "binomial5" => Ok(vm_primitives::PreSmooth::Binomial5),
        "binomial7" => Ok(vm_primitives::PreSmooth::Binomial7),
        _ if s.starts_with("binomial_order:") => {
            let suffix = &s["binomial_order:".len()..];
            let order: u8 = suffix.parse().map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "invalid binomial order in pre_smooth: {s:?}"
                ))
            })?;
            if !(2..=12).contains(&order) || !order.is_multiple_of(2) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "binomial_order must be an even integer in 2..=12, got {order}"
                )));
            }
            Ok(vm_primitives::PreSmooth::BinomialOrder(order))
        }
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "pre_smooth must be 'none', 'binomial121', 'binomial5', 'binomial7', or 'binomial_order:<2..=12>', got {other:?}"
        ))),
    }
}
