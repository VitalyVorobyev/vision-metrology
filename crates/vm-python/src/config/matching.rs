//! Python-visible [`ShapeModelConfig`]/[`ShapeSearchConfig`] mirrors.

use crate::error::ConfigError;
use core::num::NonZeroUsize;
use pyo3::prelude::*;
use vision_metrology::matching::Contrast as NativeContrast;
use vision_metrology::matching::Polarity as NativePolarity;
use vision_metrology::matching::Refinement as NativeRefinement;
use vision_metrology::matching::ShapeSearchConfig as NativeShapeSearchConfig;
use vision_metrology::matching::ShapeSearchTuning as NativeShapeSearchTuning;
use vision_metrology::matching::{
    ShapeModelConfig as NativeShapeModelConfig, ShapeModelTuning as NativeShapeModelTuning,
};
use vm_primitives::Point2f;

use super::edge::Edge2DConfig;
use super::{parse_pre_smooth, pre_smooth_to_str};
use crate::convert::to_rect;
use crate::repr::{PyRepr, class_repr};

/// Mirrors `vision_metrology::matching::Contrast`.
///
/// A bare `float` cannot stand in for this: which unit it means (Scharr
/// response on the raw pixel scale, or a fraction of the image's own dynamic
/// range) is exactly the ambiguity the Rust type exists to remove. Construct
/// with the two static methods; `min_contrast` parameters accept either.
#[pyclass(frozen, eq, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contrast {
    raw: Option<f32>,
    fraction: Option<f32>,
}

#[pymethods]
impl Contrast {
    /// Absolute Scharr response units on the input pixel scale.
    #[staticmethod]
    pub fn raw(value: f32) -> Self {
        Self {
            raw: Some(value),
            fraction: None,
        }
    }

    /// A fraction of the response an ideal step from the image's smallest
    /// value to its largest would produce. Both are measured from the image;
    /// transfers unchanged between `uint8`, `uint16` and `float32` images of
    /// the same physical contrast.
    #[staticmethod]
    pub fn fraction_of_range(value: f32) -> Self {
        Self {
            raw: None,
            fraction: Some(value),
        }
    }

    /// Resolve this contrast threshold into raw Scharr units for `img`
    /// (`uint8`, `uint16`, or `float32`).
    pub fn resolve_for(&self, py: Python<'_>, img: &Bound<'_, PyAny>) -> PyResult<f32> {
        let any = crate::convert::any_image_from_numpy(py, img)?;
        let native = self.to_native();
        Ok(py.detach(|| crate::convert::with_any_image!(any, view => native.resolve_for(view))))
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl PyRepr for Contrast {
    fn py_repr(&self) -> String {
        match (self.raw, self.fraction) {
            (Some(v), _) => format!("Contrast.raw({})", v.py_repr()),
            (_, Some(f)) => format!("Contrast.fraction_of_range({})", f.py_repr()),
            _ => unreachable!("constructed only via the two static methods"),
        }
    }
}

impl Contrast {
    pub fn to_native(self) -> NativeContrast {
        match (self.raw, self.fraction) {
            (Some(v), _) => NativeContrast::Raw(v),
            (_, Some(f)) => NativeContrast::FractionOfRange(f),
            _ => unreachable!("constructed only via the two static methods"),
        }
    }

    fn from_native(c: NativeContrast) -> Self {
        match c {
            NativeContrast::Raw(v) => Self::raw(v),
            NativeContrast::FractionOfRange(f) => Self::fraction_of_range(f),
            _ => unreachable!("unhandled Contrast variant"),
        }
    }
}

fn parse_polarity(s: &str) -> PyResult<NativePolarity> {
    match s {
        "match" => Ok(NativePolarity::Match),
        "ignore_global" => Ok(NativePolarity::IgnoreGlobal),
        "ignore_local" => Ok(NativePolarity::IgnoreLocal),
        other => Err(ConfigError::new_err(format!(
            "polarity must be 'match', 'ignore_global' or 'ignore_local', got '{other}'"
        ))),
    }
}

/// Mirrors `vision_metrology::matching::ShapeModelConfig`, flat: the Rust
/// config's `tuning` fields (`max_levels`, `edge`, `pre_smooth`, `max_points`,
/// `min_points_per_level`) sit beside the others here.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct ShapeModelConfig {
    /// The most pyramid levels, up to 8; `None` allows 5. A small ROI gets fewer.
    pub max_levels: Option<usize>,
    /// Edge detector configuration used at every pyramid level.
    pub edge: Edge2DConfig,
    /// "none" or "binomial121".
    pub pre_smooth: String,
    pub min_contrast: Contrast,
    /// `None` keeps every point.
    pub max_points: Option<usize>,
    /// Reference point in reference-image coordinates. `None` = level-0 centroid.
    pub origin: Option<(f32, f32)>,
    /// The part's natural 0 degree direction in the reference image, radians.
    /// `0.0` keeps the model frame and the reference image's axes identical.
    pub reference_angle: f32,
    pub angle_min: f32,
    pub angle_max: f32,
    pub scale_min: f32,
    pub scale_max: f32,
    /// "match", "ignore_global" or "ignore_local".
    pub polarity: String,
    pub min_points_per_level: usize,
}

impl Default for ShapeModelConfig {
    fn default() -> Self {
        let n = NativeShapeModelConfig::default();
        Self {
            max_levels: n.tuning.max_levels.map(NonZeroUsize::get),
            edge: Edge2DConfig::default(),
            pre_smooth: pre_smooth_to_str(n.tuning.pre_smooth),
            min_contrast: Contrast::from_native(n.min_contrast),
            max_points: n.tuning.max_points.map(NonZeroUsize::get),
            origin: n.origin.map(|p| (p.x, p.y)),
            reference_angle: n.reference_angle,
            angle_min: n.angle_range.0,
            angle_max: n.angle_range.1,
            scale_min: n.scale_range.0,
            scale_max: n.scale_range.1,
            polarity: "match".to_string(),
            min_points_per_level: n.tuning.min_points_per_level,
        }
    }
}

#[pymethods]
impl ShapeModelConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        max_levels=None,
        edge=None,
        pre_smooth=None,
        min_contrast=None,
        max_points=ShapeModelConfig::default().max_points,
        origin=None,
        reference_angle=None,
        angle_min=None,
        angle_max=None,
        scale_min=None,
        scale_max=None,
        polarity=None,
        min_points_per_level=None
    ), text_signature = "(max_levels=None, edge=None, pre_smooth=None, min_contrast=None, max_points=512, origin=None, reference_angle=None, angle_min=None, angle_max=None, scale_min=None, scale_max=None, polarity=None, min_points_per_level=None)")]
    pub fn new(
        max_levels: Option<usize>,
        edge: Option<Edge2DConfig>,
        pre_smooth: Option<String>,
        min_contrast: Option<Contrast>,
        max_points: Option<usize>,
        origin: Option<(f32, f32)>,
        reference_angle: Option<f32>,
        angle_min: Option<f32>,
        angle_max: Option<f32>,
        scale_min: Option<f32>,
        scale_max: Option<f32>,
        polarity: Option<String>,
        min_points_per_level: Option<usize>,
    ) -> Self {
        let d = Self::default();
        Self {
            max_levels: max_levels.or(d.max_levels),
            edge: edge.unwrap_or(d.edge),
            pre_smooth: pre_smooth.unwrap_or(d.pre_smooth),
            min_contrast: min_contrast.unwrap_or(d.min_contrast),
            max_points,
            origin: origin.or(d.origin),
            reference_angle: reference_angle.unwrap_or(d.reference_angle),
            angle_min: angle_min.unwrap_or(d.angle_min),
            angle_max: angle_max.unwrap_or(d.angle_max),
            scale_min: scale_min.unwrap_or(d.scale_min),
            scale_max: scale_max.unwrap_or(d.scale_max),
            polarity: polarity.unwrap_or(d.polarity),
            min_points_per_level: min_points_per_level.unwrap_or(d.min_points_per_level),
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(ShapeModelConfig(
    max_levels,
    edge,
    pre_smooth,
    min_contrast,
    max_points,
    origin,
    reference_angle,
    angle_min,
    angle_max,
    scale_min,
    scale_max,
    polarity,
    min_points_per_level
));

impl ShapeModelConfig {
    pub fn to_native(&self) -> PyResult<NativeShapeModelConfig> {
        if self.scale_min <= 0.0 || self.scale_max < self.scale_min {
            return Err(ConfigError::new_err(
                "scale_min must be > 0 and scale_max >= scale_min",
            ));
        }
        if self.angle_max < self.angle_min {
            return Err(ConfigError::new_err("angle_max must be >= angle_min"));
        }
        let pre_smooth = parse_pre_smooth(&self.pre_smooth)?;
        Ok(NativeShapeModelConfig {
            min_contrast: self.min_contrast.to_native(),
            origin: self.origin.map(|(x, y)| Point2f::new(x, y)),
            reference_angle: self.reference_angle,
            angle_range: (self.angle_min, self.angle_max),
            scale_range: (self.scale_min, self.scale_max),
            polarity: parse_polarity(&self.polarity)?,
            tuning: NativeShapeModelTuning {
                max_levels: self
                    .max_levels
                    .map(|n| super::positive("max_levels", n))
                    .transpose()?,
                edge: self.edge.to_native()?,
                pre_smooth,
                max_points: self.max_points.and_then(NonZeroUsize::new),
                min_points_per_level: self.min_points_per_level,
            },
        })
    }
}

/// Mirrors `vision_metrology::matching::ShapeSearchTuning` — search *effort*,
/// as opposed to `ShapeSearchConfig`'s *what to look for*.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct ShapeSearchTuning {
    pub greediness: f32,
    /// `None` derives the level-0 angle step from the model radius.
    pub angle_step: Option<f32>,
    /// `None` derives the level-0 scale step from the model radius.
    pub scale_step: Option<f32>,
    pub last_level: usize,
    pub max_candidates: usize,
    pub coarse_score_factor: f32,
    /// Optional grid threshold before final pose scoring.
    pub proposal_min_score: Option<f32>,
}

impl Default for ShapeSearchTuning {
    fn default() -> Self {
        let t = NativeShapeSearchTuning::default();
        Self {
            greediness: t.greediness,
            angle_step: t.angle_step,
            scale_step: t.scale_step,
            last_level: t.last_level,
            max_candidates: t.max_candidates,
            coarse_score_factor: t.coarse_score_factor,
            proposal_min_score: t.proposal_min_score,
        }
    }
}

#[pymethods]
impl ShapeSearchTuning {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        greediness=None,
        angle_step=None,
        scale_step=None,
        last_level=None,
        max_candidates=None,
        coarse_score_factor=None,
        proposal_min_score=None
    ))]
    pub fn new(
        greediness: Option<f32>,
        angle_step: Option<f32>,
        scale_step: Option<f32>,
        last_level: Option<usize>,
        max_candidates: Option<usize>,
        coarse_score_factor: Option<f32>,
        proposal_min_score: Option<f32>,
    ) -> Self {
        let d = Self::default();
        Self {
            greediness: greediness.unwrap_or(d.greediness),
            angle_step: angle_step.or(d.angle_step),
            scale_step: scale_step.or(d.scale_step),
            last_level: last_level.unwrap_or(d.last_level),
            max_candidates: max_candidates.unwrap_or(d.max_candidates),
            coarse_score_factor: coarse_score_factor.unwrap_or(d.coarse_score_factor),
            proposal_min_score,
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(ShapeSearchTuning(
    greediness,
    angle_step,
    scale_step,
    last_level,
    max_candidates,
    coarse_score_factor,
    proposal_min_score
));

impl ShapeSearchTuning {
    pub fn to_native(&self) -> NativeShapeSearchTuning {
        NativeShapeSearchTuning {
            greediness: self.greediness,
            angle_step: self.angle_step,
            scale_step: self.scale_step,
            last_level: self.last_level,
            max_candidates: self.max_candidates,
            coarse_score_factor: self.coarse_score_factor,
            proposal_min_score: self.proposal_min_score,
        }
    }
}

/// Mirrors `vision_metrology::matching::ShapeSearchConfig`.
///
/// The top-level fields say **what** is being looked for; `tuning` says
/// **how hard** the search works — the same split as the Rust type.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct ShapeSearchConfig {
    /// The lowest score that is a match, in [0, 1]. `None` is no floor.
    pub min_score: Option<f32>,
    /// A positive limit, defaulting to one. `None` reports every instance.
    pub max_matches: Option<NonZeroUsize>,
    pub max_overlap: f32,
    /// Region, in level-0 image coordinates, as `(x, y, width, height)`.
    /// `None` searches the whole image.
    pub roi: Option<(f32, f32, f32, f32)>,
    /// Unwrapped rotation grid in radians. Disjoint model and search ranges give no matches.
    pub angle_range: Option<(f32, f32)>,
    /// Scale grid intersected with the model range. Refinement can move outside this grid.
    pub scale_range: Option<(f32, f32)>,
    pub min_contrast: Contrast,
    /// "none", "single_fit" or "least_squares".
    pub refinement: String,
    pub tuning: ShapeSearchTuning,
}

impl Default for ShapeSearchConfig {
    fn default() -> Self {
        let n = NativeShapeSearchConfig::default();
        Self {
            min_score: n.min_score,
            max_matches: n.max_matches,
            max_overlap: n.max_overlap,
            roi: n.roi.map(|r| (r.x, r.y, r.width, r.height)),
            angle_range: n.angle_range,
            scale_range: n.scale_range,
            min_contrast: Contrast::from_native(n.min_contrast),
            refinement: "single_fit".to_string(),
            tuning: ShapeSearchTuning::default(),
        }
    }
}

#[pymethods]
impl ShapeSearchConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        min_score=NativeShapeSearchConfig::default().min_score,
        max_matches=NativeShapeSearchConfig::default().max_matches,
        max_overlap=None,
        roi=None,
        angle_range=None,
        scale_range=None,
        min_contrast=None,
        refinement=None,
        tuning=None
    ), text_signature = "(min_score=0.5, max_matches=1, max_overlap=None, roi=None, angle_range=None, scale_range=None, min_contrast=None, refinement=None, tuning=None)")]
    pub fn new(
        min_score: Option<f32>,
        max_matches: Option<NonZeroUsize>,
        max_overlap: Option<f32>,
        roi: Option<(f32, f32, f32, f32)>,
        angle_range: Option<(f32, f32)>,
        scale_range: Option<(f32, f32)>,
        min_contrast: Option<Contrast>,
        refinement: Option<String>,
        tuning: Option<ShapeSearchTuning>,
    ) -> Self {
        let d = Self::default();
        Self {
            min_score,
            max_matches,
            max_overlap: max_overlap.unwrap_or(d.max_overlap),
            roi: roi.or(d.roi),
            angle_range: angle_range.or(d.angle_range),
            scale_range: scale_range.or(d.scale_range),
            min_contrast: min_contrast.unwrap_or(d.min_contrast),
            refinement: refinement.unwrap_or(d.refinement),
            tuning: tuning.unwrap_or(d.tuning),
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(ShapeSearchConfig(
    min_score,
    max_matches,
    max_overlap,
    roi,
    angle_range,
    scale_range,
    min_contrast,
    refinement,
    tuning
));

impl ShapeSearchConfig {
    pub fn to_native(&self) -> PyResult<NativeShapeSearchConfig> {
        if !(0.0..=1.0).contains(&self.tuning.greediness) {
            return Err(ConfigError::new_err("tuning.greediness must be in [0, 1]"));
        }
        let refinement = match self.refinement.as_str() {
            "none" => NativeRefinement::None,
            "single_fit" => NativeRefinement::SingleFit,
            "least_squares" => NativeRefinement::LeastSquares,
            other => {
                return Err(ConfigError::new_err(format!(
                    "refinement must be 'none', 'single_fit' or 'least_squares', got '{other}'"
                )));
            }
        };
        Ok(NativeShapeSearchConfig {
            min_score: self.min_score,
            max_matches: self.max_matches,
            max_overlap: self.max_overlap,
            roi: self.roi.map(to_rect),
            angle_range: self.angle_range,
            scale_range: self.scale_range,
            min_contrast: self.min_contrast.to_native(),
            refinement,
            tuning: self.tuning.to_native(),
        })
    }
}
