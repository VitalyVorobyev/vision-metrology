//! Teach a shape model from a region of an image and find it in the same image.

use std::num::NonZeroUsize;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_metrology::matching::{
    Contrast, Polarity, Refinement, ShapeMatcher, ShapeModelBuilder, ShapeModelConfig,
    ShapeModelTuning, ShapeSearchConfig, ShapeSearchTuning,
};
use vision_metrology::{ImageView, Rect2f};

use crate::{image_view, in_range, parse_config, to_json};

/// Which reversals of edge contrast still count as the object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PolarityDoc {
    /// Every edge must have the dark-to-bright direction it was taught with.
    Match,
    /// The whole object may be contrast-inverted.
    IgnoreGlobal,
    /// Each edge may be inverted independently; the most permissive.
    IgnoreLocal,
}

impl From<Polarity> for PolarityDoc {
    fn from(p: Polarity) -> Self {
        match p {
            Polarity::Match => Self::Match,
            Polarity::IgnoreGlobal => Self::IgnoreGlobal,
            // `Polarity` is non-exhaustive; only the default reaches here.
            _ => Self::IgnoreLocal,
        }
    }
}

impl From<PolarityDoc> for Polarity {
    fn from(p: PolarityDoc) -> Self {
        match p {
            PolarityDoc::Match => Self::Match,
            PolarityDoc::IgnoreGlobal => Self::IgnoreGlobal,
            PolarityDoc::IgnoreLocal => Self::IgnoreLocal,
        }
    }
}

/// A floor on gradient magnitude, with its unit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContrastDoc {
    /// Scharr response units on the input pixel scale (a unit step answers 16).
    /// Not negative.
    Raw(f32),
    /// Fraction of the response to a step over the image's full dynamic range,
    /// in `[0, 1]`.
    FractionOfRange(f32),
}

impl From<Contrast> for ContrastDoc {
    fn from(c: Contrast) -> Self {
        match c {
            Contrast::Raw(v) => Self::Raw(v),
            Contrast::FractionOfRange(f) => Self::FractionOfRange(f),
            // `Contrast` is non-exhaustive; the defaults are the variants above.
            _ => Self::Raw(0.0),
        }
    }
}

impl From<ContrastDoc> for Contrast {
    fn from(c: ContrastDoc) -> Self {
        match c {
            ContrastDoc::Raw(v) => Self::Raw(v),
            ContrastDoc::FractionOfRange(f) => Self::FractionOfRange(f),
        }
    }
}

impl ContrastDoc {
    fn validate(self, name: &str) -> Result<(), String> {
        match self {
            Self::Raw(v) => in_range(name, v, 0.0, 1.0e7),
            Self::FractionOfRange(f) => in_range(name, f, 0.0, 1.0),
        }
    }
}

/// How the pose of a match is refined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RefinementDoc {
    /// The search grid: ±0.5 px and half an angle step.
    None,
    /// The pose fitted to the scene's edges in one or two passes over part of the model:
    /// 0.01–0.05 px on focused edges, up to 0.3 px in clutter that touches the outline.
    SingleFit,
    /// Several passes over every model point: 0.02–0.05 px on focused edges, also in clutter.
    LeastSquares,
}

impl From<Refinement> for RefinementDoc {
    fn from(r: Refinement) -> Self {
        match r {
            Refinement::None => Self::None,
            Refinement::LeastSquares => Self::LeastSquares,
            // `Refinement` is non-exhaustive; only the default reaches here.
            _ => Self::SingleFit,
        }
    }
}

impl From<RefinementDoc> for Refinement {
    fn from(r: RefinementDoc) -> Self {
        match r {
            RefinementDoc::None => Self::None,
            RefinementDoc::SingleFit => Self::SingleFit,
            RefinementDoc::LeastSquares => Self::LeastSquares,
        }
    }
}

/// Configuration of the `shape_match` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ShapeMatchConfig {
    /// Lowest score a match may have, `[0, 1]`; `null` for no floor. The score is roughly
    /// the visible fraction of the model contour.
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_score: Option<f32>,
    /// Most instances to report; `null` for no limit.
    pub max_matches: Option<NonZeroUsize>,
    /// Rotations to search, `[min, max]` in degrees, not wrapped (`[170, 190]`
    /// straddles 180), at most 360 apart; `null` for every rotation.
    pub angle_range_deg: Option<[f32; 2]>,
    /// Uniform scales to search, `[min, max]` within `[0.25, 4]`; `null` searches
    /// scale 1 only and omits `scale` from the matches.
    pub scale_range: Option<[f32; 2]>,
    /// Which contrast reversals are accepted.
    pub polarity: PolarityDoc,
    /// Greedy early termination, `[0, 1]`: 0 never misses a pose that reaches
    /// `min_score`, 1 is fastest.
    #[schemars(range(min = 0.0, max = 1.0))]
    pub greediness: f32,
    /// Lower score that admits a coarse pose to refinement, `[0, min_score]`;
    /// `null` uses `min_score`.
    pub proposal_min_score: Option<f32>,
    /// Pose refinement of the reported matches.
    pub refinement: RefinementDoc,
    /// Gradient floor for a point of the taught region to enter the model.
    pub model_min_contrast: ContrastDoc,
    /// Scene gradients weaker than this add nothing to the score.
    pub min_contrast: ContrastDoc,
}

impl Default for ShapeMatchConfig {
    fn default() -> Self {
        let model = ShapeModelConfig::default();
        let search = ShapeSearchConfig::default();
        Self {
            min_score: search.min_score,
            max_matches: search.max_matches,
            angle_range_deg: None,
            scale_range: None,
            polarity: model.polarity.into(),
            greediness: search.tuning.greediness,
            proposal_min_score: search.tuning.proposal_min_score,
            refinement: search.refinement.into(),
            model_min_contrast: model.min_contrast.into(),
            min_contrast: search.min_contrast.into(),
        }
    }
}

impl ShapeMatchConfig {
    fn validate(&self) -> Result<(), String> {
        let floor = self.min_score.unwrap_or(0.0);
        in_range("min_score", floor, 0.0, 1.0)?;
        in_range("greediness", self.greediness, 0.0, 1.0)?;
        if let Some(p) = self.proposal_min_score {
            in_range("proposal_min_score", p, 0.0, floor)?;
        }
        if let Some([lo, hi]) = self.angle_range_deg {
            in_range("angle_range_deg[0]", lo, -360.0, 360.0)?;
            in_range("angle_range_deg[1]", hi, lo, (lo + 360.0).min(720.0))?;
        }
        if let Some([lo, hi]) = self.scale_range {
            in_range("scale_range[0]", lo, 0.25, 4.0)?;
            in_range("scale_range[1]", hi, lo, 4.0)?;
        }
        self.model_min_contrast.validate("model_min_contrast")?;
        self.min_contrast.validate("min_contrast")
    }

    // Both conversions name every field, so a new library field fails to
    // compile here instead of being silently left at its default.
    fn model_config(&self) -> ShapeModelConfig {
        let d = ShapeModelConfig::default();
        let ShapeModelTuning {
            max_levels,
            edge,
            pre_smooth,
            max_points,
            min_points_per_level,
        } = d.tuning;
        ShapeModelConfig {
            min_contrast: self.model_min_contrast.into(),
            origin: d.origin,
            reference_angle: d.reference_angle,
            angle_range: self
                .angle_range_deg
                .map_or(d.angle_range, |[lo, hi]| (lo.to_radians(), hi.to_radians())),
            scale_range: self.scale_range.map_or(d.scale_range, |[lo, hi]| (lo, hi)),
            polarity: self.polarity.into(),
            tuning: ShapeModelTuning {
                max_levels,
                edge,
                pre_smooth,
                max_points,
                min_points_per_level,
            },
        }
    }

    fn search_config(&self) -> ShapeSearchConfig {
        let d = ShapeSearchConfig::default();
        ShapeSearchConfig {
            min_score: self.min_score,
            max_matches: self.max_matches,
            max_overlap: d.max_overlap,
            roi: d.roi,
            // The model was built over the requested ranges.
            angle_range: d.angle_range,
            scale_range: d.scale_range,
            min_contrast: self.min_contrast.into(),
            refinement: self.refinement.into(),
            tuning: ShapeSearchTuning {
                greediness: self.greediness,
                angle_step: d.tuning.angle_step,
                scale_step: d.tuning.scale_step,
                last_level: d.tuning.last_level,
                max_candidates: d.tuning.max_candidates,
                proposal_min_score: self.proposal_min_score,
                coarse_score_factor: d.tuning.coarse_score_factor,
            },
        }
    }
}

/// The taught model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelDto {
    /// Number of model points at full resolution.
    pub points: usize,
    /// Reference point of the model in the image; a match position is where
    /// this point lands.
    pub origin: [f32; 2],
}

/// One found instance.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MatchDto {
    pub x: f32,
    pub y: f32,
    pub angle_deg: f32,
    /// Present only when `scale_range` was set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    pub score: f32,
    /// Model points that found any gradient.
    pub support: usize,
    /// Model points moved to this match. An unordered point set, not a polyline.
    pub contour: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShapeMatchOutput {
    pub model: ModelDto,
    /// Best first; empty when nothing reaches `min_score`.
    pub matches: Vec<MatchDto>,
}

/// Teach from `roi` = `[x, y, width, height]` and search the whole image.
pub fn run(
    img: ImageView<'_, u8>,
    roi: [f32; 4],
    cfg: &ShapeMatchConfig,
) -> Result<ShapeMatchOutput, String> {
    cfg.validate()?;
    let [x, y, width, height] = roi;
    let (iw, ih) = (img.width() as f32, img.height() as f32);
    if !roi.iter().all(|v| v.is_finite())
        || x < 0.0
        || y < 0.0
        || width <= 0.0
        || height <= 0.0
        || x + width > iw
        || y + height > ih
    {
        return Err(format!(
            "region [{x}, {y}, {width}, {height}] must have positive size and lie inside the {iw}x{ih} image"
        ));
    }
    let model = ShapeModelBuilder::new()
        .build(
            img,
            Rect2f {
                x,
                y,
                width,
                height,
            },
            &cfg.model_config(),
        )
        .map_err(|e| format!("cannot teach a model from this region: {e}"))?;

    let reference = model.reference_points();
    let matches = ShapeMatcher::new()
        .find(img, &model, &cfg.search_config())
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|m| MatchDto {
            x: m.position.x,
            y: m.position.y,
            angle_deg: m.angle().to_degrees(),
            scale: cfg.scale_range.map(|_| m.scale()),
            score: m.score,
            support: m.support,
            contour: reference
                .iter()
                .map(|&p| {
                    let q = m.pose * p;
                    [q.x, q.y]
                })
                .collect(),
        })
        .collect();

    let origin = model.origin();
    Ok(ShapeMatchOutput {
        model: ModelDto {
            points: reference.len(),
            origin: [origin.x, origin.y],
        },
        matches,
    })
}

/// [`run`] from raw pixels to JSON.
pub fn run_json(
    pixels: &[u8],
    width: u32,
    height: u32,
    roi: [f32; 4],
    config_json: &str,
) -> Result<String, String> {
    let img = image_view(pixels, width, height)?;
    to_json(&run(img, roi, &parse_config(config_json)?)?)
}
