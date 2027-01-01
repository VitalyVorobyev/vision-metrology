//! Configuration for shape model creation and search.

use core::num::NonZeroUsize;

use vm_primitives::{Edge2DConfig, Point2f, PreSmooth, Rect2f};

use crate::Contrast;

/// How the sign of the gradient direction is treated when scoring.
///
/// The similarity measure is a mean of dot products between model directions
/// and scene directions. What differs between the modes is *where* the absolute
/// value is taken, and that choice decides which contrast reversals are
/// tolerated.
///
/// | Mode | Formula | Accepts |
/// |------|---------|---------|
/// | [`Match`](Self::Match) | `(1/n) Σ cᵢ` | only the polarity the model was built with |
/// | [`IgnoreGlobal`](Self::IgnoreGlobal) | `abs((1/n) Σ cᵢ)` | the object **or** its full contrast inversion |
/// | [`IgnoreLocal`](Self::IgnoreLocal) | `(1/n) Σ abs(cᵢ)` | any per-edge mix of the two |
///
/// `IgnoreLocal` is the most permissive and therefore the most prone to false
/// positives on cluttered scenes: it scores a contour highly even when every
/// second edge is inverted, which no real object does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Polarity {
    /// Model and scene must agree on the dark-to-bright direction of every edge.
    #[default]
    Match,
    /// The whole object may be contrast-inverted (bright-field vs dark-field).
    IgnoreGlobal,
    /// Each edge may be inverted independently.
    IgnoreLocal,
}

/// Pose refinement applied to the final, level-0 candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Refinement {
    /// Report the level-0 grid maximum: ±0.5 px, ±half an angle step.
    None,
    /// Fit the pose to the scene's edges, in one or two passes over at most 256 model
    /// points. Accuracy 0.01–0.05 px on a focused edge, also with a part of the model
    /// covered, and up to 0.3 px in clutter that touches the outline.
    ///
    /// The scale is measured even when the search range fixes it. Where too few edges are
    /// visible to fit, a quadratic through the neighbouring scores gives the pose, to
    /// 0.1–0.3 px.
    #[default]
    SingleFit,
    /// Continue the fit with every model point, over several passes. Accuracy 0.02–0.05 px on
    /// a focused edge, also with a part of the model covered or outside the frame; degrades
    /// gracefully to fewer degrees of freedom on symmetric shapes, where rotation
    /// or scale is genuinely unobservable. The scale is measured even when the
    /// search range fixes it.
    LeastSquares,
}

/// Parameters for building a [`ShapeModel`](super::ShapeModel).
///
/// These six fields describe **what the model is**: which edges count, where
/// its reference point and natural 0° are, and the pose range it will be
/// searched over. How the model is extracted — the edge detector, the pyramid,
/// the point budget — lives in [`ShapeModelTuning`] under `tuning`, as the
/// search's effort settings live in
/// [`ShapeSearchTuning`].
///
/// The intended `angle_range` and `scale_range` are stored in the model because
/// they, together with the model's radius, determine the angle and scale steps
/// the search sweeps with. A search may narrow them but not widen them.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeModelConfig {
    /// Additional gradient-magnitude floor for a point to enter the model.
    ///
    /// The single most consequential setting on low-relief parts: because the
    /// score divides by the full point count, a model point on faint
    /// non-repeating surface shading *dilutes* every later score rather than
    /// merely failing to help.
    pub min_contrast: Contrast,
    /// Reference point in reference-image coordinates. `None` = centroid of the
    /// level-0 points, which minimises the model radius and therefore the
    /// number of angle steps the search needs.
    pub origin: Option<Point2f>,
    /// The part's natural 0° direction in the reference image, in radians.
    ///
    /// `0.0` (the default) keeps the model frame and the reference image's
    /// axes identical, which is what every model built before this field
    /// existed does. Set it to say "*this* direction in the reference image is
    /// the part's natural orientation": the model's points are rotated by
    /// `-reference_angle` about the origin at build time, so a found
    /// [`ShapeMatch::angle`](super::ShapeMatch::angle) then reads as the
    /// natural axis's orientation **in the scene**, and a
    /// [`model_frame_map`](super::ShapeMatch::model_frame_map) crop comes out
    /// canonically oriented rather than however the part happened to sit when
    /// it was taught.
    ///
    /// Nothing about *which* points enter the model changes — this rotates the
    /// frame they are expressed in, not the extraction. Read it back off the
    /// finished model with
    /// [`ShapeModel::reference_angle`](super::ShapeModel::reference_angle),
    /// and draw over the teach image with
    /// [`reference_geometry`](super::ShapeModel::reference_geometry), which
    /// undoes it.
    pub reference_angle: f32,
    /// Rotation range the model is intended to be found over, in radians.
    ///
    /// Given as `(min, max)` with `max > min`; values are **not** wrapped, so a
    /// range straddling ±π is expressed as e.g. `(3.0, 3.4)`.
    ///
    /// An infinite end sets no limit. A search over a range without a smallest angle
    /// is an error, so such a model needs [`ShapeSearchConfig::angle_range`], and it cannot be
    /// stored. A range of more
    /// than a turn is searched for one turn from its smallest angle.
    pub angle_range: (f32, f32),
    /// Uniform scale range the model is intended to be found over.
    ///
    /// An infinite end sets no limit. A search over a range without a largest scale is
    /// an error, so such a model needs [`ShapeSearchConfig::scale_range`], and it cannot be
    /// stored.
    pub scale_range: (f32, f32),
    /// Polarity semantics baked into the model.
    pub polarity: Polarity,
    /// Extraction effort: the edge detector, the pyramid and the point budget.
    pub tuning: ShapeModelTuning,
}

/// How a [`ShapeModel`](super::ShapeModel) is extracted, for
/// [`ShapeModelConfig`].
///
/// The defaults suit a part of a few hundred pixels taught from an 8-bit
/// image; `edge` is the field most often changed, to match the scene's blur.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeModelTuning {
    /// Largest number of pyramid levels. `None` is 5; more than 8 is taken as 8.
    ///
    /// Levels are added while the level still has at least `min_points_per_level` points and
    /// a radius of at least 6 px, so a model can have fewer:
    /// [`ShapeModel::num_levels`](super::ShapeModel::num_levels) is the number built.
    pub max_levels: Option<NonZeroUsize>,
    /// Edge detector configuration used at every pyramid level.
    pub edge: Edge2DConfig,
    // Invariant 3.
    /// Pre-filter applied before each pyramid decimation.
    ///
    /// Stored in the finished model, and the search reads it from there —
    /// model and scene must share the downsample kernel.
    /// [`PreSmooth::Binomial121`] is what keeps a fine-toothed contour alive at
    /// levels 3–4, where a plain box mean aliases it away.
    pub pre_smooth: PreSmooth,
    /// Maximum points per level; the excess is grid-decimated. `None` = unlimited.
    ///
    /// Decimation is always spatially uniform. Keeping the *strongest* `n`
    /// points instead would bias the score upward and break the
    /// `score ≈ 1 − occluded_fraction` property the `min_score` threshold rests
    /// on.
    pub max_points: Option<NonZeroUsize>,
    /// Automatic-level stopping threshold: a level with fewer points than this
    /// is not built. Below ~8 points a mean of dot products is noise.
    pub min_points_per_level: usize,
}

impl Default for ShapeModelConfig {
    fn default() -> Self {
        Self {
            min_contrast: Contrast::Raw(0.0),
            origin: None,
            reference_angle: 0.0,
            angle_range: (-core::f32::consts::PI, core::f32::consts::PI),
            scale_range: (1.0, 1.0),
            polarity: Polarity::default(),
            tuning: ShapeModelTuning::default(),
        }
    }
}

impl Default for ShapeModelTuning {
    fn default() -> Self {
        Self {
            max_levels: None,
            edge: Edge2DConfig::default(),
            pre_smooth: PreSmooth::None,
            max_points: NonZeroUsize::new(512),
            min_points_per_level: 8,
        }
    }
}

/// Parameters for a [`ShapeMatcher`](super::ShapeMatcher) search.
///
/// These eight fields describe **what you are looking for**. The knobs that
/// describe *how hard the search works* — step sizes, candidate budgets, the
/// greedy abort — live in [`ShapeSearchTuning`] under `tuning`, so the common
/// case stays `ShapeSearchConfig { min_score: Some(0.6), ..Default::default() }` and
/// nobody reaches for `max_candidates` before they have measured anything.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSearchConfig {
    /// Minimum score in `[0, 1]` for a match to be reported. `None` is no floor, the same as
    /// `Some(0.0)`: a pose with a negative score is never a match.
    ///
    /// A correct pose of a partly hidden part scores close to the visible share of its outline,
    /// so set this a little below the smallest share that should still be found.
    pub min_score: Option<f32>,
    /// Maximum number of instances to report. `None` = unlimited.
    pub max_matches: Option<NonZeroUsize>,
    /// A match is dropped when more than this share of its model points lie on the points of a
    /// better match. From 1 on nothing is dropped. Not negative.
    ///
    /// It is also dropped, as a second pose on the same part, when more than this share and more
    /// than half of the scene edges that it lies on are those of a better match.
    pub max_overlap: f32,
    /// Region, in level-0 image coordinates, the model's reference point may
    /// lie in. `None` searches the whole image. Its width and height must not be negative;
    /// 0 is a single column or row.
    pub roi: Option<Rect2f>,
    /// Rotation grid in radians, such as `(2.8, 3.5)` for 160° to 200°. `None` uses the range of
    /// the model.
    ///
    /// A model of a full turn, which is the default, can be searched over any range, and a range of
    /// a turn or more is every angle. The range of a narrower model is intersected with this one,
    /// without wrapping, and ranges that do not meet yield no matches. Local refinement can move beyond the grid.
    pub angle_range: Option<(f32, f32)>,
    /// Scale grid intersected with the model range; it must reach above 0. `None` uses the
    /// model range.
    /// Ranges that do not meet yield no matches. Local refinement can move beyond the grid.
    pub scale_range: Option<(f32, f32)>,
    /// Scene gradients weaker than this contribute nothing to the score.
    pub min_contrast: Contrast,
    /// Subpixel pose refinement mode.
    pub refinement: Refinement,
    /// Search effort: the knobs a working setup rarely touches.
    pub tuning: ShapeSearchTuning,
}

/// Advanced search knobs for [`ShapeSearchConfig`].
///
/// Every field here trades run time against the chance of missing a match that
/// `min_score` says should be reported. Defaults are what the benches and the
/// canend dataset were tuned on.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSearchTuning {
    /// Greedy early-termination strength.
    ///
    /// `0.0` uses a provably safe bound — it never rejects a pose that would
    /// have scored at least `min_score` — and is the exhaustive reference used
    /// in tests. `1.0` requires the running mean to stay above `min_score` at
    /// every step: fastest, but it will miss a match whose first-evaluated
    /// points happen to be the occluded ones. Other values are clamped to `0.0..=1.0`.
    pub greediness: f32,
    /// Level-0 angle step in radians; `None`, or a step that is not positive, derives it
    /// from the model radius.
    pub angle_step: Option<f32>,
    /// Level-0 relative scale step; `None`, or a step that is not positive, derives it
    /// from the model radius.
    pub scale_step: Option<f32>,
    /// Finest pyramid level to descend to. `0` is full resolution. A level the model does not
    /// have is taken as its coarsest.
    pub last_level: usize,
    /// Maximum candidates carried between pyramid levels. `0` carries all of them. When they
    /// lead to no match, the search tries the best of the others: a quarter as many, and at most
    /// 32. For a model of fewer than 24 points on its coarsest level it tries them every time,
    /// unless `max_matches` is 1 and a match scores 0.95 or more.
    pub max_candidates: usize,
    /// Optional lower score to admit grid poses to refinement. Defaults to
    /// [`ShapeSearchConfig::min_score`], which still gates every reported pose.
    /// Must lie in `[0, min_score]`. Lowering this threshold may fill the candidate budget sooner.
    pub proposal_min_score: Option<f32>,
    /// Multiplier applied to the proposal threshold above `last_level`.
    ///
    /// Coarse levels are box-downsampled without pre-smoothing, so a real match
    /// scores slightly lower there; this keeps it alive long enough to descend. Finite, and
    /// not negative.
    pub coarse_score_factor: f32,
}

impl Default for ShapeSearchConfig {
    fn default() -> Self {
        Self {
            min_score: Some(0.5),
            max_matches: NonZeroUsize::new(1),
            max_overlap: 0.5,
            roi: None,
            angle_range: None,
            scale_range: None,
            min_contrast: Contrast::Raw(10.0),
            refinement: Refinement::default(),
            tuning: ShapeSearchTuning::default(),
        }
    }
}

impl Default for ShapeSearchTuning {
    fn default() -> Self {
        Self {
            greediness: 0.9,
            angle_step: None,
            scale_step: None,
            last_level: 0,
            max_candidates: 128,
            proposal_min_score: None,
            coarse_score_factor: 0.9,
        }
    }
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;

    use super::{Polarity, Refinement, ShapeModelConfig, ShapeSearchConfig};
    use crate::Contrast;

    #[test]
    fn defaults_are_the_documented_ones() {
        let m = ShapeModelConfig::default();
        assert_eq!(m.tuning.max_levels, None);
        assert_eq!(m.tuning.max_points, NonZeroUsize::new(512));
        assert_eq!(m.polarity, Polarity::Match);
        assert_eq!(m.scale_range, (1.0, 1.0));
        assert_eq!(m.tuning.min_points_per_level, 8);
        assert_eq!(m.min_contrast, Contrast::Raw(0.0));

        let s = ShapeSearchConfig::default();
        assert_eq!(s.min_score, Some(0.5));
        assert_eq!(s.tuning.greediness, 0.9);
        assert_eq!(s.max_matches, NonZeroUsize::new(1));
        assert_eq!((s.max_overlap, s.tuning.coarse_score_factor), (0.5, 0.9));
        assert_eq!(s.refinement, Refinement::SingleFit);
        assert_eq!(s.tuning.last_level, 0);
        assert_eq!(s.min_contrast, Contrast::Raw(10.0));
    }
}
