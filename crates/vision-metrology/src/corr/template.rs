//! [`CorrTemplate`] compiles a reference patch once; [`find`] / [`find_topk`]
//! search it in a scene via corrmatch's coarse-to-fine ZNCC/SSD matcher.

use core::num::NonZeroUsize;
use std::f32::consts::PI;
use std::sync::Arc;

use nalgebra::Matrix3;
use vm_primitives::{AsImageView, Error, ImageView, Pixel, Point2f, Rect2f, wrap_angle};

use super::adapter::{CorrPixel, contiguous, copy_bounds, corr_view, map_corr_err, rect_bounds};
use super::config::{CorrConfig, CorrMetric, CorrTemplateConfig, CorrTemplateTuning};
use super::subpixel::{Free, Placement, Refiner};

/// Upper bound on pyramid levels. The matcher stops earlier for all but very large templates.
const MAX_LEVELS: usize = 6;

/// Rms distance that one angle step moves the template's pixels, in pixels of the level.
const ANGLE_STEP_PX: f64 = 2.0;

/// The automatic beam: a narrow search, and a wide one where the narrow one is in doubt.
const NARROW_BEAM: usize = 8;
const WIDE_BEAM: usize = 256;
/// The last match asked for has to lead the next place by this much, as a ZNCC.
const MIN_LEAD: f32 = 0.05;

/// The automatic variance floor, as a share of the template's variance: windows with less than
/// 1/10000 of its contrast are skipped.
pub(super) const MIN_VARIANCE_RATIO: f64 = 1e-8;

/// Steps of Lucas-Kanade for every match, as in `displacement`'s default. On reduced photographs
/// 9 of 10 matches were then within 0.001 px of the converged pose, and more steps gave no smaller
/// error.
const REFINE_ITERS: u32 = 3;

/// One reference patch, prepared for matching: its pyramid and, with
/// [`CorrTemplateConfig::rotation`], its renderings at every angle.
///
/// Build once with [`CorrTemplate::from_image`], reuse across many
/// [`find`]/[`find_topk`] calls. Its pixel type is that of the scenes it can be searched in.
pub struct CorrTemplate<P: CorrPixel = u8> {
    compiled: Arc<corrmatch::CompiledTemplate<P>>,
    refiner: Refiner,
    rotation: bool,
    /// Of the patch's pixels, in squared grey levels.
    variance: f64,
}

impl<P: CorrPixel> std::fmt::Debug for CorrTemplate<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CorrTemplate")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("rotation", &self.rotation)
            .finish_non_exhaustive()
    }
}

impl<P: CorrPixel> CorrTemplate<P> {
    /// Compiles a reference patch: `rect` (rounded to whole pixels, clamped to `img`)
    /// taken out of `img`.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] if `rect` does not overlap `img`, or an angle step is not
    /// in (0, π], or the coarse one is smaller than the smallest.
    /// [`Error::Degenerate`] if all pixels of the patch are equal, or one is NaN or infinite.
    pub fn from_image(
        img: impl AsImageView<Pixel = P>,
        rect: Rect2f,
        cfg: &CorrTemplateConfig,
    ) -> Result<Self, Error> {
        let img = img.as_view();
        let (x0, y0, width, height) = rect_bounds(img.width(), img.height(), rect)?;
        let pixels = copy_bounds(&img, x0, y0, width, height);
        let variance = variance(&pixels);
        let refiner = Refiner::new(&pixels, (width, height), variance);
        let template = corrmatch::Template::new(pixels, width, height).map_err(map_corr_err)?;
        let max_levels = cfg.max_levels.map_or(MAX_LEVELS, NonZeroUsize::get);
        let mut compile = corrmatch::CompileConfig::default().with_max_levels(max_levels);
        let mut compiled = template.compile(&compile).map_err(map_corr_err)?;
        if cfg.rotation {
            // The coarsest level is known only now: low contrast can end the pyramid early.
            let CorrTemplateTuning {
                coarse_angle_step,
                min_angle_step,
            } = cfg.tuning;
            let is_step = |step: f32| step > 0.0 && step <= PI;
            if !is_step(min_angle_step) {
                return Err(Error::InvalidConfig(
                    "corr: min_angle_step must be in (0, pi] radians",
                ));
            }
            if !coarse_angle_step.is_none_or(is_step) {
                return Err(Error::InvalidConfig(
                    "corr: coarse_angle_step must be in (0, pi] radians",
                ));
            }
            let min_step = min_angle_step.to_degrees();
            let coarse_step = coarse_angle_step.map_or_else(
                || automatic_coarse_step_deg(width, height, compiled.num_levels()).max(min_step),
                f32::to_degrees,
            );
            compile.rotation = Some(
                corrmatch::RotationSearch::default()
                    .with_coarse_step_deg(coarse_step)
                    .with_min_step_deg(min_step),
            );
            compiled = template.compile(&compile).map_err(map_corr_err)?;
        }
        Ok(Self {
            compiled: Arc::new(compiled),
            refiner,
            rotation: cfg.rotation,
            variance,
        })
    }

    /// Template width in pixels, as compiled (the rounded `rect`).
    pub fn width(&self) -> usize {
        self.compiled.width()
    }

    /// Template height in pixels, as compiled (the rounded `rect`).
    pub fn height(&self) -> usize {
        self.compiled.height()
    }

    /// Whether this template was compiled with rotation support.
    pub fn is_rotated(&self) -> bool {
        self.rotation
    }

    /// Up to `k` matches with one beam, whatever their scores.
    fn search(
        &self,
        scene: corrmatch::ImageView<'_, P>,
        k: usize,
        beam: usize,
        cfg: &CorrConfig,
    ) -> Result<Vec<corrmatch::Match>, Error> {
        let mut engine = match_config(cfg, self)?;
        engine.beam_width = beam;
        corrmatch::Matcher::new(Arc::clone(&self.compiled), engine)
            .and_then(|matcher| matcher.top_matches(scene, k))
            .map_err(map_corr_err)
    }

    /// Up to `k` matches, whatever their scores: from a narrow beam where they stand out, else
    /// from a wide one.
    fn search_automatic(
        &self,
        scene: corrmatch::ImageView<'_, P>,
        k: usize,
        cfg: &CorrConfig,
    ) -> Result<Vec<corrmatch::Match>, Error> {
        // One more than asked for: the best place that is not in the result.
        let more = k.saturating_add(1);
        let mut found = self.search(scene, more, NARROW_BEAM, cfg)?;
        // A beam is never narrower than the matches asked for. An upright search on one level
        // has already seen every place.
        let wider_sees_more = more < WIDE_BEAM && (cfg.rotation || self.compiled.num_levels() > 1);
        if wider_sees_more && !self.stands_out(&found, k, cfg) {
            found = self.search(scene, more, WIDE_BEAM, cfg)?;
        }
        found.truncate(k);
        Ok(found)
    }

    /// Whether `found`, of a search for `k + 1`, holds `k` matches that reach the floor and
    /// lead the next place clearly.
    fn stands_out(&self, found: &[corrmatch::Match], k: usize, cfg: &CorrConfig) -> bool {
        let Some(last) = k.checked_sub(1).and_then(|last| found.get(last)) else {
            return false;
        };
        let as_zncc = |score: f32| match cfg.metric {
            CorrMetric::Zncc => score,
            // What the ZNCC is at this difference, if mean and contrast agree.
            CorrMetric::Ssd => (1.0 + f64::from(score) / (2.0 * self.variance)) as f32,
        };
        let lead = found.get(k).map_or(f32::INFINITY, |next| {
            as_zncc(last.score) - as_zncc(next.score)
        });
        reaches_floor(last.score, cfg) && lead >= MIN_LEAD
    }

    /// The match at its subpixel pose. The engine only finds the pixel: its own fit is off.
    fn refined(&self, scene: &ImageView<'_, P>, m: &corrmatch::Match, turn: bool) -> CorrMatch {
        let at = Placement {
            origin: (m.x.round() as i64, m.y.round() as i64),
            angle: f64::from(m.angle_deg).to_radians(),
        };
        let free = Free {
            x: true,
            y: true,
            angle: turn,
        };
        let refined = self.refiner.refine(scene, at, free, REFINE_ITERS);
        let offset = refined.offset;
        let centre = |first: i64, size: usize, offset: f64| {
            (first as f64 + 0.5 * (size as f64 - 1.0) + offset) as f32
        };
        CorrMatch {
            position: Point2f::new(
                centre(at.origin.0, self.width(), offset.x),
                centre(at.origin.1, self.height(), offset.y),
            ),
            angle: wrap_angle((at.angle + offset.angle) as f32),
            score: m.score,
            covariance: Some(refined.covariance),
            fixed: refined.fixed && refined.settled,
        }
    }
}

/// The angle step at the coarsest of `levels` levels at which the pixels of a `width x height`
/// template move by [`ANGLE_STEP_PX`] or a little less. A quarter turn at most.
fn automatic_coarse_step_deg(width: usize, height: usize, levels: usize) -> f32 {
    // The rms distance of a rectangle's points from its centre.
    let rms = ((width as f64).powi(2) + (height as f64).powi(2)).sqrt() / 12f64.sqrt();
    let rms = rms / f64::from(1u32 << (levels - 1));
    let step = (ANGLE_STEP_PX / rms).to_degrees().min(90.0);
    // The matcher counts from -180 degrees. A whole number of steps to 0 means that an upright
    // copy is tried at its own angle.
    (180.0 / (180.0 / step).ceil()) as f32
}

/// One match: the template's **centre** in scene coordinates, its rotation,
/// and a correlation score.
///
/// The pose is measured to a fraction of a pixel, and the score belongs to the search before
/// that: see [`find`].
///
/// Not [`ShapeMatch`](crate::matching::ShapeMatch): `score` is a raw
/// correlation coefficient (or negative squared difference), not an occlusion-robust
/// `1 - occluded_fraction`, and there is no scale: the search assumes the
/// template's own size.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CorrMatch {
    /// Template centre in scene, level-0 pixel-centre coordinates.
    pub position: Point2f,
    /// Rotation, radians. Zero unless the search enabled rotation. Same
    /// sign convention as
    /// [`ShapeMatch::angle`](crate::matching::ShapeMatch::angle).
    pub angle: f32,
    /// Correlation score: ZNCC in `[-1, 1]` (higher is better), or the
    /// negative mean squared difference per pixel (0 is perfect). It is that of the template on
    /// the best whole pixel, at the best angle that the search tried, and not at `position`.
    pub score: f32,
    /// Covariance of `position` (px) and `angle` (radians), in that order, in the frame of the
    /// scene. The row and column of the angle are 0 without a rotation search. `None` only for a
    /// match made by [`new`](Self::new).
    ///
    /// It is what the noise in the two images does to the pose, from what the fit leaves over,
    /// and the interpolation between the pixels. It does not cover a place that the search took
    /// wrongly.
    pub covariance: Option<Matrix3<f64>>,
    /// Whether the scene fixes the pose in every direction: its standard deviation is at most
    /// 0.15 px in each, a turn counted as the rms movement of the template's pixels. It is `false`
    /// on a straight edge or stripes, along which `position` is arbitrary, however high the
    /// score, on a round template that is searched turned, and on texture too weak for the noise.
    /// The eigenvector of `covariance` with the largest eigenvalue is the loose direction.
    ///
    /// It can be `true` all the same on an edge that no lens blurred (a Gaussian of less than
    /// 0.3 px) or that is drawn without noise. The rounding of an 8-bit image is allowed for, but
    /// an `f32` image does not show that it was rounded unless its values are whole. A part that
    /// looks the same after some turn, such as a square, matches at any of these turns, and is
    /// fixed at each.
    pub fixed: bool,
}

impl CorrMatch {
    /// A match from its stored values, or one made up for a test. The arguments are the
    /// fields, and nothing is checked.
    pub fn new(position: Point2f, angle: f32, score: f32) -> Self {
        Self {
            position,
            angle,
            score,
            covariance: None,
            fixed: true,
        }
    }
}

fn reaches_floor(score: f32, cfg: &CorrConfig) -> bool {
    cfg.min_score.is_none_or(|floor| score >= floor)
}

/// The engine's settings but for the beam. The floor is applied by the caller.
fn match_config<P: CorrPixel>(
    cfg: &CorrConfig,
    template: &CorrTemplate<P>,
) -> Result<corrmatch::MatchConfig, Error> {
    if cfg.rotation && !template.rotation {
        return Err(Error::InvalidConfig(
            "corr: rotation search requires a CorrTemplate compiled with CorrTemplateConfig { rotation: true, .. }",
        ));
    }
    if cfg
        .min_score
        .is_some_and(|floor| !cfg.metric.can_reach(floor))
    {
        return Err(Error::InvalidConfig(
            "corr: min_score must be in [-1, 1] for Zncc, and finite and at most 0 for Ssd",
        ));
    }
    let mut mc = corrmatch::MatchConfig::default();
    // `CorrTemplate::refined` measures the pose.
    mc.least_squares = false;
    mc.metric = match cfg.metric {
        CorrMetric::Zncc => corrmatch::Metric::Zncc,
        CorrMetric::Ssd => corrmatch::Metric::Ssd,
    };
    if template.rotation && !cfg.rotation {
        mc.angles = Some(corrmatch::AngleRange::new(0.0, 0.0));
    }
    mc.roi_radius = cfg.tuning.roi_radius;
    mc.min_distance = cfg.tuning.min_distance;
    mc.min_variance = cfg
        .tuning
        .min_var_i
        .unwrap_or((MIN_VARIANCE_RATIO * template.variance) as f32);
    Ok(mc)
}

/// Population variance, in two passes: small contrast on a large offset keeps its digits.
pub(super) fn variance<P: CorrPixel>(pixels: &[P]) -> f64 {
    let values = || pixels.iter().map(|v| f64::from(Pixel::to_f32(*v)));
    let n = pixels.len() as f64;
    let mean = values().sum::<f64>() / n;
    values().map(|v| (v - mean).powi(2)).sum::<f64>() / n
}

/// Whether the largest pixel leaves no digits for a contrast of `variance` in sums of squares
/// over the scene. Nothing can be found then, also where the template is.
pub(super) fn swamps<P: CorrPixel>(pixels: &[P], variance: f64) -> bool {
    let largest = pixels
        .iter()
        .map(|v| f64::from(Pixel::to_f32(*v)).abs())
        .fold(0.0, f64::max);
    largest.powi(2) * f64::EPSILON > variance
}

/// Finds `template`'s best match in `scene`, or `None` when nothing reaches
/// [`CorrConfig::min_score`] or the scene is smaller than the template.
///
/// # The result is the best place found
/// It is not proof that the target is there: a scene without it gives some other place. Set
/// [`CorrConfig::min_score`], and compare the score with the next best place, by asking
/// [`find_topk`] for one match more than you expect. If the two scores are close, the scene
/// holds several places like the template, or the target is missing.
///
/// This does not check the angle. A template that differs from its turned self only in a small
/// detail can come back at the right place with the wrong angle, such as half a turn, at a
/// high score. Check the detail itself, for example with a caliper.
///
/// # The pose
/// The position and, with a rotation search, the angle are refined from the best whole pixel by
/// a fit of the template's grey values, together with one gain and one offset, also with
/// [`CorrMetric::Ssd`]. For a 64 px template on synthetic texture with 1 grey level of
/// noise the bias is at most 0.012 px and 0.006 degrees.
///
/// Two things make it less accurate. Light that changes unevenly over the template, such as a
/// ramp as strong as its texture, moves the position, by up to half a pixel on slanted texture.
/// Texture that is all finer than a period of about 3 px gives errors of 0.1 to 0.2 px.
///
/// Texture in one direction only, such as a straight edge or parallel lines, fixes the
/// position across it and not along it. The score is as high, and the position along the
/// texture is arbitrary.
///
/// The score is the one of the search: that of the whole pixel and not of the refined pose. A
/// copy that lies half a pixel off scores a little lower than one on a whole pixel, most on fine
/// texture.
///
/// # A match can be lost
/// The search starts on a coarse level of the pyramid and follows only the best places down.
/// Where the scene resembles the template, the true place may not be among them, and the
/// result is another place with a lower score. By default the search is therefore repeated,
/// with more places, when the result is in doubt: see
/// [`beam_width`](super::CorrSearchTuning::beam_width).
///
/// On synthetic texture blurred by 0.7 to 4 px, with nothing in the scene that resembles the
/// template, it finds every upright copy of a template of 24 to 256 px, and at least 99 of 100
/// turned ones. In scenes that repeat the template's own pattern, with another texture on it,
/// it finds 98 of 100 upright copies, and 91 of 100 turned ones, or more, depending on the size.
/// The hardest are turned templates of 24 px with fine texture: about half are found.
/// Templates under 24 px are not measured.
///
/// [`max_levels: 1`](super::CorrTemplateConfig::max_levels) searches at full resolution. It
/// loses the fewest and is by far the slowest.
///
/// # Small templates are slow in large images
/// The coarsest level keeps the template's shorter side at 12 px or more. A template under
/// 24 px is searched at full resolution, one under 48 px at half and one under 96 px at a
/// quarter. So a side a little above such a limit is much faster than one a little below:
/// with rotation, 48 px took 1/15 of the time of 47 px, and 24 px 1/19 of that of 23 px. The
/// time grows with the area of the scene: pass a crop if you can.
///
/// A result in doubt, as in a scene without the target, takes longer: 2 to 5 times for a
/// template under 96 px, and 12 to 28 times for a larger one, whose first search is quick.
///
/// # Errors
/// [`Error::InvalidConfig`] if `cfg.rotation` is set on a template compiled
/// without rotation support, `cfg.min_score` is not a score that its metric can give, or a
/// [tuning value](super::CorrSearchTuning) is out of its range.
/// [`Error::Degenerate`] if a pixel of `scene` is NaN or infinite, or if nothing is found and
/// one is so large that the template's contrast is lost next to it.
pub fn find<P: CorrPixel>(
    scene: impl AsImageView<Pixel = P>,
    template: &CorrTemplate<P>,
    cfg: &CorrConfig,
) -> Result<Option<CorrMatch>, Error> {
    Ok(find_topk(scene, template, 1, cfg)?.pop())
}

/// Finds up to `k` matches in `scene`, best score first.
///
/// Copies can be lost, and small templates are slow in large images, as for [`find`]. Fewer
/// than `k` come back when fewer are found, and an empty list when none is.
///
/// # Errors
/// Same as [`find`].
pub fn find_topk<P: CorrPixel>(
    scene: impl AsImageView<Pixel = P>,
    template: &CorrTemplate<P>,
    k: usize,
    cfg: &CorrConfig,
) -> Result<Vec<CorrMatch>, Error> {
    let scene = scene.as_view();
    match_config(cfg, template)?;
    if scene.width() == 0 || scene.height() == 0 {
        return Ok(Vec::new());
    }
    let pixels = contiguous(&scene);
    let view = corr_view(&pixels, scene.width(), scene.height())?;
    let mut matches = match cfg.tuning.beam_width {
        Some(beam) => template.search(view, k, beam, cfg)?,
        None => template.search_automatic(view, k, cfg)?,
    };
    matches.retain(|m| reaches_floor(m.score, cfg));
    if matches.is_empty() && k > 0 && swamps(&pixels, template.variance) {
        return Err(Error::Degenerate(
            "corr: a pixel of the scene is too large next to the template's contrast",
        ));
    }
    Ok(matches
        .iter()
        .map(|m| template.refined(&scene, m, cfg.rotation))
        .collect())
}
