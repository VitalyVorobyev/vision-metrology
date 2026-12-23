//! [`CorrTemplate`] compiles a reference patch once; [`find`] / [`find_topk`]
//! search it in a scene via corrmatch's coarse-to-fine ZNCC/SSD matcher.

use core::num::NonZeroUsize;
use std::sync::Arc;

use vm_primitives::{AsImageView, Error, Point2f, Rect2f};

use super::adapter::{CorrPixel, contiguous, copy_bounds, corr_view, map_corr_err, rect_bounds};
use super::config::{CorrConfig, CorrMetric, CorrTemplateConfig};

/// Upper bound on pyramid levels. The matcher stops earlier for all but very large templates.
const MAX_LEVELS: usize = 6;

/// Rms distance that one angle step moves the template's pixels, in pixels of the level.
const ANGLE_STEP_PX: f64 = 2.0;

/// One reference patch, prepared for matching: its pyramid and, with
/// [`CorrTemplateConfig::rotation`], its renderings at every angle.
///
/// Build once with [`CorrTemplate::from_image`], reuse across many
/// [`find`]/[`find_topk`] calls. Its pixel type is that of the scenes it can be searched in.
pub struct CorrTemplate<P: CorrPixel = u8> {
    compiled: Arc<corrmatch::CompiledTemplate<P>>,
    rotation: bool,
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
    /// positive and finite, or the coarse one is smaller than the smallest.
    /// [`Error::Degenerate`] if all pixels of the patch are equal, or one is NaN or infinite.
    pub fn from_image(
        img: impl AsImageView<Pixel = P>,
        rect: Rect2f,
        cfg: &CorrTemplateConfig,
    ) -> Result<Self, Error> {
        let img = img.as_view();
        let (x0, y0, width, height) = rect_bounds(img.width(), img.height(), rect)?;
        let pixels = copy_bounds(&img, x0, y0, width, height);
        let template = corrmatch::Template::new(pixels, width, height).map_err(map_corr_err)?;
        let max_levels = cfg.max_levels.map_or(MAX_LEVELS, NonZeroUsize::get);
        let mut compile = corrmatch::CompileConfig::default().with_max_levels(max_levels);
        let mut compiled = template.compile(&compile).map_err(map_corr_err)?;
        if cfg.rotation {
            // The coarsest level is known only now: low contrast can end the pyramid early.
            let min_step = cfg.tuning.min_angle_step_deg;
            let coarse_step = cfg.tuning.coarse_angle_step_deg.unwrap_or_else(|| {
                coarse_angle_step_deg(width, height, compiled.num_levels()).max(min_step)
            });
            compile.rotation = Some(
                corrmatch::RotationSearch::default()
                    .with_coarse_step_deg(coarse_step)
                    .with_min_step_deg(min_step),
            );
            compiled = template.compile(&compile).map_err(map_corr_err)?;
        }
        Ok(Self {
            compiled: Arc::new(compiled),
            rotation: cfg.rotation,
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

    fn matcher(&self, cfg: &CorrConfig) -> Result<corrmatch::Matcher<P>, Error> {
        let cfg = match_config(cfg, self.rotation)?;
        corrmatch::Matcher::new(Arc::clone(&self.compiled), cfg).map_err(map_corr_err)
    }

    fn to_match(m: &corrmatch::Match) -> CorrMatch {
        CorrMatch {
            position: Point2f::new(m.center_x, m.center_y),
            angle: m.angle_deg.to_radians(),
            score: m.score,
        }
    }
}

/// The angle step at the coarsest of `levels` levels at which the pixels of a `width x height`
/// template move by [`ANGLE_STEP_PX`] or a little less. A quarter turn at most.
fn coarse_angle_step_deg(width: usize, height: usize, levels: usize) -> f32 {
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
/// Not [`ShapeMatch`](crate::matching::ShapeMatch): `score` is a raw
/// correlation coefficient (or negative squared difference), not an occlusion-robust
/// `1 - occluded_fraction`, and there is no scale: the search assumes the
/// template's own size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrMatch {
    /// Template centre in scene, level-0 pixel-centre coordinates.
    pub position: Point2f,
    /// Rotation, radians. Zero unless the search enabled rotation. Same
    /// sign convention as
    /// [`ShapeMatch::angle`](crate::matching::ShapeMatch::angle).
    pub angle: f32,
    /// Correlation score: ZNCC in `[-1, 1]` (higher is better), or the
    /// negative mean squared difference per pixel (0 is perfect).
    pub score: f32,
}

fn match_config(
    cfg: &CorrConfig,
    template_rotation: bool,
) -> Result<corrmatch::MatchConfig, Error> {
    if cfg.rotation && !template_rotation {
        return Err(Error::InvalidConfig(
            "corr: rotation search requires a CorrTemplate compiled with CorrTemplateConfig { rotation: true, .. }",
        ));
    }
    let mut mc = corrmatch::MatchConfig::default();
    mc.metric = match cfg.metric {
        CorrMetric::Zncc => corrmatch::Metric::Zncc,
        CorrMetric::Ssd => corrmatch::Metric::Ssd,
    };
    if template_rotation && !cfg.rotation {
        mc.angles = Some(corrmatch::AngleRange::new(0.0, 0.0));
    }
    mc.min_score = cfg.min_score;
    mc.beam_width = cfg.tuning.beam_width;
    mc.roi_radius = cfg.tuning.roi_radius;
    mc.min_distance = cfg.tuning.min_distance;
    mc.min_variance = cfg.tuning.min_var_i;
    Ok(mc)
}

/// Finds `template`'s best match in `scene`.
///
/// # A match can be lost
/// The search starts on a coarse level of the pyramid and follows only the best places down.
/// On synthetic texture blurred by 0.7 to 4 px, with nothing in the scene that resembles the
/// template, it finds every exact copy of a template of 31 to 256 px, turned by any angle or
/// not, and 98 of 100 turned copies at 24 px. Smaller templates are not measured.
///
/// Where the scene resembles the template, the true place may not be among the best on the
/// coarse level, and the result is another place with a lower score. In scenes that repeat
/// the template's own pattern, with another texture on it, 85 to 100 of 100 exact copies
/// were found, depending on the size, and 51 to 98 of 100 turned ones. A
/// [`beam_width`](super::CorrSearchTuning::beam_width) of 64 found 88 or more of 100 at 48 to
/// 128 px, at up to 2 times the time with rotation and 4 times without.
/// [`max_levels: 1`](super::CorrTemplateConfig::max_levels) searches at full resolution and
/// found every upright copy, at 90 to 500 times the time.
///
/// # Small templates are slow in large images
/// The coarsest level keeps the template's shorter side at 12 px or more. A template under
/// 24 px is searched at full resolution, one under 48 px at half and one under 96 px at a
/// quarter. So a side a little above such a limit is much faster than one a little below:
/// with rotation, 48 px took 1/20 of the time of 47 px, and 24 px the same of 23 px. The time
/// grows with the area of the scene: pass a crop if you can.
///
/// # Errors
/// [`Error::InvalidConfig`] if `cfg.rotation` is set on a template compiled
/// without rotation support, `cfg.min_score` is not finite, or a
/// [tuning value](super::CorrSearchTuning) is out of its range.
/// [`Error::Degenerate`] if no match is found, as in a `scene` smaller than the template, or
/// none reaches `cfg.min_score`, or a pixel of `scene` is NaN or infinite.
pub fn find<P: CorrPixel>(
    template: &CorrTemplate<P>,
    scene: impl AsImageView<Pixel = P>,
    cfg: &CorrConfig,
) -> Result<CorrMatch, Error> {
    Ok(find_topk(template, scene, 1, cfg)?[0])
}

/// Finds up to `k` matches in `scene`, best score first.
///
/// Copies can be lost, and small templates are slow in large images, as for [`find`]. Fewer
/// than `k` come back when fewer are found.
///
/// # Errors
/// Same as [`find`]: no match at or above `cfg.min_score` is an
/// [`Error::Degenerate`], not an empty list. `k = 0` gives an empty list.
pub fn find_topk<P: CorrPixel>(
    template: &CorrTemplate<P>,
    scene: impl AsImageView<Pixel = P>,
    k: usize,
    cfg: &CorrConfig,
) -> Result<Vec<CorrMatch>, Error> {
    let scene = scene.as_view();
    let matcher = template.matcher(cfg)?;
    let pixels = contiguous(&scene);
    let view = corr_view(&pixels, scene.width(), scene.height())?;
    let matches = matcher.top_matches(view, k).map_err(map_corr_err)?;
    if matches.is_empty() && k > 0 {
        return Err(Error::Degenerate(
            "corr: no match, or none that reaches min_score",
        ));
    }
    Ok(matches.iter().map(CorrTemplate::<P>::to_match).collect())
}
