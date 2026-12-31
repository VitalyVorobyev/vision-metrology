//! Configuration for `corr`: template compilation, search, and displacement.

use core::num::NonZeroUsize;

use vm_primitives::Rect2f;

/// How a [`CorrTemplate`](super::CorrTemplate) is prepared.
///
/// Whether the template can be turned, and how many pyramid levels the search has, is
/// decided here once, because it changes what is prepared.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrTemplateConfig {
    /// Prepare the template at every angle, so that a search can enable rotation.
    ///
    /// Takes longer and more memory. Without it,
    /// [`CorrConfig::rotation = true`](CorrConfig::rotation) fails with
    /// [`Error::InvalidConfig`](vm_primitives::Error::InvalidConfig).
    pub rotation: bool,
    /// Largest number of pyramid levels, full resolution included. `None` = as many as
    /// keep the template's shorter side at 12 px or more and its contrast visible, up to 6.
    /// A number never adds levels to that.
    ///
    /// Fewer levels lose fewer matches and take much longer: each level less makes the
    /// first scan about 16 times as long, and 32 times with rotation.
    pub max_levels: Option<NonZeroUsize>,
    /// Advanced knobs, only used when `rotation` is `true`.
    pub tuning: CorrTemplateTuning,
}

impl Default for CorrTemplateConfig {
    fn default() -> Self {
        Self {
            rotation: true,
            max_levels: None,
            tuning: CorrTemplateTuning::default(),
        }
    }
}

/// Advanced [`CorrTemplateConfig`] knobs: the angles that are tried. A working setup rarely
/// touches these.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrTemplateTuning {
    /// Step between the angles tried at the coarsest pyramid level, in radians, at most π. It is
    /// halved at each finer level. `None` = chosen from the template's size there, so that one step
    /// moves its pixels by about the same distance whatever the size.
    pub coarse_angle_step: Option<f32>,
    /// Smallest angle step, in radians. 0.5 degrees by default. The result is interpolated between steps.
    pub min_angle_step: f32,
}

impl Default for CorrTemplateTuning {
    fn default() -> Self {
        Self {
            coarse_angle_step: None,
            min_angle_step: 0.5f32.to_radians(),
        }
    }
}

/// Matching metric.
///
/// `Zncc` (zero-mean normalized cross-correlation, roughly `[-1, 1]`) is
/// robust to illumination offset/gain and is the default. `Ssd` (reported
/// as the negative mean squared difference per pixel, so 0 is a perfect match and
/// higher is still better) assumes matched brightness and contrast between template
/// and scene. It is in squared grey levels, so its values depend on the pixel type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CorrMetric {
    /// Zero-mean normalized cross-correlation.
    #[default]
    Zncc,
    /// Mean squared difference per pixel, reported as its negative.
    Ssd,
}

impl CorrMetric {
    /// Whether `floor` is a score that this metric can give.
    pub(super) fn can_reach(self, floor: f32) -> bool {
        match self {
            Self::Zncc => (-1.0..=1.0).contains(&floor),
            Self::Ssd => floor.is_finite() && floor <= 0.0,
        }
    }
}

/// Parameters for one [`find`](super::find) / [`find_topk`](super::find_topk) search.
///
/// The default is translation-only (`rotation: false`): enable rotation deliberately once
/// the template is compiled to support it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CorrConfig {
    /// Search rotation. Requires a [`CorrTemplate`](super::CorrTemplate)
    /// compiled with [`CorrTemplateConfig::rotation`] `= true`.
    pub rotation: bool,
    /// Matching metric.
    pub metric: CorrMetric,
    /// Minimum score to accept, in the units of `metric`: from -1 to 1 for `Zncc`, and finite
    /// and at most 0 for `Ssd`. `None` = no floor: report whatever scores highest. It applies
    /// to the score that a match reports, not to the coarse levels of the search.
    pub min_score: Option<f32>,
    /// Search effort: the knobs a working setup rarely touches.
    pub tuning: CorrSearchTuning,
}

/// Advanced [`CorrConfig`] knobs: how hard the search works.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrSearchTuning {
    /// Candidates followed from one pyramid level to the next; at least 1. The coarsest level,
    /// where scores say least, passes on four times as many. A larger number loses fewer
    /// matches and takes longer.
    ///
    /// `None` = automatic: 8, and a second search with 256 if the first is in doubt. It is
    /// when it finds fewer matches than asked for, when the last of them is below
    /// [`CorrConfig::min_score`], or when that one scores less than 0.05 above the next best
    /// place. For `Ssd` the 0.05 is converted with the template's contrast. So a scene without
    /// the target is mostly searched twice.
    ///
    /// `Some(n)` is one search with exactly `n`, or with the number of matches asked for if
    /// that is larger.
    pub beam_width: Option<usize>,
    /// How far around a candidate each finer level searches, in pixels of that level; at
    /// least 1.
    pub roi_radius: usize,
    /// Two matches no farther apart than this along both axes, in pixels, are one object,
    /// and the better one is kept. `None` = a quarter of the template's shorter side.
    pub min_distance: Option<usize>,
    /// Windows of the scene whose grey-level variance is not above this are skipped;
    /// ignored for the `Ssd` metric. In squared grey levels of the pixel type. `None` =
    /// those with less than 1/10000 of the template's contrast, whatever the unit of the
    /// pixels.
    pub min_var_i: Option<f32>,
}

impl Default for CorrSearchTuning {
    fn default() -> Self {
        Self {
            beam_width: None,
            roi_radius: 4,
            min_distance: None,
            min_var_i: None,
        }
    }
}

/// Subpixel refinement stage for [`displacement`](super::displacement).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refine {
    /// Report the peak of a quadratic surface through the correlation scores around the best
    /// pixel, fitted twice.
    ///
    /// It is for texture with a period under about 3 px, where
    /// [`LucasKanade`](Self::LucasKanade) may not converge, and is as good up to about 5 px
    /// if the texture has no direction. On coarser texture it is less accurate, above all where
    /// that is fine in one slanted direction and coarse in the other.
    None,
    /// Follow stage 1 with translation-only inverse-compositional
    /// Lucas-Kanade, from the peak of the correlation scores. It fits a gain and an
    /// offset along with the shift, so a uniform change of brightness or
    /// contrast between the images does not move the result. A brightness
    /// ramp across the window does.
    LucasKanade {
        /// Iteration count. After three, the shift is within 0.01 px of the
        /// converged one on texture blurred by 0.5 px or more, in a 32 px
        /// window. Sharper texture takes a few more. Stripes with a period
        /// under about 3 px may not converge at all: use [`Refine::None`]
        /// for them. The normal matrix is
        /// built once from the template's own gradient
        /// (inverse-compositional), so each extra iteration costs one
        /// resample of the window, no more.
        iters: u32,
    },
}

impl Default for Refine {
    /// `LucasKanade { iters: 3 }`.
    /// Enum derive(Default) requires a unit default variant, which
    /// `LucasKanade`'s payload rules out, hence the manual impl.
    fn default() -> Self {
        Refine::LucasKanade { iters: 3 }
    }
}

/// Parameters for [`displacement`](super::displacement).
#[derive(Debug, Clone, PartialEq)]
pub struct DisplacementConfig {
    /// Window in `prev` to track, level-0 pixel coordinates. What lies outside `prev` is cut
    /// off.
    pub window: Rect2f,
    /// Search radius `(x, y)` in `curr`, in pixels, around the window's
    /// position in `prev`: the largest shift accepted, rounded to whole
    /// pixels. Content that moved further gives the status
    /// [`SearchBoundary`](super::DisplacementStatus::SearchBoundary) or
    /// [`LowScore`](super::DisplacementStatus::LowScore). A radius
    /// larger than the image searches the whole image; 0 holds that axis at a
    /// shift of 0; a negative radius is an
    /// [`Error::InvalidConfig`](vm_primitives::Error::InvalidConfig).
    pub search: (i32, i32),
    /// Subpixel refinement stage.
    pub refine: Refine,
    /// Minimum stage-1 ZNCC to accept, from -1 to 1. Below it, the status is
    /// [`LowScore`](super::DisplacementStatus::LowScore). `None` = no floor.
    pub min_score: Option<f32>,
}

impl Default for DisplacementConfig {
    fn default() -> Self {
        Self {
            // No sensible default window exists — callers must set one; a
            // zero-sized rect fails validation with a clear error rather
            // than silently tracking an arbitrary 1x1 corner.
            window: Rect2f::default(),
            search: (12, 12),
            refine: Refine::default(),
            min_score: Some(0.5),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_the_documented_ones() {
        let t = CorrTemplateConfig::default();
        assert!(t.rotation);
        assert_eq!(t.max_levels, None);
        assert_eq!(t.tuning.coarse_angle_step, None);
        assert_eq!(t.tuning.min_angle_step, 0.5f32.to_radians());

        let c = CorrConfig::default();
        assert!(!c.rotation);
        assert_eq!(c.metric, CorrMetric::Zncc);
        assert_eq!(c.min_score, None);
        assert_eq!(c.tuning.beam_width, None);
        assert_eq!(c.tuning.min_var_i, None);

        let d = DisplacementConfig::default();
        assert_eq!(d.search, (12, 12));
        assert_eq!(d.refine, Refine::LucasKanade { iters: 3 });
        assert_eq!(d.min_score, Some(0.5));
    }
}
