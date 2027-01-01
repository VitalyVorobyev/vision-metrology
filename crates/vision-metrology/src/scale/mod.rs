//! Scale estimation for [`crate::matching`] — "estimate, then verify", not a
//! wider scan.
//!
//! **Experimental:** may change in any minor release ([what that means](crate#experimental)).
//!
//! # Why estimate instead of scanning wider
//!
//! `matching::ShapeSearchConfig::scale_range` already searches scale: a
//! discrete scan over evenly-spaced steps. Widening that range to cover an
//! unknown scale is **linear in how wide the range is** — `tests/accuracy.rs`'s
//! `scale_estimate_vs_scan_cost` row measures exactly how much (see there
//! for numbers).
//! When the scale is not unknown but merely *unmeasured* — a segmentable
//! part whose rough size is visible from its own silhouette, or a coarse
//! correlation against the taught patch — the right move is to spend a
//! small, constant amount of work estimating it once, rebuild the model at
//! that estimate with [`ShapeModel::resample_at`](crate::matching::ShapeModel::resample_at),
//! and search a **narrow** verification band around it. The search cost is
//! then independent of how far the true scale is from 1.0.
//!
//! Two independent estimators, because they need different things from the
//! scene:
//!
//! * [`estimate_scale_moments`] — segments an isolated blob (Otsu + CCL,
//!   `crate::segment`) and compares its spatial spread to the taught
//!   model's own. Needs a part that segments cleanly against its
//!   background; cheap (`O(roi area)`); works on **any**
//!   [`ShapeModel`](crate::matching::ShapeModel) — it reads the
//!   level-0 model points, which every model has.
//! * [`estimate_scale_logpolar`] — no segmentation required, but needs an
//!   approximate center and stored teach data
//!   ([`ShapeModel::teach_point_count`](crate::matching::ShapeModel::teach_point_count)
//!   `> 0`), which every model built by this crate carries; a model loaded
//!   from a format-3 document has none. Draws the model's own teach points
//!   and the scene's edges around the hint center into log-polar
//!   edge-density rasters (the geometry of [`crate::warp::Map::log_polar`]),
//!   and finds the scale (and, within a bounded margin, the rotation) as a
//!   translation via
//!   [`crate::corr`] ZNCC — the classic Fourier-Mellin trick, without an
//!   FFT.
//!
//! [`find_scale_invariant`] is the convenience that chains one estimator
//! (moments if a ROI hint is given, log-polar if only a center is), a
//! resample, and a narrow verify search.
//!
//! # `u8`-only, like `corr`
//!
//! Both estimators take `ImageView<'_, u8>`, matching this library's
//! established convention (`corr`, `segment::otsu_threshold`) rather than
//! adding a third `Pixel`-generic threshold/correlation implementation.
//! `find_scale_invariant` is `u8`-only for the same reason, even
//! though the `ShapeMatcher::find` verify step it ends with is generic —
//! call `resample_at` and `ShapeMatcher::find` directly for a `u16`/`f32`
//! scene.

mod invariant;
mod logpolar;
mod moments;

pub use invariant::{ScaleHint, ScaleInvariantConfig, find_scale_invariant};
pub use logpolar::{LogPolarScaleConfig, estimate_scale_logpolar};
pub use moments::{BlobPolarity, MomentScaleConfig, estimate_scale_moments};

/// One estimator's answer: an approximate scale, optionally a rotation, and
/// a confidence-ish score whose meaning is **not shared** between
/// estimators (documented per-function) — do not compare a moments score
/// against a log-polar score, or gate on one with a threshold tuned for the
/// other.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ScaleEstimate {
    /// Estimated scale, relative to the model's own taught scale (1.0 =
    /// same size as taught).
    pub scale: f32,
    /// Estimated rotation, radians, when the estimator measures one.
    /// [`estimate_scale_moments`] never does (`None`);
    /// [`estimate_scale_logpolar`] does within its configured angle margin.
    pub angle: Option<f32>,
    /// Estimator-specific confidence; see each function's own docs.
    pub score: f32,
}

#[cfg(test)]
mod parts {
    use crate::matching::{ShapeModel, ShapeModelBuilder, ShapeModelConfig};
    use vm_primitives::{Image, Rect2f};

    /// A bright disc whose edge covers its pixels in part, so that a fractional radius shows.
    pub fn disc(size: usize, cx: f32, cy: f32, r: f32) -> Image<u8> {
        Image::from_fn(size, size, |x, y| {
            let cover = r + 0.5 - (x as f32 - cx).hypot(y as f32 - cy);
            (25.0 + 205.0 * cover.clamp(0.0, 1.0)).round() as u8
        })
    }

    /// All of a square image but a rim of 4 px.
    pub fn whole(img: &Image<u8>) -> Rect2f {
        let side = img.width() as f32 - 8.0;
        Rect2f {
            x: 4.0,
            y: 4.0,
            width: side,
            height: side,
        }
    }

    pub fn taught(img: &Image<u8>) -> ShapeModel {
        ShapeModelBuilder::new()
            .build(img, whole(img), &ShapeModelConfig::default())
            .expect("model builds")
    }
}
