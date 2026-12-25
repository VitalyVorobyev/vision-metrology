//! [`find_scale_invariant`]: estimate once, [`ShapeModel::resample_at`],
//! verify narrow — the whole "estimate-then-verify" strategy in one call.

use vm_primitives::{AsImageView, Error, Point2f, Rect2f};

use crate::matching::{ShapeMatch, ShapeMatcher, ShapeModel, ShapeSearchConfig, pose_from};

use super::logpolar::{LogPolarScaleConfig, estimate_scale_logpolar};
use super::moments::{MomentScaleConfig, estimate_scale_moments};

/// Which estimator to use, and the hint it needs.
///
/// [`ScaleHint::Roi`] uses [`estimate_scale_moments`] (needs a part that
/// segments cleanly against its background inside `roi`);
/// [`ScaleHint::Center`] uses [`estimate_scale_logpolar`] (needs only an
/// approximate center, but needs stored teach data — see that function's
/// docs).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ScaleHint {
    /// Segment and measure a blob inside this ROI.
    Roi(Rect2f),
    /// Log-polar correlate around this approximate center.
    Center(Point2f),
}

/// Parameters for [`find_scale_invariant`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScaleInvariantConfig {
    /// Used when the hint is [`ScaleHint::Roi`].
    pub moments: MomentScaleConfig,
    /// Used when the hint is [`ScaleHint::Center`].
    pub logpolar: LogPolarScaleConfig,
    /// Verify-stage search over the resampled model. Its own `scale_range`
    /// is `None` by default, which lets [`ShapeModel::resample_at`]'s own
    /// narrow band (see that function) govern the search — widening it
    /// here defeats the constant-cost point of estimate-then-verify.
    pub search: ShapeSearchConfig,
}

/// Estimate the scene's scale relative to `model`, resample `model` at that
/// estimate, and search a narrow band around it — the whole
/// estimate-then-verify strategy (module docs) as one call.
///
/// Returned [`ShapeMatch`]es have their `pose` rebuilt into `model`'s own
/// (pre-resample) reference-image frame, so a caller — `MetrologyModel`,
/// `model_frame_map`, or anything else that consumes `ShapeMatch::pose` —
/// sees no difference from a `model.find(...)` call, except that
/// `.scale()` now reads close to the scene's true scale rather than close
/// to `1.0`: **`found_scale = ŝ · verify_scale`**, applied here, not left
/// for the caller to multiply back in. `.position`, `.angle()`, `.score`
/// and `.support` are unaffected by the resample (see the module's
/// implementation note in `resample_at` — a uniform rescale does not move
/// the reference point's *reported* pixel location, and does not rotate
/// anything).
///
/// # Errors
/// Propagates the chosen estimator's errors verbatim ([`estimate_scale_moments`]
/// for [`ScaleHint::Roi`], [`estimate_scale_logpolar`] for
/// [`ScaleHint::Center`]) and [`ShapeModel::resample_at`]'s. Returns
/// `Ok(Vec::new())`, not an error, when the estimator finds nothing to measure, or
/// nothing scores above `cfg.search.min_score` in the verify stage — same
/// "not found is a result" convention as [`ShapeMatcher::find`] itself.
pub fn find_scale_invariant(
    model: &ShapeModel,
    scene: impl AsImageView<Pixel = u8>,
    hint: ScaleHint,
    cfg: &ScaleInvariantConfig,
) -> Result<Vec<ShapeMatch>, Error> {
    let scene = scene.as_view();
    let est = match hint {
        ScaleHint::Roi(roi) => estimate_scale_moments(model, scene, roi, &cfg.moments)?,
        ScaleHint::Center(c) => estimate_scale_logpolar(model, scene, c, &cfg.logpolar)?,
    };
    let Some(est) = est else {
        return Ok(Vec::new());
    };

    let resampled = model.resample_at(est.scale)?;
    let mut matcher = ShapeMatcher::new();
    let mut matches = matcher.find(scene, &resampled, &cfg.search)?;

    let origin = model.origin();
    for m in &mut matches {
        let true_scale = m.scale() * est.scale;
        m.pose = pose_from(m.position, m.angle(), true_scale, origin);
    }
    Ok(matches)
}

#[cfg(test)]
mod tests {
    use super::{ScaleHint, ScaleInvariantConfig, find_scale_invariant};
    use crate::matching::{Refinement, ShapeSearchConfig};
    use crate::scale::parts::{disc, taught, whole};
    use crate::scale::{BlobPolarity, MomentScaleConfig};
    use vm_primitives::Point2f;

    /// The estimate has to land inside the narrow band that the verify stage searches, for a
    /// small part too.
    #[test]
    fn either_hint_finds_the_part_at_its_true_scale() {
        let cfg = ScaleInvariantConfig {
            moments: MomentScaleConfig {
                polarity: BlobPolarity::BrightOnDark,
                ..Default::default()
            },
            search: ShapeSearchConfig {
                refinement: Refinement::LeastSquares,
                ..Default::default()
            },
            ..Default::default()
        };
        for r in [20.0f32, 30.0] {
            let model = taught(&disc(130, 65.0, 65.0, r));
            for scale in [0.7f32, 1.0, 1.8] {
                let scene = disc(130, 65.0, 65.0, r * scale);
                let hints = [
                    ScaleHint::Center(Point2f::new(65.0, 65.0)),
                    ScaleHint::Roi(whole(&scene)),
                ];
                for hint in hints {
                    let matches = find_scale_invariant(&model, &scene, hint, &cfg)
                        .expect("estimate-then-verify succeeds");
                    let got = matches.first().expect("found the disc").scale();
                    assert!((got / scale - 1.0).abs() < 0.01, "{r} px, {scale}: {got}");
                }
            }
        }
    }
}
