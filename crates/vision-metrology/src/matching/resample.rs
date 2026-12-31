//! [`ShapeModel::resample_at`] — rebuild a model's pyramid levels at an
//! arbitrary uniform scale, from its own stored teach-time edge points.
//!
//! # Why this exists ("estimate-then-verify")
//!
//! A discrete `scale_range` scan is one search per scale step, which is
//! linear in how wide a range is searched — expensive for a genuinely wide
//! range, and the wrong shape of cost for a problem where the scale is
//! *approximately known* (from a segmentable blob's area, or a coarse
//! log-polar correlation — `vision_metrology::scale`) rather than unknown.
//! `resample_at` is the other half of that strategy: given an estimate `ŝ`,
//! rebuild a model whose points already sit at `ŝ`, then search a **narrow**
//! band around it — one anchor per estimate, not a static bank of models at
//! K fixed scales, and not a wider scan.
//!
//! # What it needs, and why a format-3 model cannot do this
//!
//! Every [`ShapeModel`] already stores its level-0 points *after* grid
//! decimation (level 0's model points), but decimation is exactly what a
//! different scale needs to redo — decimation must be spatially uniform,
//! and a cell sized for scale 1.0 is the wrong size at scale
//! 0.4 or 2.5. So the model additionally stores the *pre*-decimation level-0
//! set (`TeachPoint`, format 4) — the same data
//! [`ShapeModelBuilder::build`]/`from_edgels`/`from_directed_points`/
//! `from_polylines` compute internally before their own one-time assembly.
//! A model loaded from
//! a format-3 document predates this field and returns
//! [`Error::InvalidConfig`] here rather than resampling from decimated (and
//! therefore already-scale-1.0-shaped) points, which would silently bias
//! the result.
//!
//! # How the rebuild works
//!
//! Reuses `matching::build`'s own geometry-only assembly path
//! (`from_raw`/`assemble`/`merge_into_cells`/`decimate`/`stratify`) verbatim
//! — scaling every teach point's offset by `s` and feeding the result back
//! through exactly the pipeline [`ShapeModel::from_directed_points`] already
//! uses is simpler and safer than a second implementation of "decimate a
//! point cloud into levels". Offsets scale cleanly because they are
//! *differences* from the origin: the pyramid coordinate map
//! (`(v - (2^l-1)/2) / 2^l`) is affine, so subtracting two
//! points at the same level cancels its additive term and leaves a clean
//! `/ 2^l` — which is exactly what dividing a level-0 offset by `2^l` gives
//! directly, without re-deriving an absolute origin position at every level.

// Uniform decimation is invariant 4; the single pyramid coordinate map is invariant 2.

use vm_primitives::{Edge2DConfig, Error, Point2f};

use super::build::{MAX_LEVELS, RawPoint, from_raw};
use super::config::{ShapeModelConfig, ShapeModelTuning};
use super::model::ShapeModel;
use crate::Contrast;

/// A narrow scale_range on the resampled model, centered on 1.0 — the
/// "verify" half of estimate-then-verify. Widening it defeats the point of
/// resampling: the constant-cost claim rests on searching a fixed, small
/// number of scale steps regardless of how far `s` was from 1.0.
const VERIFY_SCALE_RANGE: (f32, f32) = (0.95, 1.05);

impl ShapeModel {
    // Invariants 3 and 12.
    /// Rebuild this model with every point resampled at scale `s`.
    ///
    /// The result's own [`scale_range`](ShapeModel::scale_range) is a narrow
    /// band around 1.0 (`(0.95, 1.05)`) — a caller doing estimate-then-verify
    /// should search that band, not widen it, and multiply a found match's
    /// own [`ShapeMatch::scale`](super::ShapeMatch::scale) by `s` to recover
    /// the scale relative to the *original* model. A match's
    /// [`reference_pose`](super::ShapeMatch::reference_pose) already holds it, and the origin
    /// of the original too; that of the result is `(0, 0)`. `angle_range` and
    /// `polarity` carry over unchanged (rotation and photometric polarity
    /// are not affected by a uniform rescale); `pre_smooth`/`smooth` carry
    /// over too, so the resampled model stays compatible with a scene
    /// decimated the same way as the original.
    ///
    /// Deterministic: two calls with the same `s` produce identical models
    /// (no RNG anywhere in the pipeline).
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] if `s` is not finite and positive, or if
    ///   this model has no stored teach data (`teach_point_count() == 0` —
    ///   either loaded from a format-3 document, or built with too few
    ///   surviving level-0 points to store any).
    /// - [`Error::InsufficientData`] if too few points survive resampling
    ///   at `s` to build even one level (e.g. `s` so small the whole model
    ///   collapses under the spatial decimation grid).
    pub fn resample_at(&self, s: f32) -> Result<ShapeModel, Error> {
        if !(s.is_finite() && s > 0.0) {
            return Err(Error::InvalidConfig(
                "resample_at: scale must be finite and positive",
            ));
        }
        let teach = self.teach_points().ok_or(Error::InvalidConfig(
            "resample_at: this model has no stored teach-time edge data — it was loaded from a \
             format-3 document (predating that field) or built with none surviving; \
             rebuild/retrain with the current format to use resample_at",
        ))?;

        // `origin: Some((0, 0))` is the trick that lets `from_raw`'s
        // existing per-level `to_level` + `merge_into_cells` pipeline treat
        // these already-relative offsets as if they were absolute level-0
        // positions: `to_level` is affine with the same additive term for
        // every point, so it cancels in `from_raw`'s own `p - ref_l`
        // subtraction and what survives is exactly `offset / 2^level` — see
        // the module doc.
        let raw: Vec<RawPoint> = teach
            .iter()
            .map(|tp| RawPoint {
                p: Point2f::new(tp.d.x * s, tp.d.y * s),
                t: tp.t,
                strength: tp.strength,
            })
            .collect();

        // `from_raw` never runs an edge detector — it only reads
        // `edge.smooth_kind` (which feeds the built model's own `smooth()`)
        // off this config; every other `Edge2DConfig` field is inert here.
        let edge = Edge2DConfig {
            smooth_kind: self.smooth(),
            ..Edge2DConfig::default()
        };
        let cfg = ShapeModelConfig {
            min_contrast: Contrast::Raw(0.0),
            origin: Some(Point2f::new(0.0, 0.0)),
            // Zero, not `self.reference_angle()`: `teach_points` are already
            // stored in the rotated model frame (`build::assemble` rotates
            // them once, when the model is first assembled), so rotating again
            // here would double the canonical orientation. The value is
            // restored onto the result below, where it belongs — a resampled
            // model describes the same canonical frame as the model it came
            // from, only at a different scale.
            reference_angle: 0.0,
            angle_range: self.angle_range(),
            scale_range: VERIFY_SCALE_RANGE,
            polarity: self.polarity(),
            tuning: ShapeModelTuning {
                max_levels: core::num::NonZeroUsize::new(self.num_levels().min(MAX_LEVELS)),
                edge,
                pre_smooth: self.pre_smooth(),
                max_points: core::num::NonZeroUsize::new(self.point_count(0).max(8)),
                min_points_per_level: 8,
            },
        };

        let mut out = from_raw(raw, &cfg)?;
        out.set_reference(self, s);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::VERIFY_SCALE_RANGE;
    use crate::matching::{
        ShapeMatcher, ShapeModel, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
    };
    use vm_primitives::{Image, Point2f, Rect2f};

    #[test]
    fn a_resampled_model_has_the_size_it_was_asked_for() {
        let disc = Image::from_fn(200, 200, |x, y| {
            let inside = (x as f32 - 100.0).hypot(y as f32 - 100.0) < 40.0;
            if inside { 220u8 } else { 20 }
        });
        let roi = Rect2f {
            x: 40.0,
            y: 40.0,
            width: 120.0,
            height: 120.0,
        };
        let model = ShapeModelBuilder::new()
            .build(&disc, roi, &ShapeModelConfig::default())
            .expect("disc model builds");
        for scale in [0.5, 1.0, 1.5] {
            let resampled = model.resample_at(scale).expect("a valid scale");
            let radius = resampled.level(0).expect("a level").radius;
            assert!((radius - 40.0 * scale).abs() < 1.0, "{scale}: {radius}");
            assert_eq!(resampled.scale_range(), VERIFY_SCALE_RANGE);
        }
        assert!(model.resample_at(0.0).is_err());
    }

    /// A point of the reference image 60 px from the part goes where the part goes, whatever
    /// frame the model has, and also after the model was stored.
    #[test]
    fn the_reference_pose_is_that_of_the_reference_image() {
        // An L about `at`, turned and scaled.
        let scene = |at: Point2f, angle: f32, scale: f32| {
            let (sn, cs) = angle.sin_cos();
            Image::from_fn(300, 260, |x, y| {
                let on = |k: usize| {
                    let sub = [-0.375, -0.125, 0.125, 0.375];
                    let d = Point2f::new(x as f32 + sub[k % 4], y as f32 + sub[k / 4]) - at;
                    let u = (cs * d.x + sn * d.y) / scale;
                    let v = (cs * d.y - sn * d.x) / scale;
                    let foot = (-35.0..35.0).contains(&u) && (0.0..22.0).contains(&v);
                    foot || ((-35.0..-12.0).contains(&u) && (-40.0..22.0).contains(&v))
                };
                20 + (0..16).filter(|&k| on(k)).count() as u8 * 12
            })
        };
        let (home, away) = (Point2f::new(90.0, 100.0), Point2f::new(160.0, 130.0));
        let (angle, scale) = (0.4_f32, 1.1_f32);
        let hole = Point2f::new(130.0, 145.0);
        let turned = nalgebra::Rotation2::new(angle) * (hole - home) * scale;
        let want = away + turned;
        let roi = Rect2f {
            x: 40.0,
            y: 45.0,
            width: 100.0,
            height: 90.0,
        };
        let found = |model: &ShapeModel| {
            let cfg = ShapeSearchConfig {
                min_score: Some(0.6),
                ..Default::default()
            };
            let all = ShapeMatcher::new().find(scene(away, angle, scale), model, &cfg);
            all.expect("a valid search").remove(0)
        };
        for reference_angle in [0.0, 0.7] {
            let cfg = ShapeModelConfig {
                reference_angle,
                scale_range: (0.9, 1.2),
                ..Default::default()
            };
            let model = ShapeModelBuilder::new()
                .build(scene(home, 0.0, 1.0), roi, &cfg)
                .expect("a model");
            let resampled = model.resample_at(1.08).expect("a scale");
            #[cfg(feature = "serde")]
            {
                let stored = ShapeModel::from_bytes(&resampled.to_bytes().expect("bytes"));
                assert_eq!(stored.as_ref(), Ok(&resampled));
            }
            for model in [
                model,
                resampled.resample_at(1.01).expect("a scale"),
                resampled,
            ] {
                let found = found(&model);
                let off = (found.reference_pose * hole - want).norm();
                assert!(
                    off < 0.15,
                    "{reference_angle}, {:?}: {off} px",
                    model.origin()
                );
                assert!((found.angle() - angle - reference_angle).abs() < 0.01);
            }
        }
    }
}
