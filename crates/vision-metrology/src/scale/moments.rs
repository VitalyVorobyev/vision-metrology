//! [`estimate_scale_moments`]: scale from a segmented blob's spatial spread.

use vm_primitives::{AsImageView, Connectivity, Error, Image, Point2f, Rect2f};

use crate::matching::ShapeModel;
use crate::segment::{component_stats, label_components, otsu_threshold};

use super::ScaleEstimate;

/// Which side of the Otsu threshold the object's own pixels fall on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlobPolarity {
    /// The object is darker than its background.
    #[default]
    DarkOnBright,
    /// The object is brighter than its background.
    BrightOnDark,
}

/// Parameters for [`estimate_scale_moments`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentScaleConfig {
    /// Which side of the ROI's own Otsu threshold is foreground.
    pub polarity: BlobPolarity,
    /// Connected components smaller than this many pixels are not
    /// candidates for "the part".
    pub min_area: u32,
}

impl Default for MomentScaleConfig {
    fn default() -> Self {
        Self {
            polarity: BlobPolarity::default(),
            min_area: 25,
        }
    }
}

/// Estimate a scale factor by comparing a segmented scene blob's own outer
/// radius to the taught model's.
///
/// Thresholds `roi` with its own Otsu threshold ([`crate::segment::otsu_threshold`]),
/// labels connected components ([`crate::segment::label_components`],
/// 8-connected), and keeps the component nearest the ROI's own center — the
/// working assumption is an isolated part roughly centered in `roi`, the
/// same assumption a caller supplying a tracking/detection ROI already
/// makes. Compares that component's own **maximum distance from its
/// centroid to any of its own foreground pixels** against
/// `model.level(0).radius()` — the model's own maximum `|d|` — rather than
/// e.g. a filled-area or radius-of-gyration ratio: those mix a *filled*
/// scene silhouette against the model's *boundary-only* edge points, which
/// are systematically different quantities at the same true radius (a
/// filled disc's radius of gyration is `R/√2`; its boundary ring's is `R`),
/// and area/`R²` compounds that bias further. An outer-radius comparison
/// is one consistent notion of "how big is the object" on both sides
/// instead. This estimator works on **any** `ShapeModel`, whatever format it
/// was loaded from, since `level(0).radius()` needs no stored teach data, unlike
/// [`resample_at`](crate::matching::ShapeModel::resample_at) or
/// [`estimate_scale_logpolar`](super::estimate_scale_logpolar).
///
/// `score` is the chosen component's *fill fraction* — `pixel_count /
/// bbox_area` — a compactness diagnostic, not a probability: `1.0` for a solid upright
/// rectangle, about `0.785` for a disc, lower for a ragged or hollow silhouette. It is
/// not comparable to [`estimate_scale_logpolar`](super::estimate_scale_logpolar)'s ZNCC score.
///
/// `angle` is always `None` — an axis-aligned area comparison carries no
/// rotation information.
///
/// `None` when no component of at least `min_area` pixels survives thresholding, or when the
/// chosen one is a single pixel, which has no size.
///
/// # Errors
/// - [`Error::InvalidConfig`] when `roi` does not overlap `scene`.
/// - [`Error::Degenerate`] when the model's own points collapse to a single
///   position (zero spatial extent — nothing to compare against).
pub fn estimate_scale_moments(
    model: &ShapeModel,
    scene: impl AsImageView<Pixel = u8>,
    roi: Rect2f,
    cfg: &MomentScaleConfig,
) -> Result<Option<ScaleEstimate>, Error> {
    let r_model = model.level(0).map_or(0.0, |l| l.radius as f64);
    if r_model <= 0.0 {
        return Err(Error::Degenerate(
            "estimate_scale_moments: model has zero spatial extent",
        ));
    }
    let scene = scene.as_view();
    let (sw, sh) = (scene.width(), scene.height());
    let x0 = roi.x.round().clamp(0.0, sw as f32) as usize;
    let y0 = roi.y.round().clamp(0.0, sh as f32) as usize;
    let x1 = (roi.x + roi.width).round().clamp(0.0, sw as f32) as usize;
    let y1 = (roi.y + roi.height).round().clamp(0.0, sh as f32) as usize;
    if x1 <= x0 || y1 <= y0 {
        return Err(Error::InvalidConfig(
            "estimate_scale_moments: roi does not overlap the scene",
        ));
    }
    let sub = scene.subview(x0, y0, x1 - x0, y1 - y0)?;

    let t = otsu_threshold(sub);
    let (sub_w, sub_h) = (sub.width(), sub.height());
    let mut mask = vec![0u8; sub_w * sub_h];
    for y in 0..sub_h {
        let row = sub.row(y);
        for x in 0..sub_w {
            let fg = match cfg.polarity {
                BlobPolarity::DarkOnBright => row[x] <= t,
                BlobPolarity::BrightOnDark => row[x] > t,
            };
            mask[y * sub_w + x] = u8::from(fg) * 255;
        }
    }
    let mask_img = Image::from_vec(sub_w, sub_h, mask).expect("dimensions match the buffer");
    let cl = label_components(mask_img.as_view(), Connectivity::C8);
    let stats = component_stats(&cl, cfg.min_area);
    let center = Point2f::new(sub_w as f32 * 0.5, sub_h as f32 * 0.5);
    let Some(best) = stats.iter().min_by(|a, b| {
        let da = (a.centroid - center).norm_squared();
        let db = (b.centroid - center).norm_squared();
        da.partial_cmp(&db).expect("finite centroids")
    }) else {
        return Ok(None);
    };

    let (w, h) = (cl.width(), cl.height());
    let data = cl.labels().data();
    let mut max_sq = 0.0f64;
    let mut n = 0u64;
    for y in 0..h {
        for x in 0..w {
            if data[y * w + x] != best.label {
                continue;
            }
            let dx = x as f64 - best.centroid.x as f64;
            let dy = y as f64 - best.centroid.y as f64;
            max_sq = max_sq.max(dx * dx + dy * dy);
            n += 1;
        }
    }
    debug_assert!(n > 0, "component_stats already filtered empty labels");
    if max_sq == 0.0 {
        // A single pixel has no size.
        return Ok(None);
    }
    let r_scene = max_sq.sqrt();

    let scale = (r_scene / r_model) as f32;
    let bbox_area = f64::from(best.bbox.width) * f64::from(best.bbox.height);
    let fill = (best.pixel_count as f64 / bbox_area) as f32;
    Ok(Some(ScaleEstimate {
        scale,
        angle: None,
        score: fill,
    }))
}

#[cfg(test)]
mod tests {
    use super::{BlobPolarity, MomentScaleConfig, estimate_scale_moments};
    use crate::scale::parts::{disc, taught, whole};
    use vm_primitives::Image;

    /// The scale compares equal areas, and the score is the share of the upright box that the
    /// part fills: pi / 4 for a disc.
    #[test]
    fn a_blob_gives_the_scale_of_its_area_and_its_fill() {
        let model = taught(&disc(200, 100.0, 100.0, 30.0));
        let estimate = |scene: &Image<u8>, polarity| {
            let cfg = MomentScaleConfig {
                polarity,
                min_area: 1,
            };
            estimate_scale_moments(&model, scene, whole(scene), &cfg).expect("a valid config")
        };
        let bright = |scene: &Image<u8>| estimate(scene, BlobPolarity::BrightOnDark);

        for scale in [0.5, 1.0, 1.6] {
            let est = bright(&disc(200, 100.0, 100.0, 30.0 * scale)).expect("a part");
            assert!((est.scale / scale - 1.0).abs() < 0.03, "{scale}: {est:?}");
            assert!(est.angle.is_none());
            assert!((est.score - 0.785).abs() < 0.05, "{scale}: {est:?}");
        }
        let bar = |cut: usize| {
            Image::from_fn(200, 200, |x, y| {
                let part = (90..110).contains(&x) && (90..95).contains(&y);
                let cut = x < 90 + cut && y == 90;
                if part && !cut { 220u8 } else { 30 }
            })
        };
        assert_eq!(bright(&bar(0)).expect("a part").score, 1.0);
        assert_eq!(bright(&bar(10)).expect("a part").score, 0.9);

        // One pixel has no radius, and a flat scene no part.
        let dot = Image::from_fn(200, 200, |x, y| if (x, y) == (100, 100) { 220 } else { 30 });
        assert_eq!(bright(&dot), None);
        let flat = Image::new_fill(200, 200, 128);
        assert_eq!(estimate(&flat, MomentScaleConfig::default().polarity), None);
    }
}
