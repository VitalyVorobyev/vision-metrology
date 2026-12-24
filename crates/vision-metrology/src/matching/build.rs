//! Shape model creation, from a reference image or from geometry alone.

use vm_primitives::{
    AsImageView, Edge2DDetector, Edgel, Error, ImageView, Pixel, Point2f, Polyline2f, Pyramid,
    PyramidConfig, Rect2f, Vec2f, Vec2fExt,
};

use super::config::ShapeModelConfig;
use super::constraint::is_one_direction;
use super::model::{ModelPoint, ShapeModel, ShapeModelLevel, TeachPoint};

/// Hard ceiling on automatically chosen pyramid levels.
const MAX_AUTO_LEVELS: usize = 5;
/// Hard ceiling on explicitly requested pyramid levels.
pub(super) const MAX_LEVELS: usize = 8;
/// A level with a smaller radius than this cannot be searched meaningfully:
/// one angle step would sweep the whole model past itself.
const MIN_LEVEL_RADIUS: f32 = 6.0;
/// Level-0 pixels of context added around the ROI so that coarse downsamples
/// see real image content rather than a hard cut.
const ROI_MARGIN: usize = 8;
/// Points closer than this to the extracted sub-image border are boundary
/// artefacts of the crop, not object edges.
const BORDER_DROP: f32 = 2.0;
/// Averaged directions shorter than this inside one coarse cell are
/// contradictory — the cell straddles two opposite edges of a thin feature,
/// exactly where a box-downsampled scene also loses the edge.
const MIN_MEAN_DIR: f32 = 0.3;

/// Which way the normals of a geometry-only contour model point.
///
/// The choice is *geometric*, not photometric: [`Outward`](Self::Outward) means
/// away from the region the contour encloses. Whether that coincides with the
/// dark-to-bright direction depends on whether the part is darker or brighter
/// than its background — which a contour does not record. See
/// [`ShapeModel::from_polylines`] for why this usually means you want
/// [`Polarity::IgnoreLocal`](super::Polarity::IgnoreLocal).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContourOrientation {
    /// Normals point away from the enclosed region.
    #[default]
    Outward,
    /// Normals point into the enclosed region.
    Inward,
}

/// A point as extracted, before it is made relative to the reference point.
///
/// `pub(super)`: [`resample_at`](super::ShapeModel::resample_at) (in
/// `matching::resample`) reuses this and the per-level assembly pipeline
/// below (`from_raw`, `assemble`, `merge_into_cells`, `decimate`) to rebuild
/// a model's levels at an arbitrary scale, the same way a geometry-only
/// model is assembled here — see that module for why the two share this
/// code rather than duplicating it.
#[derive(Debug, Clone, Copy)]
pub(super) struct RawPoint {
    /// Position in this level's coordinate frame.
    pub(super) p: Point2f,
    /// Unit gradient direction.
    pub(super) t: Vec2f,
    /// Gradient magnitude, used only to pick a survivor during decimation.
    pub(super) strength: f32,
}

/// Level-`l` coordinate of a level-0 coordinate.
///
/// The 2×2 box downsample maps level-`l` pixel `c` to the level-0 interval
/// `[2^l·c, 2^l·(c+1))`, whose centre is `2^l·c + (2^l − 1)/2`. Inverting that
/// gives the shift below. Offsets between two points at the same level scale by
/// a clean `2^l` because the shift cancels.
#[inline]
pub(super) fn to_level(v: f32, level: usize) -> f32 {
    let s = (1usize << level) as f32;
    (v - 0.5 * (s - 1.0)) / s
}

/// Level-0 coordinate of a level-`l` coordinate — the inverse of [`to_level`].
#[inline]
fn to_base(v: f32, level: usize) -> f32 {
    let s = (1usize << level) as f32;
    v * s + 0.5 * (s - 1.0)
}

/// Reusable builder for [`ShapeModel`]s.
///
/// Owns the reference-image pyramid and the edge detector, so building many
/// models in a row allocates only the models themselves.
///
/// # Example
/// ```no_run
/// use vision_metrology::{Image, Rect2f};
/// use vision_metrology::matching::{ShapeModelBuilder, ShapeModelConfig};
///
/// # fn main() -> Result<(), vision_metrology::Error> {
/// let img: Image<u8> = Image::new_fill(640, 480, 0);
/// let roi = Rect2f { x: 220.0, y: 160.0, width: 200.0, height: 160.0 };
///
/// let mut builder = ShapeModelBuilder::new();
/// let model = builder.build(&img.as_view(), roi, &ShapeModelConfig::default())?;
/// println!("{} levels, {} points at level 0", model.num_levels(), model.point_count(0));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Default)]
pub struct ShapeModelBuilder {
    pyr: Pyramid,
    det: Edge2DDetector,
}

impl ShapeModelBuilder {
    /// Create a builder with empty scratch buffers.
    pub fn new() -> Self {
        Self {
            pyr: Pyramid::new(),
            det: Edge2DDetector::new(),
        }
    }

    // Invariant 3.
    /// Build a model from a reference image of any [`Pixel`] type and a
    /// rectangular ROI.
    ///
    /// The ROI's own pyramid is what the model points are detected on: model
    /// and scene must suffer identical box-downsample aliasing.
    ///
    /// # Errors
    /// - [`Error::InvalidConfig`] for a non-positive ROI, a `scale_range` that is
    ///   not positive and ordered, an `angle_range` that is not ordered, a NaN end
    ///   of either, an `origin` or `reference_angle` that is not finite, or a NaN
    ///   `min_contrast`.
    /// - [`Error::OutOfBounds`] when the ROI does not lie inside the image.
    /// - [`Error::InsufficientData`] when too few edge points survive.
    /// - [`Error::Degenerate`] when the edges all run in one direction, to within about 2°. A match
    ///   could lie anywhere along them. Edges that hold the position weakly are no error: see
    ///   [`ShapeModel::constraint`].
    pub fn build<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        roi: Rect2f,
        cfg: &ShapeModelConfig,
    ) -> Result<ShapeModel, Error> {
        self.build_with_mask(img, roi, None, cfg)
    }

    /// Build a model from a reference image, an ROI, and an optional
    /// **inclusion mask**.
    ///
    /// A rectangle is the wrong shape for most parts: on a round or L-shaped
    /// one the ROI's corners sit on background, and the edges found there
    /// enter the model as points that no scene instance can ever match,
    /// diluting every later score (the model's own point count is the score's
    /// denominator). `mask` restricts extraction to an arbitrary region: a
    /// point survives only where the mask is non-zero.
    ///
    /// The mask is in **level-0 reference-image coordinates** and must cover
    /// the whole image (same `width`/`height` as `img`). Every pyramid level
    /// is filtered through this one mask rather than through a downsampled
    /// copy of it: a level-`l` point is tested at the level-0 position it was
    /// aggregated from (the inverse of the `2^l` box-downsample mapping), so
    /// coarse levels keep exactly the region the caller drew instead of one
    /// blurred by `l` successive decimations of the mask itself.
    ///
    /// # Errors
    /// As [`build`](Self::build), plus [`Error::SizeMismatch`] when `mask`'s
    /// dimensions differ from `img`'s.
    pub fn build_with_mask<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        roi: Rect2f,
        mask: Option<&ImageView<'_, u8>>,
        cfg: &ShapeModelConfig,
    ) -> Result<ShapeModel, Error> {
        let img = img.as_view();
        if let Some(m) = mask
            && (m.width() != img.width() || m.height() != img.height())
        {
            return Err(Error::SizeMismatch {
                expected: img.width() * img.height(),
                actual: m.width() * m.height(),
            });
        }
        let crop = validate(img.width(), img.height(), roi, cfg)?;
        let sub = img.subview(crop.x0, crop.y0, crop.w, crop.h)?;
        // A fractional `min_contrast` is measured against the ROI, not the
        // whole frame: the background the part sits on is not the contrast the
        // model is made of.
        let min_contrast = cfg.min_contrast.resolve(sub);
        self.pyr.build_with(
            sub,
            crop.levels,
            &PyramidConfig {
                pre_smooth: cfg.tuning.pre_smooth,
            },
        );
        self.finish(crop, roi, mask, cfg, min_contrast)
    }

    fn finish(
        &mut self,
        crop: Crop,
        roi: Rect2f,
        mask: Option<&ImageView<'_, u8>>,
        cfg: &ShapeModelConfig,
        min_contrast: f32,
    ) -> Result<ShapeModel, Error> {
        let built = self.pyr.num_levels();
        let mut raw: Vec<Vec<RawPoint>> = Vec::with_capacity(built);

        for level in 0..built {
            let img = self.pyr.level(level).expect("level < num_levels");
            let (lw, lh) = (img.width(), img.height());
            let edgels = self.det.detect(img.as_view(), &cfg.tuning.edge)?;

            // Sub-image level-l coordinates translate to full-image level-l
            // coordinates by a pure shift, because the crop origin was aligned
            // to a multiple of 2^(levels-1).
            let shift = (
                crop.x0 as f32 / (1usize << level) as f32,
                crop.y0 as f32 / (1usize << level) as f32,
            );
            let roi_l = Rect2f {
                x: to_level(roi.x, level),
                y: to_level(roi.y, level),
                width: roi.width / (1usize << level) as f32,
                height: roi.height / (1usize << level) as f32,
            };

            let mut pts = Vec::with_capacity(edgels.len());
            for e in &edgels {
                if e.strength < min_contrast {
                    continue;
                }
                // Reject the crop's own border, where the Scharr kernel
                // clamps and manufactures an edge that is not on the object.
                if e.p.x < BORDER_DROP
                    || e.p.y < BORDER_DROP
                    || e.p.x > lw as f32 - 1.0 - BORDER_DROP
                    || e.p.y > lh as f32 - 1.0 - BORDER_DROP
                {
                    continue;
                }
                let p = Point2f::new(e.p.x + shift.0, e.p.y + shift.1);
                if !roi_l.contains(p) {
                    continue;
                }
                if let Some(m) = mask
                    && !mask_allows(m, to_base(p.x, level), to_base(p.y, level))
                {
                    continue;
                }
                pts.push(RawPoint {
                    p,
                    t: e.n,
                    strength: e.strength,
                });
            }
            raw.push(pts);
        }

        let origin = match cfg.origin {
            Some(o) => o,
            None => centroid(raw.first().map_or(&[][..], Vec::as_slice)).ok_or(
                Error::InsufficientData {
                    need: cfg.tuning.min_points_per_level.max(1),
                    got: 0,
                },
            )?,
        };

        // Captured before `assemble` consumes `raw` by decimating it: the
        // *un*-decimated level-0 set is exactly what `resample_at` needs to
        // rebuild every level at a different scale later.
        let teach_points = teach_points_from(raw.first().map_or(&[][..], Vec::as_slice), origin);

        assemble(raw, origin, cfg, teach_points)
    }
}

/// Snapshot a raw level-0 point set as [`TeachPoint`]s, offset from `origin`.
fn teach_points_from(pts: &[RawPoint], origin: Point2f) -> Option<Vec<TeachPoint>> {
    if pts.is_empty() {
        return None;
    }
    Some(
        pts.iter()
            .map(|r| TeachPoint {
                d: r.p - origin,
                t: r.t,
                strength: r.strength,
            })
            .collect(),
    )
}

impl ShapeModel {
    /// Build a model from edgels already extracted from a reference image.
    ///
    /// [`Edgel::n`] already carries the photometric dark-to-bright direction, so
    /// this path is compatible with [`Polarity::Match`](super::Polarity::Match).
    ///
    /// # Errors
    /// [`Error::InsufficientData`] when fewer than `min_points_per_level` edgels
    /// survive, [`Error::InvalidConfig`] for the settings that
    /// [`ShapeModelBuilder::build`] refuses, [`Error::Degenerate`] when a position or
    /// direction is not finite, or when all edges run in one direction.
    pub fn from_edgels(edgels: &[Edgel], cfg: &ShapeModelConfig) -> Result<Self, Error> {
        // There is no image here to measure a range against, and inventing one
        // from the edgel strengths would make the threshold depend on the very
        // points it is meant to filter.
        let min_contrast = cfg.min_contrast.resolve_raw().ok_or(Error::InvalidConfig(
            "min_contrast: FractionOfRange needs an image; use Contrast::Raw with from_edgels",
        ))?;
        ensure_finite(edgels.iter().flat_map(|e| [e.p.coords, e.n]))?;
        let pts: Vec<RawPoint> = edgels
            .iter()
            .filter(|e| e.strength >= min_contrast)
            .map(|e| RawPoint {
                p: e.p,
                t: e.n,
                strength: e.strength,
            })
            .collect();
        from_raw(pts, cfg)
    }

    /// Build a model from explicit positions and unit directions.
    ///
    /// The intended source is CAD geometry or a synthetic fixture. Directions
    /// need not be normalised; zero-length directions are dropped.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] when the two slices differ in length, and otherwise as
    /// [`from_edgels`](Self::from_edgels).
    pub fn from_directed_points(
        points: &[Point2f],
        dirs: &[Vec2f],
        cfg: &ShapeModelConfig,
    ) -> Result<Self, Error> {
        if points.len() != dirs.len() {
            return Err(Error::SizeMismatch {
                expected: points.len(),
                actual: dirs.len(),
            });
        }
        ensure_finite(points.iter().map(|p| p.coords).chain(dirs.iter().copied()))?;
        let pts: Vec<RawPoint> = points
            .iter()
            .zip(dirs)
            .filter_map(|(&p, &d)| {
                let t = d.normalized_or_zero();
                (t.norm() > 0.5).then_some(RawPoint {
                    p,
                    t,
                    strength: 1.0,
                })
            })
            .collect();
        from_raw(pts, cfg)
    }

    /// Build a model from contour polylines.
    ///
    /// Tangents come from the same symmetric finite difference
    /// `ContourBuildConfig::record_geometry` uses, and the
    /// normal is the tangent rotated by 90°, with the sign fixed by the signed
    /// area of the polyline.
    ///
    /// # Polarity
    /// A contour records *geometry*, not photometry: nothing in it says whether
    /// the part is darker or brighter than its background. The sign chosen here
    /// is therefore a guess, and building with
    /// [`Polarity::Match`](super::Polarity::Match) on a guess that happens to be
    /// wrong yields a silently near-zero score. **Use
    /// [`Polarity::IgnoreLocal`](super::Polarity::IgnoreLocal) or
    /// [`IgnoreGlobal`](super::Polarity::IgnoreGlobal) for contour and CAD
    /// models**, under which the sign is irrelevant by construction. When a
    /// reference image exists, [`from_edgels`](Self::from_edgels) is the correct
    /// path.
    ///
    /// # Errors
    /// As [`from_edgels`](Self::from_edgels).
    pub fn from_polylines(
        polylines: &[Polyline2f],
        orientation: ContourOrientation,
        cfg: &ShapeModelConfig,
    ) -> Result<Self, Error> {
        ensure_finite(polylines.iter().flat_map(|l| &l.points).map(|p| p.coords))?;
        let mut pts = Vec::new();
        for poly in polylines {
            let p = &poly.points;
            if p.len() < 3 {
                continue;
            }
            // Shoelace signed area. Positive area means `t.perp()` points into
            // the enclosed region; an open polyline gives ~0 and the sign is
            // arbitrary, which is exactly why contour models want a
            // polarity-insensitive score.
            let mut area = 0.0f32;
            for i in 0..p.len() {
                let a = p[i];
                let b = p[(i + 1) % p.len()];
                area += a.x * b.y - b.x * a.y;
            }
            let sign = match (orientation, area > 0.0) {
                (ContourOrientation::Outward, true) | (ContourOrientation::Inward, false) => -1.0,
                _ => 1.0,
            };

            for i in 0..p.len() {
                let prev = p[(i + p.len() - 1) % p.len()];
                let next = p[(i + 1) % p.len()];
                let t = (next - prev).normalized_or_zero();
                if t.norm() < 0.5 {
                    continue;
                }
                pts.push(RawPoint {
                    p: p[i],
                    t: t.perp() * sign,
                    strength: 1.0,
                });
            }
        }
        from_raw(pts, cfg)
    }
}

// ---------------------------------------------------------------------------
// Shared assembly
// ---------------------------------------------------------------------------

/// The aligned crop the reference pyramid is built on.
#[derive(Debug, Clone, Copy)]
struct Crop {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    levels: usize,
}

fn validate(
    img_w: usize,
    img_h: usize,
    roi: Rect2f,
    cfg: &ShapeModelConfig,
) -> Result<Crop, Error> {
    check_config(cfg)?;
    if !(roi.width > 0.0 && roi.height > 0.0) {
        return Err(Error::InvalidConfig("roi must have positive extent"));
    }
    if roi.x < 0.0
        || roi.y < 0.0
        || roi.x + roi.width > img_w as f32
        || roi.y + roi.height > img_h as f32
    {
        return Err(Error::OutOfBounds);
    }

    let levels = match cfg.tuning.max_levels {
        None => MAX_AUTO_LEVELS,
        Some(n) => n.get().min(MAX_LEVELS),
    };

    // The crop origin must be a multiple of 2^(levels-1) so that the model's
    // pyramid aggregates the same pixel blocks the scene's pyramid does.
    // Otherwise the two are downsampled out of phase and their coarse gradient
    // directions disagree for reasons that have nothing to do with the object.
    let align = 1usize << (levels - 1);
    let x0 = (roi.x as usize).saturating_sub(ROI_MARGIN) / align * align;
    let y0 = (roi.y as usize).saturating_sub(ROI_MARGIN) / align * align;
    let x1 = ((roi.x + roi.width).ceil() as usize + ROI_MARGIN).min(img_w);
    let y1 = ((roi.y + roi.height).ceil() as usize + ROI_MARGIN).min(img_h);

    Ok(Crop {
        x0,
        y0,
        w: x1.saturating_sub(x0),
        h: y1.saturating_sub(y0),
        levels,
    })
}

/// Everything in the config that the pose range, the frame and the point filter rest on.
fn check_config(cfg: &ShapeModelConfig) -> Result<(), Error> {
    let ((s0, s1), (a0, a1)) = (cfg.scale_range, cfg.angle_range);
    // A NaN end fails both. An infinite one is no limit.
    if !(s0 > 0.0 && s1 >= s0) {
        return Err(Error::InvalidConfig(
            "scale_range must be positive and ordered",
        ));
    }
    let ordered = a1 >= a0;
    if !ordered {
        return Err(Error::InvalidConfig("angle_range must be ordered"));
    }
    if !cfg.origin.is_none_or(|o| is_finite(o.coords)) {
        return Err(Error::InvalidConfig("origin must be finite"));
    }
    if !cfg.reference_angle.is_finite() {
        return Err(Error::InvalidConfig("reference_angle must be finite"));
    }
    if cfg.min_contrast.is_nan() {
        return Err(Error::InvalidConfig("min_contrast must not be NaN"));
    }
    Ok(())
}

fn is_finite(v: Vec2f) -> bool {
    v.x.is_finite() && v.y.is_finite()
}

/// Reject a NaN or infinite input point or direction. Left in, one of them makes the
/// centroid NaN, and with it every point of the model.
fn ensure_finite(mut coordinates: impl Iterator<Item = Vec2f>) -> Result<(), Error> {
    if coordinates.all(is_finite) {
        Ok(())
    } else {
        Err(NOT_FINITE)
    }
}

const NOT_FINITE: Error = Error::Degenerate("shape model: input points must be finite");

/// Is the level-0 position `(x, y)` inside the caller's inclusion mask?
///
/// Nearest-pixel, and a position outside the mask's own bounds reads as
/// excluded — a point the caller never drew a region for is not one they asked
/// to keep.
fn mask_allows(mask: &ImageView<'_, u8>, x: f32, y: f32) -> bool {
    let (xi, yi) = (x.round(), y.round());
    if xi < 0.0 || yi < 0.0 {
        return false;
    }
    let (xi, yi) = (xi as usize, yi as usize);
    if xi >= mask.width() || yi >= mask.height() {
        return false;
    }
    mask.row(yi)[xi] != 0
}

fn centroid(pts: &[RawPoint]) -> Option<Point2f> {
    if pts.is_empty() {
        return None;
    }
    let n = pts.len() as f32;
    let (sx, sy) = pts
        .iter()
        .fold((0.0f32, 0.0f32), |(ax, ay), p| (ax + p.p.x, ay + p.p.y));
    Some(Point2f::new(sx / n, sy / n))
}

/// Build a model from a single level-0 point set by decimating it per level.
///
/// Used by the geometry-only constructors, where there is no image to
/// downsample. Directions inside one coarse cell are averaged and renormalised;
/// a cell whose mean direction is short holds contradictory edges and is
/// dropped, mirroring what a box downsample does to the scene.
pub(super) fn from_raw(pts: Vec<RawPoint>, cfg: &ShapeModelConfig) -> Result<ShapeModel, Error> {
    check_config(cfg)?;
    let origin = match cfg.origin {
        Some(o) => o,
        None => centroid(&pts).ok_or(Error::InsufficientData {
            need: cfg.tuning.min_points_per_level.max(1),
            got: 0,
        })?,
    };
    let teach_points = teach_points_from(&pts, origin);

    let levels = match cfg.tuning.max_levels {
        None => MAX_AUTO_LEVELS,
        Some(n) => n.get().min(MAX_LEVELS),
    };

    let mut per_level = Vec::with_capacity(levels);
    for level in 0..levels {
        let at_level: Vec<RawPoint> = pts
            .iter()
            .map(|r| RawPoint {
                p: Point2f::new(to_level(r.p.x, level), to_level(r.p.y, level)),
                t: r.t,
                strength: r.strength,
            })
            .collect();
        per_level.push(if level == 0 {
            at_level
        } else {
            merge_into_cells(&at_level, 1.0)
        });
    }

    assemble(per_level, origin, cfg, teach_points)
}

/// Turn per-level raw points into a finished model.
///
/// `teach_points` is stored on the result verbatim — it comes from the
/// caller's own level-0 set, captured before decimation, not recomputed
/// here.
pub(super) fn assemble(
    raw: Vec<Vec<RawPoint>>,
    origin: Point2f,
    cfg: &ShapeModelConfig,
    teach_points: Option<Vec<TeachPoint>>,
) -> Result<ShapeModel, Error> {
    check_config(cfg)?;
    let need = cfg.tuning.min_points_per_level.max(1);
    let mut levels: Vec<ShapeModelLevel> = Vec::with_capacity(raw.len());

    // The canonical orientation is applied here, once, to everything that
    // leaves this function in the model frame: the per-level offsets and
    // directions below, and the `teach_points` a later `resample_at` rebuilds
    // from. Rotating by `-reference_angle` puts the caller's chosen direction
    // on the model's own `+x`, which is what makes a found `angle()` read as
    // that direction's orientation in the scene. `radius` is rotation-invariant;
    // `bbox` is computed after the rotation and so describes the model frame,
    // which is the frame `CropSpec::rect` is stated in.
    let (sin, cos) = (-cfg.reference_angle).sin_cos();
    let rot = |v: Vec2f| Vec2f::new(cos * v.x - sin * v.y, sin * v.x + cos * v.y);
    let teach_points = teach_points.map(|tps| {
        tps.into_iter()
            .map(|tp| TeachPoint {
                d: rot(tp.d),
                t: rot(tp.t),
                strength: tp.strength,
            })
            .collect::<Vec<_>>()
    });

    for (level, pts) in raw.into_iter().enumerate() {
        let ref_l = Point2f::new(to_level(origin.x, level), to_level(origin.y, level));
        let kept = match cfg.tuning.max_points {
            Some(cap) if pts.len() > cap.get() => decimate(&pts, cap.get()),
            _ => pts,
        };

        if kept.len() < need || (level > 0 && kept.is_empty()) {
            break;
        }

        let mut points: Vec<ModelPoint> = kept
            .iter()
            .map(|r| ModelPoint {
                d: rot(r.p - ref_l),
                t: rot(r.t),
            })
            .collect();

        // Finite coordinates can still overflow in the centroid or here.
        if !points
            .iter()
            .all(|p| p.d.norm().is_finite() && is_finite(p.t))
        {
            return Err(NOT_FINITE);
        }
        let radius = points.iter().fold(0.0f32, |m, p| m.max(p.d.norm()));
        if level > 0 && radius < MIN_LEVEL_RADIUS {
            break;
        }

        if level == 0 && is_one_direction(points.iter().map(|p| p.t)) {
            return Err(Error::Degenerate(
                "shape model: all its edges run in one direction, which leaves the position \
                 along them free; include an edge across them",
            ));
        }

        stratify(&mut points);
        let bbox = bounding_box(&points);
        levels.push(ShapeModelLevel {
            angle_step: (1.0 / radius.max(1.0)).clamp(0.001, core::f32::consts::FRAC_PI_8),
            scale_step: (1.0 / radius.max(1.0)).clamp(0.005, 0.25),
            radius,
            bbox,
            points,
        });
    }

    if levels.is_empty() {
        return Err(Error::InsufficientData { need, got: 0 });
    }

    let smooth = cfg.tuning.edge.smooth_kind;
    Ok(ShapeModel::from_parts(
        levels,
        origin,
        cfg.angle_range,
        cfg.scale_range,
        cfg.polarity,
        smooth,
        cfg.tuning.pre_smooth,
        teach_points,
        cfg.reference_angle,
    ))
}

fn bounding_box(points: &[ModelPoint]) -> Rect2f {
    let (mut x0, mut y0) = (f32::INFINITY, f32::INFINITY);
    let (mut x1, mut y1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in points {
        x0 = x0.min(p.d.x);
        y0 = y0.min(p.d.y);
        x1 = x1.max(p.d.x);
        y1 = y1.max(p.d.y);
    }
    Rect2f {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

/// Keep the strongest point per `k × k` cell, with `k` chosen so the survivors
/// number roughly `target`.
///
/// Spatial uniformity is not a preference here. Any decimation that favours
/// strong points concentrates the model on the highest-contrast part of the
/// contour, which inflates the score of a partially occluded instance and
/// destroys the `score ≈ 1 − occluded_fraction` reading that `min_score`
/// depends on.
fn decimate(pts: &[RawPoint], target: usize) -> Vec<RawPoint> {
    if pts.len() <= target || target == 0 {
        return pts.to_vec();
    }
    let k = ((pts.len() as f32 / target as f32).sqrt().ceil()).max(1.0);
    let mut out = merge_into_cells(pts, k);
    // One pass of grid decimation can overshoot when the points are unevenly
    // spread; widen the cell until the budget is met.
    let mut cell = k;
    while out.len() > target && cell < 4096.0 {
        cell *= 1.5;
        out = merge_into_cells(pts, cell);
    }
    out
}

/// Collapse points onto a grid of `cell`-sized squares.
///
/// The survivor of a cell keeps the strongest point's position but the mean of
/// the cell's directions, so a cell that straddles two opposite edges yields a
/// short mean and is dropped instead of picking one side arbitrarily.
fn merge_into_cells(pts: &[RawPoint], cell: f32) -> Vec<RawPoint> {
    if pts.is_empty() {
        return Vec::new();
    }
    let (mut x0, mut y0) = (f32::INFINITY, f32::INFINITY);
    let (mut x1, mut y1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in pts {
        x0 = x0.min(p.p.x);
        y0 = y0.min(p.p.y);
        x1 = x1.max(p.p.x);
        y1 = y1.max(p.p.y);
    }
    let nx = (((x1 - x0) / cell).floor() as usize).saturating_add(1);
    let ny = (((y1 - y0) / cell).floor() as usize).saturating_add(1);
    if nx.saturating_mul(ny) > 1 << 24 {
        return pts.to_vec();
    }

    let mut best: Vec<i32> = vec![-1; nx * ny];
    let mut acc: Vec<Vec2f> = vec![Vec2f::default(); nx * ny];
    let mut count: Vec<u32> = vec![0; nx * ny];
    let mut order: Vec<usize> = Vec::new();

    for (i, p) in pts.iter().enumerate() {
        let cx = (((p.p.x - x0) / cell).floor() as usize).min(nx - 1);
        let cy = (((p.p.y - y0) / cell).floor() as usize).min(ny - 1);
        let c = cy * nx + cx;
        acc[c] += p.t;
        count[c] += 1;
        let b = best[c];
        if b < 0 {
            best[c] = i as i32;
            order.push(c);
        } else if p.strength > pts[b as usize].strength {
            best[c] = i as i32;
        }
    }

    // Morton order over the surviving cells gives a spatially coherent list,
    // which is what the stratifying permutation later samples from.
    order.sort_unstable_by_key(|&c| morton(c % nx, c / nx));

    let mut out = Vec::with_capacity(order.len());
    for c in order {
        // `acc[c]` sums unit vectors, so `|acc| / count` is how much the cell's
        // directions agree: 1 when identical, 0 when exactly opposed.
        let agreement = acc[c].norm() / count[c] as f32;
        if agreement < MIN_MEAN_DIR {
            continue;
        }
        let t = acc[c].normalized_or_zero();
        if t.norm() < 0.5 {
            continue;
        }
        let i = best[c] as usize;
        out.push(RawPoint {
            p: pts[i].p,
            t,
            strength: pts[i].strength,
        });
    }
    out
}

fn morton(x: usize, y: usize) -> u64 {
    #[inline]
    fn spread(v: usize) -> u64 {
        let mut n = (v as u64) & 0xffff_ffff;
        n = (n | (n << 16)) & 0x0000_ffff_0000_ffff;
        n = (n | (n << 8)) & 0x00ff_00ff_00ff_00ff;
        n = (n | (n << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
        n = (n | (n << 2)) & 0x3333_3333_3333_3333;
        n = (n | (n << 1)) & 0x5555_5555_5555_5555;
        n
    }
    spread(x) | (spread(y) << 1)
}

/// Reorder a spatially coherent point list so that every prefix is spread over
/// the whole contour.
///
/// Greedy early termination evaluates a prefix and gives up if its partial sum
/// falls below a bound. If the prefix were one connected arc, an occlusion
/// covering that arc would abort a pose that is in fact correct. Sampling the
/// coherent list with a golden-ratio stride makes any prefix a low-discrepancy
/// sample of the whole shape, so no single localised occlusion can dominate it.
fn stratify(points: &mut [ModelPoint]) {
    let n = points.len();
    if n < 3 {
        return;
    }
    let mut step = ((n as f32) * 0.618_034).round().max(1.0) as usize;
    while gcd(step, n) != 1 {
        step += 1;
        if step >= n {
            step = 1;
            break;
        }
    }
    let src = points.to_vec();
    for (j, dst) in points.iter_mut().enumerate() {
        *dst = src[(j * step) % n];
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matching::{ShapeModelBuilder, ShapeModelConfig, ShapeModelTuning};
    use vm_primitives::Image;

    /// A bright disc on a dark field, with a bright square parked in one
    /// corner of the ROI — the square stands in for the background structure a
    /// rectangular ROI drags in on a round part.
    fn disc_with_corner_blob(size: usize) -> Image<u8> {
        let mut data = vec![20u8; size * size];
        let (cx, cy, r) = (size as f32 / 2.0, size as f32 / 2.0, size as f32 * 0.3);
        for y in 0..size {
            for x in 0..size {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                if (dx * dx + dy * dy).sqrt() < r {
                    data[y * size + x] = 220;
                }
                if (12..32).contains(&x) && (12..32).contains(&y) {
                    data[y * size + x] = 220;
                }
            }
        }
        Image::from_vec(size, size, data).expect("valid image")
    }

    /// Non-zero everywhere except a square covering the corner blob.
    fn mask_excluding_corner(size: usize) -> Image<u8> {
        let mut data = vec![255u8; size * size];
        for y in 0..size {
            for x in 0..size {
                if x < 40 && y < 40 {
                    data[y * size + x] = 0;
                }
            }
        }
        Image::from_vec(size, size, data).expect("valid mask")
    }

    fn full_roi(size: usize) -> Rect2f {
        Rect2f {
            x: 4.0,
            y: 4.0,
            width: size as f32 - 8.0,
            height: size as f32 - 8.0,
        }
    }

    #[test]
    fn a_mask_drops_the_points_it_covers_and_keeps_the_rest() {
        const N: usize = 160;
        let img = disc_with_corner_blob(N);
        let mask = mask_excluding_corner(N);
        // Compare *extracted* point sets, so `max_points` decimation does not
        // sit between the mask and the assertion: level-0 `point_count` is
        // post-decimation and is not monotone in the number of points that
        // survived extraction (a bigger raw set decimates to a smaller one).
        let cfg = ShapeModelConfig {
            tuning: ShapeModelTuning {
                max_points: None,
                ..Default::default()
            },
            ..ShapeModelConfig::default()
        };

        let unmasked = ShapeModelBuilder::new()
            .build(img.as_view(), full_roi(N), &cfg)
            .expect("unmasked model builds");
        let masked = ShapeModelBuilder::new()
            .build_with_mask(img.as_view(), full_roi(N), Some(&mask.as_view()), &cfg)
            .expect("masked model builds");

        // The blob's own edges are gone...
        assert!(
            masked.point_count(0) < unmasked.point_count(0),
            "masking a structure inside the ROI must remove points: {} vs {}",
            masked.point_count(0),
            unmasked.point_count(0)
        );
        // ...and nothing that survived sits in the masked-out corner.
        for p in masked.reference_points() {
            assert!(
                !(p.x < 40.0 && p.y < 40.0),
                "point ({}, {}) survived inside the masked-out corner",
                p.x,
                p.y
            );
        }
        // The disc itself is untouched: the mask covers a corner, not the part.
        assert!(masked.point_count(0) > 50, "the disc should still be there");
    }

    /// The reason the mask matters, stated as a measurement rather than a
    /// count: background structure inside a rectangular ROI drags the model's
    /// default origin (the centroid of its points) off the part, which costs
    /// search radius and puts `ShapeMatch::position` somewhere that is not the
    /// feature. Masking it out puts the origin back on the disc's centre.
    #[test]
    fn masking_out_background_recentres_the_default_origin_on_the_part() {
        const N: usize = 160;
        let centre = Point2f::new(N as f32 / 2.0, N as f32 / 2.0);
        let img = disc_with_corner_blob(N);
        let mask = mask_excluding_corner(N);
        let cfg = ShapeModelConfig::default();

        let unmasked = ShapeModelBuilder::new()
            .build(img.as_view(), full_roi(N), &cfg)
            .expect("unmasked model builds");
        let masked = ShapeModelBuilder::new()
            .build_with_mask(img.as_view(), full_roi(N), Some(&mask.as_view()), &cfg)
            .expect("masked model builds");

        let off_unmasked = (unmasked.origin() - centre).norm();
        let off_masked = (masked.origin() - centre).norm();
        assert!(
            off_unmasked > 5.0,
            "the corner blob should pull the centroid well off the disc, got {off_unmasked}"
        );
        assert!(
            off_masked < 1.0,
            "with the blob masked out the centroid should sit on the disc, got {off_masked}"
        );
    }

    #[test]
    fn the_mask_applies_to_every_pyramid_level_not_just_level_zero() {
        const N: usize = 160;
        let img = disc_with_corner_blob(N);
        let mask = mask_excluding_corner(N);
        let model = ShapeModelBuilder::new()
            .build_with_mask(
                img.as_view(),
                full_roi(N),
                Some(&mask.as_view()),
                &ShapeModelConfig::default(),
            )
            .expect("masked model builds");

        assert!(model.num_levels() > 1, "need a coarse level to test");
        for level in 0..model.num_levels() {
            for (p, _) in model.reference_geometry(level) {
                assert!(
                    !(p.x < 40.0 && p.y < 40.0),
                    "level {level}: point ({}, {}) survived inside the masked-out corner",
                    p.x,
                    p.y
                );
            }
        }
    }

    #[test]
    fn a_mask_of_the_wrong_size_is_refused() {
        const N: usize = 160;
        let img = disc_with_corner_blob(N);
        let mask = mask_excluding_corner(N / 2);
        let err = ShapeModelBuilder::new()
            .build_with_mask(
                img.as_view(),
                full_roi(N),
                Some(&mask.as_view()),
                &ShapeModelConfig::default(),
            )
            .expect_err("a mask that does not cover the image is an error");
        assert!(matches!(err, Error::SizeMismatch { .. }));
    }

    #[test]
    fn reference_angle_rotates_the_model_frame_but_not_the_reference_geometry() {
        const N: usize = 160;
        const THETA: f32 = 0.7;
        let img = disc_with_corner_blob(N);
        let plain = ShapeModelBuilder::new()
            .build(img.as_view(), full_roi(N), &ShapeModelConfig::default())
            .expect("model builds");
        let turned = ShapeModelBuilder::new()
            .build(
                img.as_view(),
                full_roi(N),
                &ShapeModelConfig {
                    reference_angle: THETA,
                    ..ShapeModelConfig::default()
                },
            )
            .expect("model builds");

        assert_eq!(turned.reference_angle(), THETA);
        assert_eq!(plain.reference_angle(), 0.0);
        // Same extraction, so the same points survive in the same order —
        // `reference_angle` rotates the frame, it does not filter.
        assert_eq!(plain.point_count(0), turned.point_count(0));

        // In the *reference-image* frame the two models are identical...
        for (a, b) in plain
            .reference_geometry(0)
            .iter()
            .zip(turned.reference_geometry(0).iter())
        {
            assert!((a.0 - b.0).norm() < 1e-3, "{:?} vs {:?}", a.0, b.0);
            assert!((a.1 - b.1).norm() < 1e-3, "{:?} vs {:?}", a.1, b.1);
        }

        // ...and in the *model* frame the turned one is the plain one rotated
        // by -THETA about the origin.
        let (sin, cos) = (-THETA).sin_cos();
        let origin = plain.origin();
        for (a, b) in plain
            .model_geometry(0)
            .iter()
            .zip(turned.model_geometry(0).iter())
        {
            let d = a.0 - origin;
            let want = origin + Vec2f::new(cos * d.x - sin * d.y, sin * d.x + cos * d.y);
            assert!((want - b.0).norm() < 1e-3, "{want:?} vs {:?}", b.0);
        }
    }

    #[test]
    fn model_geometry_reports_every_level_in_one_comparable_frame() {
        const N: usize = 160;
        let img = disc_with_corner_blob(N);
        let model = ShapeModelBuilder::new()
            .build(img.as_view(), full_roi(N), &ShapeModelConfig::default())
            .expect("model builds");

        assert!(model.num_levels() > 1);
        let origin = model.origin();
        let radius0 = model
            .model_geometry(0)
            .iter()
            .fold(0.0f32, |m, (p, _)| m.max((p - origin).norm()));
        for level in 1..model.num_levels() {
            let r = model
                .model_geometry(level)
                .iter()
                .fold(0.0f32, |m, (p, _)| m.max((p - origin).norm()));
            // Levels are scaled back into level-0 units, so every level's
            // extent is the same object, within a coarse level's own pixel.
            assert!(
                (r - radius0).abs() < radius0 * 0.25,
                "level {level} extent {r} disagrees with level 0's {radius0}"
            );
        }
        assert!(model.model_geometry(model.num_levels()).is_empty());
    }
}
