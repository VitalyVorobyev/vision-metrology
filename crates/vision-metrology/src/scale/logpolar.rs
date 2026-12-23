//! [`estimate_scale_logpolar`]: scale (and, optionally, rotation) from a
//! log-polar ZNCC correlation — Fourier-Mellin's classic trick, without an
//! FFT.
//!
//! Both sides of the correlation are **synthesized edge-density rasters**,
//! not raw photometric patches: a [`ShapeModel`] stores teach-time edge
//! points, not pixels, so there is no reference *image* patch to
//! reach for. The model's own teach points are drawn straight into a
//! log-polar raster (a Gaussian dab per point, weighted by its own gradient
//! magnitude); the scene side runs [`Edge2DDetector`] over a crop around
//! `approx_center` and draws *its* edgels the same way. Comparing two
//! edge-density fields rather than two raw-intensity patches is also what
//! `matching::ShapeMatcher` itself does (gradient direction, not pixel
//! value) — a deliberate consistency, not an accident of implementation.

use core::num::NonZeroUsize;

use vm_primitives::{
    AsImageView, Edge2DConfig, Edge2DDetector, Error, Image, Point2f, Rect2f, Vec2f,
};

use crate::corr::{CorrConfig, CorrMetric, CorrTemplate, CorrTemplateConfig, find};
use crate::matching::ShapeModel;

use super::ScaleEstimate;

/// Log-polar template rows (radius) / columns (angle, 2° per column).
const LP_ROWS: usize = 96;
const LP_COLS: usize = 180;
/// `r_min` as a fraction of the model's own level-0 radius; floored at 2 px.
/// An edge through the centre looks the same at every scale, so rows further
/// in only add votes for a wrong one.
const MIN_RADIUS_FRACTION: f32 = 0.25;
/// `r_max` margin over the model's own level-0 radius.
const RADIUS_MARGIN: f32 = 1.15;
/// Gaussian sigma of the dab drawn for one edge point, and where it is cut.
const DAB_SIGMA: f32 = 0.85;
const DAB_REACH: f32 = 2.0;
/// Correlation pyramid levels. Halving drops an odd trailing row, so level
/// `l` can lose `2^l - 1` of them; three levels stay inside the
/// `RADIUS_MARGIN` rows, which hold no template edge.
const CORR_LEVELS: usize = 3;
/// Spare scene rows at each end of the search range. A correlation peak is
/// interpolated from its neighbours, and one on the last row has none.
const PAD_ROWS: usize = 1;

/// Parameters for [`estimate_scale_logpolar`].
#[derive(Debug, Clone, PartialEq)]
pub struct LogPolarScaleConfig {
    /// Scale search range, relative to the model's own taught scale
    /// (`1.0`). The scene's log-polar raster covers this whole range at the
    /// template's own log-radius resolution, so widening it costs more rows
    /// (and therefore more correlation work) — still one correlation, not
    /// a scan.
    pub scale_search: (f32, f32),
    /// Rotation search margin either side of zero, radians, at least 0. `None` (the
    /// default) assumes negligible rotation between teach and scene and
    /// searches scale only — cheaper, and the common case for a fixture
    /// that only drifts along its optical axis. `Some(margin)` widens the
    /// scene's angular range by `margin` on each side, rounded up to whole
    /// 2° columns, and reports the
    /// shift as `angle` — a rotation *larger* than `margin` is outside the
    /// search window and is not detected (no error; the correlation peak
    /// simply lands at the window edge). A margin of π covers every rotation,
    /// and a larger one is treated as π.
    pub angle_margin: Option<f32>,
    /// Edge detector used to build the scene's own edge-density raster.
    pub edge: Edge2DConfig,
}

impl Default for LogPolarScaleConfig {
    fn default() -> Self {
        Self {
            scale_search: (0.4, 2.5),
            angle_margin: None,
            edge: Edge2DConfig::default(),
        }
    }
}

/// Estimate scale (and, with [`LogPolarScaleConfig::angle_margin`] set,
/// rotation) via log-polar ZNCC correlation.
///
/// `score` is the underlying [`crate::corr::CorrMatch::score`] — ZNCC in
/// `[-1, 1]` — of the log-polar correlation, **not** comparable to
/// [`estimate_scale_moments`](super::estimate_scale_moments)'s fill-fraction
/// score.
///
/// Edges in the inner quarter of the model's radius do not count: they look much
/// alike at every scale. A part whose strong edges all lie there, such as a hub
/// with a faint rim, can be estimated far off.
///
/// `None` when the scene has no edge in the range of radii around `approx_center`.
///
/// # Errors
/// - [`Error::InvalidConfig`] when `scale_search` is not a positive, finite,
///   ordered range, when `angle_margin` is not finite or negative, when `edge` fails
///   [`Edge2DConfig::validate`], when `approx_center` is not finite, or when it is far
///   enough off-image that the scene crop does not overlap it.
/// - [`Error::InvalidConfig`] when `model` has no stored teach data
///   (format-3 document, or too few surviving points) — see
///   [`ShapeModel::resample_at`] for the same requirement and why.
/// - [`Error::Degenerate`] when the model's own radius is too small for a
///   meaningful log-radius range, or its points give a raster without contrast.
pub fn estimate_scale_logpolar(
    model: &ShapeModel,
    scene: impl AsImageView<Pixel = u8>,
    approx_center: Point2f,
    cfg: &LogPolarScaleConfig,
) -> Result<Option<ScaleEstimate>, Error> {
    let scene = scene.as_view();
    let (lo, hi) = cfg.scale_search;
    if !(lo > 0.0 && hi >= lo && hi.is_finite()) {
        return Err(Error::InvalidConfig(
            "estimate_scale_logpolar: scale_search must be positive, finite and ordered",
        ));
    }
    let angle_margin = cfg.angle_margin.unwrap_or(0.0);
    if !(angle_margin.is_finite() && angle_margin >= 0.0) {
        return Err(Error::InvalidConfig(
            "estimate_scale_logpolar: angle_margin must be finite and not negative",
        ));
    }
    if !(approx_center.x.is_finite() && approx_center.y.is_finite()) {
        return Err(Error::InvalidConfig(
            "estimate_scale_logpolar: approx_center must be finite",
        ));
    }
    let teach = model.teach_points().ok_or(Error::InvalidConfig(
        "estimate_scale_logpolar: this model has no stored teach-time edge data — see \
         ShapeModel::resample_at's docs for the same requirement",
    ))?;

    let r_ref = model
        .level(0)
        .map(|l| l.radius)
        .filter(|r| *r > 0.0)
        .ok_or(Error::Degenerate(
            "estimate_scale_logpolar: model has zero level-0 radius",
        ))?;
    let r_min = (r_ref * MIN_RADIUS_FRACTION).max(2.0);
    let r_max_ref = r_ref * RADIUS_MARGIN;
    if r_max_ref <= r_min * 1.2 {
        return Err(Error::Degenerate(
            "estimate_scale_logpolar: model radius too small for a log-polar range",
        ));
    }
    // Both rasters share one log-radius pitch, and the scene's row `PAD_ROWS`
    // is the template's row 0 at scale `lo`. A row offset is then exactly a
    // scale: `lo * exp((offset - PAD_ROWS) * pitch_r)`. The scene's range grows
    // to whole rows rather than stretching the pitch, and its inner radius is
    // not floored, since that would shift every offset.
    let pitch_r = (r_max_ref / r_min).ln() / LP_ROWS as f32;
    let rows_scene = LP_ROWS + 2 * PAD_ROWS + ((hi.ln() - lo.ln()) / pitch_r).ceil() as usize;
    let r_min_scene = r_min * lo * (-(PAD_ROWS as f32) * pitch_r).exp();
    let r_max_scene = r_min_scene * (rows_scene as f32 * pitch_r).exp();

    // The angular margin is whole columns for the same reason. Half a turn
    // each way is every rotation.
    let pitch_phi = core::f32::consts::TAU / LP_COLS as f32;
    let margin_cols = (angle_margin / pitch_phi).ceil();
    let margin_cols = margin_cols.min(0.5 * LP_COLS as f32) as usize;

    // ---- teach-side raster -------------------------------------------
    let teach_lp = LogPolarGrid {
        cols: LP_COLS,
        rows: LP_ROWS,
        r_start: r_min,
        phi_start: 0.0,
        pitch_r,
        pitch_phi,
    }
    .splat(teach.iter().map(|p| (p.d, p.strength)));

    // ---- scene-side raster -------------------------------------------
    // Capped so that no range or centre overflows the crop arithmetic.
    const FAR: f32 = 1.0e9;
    let half = (r_max_scene.min(FAR).ceil() as i64 + 2).max(4);
    let (sw, sh) = (scene.width() as i64, scene.height() as i64);
    let cx = approx_center.x.clamp(-2.0 * FAR, 2.0 * FAR).round() as i64;
    let cy = approx_center.y.clamp(-2.0 * FAR, 2.0 * FAR).round() as i64;
    let x0 = (cx - half).clamp(0, sw);
    let y0 = (cy - half).clamp(0, sh);
    let x1 = (cx + half + 1).clamp(0, sw);
    let y1 = (cy + half + 1).clamp(0, sh);
    if x1 <= x0 || y1 <= y0 {
        return Err(Error::InvalidConfig(
            "estimate_scale_logpolar: approx_center's crop does not overlap the scene",
        ));
    }
    let (crop_w, crop_h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let crop = scene.subview(x0 as usize, y0 as usize, crop_w, crop_h)?;
    let crop_center = Point2f::new(approx_center.x - x0 as f32, approx_center.y - y0 as f32);

    let mut det = Edge2DDetector::new();
    let edgels = det.detect(crop, &cfg.edge)?;
    let scene_lp = LogPolarGrid {
        cols: LP_COLS + 2 * margin_cols,
        rows: rows_scene,
        r_start: r_min_scene,
        phi_start: -(margin_cols as f32) * pitch_phi,
        pitch_r,
        pitch_phi,
    }
    .splat(edgels.iter().map(|e| (e.p - crop_center, e.strength)));

    // ---- correlate: translation in (phi, log r) is (angle, log scale) --
    let template = CorrTemplate::from_image(
        teach_lp.as_view(),
        Rect2f {
            x: 0.0,
            y: 0.0,
            width: LP_COLS as f32,
            height: LP_ROWS as f32,
        },
        &CorrTemplateConfig {
            rotation: false,
            max_levels: NonZeroUsize::new(CORR_LEVELS),
            ..CorrTemplateConfig::default()
        },
    )?;
    if scene_lp.data().iter().all(|&v| v == 0) {
        return Ok(None);
    }
    let m = find(
        &template,
        scene_lp.as_view(),
        &CorrConfig {
            rotation: false,
            metric: CorrMetric::Zncc,
            ..CorrConfig::default()
        },
    )?
    .ok_or(Error::Degenerate(
        "estimate_scale_logpolar: the scene does not correlate with the model",
    ))?;

    let x0f = m.position.x - 0.5 * (LP_COLS as f32 - 1.0);
    let y0f = m.position.y - 0.5 * (LP_ROWS as f32 - 1.0);
    let scale = (lo * ((y0f - PAD_ROWS as f32) * pitch_r).exp()).clamp(lo, hi);
    let angle = cfg
        .angle_margin
        .map(|_| (x0f - margin_cols as f32) * pitch_phi);

    Ok(Some(ScaleEstimate {
        scale,
        angle,
        score: m.score,
    }))
}

/// Sampling of a log-polar raster. Cell `(col, row)` is centred at angle
/// `phi_start + (col + 0.5) * pitch_phi` and radius
/// `r_start * exp((row + 0.5) * pitch_r)`, as in [`crate::warp::Map::log_polar`].
struct LogPolarGrid {
    cols: usize,
    rows: usize,
    r_start: f32,
    phi_start: f32,
    pitch_r: f32,
    pitch_phi: f32,
}

impl LogPolarGrid {
    /// Draw each `(offset from the centre, strength)` as a Gaussian dab.
    ///
    /// Drawing in log-polar space, rather than resampling a Cartesian raster,
    /// keeps every point visible at any radius: a dab is `DAB_SIGMA` pixels
    /// wide, or `DAB_SIGMA` cells where a cell is larger than a pixel.
    /// Overlapping dabs take the maximum, so dense edges do not outweigh
    /// sparse ones.
    ///
    /// The distance is measured in pixels, not in cells. Cells shrink without
    /// limit towards the centre, so a dab sized in cells would spread a point
    /// near the centre over the whole raster.
    fn splat(&self, points: impl Iterator<Item = (Vec2f, f32)>) -> Image<u8> {
        let (cols, rows) = (self.cols as f32, self.rows as f32);
        let mut data = vec![0u8; self.cols * self.rows];
        let row_radius: Vec<f32> = (0..self.rows)
            .map(|y| self.r_start * ((y as f32 + 0.5) * self.pitch_r).exp())
            .collect();
        let row_at = |radius: f32| (radius / self.r_start).ln() / self.pitch_r - 0.5;
        for (d, strength) in points {
            let r = d.norm();
            if !(r.is_finite() && r > f32::EPSILON) {
                continue;
            }
            // Pixels, along the radius and across it.
            let sigma_r = DAB_SIGMA * (r * self.pitch_r).max(1.0);
            let sigma_t = DAB_SIGMA * (r * self.pitch_phi).max(1.0);

            // `ln` of a radius at or below zero is not finite, and the
            // comparisons then keep the raster's own first row.
            let row0 = row_at(r - DAB_REACH * sigma_r).ceil().max(0.0);
            let row1 = row_at(r + DAB_REACH * sigma_r).floor().min(rows - 1.0);
            if row0 > row1 {
                continue;
            }
            let amp = strength.clamp(0.0, 255.0);
            let col = (d.y.atan2(d.x) - self.phi_start) / self.pitch_phi - 0.5;
            // With a margin the grid covers more than one turn, so a point can
            // appear in it more than once.
            let turn = LP_COLS as f32;
            for y in row0 as usize..=row1 as usize {
                // The squared distance between the point and a cell at angle
                // `a` from it is `(rc - r)^2 + 4 r rc sin^2(a / 2)`.
                let rc = row_radius[y];
                let amp = amp * gauss((rc - r) / sigma_r);
                let chord = 2.0 * (r * rc).sqrt() / sigma_t;
                // Half a turn is the farthest a cell can be from the point.
                let half_angle = (DAB_REACH / chord).min(1.0).asin();
                let half_col = 2.0 * half_angle / self.pitch_phi;
                let first = ((-half_col - col) / turn).ceil() as i32;
                let last = ((cols - 1.0 + half_col - col) / turn).floor() as i32;
                for k in first..=last {
                    let col = col + k as f32 * turn;
                    let col0 = (col - half_col).ceil().max(0.0);
                    let col1 = (col + half_col).floor().min(cols - 1.0);
                    if col0 > col1 {
                        continue;
                    }
                    let (x0, x1) = (col0 as usize, col1 as usize);
                    let cells = &mut data[y * self.cols..][x0..=x1];
                    for (x, cell) in (x0..).zip(cells) {
                        let half = 0.5 * (x as f32 - col) * self.pitch_phi;
                        let w = gauss(chord * half.sin());
                        // `+ 0.5` rounds in the truncating cast.
                        *cell = (*cell).max((amp * w + 0.5) as u8);
                    }
                }
            }
        }
        Image::from_vec(self.cols, self.rows, data).expect("dimensions match the buffer")
    }
}

#[inline]
fn gauss(u: f32) -> f32 {
    (-0.5 * u * u).exp()
}

#[cfg(test)]
mod tests {
    use super::{LogPolarScaleConfig, estimate_scale_logpolar};
    use crate::matching::{ShapeModel, ShapeModelBuilder, ShapeModelConfig};
    use vm_primitives::{Image, Point2f, Rect2f};

    fn disc(size: usize, cx: f32, cy: f32, r: f32) -> Image<u8> {
        let mut data = vec![25u8; size * size];
        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if (dx * dx + dy * dy).sqrt() < r {
                    data[y * size + x] = 230;
                }
            }
        }
        Image::from_vec(size, size, data).expect("valid image")
    }

    #[test]
    fn recovers_the_scale_of_a_larger_disc() {
        let teach_img = disc(220, 110.0, 110.0, 30.0);
        let roi = Rect2f {
            x: 40.0,
            y: 40.0,
            width: 140.0,
            height: 140.0,
        };
        let model = ShapeModelBuilder::new()
            .build(teach_img.as_view(), roi, &ShapeModelConfig::default())
            .expect("model builds");

        let scene_img = disc(220, 110.0, 110.0, 45.0);
        let est = estimate_scale_logpolar(
            &model,
            scene_img.as_view(),
            Point2f::new(110.0, 110.0),
            &LogPolarScaleConfig::default(),
        )
        .expect("a valid config")
        .expect("edges");
        assert!(
            (est.scale - 1.5).abs() < 0.02,
            "expected scale near 1.5, got {}",
            est.scale
        );
        assert!(est.angle.is_none());
    }

    /// A disc of radius `r` with a one-pixel linear edge ramp, so a
    /// fractional radius is represented.
    fn smooth_disc(size: usize, cx: f32, cy: f32, r: f32) -> Image<u8> {
        let data = (0..size * size)
            .map(|i| {
                let (dx, dy) = ((i % size) as f32 - cx, (i / size) as f32 - cy);
                let cover = (r + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0);
                (25.0 + 205.0 * cover).round() as u8
            })
            .collect();
        Image::from_vec(size, size, data).expect("valid image")
    }

    fn disc_model(r: f32) -> ShapeModel {
        let size = 2 * (r as usize + 24);
        let c = 0.5 * size as f32;
        let roi = Rect2f {
            x: 4.0,
            y: 4.0,
            width: size as f32 - 8.0,
            height: size as f32 - 8.0,
        };
        ShapeModelBuilder::new()
            .build(
                smooth_disc(size, c, c, r).as_view(),
                roi,
                &ShapeModelConfig::default(),
            )
            .expect("model builds")
    }

    /// The scale is read off a row index of the log-polar raster, so the
    /// tolerance is a quarter of its row pitch, plus a quarter pixel of edge
    /// position at the scene's radius. The pitch is 2.0 % to 2.8 %.
    ///
    /// The radii cover both ends: a taught radius under 31 px puts the scene's
    /// inner radius below 1 px, and at a scene radius over 100 px a row spans
    /// several pixels.
    #[test]
    fn scale_error_stays_within_the_log_polar_pitch_for_every_model_radius() {
        let mut failed = Vec::new();
        for r in [
            12.0f32, 16.0, 20.0, 25.0, 31.0, 40.0, 60.0, 100.0, 140.0, 200.0,
        ] {
            let model = disc_model(r);
            let r_ref = model.level(0).expect("level 0").radius;
            let pitch = (r_ref * 1.15 / (0.08 * r_ref).max(2.0)).ln() / 96.0;
            for scale in [0.5f32, 0.63, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0] {
                let rs = r * scale;
                let size = 2 * (rs as usize + 24);
                // Off the pixel grid, so the crop centre is not symmetric.
                let (cx, cy) = (0.5 * size as f32 + 0.3, 0.5 * size as f32 - 0.4);
                let est = estimate_scale_logpolar(
                    &model,
                    smooth_disc(size, cx, cy, rs).as_view(),
                    Point2f::new(cx, cy),
                    &LogPolarScaleConfig::default(),
                );
                let tol = 0.25 * pitch + 0.25 / rs;
                match est {
                    Ok(Some(e)) if (e.scale / scale - 1.0).abs() <= tol => {}
                    _ => failed.push((r, scale, est.map(|e| e.map(|e| e.scale)), tol)),
                }
            }
        }
        assert!(
            failed.is_empty(),
            "(radius, scale, estimate, tolerance): {failed:#?}"
        );
    }

    #[test]
    fn a_scale_at_either_end_of_the_search_range_is_found() {
        let model = disc_model(25.0);
        for (range, scale) in [
            ((0.4, 2.5), 0.4f32),
            ((0.4, 2.5), 2.5),
            ((0.8, 0.8), 0.8),
            ((1.9, 2.1), 2.0),
        ] {
            let est = estimate_scale_logpolar(
                &model,
                smooth_disc(180, 90.0, 90.0, 25.0 * scale).as_view(),
                Point2f::new(90.0, 90.0),
                &LogPolarScaleConfig {
                    scale_search: range,
                    ..Default::default()
                },
            )
            .expect("a valid config")
            .expect("edges");
            assert!(
                (est.scale / scale - 1.0).abs() < 0.01,
                "range {range:?}: expected {scale}, got {}",
                est.scale
            );
        }
    }

    /// A uniform value in `0..1` from a seed.
    fn uniform(seed: u32) -> f32 {
        let mut z = seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
        z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
        z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
        (z ^ (z >> 16)) as f32 / u32::MAX as f32
    }

    /// Edge positions of the two-tone parts, in fractions of the radius.
    const TONE_EDGES: [f32; 6] = [0.0, 0.004, 0.01, 0.03, 0.1, 0.35];

    /// Grey level at `(x, y)` px from the centre of part `(kind, k)` drawn at
    /// radius `r`, with one-pixel edge ramps.
    fn corpus_part(kind: u32, k: u32, x: f32, y: f32, r: f32) -> f32 {
        let q = |j: u32| uniform(kind * 7919 + k * 131 + j);
        let ramp = |d: f32| (d + 0.5).clamp(0.0, 1.0);
        let hole = |hx: f32, hy: f32, hr: f32| (x - hx * r).hypot(y - hy * r) - hr * r;
        let disc = r - x.hypot(y);
        let cover = match kind {
            // Two tones, split by an edge through or near the centre.
            0 => ramp(disc) * (0.45 + 0.55 * ramp(x - TONE_EDGES[k as usize] * r)),
            // Three tones, split by two edges near the centre.
            1 => {
                let (sn, cs) = (core::f32::consts::PI * q(0)).sin_cos();
                let (u, v) = (x * cs + y * sn, y * cs - x * sn);
                let near = ramp(u - 0.02 * (q(1) - 0.5) * r);
                let off = ramp(v - 0.3 * (q(2) - 0.5) * r);
                ramp(disc) * (0.4 + 0.3 * near + 0.3 * off)
            }
            // A disc with an off-centre hole.
            2 => {
                let (hx, hy) = (0.9 * (q(0) - 0.5), 0.9 * (q(1) - 0.5));
                ramp(disc.min(hole(hx, hy, 0.15 + 0.25 * q(2))))
            }
            // A convex polygon of three to seven sides, with rounded corners.
            3 => {
                let n = 3 + (5.0 * q(0)) as u32;
                let side = |i: u32| {
                    let turn = (i as f32 + 0.5 * q(10 + i)) / n as f32 + q(1);
                    let (sn, cs) = (core::f32::consts::TAU * turn).sin_cos();
                    (0.45 + 0.45 * q(20 + i)) * r - (x * cs + y * sn)
                };
                ramp((0..n).map(side).fold(disc, f32::min))
            }
            // A box with an off-centre hole.
            _ => {
                let walls = (0.9 * r - x.abs()).min((0.4 + 0.4 * q(0)) * r - y.abs());
                let (hx, hy) = (0.35 * (q(1) + 0.3), 0.3 * (0.5 - q(2)));
                ramp(walls.min(hole(hx, hy, 0.12 + 0.2 * q(3))))
            }
        };
        30.0 + 180.0 * cover
    }

    /// Varied parts at known scales, scored by the part's radius in the scene.
    ///
    /// The parts have edges through and near the reference point, where the
    /// cells of a log-polar raster are far smaller than a pixel, and where an
    /// edge looks the same at every scale.
    #[test]
    fn varied_parts_are_read_at_their_true_scale() {
        const SCALES: [f32; 7] = [0.4, 0.55, 0.75, 1.0, 1.3, 1.8, 2.5];
        let draw = |kind, k, size: usize, c: Point2f, r: f32| {
            let grey = |i: usize| {
                let (x, y) = ((i % size) as f32 - c.x, (i / size) as f32 - c.y);
                corpus_part(kind, k, x, y, r).round() as u8
            };
            Image::from_vec(size, size, (0..size * size).map(grey).collect()).expect("valid image")
        };
        let (mut cases, mut wrong) = (0, Vec::new());
        for (kind, k) in (0..5).flat_map(|kind| (0..6).map(move |k| (kind, k))) {
            for (i, r) in [10.0f32, 16.0, 28.0, 60.0, 110.0, 200.0]
                .into_iter()
                .enumerate()
            {
                let size = 2 * (r as usize + 20);
                let c = 0.5 * size as f32;
                let roi = Rect2f {
                    x: 4.0,
                    y: 4.0,
                    width: size as f32 - 8.0,
                    height: size as f32 - 8.0,
                };
                let teach = draw(kind, k, size, Point2f::new(c, c), r);
                let model = ShapeModelBuilder::new()
                    .build(teach.as_view(), roi, &ShapeModelConfig::default())
                    .expect("model builds");
                // The reference point is the edge centroid, not the centre.
                let off = (model.origin().x - c, model.origin().y - c);

                // Three of the scales for each part and size.
                for scale in (0..3).map(|j| SCALES[(kind as usize + k as usize + i + 2 * j) % 7]) {
                    let rs = r * scale;
                    if rs > 250.0 {
                        continue;
                    }
                    let size = (2.2 * rs) as usize + 40;
                    let c = Point2f::new(0.5 * size as f32 + 0.3, 0.5 * size as f32 - 0.4);
                    let est = estimate_scale_logpolar(
                        &model,
                        draw(kind, k, size, c, rs).as_view(),
                        Point2f::new(c.x + scale * off.0, c.y + scale * off.1),
                        &LogPolarScaleConfig::default(),
                    );
                    // Under 8 px the edges are too close together to hold a
                    // tolerance, but there must be an estimate.
                    let tol = match rs {
                        15.0.. => 0.015,
                        8.0.. => 0.03,
                        _ => f32::INFINITY,
                    };
                    cases += 1;
                    match est {
                        Ok(Some(e)) if (e.scale / scale - 1.0).abs() <= tol => {}
                        _ => wrong.push((kind, k, r, scale, est.map(|e| e.map(|e| e.scale)))),
                    }
                }
            }
        }
        assert!(cases > 450, "{cases}");
        assert!(
            wrong.is_empty(),
            "{} of {cases} wrong, (kind, k, radius, scale, estimate): {wrong:#?}",
            wrong.len()
        );
    }

    /// An off-centre notch gives the disc a direction.
    fn notched_disc(size: usize, r: f32, angle: f32) -> Image<u8> {
        let c = 0.5 * size as f32;
        let mut img = smooth_disc(size, c, c, r);
        let (nx, ny) = (c + 0.7 * r * angle.cos(), c + 0.7 * r * angle.sin());
        for (i, v) in img.data_mut().iter_mut().enumerate() {
            let (dx, dy) = ((i % size) as f32 - nx, (i / size) as f32 - ny);
            let cover = (0.4 * r + 0.5 - dx.hypot(dy)).clamp(0.0, 1.0);
            *v = (f32::from(*v) * (1.0 - cover) + 25.0 * cover).round() as u8;
        }
        img
    }

    #[test]
    fn the_angle_margin_recovers_a_rotation_with_the_scale() {
        for r in [20.0f32, 90.0] {
            let size = 2 * (r as usize + 24);
            let roi = Rect2f {
                x: 4.0,
                y: 4.0,
                width: size as f32 - 8.0,
                height: size as f32 - 8.0,
            };
            let model = ShapeModelBuilder::new()
                .build(
                    notched_disc(size, r, 0.0).as_view(),
                    roi,
                    &ShapeModelConfig::default(),
                )
                .expect("model builds");
            // The model's reference point is its edge centroid, not the disc's.
            let c0 = 0.5 * size as f32;
            let off = (model.origin().x - c0, model.origin().y - c0);
            for (angle, scale) in [(0.3f32, 1.3f32), (-0.4, 0.8), (0.0, 1.5)] {
                let scene_size = 2 * ((r * scale) as usize + 24);
                let c = 0.5 * scene_size as f32;
                let (sn, cs) = angle.sin_cos();
                let est = estimate_scale_logpolar(
                    &model,
                    notched_disc(scene_size, r * scale, angle).as_view(),
                    Point2f::new(
                        c + scale * (cs * off.0 - sn * off.1),
                        c + scale * (sn * off.0 + cs * off.1),
                    ),
                    &LogPolarScaleConfig {
                        // Not a whole number of columns.
                        angle_margin: Some(0.45),
                        ..Default::default()
                    },
                )
                .expect("a valid config")
                .expect("edges");
                let got = est.angle.expect("angle measured");
                assert!(
                    (got - angle).abs() < 0.0175 && (est.scale / scale - 1.0).abs() < 0.02,
                    "r {r}: expected angle {angle} scale {scale}, got {got} and {}",
                    est.scale
                );
            }
        }
    }

    #[test]
    fn an_angle_margin_over_half_a_turn_is_half_a_turn() {
        let size = 120;
        let scene = notched_disc(size, 36.0, 0.0);
        let roi = Rect2f {
            x: 4.0,
            y: 4.0,
            width: size as f32 - 8.0,
            height: size as f32 - 8.0,
        };
        let model = ShapeModelBuilder::new()
            .build(scene.as_view(), roi, &ShapeModelConfig::default())
            .expect("model builds");
        let run = |margin| {
            let cfg = LogPolarScaleConfig {
                angle_margin: Some(margin),
                ..Default::default()
            };
            estimate_scale_logpolar(&model, scene.as_view(), model.origin(), &cfg)
                .expect("a valid config")
                .expect("edges")
        };
        let half = run(core::f32::consts::PI);
        let angle = half.angle.expect("angle measured");
        assert!(
            angle.abs() < 0.0175 && (half.scale - 1.0).abs() < 0.01,
            "{half:?}"
        );
        for margin in [3.2, 100.0, 1.0e30, f32::MAX] {
            assert_eq!(run(margin), half, "margin {margin}");
        }
    }

    #[test]
    fn extreme_ranges_and_centres_do_not_overflow() {
        let model = disc_model(30.0);
        let scene = smooth_disc(120, 60.0, 60.0, 30.0);
        let run = |center: Point2f, scale_search| {
            let cfg = LogPolarScaleConfig {
                scale_search,
                ..Default::default()
            };
            estimate_scale_logpolar(&model, scene.as_view(), center, &cfg)
        };
        let c = Point2f::new(60.0, 60.0);
        for range in [(1.0e-30, 1.0e30), (0.5, f32::MAX)] {
            let est = run(c, range).unwrap().expect("the disc is there");
            assert!((est.scale - 1.0).abs() < 0.03, "{range:?}: {est:?}");
        }
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e30] {
            assert!(run(Point2f::new(bad, 60.0), (0.4, 2.5)).is_err());
            assert!(run(Point2f::new(60.0, bad), (0.4, 2.5)).is_err());
        }
    }

    #[test]
    fn non_finite_search_ranges_are_rejected() {
        let model = disc_model(30.0);
        let scene = smooth_disc(120, 60.0, 60.0, 30.0);
        for (scale_search, angle_margin) in [
            ((0.4, f32::INFINITY), None),
            ((f32::NAN, 2.0), None),
            ((0.4, 2.5), Some(f32::INFINITY)),
            ((0.4, 2.5), Some(f32::NAN)),
            ((0.4, 2.5), Some(-0.1)),
        ] {
            let cfg = LogPolarScaleConfig {
                scale_search,
                angle_margin,
                ..Default::default()
            };
            assert!(
                estimate_scale_logpolar(&model, scene.as_view(), Point2f::new(60.0, 60.0), &cfg)
                    .is_err()
            );
        }
    }

    #[test]
    fn a_scene_without_edges_has_no_estimate() {
        let model = disc_model(30.0);
        let flat = Image::new_fill(120, 120, 90u8);
        let at = Point2f::new(60.0, 60.0);
        let cfg = LogPolarScaleConfig::default();
        assert_eq!(estimate_scale_logpolar(&model, &flat, at, &cfg), Ok(None));
        let bad_edges = LogPolarScaleConfig {
            edge: vm_primitives::Edge2DConfig {
                hysteresis: vm_primitives::Hysteresis::Manual {
                    low: f32::NAN,
                    high: 1.0,
                },
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(estimate_scale_logpolar(&model, &flat, at, &bad_edges).is_err());
    }

    #[test]
    fn rejects_an_unordered_scale_search_range() {
        let teach_img = disc(220, 110.0, 110.0, 30.0);
        let roi = Rect2f {
            x: 40.0,
            y: 40.0,
            width: 140.0,
            height: 140.0,
        };
        let model = ShapeModelBuilder::new()
            .build(teach_img.as_view(), roi, &ShapeModelConfig::default())
            .expect("model builds");
        let scene_img = disc(220, 110.0, 110.0, 30.0);
        let cfg = LogPolarScaleConfig {
            scale_search: (2.0, 0.5),
            ..Default::default()
        };
        assert!(
            estimate_scale_logpolar(
                &model,
                scene_img.as_view(),
                Point2f::new(110.0, 110.0),
                &cfg
            )
            .is_err()
        );
    }
}
