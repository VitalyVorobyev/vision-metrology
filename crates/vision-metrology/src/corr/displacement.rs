//! Two-stage subpixel inter-frame shift.
//!
//! Stage 1 is a rotation-off ZNCC search (corrmatch, bounded to a small
//! margin around the window's previous position) with corrmatch's own
//! quadratic-peak subpixel refinement. Stage 2 (default) is
//! translation-only inverse-compositional Lucas-Kanade, implemented here:
//! a least-squares fit of the shift together with a gain and an offset, on
//! the window's own Scharr gradient, resampling `curr` each iteration.
//! Stage 1 alone is what a plain correlation tracker reports; stage 2
//! removes its bias toward integer pixel positions ("pixel-locking") — see
//! `tests/accuracy.rs`'s `displacement_quadratic` vs `displacement_lk` rows
//! for the measured difference. Both stages ignore a change of gain and
//! offset between the images.

use nalgebra::{Matrix3, Vector3};
use vm_primitives::{AsImageView, Error, ImageView, Vec2f};

use super::adapter::{copy_bounds, corr_view, map_corr_err, rect_bounds};
use super::config::{CorrMetric, DisplacementConfig, Refine};

/// Whether a [`Displacement`] holds a shift to use, or why not.
///
/// A name shared with [`TranslationStatus`](super::TranslationStatus) means the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DisplacementStatus {
    /// The window matches better than one pixel further on every side that was searched.
    Accepted,
    /// All pixels of the window, or of every place it was compared with, are equal. There is
    /// no shift.
    LowTexture,
    /// The best score is below [`DisplacementConfig::min_score`]: the content changed, or it
    /// moved further than was searched.
    LowScore,
    /// The window matches better just outside the search radius than inside it, and at a score
    /// that reaches the floor. Raise [`DisplacementConfig::search`] to the largest motion you
    /// expect.
    SearchBoundary,
    /// The window was found against an edge of `curr`. A placement further out could match
    /// better and cannot be checked, so the shift is either right or too short: the content
    /// may have left the image in part.
    ImageEdge,
}

impl DisplacementStatus {
    /// Stable diagnostic name, also used by Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::LowTexture => "low_texture",
            Self::LowScore => "low_score",
            Self::SearchBoundary => "search_boundary",
            Self::ImageEdge => "image_edge",
        }
    }
}

/// Result of [`displacement`]: subpixel shift from `prev` to `curr`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Displacement {
    /// `curr` position minus `prev` position, in pixels. `None` only with
    /// [`DisplacementStatus::LowTexture`]. With `LowScore` and `SearchBoundary` it is the best
    /// place inside the search radius, without the refinement: evidence, not a measurement.
    pub shift: Option<Vec2f>,
    /// Stage-1 (corrmatch ZNCC) score of the match, `None` where `shift` is. Stage 2
    /// (Lucas-Kanade) only refines `shift` — it has no score of its own, so
    /// this is unchanged by which [`Refine`] mode ran.
    pub score: Option<f32>,
    /// Check it before using `shift`: only [`Accepted`](DisplacementStatus::Accepted) is a
    /// measurement.
    pub status: DisplacementStatus,
}

impl Displacement {
    fn low_texture() -> Self {
        Self {
            shift: None,
            score: None,
            status: DisplacementStatus::LowTexture,
        }
    }
}

/// Tracks `cfg.window` (in `prev`) into `curr`.
///
/// A positive gain and an offset between the two images do not move the
/// result, as long as neither saturates. If [`Refine::LucasKanade`] would
/// move more than 1 px from the correlation peak on either axis, the peak
/// itself is returned.
///
/// A window that cannot be found is a result and not an error:
/// [`Displacement::status`] says why. An equal match outside the search radius does not
/// count as a better one.
///
/// # Limits
/// Light that changes unevenly over the window does move the shift: a ramp
/// of 60 grey levels across a 24 px window moved it by 0.17 px rms, on
/// texture with a standard deviation of 18 grey levels.
///
/// The search covers only placements where the whole window lies inside
/// `curr`. If the content moved partly out of the image, the best remaining
/// placement can be returned with a high score. It mostly lies against the edge,
/// and [`Displacement::status`] is then [`DisplacementStatus::ImageEdge`]. So is a
/// right shift that ends there, also one of 0: a window that touches the edge of the image
/// is never accepted while it stands still. Content that left the image by 1.5 px or more
/// can also match somewhere inside, and is then accepted: 5 of 60 windows on sharp texture
/// at a score of 0.7, and scores up to 0.8 on smooth texture. A window at least `cfg.search` pixels from every edge of
/// `curr` has neither problem.
///
/// An axis with a search radius of 0 is held at a shift of 0, and motion
/// along it is not detected. That suits a window that holds only edges
/// parallel to that axis: they say nothing about the shift along themselves,
/// and a search there returns noise.
///
/// Allocates per call (a copy of the window, a copy of the bounded search
/// region, and — under [`Refine::LucasKanade`] — three buffers sized to
/// the window); no persistent scratch is kept, since this is a plain function
/// rather than a reusable extractor.
///
/// # Errors
/// [`Error::InvalidConfig`] if `cfg.window` does not overlap `prev`, is
/// smaller than 2x2, or its bounded search region does not fit inside
/// `curr`, which includes a negative search radius, or if `cfg.min_score` is
/// outside -1 to 1.
pub fn displacement(
    prev: impl AsImageView<Pixel = u8>,
    curr: impl AsImageView<Pixel = u8>,
    cfg: &DisplacementConfig,
) -> Result<Displacement, Error> {
    let prev = prev.as_view();
    let curr = curr.as_view();
    if cfg
        .min_score
        .is_some_and(|floor| !CorrMetric::Zncc.can_reach(floor))
    {
        return Err(Error::InvalidConfig(
            "corr::displacement: min_score must be in [-1, 1]",
        ));
    }
    let (wx0, wy0, tw, th) = rect_bounds(prev.width(), prev.height(), cfg.window)?;
    if tw < 2 || th < 2 {
        return Err(Error::InvalidConfig(
            "corr::displacement: window must be at least 2x2",
        ));
    }
    let tpl_data = copy_bounds(&prev, wx0, wy0, tw, th);
    let template = corrmatch::Template::new(tpl_data.clone(), tw, th).map_err(map_corr_err)?;
    let window = Window {
        template,
        origin: (wx0 as i64, wy0 as i64),
        size: (tw, th),
    };

    // Stage 1: bounded ZNCC search in a `search`-pixel margin around the
    // window's `prev` position — never the whole scene, so this stays cheap
    // and cannot lock onto a distant, unrelated peak.
    let radius = (i64::from(cfg.search.0), i64::from(cfg.search.1));
    let Some(mut m) = window.search(&curr, (0, 0), radius, None)? else {
        return Ok(Displacement::low_texture());
    };
    let unrefined = |m: &Placement, status| Displacement {
        shift: Some(m.shift),
        score: Some(m.score),
        status,
    };

    let reaches_floor = |score: f32| cfg.min_score.is_none_or(|floor| score >= floor);

    // A best placement on the search radius is a peak only if the next pixel
    // out is no better. Look there, which also gives the subpixel fit its
    // missing neighbour. A tie, as along a straight edge, is no evidence that
    // the content went further. An axis with radius 0 is not searched at all.
    let searched = (radius.0 > 0, radius.1 > 0);
    let nearest = |s: Vec2f| (s.x.round() as i64, s.y.round() as i64);
    let (px, py) = nearest(m.shift);
    let on_limit = (
        searched.0 && px.abs() >= radius.0,
        searched.1 && py.abs() >= radius.1,
    );
    if on_limit.0 || on_limit.1 {
        let around = (i64::from(searched.0), i64::from(searched.1));
        if let Some(wider) = window.search(&curr, (px, py), around, Some(1))? {
            let (px, py) = nearest(wider.shift);
            let outside =
                (searched.0 && px.abs() > radius.0) || (searched.1 && py.abs() > radius.1);
            if !outside {
                m = wider;
            } else if wider.score > m.score && reaches_floor(wider.score) {
                return Ok(unrefined(&m, DisplacementStatus::SearchBoundary));
            }
        }
    }

    if !reaches_floor(m.score) {
        return Ok(unrefined(&m, DisplacementStatus::LowScore));
    }

    let shift = match cfg.refine {
        Refine::None => m.shift,
        Refine::LucasKanade { iters } => lucas_kanade_translation(
            &tpl_data,
            window.size,
            &curr,
            window.origin,
            m.shift,
            searched,
            iters,
        ),
    };

    // The peak decides, and the refined shift where it went past the edge.
    let at_edge = |searched: bool, origin: i64, size: usize, len: usize, peak: f32, shift: f32| {
        let last = len as i64 - size as i64 - origin;
        let peak = peak.round() as i64;
        searched
            && (peak <= -origin || peak >= last || shift < -origin as f32 || shift > last as f32)
    };
    let (ox, oy) = window.origin;
    let on_edge = at_edge(searched.0, ox, tw, curr.width(), m.shift.x, shift.x)
        || at_edge(searched.1, oy, th, curr.height(), m.shift.y, shift.y);
    Ok(Displacement {
        shift: Some(shift),
        score: Some(m.score),
        status: if on_edge {
            DisplacementStatus::ImageEdge
        } else {
            DisplacementStatus::Accepted
        },
    })
}

/// A placement of the window found by correlation.
struct Placement {
    shift: Vec2f,
    score: f32,
}

/// The window and where it sat in `prev`.
struct Window {
    template: corrmatch::Template,
    origin: (i64, i64),
    size: (usize, usize),
}

impl Window {
    /// Best ZNCC placement in `curr` within `radius` pixels of the shift
    /// `centre`, over the placements that lie inside the image. `None` when the window or all
    /// of these places are flat.
    /// `max_levels` caps the search pyramid.
    fn search(
        &self,
        curr: &ImageView<'_, u8>,
        centre: (i64, i64),
        radius: (i64, i64),
        max_levels: Option<usize>,
    ) -> Result<Option<Placement>, Error> {
        // `i64`, so that no `i32` radius overflows.
        let (x, y) = (self.origin.0 + centre.0, self.origin.1 + centre.1);
        let (tw, th) = (self.size.0 as i64, self.size.1 as i64);
        let x0 = (x - radius.0).max(0);
        let y0 = (y - radius.1).max(0);
        let x1 = (x + tw + radius.0).min(curr.width() as i64);
        let y1 = (y + th + radius.1).min(curr.height() as i64);
        if x1 - x0 < tw || y1 - y0 < th {
            return Err(Error::InvalidConfig(
                "corr::displacement: bounded search region does not fit inside curr",
            ));
        }
        let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let scene_data = copy_bounds(curr, x0 as usize, y0 as usize, w, h);
        let view = corr_view(&scene_data, w, h)?;

        let mut cfg = corrmatch::CompileConfig::default();
        if let Some(levels) = max_levels {
            cfg.max_levels = levels;
        }
        let compiled = match self.template.compile(&cfg) {
            Ok(compiled) => compiled,
            Err(corrmatch::CorrMatchError::DegenerateTemplate { .. }) => return Ok(None),
            Err(e) => return Err(map_corr_err(e)),
        };
        let m = corrmatch::Matcher::new(compiled, corrmatch::MatchConfig::default())
            .and_then(|matcher| matcher.best_match(view))
            .map_err(map_corr_err)?;
        Ok(m.map(|m| Placement {
            shift: Vec2f::new(
                (x0 - self.origin.0) as f32 + m.x,
                (y0 - self.origin.1) as f32 + m.y,
            ),
            score: m.score,
        }))
    }
}

/// Furthest the refinement may move from the correlation peak, per axis, in
/// pixels. The peak is within half a pixel of the best integer placement, so
/// a longer move means that the window does not determine the shift.
const MAX_REFINEMENT_PX: f32 = 1.0;

/// Smallest determinant of the normal matrix of [`lucas_kanade_translation`]
/// relative to its diagonal. It is 1 when the regressors are independent and
/// 0 when one follows from the others, as on a single slanted edge.
const MIN_INDEPENDENCE: f64 = 1e-6;

/// Translation-only inverse-compositional Lucas-Kanade, seeded at `p0`.
///
/// With `p` off by `e`, `curr(x + p) = gain * tpl(x) + gain * e . grad tpl(x)
/// + offset` to first order. That is linear in `gain`, `gain * e` and
/// `offset`, and every regressor belongs to the **template** (`tpl` is
/// `size`, row-major `u8`, the same window `displacement` extracted from
/// `prev`). So the normal matrix is built and inverted once — the
/// inverse-compositional trick that keeps each iteration to one resample of
/// `curr` under the window plus a 3x3 product, with no re-differentiation of
/// `curr`. Centring the regressors removes `offset`.
///
/// Two gradients serve two purposes. The equations are weighted with the
/// smooth Scharr gradient, which is robust to noise. How they respond to `e`
/// is the real slope of the texture, for which Scharr is too small on fine
/// detail: with it on both sides, the steps overshoot and oscillate on sharp
/// texture. So the normal matrix pairs the Scharr gradient with [`slope`].
/// That changes the speed of convergence and not the solution, where the
/// residual vanishes.
///
/// An axis that is not `free`, or along which the window has no gradient,
/// stays at `p0`.
fn lucas_kanade_translation(
    tpl: &[u8],
    size: (usize, usize),
    curr: &ImageView<'_, u8>,
    window_origin: (i64, i64),
    p0: Vec2f,
    free: (bool, bool),
    iters: u32,
) -> Vec2f {
    let mut basis = centred_regressors(tpl, size.0, size.1);
    if free != (true, true) {
        for b in &mut basis {
            b[1] *= f32::from(free.0);
            b[2] *= f32::from(free.1);
        }
    }
    let mut normal = Matrix3::<f64>::zeros();
    for (i, b) in basis.iter().enumerate() {
        let (dx, dy) = slope(tpl, size, i % size.0, i / size.0);
        let response = Vector3::new(b[0], dx, dy).cast::<f64>();
        normal += Vector3::from(*b).cast::<f64>() * response.transpose();
    }
    for k in 1..3 {
        if normal[(k, k)] == 0.0 {
            // An all-zero regressor: its row is 0 too, so its step is 0.
            normal[(k, k)] = 1.0;
        }
    }
    let independence = normal.determinant() / normal.diagonal().product();
    let inverse = match normal.try_inverse() {
        Some(inverse) if independence > MIN_INDEPENDENCE => inverse,
        _ => return p0,
    };

    let (mut rows, mut resampled) = (Vec::new(), Vec::new());
    let mut p = p0;
    for _ in 0..iters {
        resample(curr, window_origin, p, size, &mut rows, &mut resampled);
        let mut rhs = [0.0f64; 3];
        for (b, &i) in basis.iter().zip(&resampled) {
            let i = f64::from(i);
            rhs[0] += f64::from(b[0]) * i;
            rhs[1] += f64::from(b[1]) * i;
            rhs[2] += f64::from(b[2]) * i;
        }
        // `(gain, gain * e_x, gain * e_y)`.
        let fit = inverse * Vector3::from(rhs);
        // Inverse-compositional update for a translation (Abelian) warp:
        // p <- p - e.
        p.x -= (fit[1] / fit[0]) as f32;
        p.y -= (fit[2] / fit[0]) as f32;
        let moved = p - p0;
        let bounded = moved.x.abs() <= MAX_REFINEMENT_PX && moved.y.abs() <= MAX_REFINEMENT_PX;
        if !bounded {
            // Too far, or NaN: keep stage 1.
            return p0;
        }
    }
    p
}

/// Samples `curr` under the window at `origin + shift` with four-point
/// Lagrange interpolation, clamped at the image border.
///
/// The error of bilinear interpolation, and of Catmull-Rom, has a third-order
/// term that is odd in the fraction of the shift. It pulls the refined shift
/// by up to 0.015 px on fine texture; these weights have no such term. A pure
/// shift has the same fraction at every pixel, so they are computed once and
/// applied to rows, then to columns.
fn resample(
    curr: &ImageView<'_, u8>,
    origin: (i64, i64),
    shift: Vec2f,
    (tw, th): (usize, usize),
    rows: &mut Vec<f32>,
    out: &mut Vec<f32>,
) {
    let weights = |f: f32| {
        [
            -f * (1.0 - f) * (2.0 - f) / 6.0,
            (1.0 + f) * (1.0 - f) * (2.0 - f) / 2.0,
            (1.0 + f) * f * (2.0 - f) / 2.0,
            -(1.0 + f) * f * (1.0 - f) / 6.0,
        ]
    };
    // The first of the four taps lies one pixel before the base pixel.
    let taps = |origin: i64, shift: f32, count: usize, len: usize| -> Vec<usize> {
        let first = origin + shift.floor() as i64 - 1;
        (first..first + count as i64 + 3)
            .map(|i| i.clamp(0, len as i64 - 1) as usize)
            .collect()
    };
    let wx = weights(shift.x - shift.x.floor());
    let wy = weights(shift.y - shift.y.floor());
    let xs = taps(origin.0, shift.x, tw, curr.width());
    let ys = taps(origin.1, shift.y, th, curr.height());

    rows.clear();
    for &y in &ys {
        let row = curr.row(y);
        rows.extend(xs.windows(4).map(|t| {
            f32::from(row[t[0]]) * wx[0]
                + f32::from(row[t[1]]) * wx[1]
                + f32::from(row[t[2]]) * wx[2]
                + f32::from(row[t[3]]) * wx[3]
        }));
    }
    out.clear();
    for y in 0..th {
        let row = |k: usize| &rows[(y + k) * tw..][..tw];
        let (a, b, c, d) = (row(0), row(1), row(2), row(3));
        out.extend((0..tw).map(|x| a[x] * wy[0] + b[x] * wy[1] + c[x] * wy[2] + d[x] * wy[3]));
    }
}

/// Derivative of the template at pixel `(x, y)` in grey levels per pixel, by
/// the 7-point central difference, clamped at the window border. For periods
/// of 4 px and longer it is at most 7% low, where Scharr's is up to 36% low.
fn slope(tpl: &[u8], (tw, th): (usize, usize), x: usize, y: usize) -> (f32, f32) {
    const WEIGHTS: [f32; 3] = [3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0];

    let at = |x: usize, y: usize| f32::from(tpl[y * tw + x]);
    let (mut dx, mut dy) = (0.0, 0.0);
    for (k, w) in (1..).zip(WEIGHTS) {
        dx += w * (at((x + k).min(tw - 1), y) - at(x.saturating_sub(k), y));
        dy += w * (at(x, (y + k).min(th - 1)) - at(x, y.saturating_sub(k)));
    }
    (dx, dy)
}

/// Per template pixel: grey value, x gradient and y gradient (grey levels per
/// pixel), each with its mean over the window removed.
fn centred_regressors(tpl: &[u8], tw: usize, th: usize) -> Vec<[f32; 3]> {
    /// Response of the 3x3 Scharr kernel to a ramp of one grey level per pixel.
    const SCHARR_RAMP_GAIN: f32 = 32.0;

    let mut basis: Vec<[f32; 3]> = scharr_u8(tpl, tw, th)
        .into_iter()
        .zip(tpl)
        .map(|((gx, gy), &t)| [f32::from(t), gx / SCHARR_RAMP_GAIN, gy / SCHARR_RAMP_GAIN])
        .collect();
    let mut mean = [0.0f64; 3];
    for b in &basis {
        for (m, &v) in mean.iter_mut().zip(b) {
            *m += f64::from(v);
        }
    }
    let mean = mean.map(|m| (m / basis.len() as f64) as f32);
    for b in &mut basis {
        for (v, m) in b.iter_mut().zip(mean) {
            *v -= m;
        }
    }
    basis
}

/// Local copy of the crate's dense 3x3 Scharr kernel (clamped border, same
/// kernel constants as `vm_primitives::edge::gradient::scharr_row`).
/// That function is `pub(super)`-visible only inside its own module, and
/// this is a ~15-line, window-sized variant — not worth widening a private
/// boundary for.
fn scharr_u8(data: &[u8], w: usize, h: usize) -> Vec<(f32, f32)> {
    let at = |x: usize, y: usize| data[y * w + x] as f32;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        for x in 0..w {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let p00 = at(xm1, ym1);
            let p01 = at(x, ym1);
            let p02 = at(xp1, ym1);
            let p10 = at(xm1, y);
            let p12 = at(xp1, y);
            let p20 = at(xm1, yp1);
            let p21 = at(x, yp1);
            let p22 = at(xp1, yp1);
            let gx = (3.0 * p02 + 10.0 * p12 + 3.0 * p22) - (3.0 * p00 + 10.0 * p10 + 3.0 * p20);
            let gy = (3.0 * p20 + 10.0 * p21 + 3.0 * p22) - (3.0 * p00 + 10.0 * p01 + 3.0 * p02);
            out.push((gx, gy));
        }
    }
    out
}
