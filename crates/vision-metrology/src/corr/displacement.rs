//! Two-stage subpixel inter-frame shift.
//!
//! Stage 1 is a rotation-off ZNCC search (corrmatch, bounded to a small
//! margin around the window's previous position), and the peak of a quadratic
//! surface through the scores around its best pixel. Stage 2 (default) is
//! translation-only inverse-compositional Lucas-Kanade: a least-squares fit
//! of the shift together with a gain and an offset, on
//! the window's own Scharr gradient, resampling `curr` each iteration.
//! Without stage 2 the surface is fitted once more around its own peak, which
//! takes off most of the pull to the pixel grid. Both stages ignore a change of gain and
//! offset between the images, and both subpixel steps are those of `find`
//! (`subpixel.rs`).

use nalgebra::Matrix2;
use vm_primitives::{AsImageView, Error, ImageView, Pixel, Vec2f};

use super::adapter::{CorrPixel, copy_bounds, corr_view, map_corr_err, rect_bounds};
use super::config::{CorrMetric, DisplacementConfig, Refine};
use super::subpixel::{Free, Placement, Refiner};
use super::template::{MIN_VARIANCE_RATIO, swamps, variance};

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
    /// The window does not fix the shift in every direction that was searched: the standard
    /// deviation is more than 0.15 px in one. Its texture runs in one direction, as at a
    /// straight edge, or is too weak for the noise. `shift` is the best match, and arbitrary
    /// along the eigenvector of [`Displacement::covariance`] with the largest eigenvalue. To
    /// measure across an edge that is parallel to an axis, search that axis with a radius of 0.
    ///
    /// An edge that no lens blurred (a Gaussian of less than 0.3 px) or that is drawn without
    /// noise can still be `Accepted`. The rounding of an 8-bit image is allowed for, but an `f32`
    /// image does not show that it was rounded unless its values are whole.
    NotFixed,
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
            Self::NotFixed => "not_fixed",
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
    /// ZNCC of the window on the best whole pixel, `None` where `shift` is. The refinement has
    /// no score of its own, so this does not depend on the [`Refine`] mode.
    pub score: Option<f32>,
    /// Covariance of `shift`, in px²: what the noise in the two images does to it, from what
    /// the fit leaves over, and the interpolation between the pixels. It does not cover a place
    /// that the search took wrongly. An axis that was not searched has none. `None` where `shift` is evidence only, with
    /// [`LowTexture`](DisplacementStatus::LowTexture), `LowScore` and `SearchBoundary`.
    pub covariance: Option<Matrix2<f64>>,
    /// Check it before using `shift`: only [`Accepted`](DisplacementStatus::Accepted) is a
    /// measurement.
    pub status: DisplacementStatus,
}

impl Displacement {
    fn low_texture() -> Self {
        Self {
            shift: None,
            score: None,
            covariance: None,
            status: DisplacementStatus::LowTexture,
        }
    }
}

/// Tracks `cfg.window` (in `prev`) into `curr`.
///
/// A positive gain and an offset between the two images do not move the
/// result, as long as neither saturates. The images are both `u8`, both `u16` or both `f32`.
/// If [`Refine::LucasKanade`] would move more than 1 px from the correlation peak on either
/// axis, the peak itself is returned, with [`DisplacementStatus::NotFixed`].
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
/// and a search there returns noise, with [`DisplacementStatus::NotFixed`].
///
/// Allocates per call (copies of the window and of the bounded search
/// region, and a few buffers sized to the window); no persistent scratch is kept, since this is a plain function
/// rather than a reusable extractor.
///
/// # Errors
/// [`Error::InvalidConfig`] if `cfg.window` does not overlap `prev`, is
/// smaller than 2x2, or its bounded search region does not fit inside
/// `curr`, which includes a negative search radius, or if `cfg.min_score` is
/// outside -1 to 1. [`Error::Degenerate`] if the window or the searched region holds a NaN or
/// infinite pixel, or one that is needed right beside that region, or `f32` values so large that
/// no digits are left for the window's contrast.
pub fn displacement<P: CorrPixel>(
    prev: impl AsImageView<Pixel = P>,
    curr: impl AsImageView<Pixel = P>,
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
    let variance = variance(&tpl_data);
    let window = Window {
        template,
        variance,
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
    let unrefined = |m: &Found, status| Displacement {
        shift: Some(m.shift),
        score: Some(m.score),
        covariance: None,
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
        if m.swamped {
            return Err(SWAMPED);
        }
        return Ok(unrefined(&m, DisplacementStatus::LowScore));
    }

    let iters = match cfg.refine {
        Refine::None => 0,
        Refine::LucasKanade { iters } => iters,
    };
    let (px, py) = nearest(m.shift);
    let found = Placement {
        origin: (window.origin.0 + px, window.origin.1 + py),
        angle: 0.0,
    };
    let free = Free {
        x: searched.0,
        y: searched.1,
        angle: false,
    };
    let refined = Refiner::new(&tpl_data, window.size, variance).refine(&curr, found, free, iters);
    if !(refined.fixed && refined.settled) {
        // The interpolation reads up to 3 px past the window, and so past the searched region.
        let reach = |origin: i64, size: usize, len: usize| {
            let first = (origin - 3).clamp(0, len as i64) as usize;
            let last = (origin + size as i64 + 3).clamp(0, len as i64) as usize;
            (first, last - first)
        };
        let (x0, w) = reach(found.origin.0, tw, curr.width());
        let (y0, h) = reach(found.origin.1, th, curr.height());
        let read = copy_bounds(&curr, x0, y0, w, h);
        if !read.iter().all(|&v| Pixel::to_f32(v).is_finite()) {
            return Err(Error::Degenerate(
                "corr: the image holds a NaN or infinite pixel",
            ));
        }
        if swamps(&read, variance) {
            return Err(SWAMPED);
        }
    }
    let offset = refined.offset;
    let shift = Vec2f::new((px as f64 + offset.x) as f32, (py as f64 + offset.y) as f32);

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
        covariance: Some(refined.covariance.fixed_view::<2, 2>(0, 0).into_owned()),
        status: if !refined.fixed {
            DisplacementStatus::NotFixed
        } else if on_edge {
            DisplacementStatus::ImageEdge
        } else if !refined.settled {
            DisplacementStatus::NotFixed
        } else {
            DisplacementStatus::Accepted
        },
    })
}

const SWAMPED: Error = Error::Degenerate(
    "corr::displacement: a pixel of curr is too large next to the window's contrast",
);

/// A placement of the window found by correlation.
struct Found {
    shift: Vec2f,
    score: f32,
    /// Whether a pixel that was searched is too large for the score to mean anything.
    swamped: bool,
}

/// The window and where it sat in `prev`.
struct Window<P: CorrPixel> {
    template: corrmatch::Template<P>,
    variance: f64,
    origin: (i64, i64),
    size: (usize, usize),
}

impl<P: CorrPixel> Window<P> {
    /// Best ZNCC placement in `curr` within `radius` pixels of the shift
    /// `centre`, over the placements that lie inside the image. `None` when the window or all
    /// of these places are flat.
    /// `max_levels` caps the search pyramid.
    fn search(
        &self,
        curr: &ImageView<'_, P>,
        centre: (i64, i64),
        radius: (i64, i64),
        max_levels: Option<usize>,
    ) -> Result<Option<Found>, Error> {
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
        let mut engine = corrmatch::MatchConfig::default();
        // The caller measures the position to a fraction of a pixel.
        engine.least_squares = false;
        engine.min_variance = (MIN_VARIANCE_RATIO * self.variance) as f32;
        let m = corrmatch::Matcher::new(compiled, engine)
            .and_then(|matcher| matcher.best_match(view))
            .map_err(map_corr_err)?;
        let swamped = swamps(&scene_data, self.variance);
        if m.is_none() && swamped {
            return Err(SWAMPED);
        }
        Ok(m.map(|m| Found {
            shift: Vec2f::new(
                (x0 - self.origin.0) as f32 + m.x,
                (y0 - self.origin.1) as f32 + m.y,
            ),
            score: m.score,
            swamped,
        }))
    }
}
