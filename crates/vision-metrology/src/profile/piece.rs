//! A profile, and the straight and round pieces of it.

use std::ops::Range;

use vm_primitives::{Circle2f, Error, Line2f, Point2f};

use super::ProfileFrame;
use super::correlation::Correlation;
use crate::fit::{Fit, FitConfig, fit_circle, fit_line};

/// A laser profile in two dimensions: `x` along the profile and `y` up, one entry per scan line.
///
/// A scan line without a point keeps its place as `None`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Profile {
    pub(super) points: Vec<Option<Point2f>>,
    /// The brightness of the stripe at each point, when it is known.
    pub(super) scores: Option<Vec<f32>>,
}

/// How [`Profile::line`] and [`Profile::circle`] fit a piece, and when they refuse.
#[derive(Debug, Clone, PartialEq)]
pub struct PieceConfig {
    /// The fit. Without a robust loss, the default, a reflection inside the range pulls the piece.
    /// A Tukey radius of 5 times the scatter of the points, in their unit, drops it.
    pub fit: FitConfig,
    /// Smallest number of points in the range. Default 10.
    pub min_points: usize,
    /// Longest stretch of the range without a point, at its ends too, as a share of the length of the range, in `(0, 1]`.
    /// A longer one is a shadow or a range that misses the part. Default 0.2.
    pub max_hole: f32,
    /// Smallest share of the points in the range that the fit has to use, in `[0, 1]`. A robust loss that drops more
    /// than the rest has found another shape there. Default 0.8.
    pub min_used: f32,
    /// How many neighbouring points count as one independent one, at least 1. The residuals of the piece show it too, and the
    /// larger of the two counts. **A piece of fewer than 60 points is too short to show it**: give it the
    /// [`correlation`](Piece::correlation) of a longer piece of the same profile. With `None`, the default, such a piece takes 4,
    /// which is what a stripe with speckle has.
    pub correlation: Option<f64>,
}

impl Default for PieceConfig {
    fn default() -> Self {
        Self {
            fit: FitConfig::default(),
            min_points: 10,
            max_hole: 0.2,
            min_used: 0.8,
            correlation: None,
        }
    }
}

/// Below this number of points the residuals of a piece do not show how they are correlated.
const SHORT: usize = 60;
/// Correlation assumed for a short piece when the caller gives none.
const SPECKLED: f64 = 4.0;

/// Why a [`Piece`] has no fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PieceReject {
    /// Fewer points in the range than [`PieceConfig::min_points`].
    TooFewPoints,
    /// A stretch without points longer than [`PieceConfig::max_hole`]: a shadow, or a range past the end of the part.
    Hole,
    /// The robust loss dropped more points than [`PieceConfig::min_used`] allows.
    OtherShape,
    /// The points do not determine the shape, such as a circle through a straight piece.
    Undetermined,
}

impl PieceReject {
    /// A short name for logs, the same as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TooFewPoints => "too_few_points",
            Self::Hole => "hole",
            Self::OtherShape => "other_shape",
            Self::Undetermined => "undetermined",
        }
    }
}

impl std::fmt::Display for PieceReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TooFewPoints => "too few points in the range",
            Self::Hole => "a hole in the range",
            Self::OtherShape => "the points in the range have another shape",
            Self::Undetermined => "the points do not determine the shape",
        })
    }
}

impl std::error::Error for PieceReject {}

/// A straight or round piece of a profile.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Piece<M> {
    /// The fitted shape, or why there is none. [`Fit::inliers`] indexes [`Profile::points`].
    ///
    /// Its covariance is that of points which vary together as much as their residuals do, see
    /// [`correlation`](Self::correlation). There is none when too few of them are independent.
    pub fit: Result<Fit<M>, PieceReject>,
    /// Points in the range.
    pub n_points: usize,
    /// Longest stretch of the range without a point, in the unit of the profile.
    pub longest_hole: f64,
    /// How many neighbouring points count as one independent one, 1 or more, as [`Fit::covariance`] takes it. `None` without a fit.
    pub correlation: Option<f64>,
}

impl Profile {
    /// A profile from its points in scan order, `None` where a scan line has none. A point that is not finite counts as none.
    pub fn new(points: Vec<Option<Point2f>>) -> Self {
        let finite = |p: &Point2f| p.x.is_finite() && p.y.is_finite();
        Self {
            points: points.into_iter().map(|p| p.filter(finite)).collect(),
            scores: None,
        }
    }

    /// The 3-D profile `laser` in `frame`, one entry per sample. It keeps the score of each sample, by which
    /// [`end_of_face`](Self::end_of_face) finds an edge more exactly.
    #[cfg(all(feature = "metric", feature = "laser"))]
    pub fn from_laser(laser: &crate::metric::LaserProfile, frame: &ProfileFrame) -> Self {
        let point = |s: &crate::metric::LaserProfileSample| s.outcome.ok().map(|h| h.point);
        let score = |s: &crate::metric::LaserProfileSample| s.outcome.map_or(0.0, |h| h.score);
        Self {
            scores: Some(laser.samples().iter().map(score).collect()),
            ..Self::from_points(laser.samples().iter().map(point), frame)
        }
    }

    /// 3-D points in scan order in `frame`, `None` where a scan line has none.
    pub fn from_points(
        points: impl IntoIterator<Item = Option<vm_primitives::Point3f>>,
        frame: &ProfileFrame,
    ) -> Self {
        Self::new(
            points
                .into_iter()
                .map(|p| p.map(|p| frame.project(p)))
                .collect(),
        )
    }

    /// One entry per scan line.
    pub fn points(&self) -> &[Option<Point2f>] {
        &self.points
    }

    /// The indices and points with `x` in the range.
    pub(super) fn within(&self, range: &Range<f32>) -> (Vec<u32>, Vec<Point2f>) {
        (0u32..)
            .zip(&self.points)
            .filter_map(|(i, p)| Some((i, (*p)?)))
            .filter(|(_, p)| range.contains(&p.x))
            .unzip()
    }

    /// Fit a line to the points with `x` in `range`.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a range that is empty or not finite, or a setting outside its limits. A piece
    /// that is not there is a result: see [`Piece::fit`].
    pub fn line(&self, range: Range<f32>, cfg: &PieceConfig) -> Result<Piece<Line2f>, Error> {
        let distance = |l: &Line2f, p: Point2f| {
            f64::from(l.dir.x) * f64::from(p.y - l.p.y)
                - f64::from(l.dir.y) * f64::from(p.x - l.p.x)
        };
        self.piece(range, cfg, 2, fit_line, distance, Fit::<Line2f>::correlated)
    }

    /// Fit a circle to the points with `x` in `range`, such as the rounding of a bend or an edge.
    ///
    /// The radius of a short arc is badly known, and its covariance says so.
    ///
    /// # Errors
    /// As [`line`](Self::line).
    pub fn circle(&self, range: Range<f32>, cfg: &PieceConfig) -> Result<Piece<Circle2f>, Error> {
        let distance = |c: &Circle2f, p: Point2f| f64::from(c.signed_distance(p));
        self.piece(
            range,
            cfg,
            3,
            fit_circle,
            distance,
            Fit::<Circle2f>::correlated,
        )
    }

    fn piece<M>(
        &self,
        range: Range<f32>,
        cfg: &PieceConfig,
        params: usize,
        fit: impl Fn(&[Point2f], &FitConfig) -> Result<Fit<M>, Error>,
        distance: impl Fn(&M, Point2f) -> f64,
        correlated: impl Fn(Fit<M>, f64, usize) -> Fit<M>,
    ) -> Result<Piece<M>, Error> {
        check_range(&range)?;
        if !(cfg.max_hole > 0.0 && cfg.max_hole <= 1.0 && (0.0..=1.0).contains(&cfg.min_used)) {
            return Err(Error::InvalidConfig(
                "profile piece: max_hole must be in (0, 1] and min_used in [0, 1]",
            ));
        }
        if cfg
            .correlation
            .is_some_and(|c| !(c.is_finite() && c >= 1.0))
        {
            return Err(Error::InvalidConfig(
                "profile piece: the correlation must be finite and at least 1",
            ));
        }
        cfg.fit.validate()?;
        let (index, points) = self.within(&range);
        let mut piece = Piece {
            fit: Err(PieceReject::TooFewPoints),
            n_points: points.len(),
            longest_hole: longest_hole(&range, &points),
            correlation: None,
        };
        if points.len() < cfg.min_points.max(params) {
            return Ok(piece);
        }
        let length = f64::from(range.end) - f64::from(range.start);
        if piece.longest_hole > f64::from(cfg.max_hole) * length {
            piece.fit = Err(PieceReject::Hole);
            return Ok(piece);
        }
        let mut fit = match fit(&points, &cfg.fit) {
            Ok(fit) => fit,
            Err(Error::InvalidConfig(why)) => return Err(Error::InvalidConfig(why)),
            Err(_) => {
                piece.fit = Err(PieceReject::Undetermined);
                return Ok(piece);
            }
        };
        if (fit.n_used as f64) < f64::from(cfg.min_used) * points.len() as f64 {
            piece.fit = Err(PieceReject::OtherShape);
            return Ok(piece);
        }
        let first = index[0];
        let mut row = vec![None; (index[index.len() - 1] - first) as usize + 1];
        for i in &mut fit.inliers {
            let sample = index[*i as usize];
            row[(sample - first) as usize] = Some(distance(&fit.model, points[*i as usize]));
            *i = sample;
        }
        let mut correlation = Correlation::default();
        correlation.add(&row);
        let own = correlation.factor(params as f64 / fit.n_used as f64);
        let assumed = if fit.n_used < SHORT { SPECKLED } else { 1.0 };
        let factor = own.max(cfg.correlation.unwrap_or(assumed));
        piece.correlation = Some(factor);
        piece.fit = Ok(correlated(fit, factor, params));
        Ok(piece)
    }
}

pub(super) fn check_range(range: &Range<f32>) -> Result<(), Error> {
    if range.start.is_finite() && range.end.is_finite() && range.start < range.end {
        Ok(())
    } else {
        Err(Error::InvalidConfig(
            "profile: a range must be finite and end after it begins",
        ))
    }
}

/// The longest stretch of `range` without a point.
fn longest_hole(range: &Range<f32>, points: &[Point2f]) -> f64 {
    let mut x: Vec<f32> = points.iter().map(|p| p.x).collect();
    x.extend([range.start, range.end]);
    x.sort_by(f32::total_cmp);
    x.windows(2)
        .map(|w| f64::from(w[1]) - f64::from(w[0]))
        .fold(0.0, f64::max)
}
