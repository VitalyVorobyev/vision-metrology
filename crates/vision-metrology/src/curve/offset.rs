//! Signed offset curves: each segment shifted along its normal, a join at each vertex, and
//! every stretch that runs nearer than `|d|` to the source curve reported, not repaired.
//!
//! `build.rs` makes the offset polyline, `swept.rs` holds the region the rest of the curve
//! sweeps, and `classify.rs` tags each span against it.

mod build;
mod classify;
mod swept;

use std::f64::consts::PI;

use vm_primitives::{Error, Point2f};

use super::{Curve, point};
use build::{Raw, Source};
use classify::classify;

/// How an offset turns an outer corner: a vertex where the two offset segments leave a
/// gap, on the convex side of the turn. Inner corners are always cut at the intersection
/// of the two offset segments.
///
/// **Experimental:** may change in any minor release ([what that means](crate#experimental)).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Join {
    /// Extend both offset segments to where they meet. The miter point is
    /// `|d| / cos(θ/2)` from the vertex for a turn `θ`; when that is more than `limit`
    /// times `|d|`, the corner is bevelled instead: its two offset points are joined by
    /// a straight span. A limit of 2 mitres turns up to 120°; 1 bevels every corner.
    Miter {
        /// The longest miter, as a multiple of `|d|`: finite and at least 1.
        limit: f32,
    },
    /// An arc of radius `|d|` about the vertex, as chords that each turn by at most
    /// `max_angle` radians. The chords cut inside the arc by up to
    /// `|d|·(1 − cos(max_angle/2))`.
    Round {
        /// The largest turn of one chord, in radians, in `(0, π]`.
        max_angle: f32,
    },
}

impl Default for Join {
    /// Round, at most 5° a chord: within `0.001·|d|` of the arc.
    fn default() -> Self {
        Join::Round {
            max_angle: 5f32.to_radians(),
        }
    }
}

/// Settings for [`Curve::offset`].
///
/// **Experimental:** may change in any minor release ([what that means](crate#experimental)).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OffsetConfig {
    /// The join at outer corners.
    pub join: Join,
}

/// Why a stretch of an [`OffsetCurve`] is invalid.
///
/// **Experimental:** may change in any minor release ([what that means](crate#experimental)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OffsetDefectKind {
    /// The offset folds back on itself: somewhere in the stretch an offset segment
    /// reverses or shrinks to a point after its corners are cut, where `|d·κ| ≥ 1`. On a
    /// smooth curve the fold is a swallowtail between two cusps, and the stretch runs to
    /// where the offset crosses itself around it.
    Fold,
    /// The offset runs nearer than `|d|` to another part of the source curve, without
    /// folding: across a neck narrower than `2|d|`, or round the end of an open curve.
    SelfIntersection,
    /// A closed curve's offset has no valid point: the offset is past the curve's
    /// inradius on that side.
    Collapse,
}

/// One invalid stretch of an [`OffsetCurve`].
///
/// **Experimental:** may change in any minor release ([what that means](crate#experimental)).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct OffsetDefect {
    /// Why it is invalid.
    pub kind: OffsetDefectKind,
    /// The output point where the stretch starts.
    pub start: usize,
    /// The output point where it ends. On a closed curve a stretch across the seam ends
    /// at a lower index than it starts; a collapse runs from point 0 round to point 0.
    pub end: usize,
    /// The source arc length at `start`.
    pub s_start: f32,
    /// The source arc length at `end`: below `s_start` when the stretch crosses a closed
    /// curve's seam, and the curve's length when it ends there.
    pub s_end: f32,
}

/// A signed offset of a [`Curve`], from [`Curve::offset`], with its invalid stretches
/// marked. Nothing is removed or repaired: the points are the offset polyline as built,
/// with a point added wherever a span changes between valid and invalid.
///
/// **Experimental:** may change in any minor release ([what that means](crate#experimental)).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OffsetCurve {
    /// The offset polyline, in the source curve's unit. A closed one does not repeat its
    /// first point.
    pub points: Vec<Point2f>,
    /// Per point, the arc length of the source point it is the offset of: the source
    /// vertex's for a point built at a corner, and the foot of the point on its source
    /// segment for one added along a span (linear between the span's ends where the
    /// segment's offset is folded). It never decreases along the offset; on a closed
    /// curve it runs from 0 to below the length.
    pub source_s: Vec<f32>,
    /// Per span, whether it is valid. Span `i` runs from point `i` to point `i + 1`; a
    /// closed offset's last span runs back to point 0.
    pub valid: Vec<bool>,
    /// The invalid stretches, in order along the offset: each a maximal run of invalid
    /// spans.
    pub defects: Vec<OffsetDefect>,
    /// Whether the offset is closed, as its source is.
    pub closed: bool,
}

impl OffsetCurve {
    /// Whether every span is valid.
    pub fn is_valid(&self) -> bool {
        self.defects.is_empty()
    }

    /// The valid stretches as separate open offsets, in order, each with its points and
    /// source arc lengths and no defects. A valid closed offset is returned whole and
    /// closed. A piece across a closed curve's seam has source arc lengths that wrap from
    /// the curve's length back to 0.
    pub fn valid_pieces(&self) -> Vec<OffsetCurve> {
        let spans = self.valid.len();
        if self.valid.iter().all(|&v| v) {
            return vec![self.clone()];
        }
        let n = self.points.len();
        // Start the walk after an invalid span, so that no run is cut by the seam.
        let first = if self.closed {
            self.valid.iter().position(|&v| !v).map_or(0, |i| i + 1)
        } else {
            0
        };
        let mut pieces = Vec::new();
        let mut run: Option<(usize, usize)> = None;
        let mut flush = |run: (usize, usize)| {
            let (a, len) = run;
            let idx: Vec<usize> = (0..=len).map(|i| (a + i) % n).collect();
            pieces.push(OffsetCurve {
                points: idx.iter().map(|&i| self.points[i]).collect(),
                source_s: idx.iter().map(|&i| self.source_s[i]).collect(),
                valid: vec![true; len],
                defects: Vec::new(),
                closed: false,
            });
        };
        for step in 0..spans {
            let j = (first + step) % spans;
            if self.valid[j] {
                run = Some(run.map_or((j, 1), |(a, len)| (a, len + 1)));
            } else if let Some(r) = run.take() {
                flush(r);
            }
        }
        if let Some(r) = run {
            flush(r);
        }
        pieces
    }
}

impl Curve {
    /// The curve offset by the signed `distance` along its normal `n = (−t_y, t_x)`:
    /// positive towards `+n`, the [`Side::Positive`](super::Side::Positive) side, in the
    /// curve's unit.
    ///
    /// The offset is exact on the polyline. Each segment is shifted by `distance` along
    /// its normal. At an inner corner (on the concave side of the turn) the two shifted
    /// segments are cut where they meet; at an outer corner they are joined as
    /// `cfg.join` says. Consecutive duplicate vertices count once. An open curve's
    /// offset ends at the offsets of its end points, square across: no cap is added.
    ///
    /// **Nothing is repaired.** A point of the offset is valid when no part of the source
    /// curve is nearer to it than `|distance|`, and, with miter joins, it is not inside
    /// another corner's miter. Every span is tagged valid or invalid, with a point added
    /// where a span changes; each invalid stretch is an [`OffsetDefect`] with its reason:
    /// a [fold](OffsetDefectKind::Fold) where `|d·κ| ≥ 1`, a
    /// [self-intersection](OffsetDefectKind::SelfIntersection) where another part of the
    /// curve is nearer than `|d|`, or the [collapse](OffsetDefectKind::Collapse) of a
    /// whole closed curve. [`OffsetCurve::valid_pieces`] gives the rest as separate
    /// pieces; what to do with an invalid stretch is the caller's decision.
    ///
    /// Offset a curve in the plane where the distance is meant. A pixel curve on a
    /// calibrated plane is mapped with `to_plane` first and offset in millimetres there; a
    /// pixel offset mapped afterwards is not at a constant metric distance.
    ///
    /// A zero distance returns the vertices, all valid. Each span is checked against the
    /// source segments within `|d|` of it, found on a uniform grid, so the work is about
    /// the number of output points times `2|d|/h` on a curve sampled at spacing `h`:
    /// resample a dense curve more coarsely before a large offset.
    ///
    /// **Experimental:** may change in any minor release ([what that means](crate#experimental)).
    ///
    /// # Example
    ///
    /// ```
    /// use vision_metrology::curve::{Curve, Join, OffsetConfig, OffsetDefectKind};
    /// use vision_metrology::Point2f;
    ///
    /// // A 60 × 60 square with a slot 4 wide cut down from its top, positive area.
    /// let outline = [(0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (32.0, 60.0),
    ///                (32.0, 40.0), (28.0, 40.0), (28.0, 60.0), (0.0, 60.0)];
    /// let part = Curve::closed(outline.iter().map(|&(x, y)| Point2f::new(x, y)).collect())?;
    ///
    /// // 2 inside: every corner exact, nothing invalid.
    /// let inside = part.offset(2.0, &OffsetConfig { join: Join::Miter { limit: 2.0 } })?;
    /// assert!(inside.is_valid());
    /// assert_eq!(inside.points[0], Point2f::new(2.0, 2.0));
    ///
    /// // 3 outside: the slot is narrower than 2 · 3, so the offset folds inside it.
    /// let outside = part.offset(-3.0, &OffsetConfig::default())?;
    /// let fold = outside.defects[0];
    /// assert_eq!(fold.kind, OffsetDefectKind::Fold);
    /// assert_eq!((fold.s_start, fold.s_end), (148.0, 192.0)); // the slot, along the outline
    /// assert_eq!(outside.valid_pieces().len(), 1);
    /// # Ok::<(), vision_metrology::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `distance` is not finite, the miter limit is below 1
    /// or not finite, the round join's angle is outside `(0, π]`, or the offset would
    /// have more than 2^22 points.
    pub fn offset(&self, distance: f32, cfg: &OffsetConfig) -> Result<OffsetCurve, Error> {
        if !distance.is_finite() {
            return Err(Error::InvalidConfig("curve offset distance must be finite"));
        }
        match cfg.join {
            Join::Miter { limit } if !(limit.is_finite() && limit >= 1.0) => {
                return Err(Error::InvalidConfig(
                    "curve offset miter limit must be finite and at least 1",
                ));
            }
            Join::Round { max_angle }
                if !(max_angle > 0.0 && f64::from(max_angle) <= PI + 1e-6) =>
            {
                return Err(Error::InvalidConfig(
                    "curve offset round join angle must be in (0, pi]",
                ));
            }
            _ => {}
        }
        let d = f64::from(distance);
        let src = Source::of(self, d);
        if d == 0.0 {
            let spans = if src.closed {
                src.v.len()
            } else {
                src.v.len() - 1
            };
            return Ok(OffsetCurve {
                points: src.v.iter().map(|&p| point(p)).collect(),
                source_s: src.s.iter().map(|&s| s as f32).collect(),
                valid: vec![true; spans],
                defects: Vec::new(),
                closed: src.closed,
            });
        }
        let raw = Raw::build(&src, d, cfg.join)?;
        Ok(classify(&src, raw, d))
    }
}
