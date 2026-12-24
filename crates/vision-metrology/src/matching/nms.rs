//! Multi-instance suppression by model-point overlap.
//!
//! Bounding-box IoU is the usual choice and is wrong for this problem in two
//! ways. The axis-aligned box of an elongated part at 45° is up to twice the
//! part's area, so two genuinely disjoint instances can report an IoU above 0.5
//! and one is suppressed for no reason; and a box is shape-blind, so a ring and
//! a disc occupying the same box read as fully overlapping.
//!
//! Instead each accepted instance stamps the scene edges it lies on into a reusable
//! mask, and a candidate is suppressed when too large a fraction of the edges *it* lies on
//! are already taken. That is rotation-aware, shape-faithful, and linear in the model size.
//!
//! Only model points on an edge count. The same part at a second, wrong pose lies on some of
//! its edges and next to the rest, and over a cover it lies on nothing: counted by all its
//! points it would pass for another part.

use core::num::NonZeroUsize;

use vm_primitives::{DirectionField, Vec2f};

use super::config::Polarity;
use super::constraint::PoseConstraint;
use super::found::ShapeMatch;
use super::model::ModelPoint;

/// How far from an edge of an accepted instance a point still lies on that edge, in pixels. The
/// flank of a focused edge reaches this far, and the gradient has the edge's direction all over it.
const REACH_PX: i32 = 3;
/// Cosine of the largest angle, 30°, between a model point and the scene edge it lies on.
const ON_EDGE_COS: f32 = 0.866;

/// The finest level of a search: what the poses are compared with.
pub(crate) struct FinestLevel<'a> {
    pub field: &'a DirectionField,
    pub points: &'a [ModelPoint],
    pub polarity: Polarity,
    pub level: usize,
}

/// A model point that lies on a scene edge.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OnEdge {
    /// The pixel it lies on.
    at: (i32, i32),
    /// Its offset from the reference point, and its direction, both turned into the scene.
    d: Vec2f,
    t: Vec2f,
}

impl FinestLevel<'_> {
    /// Collect the model points that lie on a scene edge at `m`.
    fn on_edges(&self, m: &ShapeMatch, out: &mut Vec<OnEdge>) {
        let up = (1usize << self.level) as f32;
        let shift = 0.5 * (up - 1.0);
        let (x0, y0) = ((m.position.x - shift) / up, (m.position.y - shift) / up);
        let ((sn, cs), s) = (m.angle().sin_cos(), m.scale());
        let turned = |v: Vec2f| Vec2f::new(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
        let (w, h) = (self.field.width(), self.field.height());
        out.clear();
        for p in self.points {
            let d = turned(p.d) * s;
            let (x, y) = ((x0 + d.x).round(), (y0 + d.y).round());
            if !(x >= 0.0 && y >= 0.0 && x < w as f32 && y < h as f32) {
                continue;
            }
            let (gx, gy) = self.field.dir_at(x as usize, y as usize);
            let t = turned(p.t);
            let c = t.x * gx + t.y * gy;
            let agree = if self.polarity == Polarity::Match {
                c
            } else {
                c.abs()
            };
            if agree >= ON_EDGE_COS {
                out.push(OnEdge {
                    at: (x as i32, y as i32),
                    d,
                    t,
                });
            }
        }
    }
}

/// Reusable stamp buffer for overlap tests.
///
/// Allocated lazily: a single-instance search never touches it.
#[derive(Debug, Default)]
pub(crate) struct InstanceMask {
    data: Vec<u32>,
    width: usize,
    height: usize,
    stamp: u32,
}

impl InstanceMask {
    /// Prepare for a new suppression pass over a `width × height` image.
    fn begin(&mut self, width: usize, height: usize) {
        let n = width.saturating_mul(height);
        if self.width != width || self.height != height || self.data.len() != n {
            self.width = width;
            self.height = height;
            self.data = vec![0; n];
            self.stamp = 0;
        }
        // A generation counter avoids clearing the buffer between calls; only
        // the wrap needs a real clear.
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.data.fill(0);
            self.stamp = 1;
        }
    }

    #[inline]
    fn hit(&self, (x, y): (i32, i32)) -> bool {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            return false;
        }
        self.data[y as usize * self.width + x as usize] == self.stamp
    }

    /// Stamp every pixel within `reach` of a pixel of the image, along both axes.
    fn mark(&mut self, (x, y): (i32, i32), reach: i32) {
        let range =
            |c: i32, n: usize| (c - reach).max(0) as usize..((c + reach + 1) as usize).min(n);
        for y in range(y, self.height) {
            self.data[y * self.width..][range(x, self.width)].fill(self.stamp);
        }
    }
}

/// Sort by score and greedily suppress overlapping instances.
///
/// The sort key is `(−score, x, y)`. The positional tiebreak is not decoration:
/// two identical instances can score bit-identically, and an unstable sort with
/// no tiebreak would then order them differently between runs, making the
/// output of a deterministic algorithm non-deterministic.
pub(crate) fn suppress(
    mask: &mut InstanceMask,
    finest: &FinestLevel<'_>,
    matches: &mut [ShapeMatch],
    max_overlap: f32,
    max_matches: Option<NonZeroUsize>,
    scratch: &mut Vec<OnEdge>,
) -> Vec<ShapeMatch> {
    matches.sort_unstable_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .expect("scores are finite")
            .then_with(|| {
                a.position
                    .x
                    .partial_cmp(&b.position.x)
                    .expect("positions are finite")
            })
            .then_with(|| {
                a.position
                    .y
                    .partial_cmp(&b.position.y)
                    .expect("positions are finite")
            })
    });

    // A single-instance search needs no mask: after sorting, the answer is the
    // first element. This is the common case, and it is why the mask is lazily
    // allocated rather than sized up front.
    let cap = max_matches.map(NonZeroUsize::get);
    if cap == Some(1) || matches.len() < 2 {
        let mut best = matches[..matches.len().min(1)].to_vec();
        if let Some(m) = best.first_mut() {
            finest.on_edges(m, scratch);
            m.constraint = Some(constraint(scratch));
        }
        return best;
    }

    mask.begin(finest.field.width(), finest.field.height());
    let reach = (REACH_PX >> finest.level).max(1);
    let mut kept = 0;

    for i in 0..matches.len() {
        if cap == Some(kept) {
            break;
        }
        finest.on_edges(&matches[i], scratch);
        let taken = scratch.iter().filter(|p| mask.hit(p.at)).count();
        if taken as f32 / scratch.len().max(1) as f32 > max_overlap {
            continue;
        }
        for p in scratch.iter() {
            mask.mark(p.at, reach);
        }
        matches[i].constraint = Some(constraint(scratch));
        // Only move past already rejected entries. Unvisited scores stay ordered.
        matches.swap(kept, i);
        kept += 1;
    }
    matches[..kept].to_vec()
}

fn constraint(on_edges: &[OnEdge]) -> PoseConstraint {
    PoseConstraint::of(on_edges.iter().map(|p| (p.d, p.t)))
}

#[cfg(test)]
mod tests {
    use core::num::NonZeroUsize;

    use super::{FinestLevel, InstanceMask, suppress};
    use crate::matching::config::Polarity;
    use crate::matching::found::ShapeMatch;
    use crate::matching::model::ModelPoint;
    use vm_primitives::{DirectionField, Image, Point2f, SmoothKind, Vec2f, similarity_from_parts};

    /// `n` points of a ring of radius `r` centred on the origin.
    fn ring(r: f32, n: usize) -> Vec<ModelPoint> {
        (0..n)
            .map(|i| {
                let (sn, cs) = (i as f32 * core::f32::consts::TAU / n as f32).sin_cos();
                ModelPoint {
                    d: Vec2f::new(r * cs, r * sn),
                    t: Vec2f::new(cs, sn),
                }
            })
            .collect()
    }

    /// Dark discs `(x, y, radius)` on a bright ground, at most 300 px wide.
    fn field(discs: &[(f32, f32, f32)]) -> DirectionField {
        let img = Image::from_fn(300, 300, |x, y| {
            let outside = |&(cx, cy, r): &(f32, f32, f32)| {
                ((x as f32 - cx).hypot(y as f32 - cy) - r + 1.0).clamp(0.0, 2.0)
            };
            100.0 * discs.iter().map(outside).fold(2.0, f32::min)
        });
        let mut field = DirectionField::new();
        field
            .build(&img, SmoothKind::Binomial3, 1.0)
            .expect("a valid setting");
        field
    }

    fn at(x: f32, y: f32, score: f32) -> ShapeMatch {
        let pose = similarity_from_parts(Vec2f::new(x, y), 0.0, 1.0);
        ShapeMatch::new(pose, Point2f::new(x, y), score, 40, 0)
    }

    /// The places and scores kept of `matches`, in a scene of discs of radius 20 at `parts`.
    fn kept(
        parts: &[(f32, f32)],
        points: &[ModelPoint],
        matches: &mut [ShapeMatch],
        max_matches: Option<NonZeroUsize>,
    ) -> Vec<(f32, f32, f32)> {
        let discs: Vec<_> = parts.iter().map(|&(x, y)| (x, y, 20.0)).collect();
        let finest = FinestLevel {
            field: &field(&discs),
            points,
            polarity: Polarity::Match,
            level: 0,
        };
        let mut mask = InstanceMask::default();
        suppress(
            &mut mask,
            &finest,
            matches,
            0.5,
            max_matches,
            &mut Vec::new(),
        )
        .iter()
        .map(|m| (m.position.x, m.position.y, m.score))
        .collect()
    }

    #[test]
    fn coincident_instances_collapse_to_the_best_one() {
        let out = kept(
            &[(100.0, 100.0)],
            &ring(20.0, 40),
            &mut [at(100.0, 100.0, 0.8), at(101.0, 100.0, 0.9)],
            None,
        );
        assert_eq!(out, [(101.0, 100.0, 0.9)]);
    }

    /// Half of the points of the second pose lie on nothing. They must not vouch for it.
    #[test]
    fn a_second_pose_on_the_same_edges_is_the_same_part() {
        // A larger ring that touches the disc from outside follows it over a quarter turn.
        let mut points = ring(20.0, 120);
        points.extend(ring(28.0, 160));
        let out = kept(
            &[(100.0, 100.0)],
            &points,
            &mut [at(100.0, 100.0, 0.9), at(108.0, 100.0, 0.6)],
            None,
        );
        assert_eq!(out, [(100.0, 100.0, 0.9)]);
    }

    #[test]
    fn disjoint_instances_both_survive() {
        let out = kept(
            &[(60.0, 60.0), (220.0, 220.0)],
            &ring(20.0, 40),
            &mut [at(60.0, 60.0, 0.8), at(220.0, 220.0, 0.9)],
            None,
        );
        assert_eq!(out, [(220.0, 220.0, 0.9), (60.0, 60.0, 0.8)]);
    }

    /// The decisive case for shared edges over bounding boxes: the box of each disc overlaps
    /// that of the next, and their edges touch at a point.
    #[test]
    fn touching_instances_all_survive() {
        let places = [(60.0, 60.0), (88.0, 88.0), (128.0, 88.0)];
        let mut matches = places.map(|(x, y)| at(x, y, 0.9));
        let out = kept(&places, &ring(20.0, 40), &mut matches, None);
        assert_eq!(out, places.map(|(x, y)| (x, y, 0.9)));
    }

    #[test]
    fn max_matches_caps_the_output() {
        let out = kept(
            &[(60.0, 60.0), (200.0, 60.0), (60.0, 200.0)],
            &ring(20.0, 40),
            &mut [
                at(60.0, 60.0, 0.7),
                at(200.0, 60.0, 0.9),
                at(60.0, 200.0, 0.8),
            ],
            NonZeroUsize::new(2),
        );
        assert_eq!(out, [(200.0, 60.0, 0.9), (60.0, 200.0, 0.8)]);
    }

    #[test]
    fn rejected_candidates_do_not_consume_the_limit_or_change_tie_order() {
        let out = kept(
            &[(60.0, 60.0), (60.0, 200.0), (200.0, 60.0)],
            &ring(20.0, 40),
            &mut [
                at(200.0, 60.0, 0.7),
                at(61.0, 60.0, 0.8),
                at(60.0, 200.0, 0.7),
                at(60.0, 60.0, 0.9),
            ],
            NonZeroUsize::new(2),
        );
        assert_eq!(out, [(60.0, 60.0, 0.9), (60.0, 200.0, 0.7)]);
    }

    #[test]
    fn equal_scores_are_ordered_by_position() {
        let parts = [(200.0, 60.0), (60.0, 200.0), (60.0, 60.0)];
        let mut matches = parts.map(|(x, y)| at(x, y, 0.75));
        let out = kept(&parts, &ring(20.0, 40), &mut matches, None);
        assert_eq!(
            out,
            [(60.0, 60.0, 0.75), (60.0, 200.0, 0.75), (200.0, 60.0, 0.75)]
        );
    }

    #[test]
    fn a_match_says_how_well_the_edges_it_lies_on_hold_it() {
        let points = ring(20.0, 40);
        let finest = |field| FinestLevel {
            field,
            points: &points,
            polarity: Polarity::Match,
            level: 0,
        };
        let (scene, empty) = (field(&[(60.0, 60.0, 20.0)]), field(&[]));
        for (field, held) in [(&scene, 20.0), (&empty, 0.0)] {
            let mut mask = InstanceMask::default();
            let matches = &mut [at(60.0, 60.0, 0.9)];
            let out = suppress(
                &mut mask,
                &finest(field),
                matches,
                0.5,
                None,
                &mut Vec::new(),
            );
            let c = out[0].constraint.expect("it was measured");
            assert!((c.position - held).abs() < 1.0, "{c:?}");
        }
    }
}
