# ADR-0030: The lines and arcs of a contour are chosen together

- Status: Accepted
- Date: 2026-12-31

## Context

`segment_polyline` split a contour at sharp turns and by Douglas–Peucker, and then merged neighbours
greedily. Each piece was fitted alone. A span that neither a line nor an arc described was left out
without a word, against ADR-0006. Two neighbours ended at different points, and a merge that looked
good early could spoil a better one later.

## Decision

- **One cost for the whole contour, minimised exactly.** A point costs `d²/σ²`, with `d` its distance from
  its piece. A line costs 20 more and an arc 23. Dynamic programming over candidate breaks finds the
  cheapest cover. A piece must stay within `max_line_dev` or `max_arc_dev` and have `min_segment_points`.
- **The minimum is applied last.** The search may use arcs from 5 points, at 9 more in the cost, so that a small rounding is found as what it is.
  One below the minimum goes to its two neighbours when both stay within their limits, or takes points from them when it keeps 80% of its
  sweep, and is otherwise unexplained. With the minimum inside the search, an arc took points of one side only to be long enough: it hooked into
  the side, with a radius several times too large.
- **σ is measured on the contour:** the median scatter of 8 neighbours about an arc. It is at least a tenth of
  the smaller limit, because real edges are never quite straight, and neighbouring points share their noise.
- **Candidates are where two models beat one,** in windows of 4, 8, 16, … points to each side, by 9 in the
  cost and by an rms of 0.3 of the smaller limit. Points where a short window turns by 70° or more are candidates
  too. A stretch between two candidates that nothing describes is split until something does. After the
  choice, each break slides to its best place, and short pieces that are not worth their price go.
- **Sums in O(1) per piece.** A window or a stretch holds its moments up to the fourth order about one of its own
  points, and two neighbours add up. Taubin's circle and the line follow from them. Nothing depends on where the
  contour lies or begins, and the time is close to linear in the number of points.
- **A closed contour is solved as a cycle,** from every break within the reach of the shortest gap. A single
  circle competes with every other answer.
- **Neighbours share their end:** where the shapes meet or come closest, when that is within the limit of both
  shapes and within twice the limit of a point. Otherwise it is the middle of the break, projected on both shapes.
  Tangency is not enforced.
- **What nothing describes is returned** as an `UnexplainedStretch` with its range and a reason. The ranges of
  pieces and stretches cover every point exactly once.
- **A side of 10 points or more is an arc only if it is one without its two outer points at each end,** which a detector
  bends towards a sharp corner.

The default of `min_segment_points` rises to 8. `ContourSegmentConfig` loses `smooth_sigma` and `corner_angle_rad`, which set the first split.

## Alternatives

- **Greedy merging under a statistical test** (Wenzel and Förstner 2013). It is simpler, but it is a local choice, and their
  pieces do not meet.
- **The number of false alarms of the whole contour** (Rajaei and von Gioi 2020). It needs the image gradient, and it tries
  every partition of at most 10 parts.
- **A break at every point.** Exact, but quadratic in the contour's length.
- **A lower price.** At 6 to 12 noise adds pieces to rounded polygons.
- **Tangency at each join.** Parts have real corners of a few degrees, and a wrong tangency bends both fits.

## Consequences

- A corner whose rounding takes less than about 0.75 px off it is two lines, not an arc.
- The detector rounds a sharp corner over about 5 points, and nothing in the points tells that from a radius of 2 to 3 px: the radii overlap.
  So the default of `min_segment_points` is 8, up from 5: sharp corners are far more common. The price is that arcs of about 8 points have too large
  a radius at corners of 60° or less, and that some corners of 3 to 5 px are unexplained. With 5 both are right, and half of the sharp squares get
  an arc ([evidence](../../evidence/pcb.md#rounded-corners)).
- The break candidates are a search, not a proof: a break that no window shows is missed unless a limit is broken.
- The pieces are as good as the edge points. On the board photo 19 of the points on the read outlines have no edge point
  within 2 px and 25°, so no cutting of these edges can follow them.
