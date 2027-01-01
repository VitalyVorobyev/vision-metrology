# ADR-0030: The lines and arcs of a contour are chosen together

- Status: Accepted
- Date: 2026-12-31

## Context

`segment_polyline` split a contour at sharp turns and by Douglas–Peucker, and then merged neighbours
greedily. Each piece was fitted alone. A span that neither a line nor an arc described was left out
without a word, against ADR-0006. Two neighbours ended at different points, and a merge that looked
good early could spoil a better one later.

## Decision

- **The fewest pieces that each stay within the caller's limits, and of equally many the ones with the least squares.** The
  two parts never trade: neither noise nor a slow form error buys a break. Points that nothing describes count more than
  any piece. So the limits do what they say, and a part that is not quite round stays one arc within `max_arc_dev`.
- **Noise beside the limit.** A limit `L` holds as `√(L² + (3σ)²)`, so that a single noisy point does not cut a long piece. σ is the lower quartile of the
  scatter of 8 neighbours about an arc, so it does not contain a slow form error. The allowance is at most the limit itself: without that bound
  12 random points in a square of 40 px were one piece.
- **The choice is among breaks that the points show.** These are where two models beat one, in windows of 4, 8, 16, … points to each side, by 9 in
  the cost `Σ d²/σ²` and by an rms of 0.3 of the smaller limit, and where a short window turns by 70° or more. A first
  pass at that cost, with a price of 20 for a line and 23 for an arc and σ at least a tenth of the smaller limit, takes
  the good ones and moves each to a better place near it. One too many does no harm, because the choice drops it.
- **Then all breaks move together.** The pieces keep their number and kinds, and dynamic programming finds the places with the
  least squares, up to 24 points to each side of each break and twice when one goes that far. Moving one break at a time stopped where no single
  move helped, and that depends on the order of the points. Places that fit alike are decided by pieces of about the same length, so not by the order either.
- **A line, unless the points are an arc:** of a piece that both describe, it is an arc when its squares are lower by 3 σ². Gentle
  arcs within the limits keep their radius.
- **Dynamic programming with sums in O(1).** Each stretch holds its moments up to the fourth order, from which the line and Taubin's circle follow.
  The limits need a look at every point, so they are checked only where a piece would improve the answer.
- **A closed contour begins at its leftmost point,** so the caller's first point cannot matter. The choice is solved again from the
  breaks of its own answer, up to 8 times, and the best counts.
- **Short arcs last.** The search may use arcs from 5 points. One below `min_segment_points` is a sharp corner when two lines stay
  within 0.85 of the limit without it. Else it goes to its neighbours or takes points from them, whichever has the lower cost, and it must keep 80% of its
  sweep. What is left goes to the neighbours as far as their limits allow, and the rest is unexplained.
- **Neighbours share their end** where the shapes meet or come closest, near the points, or in the middle of the break. When every
  such point is off one of the shapes by more than the limit, as across a gap before a corner, each piece keeps its own end.
  Tangency is not enforced.
- **What nothing describes is returned** as an `UnexplainedStretch` with its range and a reason. The ranges of
  pieces and stretches cover every point exactly once.

The default of `min_segment_points` rises to 8. `ContourSegmentConfig` loses `smooth_sigma` and `corner_angle_rad`, which set the first split.

## Why not the plain rule

The plain rule chooses among all points, not only among the breaks that show. It loses small roundings: two lines that meet in the middle
of a rounding each have only half of it to cover. An exact reference that tries every break was run on rounded rectangles of 80 × 50 px at the default
limits of 1 px:

| Right of 40, at noise of 0 / 0.1 / 0.3 px | Radius 5 px | 8 px | 15 px | 40 px |
|---|---:|---:|---:|---:|
| Every break tried | 20 / 1 / 0 | 40 / 40 / 2 | 40 / 40 / 40 | 40 / 40 / 40 |
| Only the breaks that show | 40 / 40 / 19 | 40 / 40 / 35 | 40 / 40 / 40 | 40 / 40 / 40 |
| 0.5.0 | 40 / 29 / 0 | 40 / 40 / 0 | 40 / 40 / 0 | 40 / 40 / 0 |

A rounding shows at its two ends and not in its middle, so the lines are not offered the place where they would meet.

**The price: a corner that does not show cannot be found.** On drawn scenes with 2220 known corners (two lines at 4° to 90°, rounded and sharp
rectangles, noise up to 0.3 px), the reference finds 2016. Of these, 4 are missing here, all in noise of 0.3 px: 2 where two lines turn by 4°,
and 2 at a radius of 8 px.

## Alternatives

- **A price per piece against the squares in units of σ².** It was tried and does not work on real parts: σ knows only the fine noise, so a
  slow form error always pays for a break. An arc of 60 px radius with two periods of 0.5 px came back in 2.6 pieces, with a radius 14 px off,
  and the arc of a bearing in 16. A larger `max_arc_dev` changed nothing.
- **Greedy merging under a statistical test** (Wenzel and Förstner 2013). It is simpler, but it is a local choice, and their
  pieces do not meet.
- **The number of false alarms of the whole contour** (Rajaei and von Gioi 2020). It needs the image gradient, and it tries
  every partition of at most 10 parts.
- **Tangency at each join.** Parts have real corners of a few degrees, and a wrong tangency bends both fits.

## Consequences

- **What fits one piece within the limits is one piece.** A gentle arc and its tangent can be one arc, and a square of 10 px often is an arc and a line at
  limits of 1 px. Lower the limits to tell them apart.
- **`max_dev` of a piece can be beyond the caller's limit** by the allowance for noise, up to 1.41 times it: on the board photo 1.06 px at a limit of 0.75 px.
- The detector rounds a sharp corner over about 5 points, and nothing in the points tells that from a radius of 2 to 3 px: the radii overlap.
  So the default of `min_segment_points` is 8, up from 5: sharp corners are far more common. The price is that a corner of 3 px at 90° is two lines. With 5 such corners are arcs, and so are most of
  the sharp ones ([evidence](../../evidence/pcb.md#rounded-corners)).
- **Small shapes and shallow roundings are lost at the default limits of 1 px:** squares with sides under 12 px, hexagons with sides under 20 px, and
  corners of 5 px at 60° ([evidence](../../evidence/pcb.md#small-shapes)). A limit that shrinks with the piece was tried and left out: a share of its extent small
  enough to help hexagons breaks small roundings in noise.
- **It costs time:** without start-up 2.9 times the instructions of 0.5.0 on the edges of the board photo, 5.8 times on squares of 190 points, 7 times on thread flanks
  of 30,000 points and 63 times on a closed random walk of 10,000, which has no shape to find ([counts](../../evidence/pcb.md#pcb-stage-timings)). A
  test counts the points and cells that are looked at. After a refused piece only what it can have changed is worked out again, which gives the same answer.
- **The direction can still matter in noise:** in 1 or 2 of 200 rounded rectangles at 0.1 px, when the points are reversed, turned or mirrored, and in up to 28 of
  360 polygons whose corners are rounded by 2 to 8 px ([counts](../../evidence/pcb.md#rounded-shapes-in-noise)).
- On the board photo the pieces miss about as many points as those of 0.5.0 ([evidence](../../evidence/pcb.md#outlines-and-widths-of-traces)).
