# ADR-0026: Dimensions: fits with a covariance, relations, and a tolerance check

- Status: Accepted
- Date: 2026-12-23

## Context

A drawing asks for a slot width, a hole diameter or the parallelism of two edges, and a limit
for each. Until now the library stopped at the fitted edge. The user computed the distance,
usually between two infinite lines at a point nobody had chosen, and compared it with the limit
without knowing whether the measurement could tell the two apart. An `rms` does not answer that:
it is the scatter of the points, not the error of the fit, and on a short arc the two differ by
orders of magnitude.

## Decision

**Every primitive fit carries a covariance.**
- It is over parameters that stay regular in ordinary use: a line by its angle and its offset
  at the centroid of the points used, a circle by `cx, cy, r`, an ellipse by `cx, cy, a, b,
  angle`. An ellipse with equal axes has no direction: the variance of its angle is infinite,
  and the rest of the matrix is unaffected.
- `Fit::covariance()` is a method. The fit keeps the normal equations `N = Σ w J Jᵀ` of its last
  step and the variance of a point, and inverts them on request. A fit whose covariance nobody
  reads costs the same as before, but for a short line fit, which pays for its extent.
- **A robust loss changes the variance of a point.** `N⁻¹ · Σ w r² / (n − p)` takes the
  down-weighted residuals as they are and comes out too small, by a fifth for a Tukey radius
  of 3.5 σ, and too large for a Huber loss with outliers. The covariance is that of an
  M-estimator, `N⁻¹ · s²` with `s² = n/(n − p) · K · Σw · Σψ² / (Σψ′)²` and `ψ = w r`. `K` is
  Huber's correction for few points, `1 + p/n · var(ψ′)/mean(ψ′)²`; without it an ellipse
  through 12 points states a tenth too little. Without a loss it is the textbook
  `Σ r² / (n − p)`. A pose fit counts each pair twice: along its residual the influence
  changes by `ψ′`, across it by `w`.
- **A point of weight near zero carries no information**, and needs no rule of its own: it adds
  nothing to `N`, `Σw`, `Σψ²` or `Σψ′`. It still counts in `n`, where the factor `n/(n − p)`
  hardly feels it. Replacing `n` by an effective number of points changed nothing measurable.
- `None` when the fit did not converge, when `n ≤ p`, or when `Σψ′` is not positive, which means a
  Tukey radius inside the noise.
- `Fit::with_point_sigma` replaces the variance of a point by one the caller knows. It is what
  a fit through very few points needs.
- **It covers random errors that are independent from point to point.** It does not cover
  bias. It does not know that two calipers averaged the same pixels, which makes it too small
  ([evidence](../../evidence/dimensions.md#overlapping-calipers)). The rustdoc says so with the
  size of the effect.
- **It does not cover a fit that keeps an outlier**, which still happens where hardly more points are
  sound than the shape has parameters. No quantity computed at that solution shows it.

**A line fit keeps the extent of its points**, because a drawing's edge is finite.

**The relations are plain functions in the module `relate`**, on `Fit` and on a
`MeasuredPoint`. Each returns `Measured { value, sigma, status }` in the unit of its input. Millimetres
come from mapping the caliper hits onto the plane and fitting there, so no relation needs to
know a scale. The features are taken as independent and the propagation is first order.

| Relation | Definition |
|---|---|
| Distance to a line | From the infinite line, never negative |
| Line to circle, circle to circle | Between the outlines, not the centres. Negative where they cross. A circle inside another gives the smallest wall |
| Angle of two lines | The smaller one, 0 to 90° |
| Concentricity | The distance of the centres, and beside it the diameter of the zone, twice that, which is what a drawing limits |
| Gap, slot width | Perpendicular to the mean direction, or to one of the two edges, over the stretch where the two face each other: at its middle, and the smallest and largest value at its ends |
| Parallelism, perpendicularity | The width of the zone, parallel to or square to the reference, that holds a straight edge of a given length at the fitted angle. The signed angle is beside it |

- **A gap needs a common stretch and nearly parallel edges.** Without either, the width is a
  typed reason. The largest angle is an argument without a default: only the caller
  knows what still counts as a slot.
- **The length of the zone is a required argument.** A drawing asks for it over the whole side, and
  calipers stop short of the corners. The extent of the points would make the zone too small, and a
  bad part would pass.
- **The zone is that of the fitted edge.** Its straightness is `max_dev` of the fit, reported
  apart, so that a burr does not read as a tilt.

**`Tolerance::check` compares one value with its limits.** Within `k` σ of a limit the verdict
is `Uncertain`, after the idea of ISO 14253-1. A value without a σ is an error unless `k` is 0,
and so is a NaN: neither may pass by omission. A value whose fits did not all converge is
`Uncertain` where it would pass, because σ does not hold their error. What a verdict means for the part stays with the
application ([ADR-0016](0016-scope-what-we-do-not-build.md)).

**Rectangles and slots are fitted as one shape.** `fit_rect` solves for one angle, one centre
and two sizes over the points of all four sides; `fit_slot` for two parallel sides and two half
circles of one radius. The side of each point is known, because its caliper was placed on it.
Each side is also fitted alone. That fit is what shows a missing side or a corner that is not
square, and it goes straight into the relations. With a side missing there is no joint fit,
and the others are still reported.
- Calipers stay clear of the corners by `MetrologyObject::corner_margin`, counted from the edge of
  the averaging width.
- A caliper on an ellipse is a `MeasureRadial` on the circle of curvature, so it averages along the
  curve ([ADR-0008](0008-calipers.md)).

## Alternatives

- **The full sandwich covariance `H⁻¹ G H⁻¹`.** It allows a different noise per point, and is
  itself too noisy for the 10 to 30 points of a caliper fit.
- **A covariance field, as on `RigidFit`.** `Fit` is generic, so the field would need a public
  trait to name its size.
- **`Error` for a gap without a common stretch.** The edges were measured; ADR-0006 makes that a result.
- **Signed distances.** They would remove the bias near zero, but the direction of a fitted line
  has no sign, so neither has the distance.
- **A bootstrap or an unscented transform.** They cost many fits per dimension and differ from
  first order only near zero, far from any limit that is worth checking.
- **Four independent lines for a rectangle.** Each short side then has its own angle, which its
  few points barely determine.

## Consequences

- First order fails where a value that cannot be negative comes within about two σ of zero: the
  mean is then too large and the stated σ too large too. For a concentricity far inside
  its limit this does not change the verdict.
- Two relations that share a feature are correlated, and the library does not say so.
- `k` is the caller's, and the guard is not widened for few points. Student's t gives the `k` that
  keeps the rate of wrong passes, and the guide has the table.
- **A fit can be wrong and sure of it.** Nothing in `Measured` tells a wrong edge or a kept outlier, so
  the guide asks for a look at `n_used` and at the nominal size first.
- The generic names (`gap`, `diameter`, `Measured`, `Tolerance`) are not in the prelude.
- A new primitive needs its Jacobian, a covariance row in the accuracy suite and a binding.
