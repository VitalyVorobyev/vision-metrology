# ADR-0032: The deviation from a nominal contour is a relation between points

- Status: Accepted
- Date: 2027-01-01

## Context

`EdgeTracker` gives the offset of an edge from a prior curve, station by station. Three things lie between that and
"is the outline within its tolerance". A hidden stretch, or an edge beyond the search range, is only a station without
an edge, and the largest offset of the others passes the part unless `max_gap` is set. An offset along a smoothed
normal is longer than the distance at a corner. Nothing fits the contour to the nominal.

ISO 1101 bounds the zone of a line profile by the two envelopes of circles of diameter `t` centred on the nominal
line, which a datum system locates when one is given
([2012 edition, 18.5 and 18.6](https://www.slideshare.net/slideshow/profile-toleranceiso-1101-2012/60253206), read in a
reproduction; the 2017 edition was not read). Coordinate measuring software therefore reports
[twice the largest deviation](https://docs.hexagonmi.com/pcdmis/2023.1/en/helpcenter/mergedprojects/core/geometric_tolerances/Profile_of_a_Line.htm),
and by default a minimum-zone fit without datums.

## Decision

- **`relate::contour_deviation` takes points, not an image**: the placed nominal as a `Curve`, the stations, and at each
  the edge point or nothing. All are in one unit, pixels or, through `ImageToPlane::map`, millimetres.
- **The deviation is the distance to the nominal**, with the sign of `Curve`: positive towards `+n`, which is into a
  closed curve of positive area. The nearest point is sought along the contour no further from the station than twice the
  distance from the station to the edge point. That reaches round a right-angled corner, and not to the other wall of a slot.
- **The result** has the deviation at each station, the `smallest` and the `largest`, and the `zone`, `2 · max |d|`, as
  `Measured`. Beside them are the `rms`, the share of the nominal that was seen and the longest stretch that was not.
  `outside(&Tolerance)` lists the ranges beyond signed limits, which need not be symmetric. `check(&Tolerance, k)` is the worse
  verdict of `smallest` and `largest` against the same limits, so the two cannot disagree.
- **An unseen stretch never passes.** `max_unseen`, the longest distance along the nominal between two measured
  stations, is a required argument. Above it the values have `FitStatus::LowCoverage`, so `Tolerance::check` gives
  `Uncertain` in place of `Pass`, and `Fail` stays. No measured point at all is an `Error`, as in the fits.
- **The part stays as placed by default.** `ContourAlignment::BestFit` turns and shifts the points by least squares of
  their distances, and reports the motion and the largest shift of a point by it. A direction that the contour does not
  determine, such as along a straight line, is not moved.
- **`sigma` is the caller's scatter of one point.** Corners are measured like the rest.

## Alternatives

- **A recipe in the guide.** The connected search, the unseen stretch and the fit are where a user's own version goes wrong.
- **An operator on the image.** It would repeat the tracker's settings and bind the result to one sensor.
- **Best fit as the default.** It hides a shifted part, and
  [understates deviations](https://doi.org/10.1016/j.jmsy.2020.04.001).
- **A minimum-zone fit.** It is the value of a profile without datums, but spreads a local defect over the whole outline
  and follows single points. It waits for a consumer.

## Consequences

- No rigid motion gives less than the minimum zone. So a best-fit `zone` within the limit shows that the minimum zone
  of the measured points is too; one beyond it does not show the opposite, because a local defect can double it.
- A pose from a locator is itself a fit to the outline. A position tolerance needs a pose from the datum features.
- A narrow defect can be lost, however high it is: beside its flanks the strips still see the nominal edge. The
  [guide](../../contour-deviation.md#how-narrow-a-defect-can-hide) derives from `max_unseen` and the strip the width from which one cannot,
  and states the conditions on its shape, the noise and the threshold.
- Blur rounds a sharp nominal corner, and that reads as a deviation.
- The value is not a statement of conformity to ISO 1101.
- `relate` then needs the feature `curve`.
