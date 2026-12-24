# ADR-0029: Measuring on laser profiles and height maps

- Status: Accepted
- Date: 2026-12-24

## Context

`metric::laser_line_to_profile` ends at points in millimetres. A drawing asks for a step, a gap and
flush between two sheets, a bend, a weld bead's area, a flatness or a volume. Each of these words
has several meanings, and two readings of one part differ by more than the noise when the meaning is
not fixed. Neighbouring samples of a stripe also share pixels, speckle and smoothing, so a
covariance that takes them as independent claims too much.

## Decision

One module, `profile` (feature `profile`, which implies `relate`). A feature is a fit from `fit` and
a relation in the type of `relate`. It adds no tolerance and no point cloud
([ADR-0016](0016-scope-what-we-do-not-build.md)).

### The frame

**A profile lies in a frame that the caller states**: an origin, a unit vector `across` and a unit
vector `up`, square to it. A point `p` has the coordinates `((p − o) · across, (p − o) · up)`, and
the third one is dropped.
- For profiles in the frame of a table it is that frame's `x` and `z` (`ProfileFrame::xz`). When the
  third axis is the feed, the profile is the true section of a part that does not change along it,
  also under a tilted sheet.
- `ProfileFrame::of_sheet` is for a head without a table: `up` is the direction towards the camera,
  against the optical axis, laid into the sheet; the origin is the foot of the perpendicular from
  the camera; `across` is `up × n`, with `n` the normal of `LaserPlane`, which points at the camera.
  A sheet nearly square to the optical axis has no such direction and is an error. So no axis flips
  under a small change of the calibration.
- *Up* and *above* mean along `up`. A height is positive above its datum.

A sample without a point stays in its place as `None`, and so does one that is not finite.

### Pieces

**The caller names the stretch of a piece as a range of the first coordinate.** `Profile::line` and
`Profile::circle` fit the points in it with the `FitConfig` given. A piece without a fit has a
reason: too few points, a hole longer than a share of the range (a shadow, also at its ends), too
many points that the robust loss dropped, or points that do not determine the shape.

### Features

| Feature | Definition |
|---|---|
| Step | The distance between two pieces at the step: midway between their facing ends, perpendicular to the datum piece. Both lines are extended to there. Positive when the other piece is above. Beside it the angle between them. The pieces may not overlap along the datum, and the largest angle is an argument |
| Flush | The step between the faces of two sheets |
| Gap | Along the face of the datum sheet, between the outermost points of the two edges. For a rounded edge this is the point of the circle whose tangent is square to the datum face, which is how a drawing dimensions it. The laser hardly sees that point, so it is taken from the fitted circle and not from the last sample. For a sharp edge it is where the stripe falls to half of its brightness on the face. **Beside a floor or a sheet on another level both stripes are seen up to the edge, and it is where the profile crosses the middle between the two levels**; down a slope it is where the profile leaves the face by more than a given drop. A jump within three samples to a level that then stays is a floor. The last sample lies 1 to 2 px too far out, by the blur of the lens. A sample between a quarter and half of the brightness does not end the face: it can be a grain of speckle. Nor does a drop of less than 5 times the scatter of the face, whatever the caller gives. The shortest distance of two rounded edges is `relate::circle_circle_distance` |
| Corner | The intersection of two lines, and the angle between the directions from it to the two pieces, 0 to 180° |
| Bend radius | That of the fitted circle, on the surface that the laser sees |
| Highest, lowest point | The extreme value of the profile smoothed by a parabola over a given width, not the extreme sample, which is the one with the largest noise. It is measured only where that parabola describes the points: not over a hole, an edge or a ridge. The profile has to fall clearly on both sides of it before it comes to such a place or to the end of the range |
| Area | The integral of the height over the datum line along it, with the parts above and below it apart. A stretch without samples longer than a given length is not bridged: its length is reported beside the area |

### Height maps

- `HeightGrid` has an origin and one step for each axis, so that the resolution across and along the
  feed may differ. A cell is centred on its integer index (invariant 1).
- `HeightMap::add` takes points and the pose that maps them into the frame of the map, `add_at` a
  feed per unit of the encoder and its position. A sample goes to the cell with the nearest centre.
  **A cell holds the mean of its samples, and their number.** A cell on an edge therefore holds a
  height between the two levels.
- A cell without a sample is missing. It is NaN in the image of the map and 0 in its mask, and only
  `fill_holes`, with a limit on the size of a hole, gives it a value. Its count stays 0.
- **A plane** is fitted by `fit::fit_plane` as `z` over `(x, y)`, with the losses of `fit` and a
  covariance of the height at the centroid and the two slopes. Deviations are perpendicular to it.
- **Flatness** is the width of the zone between two planes parallel to the fitted one that hold a
  stated share of the cells under the mask, with those included that the robust loss dropped. It is
  not the minimum zone of ISO 12781, which can only be narrower. It has no standard deviation: noise
  makes it wider and never narrower.
- **Volume** is the sum of height over the plane times the area of the cell, above and below apart,
  with the area that has no samples beside it. Its noise is that of the cells under the mask, which
  scatter more on a flank than on the plate.
- **A step between two regions** is the mean height of one over the plane of the other, at the
  middle of the first.

### Correlated samples

**The covariance of a piece is widened by the correlation that its own residuals show.** The factor
`F = 1 + 2 Σ ρ_k` runs over the lags up to five times itself; then `n / F` samples are independent,
and the variance of a point is multiplied by `F`, with a correction for the parameters that the
piece spends. A piece with too few independent samples has no covariance. A short piece shows too
little of `F` by chance, so for up to 250 samples it is at least the one that the caller gives, or 4,
and `1000 / n` above. That floor falls without a step: a limit at one number of samples made the
`sigma` jump there. The same factor is
taken along the rows and along the columns of a height map, and the two are multiplied. A form
error, such as a ripple or a range that reaches over an edge, counts as correlated noise and widens
the `sigma`, as it should.

A wrong sheet or camera calibration moves all points together. It is in no `sigma`, and the guide
gives its size.

## Alternatives

- **A frame derived from the points**, such as their main direction. It turns with the part and its
  sign is arbitrary.
- **A fixed factor for the correlation.** The correlation comes from the speckle, the stripe and the
  smoothing, which differ from head to head.
- **The step at the middle of the other piece.** It extends one line further, which nearly doubles
  the variance, and for a tilted piece it is not the step.
- **The highest sample.** Its bias grows with the number of samples.
- **The gap between the last samples.** At a rounded edge the last sample depends on the exposure.
- **Interpolating a map between profiles.** It hides what was not measured.
- **Splitting a profile into pieces by itself**, with `contour::segment_polyline` on points scaled
  to pixels. On 1080 rendered profiles of a flank or a bend, a level and a step it found the right
  pieces in 2: speckle that is correlated over several samples looks like short lines and arcs. A
  splitter needs a model of that noise, and a part has a drawing, so the ranges are known.

## Consequences

- The step, the gap and the area depend on the ranges. A part that moves needs its ranges shifted
  first, for which a corner or an edge of the part serves.
- `sigma` is estimated from the piece itself. A short round edge takes the scatter of a point from
  the face beside it.
- A level piece lies at one phase to the pixel rows, so its samples share an error of about 0.04 px
  that no residual shows. The guide asks for an allowance.
- The operators are experimental until scans of parts with known heights confirm them.
