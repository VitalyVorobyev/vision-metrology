# Laser profiles and height maps

Whether a step, a gap or a volume measured on a laser scan is right, whether its standard deviation
is the one that repeated measurements show, and when it is wrong and does not say so. The headline
numbers are in the [performance guide](../performance.md), and how to use the operators is in
[measuring on laser profiles](../profiles.md).

**All scans here are rendered.** No public set of laser scans was found whose heights were measured
with another instrument, so the operators are experimental.

## How it was measured

A synthetic head draws the image of a light sheet on a surface of known shape ([the
renderer](../../crates/vision-metrology/examples/common/scanner.rs)), with the thickness of the
sheet, the blur of the lens, speckle, shot and read noise, saturation, shadows and a second
reflection. `LaserExtractor` finds the stripe, `laser_line_to_profile` lifts it, and the features
are measured. Unless a table says otherwise:

- 0.05 mm per pixel and per sample, 300 mm away, 30° between the sheet and the optical axis: one
  pixel is 0.1 mm of height;
- a sheet of 0.1 mm (one σ), blur of 0.7 px, a stripe of 160 grey levels, noise of 1.5 grey levels,
  speckle of contrast 0.1;
- 300 trials for each row, 100 for a map, each with the part at another place.

The columns: the mean error (bias), the spread of the errors, the ratio of the stated standard
deviation to that spread, the share of errors above 3 stated standard deviations, and the same share
**with the allowance** that the guide asks for: 0.04 px of height, or 0.02 mm along the profile. The
normal distribution has 0.3 %.

Reproduce with `cargo test --release -p vision-metrology --all-features --test accuracy
laser_features -- --include-ignored --nocapture`.

## Wrong and sure of it

A step of 0.5 mm between two pieces of 13 mm, under conditions that the caller did not notice. A
trial is *refused* when a piece has no fit. *Robust* is a Tukey radius of 0.1 mm.

| Condition | Error, plain | Above 3 σ | Error, robust | Above 3 σ |
|---|---:|---:|---:|---:|
| none | 0.000 | 0.3 % | 0.000 | 0.3 % |
| The range reaches 0.5 mm over the edge | −0.065 | 0 | 0.000 | 1.3 % |
| 1 mm | −0.118 | 0 | 0.000 | 1.3 % |
| 2 mm | −0.196 | 0 | 0.000 | 1.3 % |
| 4 mm | −0.276 | 21 % | refused | |
| A reflection twice as bright, 1.5 mm up, over 3 mm | +0.769 | **100 %** | refused | |
| the same, 0.3 mm up | +0.121 | 0 | refused | |
| A reflection of 0.6, 0.15 mm up, which merges with the stripe, over 3 mm | +0.033 | 0.3 % | +0.029 | 0 |
| **the same over the whole piece** | **+0.054** | **100 %** | **+0.054** | **100 %** |
| **A reflection twice as bright, 1.5 mm up, over the whole piece** | **+1.500** | **100 %** | **+1.500** | **100 %** |
| A ripple of 0.02 mm, 8 mm long | 0.000 | 0 | 0.000 | 0 |
| No light over 2 of 13 mm | 0.000 | 0.7 % | 0.000 | 0.3 % |

A range over an edge or a ripple makes the residuals large and correlated, and the standard
deviation grows with them. Points that are wrong together over the whole piece leave no trace:
nothing in one profile tells a reflection from a surface.

For a gap of 1 mm between sharp edges:

| Condition | Error | Spread | Above 3 σ | With the allowance |
|---|---:|---:|---:|---:|
| none | 0.002 | 0.011 | 0.7 % | 0.3 % |
| Speckle of contrast 0.3 | 0.014 | 0.039 | 3.0 % | 2.7 % |
| Overexposed: 600 grey levels, cut at 255 | −0.055 | 0.006 | 100 % | 2.3 % |
| The edges have a radius of 0.3 mm, `end_of_face` | 0.142 | 0.021 | 100 % | 100 % |
| The edges have a radius of 1 mm, `end_of_face` | 1.135 | 0.038 | 100 % | 100 % |
| A streak of 0.15 mm, 0.6 times as bright, 0.1 mm beside one edge | 0.009 | 0.017 | 0.7 % | 0.3 % |
| The same, 0.2 times as bright | 0.041 | 0.069 | 23 % | 22 % |

Speckle of 0.3 makes a sample dark or moves it by more than the drop, and the face then seems to end
early. `end_of_face` passes samples of a quarter to half of the brightness, and does not take a drop
of less than 5 times the scatter: without these two rules 25 % of the gaps were above 3 σ, by up to
0.74 mm. A darker streak still ends the face.

## Steps

@STEPS@

The size of the step does not matter. The spread follows `1 / sin(angle)` and more, since the stripe
is also wider in height under a small angle.

A step of 0.5 mm at 30° over the thickness of the sheet and the speckle:

@SHEETS@

**Without speckle the stated value is too small.** A level piece crosses no pixel row, so its
samples share the error of the extractor at one phase, 0.02 to 0.04 px, and their residuals do not
show it. A stripe that is saturated 4 or 12 times has the same: 0.74 and 0.70, with 8 and 13 % above
3 σ, and 0.7 % with the allowance. A faint one of 25 grey levels has 0.96.

**Short pieces.** The height of a level piece by its length:

@SHORT@

Taking the samples as independent gives 0.5 for all of these: 3 to 5 neighbours count as one.

## Gap and flush

Sharp edges, by `end_of_face`, with shadows:

| Case, mm | Bias | Spread | Stated / observed | Above 3 σ | With the allowance |
|---|---:|---:|---:|---:|---:|
| gap 0.2, flush 0 | 0.004 | 0.010 | 1.07 | 0.7 % | 0 % |
| its flush | 0.000 | 0.004 | 1.08 | 0.7 % | 0 % |
| gap 0.5, flush 0 | 0.002 | 0.009 | 1.17 | 0.3 % | 0 % |
| its flush | 0.000 | 0.004 | 1.06 | 1.0 % | 0 % |
| gap 1, flush 0.3 | 0.002 | 0.011 | 1.04 | 0.7 % | 0.3 % |
| its flush | 0.000 | 0.005 | 1.03 | 0.7 % | 0 % |
| gap 2, flush 1 | 0.002 | 0.009 | 1.22 | 0 % | 0 % |
| its flush | 0.000 | 0.005 | 0.97 | 1.0 % | 0 % |
| gap 5, flush 0 | 0.002 | 0.009 | 1.22 | 0 % | 0 % |
| its flush | 0.000 | 0.007 | 0.95 | 1.3 % | 0.3 % |

Rounded edges, by the circle, with the scatter of a point taken from the face:

| Case, mm | Bias | Spread | Stated / observed | Above 3 σ | With the allowance |
|---|---:|---:|---:|---:|---:|
| gap 0.2, flush 0, radius 1 | −0.021 | 0.060 | 1.63 | 0 % | 0 % |
| its flush | 0.000 | 0.005 | 0.97 | 1.7 % | 0.3 % |
| gap 0.5, flush 0.3, radius 1 | −0.026 | 0.061 | 1.67 | 0 % | 0 % |
| its flush | 0.000 | 0.005 | 1.00 | 0.7 % | 0 % |
| gap 1, flush 1, radius 1 | −0.024 | 0.061 | 1.60 | 0 % | 0 % |
| its flush | 0.000 | 0.006 | 0.94 | 0.7 % | 0 % |
| gap 3, flush 0.3, radius 1.5 | −0.011 | 0.046 | 1.62 | 0 % | 0 % |
| its flush | −0.001 | 0.007 | 0.99 | 0.7 % | 0 % |
| gap 5, flush 0.3, radius 2 | −0.012 | 0.043 | 1.46 | 0.3 % | 0.3 % |
| its flush | 0.000 | 0.009 | 0.99 | 0.3 % | 0 % |

The circle through a short round edge is badly determined, and its gap comes out up to 0.03 mm too
small. The stated value is up to 1.7 times too large, since the stripe scatters less on a flank. A
circle that takes its own scatter has none to state in 6 to 41 % of the trials. A radius of 0.5 mm
has fewer than the 10 samples that a piece needs, and is refused. With speckle of 0.3 the spread at
a radius of 1 mm is 0.24 mm.

## Bends and beads

Angles in radians, lengths in mm, sections in mm².

| Case | Bias | Spread | Stated / observed | Above 3 σ |
|---|---:|---:|---:|---:|
| 90 deg, radius 2: angle | 0.0000 | 0.0008 | 1.06 | 1.3 % |
| height of the corner | 0.000 | 0.004 | 1.09 | 0.7 % |
| place of the corner along the profile | 0.000 | 0.004 | 1.05 | 1.7 % |
| radius | 0.002 | 0.029 | 0.80 | 4.3 % |
| 120 deg, radius 1: angle | 0.0000 | 0.0011 | 0.96 | 1.0 % |
| height of the corner | 0.000 | 0.004 | 0.97 | 0.7 % |
| place of the corner along the profile | 0.000 | 0.006 | 1.02 | 1.0 % |
| radius | 0.011 | 0.113 | 1.10 | 3.3 % |
| 120 deg, radius 3: angle | 0.0000 | 0.0014 | 0.93 | 1.3 % |
| height of the corner | 0.000 | 0.005 | 0.92 | 1.0 % |
| place of the corner along the profile | 0.001 | 0.007 | 1.02 | 0.3 % |
| radius | 0.000 | 0.064 | 1.00 | 1.3 % |
| 150 deg, radius 3: angle | −0.0001 | 0.0014 | 1.00 | 1.3 % |
| height of the corner | 0.000 | 0.004 | 0.99 | 1.0 % |
| place of the corner along the profile | −0.002 | 0.013 | 1.01 | 0.3 % |
| radius | 0.028 | 0.408 | 1.09 | 3.3 % |
| 4 mm wide, 0.3 mm high: section | 0.000 | 0.013 | 1.04 | 0.7 % |
| crown | 0.002 | 0.006 | 1.08 | 1.3 % |
| 6 mm wide, 1 mm high: section | 0.000 | 0.017 | 0.99 | 0 % |
| crown | 0.002 | 0.006 | 1.09 | 0.7 % |
| 8 mm wide, 2.5 mm high: section | −0.002 | 0.021 | 0.96 | 2.3 % |
| crown | 0.001 | 0.006 | 1.96 | 0 % |

A radius needs a long arc: at 150° and 3 mm the arc spans 30°, and the radius scatters by 0.4 mm.

## What has no crown

`Profile::extremum` smooths the profile by a parabola, which gives a number for any shape. *No test*
is what it gives; *refused* is what the test of the shape and of the fall on both sides leaves out.
Lengths in mm, a width of 1 mm, and 2 for the widest bead. The range reaches 0.5 mm past the shape.

@CROWNS@

A hole up to a quarter of the width is allowed. A flat top reads high because the parabola overshoots
at its edges, and a ridge reads low because it is cut. **With less than about 10 times the scatter of
0.01 mm between top and foot the shapes cannot be told apart**, and one of 8 low ribs and 4 of 10
flat ridges pass. The limits were chosen on other scans than these.

## Height maps

50 images, 0.2 mm apart, in cells of 0.1 × 0.2 mm, with a plate that is tilted by about 1°; 100 maps
for each row. The volume is that of a dome 4 mm wide, 9.425 mm³ at a height of 1.5 mm, and the
allowance counts over its area.

@MAPS@

The cells under the dome of 1.5 mm scatter by 0.024 mm, those of the plate by 0.012: the stripe is
wider on a flank. So the noise is taken under the mask, with the shape taken out by the third
differences of neighbouring cells. With the noise of the plate, in the column beside it, the stated
value of a high dome is a third too small. @PADS@

**A cell of one sample leaves holes.** With cells as wide as a sample, 2 % of the cells of the dome
stayed empty by chance, and the volume was 0.15 mm³ too small, 9 σ. `missing_area` said so. With two
samples to a cell none was empty.

**Flatness reads the noise.** The mean zone on a plate that is flat:

| Scan | Scatter of a cell | All cells | 99.9 % | 99 % | True |
|---|---:|---:|---:|---:|---:|
| speckle 0.1 | 0.012 | 0.096 | 0.084 | 0.065 | 0 |
| speckle 0.3 | 0.040 | 0.412 | 0.342 | 0.241 | 0 |
| a ripple of 0.02 mm | 0.019 | 0.125 | 0.110 | 0.088 | 0.04 |

## One stated standard deviation

The ratios above are averages over many trials. The value that **one** piece states has a scatter of
its own, because the correlation is read from the same few samples. Simulated series of known
correlation, 3000 for each row; the factor is how many samples count as one:

| Samples | Factor | Median, stated over true | Below 0.7 | Above 1.5 | Above 2 |
|---:|---:|---:|---:|---:|---:|
| 260 | 1 | 1.96 | 0 % | 100 % | 30 % |
| 120 | 3 | 1.14 | 0 % | 5.6 % | 0.7 % |
| 260 | 3 | 1.13 | 0 % | 4.5 % | 0.4 % |
| 500 | 3 | 0.98 | 0 % | 1.4 % | 0.1 % |
| 260 | 9 | 0.86 | 24 % | 4.9 % | 0.2 % |
| 500 | 9 | 0.94 | 10 % | 4.7 % | 0.4 % |

A piece of up to 250 samples takes at least 4 neighbours for one, and less from there to 1000. That
is why independent samples state twice their error, and why only a stripe with a longer correlation,
such as one with a ripple, states too little. A single value that is far too large comes from a sum of correlations that followed the noise. A
height map reads the correlation from up to 128 rows and columns.

## A wrong light sheet

A calibration error of the light sheet moves all points together. Without noise, for a level and for
a step of 2 mm around the height at which the sheet is pivoted, 300 mm away:

| Error of the sheet | Angle | A height, mm | A step of 2 mm, mm | Slope of a level, µm per mm |
|---|---:|---:|---:|---:|
| 0.05 mm along its normal | 15° | 0.187 | 0.0013 | 0 |
| | 30° | 0.087 | 0.0007 | 0 |
| | 45° | 0.050 | 0.0005 | 0 |
| 0.1° about the profile | 15° | 0.007 | 0.0131 | 0 |
| | 30° | 0.003 | 0.0061 | 0 |
| | 45° | 0.002 | 0.0035 | 0 |
| 0.1° about the vertical | 15° | | 0 | 6.5 |
| | 30° | | 0 | 3.0 |
| | 45° | | 0 | 1.75 |

## What was left out

**Splitting a profile into its pieces automatically.** `segment_polyline` on points scaled to
pixels, with a tolerance of 3 and 5 times the scatter, found the pieces of a flank or a bend, a
level and a step in 2 of 1080 profiles. Speckle that several samples share looks like short lines
and arcs. So the caller names the ranges.
