# Laser profiles and height maps

Whether a step, a gap or a volume measured on a laser scan is right, whether its standard deviation
is the one that repeated measurements show, and when it is wrong and does not say so. The headline
numbers are in the [performance guide](../performance.md), and how to use the operators is in
[measuring on laser profiles](../profiles.md).

**All scans here are rendered.** No public set of laser scans was found whose heights were measured
with another instrument, so the operators are experimental.
Straight pieces were also compared with [a real flat plate](physical.md#laser-set), whose scale a robot supports to 2 %.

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
- 300 trials for each row, 400 for a map, each with the part at another place.

The columns: the mean error (bias), the spread of the errors, the ratio of the stated standard
deviation to that spread, the share of errors above 3 stated standard deviations, and the same share
**with the allowance** that the guide asks for: 0.04 px of height, or 0.02 mm along the profile. The
normal distribution has 0.3 %.

Reproduce with `cargo test --release -p vision-metrology --all-features --test accuracy
laser_features -- --include-ignored --nocapture`, with `PROFILE_SEED=100001` in the environment for
the scans of these tables; the limits of the operators were chosen on others. The maps also use the
seeds 1, 200001 and 300001.

## Wrong and sure of it

A step of 0.5 mm between two pieces of 13 mm, under conditions that the caller did not notice. A
trial is *refused* when a piece has no fit. *Robust* is a Tukey radius of 0.1 mm.

| Condition | Error, plain | Above 3 σ | Error, robust | Above 3 σ |
|---|---:|---:|---:|---:|
| none | 0.000 | 0 | 0.000 | 0 |
| The range reaches 0.5 mm over the edge | −0.065 | 0 | 0.000 | 0 |
| 1 mm | −0.118 | 0 | 0.000 | 0 |
| 2 mm | −0.196 | 0 | 0.000 | 0 |
| 4 mm | −0.276 | 20 % | refused | |
| **A reflection twice as bright, 1.5 mm up, over 3 mm** | **+0.772** | **100 %** | refused | |
| the same, 0.3 mm up | +0.121 | 0 | refused | |
| A reflection of 0.6, 0.15 mm up, which merges with the stripe, over 3 mm | +0.032 | 0.7 % | +0.029 | 0 |
| **the same over the whole piece** | **+0.054** | **100 %** | **+0.054** | **100 %** |
| **A reflection twice as bright, 1.5 mm up, over the whole piece** | **+1.500** | **100 %** | **+1.500** | **100 %** |
| A ripple of 0.02 mm, 8 mm long | 0.001 | 0 | 0.001 | 0 |
| No light over 2 of 13 mm | 0.000 | 0 | 0.000 | 0 |

A range over an edge or a ripple makes the residuals large and correlated, and the standard
deviation grows with them. Points that are wrong together over the whole piece leave no trace:
nothing in one profile tells a reflection from a surface. A reflection brighter than the stripe is taken for it
([laser guide](../laser.md#how-the-stripe-is-chosen)). 0.5.0 kept the stripe here with its default
settings only. With the settings tuned for this table it took the reflection too (+0.769 mm over 3 mm). Use
`robust` and mask such light.

For a gap of 1 mm between sharp edges:

| Condition | Error | Spread | Worst | Above 3 σ | With the allowance |
|---|---:|---:|---:|---:|---:|
| none, sheets 0.3 mm apart in height | 0.002 | 0.009 | 0.038 | 0 | 0 |
| Speckle of contrast 0.3 | 0.017 | 0.047 | **0.298** | 8.3 % | 5.7 % |
| The same over a floor at −1 mm | 0.006 | 0.051 | **0.378** | 8.7 % | 6.3 % |
| Overexposed: 600 grey levels, cut at 255 | −0.045 | 0.017 | 0.068 | 88 % | 1.7 % |
| The edges have a radius of 0.3 mm, `end_of_face` | 0.138 | 0.022 | 0.201 | 100 % | 100 % |
| The edges have a radius of 1 mm, `end_of_face` | 1.135 | 0.039 | 1.248 | 100 % | 100 % |
| A streak of 0.15 mm, 0.6 times as bright, 0.1 mm beside one edge | 0.007 | 0.016 | 0.089 | 1.0 % | 0 |
| The same, 0.2 times as bright | 0.037 | 0.068 | 0.205 | 21 % | 21 % |

Speckle of 0.3 makes a sample dark or moves it by more than the drop, and the face then seems to end
early. `end_of_face` passes samples of a quarter to half of the brightness, and does not take a drop
of less than 5 times the scatter: without these two rules 25 % of the gaps were above 3 σ, by up to
0.74 mm. A darker streak still ends the face. Over a floor 0.5.0, with its own `end_of_face` and its settings tuned, had a
spread of 0.034 mm and 1.5 % above 3 σ at this speckle.

## Steps

| Angle | Step | Bias | Spread | Stated / observed | Above 3 σ | With the allowance |
|---:|---|---:|---:|---:|---:|---:|
| 15° | 0.1, 0.5, 2, 10 mm | 0.001 | 0.010 | 1.15–1.24 | 0 % | 0 % |
| 30° | 0.1, 0.5, 2, 10 mm | −0.001 | 0.005 | 1.09–1.17 | 0.2 % | 0.1 % |
| 45° | 0.1, 0.5, 2, 10 mm | 0.000 | 0.003 | 1.10–1.20 | 0.2 % | 0 % |

The size of the step does not matter. The spread follows `1 / sin(angle)` and more, since the stripe
is also wider in height under a small angle.

A step of 0.5 mm at 30° over the thickness of the sheet and the speckle:

| Sheet, σ | Speckle | Spread | Stated / observed | Above 3 σ | With the allowance |
|---:|---:|---:|---:|---:|---:|
| 0.05 mm | 0 | 0.004 | 0.60 | 15 % | 0 % |
| | 0.1 | 0.004 | 0.80 | 7 % | 0 % |
| | 0.3 | 0.008 | 1.16 | 0.7 % | 0 % |
| 0.1 mm | 0 | 0.002 | 0.73 | 12 % | 0 % |
| | 0.1 | 0.005 | 1.09 | 0.7 % | 0.3 % |
| | 0.3 | 0.016 | 1.12 | 0.3 % | 0.3 % |
| 0.2 mm | 0 | 0.003 | 1.57 | 0 % | 0 % |
| | 0.1 | 0.016 | 1.15 | 0 % | 0 % |
| | 0.3 | 0.041 | 1.07 | 0.3 % | 0.3 % |

**Without speckle the stated value is too small.** A level piece crosses no pixel row, so its
samples share the error of the extractor at one phase, 0.02 to 0.04 px, and their residuals do not
show it. A stripe that is saturated 4 or 12 times has the same: 0.83 and 0.81, with 3 and 7 % above
3 σ, and none with the allowance. A faint one of 25 grey levels has 1.31.

**Short pieces.** The height of a level piece by its length:

| Length, samples | Spread | Stated / observed | Above 3 σ | the same, no floor from 60 samples | Above 3 σ |
|---|---:|---:|---:|---:|---:|
| 1 mm, 20 | 0.0054 | 0.92 | 2.3 % | 0.92 | 2.3 % |
| 2 mm, 40 | 0.0037 | 1.04 | 0.7 % | 1.04 | 0.7 % |
| 2.9 mm, 58 | 0.0031 | 1.10 | 0.7 % | 1.10 | 0.7 % |
| 3.1 mm, 62 | 0.0030 | 1.10 | 0.3 % | 0.87 | 3.7 % |
| 6 mm, 120 | 0.0021 | 1.15 | 0 % | 0.97 | 2 % |
| 9 mm, 180 | 0.0017 | 1.18 | 0 % | 1.03 | 1 % |
| 12 mm, 240 | 0.0015 | 1.20 | 0 % | 1.05 | 0.3 % |

Taking the samples as independent gives 0.5 for all of these: 3 to 5 neighbours count as one. A
piece shows too little of that by chance, so it counts at least 4 as one up to 250 samples, and
`1000 / n` from there on. Without that floor the errors above 3 σ jump where the piece begins to
read its own residuals.

## Gap and flush

Sharp edges, by `end_of_face`, with shadows and no light on the floor:

| Case, mm | Bias | Spread | Stated / observed | Above 3 σ | With the allowance |
|---|---:|---:|---:|---:|---:|
| gap 0.2, flush 0 | 0.002 | 0.010 | 1.14 | 0 % | 0 % |
| its flush | 0.000 | 0.004 | 1.13 | 0 % | 0 % |
| gap 0.5, flush 0 | 0.001 | 0.009 | 1.22 | 0 % | 0 % |
| its flush | 0.000 | 0.004 | 1.14 | 0 % | 0 % |
| gap 1, flush 0.3 | 0.002 | 0.009 | 1.25 | 0 % | 0 % |
| its flush | 0.000 | 0.004 | 1.18 | 0 % | 0 % |
| gap 2, flush 1 | 0.001 | 0.009 | 1.22 | 0.3 % | 0 % |
| its flush | 0.000 | 0.005 | 1.17 | 0 % | 0 % |
| gap 5, flush 0 | 0.002 | 0.009 | 1.26 | 0 % | 0 % |
| its flush | 0.000 | 0.006 | 1.14 | 0.3 % | 0 % |

**A gap with a floor is the usual one.** Both stripes are seen up to the edge, and the blur joins
them by one or two samples at a height that no surface has. `end_of_face` takes the middle between
the two levels. The *plain rule* ends the face where the profile leaves it by more than `drop`: it
puts each end at its last sample, half a sample too far inside. Its two columns were measured with the extractor of 0.5.0.

| Gap, floor below the face, mm | Bias, plain rule | Above 3 σ | Bias | Spread | Stated / observed | Above 3 σ |
|---|---:|---:|---:|---:|---:|---:|
| 1, floor at −0.3 | 0.030 | 0 % | −0.008 | 0.012 | 1.70 | 0 % |
| 1, floor at −0.5 | 0.055 | 37 % | −0.001 | 0.015 | 1.39 | 0 % |
| 1, floor at −1 | 0.044 | 20 % | −0.003 | 0.015 | 1.36 | 0 % |
| 1, floor at −3 | 0.053 | 67 % | −0.002 | 0.015 | 1.40 | 0 % |
| 3, floor at −3 | 0.048 | 65 % | 0.001 | 0.015 | 1.33 | 0 % |
| 0.4, floor at −1 | 0.044 | 17 % | −0.001 | 0.016 | 1.25 | 0 % |
| 1, floor at −1, the other sheet 0.5 higher | 0.045 | 27 % | −0.002 | 0.016 | 1.30 | 0 % |
| 1, floor at −1, half of it in shadow | 0.027 | 8.7 % | 0.006 | 0.014 | 1.20 | 0 % |
| 2, floor at −2, the other sheet 0.3 higher, half of it in shadow | 0.034 | 30 % | 0.009 | 0.015 | 1.13 | 0 % |
| 1, floor at −1, speckle 0.3 | 0.047 | 17 % | 0.006 | 0.051 | 0.41 | 8.7 % |

The stated value here is that of one sample, since the exact place of the jump between two samples
is not seen.

Rounded edges, by the circle, with the scatter of a point taken from the face:

| Case, mm | Bias | Spread | Stated / observed | Above 3 σ | With the allowance |
|---|---:|---:|---:|---:|---:|
| gap 0.2, flush 0, radius 1 | −0.022 | 0.059 | 1.84 | 0 % | 0 % |
| its flush | 0.001 | 0.005 | 1.15 | 0.3 % | 0 % |
| gap 0.5, flush 0.3, radius 1 | −0.027 | 0.063 | 1.77 | 0 % | 0 % |
| its flush | 0.000 | 0.005 | 1.15 | 0 % | 0 % |
| gap 1, flush 1, radius 1 | −0.023 | 0.063 | 1.76 | 0 % | 0 % |
| its flush | 0.000 | 0.005 | 1.16 | 0 % | 0 % |
| gap 3, flush 0.3, radius 1.5 | −0.013 | 0.052 | 1.63 | 0 % | 0 % |
| its flush | 0.000 | 0.007 | 1.21 | 0 % | 0 % |
| gap 5, flush 0.3, radius 2 | −0.010 | 0.044 | 1.62 | 0 % | 0 % |
| its flush | 0.000 | 0.010 | 1.12 | 0 % | 0 % |

The circle through a short round edge is badly determined, and its gap comes out up to 0.03 mm too
small. The stated value is up to 1.8 times too large, since the stripe scatters less on a flank. A
circle that takes its own scatter has none to state in 6 to 41 % of the trials. A radius of 0.5 mm
has fewer than the 10 samples that a piece needs, and is nearly always refused. With speckle of 0.3 the spread at
a radius of 1 mm is 0.26 mm.

## Bends and ribbons

Angles in radians, lengths in mm, sections in mm².

| Case | Bias | Spread | Stated / observed | Above 3 σ |
|---|---:|---:|---:|---:|
| 90 deg, radius 2: angle | 0.0000 | 0.0009 | 1.16 | 0.3 % |
| height of the corner | 0.000 | 0.004 | 1.18 | 0 % |
| place of the corner along the profile | 0.000 | 0.004 | 1.25 | 0 % |
| radius | 0.002 | 0.029 | 0.97 | 0.3 % |
| 120 deg, radius 1: angle | −0.0001 | 0.0010 | 1.17 | 0 % |
| height of the corner | 0.000 | 0.003 | 1.18 | 0 % |
| place of the corner along the profile | 0.000 | 0.006 | 1.14 | 0.3 % |
| radius | 0.006 | 0.106 | 1.32 | 0.3 % |
| 120 deg, radius 3: angle | −0.0001 | 0.0013 | 1.18 | 0 % |
| height of the corner | 0.000 | 0.004 | 1.17 | 0 % |
| place of the corner along the profile | 0.001 | 0.007 | 1.22 | 0 % |
| radius | 0.002 | 0.065 | 1.18 | 1 % |
| 150 deg, radius 3: angle | 0.0000 | 0.0013 | 1.17 | 0 % |
| height of the corner | 0.000 | 0.004 | 1.21 | 0 % |
| place of the corner along the profile | 0.001 | 0.014 | 1.12 | 0 % |
| radius | 0.075 | 0.409 | 1.26 | 0.7 % |
| 4 mm wide, 0.3 mm high: section | 0.002 | 0.013 | 1.04 | 0.3 % |
| crown | 0.003 | 0.006 | 1.12 | 0.7 % |
| 6 mm wide, 1 mm high: section | −0.001 | 0.017 | 1.00 | 0.3 % |
| crown | 0.001 | 0.006 | 1.05 | 1 % |
| 8 mm wide, 2.5 mm high: section | 0.001 | 0.021 | 0.98 | 1.7 % |
| crown | 0.002 | 0.006 | 1.19 | 0.3 % |

A radius needs a long arc: at 150° and 3 mm the arc spans 30°, and the radius scatters by 0.4 mm.

## What has no crown

`Profile::extremum` smooths the profile by a parabola, which gives a number for any shape. *No test*
is what it gives; *refused* is what the test of the shape and of the fall on both sides leaves out.
*No test* was measured with the extractor of 0.5.0.
Lengths in mm, a width of 1 mm, and 2 for the widest ribbon. The range reaches 0.5 mm past the shape.

| Shape | Error, no test | Above 3 σ | Refused | Error | Above 3 σ |
|---|---:|---:|---:|---:|---:|
| ribbon of 6 by 1 mm | 0.003 ± 0.007 | 0.7 % | 0 % | 0.003 ± 0.007 | 0.3 % |
| the same, no samples over 0.2 mm | 0.007 ± 0.036 | 3 % | 11 % | 0.002 ± 0.008 | 0.3 % |
| the same, no samples over 0.6 mm | 0.081 ± 0.276 | 9.3 % | 99 % | 0.003 ± 0.027 | 0 % |
| the same, no samples over 1.6 mm | 0.053 ± 0.428 | 86 % | 100 % | | |
| the same, no samples over 4 mm | −0.362 ± 0.231 | 96 % | 100 % | | |
| flat rib, 4 by 1 mm | 0.100 ± 0.007 | 12 % | 100 % | | |
| flat rib, 2 by 0.3 mm | 0.034 ± 0.006 | 5.3 % | 100 % | | |
| flat rib, 4 by 0.1 mm | 0.017 ± 0.006 | 12 % | 88 % | 0.020 ± 0.006 | 3 % |
| ridge, flanks of 45° | −0.101 ± 0.007 | 100 % | 100 % | | |
| ridge, flanks of 17° | −0.030 ± 0.008 | 69 % | 58 % | −0.032 ± 0.007 | 29 % |
| shallow ribbon, 3 by 0.15 mm | 0.005 ± 0.007 | 0.3 % | 1 % | 0.005 ± 0.007 | 0.3 % |
| shallow ribbon, 10 by 0.3 mm | 0.004 ± 0.005 | 0.3 % | 0 % | 0.004 ± 0.005 | 0 % |
| ramp of 0.02 | −0.007 ± 0.007 | 13 % | 100 % | | |

A hole up to a quarter of the width is allowed. A flat top reads high because the parabola
overshoots at its edges, and a ridge reads low because it is cut. **A shape that leaves the parabola
by only a few times the scatter of 0.01 mm cannot be told from a round one**: one of 8 low ribs and
4 of 10 flat ridges pass. That is with a width of 1 mm. At 2 mm, 68% of ribs 0.1 mm high passed in a separate check,
0.012 mm too high. The limits were chosen on other scans than these.

## Height maps

50 images, 0.2 mm apart, in cells of 0.1 × 0.2 mm, with a plate that is tilted by about 1°; 400 maps
for each dome. The volume is that of a dome 4 mm wide, 9.425 mm³ at a height of 1.5 mm, and the
allowance counts over its area.

| Dome | Volume: bias | Spread | Stated / observed | the same, noise of the plate | Above 3 σ | With the allowance | Plate under the dome: spread | Stated / observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no dome | 0.000 | 0.013 | 0.88 | 0.87 | 1 % | 0 % | 0.0003 | 0.91 |
| 0.5 mm high | −0.004 | 0.011 | 1.09 | 1.04 | 0 % | 0 % | 0.0003 | 0.91 |
| 1.5 mm high | −0.014 | 0.013 | 1.16 | 0.85 | 1 % | 0 % | 0.0003 | 0.91 |
| 1.5 mm, speckle 0.3 | −0.016 | 0.041 | 1.00 | 0.94 | 0.5 % | 0 % | 0.0009 | 1.07 |
| 1.5 mm, a ripple of 0.02 mm, 4 mm long | −0.013 | 0.040 | 4.28 | 4.25 | 0 % | 0 % | 0.0021 | 2.00 |
| 1.5 mm, jolts of 0.02 mm along the feed and 0.005 mm up | −0.013 | 0.044 | 1.92 | 1.16 | 0 % | 0 % | 0.0008 | 1.56 |

The cells on a flank scatter more than those of the plate, since the stripe is wider there. So the
noise is taken under the mask, with the shape taken out by the third differences of neighbouring
cells. The column beside it has the value with the noise of the plate, which is too small for a high
dome. It was measured with the extractor of 0.5.0. **The spread of 100 maps is uncertain by 7 %**: the four blocks of 100 gave a ratio of 1.06,
1.14, 1.22 and 1.24 for the dome of 1.5 mm. That dome also reads 0.014 mm³ too small, 0.14 %, which
no `sigma` states. The step from the plate to a pad of 0.1 and 0.8 mm has a bias of −0.0001 mm, a
spread of 0.0009 mm and a ratio of 1.0.

**A cell of one sample leaves holes.** With cells as wide as a sample, 2 % of the cells of the dome
stayed empty by chance, and the volume was 0.15 mm³ too small, 10 σ. `missing_area` said so. With
two samples to a cell none was empty at a speckle of 0.1. At 0.3 less than 0.1 mm² of the 16.6 mm² under
the mask is missing in each of the 400 maps.

**Flatness reads the noise.** The mean zone on a plate that is flat:

| Scan | Scatter of a cell | All cells | 99.9 % | 99 % | True |
|---|---:|---:|---:|---:|---:|
| speckle 0.1 | 0.012 | 0.099 | 0.085 | 0.065 | 0 |
| speckle 0.3 | 0.040 | 0.394 | 0.336 | 0.241 | 0 |
| a ripple of 0.02 mm | 0.019 | 0.124 | 0.110 | 0.088 | 0.04 |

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
such as one with a ripple, states too little. A single value that is far too large comes from a sum
of correlations that followed the noise. A height map reads the correlation from up to 128 rows and
columns.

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
