# Real lengths and heights

Whether millimetres come out right on real images, from edges on a flat target and from a laser
stripe. The tools are in [`tools/physical`](../../tools/physical/README.md).

**This is not a certified size.** The scale of each camera and the truth come from the same printed
target. An error of the whole print is invisible here, except where a mechanical stage or a robot
moved by a stated distance, and no record says how accurate those were.

## The rule

Written and committed before the first score. What had been looked at: a few images, how many
points of the targets the outside detectors read, and the width of the stripe at poses 2 and 14.

### Table set

54 images of 2048 × 1536 px, 27 poses seen by two cameras at once, of a checkerboard with coded
white squares. The names give tilts of 0, ±9 and ±14° about two axes, and, untilted, heights of −5, 0
and +5 mm.

- **Pitch.** 1.35 mm, by the description that the owner keeps with a copy of the set. The example
  `birdseye_mosaic` says 0.87 mm in a comment. The only independent check in the data is the 10 mm between
  the two heights, and it is reported as the pitch that it implies.
- **Calibration.** Number the five values of each tilt from 0 to 4. The 12 poses with an odd sum calibrate, for both
  cameras. The other 13, with the four corners of the range, and the two heights are **held out**. The
  calibration that came with the set is not used, since nothing says which images made it.
- OpenCV finds the corners and solves for both cameras and the pose between them. Among three models
  (focal length and `k1`; with the principal point; with `k2`, `p1` and `p2` too) the one with the smallest
  reprojection error in a 4-fold cross-validation over the 12 poses is taken.
- **The plane of a held-out pose** is fitted to its corners, triangulated from both cameras. The pitch is
  not used there, so the scale comes from the other poses.
- **Lengths.** Every white square whose four corners are found and lie 20 px or more inside the image, in
  each camera. Seven calipers of the library on the middle 60 % of each side; their points go through
  `pixel_to_plane`, `fit_line` and `gap`. Two directions, reported apart and together:
  - *size*: the two sides of one white square, against 1.35 mm. Blooming makes it too large;
  - *pitch*: the same side of the next white square but one, over 2, against 1.35 mm. Blooming cancels.
- **Settings** (radius of the robust loss, reach of a caliper) are chosen on the 12 calibration poses. So is
  the tolerance of the test in CI: three standard deviations of one pitch over two squares there, rounded up to
  0.005 mm.
- **Left out**: a side with fewer than 75 % of its calipers used or a fit without a covariance, and what `gap`
  refuses. They are counted. Values off by more than 0.05 mm stay in and are counted.
- **Reported**: mean error with a 95 % interval from resampling the poses, spread, the same by place in the image, tilt of
  the plane to the camera and width of the edges. The stated σ over the spread, and over the spread within
  one square seen in many images, which leaves out the errors of the print.
- **Heights.** The centre of a white square is the crossing of its diagonals, from the four fitted sides. Both
  cameras' centres are triangulated with `pixel_to_ray`. `fit_plane` and `plane_step` give the height between two
  poses, and the mean motion of the squares seen in both gives its length and direction. The truth is 5 and
  10 mm. The interval comes from resampling the calibration poses.
- **Mosaic.** For each held-out pose, `plane_grid_map` draws both cameras on one grid of 0.0125 mm per pixel. Left of
  the middle of the overlap comes from one camera and right of it from the other. On the mosaic, the pitch is
  measured as above, for pairs of edges on both sides of the seam and for pairs on one side. The step at the
  seam is the distance between the upper sides of two squares of one row. The plane was fitted to
  corners of both cameras, so an error common to them along the line between the cameras becomes height, not a
  step. A plane moved by 0.1 mm says how much a wrong height would show.

### Laser set

22 poses of a head with six cameras and a laser, on a robot, over a resting plate. For each pose there is one image
with the light on and one with the laser.

- **Target.** The plate holds coded rings in a hexagonal lattice with a pitch of 8 mm. It is not the board
  of 22 × 22 cells of 5.2 mm that the set's own configuration names. The robot's 20 mm steps are the independent
  check.
- **Each camera and pose** is one trial. The pose is left out of everything that is fitted: the intrinsics (OpenCV,
  from the rings that `ringgrid` finds) and the light sheet (a robust plane through the stripe points of the other poses,
  lifted onto their target planes).
- **Truth**: the target plane of the left-out pose, from its own rings and the intrinsics of the others.
- **Measured**: `LaserExtractor` over the columns with `min_lead` 3 and otherwise its defaults, then
  `laser_line_to_profile`. The error of a point is its distance from the truth, positive towards the camera.
- **Lens model.** The sensors are tilted (Scheimpflug), and `CameraModel` has no such term. The main result uses
  the model that the library has, with `p1` and `p2` free. Beside it is the same with the tilt, worked out outside
  the library.
- **Left out**: trials with fewer than 12 rings in the left-out pose, and columns where the sheet meets the target plane
  off the plate or outside the image. Poses 2 and 14 were looked at, so they calibrate but are not scored. Nothing is left out for its error.
- **Reported** per camera: mean error over the trials and its spread, the scatter within a profile, outliers (over
  0.3 mm), and coverage, the share of the columns with a point. The library states a σ for a straight piece of a
  `Profile`: it is compared with the error of the piece's middle.
- **Added after scoring poses 2 and 14, before the others.** The sheet meets the viewing rays at only 9°, so a pixel
  is 0.8 to 1.7 mm of height, and 0.3 mm is less than half a pixel. The errors are therefore also given in pixels, as the
  distance of the stripe from the row where the plate should show it, with the share over 3 px. The robust
  radius of the straight piece is 1.4 mm, five times the scatter on these two poses.
- **Heights against the robot.** Poses 0 to 5 differ by 20 mm along the axis of the tool and by no rotation. For
  neighbours, and for 0 and 5, both poses are left out, and the distance between their stripe points square to the
  plate is compared with the robot's step times the cosine between motion and normal. The same from the rings
  alone tells an error of the stripe from one of the cameras.

## Table set: lengths

15 held-out poses, 30 images. Settings were frozen on the 12 calibration poses, and the held-out ones were scored once.
The lens model with `k1`, `k2`, `p1` and `p2` won the cross-validation, with 0.46 and 0.42 px for the two cameras. A model with a
tilted sensor, which the library does not have, gives 0.46 and 0.42 px too. Errors are in **µm**; one pixel is 12.7 µm, and up to
twice that along the tilt.

| | n | Mean error | 95 % | Spread | Spread at one square | Worst | Over 50 µm |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pitch**, 1.35 mm | 10 229 | **+0.03** | −0.08 to +0.15 | 2.75 | 0.81 | 19 | 0 |
| Camera 1 / 2 | 5268 / 4961 | +0.21 / −0.15 | | 2.81 / 2.66 | 0.78 / 0.74 | 16 / 19 | 0 |
| Plane tilted 21–34 / 34–44 / 44–56° | | −0.02 / −0.08 / +0.23 | | 2.51 / 2.69 / 3.00 | 0.35 / 0.76 / 0.96 | 19 | 0 |
| Left / middle / right of the image | | +0.08 / +0.01 / 0.00 | | 2.57 / 2.15 / 3.37 | 0.79 / 0.80 / 0.82 | 19 | 0 |
| Top / middle / bottom | | −0.01 / −0.24 / +0.35 | | 2.87 / 2.08 / 3.15 | 0.80 / 0.50 / 0.99 | 19 | 0 |
| Edges of σ 0.79–0.95 / 0.95–1.26 / 1.26–2.77 px | | −0.22 / −0.13 / +0.45 | | 2.08 / 2.50 / 3.43 | 0.37 / 0.56 / 1.15 | 19 | 0 |
| **Size of a white square**, 1.35 mm | 6100 | **+7.20** | +6.44 to +7.96 | 6.39 | 3.73 | 68 | 3 |
| Camera 1 / 2 | 3132 / 2968 | +8.50 / +5.82 | | 6.45 / 6.04 | 3.36 / 3.12 | 68 / 65 | 2 / 1 |
| Edges of σ 0.79–0.97 / 0.97–1.32 / 1.32–2.98 px | | +5.71 / +6.83 / +9.06 | | 4.05 / 5.19 / 8.58 | 1.70 / 2.37 / 5.53 | 68 | 0 / 0 / 3 |

31 of 12 260 sides had no fit, and `gap` refused none.

- **The scale transfers.** A length between like edges is right to 0.01 % on average at poses that did not calibrate.
- **Most of the spread belongs to the print.** One and the same distance, seen at different poses by both cameras, repeats to
  0.8 µm, or 0.06 px. Different distances differ by 2.7 µm, and the
  two cameras, whose lenses were solved apart, find the same differences: their means for one distance correlate by 0.97.
- **White is 7 µm too wide**, 0.3 px for each edge. In the images 6 to 25 % of the pixels are saturated. How much of it is the print is
  unknown, but the two cameras differ by 2.7 µm on the same squares and blur adds 3 µm, so part of it is the image.
- **The worst sizes are blurred ones.** All 11 above 40 µm have edges with a σ over 2.1 px at 38° or more. The white border is then
  about 9 px wide, and its two edges merge. Nothing in the result says so: the largest stated σ among them is 3.3 µm.

**The stated σ is far too small here.** For a pitch it is 0.15 µm on average: 0.05 of the spread and 0.19 of the spread at one square.
With the [guide's allowance](../dimensions.md#what-the-standard-deviation-covers) of 0.04 px for each edge it becomes 0.50 of the latter: 1.06 for the
sharpest third of the edges and 0.38 for the most blurred one.

## Table set: heights and mosaic

| Between the heights | Height, mm | Interval over calibrations | Motion, mm | Off the normal | Squares |
|---|---:|---:|---:|---:|---:|
| −5 and 0 | 4.825 | 4.823 to 4.826 | 4.833 | 3.0° | 54 |
| 0 and +5 | 5.026 | 5.025 to 5.027 | 5.027 | 1.5° | 43 |
| −5 and +5 | 9.844 | 9.842 to 9.846 | 9.846 | 0.9° | 28 |

**The stage is not a gauge.** The two steps differ by 0.20 mm, and no scale makes both 5 mm. Each camera alone, from the
size of its image of the board, sees the same: 4.84 and 5.06 mm, and 4.79 and 4.98 mm. The tilts are off their names by up to 0.13° too.
So the steps show that the heights are right to 4 %, not to a few µm.

**The pitch** that they imply is 1.37 mm over the 10 mm, and 1.40 and 1.34 mm over each half. That supports 1.35 mm to 2 %, and
excludes 0.87 mm.

Mosaics of the two cameras, in µm. The interval is over the poses:

| | n | Mean | 95 % | Spread |
|---|---:|---:|---:|---:|
| Pitch, both edges on one side of the seam | 1036 | +0.17 | +0.11 to +0.23 | 2.80 |
| Pitch, **across the seam** | 57 | **−1.03** | −1.53 to −0.43 | 1.29 |
| Step between squares of one row, on one side | 1024 | 0.00 | −0.12 to +0.15 | 1.93 |
| Step **at the seam** | 57 | **+0.48** | −0.23 to +1.36 | 2.56 |
| Pitch across the seam, with the plane 0.1 mm too high | 51 | −29 | −31 to −27 | 4.0 |

A length across the seam is 2 µm short over 2.7 mm, 0.16 px. A plane at the wrong height costs much more: here 0.58 mm
of length for each millimetre, because the cameras look from 24° apart.

## Laser set

117 trials at 20 poses. Three more had fewer than 12 rings. The frozen configuration ran a second time only to print more detail. The unit is the **millimetre of the plate**, if its pitch is 8 mm:
[see below](#the-robot-does-not-confirm-the-scale).

| Camera | Trials | Median error of a profile: mean | Its spread | Mean error of a profile: mean | Worst | Scatter in a profile | The same, px | Over 3 px | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20 | −0.029 | 0.123 | −0.125 | 0.67 | 0.248 | 0.24 | 1.60 % | 94.0 % |
| 2 | 20 | +0.002 | 0.163 | −0.559 | 5.60 | 0.327 | 0.27 | 1.01 % | 93.8 % |
| 3 | 20 | +0.021 | 0.199 | +0.033 | 1.15 | 0.232 | 0.22 | 1.56 % | 94.5 % |
| 4 | 19 | +0.003 | 0.117 | −0.061 | 0.76 | 0.287 | 0.22 | 2.28 % | 95.3 % |
| 5 | 19 | +0.007 | 0.101 | −1.251 | 17.07 | 0.255 | 0.24 | 1.31 % | 92.9 % |
| 6 | 19 | +0.012 | 0.093 | +0.083 | 0.72 | 0.284 | 0.24 | 0.49 % | 93.7 % |
| **all** | 117 | **+0.003** | **0.139** | **−0.311** (−0.614 to −0.069) | 17.07 | 0.269 | 0.24 | 1.39 % | 94.0 % |

- **The stripe is good to a quarter of a pixel; the geometry makes that 0.1 to 0.4 mm.** The sheet meets the viewing rays at 9°. A pixel is
  0.5 mm of height at the 57 near trials and 1.5 mm at the 60 far ones. The scatter is 0.09 and 0.39 mm, 0.19 and 0.27 px.
  31 % of all points are over 0.3 mm off.
- **A few false points ruin a mean.** 994 of the points are over 3 px off, and 892 of them lie where the laser does not reach the
  plate, at the dark ends of the stripe. `min_lead` 3 does not keep these columns empty, as the
  [guide says for clipped black](../laser.md#what-it-gets-wrong). They can lie anywhere in the image: one is 264 mm off. Take the median
  or a robust fit, or limit the scan to the lit columns.
- **Where the plate is lit the stripe is found**: 60 793 of 60 901 columns, and 102 of those points are over 3 px off.
- **The worst medians** are 0.33 mm near and 0.64 mm far, 0.8 and 0.4 px. Three of the four worst near ones are at tilts over 30°.
  The truth itself comes from blurred rings, so which part is the stripe's is not known.
- **The missing tilt term costs nothing.** With the sensor's tilt in place of `p1` and `p2` the spread of the medians is 0.155 mm,
  and the rings fit equally well, to 0.26 px.

**Straight pieces.** `Profile::line` gave a fit in 83 trials. The other 34 were refused for a hole in the stripe, by the default `max_hole`.
The middle of the piece is +0.026 mm off on average with a spread of 0.163 mm. The stated σ is 0.117 mm, **0.72 of the spread**, and 20 % of
the errors are over 3 stated σ. Errors of the camera and the sheet are not in the σ.

### The robot does not confirm the scale

Poses 0 to 5 are 20 mm apart in the robot's file. The rings and the stripe both say 33.3, 35.7, 34.7, 35.1 and 37.1 mm, and 175.9 mm for the whole. All
six cameras agree on each step to 0.14 mm (one σ), though each was calibrated alone. The rotations agree with the file to 0.7°.

No pitch explains it, since the steps are not even equal. The file does not describe these motions, for a reason that the data does not tell. So:
- **there is no known height in this set**, and nothing confirms the 8 mm;
- what remains is a comparison of the stripe with the rings: the distance between two plates by the stripe differs from that by the rings
  by 0.07 mm RMS over 36 pairs, and by 0.2 mm at worst, over 33 to 176 mm.

## In CI

`a_printed_length_passes_and_a_wrong_nominal_fails` in
[`tests/real_images.rs`](../../crates/vision-metrology/tests/real_images.rs) runs the whole chain on two held-out crops of the table
set: it finds a taught square, measures it and the next but one along both axes, converts to millimetres and decides. The four lengths are 2.6973 to 2.7012 mm.
With a tolerance of ±0.02 mm, 2.70 mm passes, and a nominal wrong by 0.04 mm fails. So does the plane of the other image, 10 mm off.
The tolerance is three standard deviations on the calibration poses, 0.0164 mm, rounded up. Camera and planes are OpenCV's.

## What this does not show

- **A certified size.** Scale and truth are one print. The calibration removes a scale error of the print from every number above.
- **The accuracy of a height.** The stage and the robot were worse than the measurement, or did something else than their files say.
- **Other surfaces.** Both targets are flat and printed. A machined, rounded or shiny edge has [larger errors](repeatability.md).
- **A part above the plane.** Every length lies in the plane that was measured from the same board.

## Reproduce

The two sets belong to the maintainer and are not distributed.

```bash
pip install -r tools/physical/requirements.txt      # and the bindings, from crates/vm-python
python tools/physical/table.py TABLE --cache CACHE --split test
python tools/physical/laser.py LASER --cache CACHE --split test
```
