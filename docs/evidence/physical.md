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
