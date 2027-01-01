# Registration, Calibration & Mosaicking

Beyond single-frame edge and shape analysis, `vision-metrology` provides cross-frame alignment (`corr`),
camera/plane calibration bridges (`metric`), and multi-view composition patterns built directly over
those primitives.

## Cross-Correlation & Frame Displacement (`corr`)

- **`CorrTemplate` / `corr::find` / `corr::find_topk`:** pyramidal zero-mean normalized cross-correlation
  (ZNCC) and SSD template matching with optional rotation search (`corrmatch` backend), for `u8`, `u16` and
  `f32` images. Best suited for textured surfaces lacking crisp geometric contours. It has no scale search.
  `find` returns `None`, and `find_topk` an empty list, when no place reaches `min_score`. The
  position and the angle are refined to a fraction of a pixel. Texture in one direction only, such
  as a straight edge, fixes the position across it and not along it. `CorrMatch::fixed` is then
  `false`, and `covariance` says in which direction.
- **`corr::displacement`:** the shift of one window between two frames of `u8`, `u16` or
  `f32`. An integer correlation search
  finds the best pixel, a quadratic surface through the scores around it gives the peak, and
  Lucas–Kanade iterations refine that by default.
  Use the shift only when `status` is `DisplacementStatus::Accepted`. `NotFixed` means that the window
  does not fix the shift in both directions. Both checks can miss an edge that no lens blurred, or that is
  drawn without noise.

## Masked Translation Registration (`TranslationEstimator`)

On a conveyor, a scanner or a stepping robot, only part of the frame shows the surface whose motion you
want. `corr::TranslationEstimator` measures the shift of that part between two frames:

- **Two masks, one per frame.** `estimate(&previous, &current, previous_mask, current_mask, prediction, &cfg)`
  uses a pixel only where its mask is non-zero; `None` means the whole frame. Mask out moving parts, the
  fill of a warp and any non-finite `f32` pixel: a non-finite pixel that is not masked is an error.
- **An optional prediction** of the shift, in pixels, moves the centre of the search.
- **A status, not only a number.** Read the shift only when `status` is `TranslationStatus::Accepted`:

| Status | Meaning |
| --- | --- |
| `Accepted` | The shift passed every check |
| `InsufficientSupport` | Too few pixels are valid in both frames |
| `LowTexture` | The image does not fix the shift in both directions |
| `LowScore` | The best match is below `min_score` |
| `Ambiguous` | Another shift matches nearly as well |
| `SearchBoundary` | The best match lies at the edge of the search range |
| `RefinementFailed` | The subpixel step did not converge |
| `ModelMismatch` | Parts of the frame moved differently, as they do when the frame rotates |

The `ModelMismatch` check compares the quadrants of the frame. Set `region_check: None` to switch it off.
The estimate also carries the RMS residual and the $2 \times 2$ covariance of the shift.

If `previous` and `current` are cropped at different origins $(o_x, o_y)$, full-image content motion is:

$$\Delta \mathbf{p}_{\text{full}} = \text{result.shift} + \mathbf{o}_{\text{current}} - \mathbf{o}_{\text{previous}}$$

<figure>
  <img src="../assets/showcase-registration.png" alt="Two frames and their difference before and after registration" width="640" />
  <figcaption>A photo (top left) and a copy with a simulated shift, gain change, noise and occluder (top right). Below, what differs after the photometric fit, brightened five times: before the shift is applied, and after. The hatched area is masked out. The simulated shift is recovered to 0.02 px.</figcaption>
</figure>

## Camera Calibration, Undistortion & Plane Rectification (`metric`)

`vision_metrology::metric` bridges pixel measurements and millimeter plane coordinates without
running a nonlinear solver:

- **`CameraModel` = `PinholeIntrinsics` (`fx, fy, cx, cy, skew`) + `BrownConrady5` (`k1, k2, k3, p1, p2`):**
  forward distortion `distort_pixel` and its inverse `undistort_pixel`. Both stop where the
  distortion folds back over the image, and return NaN beyond.
- **Single-call undistortion map (`undistort_map`):** precomputes a `warp::Map` for zero-trigonometry
  per-frame rectification.
- **Plane projection & homography (`pixel_to_plane`, `plane_to_pixel`, `homography_plane_to_image`, `plane_grid_map`):**
  connect the image to a plane in millimetres. The `Pose3` maps the plane's frame to the camera, and
  the plane is $z = 0$ of that frame. `plane_grid_map` builds the top-down `warp::Map` for a
  `PlaneGrid`.

## Multi-Camera Bird's-Eye Mosaicking

`metric::mosaic` draws the views of several calibrated cameras on one grid of the plane, and
`PlaneGrid::covering` finds the grid that holds them. Each pixel comes from the camera that reads it closest
to its own principal point. Nothing is blended:

<figure>
  <img src="../assets/birdseye-mosaic.png" alt="Bird's-eye rectified mosaic composed from two calibrated cameras" width="560" />
  <figcaption>Illustration: a calibration target seen by two cameras, rectified onto a shared millimeter plane and composed by `mosaic`, without blending.</figcaption>
</figure>

1. Refine a stepped rig's trajectory with `RigPoseEstimator`, which is
   [experimental](https://docs.rs/vision-metrology/latest/vision_metrology/#experimental): `estimate` it from the measured shifts, then
   `smooth` it.
2. Draw the frames on one grid with `mosaic`. For a plane other than $z = 0$, multiply each pose by
   `Plane3::reference_from_plane`.
3. Check the plane with `corr::masked_zncc` of two views where they overlap. It is near 1 when both show the
   same thing at the same place.
