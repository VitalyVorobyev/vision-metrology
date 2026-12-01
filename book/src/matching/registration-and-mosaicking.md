# Registration, Calibration & Mosaicking

Beyond single-frame edge and shape analysis, `vision-metrology` provides cross-frame alignment (`corr`),
camera/plane calibration bridges (`metric`), and multi-view composition patterns built directly over
those primitives.

## Cross-Correlation & Frame Displacement (`corr`)

- **`CorrTemplate` / `corr::find` / `corr::find_topk`:** pyramidal zero-mean normalized cross-correlation
  (ZNCC) and SSD template matching with optional rotation search (`corrmatch` backend). Best suited for
  textured surfaces lacking crisp geometric contours.
- **`corr::displacement`:** fast window displacement between two frames via parabolic peak interpolation
  or Lucas–Kanade optical-flow refinement (`~0.02 px` accuracy).

## Masked Translation Registration (`TranslationEstimator`)

Industrial conveyor, scanner, and robot-step scenes frequently contain masked foreground parts or
keep-out regions alongside textured background reference targets. `corr::TranslationEstimator` isolates
the rigid background shift cleanly:

- **Explicit two-frame validity masks (`prev_mask`, `curr_mask`):** excludes foreground masks, border-out
  warps, and non-finite pixels symmetrically.
- **Regional consistency & status lattice (`TranslationStatus`):** instead of returning a blind numeric
  shift on bad frames, `estimate(...)` validates support count, directional gradient conditioning
  (`LowTexture`), correlation peak margin (`Ambiguous`), convergence within bounds (`SearchBoundary`,
  `RefinementFailed`), and agreement across sub-regions (`ModelMismatch` rejects measurable frame
  rotation rather than misreporting it as a translation!). Valid frames return `TranslationStatus::Accepted`
  with shift, RMS residual, and local $2 \times 2$ covariance.

If `previous` and `current` are cropped at different origins $(o_x, o_y)$, full-image content motion is:

$$\Delta \mathbf{p}_{\text{full}} = \text{result.shift} + \mathbf{o}_{\text{current}} - \mathbf{o}_{\text{previous}}$$

<figure>
  <img src="../assets/showcase-registration.png" alt="Masked subpixel translation registration under photometric gain shift, read noise, and foreground exclusion" width="680" />
  <figcaption>`TranslationEstimator` recovering a subpixel `(3.35, -1.90)` px shift (0.11 px error, ZNCC 0.99) between real HPatches tabletop crops despite gain/offset shift, read noise, and an explicitly masked-out foreground occluder (hatched red).</figcaption>
</figure>

## Camera Calibration, Undistortion & Plane Rectification (`metric`)

`vision_metrology::metric` bridges pixel measurements and millimeter plane coordinates without
introducing nonlinear solver bloat:

- **`CameraModel` = `PinholeIntrinsics` (`fx, fy, cx, cy, skew`) + `BrownConrady5` (`k1, k2, k3, p1, p2`):**
  exact forward distortion `distort_pixel` and iterative fixed-point undistortion `undistort_pixel`.
- **Single-call undistortion map (`undistort_map`):** precomputes a `warp::Map` for zero-trigonometry
  per-frame rectification.
- **Plane projection & homography (`pixel_to_plane`, `plane_to_pixel`, `homography_plane_to_image`, `plane_grid_map`):**
  connects a `Pose3` plane (e.g. calibrated table plane) directly to a fixed metric millimeter grid,
  generating a rectified top-down `warp::Map`.

## Multi-Camera Bird's-Eye Mosaicking

Because inspection rigs vary in camera count and blending policy, mosaicking composes directly from
`metric::plane_grid_map`, `warp::Map::apply_with_mask`, and `metric::rig::RigPoseEstimator` rather
than hardcoding one compositor inside the library:

<figure>
  <img src="../assets/birdseye-mosaic.png" alt="Bird's-eye rectified mosaic composed from two calibrated cameras" width="560" />
  <figcaption>Real two-camera calibrated target rectified onto a shared millimeter plane via `plane_grid_map` and stitched without seams (`examples/birdseye_mosaic.rs`).</figcaption>
</figure>

1. Refine inter-camera tilt/plane pose or stepped stage trajectory with `RigPoseEstimator` (`estimate`
   & trajectory `smooth` run in `~1–2.4 ms` for 1,000 steps).
2. Rectify each camera through `plane_grid_map` onto one common millimeter grid using `apply_with_mask`.
3. Select per-pixel source camera from validity masks (e.g., choosing the camera whose reprojection lies
   closest to its own principal point for minimum lens distortion across seams).
