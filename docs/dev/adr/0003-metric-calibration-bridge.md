# ADR-0003: `metric`, the calibration bridge from pixels to millimetres

- Status: Accepted
- Date: 2027-01-01

## Context

Measurements have to be reported in millimetres on a physical plane, through a camera
calibration. Calibration itself (estimating intrinsics, distortion and extrinsics) lives in
`calibration-rs`. That crate is structurally pinned to nalgebra 0.34 through its solver
chain, and its nalgebra types cross its public API. Its MSRV is also above this workspace's.

A wrong convention here (units, pose direction, plane basis) produces plausible-looking
numbers with the right shape and wrong values, not a crash.

## Decision

- **Offline/runtime split.** `calibration-rs` stays the offline calibration system. `metric`
  mirrors only the parameter types (`CameraModel`, `Pose3`, `Plane3`, `PlaneGrid`) on
  the workspace's nalgebra and loads calibration-rs JSON exports. A golden-file test pins the import.
- **Millimetres throughout.** Every 3-D and plane quantity is in mm, and pixel quantities
  stay in pixels. Importers convert at the boundary. A format that documents no unit is
  interpreted at its importer, with the reasoning written next to the code.
- **`Pose3` is camera-from-reference (`T_C_R`)**, matching calibration-rs: `pose * p_ref` is
  `p_ref` in the camera frame.
- **One value says where a pixel lies: `ImageToPlane`.** It is a calibration (camera, pose and
  plane) or a number of millimetres per pixel, and its `map` is the only public way from a pixel
  to the plane. The fits on the plane and `Curve::to_plane` take it. A user with a telecentric
  lens or a gauge in a square view has no camera to describe, and an invented one hides what was assumed.
  The scale has the image's axes and origin, and one value for both axes: anything more is a
  calibration. A fit on the plane keeps the `LowCoverage` of the fit in pixels either way. With a scale
  it is the same problem in another unit, so it keeps any status that is not `Converged`. With a
  calibration, a circle under a tilt is an ellipse in the image: the fit in pixels only chooses the
  points, often without converging, and the fit on the plane decides about convergence.
- **Two plane-to-image paths, deliberately different.**
  - `ImageToPlane::calibrated` is exact (undistort, back-project, intersect with the plane) for any
    `Plane3`. Use it for point-wise measurement.
  - `plane_grid_map` / `undistort_map` are the whole-image runtime path: a homography
    composed with forward distortion per destination pixel, built as a `warp::Map`.
  - A homography cannot carry Brown–Conrady distortion, and its linearity needs `z = 0`. The
    whole-image path is therefore restricted to a `PlaneGrid` on the reference frame's own
    `xy` plane, and both entry points say so.
- **The lens model ends at its first fold.** Outside it a Brown–Conrady polynomial maps far
  directions back into the image, which gives plausible pixels for points no camera sees.
  The limit is computed from the coefficients, once per camera for a map, and one type
  (`metric::distortion::Lens`) decides it for the forward model, the inverse and the maps. It
  is a disc on which the distortion is provably one-to-one, so the inverse has one answer or
  none. A miss is a NaN from the two raw conversions and `None`, an empty map cell or a typed
  rejection from their callers.
- **The in-plane basis of `ImageToPlane::calibrated` is deterministic.** The origin is the plane's
  closest point to the reference origin. The axes come from projecting the reference `x`
  axis onto the plane (or `y` when `x` is nearly parallel to the normal), completed
  right-handed. At `n = (0, 0, 1)` it reduces to `PlaneGrid`'s own axes.
- **A laser sheet lives in the camera frame.** `LaserPlane` is calibrated against the camera
  that sees the stripe, so lifting a stripe (`laser_line_to_profile`) needs no pose; a
  `Pose3` only re-expresses the points. Construction normalises the normal and points it at
  the camera (`d > 0`), so the exported sign cannot change a result. Each lifted point
  carries an analytic mm-per-pixel conditioning figure, not a covariance: the extractor
  reports none.
- **Planar 3-D is handled by rectifying first**, then matching in the rectified view.
  `tests/metric_rectify.rs` checks it on a synthetic tilt sweep of 0–40°: the model is found
  at every tilt, at the same position to a small fraction of a pixel.

## Alternatives

- **A direct `calibration-rs` dependency.** Blocked on its nalgebra version. It will replace
  the mirror when upstream moves.
- **Metres, the wire format's unit.** Rejected because every downstream tolerance in this
  domain is stated in millimetres.
- **One homography path for everything.** Rejected because it cannot represent lens
  distortion, and it is singular for planes through the camera centre.
- **Homography refinement of the matched pose** (Hofhauser–Steger). Rectify-first leaves
  little for it to gain on planar targets. It is kept for non-planar cases.

## Consequences

- The mirrored types must track calibration-rs's export schema until the direct dependency
  lands.
- A bird's-eye view of a tilted or offset plane has no shortcut. The caller re-expresses the
  plane in a frame where it is `z = 0`.
