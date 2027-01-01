# ADR-0012: Mosaics pick one camera per pixel and never blend

- Status: Accepted
- Date: 2026-12-26

## Context

A bird's-eye composite of several calibrated cameras is `metric::plane_grid_map` per camera and a rule
that chooses between them. The composite exists to be measured on. Both transports of the lab, an example and a
test need the same rule, and [ADR-0015](0015-the-lab.md) allows no transport an algorithm of its own.

## Decision

- **One function in `metric`**, `mosaic`, returns the composite, the source of every pixel and the view of every
  camera with its mask. Its distances come from the coordinates that the map sampled, so the choice and the
  picture cannot disagree.
- **Nearest-camera-centre priority.** Among the cameras whose mask covers a destination
  pixel, the composite takes the one that reads it closest to its own principal point. Ties go to the lower
  camera index. This is deterministic and favours each camera where its optics are best.
- **No blending.** `source` (camera index, 255 where nothing covers the pixel) is first-class output, so
  every pixel traces to exactly one calibration. Feathering is display: the lab makes it from the views.
- **The plane is `z = 0`.** Another plane is `pose * Plane3::reference_from_plane()`, in the axes of
  `ImageToPlane::calibrated`, and not an argument of every function.
- **The grid is separate.** `PlaneGrid::covering` fits it to the lens as well as to the image border. It sets
  no limit on the height: what is too large depends on the caller.

## Alternatives

- **Averaging or feathering by default.** At a seam, an averaged pixel cannot be attributed to
  one camera's distortion model and extrinsics, exactly where independently calibrated views
  disagree most.
- **No library function, because the rule is short.** Each user then writes the frame, the grid and the
  mask handling again, and the copies drift.
- **An object that keeps the maps between frames.** No caller composites a stream yet.

## Consequences

- Seams show exposure differences between cameras. Gain compensation is in the backlog.
- The composite is only as good as the plane it is built on. A calibration whose reference
  plane is not the target needs the plane estimated first, as `examples/birdseye_mosaic.rs` does.
- Every call builds the maps anew and keeps one view per camera in memory.
