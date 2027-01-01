# vision-metrology

Algorithms for industrial machine-vision metrology:
- shape-based object detection;
- calipers and robust primitive fitting;
- the pixel → millimetre calibration bridge;
- surface inspection against a reference learned from good parts;
- image warping, cross-correlation and masked displacement ([registration guide](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/registration.md));
- contour topology, laser stripe extraction, segmentation and line segments;
- planar curve geometry: arc length, tangent frames, curvature, nearest points, offsets.

Pure Rust: no OpenCV, no FFI.

The crate re-exports [`vm-primitives`](https://github.com/VitalyVorobyev/vision-metrology/tree/main/crates/vm-primitives),
so it is the only dependency you need.

```toml
[dependencies]
vision-metrology = "0.5"
```

## Modules

| Module | Content |
|---|---|
| `contour` | `ContourGraph`: junction-aware topology (T/Y junctions, loops) built from edgels, with per-edge tangent, curvature, arc-length parameterization, `chains` that join the edges of one boundary through junctions and small gaps, `to_curve` (with `curve`), Gaussian polyline smoothing, RDP simplification, and line/arc primitive segmentation (`segment_polyline`, `segment_contour_edge`) |
| `corr` | Cross-correlation matching over `corrmatch` (`CorrTemplate`, `find`, `find_topk`), inter-frame `displacement`, `masked_zncc` of two images as they lie, and reusable two-mask `TranslationEstimator` with photometry and motion diagnostics |
| `curve` | `Curve`: an open or closed polyline in pixels or millimetres, with cumulative arc length, uniform resampling, per-vertex tangent / normal / signed curvature over a stated window (`frames`), the point and frame at an arc length (`at`), the nearest point with its distance, side and an ambiguity flag (`nearest`), signed area and reversal, and signed offsets with round or miter joins whose folds and self-intersections are reported, not repaired (`offset`, [experimental](#experimental)); with `metric`, `to_plane` maps a pixel curve onto a plane in millimetres |
| `fit` | `fit_line` / `fit_circle` / `fit_ellipse`: algebraic start then geometric refinement, optional `RobustLoss` (Huber/Tukey) and `RansacConfig`; every `Fit<M>` reports `rms` / `max_dev` / `n_used` and states its covariance. `fit_plane`: a height over x and y. `fit_rect` / `fit_slot`: one shape through the points of its sides, with each side alone beside it. `fit_rigid` / `fit_similarity`: the transform `dst ≈ T · src` from supplied point pairs, with optional weights, the same robust options and a parameter covariance |
| `laser` | `LaserExtractor`: laser stripe centrelines from opposite-polarity 1-D edge pairs, scanning rows or columns, chosen as one path over all scan lines, which may be absent |
| `lsd` | `LsdDetector`: line-segment detection with NFA validation |
| `matching` | `ShapeModel` + `ShapeMatcher`: gradient-orientation similarity, coarse-to-fine search over translation / rotation / uniform scale, subpixel pose refinement, masked teaching, and canonical-pose crops (`matching::crop`) |
| `measure` | `Caliper` (rect / arc / radial / strip placements; gradient-peak, midpoint or half-contrast edge location; profiles interpolated bilinearly or sampled from a continuous derivative of Gaussian) and `MetrologyModel`: measure a located part and fit the result, with a typed `RejectReason` when a caliper finds nothing, `diagnostics::explain` to trace one measurement, `diagnostics::explain_model` to trace a whole model in one pass, and `diagnostics::layout` for caliper placement; `RibbonTracker`: a ribbon or stripe tracked along a prior curve and measured station by station, with `diagnostics::explain_ribbon` to trace every station of a run, and optionally each open end measured as a rim (`RibbonCapper` on its own); `EdgeTracker`: one edge followed along an open or closed prior curve, with a coupled selection, a validity mask, an expected offset, and observations reported apart from the refined curve |
| `metric` | `CameraModel` / `Pose3` / `Plane3` / `PlaneGrid`, `ImageToPlane` from a pixel to millimetres, by a calibration (exact) or by the millimetres per pixel, `plane_grid_map` / `undistort_map` for whole images, `mosaic` for several cameras on one grid, `fit_line_on_plane` / `fit_circle_on_plane` (with `fit`), importers for calibration-rs and `table_calibration` JSON; `LaserPlane` and `laser_line_to_profile` (with `laser`): a laser stripe lifted onto its calibrated light sheet in millimetres, per sample a point with a mm-per-pixel conditioning figure or a typed rejection; `rig::RigPoseEstimator` ([experimental](#experimental)): one rigid SE(2) substrate pose per frame from per-view translations, with provenance, bridging and an RTS smoother, and with `relate` its scale against an external path length (`RigTrajectory::scale_ratio`) |
| `relate` | Dimensions between fits, each with its standard deviation: distances, `gap`, angles and corners, `concentricity`, `parallelism` and `perpendicularity`; `contour_deviation` of an outline from a nominal contour, where it is outside its limits and what was not seen; `Measured::with_allowance` for what the deviation does not hold; `Tolerance::check` for pass, fail or uncertain |
| `profile` | Laser profiles in millimetres ([experimental](#experimental)): `Profile::line` and `circle` for pieces, `step`, `seam` (gap and flush), `corner`, crown and area; `HeightMap` from many profiles, with `plane`, `flatness`, `volume` and `plane_step` |
| `scale` | [Experimental](#experimental). Scale estimation for `matching` (moments / log-polar) and `find_scale_invariant`: estimate once, resample the model, verify in a narrow band |
| `segment` | Global binary (`threshold_binary`), Otsu, adaptive, band, hysteresis and local-contrast thresholding; mask operations and hole filling; connected-component labeling with per-component stats and extended blob shape descriptors (moments, convex hull, minimum-area rectangle, circularity, solidity, rectangularity); grey-value features and inscribed circles; selection of regions by any measurement (`keep_regions`, `remove_border_regions`); watershed; one `LabelMap` for the results of both labellings; ordered region boundaries (`boundaries`: outer loops and holes on pixel-cell boundaries, exact area) and marching-squares `iso_contours`, both priors for a measurement |
| `surface` | `ReferenceModel`: mean and spread of every pixel, learned from images of good parts one at a time, with masks, merging and save/load; `SurfaceInspector`: masks and a signed map of what differs by more than an absolute and a relative limit, with an optional shift tolerance |
| `warp` | `Map`: a precomputed `dst → src` coordinate table (affine / projective / polar / log-polar / `from_fn`) with `apply` / `apply_with_mask` and a validity mask |

## Features

Each module is a Cargo feature, and all are on by default. Two features are off: `serde`
and `rayon`. Build only what you use:

```toml
vision-metrology = { version = "0.5", default-features = false, features = ["matching", "measure"] }
```

| Feature | Enables | Implies |
|---|---|---|
| `contour` | `contour`; with `curve` also on, `to_curve` of an edge or a chain | — |
| `corr` | `corr` | — |
| `curve` | `curve`; `Curve::to_plane` when `metric` is also enabled | — |
| `fit` | `fit` | — |
| `laser` | `laser` | — |
| `lsd` | `lsd` | — |
| `matching` | `matching` | `warp` (rectified crops build a `warp::Map`) |
| `measure` | `measure` | `fit` (measured points are fitted), `curve` (the ribbon tracker's stations) |
| `metric` | `metric`; with `laser` also on, `metric::laser_line_to_profile`; with `fit`, `metric::fit_line_on_plane` and `fit_circle_on_plane`; with `relate`, `metric::rig::RigTrajectory::scale_ratio` | `warp` (whole-image maps are `warp::Map`s); pulls in `serde_json` for the importers |
| `relate` | `relate` | `curve`, `fit` |
| `profile` | `profile`; `Profile::from_laser` with `laser` and `metric` | `relate` |
| `scale` | `scale` | `corr`, `matching`, `segment`, `warp` |
| `segment` | `segment` | — |
| `surface` | `surface` | — |
| `warp` | `warp` | — |
| `rayon` | `ShapeMatcher::with_threads` (when `matching` is also enabled): one shape search on several threads, with the same result; off by default, and without that call it changes nothing | — |
| `serde` | `ShapeModel` save/load (when `matching` is also enabled); serde derives on `MeasureEdge`, `RejectReason`, `CaliperTrace` (serialize only) and the `metric` camera types | — |

## Experimental

`scale`, `profile`, `metric::rig` and the offsets of a `Curve` are **experimental**: names, defaults and
results may change in any minor release, and the [changelog](https://github.com/VitalyVorobyev/vision-metrology/blob/main/CHANGELOG.md) says how. They are on
by default and tested like the rest, but too few real parts have shown that their definitions are the
right ones. Everything else changes only as the version number allows.

## Importing

`use vision_metrology::prelude::*;` brings in the working set — algorithms, configs,
filters, morphology, `Image`, `Edge2DDetector`, `Pyramid`, and geometry. Every name also
lives at its module path, for example `vision_metrology::contour::ContourGraph`. The
most-used `vm-primitives` types are re-exported at this crate's root, and the whole lower
crate is reachable as `vision_metrology::vm_primitives`, which is where its sampling and
coordinate helpers live (`vision_metrology::vm_primitives::{sample_bilinear, wrap_angle}`).

## Example

```rust
use vision_metrology::prelude::*;

// Two 32×32 bright squares on a dark background.
let img = Image::from_fn(128, 128, |x, y| {
    let in_a = (16..48).contains(&x) && (16..48).contains(&y);
    let in_b = (80..112).contains(&x) && (72..104).contains(&y);
    if in_a || in_b { 200u8 } else { 20 }
});

let t = otsu_threshold(&img);
let mask = threshold_binary(&img, t);
let labels = label_components(&mask, Connectivity::C8);
let stats = component_stats(&labels, 16);
assert_eq!(stats.len(), 2);
for c in stats {
    println!("component {}: {} px, centroid ({:.1}, {:.1})",
             c.label, c.pixel_count, c.centroid.x, c.centroid.y);
}
// component 1: 1024 px, centroid (31.5, 31.5)
// component 2: 1024 px, centroid (95.5, 87.5)
```

## Guides and examples

- [Shape-based object detection](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/shape-matching.md)
- [Measuring a located part](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/measure.md)
- [Dimensions and tolerances](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/dimensions.md)
- [Comparing an outline with a drawing](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/contour-deviation.md)
- [Tracking a ribbon](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/ribbon.md)
- [Tracking an edge](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/edge-tracker.md)
- [Regions](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/regions.md)
- [Planar curve geometry](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/curve.md)
- [Surface inspection](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/surface.md)
- [Laser stripes and profiles](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/laser.md)
- [Measuring on laser profiles](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/profiles.md)
- [Metric measurement](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/metric.md)
- [Registration](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/registration.md)
- [Performance and accuracy](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/performance.md)

Runnable programs are in
[`examples/`](https://github.com/VitalyVorobyev/vision-metrology/tree/main/crates/vision-metrology/examples):

| Example | Shows |
|---|---|
| `pyramid` | Building and inspecting an image pyramid |
| `edge_1d` / `edge_2d` | Subpixel 1-D and 2-D edge detection |
| `contour_graph` | Contour topology, junctions, curvature |
| `morphology` | Erode / dilate / open / close, chamfer distance |
| `line_segments` | LSD line-segment detection |
| `segmentation` | Thresholding, labeling, component statistics |
| `mask_boundaries` | A mask's outer loop and hole as ordered geometry, simplified into a prior; iso-contours of the grey image |
| `shape_matching` | Building a shape model and locating it, rotated, in a scene |
| `surface_inspection` | From images of good parts to a list of defects: find, rectify, learn, inspect |
| `measure_circles` | Circle metrology: 2-D edges → contour graph → RANSAC circle fit, `rms` / `max_dev` gating |
| `part_dimensions` | An image to a pass or fail in millimetres: locate, calipers, plane map, `fit_rect`, `relate`, tolerances |
| `ribbon_track` | Tracking a ribbon from a perturbed prior past a gap and a distractor; rejected stations by reason |
| `edge_tracker` | One edge followed from a perturbed prior past a gap beside a parallel stripe: coupled against independent selection |
| `curve` | A contour mapped onto a calibrated plane: perimeter, area, curvature, nearest points and offsets in millimetres |
| `part_outline` | A part's outline in millimetres: a mask's boundary as a closed prior, tracked as one edge on the image |
| `laserline` | Laser stripe extraction from a multi-snap image (`--input`) |
| `laser_profile` | A rendered laser stripe over a 30 mm step, extracted and lifted to millimetres in a table frame |
| `profile_dimensions` | Images of a laser scan to a gap, a step and a volume in millimetres with a verdict: `Profile`, `seam`, `HeightMap` |
| `inspect_canend` | Locate → fixture → measure → pass/fail on a directory of frames |
| `align_crops` | Teach → find → rectify into canonical model-frame crops |
| `pose_audit` | Independent ZNCC cross-check of recovered poses, diagnostic overlays |
| `pose_truth` | Pose accuracy on real frames, by known motions and by the same parts under other lights |
| `birdseye_mosaic` | Bird's-eye composite of two calibrated cameras |
| `caliperbench_run` | Strip calipers over a CaliperBench requests file (its JSONL protocol) |

```bash
cargo run -p vision-metrology --example measure_circles
cargo run -p vision-metrology --example laserline -- --help
```

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option.
