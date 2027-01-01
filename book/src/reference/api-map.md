# API Cross-Reference & Examples

Quick lookup mapping every algorithm family to its **Rust** module and Cargo feature flag,
**Python** binding (`import vision_metrology as vm`), and runnable repository example.

## Rust & Python Module Map

| Algorithm Family | Rust Path | Cargo Feature | Python Surface (`vision_metrology.*`) |
| --- | --- | --- | --- |
| Buffers, Geometry, Transforms | `vm_primitives::{raster, geom}` | always enabled | NumPy arrays |
| Pyramids & Level Mapping | `vm_primitives::pyr` | always enabled | Used inside matchers & detectors |
| Linear Filters & Exact Median | `vm_primitives::filter` | always enabled | `FilterWorkspace`, `box_mean`, `binomial`, `gaussian`, `median`, `local_stats` |
| Binary Morphology & Distances | `vm_primitives::morph` | always enabled | `erode_binary`, `dilate_binary`, `open_binary`, `close_binary`, `thin_binary`, `chamfer_distance`, `euclidean_distance` |
| Preparation: Arithmetic, Contrast, Shading, Luma, Checks | `vm_primitives::prep` | always enabled | `combine_images`, `linear_map`, `stretch_contrast`, `ShadingCorrection`, `to_luma`, `check_image` |
| Grayscale Morphology | `vm_primitives::filter` | always enabled | `erode_gray`, `dilate_gray`, `open_gray`, `close_gray`, `morph_gradient`, `top_hat`, `black_hat` |
| 1-D Subpixel Edges & Level Crossings | `vm_primitives::edge` | always enabled | `Edge1DDetector`, `Edge1DConfig`, `EdgePeak`, `LevelCrossing1D`, `HalfContrastConfig` |
| 2-D Subpixel Edgels & Fields | `vm_primitives::edge` | always enabled | `Edge2DDetector`, `Edge2DConfig`, `detect_edges`, `Edgel` |
| Contour Graphs & Primitives | `vision_metrology::contour` | `contour` (+ `fit`) | `build_contour_graph`, `build_graph_from_edgels`, `smooth_polyline`, `simplify_polyline_rdp`, `segment_polyline`, `ContourGraph.segment_primitives`, `ContourGraph.chains` |
| Surface inspection | `vision_metrology::surface` | `surface` | `ReferenceModel`, `SurfaceInspector`, `InspectConfig` |
| Thresholding, CCL, Watershed, Regions, Blobs | `vision_metrology::segment` | `segment` | `otsu_threshold`, `threshold_binary`, `adaptive_threshold`, `threshold_band`, `threshold_hysteresis`, `threshold_local_contrast`, `combine_masks`, `invert_mask`, `fill_holes`, `label_components`, `keep_regions`, `remove_border_regions`, `component_stats`, `blob_features`, `gray_features`, `inscribed_circles`, `watershed`, `boundaries`, `boundaries_of_mask`, `iso_contours` |
| Robust Line / Circle / Ellipse Fitting, Pose from Point Pairs | `vision_metrology::fit` | `fit` | `Fitter`, `FitConfig`, `fit_line`, `fit_circle`, `fit_ellipse`, `fit_rect`, `fit_slot`, `fit_plane`, `fit_rigid`, `fit_similarity`, `PoseFit` |
| Line Segment Detector (LSD) | `vision_metrology::lsd` | `lsd` | `LsdDetector`, `LsdConfig`, `detect_line_segments` |
| Calipers, Metrology Models & Ribbon Tracking | `vision_metrology::measure` | `measure` | `Caliper.rect`, `Caliper.arc`, `Caliper.radial`, `Caliper.strip`, `MetrologyModel`, `RibbonTracker`, `RibbonConfig`, `RibbonCapper`, `EdgeTracker`, `EdgeTrackConfig` |
| Dimensions & Tolerances | `vision_metrology::relate` | `relate` | `Measured`, `gap`, `point_line_distance`, `concentricity`, `parallelism`, `contour_deviation`, `Tolerance` |
| Planar Curve Geometry | `vision_metrology::curve` | `curve` (+ `metric` for `to_plane`) | `Curve`, `CurveFrames`, `CurvePoint`, `NearestPoint`, `OffsetCurve`, `OffsetDefect` |
| Laser Stripe Extraction | `vision_metrology::laser` | `laser` | `LaserExtractor`, `LaserExtractConfig`, `LaserLine`, `LaserSample`, `extract_laser_line` |
| Image Warping | `vision_metrology::warp` | `warp` | `Map` |
| Pixels to Millimetres & Undistortion | `vision_metrology::metric` | `metric` (+ `fit` for the fits) | `ImageToPlane`, `CameraModel`, `PinholeIntrinsics`, `BrownConrady5`, `Plane3`, `PlaneGrid`, `mosaic`, `RigPoseEstimator`, `fit_line_on_plane`, `fit_circle_on_plane` |
| Laser Profiles in Millimetres | `vision_metrology::metric` | `metric` + `laser` | `LaserPlane`, `laser_line_to_profile`, `LaserProfile` |
| Profile Features & Height Maps (experimental) | `vision_metrology::profile` | `profile` | `Profile`, `step`, `seam`, `corner`, `HeightMap`, `plane_step` |
| Shape Matching & Scale Estimation (`scale` is experimental) | `vision_metrology::matching`, `scale` | `matching`, `scale` | `ShapeModel`, `ShapeMatcher`, `find_shape_model`, `find_scale_invariant_roi`, `find_scale_invariant_center` |
| Cross-Correlation & Masked Registration | `vision_metrology::corr` | `corr` | `CorrTemplate`, `TranslationEstimator`, `find`, `find_topk`, `displacement`, `masked_zncc` |

## Runnable Repository Examples

Run Rust examples with `cargo run --release -p vision-metrology --example <name>`:

| Example (`crates/vision-metrology/examples/`) | Topic Covered |
| --- | --- |
| `morphology.rs`, `pyramid.rs` | Binary/grayscale morphology & multi-scale pyramids |
| `edge_1d.rs`, `edge_2d.rs` | 1-D DoG peaks & 2-D subpixel edgels |
| `contour_graph.rs`, `segmentation.rs`, `mask_boundaries.rs` | Contour graphs, Otsu/adaptive threshold, CCL, blobs, region boundaries & iso-contours |
| `line_segments.rs`, `measure_circles.rs` | LSD line segments & end-to-end circle metrology |
| `part_dimensions.rs` | Image to pass or fail in millimetres |
| `profile_dimensions.rs` | Laser scan to a gap, a step and a volume in millimetres |
| `laserline.rs`, `laser_profile.rs`, `ribbon_track.rs` | Laser stripe extraction, stripes lifted to millimetres & multi-pass ribbon tracking |
| `edge_tracker.rs`, `part_outline.rs` | Following one edge along a prior, and a part's outline from a rough mask |
| `curve.rs` | Arc length, frames, curvature, nearest points and offsets of a contour mapped onto a calibrated plane |
| `shape_matching.rs`, `align_crops.rs`, `birdseye_mosaic.rs` | Shape matching, crop alignment & calibrated mosaicking |

Python scripts covering matching workflows live under `examples/python/` (see `examples/python/README.md`:
`filtering_and_morphology.py`, `edge_detection.py`, `contour_primitives_and_blobs.py`,
`segmentation.py`, `fit_ellipse.py`, `line_segments.py`, `measure_circles.py`, `calipers.py`, `part_dimensions.py`, `profile_dimensions.py`,
`laser_and_edge1d.py`, `ribbon_track.py`, `shape_matching.py`, `masked_registration.py`).

## Further Reading

- Return to the [Documentation Portal](/vision-metrology/).
- Try algorithms live in your browser in the [Interactive WASM Playbook](/vision-metrology/playbook/).
- Browse full signature-level docs in the [Rust API Reference](/vision-metrology/api/).
- Inspect the [Performance & Accuracy Report](/vision-metrology/performance/).
