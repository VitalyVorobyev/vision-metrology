# vision-metrology for Python

Python bindings for [vision-metrology](https://github.com/VitalyVorobyev/vision-metrology):
industrial machine-vision metrology with subpixel edges, shape-based matching, calipers,
robust fitting, the pixel → millimetre calibration bridge, image warping and
cross-correlation. numpy in, numpy out.

- Install name: `vision-metrology`; import name: `vision_metrology`.
- Python 3.10 or newer; ABI3 wheels (`abi3-py310`).
- Ships `__init__.pyi` and `py.typed`, so type checkers and IDEs see the real signatures.

## Install

```bash
pip install vision-metrology
```

## Install from source

```bash
cd crates/vm-python
maturin develop --release
```

## Quick start

```python
import numpy as np
import vision_metrology as vm

img = np.zeros((64, 64), dtype=np.uint8)
img[:, 32:] = 200

edgels = vm.Edge2DDetector(vm.Edge2DConfig()).detect(img)   # object API
edgels = vm.detect_edges(img, vm.Edge2DConfig())              # free-function API
```

Every entry point that is generic over the pixel type in Rust accepts `uint8`, `uint16`
or `float32` arrays and dispatches on the array's dtype. Any other dtype raises
`ValueError`.

A setting or an argument that has no meaning for any image, such as a NaN or a range that
ends before it starts, raises `vm.ConfigError`: correct the call. An image or an array that
cannot be processed raises a plain `ValueError`. `ConfigError` is a `ValueError`, so
`except ValueError` catches both.

Locate a part and measure it at the found pose:

```python
model = vm.ShapeModel(reference, (x, y, width, height))
matches = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.6)).find(scene, model)

# Nominal geometry in the reference image's coordinates.
metrology = vm.MetrologyModel()
metrology.add(vm.MetrologyObject(vm.MetrologyShape.circle((cx, cy), 40.0)))
for m in matches:
    # Map a reference-image pixel [px, py, 1] directly into scene coordinates.
    M = np.array(m.matrix(model.origin))  # 2x3 ref-pixel -> scene-pixel affine matrix
    scene_xy = M @ np.array([cx, cy, 1.0])

    for r in metrology.apply(scene, m):  # one result per object, in order
        print(r.kind, r.status, r.circle.r, r.rms, f"{r.n_used} of {r.n_placed} calipers")
```

A measurement that finds nothing is a result, never an exception. A single `Caliper` returns an
empty sequence whose `reject` names the reason: `"profile_too_short"`, `"no_edge"`, `"wrong_polarity"`, `"too_oblique"`,
`"off_image"`, `"incomplete_sequence"`, `"low_contrast"` or `"no_crossing"`. A caliper that no
image could be measured with raises `ConfigError` when you make it or move it, and
`MetrologyModel.add` does so for such an object. `MetrologyModel.apply` reports an object that it
could not measure as a `MetrologyError` in its slot, so one bad object does not hide the others.

Measure a bar's width with one strip caliper: the strongest rising edge, then the
strongest falling edge after it.

```python
import numpy as np
import vision_metrology as vm

img = np.full((48, 64), 20, dtype=np.uint8)
img[:, 20:41] = 200                     # a bright bar over columns 20 to 40

cfg = vm.MeasureConfig(select="in_order", sequence=["rising", "falling"])
cal = vm.Caliper.strip((5.0, 24.0), (58.0, 24.0), half_width=4.0, config=cfg)
rising, falling = cal.measure(img)
print(rising.x, falling.x, falling.t - rising.t)    # 19.5 40.5 21.0

# `explain` measures and keeps every intermediate.
trace = cal.explain(img)
print(trace.reject, len(trace.candidates), trace.edges)
```

## Arrays and threads

An array argument may have any memory layout and either byte order. A `numpy.ma` masked
array raises `TypeError`, because its mask would be ignored: pass `a.filled(value)` or
`a.data`, and a `mask` argument where a function has one.

Calls that do work release the GIL, so other Python threads run meanwhile. A call copies
its arrays before that, so changing one during the call does not change the result. An
object such as a detector or a tracker may be shared between threads; calls on one object
run one at a time, so give each thread its own to run them in parallel.

Every call works on the thread that makes it. The one exception is on request:
`vm.ShapeMatcher(config, threads=4)` starts four threads of its own and shares each search among
them, with the same result to the last bit. Do not ask for more than the machine has cores, all
matchers together.

Do not fork while another thread is inside a call: in the child process, that object can wait
for ever. With `multiprocessing`, use the `spawn` or `forkserver` start method, or create the
objects in the child.

## Configs

Each Rust config is a Python class with keyword arguments, for example
`vm.ShapeSearchConfig(min_score=0.6)`.
- **Automatic and unlimited values are `None`.** For example, `max_levels=None` picks the
  pyramid depth, and `min_score=None` sets no floor. `vm.ShapeSearchConfig(max_matches=None)` requests unlimited shape
  matches. Omit `max_matches` to default to one, or pass a positive integer to set a cap.
- **Search effort is nested.** `ShapeSearchConfig.tuning` (`ShapeSearchTuning`) holds
  `greediness`, `max_candidates` and the other rarely touched fields.
- **Contrast thresholds carry their unit.** `vm.Contrast.gray_levels(v)` is for an image of
  0 to 255; state any other full scale, `full_scale=4095` for 12 bits and `full_scale=1` for 0 to 1.
  `vm.Contrast.fraction_of_range(f)` follows the range of each image, and
  `vm.Contrast.raw(v)` is the operator's own response on the input pixel scale. A plain number is refused.
- **Hysteresis is a pair of optionals.** With `Edge2DConfig.low_thresh` and `high_thresh`
  both `None` (the default), the thresholds are chosen from each frame. Setting either one
  fixes both, and the one left at `None` is `0.0`.

## Coverage

| Rust module | Python |
|---|---|
| errors | `ConfigError` (`Error::InvalidConfig`), `ValueError` (every other `Error`) |
| `edge` (1-D) | `Edge1DDetector`, `Edge1DConfig`, `EdgePeak`, `LevelCrossing1D`, `HalfContrastConfig`, `LevelEdge` |
| `edge` (2-D) | `Edge2DDetector`, `detect_edges`, `Edge2DConfig`, `Edgel` |
| `edge` (profiles) | `ProfileSampler` (`sample` returns value, derivative and validity arrays; `sigma` is its config) |
| `filter` | `FilterWorkspace`, `box_mean`, `binomial`, `gaussian`, `median`, `erode_gray`, `dilate_gray`, `open_gray`, `close_gray`, `morph_gradient`, `top_hat`, `black_hat`, `local_stats`, `LocalStats` |
| `prep` | `combine_images` (with an array or a number), `linear_map`, `stretch_contrast`, `ShadingCorrection`, `to_luma`, `check_image`, `ImageCheck` |
| `laser` | `LaserExtractor`, `extract_laser_line`, `LaserExtractConfig`, `LaserLine`, `LaserSample` |
| `lsd` | `LsdDetector`, `detect_line_segments`, `LsdConfig`, `LineSegment` |
| `fit` | `Fitter` (`fit_line`, `fit_circle`, `fit_ellipse`), `fit_line`, `fit_circle`, `fit_ellipse`, `fit_rect`, `fit_slot`, `fit_plane`, `PlaneFit`, `fit_rigid`, `fit_similarity`, `FitConfig`, `Line`, `Circle` (each with `known`), `Ellipse`, `Rectangle`, `Slot`, `RectFit`, `SlotFit`, `PoseFit`; `covariance`, `point_sigma` and `with_point_sigma` on each shape |
| `relate` | `point_point_distance`, `point_line_distance`, `line_circle_distance`, `circle_circle_distance`, `line_line_angle`, `line_line_intersection`, `diameter`, `concentricity`, `gap`, `parallelism`, `perpendicularity`, `Measured`, `MeasuredPoint`, `Concentricity`, `Gap`, `GapWidth`, `Orientation`, `Tolerance` (`check` returns a string) |
| `profile` (experimental) | `Profile` (`from_laser`, `from_points`, `line`, `circle`, `extremum`, `area`, `end_of_face`), `ProfileFrame`, `PieceConfig`, `LinePiece`, `CirclePiece`, `step`, `Step`, `corner`, `Corner`, `seam`, `Sheet`, `Seam`, `Extremum`, `Area`; `HeightMap` (`from_image`, `add`, `add_at`, `plane`, `flatness`, `volume`, `over`, `between`, `fill_holes`), `HeightGrid`, `Flatness`, `Volume`, `plane_step`, `PlaneStep` |
| `matching` | `ShapeModel` (incl. `save`/`load`, `resample_at`, `level_info`), `LevelInfo`, `ShapeMatcher`, `ShapeMatch`, `PoseConstraint`, `find_shape_model`, `ShapeModelConfig`, `ShapeSearchConfig`, `ShapeSearchTuning`, `Contrast`, `CropSpec` (`ShapeMatch.model_frame_map`) |
| `measure` | `Caliper` (`rect`/`arc`/`radial`/`strip`, `move_to_*`, `measure`, `measure_pairs`, `profile`, `levels`, `spacing`, `explain`), `MeasureEdge`, `MeasurePair`, `CaliperTrace`, `MeasureConfig`, `Locate`, `LevelEdge`, `MetrologyModel` (`apply`, `layout`, `explain`), `ObjectTrace`, `CaliperDiagnostics`, `MetrologyObject`, `MetrologyShape`, `MetrologyResult`, `MetrologyError`, `CaliperPlacement`, `MeasureRejected` |
| `measure` (ribbon) | `RibbonTracker` (`track`, `explain`, `config`), `TrackedRibbon` (per-station arrays, reject strings, statistics), `RibbonPass`, `RibbonSolve`, `RibbonTrace`, `RibbonPassTrace` (per-station arrays), `RibbonStationTrace`, `RibbonConfig`, `RibbonCaliper` (`to_measure_config`), `RibbonTuning`, `RibbonCoupling` (`RibbonConfig.pairing`), `RibbonCapConfig` and `RibbonCapTuning` (`RibbonConfig.ends`), `RibbonEnds`, `RibbonEnd`, `RibbonCap` (`TrackedRibbon.ends`), `RibbonCapTrace` (`RibbonTrace.start_cap`, `end_cap`), `RibbonCapper` (`measure`, raising `RibbonCapRejected`) |
| `measure` (edge) | `EdgeTracker` (`track`, `explain`, `config`), `TrackedEdge` (the refined curve, per-station observation arrays, reject strings, summary), `EdgeTrace`, `EdgeTrackConfig`, `EdgeCaliper`, `EdgeExpectation`, `EdgeCoupling`, `EdgeTrackTuning` |
| `warp` | `Map` (`affine`, `projective`, `polar`, `log_polar`, `apply`, `apply_with_mask`) |
| `metric` | `CameraModel`, `PinholeIntrinsics`, `BrownConrady5`, `Plane3`, `PlaneGrid`, `pixel_to_plane`, `pixel_to_ray`, `ray_plane_intersect`, `plane_to_pixel`, `plane_grid_map`, `mosaic`, `Mosaic`, `MosaicView`, `fit_line_on_plane`, `fit_circle_on_plane`, `undistort_map`, `load_rig_extrinsics`, `load_laser_plane`, `load_table_calibration`; `LaserPlane`, `laser_line_to_profile` (`LaserProfileConfig` is its `min_incidence` keyword), `LaserProfile` (per-sample arrays, reject strings) |
| `curve` | `Curve` (`points`, `closed`, `length`, `arc_lengths`, `resample`, `resample_count`, `frames`, `at`, `nearest`, `signed_area`, `reversed`, `offset` (experimental), `to_plane`), `CurveFrames`, `CurvePoint`, `NearestPoint` (`side` as a string), `OffsetCurve` (`valid_pieces`), `OffsetDefect` (`kind` as a string); `offset` takes the join as a string |
| `metric::rig` (experimental) | `RigPoseEstimator` (`estimate` over `(S, V, …)` arrays, `smooth`), `RigTrajectory` (per-frame and per-view arrays, step and outcome strings, statistics, `path_length_ratio`, `scale_ratio`), `RigSmoothed`, `RigPoseConfig` (`rotation_hold` as a string), `RigPoseTuning`, `RigSmootherConfig`, `MotionNoise` |
| `corr` | `CorrTemplate`, `find`, `find_topk`, `CorrMatch`, `masked_zncc`, `MaskedZncc`, `displacement`, `Displacement`, `CorrConfig`, `CorrSearchTuning`, `CorrTemplateConfig`, `CorrTemplateTuning`, `DisplacementConfig`, `Refine`; generic masked `TranslationEstimator`, `TranslationConfig`, `TranslationTuning`, `Translation` (`TranslationStatus` is the result's string `status`); experimental local `SimilarityEstimator`, `SimilarityConfig`, `Similarity` under `vision_metrology.experimental`, outside the compatibility promise (transform is tx/ty/radians/scale) |
| `scale` (experimental) | `estimate_scale_moments`, `estimate_scale_logpolar`, `find_scale_invariant_roi`, `find_scale_invariant_center`, `ScaleEstimate`, `MomentScaleConfig`, `LogPolarScaleConfig`, `ScaleInvariantConfig` |
| `segment` | `Segmenter`, `otsu_threshold`, `threshold_binary`, `adaptive_threshold`, `threshold_band`, `threshold_hysteresis`, `threshold_local_contrast`, `combine_masks`, `invert_mask`, `fill_holes`, `label_components`, `keep_regions`, `remove_border_regions`, `gray_features`, `GrayFeatures`, `inscribed_circles`, `InscribedCircle`, `component_stats`, `ComponentStats`, `blob_features`, `BlobFeatures`, `MinAreaRect`, `watershed`, `boundaries`, `boundaries_of_mask`, `BoundaryLoop` (`kind` is a string; `is_clipped` and `signed_area` are attributes), `iso_contours`, `IsoContour` |
| `contour` | `build_contour_graph`, `build_graph_from_edgels`, `ContourGraph` (`segment_primitives`, `chains` with the fields of `ChainConfig` as keywords, `edge_curve` for `GraphEdge::to_curve`), `ContourChain`, `smooth_polyline`, `simplify_polyline_rdp`, `segment_polyline`, `ContourSegmentConfig`, `ContourPrimitive` |
| `surface` | `ReferenceModel` (`add`, `merge`, `mean`, `spread`, `count`, `save`, `load`), `SurfaceInspector` (`inspect`, `region`, `config`), `InspectConfig`, `Limit`, `Inspection` (`mask` is an attribute) |
| `morph` | `erode_binary`, `dilate_binary`, `open_binary`, `close_binary`, `thin_binary`, `chamfer_distance`, `euclidean_distance` |

Experimental names [may change in any minor release](https://docs.rs/vision-metrology/latest/vision_metrology/#experimental).

**Not bound:**
- `RibbonSample` and `RibbonHit` as objects: `TrackedRibbon` flattens them into arrays, which
  carry the edges' positions but not their amplitudes;
- a tracking pass's chosen pairs: `RibbonPassTrace` carries each pair's offset
  (`observed`), and its `calipers` every edge the pair was chosen from;
- `Edge1DConfig::validate`: the detectors check their config on every call and raise
  `ConfigError`;
- the other `validate` methods of edge and contour configs, for the same reason;
- `metric::pose_from_matrix`: a pose is its `(4, 4)` array, and every function that takes one
  checks it;
- the constructors of results, such as `ShapeMatch::new` and `LaserLine::new`;
- `LabelMap`: labels are an `int32` array and a count, returned and taken as two values;
- pyramids and direction fields;
- `histogram`, `apply_lut` and the planes of `ColorView`, which numpy has: `np.histogram`,
  `np.percentile(img, p, method="inverted_cdf")`, `lut[img]` and `img[..., 0]`;
- `sample_bicubic`: use `Map.apply(img, interp="bicubic")`;
- `RigPoseEstimator`'s streaming `begin`/`step`: Python passes the whole sequence.

Runnable scripts are in
[`examples/python/`](https://github.com/VitalyVorobyev/vision-metrology/tree/main/examples/python).

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option.
