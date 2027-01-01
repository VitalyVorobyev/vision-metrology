# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Millimetres from one number:** `metric::ImageToPlane::scale(mm_per_px)` stands in for a camera, a pose and a plane, for a
  telecentric lens or a square view. `fit_circle_on_plane`, `fit_line_on_plane` and `Curve::to_plane` take it, or
  `ImageToPlane::calibrated(camera, pose, plane)`. The [guide](docs/metric.md#a-hole-diameter-from-millimetres-per-pixel) starts
  with a hole diameter and its verdict, and says what one number leaves out. Also in Python.
- **`scale`, `profile`, `metric::rig` and the offsets of a `Curve` are marked experimental:** they may change in any minor release.
  [What the word means](crates/vision-metrology/README.md#experimental) is in the crate's documentation.
- The prelude has `diameter`, `gap`, `Measured` and `Tolerance`.
- **Lab: an allowance for each dimension of a recipe**, for what the edges do not show, such as light,
  focus and calibration. The verdict adds it in quadrature to the standard deviation. Without one, the
  results say that they count the random error only. Recipes of 0.5.0 load with an allowance of 0.
- **Lab: the results show how well each fit is supported**, as the calipers used and the RMS, in the
  table and in the CSV file. Teaching a model shows how many points hold its pose, and warns below 4.
- **The guides are on the website**, as the first part of the [book](https://vitalyvorobyev.github.io/vision-metrology/book/),
  with a figure in each guide of 0.5.0 and three charts: the error of a caliper within a pixel, the stated standard
  deviation on real parts, and the size of the defects that are found. The lab README has a screenshot.
- **Lengths and heights on real images**, against flat targets, in [the evidence](docs/evidence/physical.md): a flat board seen
  by two cameras, and a laser stripe seen by six. A test runs locate, measure, convert to millimetres and decide on two real crops.
- **A line or a circle in millimetres from its fit in the image:** `metric::fit_line_on_plane` and
  `fit_circle_on_plane` map the edge points that the pixel fit used and fit them again on the plane. The settings
  stay in pixels. A fit of too few calipers stays `LowCoverage`, and with a scale a fit that did not converge in pixels
  stays so. Also in Python.
- **`metric::mosaic` draws several calibrated cameras on one grid**, each pixel from the camera that reads it nearest
  to its principal point, and says which one. `PlaneGrid::covering` finds the grid,
  `Plane3::reference_from_plane` is the pose of a plane's own frame, and `corr::masked_zncc` says how well two views agree.
  Also in Python.
- **A measured object says how many calipers it rests on.** `MetrologyResult::n_placed` stands beside `n_used()`, and the
  status is the new `FitStatus::LowCoverage` where a fit used less than `MetrologyObject::min_share` of them, by default half.
  A bore with two thirds of its rim covered was `Converged` with 13 of 32 calipers and 0.2 px off. The lab shows both numbers and
  the status. Also in Python.
- **Python: `MetrologyModel.apply(image, match)`** measures at a match of `ShapeMatcher.find`, with the origin that the match knows.
  `explain` and `layout` take a match too. A pose in numbers without `origin` is refused when the model was drawn in an image.
- **Python: every mask may be a `bool` array**, such as `image > 100`, beside `uint8`. This includes the inputs of the
  binary morphology and of `label_components`.
- **`Measured::with_allowance`** adds in quadrature, before `Tolerance::check`, what the standard deviation does not
  hold. Also in Python.
- The [performance guide](docs/performance.md) starts with [what is proven](docs/performance.md#what-is-proven), task by task, and the accuracy
  in ordinary conditions.
- **Figures that measure.** Each figure from a real photo states a number against labels, a print or a published mask, and the generator refuses
  results that are wrong on purpose. Outlines and widths of traces on a board photo are new labels. Figures that prove nothing
  say "Illustration".
- **`CoarseMethod::NearBrightest`: laser stripes with a lit target in view**, in Python and the npm package
  `search_half_width`. Since 0.4.4 the whole line is searched for a stripe, and the edges of a visible target are taken for one
  where there is none: on 52% of the columns of a real target. Near the brightest spot it is 5%, less than in
  0.4.2, with edge thresholds of 4 grey levels, which only Rust can set. Without them it is 24%, or 13% with `min_lead` 3.
  A stripe beside something brighter is lost. The default stays as it is
  ([which to choose](docs/laser.md#a-lit-target-in-view)).

### Changed

- **`segment_polyline` returns the fewest lines and arcs that stay within `max_line_dev` and `max_arc_dev`,** in place of a split that was merged
  step by step. The limits allow for the noise of the points. Neighbours share their end point, a closed contour gives the same pieces wherever it begins, and **no point is left out without a
  word**: the result is `ContourSegments`, with the `primitives` and the `unexplained` stretches and why. **Pieces, ends and counts change.**
  Rounded rectangles come back right in noise of 0.3 px, where all were wrong: 40 of 40 from corners of 15 px on, 35 at 8 px and 19 at 5 px
  ([evidence](docs/evidence/pcb.md#rounded-shapes-in-noise)). On the outlines of a board photo it is hardly better: 26 points missed where
  27 were, with 75 pieces right where 67 were. **Shapes with sides under about 12 px, or 20 px in a hexagon, need lower limits**
  ([evidence](docs/evidence/pcb.md#small-shapes)). `smooth_sigma` and `corner_angle_rad` are gone, and
  `min_segment_points` is 8 by default, up from 5.
  It takes more time: 2.9 times the instructions on the edges of a board photo, and 7 to 17 times on thread flanks and rough outlines
  of 30,000 points ([counts](docs/evidence/pcb.md#pcb-stage-timings)).
  Also in Python, the npm package and the lab.
- **Nothing found is never an exception.** In Python, `Caliper.measure` and `measure_pairs` return a sequence with a `reject`,
  and `RibbonCapper.measure` a `RibbonEnd` with its `cap` or `reject`. `MetrologyModel::add` refuses an object that no image can be
  measured with, in place of an error in every later result.
- **One contrast finds the same edges in 8, 10, 12 and 16 bits and in 0 to 1**, once the full scale of the image is stated.
  `Contrast` has a third unit, `GrayLevels { levels, full_scale }`, in Python `Contrast.gray_levels(5, full_scale=4095)`, and the
  calipers, the trackers and the ribbon caps take a `Contrast` for their thresholds. The full scale is 255 unless you state another,
  so the defaults measure as in 0.5.0 for every pixel type.
- **A threshold that no edge can pass says so.** An image of 0 to 1 still has no edges at the default threshold. `Caliper::below_threshold`,
  `MetrologyModel::below_threshold`, the summaries of the trackers and, in Python, `hint` and `MetrologyError.message` now give the
  range that was read and the threshold, and name `full_scale`.
- **`ShapeMatch::reference_pose` places what you drew in the reference image**, for a model with a `reference_angle` or from
  `resample_at` too, in Python `reference_matrix()`. `MetrologyModel.apply(image, match)` uses it.
- **The status of a fit travels with the dimension.** `Measured` and `MeasuredPoint` have a `status`, and a value of a fit that is
  not converged never passes a `Tolerance`.
- **The tracker of long, narrow shapes says "ribbon" everywhere**: `measure::RibbonTracker` and all types beside
  it, in Rust, Python, the lab and the tools. A ribbon is any shape with a centreline and a width. Results are the same
  to the bit. The old names are gone: see [Migration](#migration).
- **`thin_binary`, `watershed` and `TranslationEstimator` are several times faster** on large images. A
  2448×2048 mask with a bar 400 px thick is thinned about 40 times faster, and masks of thin lines take as long
  as before. Skeletons and labels are the same. `watershed` with few seeds needs more memory: 120 MB in place of
  27 at 2448×2048. `TranslationEstimator` is slower on masked images of about 24×24 pixels and less.
- **`TranslationEstimator` measures again: its shifts, covariances and some statuses change.** With 3 grey levels of noise its
  shift was pulled towards half pixels, by up to 0.031, 0.058 and 0.152 px on texture blurred by σ 1, 1.5 and 3 px. Now it is
  0.010, 0.004 and 0.004 px. It weights its equations with the slopes of the previous image, and reads the current one with four points in
  place of two ([evidence](docs/evidence/registration.md#bias-over-the-subpixel-phase)).
  - **On photographs** the shift with the subpixel phase falls from 0.013–0.021 to 0.007–0.008 px on parts and from
    0.010–0.079 to 0.005 px on images of the eye. 84% and 77% of the tries are accepted, and were 59–70% and 53–74%. None is
    more than 0.5 px off, where 543 were on images of the eye at a noise of 3.
  - **Shifts move** by 0.01 to 0.06 px in the median, and 95% of them by less than 0.16 px, on private camera strips. Fewer of those pairs are accepted, 470 in place of
    553 of 1428, and on one sequence 13 in place of 63: the regional check sees departures from a translation that the pull hid.
    With the two images exchanged 593 are accepted, and were 528. Forward and backward shifts
    agree within 0.10 px in 95% of them, 0.19 before.
  - **The covariance is honest where the images hold only noise in one direction.** It was small there, and is now large.
  - **With 15% or more scattered dead pixels small images can be refused** as `InsufficientSupport`: a slope needs a valid 3×3 block.
    At 20%, 0 to 13 of 100 pairs of 96 px are accepted, and 83 to 91 of 160 px, where all were.
    [Fill single dead pixels, or lower `min_support`](docs/registration.md#search-and-refinement).
  - The outer pixels hold less evidence, one more ring of the current image, and `support` is smaller. With 10% of the pixels masked
    at random the shift on parts can be a little worse than before, 0.019 px in place of 0.013.
  - **Where a background is clipped to 0 or 255**, shifts of drawn scenes are off by 0.07 px (rms), 0.18 before.
  - An estimate takes about 1.25 times the instructions.
- `watershed` refuses a relief of more than 2³¹ − 3 pixels with `Error::InvalidConfig`.
- **`corr` runs on corrmatch 0.4.1.** Its own subpixel fit is off, because `corr` measures the pose
  itself. Accuracy and speed stay the same.
- **Lab: a part no longer passes in a frame that holds more parts than the recipe expects.** One of
  them was not measured, so a part that does not fail is uncertain.
- **Lab: neither the nominal nor a limit of an angle between two lines is above 90°.** The smaller angle never
  is, so a corner of 92° reads 88°. A recipe of 0.5.0 with such a value is listed as unreadable: change it
  in its file, or use perpendicularity.
- **Lab: the CSV file has new columns:** `run`, `allowance`, `a_used`, `a_calipers`, `a_rms`, `b_used`,
  `b_calipers` and `b_rms`. The file of an unfinished run says so in its name and in `run`.
- Lab: a recipe marks the objects that no dimension uses, and the image no longer draws them as passed.
- **`InspectConfig::min_images` is 10 by default, up from 3**, in Rust and Python. The spread of a few images is
  often far too small by chance: with the default limits, 4.9% of the pixels of a good part were marked after
  3 images and 1.0% after 5. After 10 it is 0.10%. `Inspection::judged` counts the pixels that were judged.
- Lab: both apps take the mosaic, the fit on a plane and the verdict with an allowance from the library. Results stay
  the same.
- Lab: the browser server answers 422 for a mosaic of more than 255 cameras, for a grid origin that is not finite, and
  for images that see only a line of the plane. A grid that it fits itself is at most 2000 px high, as in the desktop app.
- Lab: the backend needs Python 3.11 or newer, which the fixed versions of Pillow need. The
  `vision-metrology` wheel still runs on 3.10.
- The [ribbon guide](docs/ribbon.md) is shorter. How the tracker works is on the
  [evidence page](docs/evidence/ribbon.md#how-the-tracker-works).


### Fixed

- **An edge near 45° stays in one piece in noise.** `Edge2DDetector` left gaps within about 10° of a diagonal, because
  neighbours that chose different axes suppressed each other. The two sides of a noisy bar at 45° gave 7 edges in the
  contour graph on average, and now give 2. An edge that fades near 45° is followed to its faint end too
  ([evidence](docs/evidence/edges-and-calipers.md#edges-near-45-in-noise)). **Edgels, contours and models change**: the
  photograph of circuit traces has 1.8% more edgels, in 880 edges where it had 1023. Tracing it takes 13% longer. Weak texture is joined too: five
  other photographs have 3 to 11% more edges and 10 to 40% more junctions. **Small parts are found a little less often**, because their
  models take up weak points. With each of the 43 pads of our example taught in turn, 1230 of 1849 are found at a cutoff of 0.65, where
  1259 were, and 1 to 2% fewer at cutoffs from 0.60 to 0.75. With the pad of the example, 42 are found where 43 were.
- **A shape model of a detailed part scores close to 1 on its own image.** With more edges than `max_points` it scored as low as
  0.60, because each point held the mean direction of several edges. Seven regions of our photographs now score 1.00, and wrong
  matches are no more frequent ([evidence](docs/evidence/matching.md#models-of-more-points-than-the-cap)). **A model that was saved by 0.5.0 or
  older still loads and works as before, with its lower scores.** Teach it again for the higher ones, and look at
  `min_score` when you do.
- **A percentile takes the percentage as you write it**, in `Histogram::percentile` and `stretch_contrast`, and in
  Python's `stretch_contrast`. 99.9 is stored as 99.9000015, so the 99.9th percentile of 1000 values was the
  largest of them, and one hot pixel set the white level. It is now the 999th.
- The documentation of `FitConfig::tol` said that it is in pixels. It is in the unit of the points, and the
  documentation says what to set for points in millimetres or metres.
- **The bearing figure showed the far rim of the bore**, not the bore. A length on a printed board takes its place, and the bearing stays as an example of
  rejected outliers.

### Removed

- **`corr::SimilarityEstimator`**, `SimilarityConfig` and `Similarity`, the feature `corr-experimental` and the Python module
  `vision_metrology.experimental`. They were outside the compatibility promise until the evidence supported them, and it
  does not: 95% of the accepted pairs of the development sequences close within 0.27 px, against 0.10 px for the translation
  ([evidence](docs/evidence/registration.md#real-data-masked-translation)). `tools/registration_eval` loses `similarity_run.py` and its viewer.
- The `stage_timing` example, and the development tools `tools/contrast_eval` and `tools/filter_bench`. Their
  results stay in `docs/evidence`, with links to the tools as of 0.5.0.
- **`segment::grow_regions`** and `RegionGrowConfig`, also in Python and the lab. `watershed` with markers separates regions along
  edges. The feature `segment` no longer turns on `contour`.

### Migration

Rows in bold run without an error and give other results.

| Before | After | Found by |
|---|---|---|
| `BeadTracker`, `BeadConfig`, `TrackedBead` and every other type of `measure` with `Bead` in its name, also in Python | The same name with `Ribbon`: `RibbonTracker`, `RibbonConfig`, `TrackedRibbon` | the compiler; an exception in Python |
| `measure::diagnostics::explain_bead` | `measure::diagnostics::explain_ribbon` | the compiler |
| Messages of `Error::InvalidConfig`, `Error::Degenerate` and `ConfigError` with the word `bead` | They say `ribbon` | a comparison of the text |
| Lab: `POST /api/features/bead`, the command `features_bead` and the page `/features/bead` | `/api/features/ribbon`, `features_ribbon`, `/features/ribbon`. The fields stay | the answer: 404, or an error in the desktop app |
| Lab: the sample image `sample_bead_ribbon.png` | `sample_ribbon.png`. Loading the samples again adds it beside the old one | the list of images |
| `corr::SimilarityEstimator` and the feature `corr-experimental`, `vision_metrology.experimental` in Python | `TranslationEstimator`, or `ShapeMatcher` for a part that turns | the compiler, in Python the import |
| **`TranslationEstimator`: shifts up to 0.15 px towards half pixels under noise, and small covariances where only noise fixes the shift** | **No pull, and large covariances there. A limit on `covariance` may refuse more** | **nothing** |
| `TranslationEstimator` accepted pairs with 15 to 30% of scattered dead pixels | `InsufficientSupport` on small images. Fill single dead pixels from their neighbours and leave them out of the mask, or set `min_support` to 100, which helps up to 20% but still refuses some | the status |
| `TranslationEstimator` accepted pairs whose quadrants move differently, because the pull towards half pixels hid it | `ModelMismatch`, and another set of pairs is accepted when the images are exchanged. If such pairs have to pass, raise `RegionCheck::bias_floor_px` to the disagreement that you allow, divided by 5.3: the default of 0.1 allows 0.53 px | the status |
| **`InspectConfig::min_images` was 3 by default** | **10. Pixels learned from 3 to 9 images are no longer judged, and `judged` is smaller. Add good images, or set `min_images: 3`** | **nothing** |
| `SurfaceInspector::new` accepted a reference of 3 to 9 images with the default settings | `InsufficientData`, in Python `ValueError`. Add good images, or set `min_images` | the error, at run time |
| **`Histogram::percentile` and `stretch_contrast` could take a neighbouring value for a percentage such as 99.9, too high or too low** | **The value at the exact rank. Percentages that `f32` holds exactly, such as 1, 50 and 99, give the same as before** | **nothing** |
| **`Edge2DDetector` left gaps in edges near 45°, so `min_component_size`, `min_length` or a score cutoff may be set for the pieces** | **Longer edges, up to 5% more edgels and more junctions in texture. Check cutoffs that were only just enough** | **nothing** |
| **A shape model with more edges than `max_points` scored low, and `min_score` may allow for that** | **The same model, taught again, scores up to 1.0. Raise `min_score` if it was lowered for this. Saved models score as before** | **nothing** |
| `segment_polyline`, `segment_contour_edge` and Python's `graph.segment_primitives` returned a list of pieces | `ContourSegments`: use `.primitives`, and look at `.unexplained` | the compiler; in Python `TypeError`, when it is iterated |
| `ContourSegmentConfig::smooth_sigma` and `corner_angle_rad`, in npm `corner_angle_deg` | Remove them. Nothing replaces them | the compiler; the error, at run time |
| **`ContourSegmentConfig::min_segment_points` was 5 by default, also in Python and the npm package** | **8. An arc of 5 to 7 points goes to its neighbours, takes points from them or is in `unexplained`. Set 5 to get it as it is, and check for arcs at sharp corners** | **nothing** |
| **`segment_polyline` found shallow roundings at the default limits: 68% of corners of 5 px radius that turn by 60°, and 85% of 8 px at 45°** | **0% and 19%: they are within 1 px of two lines that meet. Set `max_line_dev` to 0.4 to get all of them. Sharp corners that the detector rounds are then arcs too** | **nothing** |
| **`segment_polyline` cut squares with sides of 8 to 10 px into four lines at the default limits, mostly** | **A square of 8 px is one circle, and one of 10 px often has an arc. Set `max_line_dev` and `max_arc_dev` to 0.5 or less for shapes with sides under 12 px, or 20 px in a hexagon** | **nothing** |
| **Pieces ended at their own first and last point, and short ones between two others were dropped** | **Neighbours share an end. Check counts and lengths** | **nothing** |
| **`max_dev` of a piece was at most `max_line_dev` or `max_arc_dev`** | **It can be larger by the noise of the points, `√(L² + (3σ)²)` for a limit `L`, and up to 1.41 times the limit. Read `max_dev` where the limit is a tolerance** | **nothing** |
| `corr::find(&template, scene, ..)`, `find_topk`, `scale::estimate_scale_moments(&model, scene, ..)`, `estimate_scale_logpolar` and `find_scale_invariant`; in Python also `find_scale_invariant_roi` and `find_scale_invariant_center` | The searched image first: `corr::find(scene, &template, ..)` | the compiler; `TypeError` in Python |
| Python: `find_shape_model(model_image, roi, scene_image, ..)` | `find_shape_model(scene_image, model_image, roi, ..)` | `TypeError` |
| Angles in degrees: `max_obliquity_deg` of `MeasureConfig`, `EdgeCaliper` and `RibbonCaliper`, `CorrTemplateTuning::coarse_angle_step_deg` and `min_angle_step_deg`, `LaserProfileConfig::min_incidence_deg`, also in Python | Radians: `max_obliquity`, `coarse_angle_step`, `min_angle_step`, `min_incidence`. Python takes the last three by name only | the compiler; `TypeError` or `AttributeError` in Python. `max_obliquity` by position: `ConfigError` above π. **Nothing for 3.14° or less by position** |
| npm: `max_obliquity_deg` and `angle_range_deg` in the configurations | `max_obliquity`, `angle_range`, in radians | the error "unknown field" |
| **npm: `angle_deg` of a match, `start_angle_deg` and `sweep_angle_deg` of an arc** | **`angle`, `start_angle`, `sweep_angle`, in radians** | **`undefined` in JavaScript; the compiler in TypeScript only with types of your own** |
| `matching::Contrast` | `vision_metrology::Contrast`. In the prelude as before | the compiler |
| A number for `threshold` of `MeasureConfig`, `EdgeCaliper` and `RibbonCaliper`, `saturation` of `EdgeTrackConfig`, `RibbonCoupling` and `RibbonCapConfig`, and `absent_level` of `EdgeCoupling` and `RibbonCoupling` | `Contrast::Raw(v)`, the same number on the same scale; or `Contrast::GrayLevels` with the full scale of the image | the compiler; `TypeError` in Python |
| **A caliper that overhung the image could return an edge outside it, made of the border fill, and a `MetrologyModel` counted it as used** | **No edge outside the image is returned, by a `Caliper` or a model. `n_used` is smaller, the fit rests on what was seen, and may be `LowCoverage`. Edges inside the image are the same** | **nothing, or the status** |
| npm: `threshold` of the caliper as a number | `{ gray_levels: 5 }`, `{ raw: 5 }` or `{ fraction_of_range: 0.02 }` | the error at the call |
| **A `MetrologyModel` fit that used less than half of its calipers was `FitStatus::Converged`** | **`FitStatus::LowCoverage`, `"low_coverage"` in Python, with the same numbers. Code that only prints or stores the fit goes on as before. `min_share: 0.0` accepts any share. A fit on the plane in millimetres keeps the status, so its dimension does not pass either** | **the status, if you look at it** |
| **`Tolerance::check` passed a value of a fit that was not converged** | **`Verdict::Uncertain`, `"uncertain"` in Python, at any `k`. A `Fail` stays one** | **the verdict** |
| `Measured { value, sigma }` and `MeasuredPoint { x, y, covariance }` | The new field `status`: `FitStatus::Converged` for a value from elsewhere, or that of the fit it came from | the compiler. **Python: nothing for `Measured(value, sigma)`; pass `status=` when you rebuild one from a measured value** |
| **`ShapeMatch::pose` was documented as the pose of the reference image, which it is not for a model with a `reference_angle` or from `resample_at`** | **`pose` is that of the model frame, with the same values. Use `reference_pose` for objects drawn in the reference image. A model from `resample_at` that 0.5.0 or older stored does not know that image: resample it again** | **nothing** |
| **`LsdConfig::ang_th` in degrees, also in Python; in the lab the field `ang_th`** | **`angle_tolerance` in radians, at most π/2: π/8 by default, which is the same 22.5°. In the lab `angle_tolerance_deg`** | **the compiler; in Python `TypeError` by name, and by position `ConfigError` at the first image for more than π/2. Nothing for 1.57° or less by position, or for `ang_th` in the lab, which ignores it** |
| `MetrologyObject { .. }` with every field written out | The new field `min_share`; or start from `MetrologyObject::new(shape)` with `..` | the compiler |
| `MetrologyModel::add` returned the index | `Result<usize, Error>`. An object with too few calipers for its fit (2 for a line, 3 for a circle, 5 for an ellipse, 8 for a rectangle, 12 for a slot) or without a length is refused here, and no longer in its slot of `apply`. The lab answers 422 for it, where one object of the results had the message | the compiler; `ConfigError` in Python |
| **Python: `Caliper.measure` and `measure_pairs` raised `MeasureRejected`** | **An empty `CaliperEdges` or `CaliperPairs` with the reason in `reject`. An `except vm.MeasureRejected` is never reached, and a loop over the edges runs zero times. Test `if edges.reject:`** | **`IndexError` at `edges[0]`; a loop finds nothing** |
| Python: `Caliper.measure` returned a `list` | A sequence with `len`, an index, a loop and `==` with a list; so is what `measure_pairs` returns. `edges.edges` is the list | an exception for other uses of a list, such as a slice or `+`. **`isinstance(edges, list)` is `False`** |
| Python: `RibbonCapper.measure` returned a `RibbonCap` or raised `RibbonCapRejected` | A `RibbonEnd` with `cap` or `reject` | `AttributeError` |
| Python: `MetrologyModel.apply`, `explain` and `layout` took `origin` as the last position, and `(0, 0)` without it | A match, `apply(image, match)`, or `origin=` by name. A model that does not lie around `(0, 0)` needs one of them, unless the pose is `x=0, y=0` without a turn or a scale | `TypeError` or `ConfigError` |
| An optional mask, or the dark image of `ShadingCorrection::from_flat`, as `Option<&ImageView<..>>` | By value, `Option<ImageView<..>>`: `Some(mask.as_view())` | the compiler |
| `segment::grow_regions`, `RegionGrowConfig`; in Python also `Segmenter.grow_regions`; in the lab the mode `region_grow` | `watershed` on the gradient magnitude, with one marker for each region | the compiler; `AttributeError` in Python; 422 from the lab |
| `metric::pixel_to_plane(camera, pose, plane, p)`, also in Python | `ImageToPlane::calibrated(camera, pose, plane).map(p)`, with the same result to the bit | the compiler; `AttributeError` in Python |
| `Curve::to_plane(camera, pose, plane)`, also in Python | `to_plane(&ImageToPlane::calibrated(camera, pose, plane))` | the compiler; `TypeError` in Python |
| The feature `segment` turned on `contour` | Name `contour` too, if you build without the default features | the compiler |

## [0.5.0] – 2026-12-24

This release measures dimensions, regions, surfaces and laser profiles, each with a guide from the
image to the result. **It changes names, results and defaults:** the [migration table](#migration)
lists what to change, and which calls run without an error and give other results.

### Added

- **From a laser scan to a step, a gap or a volume in millimetres**, in Rust and Python, with a
  [guide](docs/profiles.md) and an example, `profile_dimensions`, that checks its own numbers.
  **Experimental**: tested on rendered scans only.
  - The module `profile` (feature `profile`, on by default). `Profile` takes a lifted stripe, or
    your own points, into a frame that you state, and fits pieces in ranges that you name. Between
    them: `step`, `seam` for the gap and flush of two sheets with sharp or rounded edges, `corner`,
    a bend radius, the crown or bottom, and the section of a bead. A piece that cannot be measured
    says why.
  - `HeightMap` collects profiles by an encoder or by poses. `plane`, `flatness`, `volume` and
    `plane_step` measure on it under a mask. A cell without a sample stays missing, and each result
    says how much is.
  - The standard deviation allows for the speckle and pixels that neighbouring samples share. On
    rendered scans it is 0.9 to 1.3 times that of repeated measurements for most features
    ([evidence](docs/evidence/profiles.md)). It does not hold a wrong calibration, or a reflection
    over a whole piece.
  - `fit_plane` for points in space, with a covariance and the robust losses.
- **Surface inspection: `surface::ReferenceModel` learns from images of good parts, and
  `SurfaceInspector` marks what differs from them**, in Rust and Python, for `u8`, `u16` and `f32`.
  The [surface guide](docs/surface.md) goes from good images to a list of defects. On held-out parts
  of two products it told good from defective better than the difference to one good part, by 0.099 in AUC
  (95% interval 0.062 to 0.135) over four lights. It still missed 15 of 28 defective parts under the worst
  of them. It needs 20 good parts or more: up to 10, no gain was certain. [The
  measurements](docs/evidence/surface.md) say what else limits it.
- **`ShapeModel::constraint` and `ShapeMatch::constraint` say how well the edges fix the pose**, in Rust
  and Python. A model of few points, or of edges that run mostly one way, matches in wrong places at
  scores close to 1, and nothing showed it. The figure counts the points that hold the position in its
  weakest direction, the rotation and the scale. On photographs, 59% of the matches of models below 0.5
  points were in a wrong place, and under 1% above 4:
  [evidence](docs/evidence/matching.md#how-well-the-points-fix-the-pose). A match whose holding edges
  are covered shows it too.
- **`filter::local_stats`**: mean, standard deviation and number of valid pixels in a square around
  each pixel, for `u8`, `u16` and `f32`, with an optional mask and at a cost that does not grow
  with the radius. In Rust and Python. The [surface guide](docs/surface.md#thin-lines-without-a-reference)
  finds faint lines with it and says how many it misses; there is no detector for thin lines.
- **Regions, from an image to measured blobs**, in Rust and Python, with a
  [guide](docs/regions.md):
  - thresholds for `u8`, `u16` and `f32`: `threshold_band` between two values,
    `threshold_hysteresis` with two levels, and `threshold_local_contrast` against the mean and
    the deviation of the neighbourhood; `otsu_threshold` and `threshold_binary` now take `u16`
    and `f32` too;
  - masks: `combine_masks`, `invert_mask`, and `fill_holes` for all holes or up to an area;
  - selection: `keep_regions` keeps the regions that any measurement chose and numbers them
    without gaps, and `remove_border_regions` drops those that the image cuts off;
  - measurement: `gray_features` (mean, standard deviation, range, weighted centroid, contrast to a ring
    around the region) and `inscribed_circles`;
  - `euclidean_distance`, exact, beside `chamfer_distance`.
- **Preparing an image**, the new module `vm_primitives::prep` and Python: `combine_images` and
  `linear_map`, which keep an integer result in its range; `histogram` with percentiles,
  `apply_lut` and `stretch_contrast`; `ShadingCorrection` from a flat image, with or without a
  dark one, or from the image itself; `ColorView` for the planes and the luma of an RGB or BGR
  buffer; and `check_image`, which reports clipping, level and sharpness before a measurement.
  Python has no `histogram`, `apply_lut` and colour planes, which numpy has.
- **Bicubic sampling**: `sample_bicubic`, and `Interp::Bicubic` (`interp="bicubic"`) for a warp.
  It reproduces cubic polynomials and overshoots beside steps, by up to 13%.
- **From an image to a pass or fail in millimetres**, in Rust and Python, with a
  [guide](docs/dimensions.md) and an example, `part_dimensions`, that checks its own numbers:
  - `Fit::covariance` of a line, circle or ellipse. It agrees with the spread of the
    central 68 % of repeated fits to within 12 % for independent noise, with and without a robust
    loss. It leaves out bias, and it is too small when calipers overlap or when a fit through few
    points keeps an outlier: [evidence](docs/evidence/dimensions.md). `with_point_sigma` sets the scatter of a
    point that you know, `Fit::extent` says where the points of a line begin and end, and
    `Fit::known` makes a datum.
  - The module `relate` (feature `relate`, on by default): distances, gaps and slot widths, angles,
    corners, concentricity, parallelism and perpendicularity, each with its standard deviation. It is
    used by its path: the prelude has only its functions with a specific name.
  - `Tolerance::check` returns `Pass`, `Fail` or, within `k` standard deviations of a limit,
    `Uncertain`.
- **A wrong scale of a rig shows.** `RigTrajectory::scale_ratio` (feature `relate`, and in Python)
  compares the length of the measured path with that of an encoder, a robot or a gauge, and gives the
  ratio with its standard deviation. Views that share a wrong plane height agree with each other, so
  their residuals do not show it. An error of 1% shows on a straight stretch with steps of 30 of their
  standard deviations or more. Length that slow or winding motion hides goes into the standard
  deviation, or there is no ratio, so a calibration that is right is not blamed. Lost frames do the
  same: one in a hundred hides an error of 1%, and a rig with a single view gets no ratio.
  `path_length_ratio` stays as it was, and its documentation now says how much noise adds to it.
  The [guide](docs/metric.md#check-the-scale) says what else moves the ratio.
- **`ContourGraph::chains` follows a boundary past its breaks**, in Rust and Python. An outline comes
  as several edges, because each junction and each missing pixel ends one. `chains` joins those that
  continue each other along a line or an arc with the same side bright, and says which gaps it
  bridged and what closes. A chain is a proposal, to be checked by its shape. On rendered scenes the longest piece of a boundary grows from 74% to 90%
  of it, and about 1 scored join in 75 is wrong, nearly all where texture touches a rim. On a [board
  photo](docs/evidence/pcb.md#contour-continuity) one chain follows 65 to 72 of 72 positions on
  every mounting hole, where a single edge followed 30 to 37 on three of them.
- `ContourChain::to_curve` and `GraphEdge::to_curve` (Python `edge_curve`) give a `Curve`, for arc
  length, frames, offsets and millimetres.
- **Ellipses, rectangles and slots** as `MetrologyShape`, and `fit_rect` and `fit_slot` for points
  from elsewhere. A rectangle or a slot is fitted as one shape and each side alone, so a missing side
  or a corner that is not square shows. With a part missing the status is `FitStatus::Incomplete`.
- `LaserExtractTuning::min_lead` (Python `LaserExtractConfig.min_lead`, npm `min_lead`): how
  many times as strong as the other pairs of edges on its line a stripe must be. It is 0, off,
  by default, and **lines without a stripe then report one**: about two in three on even noise,
  as in 0.4.4, and beside a brightness step twice as many as in 0.4.4. At 3, lines of even noise
  stay empty, unless it is under half a grey level of an 8-bit image: at most 0.3% report a
  stripe. A stripe 4 px wide is then found on 78, 96 and 99.5% of the lines at a contrast of 4,
  5 and 6 times the noise. One value suits every pixel type. [The laser
  guide](docs/laser.md#what-it-gets-wrong) lists what it does not keep out.
- **`corr::find` and `find_topk` search `u16` and `f32` images at full precision**, in Rust and
  in Python. They took `u8` only, so a 12-bit image had to be reduced first and lost its low
  contrast. The scene must have the pixel type of the template. A NaN or infinite pixel anywhere
  in the scene is an error.
- **`corr::displacement` takes `u16` and `f32` images**, in Rust and in Python. A 12-bit image had
  to be reduced to 8 bits first, and a window of low contrast was then flat.
- **`corr` says when a match is arbitrary along an edge.** A template or window on a straight edge
  or on stripes matched anywhere along it, up to 9 px off at a score of 0.95 and more, and nothing told it
  from a measurement. `CorrMatch::fixed` is now `false` there, and `displacement` has the status
  `NotFixed` (Python `"not_fixed"`). So it is on texture too weak for the noise, and on a
  round template that is searched turned. Both results have a `covariance`, which shows the loose
  direction. On 16 photographs, the shifts accepted more than 0.5 px off fell from 224 to 114 of
  17,280. The rest are on repeated ribs, which it does not catch. Two more kinds can
  still pass: an edge that no lens blurred (a Gaussian of less than 0.3 px), and some 8-bit
  stripes drawn without noise. A square is fixed at each of its four turns.
- `Displacement::status` (Python `status`, and the lab's Motion tab): `ImageEdge` where
  `corr::displacement` found the window against an edge of the image. Content that had left the
  image by 1 to 2 px came back as a shift that was too short, at scores up to 0.96, and nothing
  told it from a right one.
- **`Fit::status` says how a fit ended**, in Rust and Python: `Converged`, `NotConverged` when it
  ran out of `max_iters`, or `AxisLimit` for an ellipse whose major axis grew to its limit. Such
  fits looked like any other, although the axes of the last are not a measurement. The
  [fitting guide](book/src/metrology/fitting.md) says what to do for each.
- `ShapeMatch::new`, `CorrMatch::new` and `MeasureEdge::new`, for tests and for results that come
  from elsewhere.
- `LaserLine::new`, `LaserSample::new` and `LaserStripe::new`, for the same.
- `metric::pose_from_matrix` makes a `Pose3` from a 4×4 matrix and refuses one that is not a
  rigid transform. Python and `import_table_calibration` read their matrices with it.
- **The laser plane of a calibration can be loaded.** `metric::io::import_laser_plane` (Python
  `load_laser_plane`) reads the laser exports of calibration-rs 1.0 to 1.6, for one camera or a rig,
  and returns what `laser_line_to_profile` needs, in millimetres. A plane in another unit or frame, or
  with the wrong sign, is an error where the export's own laser lines show it, and so is a tilted
  sensor. [From the export to a profile](docs/laser.md#from-a-calibration-export) takes ten lines.
- `import_rig_extrinsics` (Python `load_rig_extrinsics`) reads the rig exports of calibration-rs
  0.10 to 1.6 too. Tested against the export that calibration-rs publishes: points of the
  calibration target project to within 0.0002 px of where the calibration put them.
- **Python: `ConfigError`**, a `ValueError`, for a setting or an argument that no image can be
  processed with. Only the text told it from a bad image.
- The bead guide says [how far to trust a tracked line](https://github.com/VitalyVorobyev/vision-metrology/blob/v0.5.0/docs/bead.md#is-it-the-right-line), with
  a gate on the support and the path evidence together and its false-accept rate, measured on
  cracks in concrete. The lab shows the path evidence beside the support.
- The shape-matching guide says [what to do with parts that are not rigid](docs/shape-matching.md#parts-that-are-not-rigid),
  such as a tab on a panel: teach each body alone, with a mask. On can ends in the dark field that
  removed every angle error over 1° of the panel's pose, which 18% of searches had without a mask.
- **Accuracy on photographs.** [The operators on reduced photographs](docs/evidence/reduced-photographs.md)
  are measured against shifts that are known exactly: calipers, fits, trackers, shape matching,
  correlation and translation, with their bias over the subpixel phase and their gross errors.
- **Dimensions on real parts.** [Twelve dimensions of the same parts under three
  lights](docs/evidence/repeatability.md): an error of 0.11 to 0.21 px on most lengths, 3 to 17 times what noise and
  the pixel grid explain, and a stated `sigma` that is too small for half of them. The
  [guide](docs/dimensions.md#what-the-standard-deviation-covers) now gives an allowance for each kind of
  edge and says how to measure your own.
- **The lab inspects parts.** Teach a part, write a recipe with its dimensions and limits, and run it
  over the frames, in the browser and the desktop app. Each dimension and part gets Pass, Fail or
  Uncertain, or the reason why it was not measured. A part that was not found is listed as such. The
  results are a table linked to the image and a CSV file. [The lab's README](lab/README.md#inspect-parts)
  leads through one inspection with the built-in frames.
- The lab's mosaic takes the plane to composite on, and returns the ZNCC of each pair of cameras over
  their overlap. It used `z = 0` of the calibration: for a rig whose reference is a camera, that plane
  goes through the camera, and the mosaic was empty.
- **One shape search on several threads**: `ShapeMatcher::with_threads` with the new Cargo feature `rayon`,
  off by default, and `ShapeMatcher(threads=...)` in Python. The result is the same to the last bit. Four
  threads took 64% off the time on a circuit board with 43 pads, 39% in clutter and 30% on a clean frame; a
  search around a known pose gains nothing. [The guide](docs/shape-matching.md#several-threads) says when to
  use one matcher per thread instead.

### Changed

- **Shape matching takes less time, with identical results**: 27% fewer instructions on a synthetic frame, clean
  or cluttered, 40% fewer on a circuit board, 35 to 39% fewer over a range of scales and about 10% fewer around a known pose.
- **Binary morphology takes the same time at every radius.** `erode_binary`, `dilate_binary`,
  `open_binary` and `close_binary` return the same masks as before. The larger the radius was,
  the more is saved: a dilation by a disk of radius 5 takes a thirtieth of the instructions.
- `otsu_threshold` and `threshold_binary` are generic over the pixel type. In Rust an image whose
  type only these calls fixed, such as `Image::from_vec(2, 1, vec![0, 200])`, now needs it written
  out. In Python they raise `ValueError` for another dtype, as the other functions of any image
  do, and no longer `TypeError`.
- **A bad config is an error, and nothing found is a result**, in matching, segments,
  correlation and calipers, where one value could mean both:
  - `ShapeMatcher::find` and `LsdDetector::detect` returned an empty list for a NaN setting, a
    `min_score` above 1 or a range that ends before it starts, as if the part were missing.
    They return `Err(InvalidConfig)` now, and an empty list only when nothing is found.
  - `corr::find` returned an error when the template was not in the scene. It returns `None`, and
    `find_topk` an empty list.
  - `corr::displacement` returned an error when the window was not found, without the score. The
    result has the status `LowTexture`, `LowScore` or `SearchBoundary`, with the shift and the
    score there are. The lab's Motion tab shows such a pair and goes on with the next, where the
    whole sequence failed.
  - A `Caliper` with a setting or a length that no image can be measured with was accepted, and
    rejected every image. It cannot be made: the constructors, the `set_*` functions and
    `set_config` return an error, and `RejectReason::InvalidConfig` is gone. A length of 0 or
    less counts as one, also in a `MetrologyObject`, where it read as a missing part.
  - A `min_score` that no score can reach, a search `roi` of negative size and a `scale_range` of
    0 or less are errors in the same way.
  - `Caliper::measure_pairs` returned an empty list whatever the reason. It returns the
    `RejectReason` that `measure` returns.
  - `measure::diagnostics::layout` left out an object that has no place, without a word. It says
    per object where the calipers sit, or why they cannot.
  - `smooth_polyline` and `simplify_polyline_rdp` returned their input for a `sigma` or `epsilon`
    that means nothing. `match_point_scores` and `DirectionField::build` took a NaN threshold for
    one that nothing passes. All are `Err(InvalidConfig)`.
- **Python fails as Rust does.** `fit_line`, `fit_circle` and `fit_ellipse` raise `ValueError`, as
  `fit_rigid` did, where they returned `None` without a reason.
- `TranslationStatus::LowScore` tells a correlation below `min_score` from a second place that is
  as good, which stays `Ambiguous`. Both were `Ambiguous`.
- **Names say what the values are**: `caliper_half_len` and `caliper_half_width` of a
  `MetrologyObject` reach that far to *each* side, `Refinement::SingleFit` fits the pose, and
  `max_levels` is the limit of the pyramid levels everywhere. The lab uses the same names. It
  still lists the models that 0.4 stored. A stored measurement request with an old name is
  refused with a message that names the new one.
- `BeadTracker::track` takes a `Curve` and an optional mask, as `EdgeTracker::track` does.
- **One name in Rust and Python** for connected components (`label_components`), the 2-D edge
  detector (`Edge2DDetector`, `Edge2DConfig`), binary morphology (`erode_binary` and the others)
  and the projection of plane points (`plane_to_pixel`). `Edge1DDetector` has `detect`, as
  `Edge2DDetector` has.
- **`Edge1DDetector` returns an error for a config that makes no sense**, where it panicked. A NaN
  threshold is such a config, also in the laser's `edge_cfg`: it gave no edges, as if the
  signal had none.
- `LaserLine::points()` is computed from the samples. As a field it kept the old centres when a
  sample was changed.
- **The default `Refinement::SingleFit`, called `Interpolate` in 0.4, fits the pose to the scene's
  edges**, where it returned the peak of the score unless that lay more than 0.5 px off them. On a
  visible part the median error falls from 0.11 to 0.009 px in position and from 0.06° to 0.004°, and with noise of 10
  grey levels from 0.11 to 0.017 px, at the same speed. The scale is measured too, as with
  `LeastSquares`: a search with a fixed scale of 1 can return 0.9995.
  In clutter that touches the outline the median error stays at 0.2 px. Where a step runs 2 to 6 px
  outside the outline it rises from 0.024 to 0.035 px, and at a blur of σ 3 px from 0.013 to 0.033.
  Use `LeastSquares` there. `ShapeMatch::pose` includes the measured scale: see
  [how to build a rigid transform](docs/shape-matching.md#pose-and-coordinates) without it.
- **`corr` runs on corrmatch 0.3.1.** Scores and positions change a little for every search.
- **Many searches are faster, and some are slower.** In a 2048×1536 image, against 0.4.4, for a
  result that stands out:
  - With rotation, templates of 24, 31 and 48 px took 14 times less time, 96 px 10 times, and
    128 to 256 px 2.6 to 8 times. 32, 40, 64 and 95 px took about the same, up to 1.2 times as
    long, 47 px 1.2 times, and 16 to 23 px 1.2 to 1.4 times.
  - Without rotation, 24, 31 and 48 px took 5 times less, 64 and 95 px 1.4 to 2 times, and
    96 px or more 4 to 25 times. 16, 20 and 23 px took 1.3, 1.6 and 2.3 times as long, and 32,
    40 and 47 px 1.1, 1.3 and 1.8 times.
  - A result in doubt is searched twice (next item): up to 5.7 times as long as in 0.4.4 with
    rotation and 4.8 times without. A scene without the target is such a case.
- **`corr::find` and `find_topk` search a second time, with a wider beam, when the result is in
  doubt**: when it does not stand out from the next best place, is below `min_score`, or holds
  fewer matches than asked for. `CorrSearchTuning::beam_width` is `None` for that, and
  `Some(n)` for one search with exactly `n`.
- **`CorrMetric::Ssd` scores are now the negative mean squared difference per pixel**, and not
  the sum, so they no longer depend on the size of the template. Divide an old floor by the
  number of template pixels.
- `CorrSearchTuning::roi_radius` is 4 by default, and was 8. The recall below was measured with it.
- **Two matches of `corr::find_topk` closer than a quarter of the template's shorter side are one by
  default.** The distance was 6 px whatever the size, so a pattern with a shorter period now gives
  fewer matches. Set `CorrSearchTuning::min_distance`.
- The variance floor `CorrSearchTuning::min_var_i` follows the template's contrast by default.
  It was a fixed 1e-8, which hides everything in an `f32` image with a contrast under 1e-4,
  such as a height map in metres.
- **`FitConfig::max_iters` is 100 by default**, and was 20, also in Python. Of 2784 line and circle
  fits with a Tukey loss on real parts, 45 were `NotConverged` after 20 iterations, and none is
  after 100. A fit that had converged keeps its result: [evidence](docs/evidence/dimensions.md#iterations).
- `corr::displacement` uses the same engine. Its published errors with Lucas–Kanade stay the same to 0.0001 px.
  With a small search radius it takes longer than in 0.4.4: 1.5 to 2 times for a window of 200×65 px and a
  radius of 4 px. With a radius of 12 or 24 px it takes less time.
- **The laser extractor's settings are the same for every pixel type.** `prior_weight` is a
  fraction per pixel instead of a number of grey levels. With the old default, an `f32` image
  in 0 to 1 lost most of a stripe with a contrast of 20 grey levels, which is now found on every
  line.
- **The laser's score is twice the strength of the weaker edge**, where it was the sum of both.
  It is the same for a symmetric stripe. One edge of a bright area with a peak of noise beside it
  outscored a stripe: beside a parallel step of 60 grey levels, 4 to 20 px away, a stripe of 40 was found
  on under 9% of the lines and is now found on all.
- **`max_jump_px` counts from where the stripe is expected**, the last centre moved on by the
  slope of the last lines. It counted from the brightest spot of the current line, so a
  reflection twice as bright, 15 to 28 px away, took the place of the stripe on 95% of the
  lines. Now it takes none. Stripes that move by up to 25 px per line are still followed. **A step
  beyond `max_jump_px` (8 px) now gives a gap of `max_gap_scans` + 1 lines**, or leads to a reflection
  beside the stripe, where 0.4.4 followed steps of up to 25 px. Set `max_jump_px` to the largest step
  of the part.
- **Python releases the GIL while it works**: detection, matching, filters, warps,
  registration, fits, rig estimation and the other calls that take arrays. Other threads
  used to wait for the whole call. Calls on one shared object run one at a time.
- **`label_components`, `watershed` and `grow_regions` return one type, `LabelMap`**,
  which `component_stats`, `blob_features` and `boundaries` take: `u32` labels, 0 for the
  background and the ridges, regions from 1. The watershed and region growing counted from 0 and
  marked ridges with −1, so their first region was lost or their result refused when it was
  measured. In Python all three return `(labels, n)`.
- **Settings that mean nothing are errors in more places**: the thresholds of `Edge2DConfig`,
  the tolerances of `ContourSegmentConfig`, `HalfContrastConfig` and `RegionGrowConfig`, and the
  offset of `AdaptiveThreshConfig`. A NaN threshold used to give no edges, and a NaN offset an
  empty mask. `Edge2DConfig`, `ContourSegmentConfig` and `HalfContrastConfig` have a `validate`.
- **`estimate_scale_moments` returns `None` for a scene without foreground, and
  `estimate_scale_logpolar` for one without an edge.** That was an error, as if the call had been
  wrong. `find_scale_invariant` then returns no matches. An estimate is no proof of a part: with the
  default polarity a black scene is all foreground and gives one with a score of 1. Verify it with
  a search, as `find_scale_invariant` does.
- Python: `connectivity` is 4 or 8 everywhere, `adaptive_threshold` has Rust's default offset
  of 0, and `Segmenter` has the defaults of the free functions.
- Python: the `repr` of every config and result shows `None`, `8.0` and `False`, where many printed
  Rust's `Some(8.0)` and `false`.
- Python: the `repr` of a config is a call that builds the same config. Many left fields out or
  rounded them: `FitConfig(tol=1e-6)` showed `tol=0.00000`.
- **Python: a `numpy.ma` masked array raises `TypeError`.** Its mask was ignored, so the
  masked values were measured like any other.

### Fixed

- **`ShapeMatcher` could score a match too low, or lose it, with a wide `scale_step`** and a wide scale range. A
  candidate was scored past the area whose gradients had been prepared, so what was found depended on where other
  candidates lay. With a step of 0.4 it returned 250 poses in twelve test images, and now 262. The default step was
  not affected up to 5 times the taught size.
- **`ShapeSearchConfig::angle_range` was cut at ±180° with a default model.** A search over 0° to
  360° covered only 0° to 180°, and one over 160° to 200° ended at 180°. Parts at the other angles
  were not found, without a sign. A model of a full turn can now be searched over any
  range, and a range of a turn or more is every angle.
- **`ShapeMatcher::find` lost parts that were turned to a few degrees short of where the angle
  range begins**, with a range of a full turn. For the default range that is 172° to 178°. It
  returned nothing, or a wrong pose with a low score. On real frames 8% of the parts one coarse
  angle step before the beginning were lost, and with the fix 0.7%, as at any other angle. Every
  release since 0.2.0 has the fault. See
  [how often a search loses a part](docs/evidence/matching.md#real-data-how-often-a-search-loses-the-part).
- **`ShapeMatcher::find` returned nothing for clear parts when the model has few points on its
  coarsest level**, as models of a single small body or of fine lines have, **or a wrong pose, or one of
  two parts.** Such a search now tries more positions, unless one match is asked for and one scores 0.95
  or more. Of 77 real parts it lost 8 to an empty result, and now 1. Of 2572 searches of real frames
  with such models, 55 missed the part, and now 18. With two parts of fine lines in one image, one was
  missing in 59 of 400 images, and now in 1. An image without the part takes about 14% longer on
  average for such models, and `max_matches: None` up to 1.8 times as long:
  [evidence](docs/evidence/matching.md#few-points-on-the-coarsest-level).
- **`ShapeMatcher::find` reported one part twice with `max_matches: None`**, the second time turned or
  moved along itself, at a score of 0.5 to 0.7. Of 4800 synthetic parts, three in four partly hidden, 520 came
  twice, and now 31. Points of the model that lie on no edge had counted as proof of another part.
  Parts that touch, cross or are packed 2 px apart are found as before: [evidence](docs/evidence/matching.md#one-part-one-match).
- **A robust line, circle or ellipse through few points could keep an outlier and land far off**, with a small
  standard deviation, and so could a rectangle or slot with few points on a side. With a Tukey loss and 2 outliers
  among 10 points on a half circle that happened to 5.6 % of the fits, and now to 1.6 %; a line through 8 points
  with 2 outliers, 4.2 % and now 0.9 %. A rectangle with 4 points on each side and one outlier was not
  found at all in 20 % of the cases, and now always is. A few more points must be sound than the shape has
  parameters: an ellipse on two thirds of its outline with 2 outliers among 12 points still
  keeps one in 14 %, and did in 30 %.
  - It holds for up to 32 points, with a RANSAC start or without. With outliers, 1 to 7 % of the fits move, some by
    pixels.
  - Without outliers, it depends on the Tukey radius. From 3.5 times the noise on, at most 1 fit in 1000 moves by more
    than 0.05 of the noise. At twice the noise, 0.2 to 3 % of the fits through 8 to 12 points do, by up to 8 times the noise.
  - An ellipse with a form error close to the radius can also move: with three lobes of 0.2 px and a radius of
    0.3 px, the 68 % error of its longer axis is 0.12 px instead of 0.10.
  - Such a fit costs more: through 10 points 0.4 times as much as one caliper for a line and 1.3 times for a
    circle, and an ellipse through 32 points 13 times.
  - RANSAC takes the points that fit best, not the most points within `inlier_tol`.
- **`Converged` could be said of a line, circle or ellipse that would still move by up to 0.7 px** with more
  iterations, when its points lay far from the origin. The tolerance now decides wherever they lie: of 300 000 fits
  none that is `Converged` moves by more than 0.0001 px. Fits that had settled move in the last digits, and beyond
  600 px from the origin by up to 0.002 px with a robust loss. Through 500 points a circle takes 1.25
  times the instructions and a line 1.4 times.
- **The covariance of `fit_rigid` and `fit_similarity` was too small with a robust loss that cuts into the
  noise**: the standard deviations were 0.7 of the observed spread for a Tukey radius of 3.5 σ and 0.8 for
  Huber at 1 σ. They are now 0.9 to 1.05. With a Huber loss and outliers the variance was too large, 2 times for
  outliers near the noise and 16 times for far ones, and is right now. Without a loss it stays the same.
- **`fit_similarity` with RANSAC could shrink the whole model onto one scene point** when many matches ended
  there, and return a scale near 0. Such matches no longer count as a consensus. When there is no other, it is an
  error.
- **`ProfileSampler` panicked on a station far outside the image**, from about 10^17 px. It has no sample there, as
  nearer to the image.
- `boundaries` overflowed on a label map of more than 2^31 pixels.
- **`corr::find`, `find_topk` and `displacement` with `Refine::None` misplaced matches on texture
  that runs obliquely.** On [reduced photographs](docs/evidence/reduced-photographs.md) the error
  changed with the subpixel position by 0.05 to 0.10 px, and 1 to 5% of the matches were more than
  0.5 px off, at a high score. `find` now fits the template's grey values. On 16 new photographs
  the error falls from 0.062 to 0.005 px, and that of turned copies from 0.101 to 0.004 px and
  from 0.14° to 0.005°. Matches more than 0.5 px off fall from 1.9% to 0.8%, and the rest are other
  places that the search took.
  - Positions move by 0.08 px in the median on photographs of parts and 0.13 px on the fundus of the
    eye, a tenth of them by more than 0.21 and 0.37 px, and at most by 0.85. On strongly slanted texture
    they can move by over 2 px. Turned copies move by up to 1.3 px and their angles by 0.13° and
    0.11° in the median, at most by 1.3°.
  - Scores, the order of the matches and what `min_score` accepts stay the same.
- **`corr::find` and `find_topk` lost exact copies of the template, and returned another place in
  their stead with a good score.** This happened in two cases:
  - With rotation, for templates of 32, 64, 128 and 256 px: of 576 turned copies per size on
    texture that does not resemble the template, 92%, 89%, 85% and 84% were found. Now all are.
    At 24 px it is 99.8%, and was 100%. The search started on a level where such a template is only
    8 px, and its angle step moved the rim of a large template by several pixels. It now starts
    at 12 px or more, and the step follows from the template's size.
  - Where the scene repeats the template's own pattern: 36 to 83% of the upright copies were
    found, depending on the size, and 46 to 91% of the turned ones. Now it is 98% or more, and 91%
    or more.
- **A caliper smoothed over more than `sigma` when its length was not a whole number of
  steps.** Rect, arc and radial calipers spread their samples over the whole length, so these
  sit up to 1.5 times `step` apart, but `sigma`, the smoothing radius and the half-contrast
  distances were converted with `step`. A scan of 19.9 px at a step of 1 px was smoothed over
  5% more than asked, and gave another edge than a strip of the same length. Edges of a 9 px
  bar move by up to 0.017 px, mostly by less than 0.001. Amplitudes rise, on sharp edges by up to
  5% for a scan of 20 px, 10% for one of 9 px and 15% for one of 6 px, so an edge that just missed
  `threshold` can now pass it. Scans of a whole number of steps keep their results to the bit. In the bead and edge trackers the
  smoothing no longer varies from station to station, which moves edges by up to about 1e-4 px.
- **`ShapeModel::from_bytes` and `load` accepted a number beyond `f32` as infinite**, and the model
  could not be loaded again once saved. They refuse such a file, and `to_bytes` and `save`
  refuse a model with an infinite pose range.
- **The lab answered some settings that the library refuses with a server error.** Every request
  that measures, matches or detects now answers 422 with the library's reason. A fixture with a
  scale of 0, or a crop too large to render, also ended the desktop app's command with a panic.
- Python: `MetrologyModel.apply`, `explain` and `layout` ended in a Rust panic, which `except
  Exception` does not catch, for a `scale` of 0. A scale that is not finite and positive is a
  `ValueError`.
- **A `CropSpec` with an infinite `px_per_unit` ended in a Rust panic, and one with a slip of the
  decimal point asked for terabytes of memory.** A resolution that is not finite and positive, a
  rectangle that is not finite or has a negative size, and a crop of more than 2^28 pixels
  (16384 × 16384) are errors.
- The lab's desktop app averaged over 5 px either side of a caliper's axis when a request did not
  say, and the browser version over 8. Both use 8.
- **`Edge1DDetector` reported edges where there are none.** At its default thresholds of 0, a
  clean step from 20 to 200 gave 4 edges, three of them of a strength around 1e-6. An edge must
  now exceed the response to a step of 4 `f32` steps of the values around it, for example
  1e-4 grey levels at a level of 200. This also holds for calipers with a threshold of 0 and
  for the laser extractor.
- **`Map::projective` showed mirrored content beyond the horizon** when the destination crossed
  it. Those pixels now have no source and are masked, as `plane_grid_map` does it. The sign of
  the matrix therefore counts: the migration table says what to do with an estimated one.
- **`RigPoseEstimator` invented a rotation from views that see nearly the same point.** Two views
  with 0.05 px of noise gave a rotation of 49° rms at 0.1 px between them, and of 3.5° at 1 px.
  The previous step's rotation is now averaged with the measured one, weighted by
  `rotation_prior_sigma_rad` and by what the views can measure. The same views give 0.01 and
  0.1 mrad. A real rotation still comes through: of 2 rad in 400 steps, views 99 px apart miss
  8 mrad and views 30 px apart 70. The reported σ counts that such steps share their errors, 29 and
  233 mrad here. Views that measure the rotation to better than 0.3 mrad give the results they
  gave. A step that keeps the expected rotation no longer lets a grossly wrong view into the
  translation either.
- **`ComponentStats::bbox` and `BlobFeatures::bbox` were one pixel too narrow and too short.**
  Used as a region of interest, the box lost the last column and row of its region, and a single
  pixel had a box of size 0. It now counts whole pixels.
- `estimate_scale_moments` reported a `score`, the filled part of the blob's box, that was too
  high, because the box was too small: 1.0 for a disc 8 px wide, for example, where 0.8 is
  right.
- `watershed` panicked on a marker outside the image. It is an error now, and so are two markers
  on one pixel, of which the first had no region.
- `parabolic_peak_offset` and all that use it, such as `Edge1DDetector`, gave whole-pixel
  positions for signals of about 1e-12 and less. The refinement no longer depends on the
  signal's scale.
- Python: `RigPoseEstimator.estimate` gave another trajectory, without an error, when
  `accepted` was a `bool` array holding bytes other than 0 and 1, as a view of `uint8`
  data does.
- Python: the type stubs now agree with the module, which `mypy` checks: classes are
  `@final` and constructors are declared as `__new__`.
- **The lab's desktop app made colour files grey with other weights than the browser version and the
  library.** Pure red, green and blue became 54, 182 and 18 in place of 76, 150 and 29. **Values
  measured on colour files move there.** Grey files do not change. A colour image that was added
  from the clipboard or a webcam keeps the old grey until it is added again.
- **The lab measured wrong millimetres on a plane whose normal had not the length 1.** A radius of
  40 mm read 64.4 mm for a normal of length 2. The normal may now have any length, and `d` of
  `n·X + d = 0` scales with it.
- **The lab's desktop app kept the old pixels of a file that was overwritten** and opened again. It
  reads the file again.
- **The lab ignored a misspelled setting** inside `plane`, `tuning`, `measure` or `fit` of a request,
  and used the default. It refuses it.

### Security

- The lab's desktop app builds with `cookie` 0.18.4 and `url` 2.5.9, for RUSTSEC-2026-0594
  and RUSTSEC-2026-0592.

### Migration

Rows in bold run without an error and give other results.

| Before | After | Found by |
|---|---|---|
| **`find` with `max_matches: None` returned second poses on a part** | **It also drops a match when more than `max_overlap`, and more than half, of the scene edges under it belong to a better one. Fewer matches come back; raise `max_overlap` if parts that lie across each other are missing** | **nothing** |
| **`ShapeMatcher::find` for a model of fewer than 24 points on its coarsest level** | **Where it returned a match below 0.95, it can return a better one at another place, and with `max_matches: None` more parts** | **nothing** |
| `MetrologyObject { shape, .. }` with every field written out | add `corner_margin: 3.0`, or end with `..MetrologyObject::new(shape)` | the compiler |
| Python: a masked array was accepted and its mask ignored | `TypeError`; pass `a.filled(value)` or `a.data` | the exception, at run time |
| **`CorrMatch::position` and `angle` were the peak of one parabola along each axis** | fitted to the grey values; they move by about 0.1 px and 0.1°, and in rare cases by over 1 px and 1°. Teach offsets and nominal positions that were measured with the old ones again | **nothing** |
| **`displacement` with `Refine::None` returned the peak of one parabola along each axis** | the peak of a quadratic surface; shifts move by about 0.1 px, and at most by 0.76 | **nothing** |
| **`FitConfig::max_iters` was 20 by default** | 100. A fit that was `NotConverged` moves and can take up to 5 times as long. Set `max_iters: 20` for the old result | **nothing** |
| **A Tukey fit through up to 32 points could end beside its sound points** | The better of two starts is returned: fits with outliers can move by pixels, and cost up to 13 calipers each. Check a limit that was tuned on such fits | **nothing** |
| **RANSAC in `fit_line`, `fit_circle` and `fit_ellipse` kept the model with the most inliers** | The one with the smallest squared distances, cut off at `inlier_tol`; for few points over every choice of them, whatever `iters` and `seed` say | **nothing** |
| `RigidFit::cov`, `SimilarityFit::cov` | `covariance`, as in Python | the compiler |
| `RigidFit::cov` and `RigidFit::point_covariance(..)` | An `Option`, as for a similarity: `None` when the fit did not converge or a Tukey radius lies inside the noise | the compiler |
| Python: `PoseFit.covariance` of a rigid fit was always an array | `None` in these cases | an exception where it is used, or `mypy` |
| **`RigidFit::cov`, `SimilarityFit::cov` and Python `PoseFit.covariance` with a robust loss** | **Right in both directions: up to about 2 times as large where the loss cuts into the noise, and smaller with a Huber loss and outliers, down to 0.06 times** | **nothing** |
| `fit_similarity` with RANSAC when all matches end within `inlier_tol` of one point | `Error::Degenerate` (Python `ValueError`) | the error, at run time |
| `CorrSearchTuning { max_image_levels: 1, .. }` | `CorrTemplateConfig { max_levels: NonZeroUsize::new(1), .. }`; the levels belong to the template | the compiler |
| `CorrSearchTuning::nms_radius` | `min_distance: Option<usize>`, in pixels of the image; `None` is a quarter of the template's shorter side | the compiler |
| **`corr::find_topk`, also in Python, kept two matches more than 6 px apart by default** | **Matches closer than a quarter of the template's shorter side are one, so a repeated pattern gives fewer: of 159 matches of a 96 px template on a pattern with a period of 12 px, 22 are left. Set `min_distance` to 6 for the old distance** | **nothing** |
| `CorrSearchTuning::{per_angle_topk, angle_half_range_steps}`, `CorrTemplateTuning::{fill_value, precompute_coarsest}` | removed, without replacement | the compiler |
| `CorrSearchTuning { beam_width: 8, .. }` | `beam_width: Some(8)`; the default `None` repeats a doubtful search with a wider beam | the compiler |
| `CorrSearchTuning { min_var_i: 1e-8, .. }` | `min_var_i: Some(1e-8)`; the default `None` follows the template's contrast | the compiler |
| `CorrTemplateTuning { coarse_angle_step_deg: 10.0, .. }` | `coarse_angle_step_deg: Some(10.0)`; the default `None` chooses it from the template's size | the compiler |
| **`CorrSearchTuning::roi_radius` was 8 by default** (Python and Rust) | **4: each finer level searches a smaller square around a candidate. Set it to 8 for the old one** | **nothing** |
| **`CorrSearchTuning::beam_width` was 8 by default** (Python and Rust) | **A result in doubt is searched again with 256. Matches that were missed can appear, and a scene without the target takes up to 5.7 times as long. Set it to 8 for one search** | **nothing** |
| **`CorrTemplateTuning::coarse_angle_step_deg` was 10 by default** (Python and Rust) | **It follows from the template's size, so other turned copies are found than before, mostly more, and the time changes. Set it to 10 for the old step** | **nothing** |
| `CorrSearchTuning::min_var_i` was 1e-8 by default (Python and Rust) | It follows from the template's contrast. In the `u8` images that 0.4.4 took, both skip only windows that are uniform or nearly so | nothing |
| `DisplacementConfig { min_score: 0.5, .. }`, `TranslationConfig { min_score: 0.5, .. }` | `min_score: Some(0.5)`, or `None` for no floor | the compiler |
| `min_score: f32::NEG_INFINITY` for no floor in `CorrConfig` and `DisplacementConfig` | `None`; an infinite floor is `Error::InvalidConfig` | the compiler, for `DisplacementConfig`; else the error |
| **`min_score` with `CorrMetric::Ssd`** | **divide it by the number of template pixels** | **nothing** |
| **A `min_score` close to the scores of your matches** | **check it: scores shift slightly** | **nothing** |
| Python: `max_levels=0`, which meant the default | `None`; 0 raises `ValueError` | the exception, at run time |
| Python: `CorrSearchTuning(4)`, whose first argument was `max_image_levels` | the arguments are keyword-only: `CorrTemplateConfig(max_levels=4)` | the exception, at run time |
| Python: `CorrSearchTuning(max_image_levels=…)` and the other removed names | as above | the exception, at run time |
| **`ProfileConfig::sigma` of a rect, arc or radial caliper was multiplied by the real sample spacing over `step`** | It is in pixels. When the scan's length is not a whole number of steps, edges move by up to 0.02 px and **amplitudes rise**, by up to 5% at 20 px and 15% at 6 px. Check a `threshold` that is close to the amplitudes you get: weak edges can pass it now | nothing |
| **`EdgeSelect::Strongest` took the last of equally strong edges** | It takes the first along the scan, as `StrongestInOrder` does | nothing |
| **`Edge1DDetector` with thresholds of 0 reported rounding as edges** | It reports none; positions and strengths of real edges stay | nothing |
| **`LaserExtractTuning::prior_weight` in grey levels per pixel, default 0.2** (Python and Rust) | A fraction per pixel, default 0.02: `score = strength / (1 + prior_weight · distance)`, and 8 times that for a faint stripe that is being followed. It no longer counts when the whole line is searched: the strongest pair wins. Remove a value that you scaled to the pixel type | nothing |
| **The laser's `min_score` of 0 rejected faint pairs far from the bright spot through the penalty** | It rejects none. Set `min_lead` to 3 where lines without a stripe must stay empty | nothing |
| **The laser's score was the sum of the two edge strengths** | It is twice the weaker one, so it falls where the edges differ. Lower a `min_score` that barely passes such a stripe | nothing |
| `LaserSample::{center, width, score, left, right, valid}`, with a guessed centre where `valid` was false | `LaserSample::stripe`, an `Option<LaserStripe>` with the first five | the compiler |
| Python: `LaserSample.center` and the other values of a line without a stripe were a guess, 0 or NaN | They are `None`. Check `valid` first | nothing until they are used |
| **A laser stripe that steps by more than `max_jump_px` within `roi_half_width` was followed** | Raise `max_jump_px` to the largest step | nothing |
| Python: `LaserExtractor(sigma)` and `LaserExtractor.set_sigma(sigma)`, which every call replaced by `config.sigma` | `LaserExtractor()` and `LaserExtractConfig(sigma=…)` | the exception, at run time |
| `LaserExtractTuning { … }` with every field named | Add `min_lead`, or end with `..Default::default()` | the compiler |
| `LaserExtractConfig` with a NaN `min_score`, width or `max_jump_px`, or a negative width, `max_jump_px` or `prior_weight` | `Error::InvalidConfig` (Python `ValueError`) | the error, at run time |
| **`Map::projective` mapped both sides of the homography's horizon** | It maps the side where `h20·x + h21·y + h22` is positive. Negate an estimated matrix whose sum is negative at a visible pixel, or the map is empty there | nothing |
| **`RigPoseEstimator` measured the rotation from any two views** | Views that measure it worse than about 0.3 of `rotation_prior_sigma_rad`, 1e-3 rad by default, are averaged with the previous step's rotation. The pose follows a steady rotation, and the reported σ of rotation and pose is larger over such steps. With `RotationHold::Zero` a real rotation is drawn towards none: use `Previous`, the default, where the substrate turns | nothing |
| **`Refinement::Interpolate`, the default, returned the peak of the score** | It is called `SingleFit` and returns the pose fitted to the scene's edges. Positions move by up to 0.3 px, a fixed scale range returns the measured scale, such as 0.9995, and the score is the one at that pose, mostly a little lower. Lower a `min_score` that barely passes your parts | nothing |
| `corr::Displacement { shift, score }` as a literal or an exhaustive pattern | Not constructible, and `..` in a pattern | the compiler |
| **`corr::displacement` accepted a shift along a straight edge, or on texture too weak for the noise** | **the status is `NotFixed`, `"not_fixed"` in Python. To measure across an edge parallel to an axis, set the search radius along it to 0** | **nothing** |
| `displacement(..)?.shift` and `.score` | Both are an `Option`, `None` with `LowTexture`. Check that `status` is `Accepted` before using `shift` | the compiler |
| `corr::displacement` returned `Err(Degenerate)` for a score below `min_score` and for a better match outside the search radius | `Ok` with the status `LowScore` or `SearchBoundary`, and a shift that is not a measurement. Check `status` | the compiler, where `shift` is used |
| **Python: `displacement` raised `ValueError` for these** | **`status` is `"low_texture"`, `"low_score"` or `"search_boundary"`. `dx` and `dy` are then `None` or not a measurement: check `status`** | **nothing** |
| `corr::find(..)?` | `corr::find(..)?` is an `Option`; `None` when no place reaches `min_score` | the compiler |
| **`corr::find_topk` returned `Err(Degenerate)` when nothing was found** | **`Ok` with an empty list** | **nothing** |
| Python: `find` raised `ValueError` when nothing was found | It returns `None` | an `AttributeError` at run time, or `mypy` |
| **Python: `find_topk` raised `ValueError` when nothing was found** | **It returns an empty list** | **nothing** |
| **`TranslationStatus::Ambiguous`, Python `"ambiguous"`, for a score below `min_score`** | **`LowScore`, `"low_score"`** | **nothing** |
| `ShapeMatcher::find(..)`, `LsdDetector::detect(..)` | Add `?`. A NaN, a `min_score` outside [0, 1], a `proposal_min_score` outside [0, `min_score`], a range that ends before it starts and `n_bins: 0` are `InvalidConfig` | the compiler |
| `ShapeSearchConfig { max_overlap: -0.1, .. }` or a negative `tuning.coarse_score_factor`, also in Python, which found the part | `Error::InvalidConfig`: use 0 | the error, at run time |
| `ShapeSearchConfig` with a `roi` of negative width or height, or a `scale_range` that ends at 0 or below, which found nothing | `Error::InvalidConfig` | the error, at run time |
| `corr::find`, `find_topk` and `displacement` with a `min_score` that no score reaches: above 1 or below -1 for `Zncc`, above 0 for `Ssd` | `Error::InvalidConfig`; `None` for no floor | the error, at run time |
| Python: `ShapeMatcher.find` and `LsdDetector.detect` returned `[]` for such a config | `ValueError` | the exception, at run time |
| `ShapeSearchConfig { min_score: 0.7, .. }` | `min_score: Some(0.7)`, or `None` for no floor | the compiler |
| **Python: `ShapeSearchConfig(min_score=None)` meant the default, 0.5** | **It means no floor. Leave the argument out for the default** | **nothing** |
| **Python: `ShapeModelConfig(max_points=None)` meant the default, 512** | **It means no limit, as the attribute did. Leave the argument out for the default** | **nothing** |
| `ShapeModelTuning::num_levels`, Python `ShapeModelConfig(num_levels=…)` | `max_levels`. `ShapeModel::num_levels()` keeps its name: it is what the model has | the compiler; an exception in Python |
| Python: `ShapeModelConfig(num_levels=0)`, which meant automatic | `max_levels=None`; 0 raises `ValueError` | the exception, at run time |
| `Refinement::Interpolate`, Python and npm `"interpolate"` | `Refinement::SingleFit`, `"single_fit"`; still the default | the compiler; an exception in Python and npm |
| `ShapeMatch { .. }`, `CorrMatch { .. }`, `MeasureEdge { .. }` as a literal | `ShapeMatch::new(pose, position, score, support, level)`, `CorrMatch::new(position, angle, score)`, `MeasureEdge::new(p, t, amplitude, polarity)` | the compiler |
| `Fit { .. }`, `RigidFit { .. }`, `SimilarityFit { .. }`, `LineSegment2f { .. }` as a literal | only the library builds them; `Fit::known` makes a line or a circle | the compiler |
| `ShapeMatch`, `CorrMatch`, `Fit`, `RigidFit`, `SimilarityFit`, `LineSegment2f`, `MetrologyResult`, `MeasureEdge`, `MeasurePair`, `CaliperTrace`, `ObjectTrace`, `CaliperDiagnostics`, `CaliperPlacement`, `LaserProfilePoint` and `LaserProfileSample` in an exhaustive pattern | Add `..`: they can gain a field without a break from now on | the compiler |
| `ShapeModel::from_bytes` or `load` of a file with a number beyond `f32`; `to_bytes` or `save` of a model taught with an infinite `angle_range` or `scale_range` | `Err(InvalidConfig)`: teach with finite ranges | the error, at run time |
| `Caliper::rect(..)`, `arc`, `radial`, `strip` | Add `?` | the compiler |
| **`Caliper::set_rect(..)`, `set_arc`, `set_radial`, `set_strip`, `set_config`** | **Add `?`. After an error the caliper is as it was, so without the check it measures at the old place** | the `unused_must_use` warning |
| `Caliper` with a negative or zero length, radius or arc extent, which gave `ProfileTooShort` for every image | `Error::InvalidConfig` from the constructor and `set_*` | the error, at run time |
| `MetrologyModel::apply` and `layout` of an object with such a length: `InsufficientData`, or `Degenerate` for a line of zero length | `Error::InvalidConfig` | a `match` on the error |
| `CropSpec::output_size`, `ShapeMatch::model_frame_map`, `ShapeModel::reference_frame_map` returned the value | a `Result`: add `?` | the compiler |
| `RejectReason::InvalidConfig` | removed: such a caliper cannot be made | the compiler |
| Python: `measure` raised `MeasureRejected("invalid_config")` | the constructor and `move_to_*` raise `ValueError` | the exception, at run time |
| `caliper.measure_pairs(..)` as a slice | `Result<&[MeasurePair], RejectReason>`; `unwrap_or_default()` is the old behaviour | the compiler |
| Python: `measure_pairs` returned `[]` when there was no edge | `MeasureRejected`; `[]` still when no two edges form a pair | the exception, at run time |
| `MetrologyObject::{caliper_len, caliper_width}`, also in Python | `caliper_half_len`, `caliper_half_width`; the values stay | the compiler; an exception in Python |
| `BeadTracker::track(img, &points)` | `track(img, &Curve::open(points)?, None)` | the compiler |
| `BeadTracker::track_with_mask(img, &points, mask)` | `track(img, &curve, mask)` | the compiler |
| `diagnostics::explain_bead(tracker, img, &points)`, `explain_bead_with_mask` | `explain_bead(tracker, img, &curve, mask)` | the compiler |
| Python: `fit_line`, `fit_circle`, `fit_ellipse` and `Fitter.fit_*` returned `None` for points that fix no shape | `ValueError` | the exception, at run time |
| `fit_*` with a `RansacConfig` of `iters: 0` or a negative or NaN `inlier_tol` returned `Err(Degenerate)` | `Err(InvalidConfig)` | a `match` on the error |
| Python: `derivative="dog"`, `"smooth_central"` | `"derivative_of_gaussian"`, `"smooth_then_central"`, as in the npm package | the exception, at run time |
| Lab: `caliper_len`, `caliper_width` and `num_levels` in a request, and `refinement: "interpolate"` | `caliper_half_len`, `caliper_half_width`, `max_levels`, `"single_fit"`. The values stay. A model stored by 0.4 loads as it is | the answer: 422 in the browser version, an error in the desktop app, with the new name |
| **Lab, desktop app: values measured on colour files** | **They move: the grey is now the library's luma, as in the browser version** | **nothing** |
| **Lab, desktop app: a request that names no caliper width averaged over 5 px to each side** | **8 px, as in the browser version. Name `caliper_half_width` to keep 5** | **nothing** |
| **Lab: millimetres on a plane whose normal had not the length 1** | **They change: with a normal of length 2, a radius of 40 mm read 64.4 mm** | **nothing** |
| **Lab, desktop app: a file that was overwritten and opened again was measured on its old pixels** | **It is measured as it is now** | **nothing** |
| Lab: an unknown field in `plane`, `tuning`, `measure` or `fit` of a request, which was ignored | remove it or correct its name | the answer: 422 in the browser version, an error in the desktop app |
| Lab: `/api/displacement` answered 422 when a window was not found | the pair has a `status`, and `dx`, `dy` and `score` can be `null` | the `status` |
| `segment::CcLabel { label_map, num_labels }` | `LabelMap`: `labels()` or `into_labels()`, and `count()`. `LabelMap::new(image)` wraps your own labels and counts up to the largest | the compiler |
| `watershed` and `grow_regions` returned `Image<i32>`, regions from 0 and −1 between them | `Result<LabelMap, Error>`, regions from 1 and 0 between them. Marker `i` has label `i + 1` | the compiler |
| **Comparing those labels with numbers, such as `label >= 0` or `label == i`** | **`label > 0`, `label == i + 1`** | **nothing, once the types fit** |
| **`grow_regions` left gaps in the numbers of the regions where it dropped small ones** | **1 to `count()` without gaps** | **nothing** |
| Python: `labels = watershed(…)`, `labels = grow_regions(…)` | `labels, n = …`. Drop a shift of the labels by 1 before `component_stats` | the exception at the first use as an array |
| Python: `watershed(gradient=…)` | `watershed(relief=…)` | the exception, at run time |
| `contour::Connectivity` | `vision_metrology::Connectivity` or `vm_primitives::raster::Connectivity` | the compiler |
| **`ComponentStats::bbox`, `BlobFeatures::bbox`: `width` and `height` were the last column or row minus the first** | **One more: they count pixels. Remove a `+ 1` of your own** | **nothing** |
| `Ellipse2f::contains(p, tol)` | `is_near_boundary(p, tol)`; `contains(p)` is true inside | the compiler |
| `edge::{best_edge_pair, EdgePairConfig, EdgePair1D}` | removed: use `Caliper::measure_pairs`, or `laser::LaserExtractor` for a stripe | the compiler |
| `DoGKernel1D`, `TiledField`, `DirectionField::begin_tiled_f32` | internal: they still compile, but are not documented and can change in any release. Use `Edge1DDetector` and `DirectionField::build` | nothing |
| `Edge2DDetector::{detect, detect_with_gradients}`, `LevelCrossing1D::half_contrast`, `adaptive_threshold`, `build_graph_from_detector_output`, `segment_polyline`, `segment_contour_edge` returned the value | a `Result`: `Error::InvalidConfig` for a NaN or negative setting, add `?` | the compiler |
| `Caliper` with `Locate::HalfContrast` and a negative distance or contrast, or a far flank nearer than the near one | `Error::InvalidConfig` from the constructor and `set_config` | the error, at run time |
| `estimate_scale_moments`, `estimate_scale_logpolar` returned `Result<ScaleEstimate, Error>` | `Result<Option<ScaleEstimate>, Error>`; in Python `None` in place of a `ValueError` | the compiler; in Python the exception on `None` |
| **`ScaleEstimate::score` of `estimate_scale_moments`** | **Lower, by a fifth for a disc 9 px wide and by 2% for one of 100 px: check a floor of your own** | **nothing** |
| `LogPolarScaleConfig { angle_margin: Some(-0.1), .. }`, which meant 0 | `Error::InvalidConfig` | the error, at run time |
| Struct literals of `EdgePeak`, `Edgel`, `LevelEdge` | `EdgePeak::new`, `Edgel::new`, `LevelEdge::new` | the compiler |
| Struct literals of `ProfileSample`, `GradientBuffers`, `Node`, `GraphEdge`, `ContourGraph`, `LineSegmentPrimitive`, `ArcPrimitive`, `CurveFrames`, `CurvePoint`, `NearestPoint`, `OffsetCurve`, `OffsetDefect`, `ScaleEstimate`, `ComponentStats`, `BlobFeatures`, `MinAreaRect`, `BoundaryLoop`, `IsoContour` | only the library builds them. An exhaustive pattern of these or of the row above needs `..` | the compiler |
| **Python: `adaptive_threshold(image)` subtracted an offset of 5** | **It subtracts 0, as in Rust: pass `offset=5.0`** | **nothing** |
| Python: `Edge1DDetector(sigma)`, `Edge1DDetector.set_sigma` | removed, they had no effect: `Edge1DConfig(sigma=…)` | the exception, at run time |
| Python: `connectivity="c4"`, `"c8"` or `None` in `build_contour_graph` and `build_graph_from_edgels`, and `None` in `Segmenter` | `4` or `8`, or leave it out for the default of 8 | the exception, at run time |
| `watershed` with two markers on one pixel, of which one was lost | `Error::InvalidConfig`: remove duplicates | the error, at run time |
| `ContourSegmentConfig { max_arc_dev: -1.0, .. }` for no arcs | `max_arc_radius: 0.0`; a negative tolerance is `Error::InvalidConfig` | the error, at run time |
| **Edges and peaks of signals of about 1e-12 and less lay on whole samples** | **They have subpixel positions, up to half a sample away** | **nothing** |
| `Edge1DDetector::detect_in`, `detect_in_ref`, `smooth_in_ref`, which panicked for a bad config | `detect`, `detect_ref`, `smooth_ref`, each a `Result`: add `?` | the compiler |
| `Edge1DDetector::set_sigma`, `LaserExtractor::set_sigma` | removed, every call replaced it by the `sigma` of its config | the compiler |
| `Edge1DConfig` with a NaN `pos_thresh` or `neg_thresh`, also as the laser's `edge_cfg`, which found no edge of that polarity | `Error::InvalidConfig`; `f32::INFINITY` for no such edge | the error, at run time |
| `LevelCrossing1D::end_levels` returned the levels and panicked for an empty signal | a `Result`: add `?` | the compiler |
| `line.points` of a `LaserLine` | `line.points()`, a new `Vec` for each call | the compiler |
| `LaserLine { .. }`, `LaserSample { .. }` as a literal | `LaserLine::new(axis, samples)`, `LaserSample::new(scan_i, stripe)` with `LaserStripe::new(center, left, right, score)`. An exhaustive pattern needs `..` | the compiler |
| `segment::label_connected_components` | `segment::label_components`, as in Python | the compiler |
| Python: `EdgeDetector`, `EdgeConfig` | `Edge2DDetector`, `Edge2DConfig` | the exception, at run time |
| Python: `erode`, `dilate`, `open`, `close`, `thin` | `erode_binary`, `dilate_binary`, `open_binary`, `close_binary`, `thin_binary` | the exception, at run time |
| Python: `project_plane_points` | `plane_to_pixel` | the exception, at run time |
| Python: `BoundaryLoop.clipped` | `is_clipped` | the exception, at run time |
| `measure::diagnostics::layout` returned one list of placements, and left out an object that has no place | one `Result` per object, a list or the reason. `layout(..).into_iter().flatten().flatten()` is the old list | the compiler |
| Python: `MetrologyModel.layout`, the same | a list per object, or a `MetrologyError`: `[p for o in model.layout(x, y) if isinstance(o, list) for p in o]` is the old list | the exception, at the first use of a placement |
| `contour::{smooth_polyline, simplify_polyline_rdp}` returned the points, or every index | a `Result`: add `?`. A `sigma` that is not positive, or an `epsilon` that is not finite and positive, is `Error::InvalidConfig`; to change nothing, do not call them | the compiler |
| Python: `smooth_polyline` or `simplify_polyline_rdp` with a `sigma` that is not positive, or an `epsilon` that is not finite and positive, which returned the input | `ConfigError` | the exception, at run time |
| `matching::diagnostics::match_point_scores` returned the scores, all 0 for a NaN contrast or a pose that is not finite | a `Result`: add `?` | the compiler |
| `DirectionField::{build, build_image_f32}` returned nothing, and a NaN `min_mag` left no direction | a `Result`: add `?` | a warning of the compiler |
| Python: `Segmenter.component_stats` and `Segmenter.blob_features` with `min_area=None` | leave it out, or pass 1 | the exception, at run time |
| `segment::{otsu_threshold, threshold_binary}` on an image whose pixel type only that call fixed | write the type out: `Image::<u8>::from_vec(..)` | the compiler |
| Python: `otsu_threshold` or `threshold_binary` on another dtype than `uint8` raised `TypeError` | `uint16` and `float32` work, the rest raise `ValueError` | the exception, at run time |
| Python: parsing the `repr` of a config or a boundary | `None`, `8.0` and `False` in place of `None`, `Some(8.0)` and `false`; a config shows every field, unrounded | your parser |

## [0.4.4] – 2026-12-23

This release corrects results that were wrong without an error. Results change where an entry
says so; no signature changes.

### Added

- `Edge1DConfig::validate` reports a smoothing that no kernel can be built for.
- Python: coordinate arguments accept `float64` as well as `float32`, so the output of
  `pixel_to_plane` goes straight into `fit_circle` and the other fits. It is rounded to
  `float32`; a finite value too large for that raises `ValueError`.
- Python: `MetrologyResult.inliers` lists the caliper edges that the fit used, as indices into
  `hits`.

### Changed

- **Settings that mean nothing are now refused.** These used to be accepted. The entries under
  "Fixed" say what they did.

  | Setting | Refused | Result |
  |---|---|---|
  | `FitConfig::loss` | a NaN or negative constant; 0 for Tukey | `Error::InvalidConfig` |
  | `FitConfig::tol` | NaN | `Error::InvalidConfig` |
  | `CorrConfig::min_score` | NaN or +∞ | `Error::InvalidConfig` |
  | `DisplacementConfig::min_score` | NaN | `Error::InvalidConfig` |
  | `ShapeModelConfig`: `origin`, `reference_angle` | NaN or infinite | `Error::InvalidConfig` |
  | `ShapeModelConfig`: `angle_range`, `scale_range`, `min_contrast` | NaN | `Error::InvalidConfig` |
  | Points of a shape model | NaN or infinite | `Error::Degenerate` |
  | `Caliper` geometry | NaN or infinite; a negative `half_width`; more than 4 million samples | `RejectReason::InvalidConfig` |
  | `ProfileConfig`: `sigma`, `radius_px` | NaN or infinite; a kernel that reaches more than 65 536 samples to a side | `RejectReason::InvalidConfig` |
  | `LaserExtractConfig`: `sigma`, `prior_weight` | NaN or infinite; a `sigma` that is not positive | `Error::InvalidConfig` |
  | `Caliper` thresholds, `step` and `Locate` settings | NaN | `RejectReason::InvalidConfig` |
  | `ShapeSearchConfig`, `LsdConfig` | NaN | no matches, no segments |

  In Python an `Error` is a `ValueError`, and `RejectReason::InvalidConfig` is
  `"invalid_config"`.

### Fixed

- **`corr::find` and `find_topk` lost good matches, and most of them with small templates**, for
  two reasons. A `min_score` also applied to the coarse levels of the search, where a perfect match
  scores lower, so a floor of 0.8 could reject an exact copy that scores 1.0. It now applies to
  the reported score only. And the search started at a level where the template was under 8 px
  and looked like anything else. It now starts where the template is 8 px or more
  (corrmatch 0.2.6). On synthetic texture without rotation, of the copies that score above a
  floor of 0.5 to 0.95, 95% are found instead of 32%. In 640×480 images, a 31 px template with
  rotation was found in 8 of 8 cases instead of 1.
  - **These searches now take longer, also without a floor, and no setting brings the old speed
    back:** it was fast because it missed most matches. In a 2048×1536 image, a 31 px template
    with rotation takes about 7 s instead of 24 ms, and a 16 px one 2 s instead of 0.1 s.
    Without rotation, 31 px and the best 5 above 0.5 take 0.26 to 1.2 s instead of 7 to 16 ms.
  - **Affected sizes** (the shorter side): with rotation all templates under 256 px, without it
    those under 64 px. The time drops at 16, 32, 64 and 128 px, where the search can start one
    level coarser: 31 px is the slowest above 16 px, and 32 px is 7 times faster. From 256 px on
    the search starts where it did.
  - **What helps:** search a crop, or teach a larger template. For the 31 px template with
    rotation, a crop of 256×256 px was 70 times faster than the whole 2048×1536 image, and a
    64 px template 30 times.
  - Rotated templates of some sizes, such as 24 and 48 px, were refused as degenerate and now
    work.
  - Matches can still be lost: where the scene resembles the template, and with rotation for
    sizes such as 64 and 128 px, whose coarsest level is only 8 px. The documentation of `find`
    says when, and which `max_image_levels` finds them.
- **`corr::displacement` changed slightly**, because its search uses the same engine: by up to
  0.011 px with `Refine::None` and 0.00002 px with Lucas-Kanade, and its scores by up to 0.03.
  Some windows that used to fail now give a shift.
- **Millimetres near the corners of a wide-angle image were wrong.** With strong barrel
  distortion, `undistort_pixel`, `pixel_to_plane`, `Curve::to_plane` and
  `laser_line_to_profile` stopped before they had an answer. For `k1 = −0.35`, `k2 = 0.12` and
  a focal length of 600 px on a 1280×1024 image, 7% of the pixels were more than 0.1 mm off on
  a plane at 500 mm, and the corner read (−454, −364) mm instead of (−614, −491). They now
  solve the lens model fully. A pixel that the model cannot place has no result: `None` or
  NaN, an error from `Curve::to_plane`, and the new reason `OutsideLensView`
  (`"outside_lens_view"`) in a laser profile. For other lenses results change by rounding only.
- **Points far outside the view appeared inside the image.** Past some angle a calibrated
  distortion folds back, so `plane_to_pixel`, `distort_pixel`, `plane_grid_map` and
  `undistort_map` returned real pixels for points no camera sees, and a mosaic could prefer
  them to the camera that does see the point. Such points are now not visible: `None`, NaN or
  an empty map pixel. Projections before the fold are unchanged, to the bit.
- **The lab could not make a mosaic from a camera whose lens model covers none of the image
  border**, such as a strong barrel lens, not even with an explicit grid. Where the model
  covered a part of the border, the fitted grid could leave out most of the view. A full grid
  is now used as given, and without one the grid holds all that the model covers. The
  message for a plane that no camera sees names the grid fields to set.
- **The documentation called `Contrast::FractionOfRange(0.1)` a safe setting.** For teaching a
  shape model it worked on 23% of 314 images. No value suits every part and light; the
  [shape matching guide](docs/shape-matching.md#getting-a-clean-model) now says how to choose
  one, and that the search needs only a low one.
- **`RigPoseEstimator::smooth` rejected good steps after the motion changed.** When a
  substrate stopped, started or turned suddenly, the gate kept rejecting correct steps and the
  smoothed path ran on at the old speed: 3 mm per frame for 40 frames and then 40 at rest gave
  172.5 mm instead of 120. A wrong first step made it reject the 29 good ones after it. In a
  stop-and-go motion every move was lost: 0, 0 and 3 mm per frame ended 81 mm off after 81
  frames. The gate still rejects a single wrong step, and two that disagree with each other.
  Two that agree within ten steps, or three or more in a row, now count as motion: they are
  used, and their `gated` marks are cleared. Wrong steps of that kind therefore pass, as
  without a gate. A move that comes back less often than every ten steps is still lost. A
  steady acceleration above the gate can still lose a step or two: a simulated ramp of 0.6 mm
  per step ended 1.1 mm off, against 0.8 mm unsmoothed. Set `motion_noise` to match the
  motion.
- **`import_rig_extrinsics` accepted cameras that cannot be used.** A zero quaternion gave a
  pose of NaN, and a quaternion that is not of unit length, a translation too large for `f32`
  and a zero focal length passed. The tilt of a Scheimpflug sensor was dropped, which moves a
  point by about 1.2 mm at 5 degrees and 100 mm from the axis. Each is now an error that names
  the camera; a tilt up to 1e-6 rad passes as flat. The message for another layout says which
  `calibration-rs` versions can be read: 0.7 to 0.9.
- `import_table_calibration` accepted a zero or a transposed camera matrix. It now names the
  camera and refuses.
- The lab's browser server failed with an internal error on some damaged calibration files, such
  as one that lists different cameras under `intrinsic` and `extrinsic`. It now refuses them
  with a message, as the desktop app does.
- The lab measured with a tilted sensor as if it were flat, on a plane without a direction, and
  with a camera whose rotation or camera matrix is not one, whose focal length is zero or that
  holds a value that is not finite. Both apps now refuse them with the reason; a rig stays
  usable through its other cameras.
- **`ShapeMatcher` misplaced a part that was partly covered or cut by the frame**, by 1 to 5 px
  at scores above 0.8. It hit the default `Refinement::Interpolate` almost always and
  `LeastSquares` in up to 9 scenes of 10. On a synthetic L-shape with 10 px of an arm covered,
  the median error falls from 2.2 to 0.02 px (`Interpolate`) and from 1.7 to 0.007 px
  (`LeastSquares`). A few poses that used to be lost are found. Fully visible parts keep their
  position and score, and a search takes up to about 4% longer.
  **Check your `min_score` if parts can be hidden.** The misplaced poses scored too high: the
  correct one scores up to 0.23 lower with 15% of the outline hidden, and up to 0.29 lower with
  30%. It scores close to the visible share of the outline, so a high `min_score` now rejects
  parts that it used to report in the wrong place. Set it a little below the smallest visible
  share you want to find.
  A long thin bar with a covered end can still be placed wrongly along its length, now with a
  scale up to 10% outside the search range, where it was about 2.5%.
- **`LeastSquares` was off by up to 0.7 px on a part whose edge touches the frame.** Edges
  within about 3 px of the frame no longer take part in the fit.
- **Discs and other round parts came back with a wrong scale**, up to 5% off at a radius of
  20 px and 12% at 8 px, with either refinement and also with the scale fixed at 1. The radius
  is now right to 0.05 px, or to 0.5 px with `Interpolate` over a range of scales.
- **One infinite pixel in an `f32` image could hide a part from `ShapeMatcher`**, and any
  part at all with `Contrast::FractionOfRange`. It now costs no more than a NaN pixel: the
  model points next to it. `DirectionField` no longer holds NaN directions.
- **`corr::displacement` was moved by a change of brightness between the frames.** Its default
  refinement compared raw grey values. A shift of (2.3, −1.6) px in a 24 px window came out
  0.44 px off after 10 grey levels were added and 0.89 px off after a gain of 1.2, more
  iterations made it worse, and `score` stayed at 0.996. The refinement now fits a gain and an
  offset, and the same cases are within 0.03 px. Each iteration also moved only 1/32 of the
  way: at unchanged brightness the worst bias of the default setting falls from 0.020 to
  0.006 px. Results change with `Refine::LucasKanade`, the default. If the refinement would move more than 1 px, the correlation peak is returned. A steep
  brightness ramp across the window moves the shift more than before: 60 grey levels over
  24 px give an rms error of 0.17 px, up from 0.10.
- **`corr::displacement` returned a shift for content that moved past the search radius.** With
  `search` 12, a true shift of 13 px returned 12.09 px with a score of 0.947. It is now
  `Error::Degenerate` (`ValueError` in Python), as for a low score: raise `search` to the
  largest motion you expect. Shifts within half a pixel of the radius are now measured to
  subpixel accuracy: 11.6 px used to return 11.96 px. A window that shows only a straight edge
  or bead now often fails, because nothing fixes the shift along it. Use a window with texture
  in both directions, or set the search radius along the edge to 0.
- `corr::displacement` accepts any search radius: one larger than the image searches the whole
  image. A huge one used to overflow. An axis with radius 0 keeps a shift of exactly 0.
- The documentation of `corr::displacement` now states that content which leaves the image can
  still return a wrong shift with a high score. Keep the window `search` pixels from the edges.
- **A shape model with a point, `origin` or `reference_angle` that is not finite was built with
  NaN points** and matched nothing. Every constructor of `ShapeModel` now returns
  `Error::Degenerate` for a point and `Error::InvalidConfig` for a setting, also for a NaN in
  `angle_range`, `scale_range` or `min_contrast` (`ValueError` in Python). An infinite end of a
  range is still no limit.
- **One infinite pixel changed the line segments of the whole image** in `LsdDetector`, also
  far away from it. It now affects only the segments that touch it, as a NaN pixel does.
- **The fits accepted a robust loss with a NaN or negative constant** and took it as 1e-6 px, so
  that a Tukey line could rest on 2 of 40 points. `fit_line`, `fit_circle`, `fit_ellipse`,
  `fit_rigid` and `fit_similarity` now return `Error::InvalidConfig`, also for a Tukey constant
  of 0. A Huber constant of 0 minimises the sum of the distances, as before. Python already
  raised `ValueError`. A NaN `FitConfig::tol` is an error too.
- **A NaN threshold let everything pass.** `Caliper::measure` now rejects it with the new
  `RejectReason::InvalidConfig` (`"invalid_config"` in Python), and `corr::displacement` returns
  `Error::InvalidConfig`. `Caliper::measure_pairs`, `ShapeMatcher::find` and
  `LsdDetector::detect` return no `Result`, so their result is empty.
- **A caliper with a negative or NaN `half_width` measured along a single line.** It is now
  rejected with `RejectReason::InvalidConfig`. 0 still means a single line.
- **`simplify_polyline_rdp` lost most points when the first or last one was NaN or infinite**,
  2 of 100 instead of 33 in one case. Such a point is now kept wherever it is, and the
  stretches before and after it are simplified each on its own.
- Values that are infinite or very large no longer panic: caliper lengths, `ProfileConfig::sigma`
  (`RejectReason::InvalidConfig`), `ContourSegmentConfig::smooth_sigma` (the widest stride), the
  matcher's `scale_step` and the coordinates of `sample_bilinear` and
  `sample_nearest` (the border).
- **The laser followed noise after a step.** When the stripe moved out of the search window, a
  scan could report noise as valid samples and stay there to the end: always possible with
  `ScanAxis::Cols` and `ColAccess::Gather`, and at low contrast with every scan. It now finds
  the stripe again after `max_gap_scans` lines, from a contrast of about 6 times the noise. In
  8-bit scenes with noise of 1 grey level and steps of 40 to 100 px, the wrong lines of 200 fall
  from 86 (gathered) and 40 (rows) to none.
- **The laser gave different lines for rows, `ColAccess::Gather` and `ColAccess::Transposed`.**
  All three now give identical samples. Row and transposed scans no longer lose the stripe to
  a brighter reflection outside `roi_half_width`, up to about 30 times as strong. Beside a
  stronger one a gathered scan can now lose it too. A gathered scan searches the whole first
  line, not only around its brightest spot. Row scans are over ten times as fast. Gathered
  scans take up to 1.2 times as long on a clean image, and several times as long beside a wide
  bright area when the stripe is faint.
- **`CenterSmoothing::Median` shifted the ends of a sloping stripe**, by 2.4 px at a slope of
  0.8 px per line with a `half_window` of 5. The window now shrinks towards the ends of a run,
  so its first and last samples are not smoothed.
- **`SubpixRefine::Centroid` counted the opposite edge.** An 8 px bar read 6.7 px wide at a
  radius of 6. The centroid now stops where the response changes sign, and is as exact at the
  end of a long signal as at its start. The gain is for bars from about 6 to 8 px. Narrower ones
  read too wide, and with a radius of 3 often by more than before: use `Parabolic3` for them.
- A `sigma` that is not finite and positive in the laser config panicked. It is now
  `Error::InvalidConfig`, and `ValueError` in Python, also for `Edge1DDetector`. Very large
  windows (`roi_half_width`, `half_window`, a centroid's `radius`) no longer panic either. A
  `prior_weight` that is not finite gave valid samples without a score, and is an error too.
- One infinite pixel made `Edge2DDetector` lose the edges of the whole image with
  `Hysteresis::Auto`, and gave edgels without a position. The laser and `Edge1DDetector` no
  longer report edges with an infinite strength, and a NaN border no longer hides the laser
  stripe.
- **`Curve::nearest` put a point on the wrong side of a corner.** When a vertex was nearest,
  only the segment that ends there decided the side. For the square from (0, 0) to (40, 40),
  the point (50, 0) read as on the curve with a signed distance of 0 instead of −10, and
  outside an acute corner a point could read as 10 px inside. Of random queries around random
  polygons, one in six was wrong. `side` now agrees with a point-in-polygon test for every
  closed curve that does not cross itself. `Side::On` now means a distance of 0 only: a point
  exactly in line with an open end counts as `Positive` past the last vertex and `Negative`
  before the first. `distance`, `s` and `point` are unchanged.
- **`MeasureArc` with a negative extent gave negative positions and widths.** A 20° wedge on a
  60 px arc measured −20.9 px when scanned backwards. `t` is now the arc length travelled
  from `angle_start` in both directions, so the width is the same either way and positive.
  Edge points, polarities and the order of edges and pairs are unchanged, and so is every
  result for a positive extent.
- **`Curve::frames` halved the curvature at the ends of an open curve.** On a circular arc of
  radius R, κ·R read 0.50 at an end vertex and 0.75 at the next one. It is now 1 at every
  vertex, down to three. Uneven vertex spacing no longer biases the curvature anywhere on
  the curve: with a window of one spacing, spacings within ±30 % used to put it up to 7 % off
  in the interior. On evenly spaced points interior values change by rounding only. Tangents
  and normals are unchanged. Noise in the points shows twice as strongly in the curvature at
  the end vertex and 1.33 times at the next one: leave out the ends of a noisy curve.
  `frames` takes about half the time.
- The bead and edge trackers use the same curvature to keep a curve from folding, so a
  track can change where the prior bends sharply near an end or is jagged. With vertices of a
  smooth prior moved at random by up to 1 px, 11 of 720 bead tracks changed by more than
  0.05 px, one end by 4.6 px, and in some the steps are now shortened. The rms error over
  all tracks is the same within 0.0001 px, or smaller.
- **Stiff smoothing pulled a tracked edge or bead back towards the prior.** At 1 px station
  spacing, an edge 5 px from the prior read 4.98 px off at `bending_px` 30, 4.82 at 50 and
  1.68 at 100. A constant or linear offset now passes in full at every `bending_px`,
  `tension_px` and `spacing` the config accepts, with stations missing too. This holds for
  `EdgeTracker`, open and closed, and `BeadTracker`. At the default settings an edge changes
  by rounding only. A bead's centreline and the width at a station move by up to 0.0001 and
  0.002 px with 3 grey levels of noise and by 0.001 and 0.013 px with 15. With 30, the
  centreline moves by 0.001 px and 999 of 1000 widths by at most 0.02 px; rarely, a station
  chooses another edge. The error against the truth is the same. With damping and both
  lengths at 0, a gap is now bridged by a straight line, where the curve used to jump back
  to the prior. The smoothing itself takes about 20 % less time on an open curve and half
  the time on a closed one.
- **The covariance of `fit_similarity` was wrong far from the origin.** For points about
  50,000 units from it, the variances of the angle and of a mapped point came out negative.
  The error starts at about 10⁻⁵ of the value at 4,000 units. The covariances of
  `fit_similarity` and `fit_rigid` no longer depend on where the origin is. Near it they
  change in the last digits only. Poses and residuals are unchanged.
- **`segment_polyline` returned a short arc as a line when it stood alone.** An arc of radius
  92 px over 20° gave a line with an RMS of 0.44 px, and the arc only when a straight stretch
  came before it. The same happened to a gentle arc between two corners. The choice between a
  line and an arc now depends on the points of the stretch only. On the contours of six
  photos at the default settings, 36 % of the lines are now arcs, nearly all of them shorter
  than 22 points. No arc became a line, and no stretch starts or ends elsewhere. A noisy
  straight stretch of fewer than about 12 points can now come back as a shallow arc when it
  stands alone, as it already did between others: raise `min_segment_points` where only
  lines make sense. This also covers `segment_contour_edge`,
  `ContourGraph.segment_primitives` in Python, `contour_primitives` in the npm package and
  the lab. Segmentation takes 2 to 32 % longer.
- **`smooth_polyline` shortened a polyline at both ends**, although the documentation said
  the ends are not biased. A straight line lost 3.7 px at each end with `sigma` 5, and 1.3 px with
  `sigma` 2. The end points now stay where they are and a straight line keeps its length. More
  than three `sigma` away from an end nothing changes beyond rounding, apart from a few points
  that move by up to 0.02 px because a neighbour is exactly three `sigma` away.
- **`smooth_polyline` moved densely sampled polylines along themselves.** With more than 2048
  points within three `sigma` on both sides together, it left out the ones at the far end:
  at 20,000 points on 60 px and `sigma` 5, the middle point moved by 10.7 px. All points in
  the window now count. The time stays bounded for any `sigma`.
- **`GraphEdge::curvatures` was half the true value at both ends of a contour**, and 0.75 of
  it one point further in. On an arc it is now the same up to the ends. Uneven spacing of the
  points no longer biases it either: a spacing between 0.5 and 1.3 steps used to put it up to
  about 20 % off. On the contours of real images it therefore changes in the interior too: by
  2.5 % at half of the points and by up to 16 % at 95 % of them.
- **`estimate_scale_logpolar` read about 20% low for models under 31 px in radius**, at the
  default search range, and `find_scale_invariant` with a centre hint then searched the
  wrong scale. Parts over about 250 px in radius, and some small ones near the top of the
  search range, failed with "no candidates found". Parts with an edge near the reference
  point could match at a wrong scale. On synthetic solid parts the estimate is now within
  1.5% when the part is 15 px or more in radius in the scene, and within 3% from 8 px. Thin
  rings, crosses, spokes and text are less certain. A part whose strong edges all lie in the
  inner quarter of its radius, such as a hub with a faint rim, can now be estimated worse
  than before: give a `ScaleHint::Roi`, or search with `scale_range`. Estimates and scores
  change slightly everywhere, and cluttered scenes take up to about 1.7 times as long. A
  `scale_search` or `angle_margin` that is not finite is an error.
- **`plane_grid_map` drew a mirrored image behind the camera.** In an oblique view, grid
  pixels past the plane's horizon were filled with real pixels and marked valid. They are
  now invalid and get the border value. A point at the camera centre is invalid as well,
  also in `plane_to_pixel`. `Map::projective` treats a pixel exactly on the homography's
  horizon the same way, and `RigPoseEstimator` rejects a shift that crosses the horizon as
  `Unliftable`.
- `LaserExtractor::extract_line` panicked when `scan_range` ended past the image. It now
  returns `Error::OutOfBounds`.
- The laser's `prior_weight` was documented as a blend with the previous position. It is a
  penalty in intensity units, and the documentation now says what to set for images that are
  not 8-bit. The [laser guide](docs/laser.md#images-that-are-not-8-bit) has the values.
- **The lab's millimetre circle radius and centre were wrong under a tilted camera.** They
  converted the pixel fit, but the circle is an ellipse in the image: at 40 degrees of tilt
  a 40 mm radius read 34.5 mm, with the centre 2.7 mm off. Both lab apps now convert the
  measured edges to the plane and fit there, and report the fit's `rms` in millimetres.
- **The lab's browser server turned 16-bit grayscale images white.** It clipped every value
  above 255. It now scales them to 8 bits, as the desktop app does, and like it refuses a
  32-bit integer TIFF.
- **The lab could overwrite a stored file after a restart.** An image, model or calibration
  it had not loaded gave up its name to the next upload. Ids now continue from every stored
  file. A calibration that cannot be used stays listed and says why when used, and a damaged
  file no longer stops the browser server from starting.
- **`import_table_calibration` (`load_table_calibration` in Python) read some half-turned
  cameras as not rotated**, so every result through such a camera was wrong without an error.
  This happened to a `sensor2camera` rotation of exactly half a turn about the y axis and
  about some tilted axes, never about x or z. In a file written with six decimals it affected
  about one axis in five, up to 0.00003° short of the half turn; with four decimals, up to
  0.003°. Load calibrations of cameras mounted that way again. A `sensor2camera` that is not
  a rigid transform, which used to load as something else or never return, is now an error
  naming the camera. The check allows 0.002, enough for a matrix written with three decimals.
  Export coarser ones with more digits.
- **`fit_ellipse` returned its algebraic start.** With the default configuration nothing was
  refined, and `RobustLoss::Huber` changed nothing. It now minimises the orthogonal distance,
  with every loss. On a 90° arc of a 100×50 px ellipse with 0.3 px noise, the bias of the
  semi-major axis falls from −10.8 px to about 0.1 px or less, and its median absolute error
  from 10.8 to 4.0 px. `rms` and `max_dev` are true orthogonal distances. Without RANSAC a
  fit takes about 3 times as long on exact points, 5 to 7 times on noisy ones and 13 times
  on a 45° arc. Results change on noisy points.
- **`fit_ellipse` failed on large ellipses and lost precision far from the image origin.**
  Semi-axes from about 1000 px were rejected as degenerate, and a 10×8 px ellipse at
  (8000, 6000) reported an `rms` of 0.26 px for exact points. It now works alike at any
  position and size. `Ellipse2f::contains` had the second fault too.
- **A NaN point could pass a form gate.** `fit_line` returned a NaN line with `max_dev` 0.
  `fit_line`, `fit_circle` and `fit_ellipse` now return `Error::Degenerate` (`None` in Python)
  for a non-finite coordinate, also with RANSAC, which used to skip the point. `fit_rigid`
  and `fit_similarity` already did. Drop such points first, for example the rows that
  `pixel_to_plane` returns as NaN for a pixel that misses the plane:
  `pts[np.isfinite(pts).all(axis=1)]`.
- **`fit_circle` rejected small circles as collinear**, from a radius of about 0.001 down,
  which matters for points in metres.
- `fit_circle` and `fit_ellipse` return an error for points on a line at any size, slope and
  position. They used to fit the `f32` rounding of a sloped line and return a circle of
  millions of pixels. An arc too flat to tell from that rounding is refused as well: a
  sagitta below about 0.002 px at 8000 px from the origin.
- `fit_line`, `fit_circle` and `fit_ellipse` return an error when the robust loss leaves
  fewer points than the model needs (2, 3 and 5). With none left they used to report all
  points as used.
- `Ellipse2f::from_conic` accepts an ellipse of any size and rejects a conic without real
  points, for which it returned an ellipse.
- **`watershed` flooded negative values backwards.** A negated distance transform, the usual
  relief for splitting touching parts, gave wrong regions. Every finite value now floods in
  order and `-0.0` equals `0.0`. NaN floods last. Results for non-negative images are
  unchanged.
- **`close_binary` removed foreground at the image border.** A mask that filled the image lost
  a frame as wide as the structuring element's radius. Closing now only adds pixels. Results
  change within one radius of the border, and only from background to foreground. The same
  holds for `close` in Python. A full mask with an element as large as the image can
  take about ten times as long as before, because the border is now computed.
- `dilate_binary`, `open_binary` and `close_binary` are faster on typical masks: an opening
  or a closing of a 1280×1024 mask takes about 25–45 % fewer cycles.
- These corrections change the documentation only:
  - `chamfer_distance` is within −5.7 % and +5.4 % of the true distance. It claimed 0.07 px at
    any distance.
  - `GraphEdge::curvatures` is positive where the arc turns clockwise on screen. The opposite
    sign was documented.
  - `adaptive_threshold` averages the part of the window inside the image, and does not repeat
    border pixels.
  - `Edgel::strength`, the gradients of `Edge2DDetector` and `DirectionField::mag` are raw
    Scharr responses, and were documented in input units. A sharp step along a row or a
    column reads 16 times its height, or 12 times after `SmoothKind::Binomial3`. A step at
    45° reads 18.4 or 12.8 times its height.
  - The lab's `min_contrast` for teaching is relative to the grey-value range of the ROI, not
    of the dtype.
- **`open_gray`, `close_gray`, `top_hat` and `black_hat` were wrong near the image border with
  `BorderMode::Constant`.** Closing lowered pixels brighter than the constant and opening
  raised darker ones: a white image closed with a constant border of 0 got a black frame as
  wide as the radius. The top-hats inherited the error. All four now give the result on an
  endless plane of the constant. Results change within one radius of the border. This
  covers `border="constant"` in Python and "Constant fill" on the lab's filter page.
  `Clamp`, the default, and `Reflect101` are unchanged. With a constant border they now work
  on a padded image, so time and scratch memory grow with the radius until it reaches the
  image size, where the padded image has nine times the area.
- **Python: some arrays gave wrong numbers without an error.** A Fortran-ordered array, such
  as `img.T`, `np.vstack([x, y]).T` or a pose from `np.asfortranarray`, was read as if it were
  C-ordered. A field of a record array was misread by `Curve`, the trackers and
  `ProfileSampler.sample`. Every array argument now accepts any memory layout and either
  byte order, so crops, strided views and big-endian arrays no longer raise.
- **Python: an `(H, W, 3)` image was reported as an unsupported dtype**, or as `'ndarray'
  object is not an instance of 'ndarray'`. A refused array is now reported with the dtype and
  shape received and the ones expected.
- **Python: `Map.apply` and `apply_with_mask` on an empty image raised a `PanicException`.**
  They raise `ValueError` naming the shape, unless `border_mode="constant"`, which fills the
  output as before.
- **Python: label maps with `-1`, or with a label above `n_labels`, crashed with a
  `PanicException`** in `component_stats` and `blob_features`, and `boundaries` reported `-1`
  as region 4294967295. They raise `ValueError` naming the label. Map `watershed` and
  `grow_regions` output with `np.where(labels >= 0, labels + 1, 0)` first. In Rust,
  `component_stats` and `blob_features` now name the label when they panic.
- **Python: some poses passed as matrices were read as no rotation**, so results were wrong
  without an error: an exact half turn about the y axis, and about some other axes. A NaN in
  the rotation, and some reflections, never returned. Poses, cameras, planes and `Map`
  matrices are now checked: a non-finite value, a translation too large for `float32`, a
  matrix that is not a rigid transform, a zero focal length or a zero plane normal is a
  `ValueError`. The rigid check allows 0.002, enough for a matrix written with three decimals.
  Export coarser ones with more digits.
- The Python stub said `Contrast.fraction_of_range` is relative to the dtype's range. It is
  relative to the smallest and largest value of the image.

## [0.4.2] – 2026-12-22

### Fixed

- **`LsdDetector` missed most line segments.** Each rejected region discarded the
  remaining candidates of similar gradient strength. On the Arduino example photo it now
  finds 1167 segments of 10 px or more, up from 71. Results change on every image.
- The documentation showed functions that don't exist and wrong defaults. The Rust snippets
  of the README, the book and the guides now run in the test suite, and the Python type
  stubs have docstrings and the real default arguments. New guides cover
  [laser profiles](docs/laser.md) and [metric measurement](docs/metric.md).
- `PlaneGrid::origin_mm` is documented as the centre of grid pixel `(0, 0)`, which is what
  the maps have always used, and not its corner.

### Changed

- The example figures are redrawn at one size with one colour code. The crack walls and the
  bearing's bore were drawn in the wrong place.
- The performance guide holds the headline numbers and the commands behind them. The full
  tables are in `docs/evidence/`.
- `LsdDetector` follows the published method more closely. A thin line gives one segment
  per side. False alarms are counted over the whole rectangle. Regions that bend are
  refined into straight pieces, so `density_th` is now the share of its rectangle that a
  region fills. The gradient floor scales with the image's intensity range, so `f32`
  images in 0–1 work. The API and the default configuration are unchanged.
- `fit_line` and `fit_circle` without a robust loss or RANSAC allocate only the index list
  they return. Contour segmentation is faster; every result is unchanged.
- `Edge2DDetector` is faster, most of all on textured images, and holds two bytes less
  scratch per pixel. Every edgel is unchanged.
- `DirectionField` builds faster, in full and in tiles, with unchanged values. Its
  documentation states the right Scharr gain, 16, for choosing `min_mag`.
- `thin_binary` is faster: it revisits only the remaining foreground. Every skeleton is
  unchanged.

### Added

- `RejectReason::as_str`: a stable snake_case name for each rejection reason, the same one
  the Python and npm packages report.

## [0.4.1] – 2026-12-22

### Added

- The npm package `@vitavision/vision-metrology`: WebAssembly builds of shape matching,
  a caliper with edge pairs, laser stripe extraction and contour primitives. Each tool has
  a JSON config document, its default and a JSON Schema, and returns pixel-centre
  coordinates.

### Changed

- The browser playground runs those four recipes through the package's code. Its caliper
  plot now shows the true derivative response of the continuous operator.

## [0.4.0] – 2026-12-19

### Breaking

- **`ShapeSearchTuning` has a new public field, `proposal_min_score: Option<f32>`**, the
  separate shape proposal threshold. A struct literal that names every field no longer
  compiles. Add `proposal_min_score: None` to keep the old shared threshold, or build from
  `..Default::default()`.

### Added

- Ordered contour probes report the longest unsupported run and best
  single-edge coverage on two board photographs.
- Shape matching accepts an optional `proposal_min_score` in Rust, Python
  and Lab search tuning. Existing searches retain a shared threshold. Rust
  callers using exhaustive `ShapeSearchTuning` literals must add
  `proposal_min_score: None` or use `..Default::default()`.
- An offline inspection benchmark scores labelled instances and negatives,
  excludes the teaching target and exports annotated images and JSON.
- Bead tracking and its diagnostics accept visibility masks with continuous
  derivatives in both stages, including coupled pairing and end measurements.
- A reproducible bead-end benchmark reports signed errors and missing rays for
  five synthetic scenes at two wall placements.
- Pose-limit accuracy measurements, checks for clipped oblique bars and
  contour connectivity, and one-to-one scoring for nearby PCB labels.

### Changed

- Shape matching reuses candidate and suppression buffers and allocates the
  result to fit the accepted matches. Laser column scans reuse native pixel
  buffers across calls.
- The performance site uses the accuracy guide’s summary tables, including
  separate units for translation, rotation and scale.
- The Rust and Python quick starts measure the same bar. The PCB examples show
  the teaching region, annotated match coverage and fitted trace boundaries.
- Contour segmentation reuses adjacent fits and borrows contiguous samples.

### Fixed

- Shape matching returns no instances when the requested angle or scale grid
  has no overlap with the model. A shared endpoint remains searchable.
- Paired calipers honor strict bounds and clear stale results on rejection.
- Contour primitives respect minimum support and deviation limits. Unsupported
  spans leave gaps. Python counts support across closed contour seams.
- Python `ShapeSearchConfig(max_matches=None)` requests unlimited matches.
  Omit the argument for one match. Lab accepts null for unlimited matches on
  both transports. Python and Lab reject zero limits.

## [0.3.0] – 2026-12-07

The geometry around a measurement, for visual robot guidance: curve queries and signed
offsets, ordered boundaries from masks, a single tracked edge along a prior curve, a part's
pose from point pairs, and laser stripes as profiles in millimetres. The bead tracker
measures the bead's ends. Every addition is bound in Python. The new `curve` feature is on
by default, and `measure` implies it. The changes below are relative to 0.2.0.

### Breaking

- **`measure::BeadConfig` has a new public field, `ends: Option<BeadCapConfig>`**. A struct
  literal that names every field no longer compiles. Add `ends: None` to keep the old
  behaviour, or build from `..BeadConfig::default()`. `ends: None` gives results identical
  to 0.2.0. Nothing else in the Rust API changed incompatibly (`cargo semver-checks`
  against `v0.2.0`), and the Python API only gained names and keyword arguments.

### Added

- **Planar curve geometry (`curve`)**: `curve::Curve`, an open or closed polyline in pixels
  or millimetres, behind the new default-on `curve` feature. It gives cumulative arc length,
  uniform resampling (`resample`, `resample_count`: ends kept on an open curve, the seam
  handled on a closed one), per-vertex tangent, normal `n = (−t_y, t_x)` and signed
  curvature over a stated window (`frames`), the point and the polyline's own frame at an
  arc length (`at`), the nearest point with distance, signed side and an ambiguity flag
  (`nearest`), the signed area of a closed curve and `reversed`. With `metric`,
  `Curve::to_plane` maps a pixel curve onto a calibrated plane so that derivatives are
  metric. Bound in Python as `Curve`, `CurveFrames`, `CurvePoint` and `NearestPoint`. Guide:
  `docs/curve.md`; example: `examples/curve.rs`; accuracy rows and a bench.
- **Signed offset curves (`curve::Curve::offset`)**: an open or closed curve offset by a
  signed distance along its normal, exact on the polyline: inner corners cut where the
  shifted segments meet, outer corners joined by `Join::Round` (chords of at most
  `max_angle`) or `Join::Miter` (bevelled past `limit`). Nothing is repaired: every span of
  the `OffsetCurve` is tagged valid or invalid, a point is added where that changes, and
  each invalid stretch is an `OffsetDefect` with its reason (`Fold` where `|d·κ| ≥ 1`,
  `SelfIntersection`, or the `Collapse` of a closed curve) and its source arc lengths. Every
  output point keeps the arc length of the source point it came from; `valid_pieces`
  returns the valid stretches. Python: `Curve.offset`, `OffsetCurve`, `OffsetDefect`.
  Offset accuracy rows (circle, spiral, both on a calibrated plane, and the ends of an
  ellipse's folds), bench entries, and an offset step in `examples/curve.rs`.
- **Ordered boundaries from masks (`vision-metrology::segment`, `vm-python`)**:
  `boundaries` (on a `CcLabel`) and `boundaries_of_mask` trace each region's outer loop and
  every hole along pixel-cell boundaries, as `BoundaryLoop`s with exact half-pixel corners,
  an exact signed area, a parent link for holes and per-segment flags where the image
  border cut the region. `iso_contours` runs marching squares on a `u8`, `u16` or `f32`
  image at a given level, returning closed loops and open chains as `IsoContour`s. Python:
  `boundaries`, `boundaries_of_mask`, `iso_contours`, `BoundaryLoop`, `IsoContour`. Example
  `mask_boundaries`, bench `boundaries`, accuracy rows in `docs/performance.md`.
- **Single-edge tracking (`measure::EdgeTracker`)** (ADR-0024): one boundary followed along
  an open or closed prior `Curve`. Each station places a strip caliper along its normal and keeps
  the edges of the configured polarity as candidates; `EdgeSelection::Coupled`, the
  default, chooses one candidate or absence per station as one exact path under
  continuity, and `EdgeSelection::Independent` takes each station's best on its own. An
  optional `u8` validity mask excludes pixels, and an `EdgeExpectation`, by default on
  the prior, scores candidates by their distance from an expected offset: it is what
  keeps a parallel edge from taking the curve. The polarity has no default:
  `EdgeTrackConfig::new(polarity)` takes it. `TrackedEdge` returns the refined
  curve and the native per-station observations separately (`Result<EdgeHit,
  EdgeReject>` with offset, strength, residual and weight; a bridged station is never an
  observation), and a summary with support, longest gap, residuals, an ambiguity margin
  and a typed `EdgeTrackReject`. `measure::diagnostics::explain_edge` traces a run. A
  closed prior is tracked once round with no seam: one station per interval, the
  coupled selection as an exact closed path, a cyclic smoothing, a closed
  `TrackedEdge::curve`, and a gap that may pass the first station (a closed path's
  margins are refined at most 8 times, and can then be lower bounds); Python takes
  `closed=True` and returns `TrackedEdge.closed`. Bound in Python as `EdgeTracker`,
  `TrackedEdge`, `EdgeTrace`, `EdgeTrackConfig`, `EdgeCaliper`, `EdgeExpectation`,
  `EdgeCoupling` and `EdgeTrackTuning`. Guide: `docs/edge-tracker.md`; examples:
  `examples/edge_tracker.rs`, and
  `examples/part_outline.rs` for the chain from a mask's boundary to an outline and its
  offset paths in millimetres; accuracy rows against the independent baseline and for
  closed priors, an allocation gate and a bench.
- **Pose from point correspondences (`fit::fit_rigid`, `fit::fit_similarity`)**: the rigid or
  similarity transform `dst ≈ T · src` from supplied point pairs with optional weights, by a
  weighted closed form followed by the module's robust losses and seeded two-pair RANSAC.
  `RigidFit` and `SimilarityFit` carry the `Fit` statistics, the pairs used and a parameter
  covariance over `(θ, tx, ty)` and `(θ, tx, ty, ln s)`. Python: `fit_rigid`,
  `fit_similarity`, `PoseFit`.
- **Laser stripes as 3-D profiles (`metric::LaserPlane`, `metric::laser_line_to_profile`)**:
  a calibrated light sheet in the camera frame (normalised, sign-independent), and every
  sample of a `LaserLine` lifted onto it in millimetres, in the camera frame or a reference
  frame. Per sample: the point, scan index, extractor score and width, and a mm-per-pixel
  conditioning figure; or a typed `LaserProfileReject` (invalid sample, grazing ray, behind
  the camera). Accuracy rows on a distorted synthetic camera over a plane, a step and a
  cylinder, a bench, the `laser_profile` example, and Python bindings, which also add
  `pixel_to_ray` and `ray_plane_intersect`.
- **Measured bead ends (`BeadConfig::ends`, `measure::BeadCapper`)** (ADR-0018): opt-in,
  off by default, and a result without it is unchanged to the bit. With a `BeadCapConfig`
  set, `BeadTracker` measures each end of the bead as a rim pinned to its last walls:
  rays fan over the half turn from the middle of the chord between the end station's
  walls, and one exact path over them chooses a radius per ray on the continuous
  derivative of Gaussian, refined below the bin. The end station is chosen from the
  walls, so a noise pair past the end does not move it. `TrackedBead::ends` holds a
  `BeadEnd` per end: its station and `Result<BeadCap, BeadCapReject>`, with the rim, each
  point's evidence (`None` where it was not observed, off the image or under the mask),
  the end's centre, outward direction, extent, mean evidence and coverage, or a typed
  reason (`NoWalls`, `Geometry`, `Unobserved`, `Weak`, `Open`). The rays the walls
  cannot reach must find the end, so walls that go on past the search are `Open`, not
  a measured end; the rim starts and ends on the walls' points, and the outline at an
  end is the walls up to the end station, then the rim. `BeadCapper` measures one end
  from walls the caller gives, with an optional mask; `diagnostics::explain_bead` adds
  each end's rays and evidence as a `BeadCapTrace`. Bound in Python as `BeadCapConfig`,
  `BeadCapTuning`, `BeadConfig.ends`, `TrackedBead.ends`, `BeadEnds`, `BeadEnd`,
  `BeadCap`, `BeadCapper` (raising `BeadCapRejected`) and `BeadTrace.start_cap` /
  `end_cap`. Guide: `docs/bead.md#measuring-the-ends`; accuracy rows on round, square,
  skewed, clipped and distracted ends, an allocation gate and a bench.

### Changed

- **`measure` implies `curve`**: the bead tracker's arc-length, resampling, chord-tangent
  and curvature kernels moved into `curve`, where `Curve` is built on the same functions.
  The tracker's results are unchanged.
- **Visual performance report (`tools/build-site.py`, `site/index.html`)**: redesigned
  `/performance/` into a concise showcase tied to real images, exact resolutions, completed
  tasks, VGA-to-SXGA scaling, and CI-enforced subpixel accuracy envelopes generated from
  `docs/assets/showcase-benchmarks.json`.
- **Real-image showcase gallery (`docs/assets/`, `examples/gen_showcase`, `README.md`, `book/`)**:
  replaced the synthetic gallery figures with real open-licensed photography (Wikimedia Commons
  CC0/CC-BY, DamSegment CC-BY-4.0, HPatches MIT) processed end-to-end by `gen_showcase` in
  `--release` mode and updated the README, guides, and mdBook chapters with the rendered overlays.

## [0.2.0] – 2026-11-30

The seven library crates of 0.1.0 merge into two, `vm-primitives` and `vision-metrology`,
plus the `vm-python` wheel; the `vm-gallery` crate is gone. Items of `vm_core`, `vm_edge`,
`vm_pyr` and `vm_morph` move to `vm_primitives::…`, and items of `vm_contour` and
`vm_laser` to `vision_metrology::contour` and `vision_metrology::laser`. The changes below
are relative to 0.1.0.

### Fixed

- **`Pyramid::build_with` (`pyr`)**: pre-smoothing now filters into scratch before decimation rather
  than overwriting `level(idx - 1)` in place, keeping `level(0)` an unblurred copy of the source.
- **`warp::Map::apply` / `apply_with_mask` (`vision-metrology`)**: non-finite and extreme out-of-range
  coordinates now route safely through the fallback border handler instead of overflowing `isize`
  arithmetic in debug builds.

### Changed

- **Split `vm_primitives::core` into `raster` and `geom` (`vm-primitives`)**: separated the
  nalgebra-free `vm_primitives::raster` module from `vm_primitives::geom` so `::core` is never
  shadowed; flat crate-root and prelude re-exports are preserved.
- **Unified `sample_bilinear` / `sample_bilinear_at` borders (`vm-primitives`)**: both bilinear
  sampling helpers now accept `BorderMode<T>` (matching `sample_nearest`), and `BorderMode::map`
  was added.
- **Zero-argument constructors (`Edge1DDetector`, `LaserExtractor`)**: both `new()` constructors now
  take no arguments and implement `Default` (`set_sigma` remains for pre-warming kernels), and
  Python bindings accept an optional `sigma=None`.
- **`segment::grow_regions` signature (`vision-metrology`, `vm-python`)**: removed the unused image
  parameter so `grow_regions(graph, cfg)` reads frame dimensions directly from `ContourGraph`.
- **Restricted internal `edge::convolve_f32` (`vm-primitives`)** to `pub(crate)`.

### Added

- **Lab Filter, Features, Bead, Scale & Masked Motion workspaces (`lab/`)**:
  - Added the **Filter** (`/filter`) workspace exposing linear filters (`box_mean`, `binomial`,
    `gaussian`, exact `O(1)` `median`), van Herk grayscale morphology, binary morphology, thinning,
    and chamfer distance transform with canvas preview toggle and one-click Save to Library.
  - Added the 5-step **Features** (`/features/{edges,lines,blobs,laser,bead}`) workspace exposing
    subpixel edges + contour graph + line/arc primitives, LSD line segments, thresholding + CCL +
    region growing + blob descriptors, `LaserExtractor`, and `BeadTracker`, with full FastAPI ↔
    Tauri ↔ OpenAPI parity and tests.
  - Added scale-invariant search (`estimate_scale_moments` / `estimate_scale_logpolar` + verify)
    in `/recognize/find`, masked translation registration (`TranslationEstimator`) in
    `/camera/motion`, and synthetic `sample_bead_ribbon.png` and `sample_flange_scaled.png`
    fixtures to the built-in sample suite.
- **Documentation portal & hosted performance report (`site/`, `tools/build-site.py`)**:
  - Added a dark-themed landing portal (`site/index.html`, `site/img/vv-logo.svg`) linking the
    mdBook (`/book/`), rustdoc API reference (`/api/`), WASM Playbook (`/playbook/`), and
    performance report (`/performance/`), preserving `/vision_metrology/` and `/vm_primitives/`
    redirects.
  - Added `tools/build-site.py` / `tools/build-site.sh` to render `/performance/index.html`
    directly from `docs/performance.md` with timing bars and anchor validation in CI.
- **Global binary threshold & prelude ergonomics (`vision-metrology`, `vm-python`)**:
  - Added `vision_metrology::segment::threshold_binary` (pixels `> threshold` map to `255`,
    else `0`) and delegated `vm-python`'s `threshold_binary` to it.
  - Expanded `vision_metrology::prelude` (explicit Invariant 17 list) to include `Hysteresis`,
    `SubpixRefine`, 2-D transforms (`Isometry2f`, `Affine2f`, `Projective2f`), `Polyline2f`, filter
    free functions (`box_mean`, `binomial`, `gaussian`, `median`, grayscale morphology), binary
    morphology (`StructuringElement`, `erode_binary`, `dilate_binary`, `open_binary`,
    `close_binary`, `thin_binary`, `chamfer_distance`), and key domain configs/helpers
    (`threshold_binary`, `watershed`, `grow_regions`, `RegionGrowConfig`, `Contrast`,
    `Refinement`, `Locate`, `Derivative`, `BeadReject`, `BeadStop`, `smooth_polyline`,
    `TranslationConfig`, `TranslationEstimator`, `Refine`), and updated READMEs, book chapters,
    and examples to use a single `use vision_metrology::prelude::*;`.
- **Lab transport parity and format support (`lab/`)**:
  - Unified FastAPI and Tauri desktop transports across curated teaching (`teach_preview`,
    `model_geometry`, `model_crop`), search tuning, batch find, bird's-eye `mosaic`, built-in
    synthetic metrology samples (`load_samples`), and resource deletion (`deleteImage`,
    `deleteModel`, `deleteCalibration`).
  - Expanded supported image formats in both transports to PNG, JPEG, BMP, TIFF, WebP, PGM, and
    PPM, and fixed Tauri folder scanning to hash files lazily without decoding pixels.
- **Lab usability and webcam capture (`lab/frontend`)**:
  - Auto-selected the first loaded image/model across workspaces, added backend health polling with
    an interactive offline retry indicator in the status bar, and exposed global drag-and-drop,
    clipboard image paste, sample suite loading, and delete/calibration management controls.
  - Added browser/WebView webcam capture (`WebcamDialog` via `getUserMedia`) with device selection,
    resolution presets, single-frame snap, and burst acquisition.
  - Fixed Verify instance `#` numbering, `MeasureTab` model auto-selection, `vertices` layer swatch
    colour, and contextual toolbar tools/layer visibility.

- **Image & Filter Ergonomics (`vm-primitives`, `vision-metrology`, `vm-python`)**:
  - Added `AsImageView` (re-exported in both crates' roots and `prelude`s), implemented for `Image<T>`, `ImageView<'_, T>`, `ImageViewMut<'_, T>`, and references to them, and adopted it across primary 2-D entry points (`filter`, `pyr`, `edge`, `morph`, `contour`, `corr`, `laser`, `lsd`, `matching`, `measure`, `scale`, `segment`, `warp`) so callers pass `&img` without `.as_view()`.
  - Added `Image::empty()`, `Image::zeros()`, `Image::from_fn()`, `Image::resize_fill()`, `Image::resize_zeros()`, `Image::to_f32()`, and `Default` on `Image<T>` (`empty()`) and `BorderMode<T>` (`Clamp`).
  - Simplified `filter` free functions and `FilterWorkspace` methods to default to `BorderMode::Clamp` with explicit `*_with_border` variants, added auto-resizing `*_into(..., &mut Image)` (alongside strided `*_into_view`), re-exported `FilterWorkspace` in both preludes and crate roots, and generalized `gaussian` (Rust and Python) to accept any `Pixel` (`u8`, `u16`, `f32`) with `sigma: f32`.
  - Added `Map::apply_image` (`vision-metrology::warp`) returning an owned `Image<P>`.
- **Expanded pyramid pre-smoothing (`PreSmooth`)**: added `Binomial5` (`[1, 4, 6, 4, 1]/16`),
  `Binomial7` (`[1, 6, 15, 20, 15, 6, 1]/64`), and `BinomialOrder(u8)` (even `2..=12`, up to 13
  taps) with cached zero-allocation kernel storage in `Pyramid` and matching Python `pre_smooth`
  strings (`"binomial5"`, `"binomial7"`, `"binomial_order:<2..=12>"`).
- **Python Playbook (`examples/python/`)**: self-asserting Python recipes (`filtering_and_morphology.py`,
  `contour_primitives_and_blobs.py`, `laser_and_edge1d.py`, `masked_registration.py`, and
  `examples/python/README.md`), all executed continuously in CI against the built wheel.
- **Interactive WASM Playbook (`playbook/`)**: browser playground compiling safe Rust operators to
  WebAssembly via `wasm-bindgen` with live parameter sliders across 8 workflows (filters, edges &
  contours, blob segmentation, robust shape fitting, interactive 1-D caliper, laser stripe extraction,
  bead tracking, and 360° shape matching), deployed to GitHub Pages at `/playbook/`.
- **The `vision-metrology` Book (`book/`)**: mdBook with KaTeX math rendering built and verified in
  CI (`./tools/build-book.sh`) and published to GitHub Pages at `/` alongside rustdoc at `/api/`.
- **Accuracy coverage envelopes (`C1`)**: pinned synthetic ground-truth sweeps in
  `tests/accuracy.rs` and `docs/performance.md` for `fit_ellipse`, `LaserExtractor`,
  `segment::blob_features`, and `contour::segment_polyline`.
- **Python parity bindings (`vm-python`)**: exposed `LaserExtractor`, `extract_laser_line`,
  `LaserExtractConfig`, `LaserLine`, and `LaserSample` (`laser`); `Edge1DDetector`,
  `Edge1DConfig`, `EdgePeak`, `LevelCrossing1D`, and `HalfContrastConfig` (`edge` 1-D);
  `adaptive_threshold`, `watershed`, and `grow_regions` (`segment`); and
  `build_graph_from_edgels` (`contour`).
- **Contour primitive segmentation** (`vision-metrology::contour::{simplify_polyline_rdp, segment_polyline, segment_contour_edge}`,
  `ContourSegmentConfig`, `ContourPrimitive`, `LineSegmentPrimitive`, `ArcPrimitive`, under
  `contour` + `fit`): Ramer–Douglas–Peucker simplification, turning-angle corner splitting,
  and lowest-RMS greedy merge into fitted straight lines and circular arcs, with matching
  Python bindings (`simplify_polyline_rdp`, `segment_polyline`,
  `ContourGraph.segment_primitives`, `ContourSegmentConfig`, `ContourPrimitive`).
- **Blob shape features** (`vision-metrology::segment::blob_features`, `BlobFeatures`,
  `MinAreaRect`): unit-square-corrected central second moments (`mu20`, `mu11`, `mu02`),
  principal orientation, equivalent ellipse semi-axes and elongation, 4-direction
  Cauchy–Crofton perimeter, circularity, counter-clockwise convex hull, pixel-footprint convex
  area and solidity, rotating-calipers minimum-area enclosing rectangle, and rectangularity,
  with matching Python bindings (`blob_features`, `Segmenter.blob_features`, `BlobFeatures`,
  `MinAreaRect`).
- **`metric::plane_to_pixel`** (`vision-metrology::metric`): forward projection from the
  reference `z = 0` plane into distorted pixel coordinates (reused by Python's
  `project_plane_points`).
- **Python declarative `fit_circle`** free function (`vision_metrology.fit_circle`), plus
  optional `config=None` defaults across declarative `detect_edges`, `detect_line_segments`,
  `fit_line`, `fit_circle`, and `fit_ellipse`.
- **Linear, rank, and grayscale morphological filters** (`vm_primitives::filter`, ADR-0023).
  `box_mean` is an exact box mean on `u8`, rounded half up. `binomial` is exact binomial
  smoothing of even order 2 to 12 on `u8`. `median` is a bit-exact `O(1)`-per-radius 2-D
  `(2r+1)²` median on `u8`. `erode_gray`, `dilate_gray`, `open_gray`, `close_gray`,
  `morph_gradient`, `top_hat`, and `black_hat` implement bit-exact `O(1)`-per-radius separable
  van Herk–Gil-Werman `(2r+1)²` grayscale morphology on `u8`. `gaussian` is exact below
  σ = 8 and a three-box cascade above it on `f32`, within 5 grey levels of the Gaussian on
  the test fixture. All take a `BorderMode`, and `FilterWorkspace` reuses scratch across
  calls with zero-allocation `*_into` variants into caller buffers. The Python bindings expose
  `FilterWorkspace` and all eleven filter functions.

- **Registration calibration.** `TranslationConfig::region_check:
  Option<RegionCheck { max_chi2, bias_floor_px }>` replaces the fixed px limit with a
  covariance-normalized test: translation tests every pair of quadrant shifts (χ², 2 dof)
  against their summed covariances plus the bias floor; similarity refits each quadrant
  about its own centroid and RMS radius and compares it with the global fit there (4 dof),
  without extrapolating to the image corners. Results report `region_chi2`. Defaults:
  χ² limits at the 99.9% quantiles; similarity's floor, 0.06 px, calibrated on a synthetic
  false-reject study and HPatches development pairs; translation's, 0.1 px, a tolerance
  above that calibrated minimum. Refinement freezes
  its observations within ±½ px of the seed, fixes the Huber scale after the first step,
  tests convergence on the motion step alone and has a 30-iteration budget; the
  similarity initializer runs the integer search alone. `tools/registration_eval` gains
  `false_reject.py`, `hpatches.py`, `diagnose.py` and `--region-check off`. Python gains
  `RegionCheck` and `region_chi2`. Results are in `docs/performance.md`.

- **Planar rig substrate pose** (`metric::rig::RigPoseEstimator`). One rigid SE(2)
  substrate→plane pose per frame from one measured translation per view and step, for
  several fixed views of a planar substrate with plane→image homographies. Each
  translation is lifted at its region centroid, so rotation comes from the lever arms
  between views. Each step runs Huber from the cross-view median, then a graduated Tukey
  biweight from the Huber solution and from the constant-velocity prediction. A step with
  one usable view holds the rotation at a prior (`SingleView`); a step with none carries
  the last increment forward with growing covariance (`Bridged`), and the chain is never
  split. Every frame reports its step kind, pose and increment covariances, residual in
  plane units and residual scale. Every view reports its outcome, weight, lift point and
  residual. Also: sequence statistics, the path-length ratio against an external path as
  the scale check, and a gated Rauch–Tung–Striebel smoother over the increments.
  `step` is allocation-free once `begin` has sized it. Python parity is the batch API
  (`RigPoseEstimator`, `RigTrajectory`, `RigSmoothed` and the configs).
  `tools/sequence_bench/rig_eval.py` reports on the rig presets. The synthetic accuracy,
  the benchmark presets' numbers and the cost are in `docs/performance.md`.

- **Coupled pairing for the bead tracker** (ADR-0019). `BeadConfig::pairing =
  BeadPairing::Coupled(BeadCoupling)` chooses both walls at every station together, as one
  exact path over (centre, width) bins on the shared min-path, instead of each station's
  pair on its own. A station measures both walls, one wall where the other leaves the
  image (`BeadReject::OneSided`, with `BeadSample::wall`), or none (`BeadReject::Absent`).
  The walls snap to the caliper's sub-pixel edges. Each station reports its max-marginal
  margin (`BeadSample::margin`) and each stage a `BeadPathScore`, whose first-pass margin
  flags a competing line; `explain_bead` traces both. With coupled pairing `clearance` is
  a cost. Python parity (`BeadCoupling`, `BeadConfig.pairing`, the result's `margin`,
  `wall`, `wall_side`, `path_margin` and `path_evidence`). On DamSegment's test split it
  reproduces the Python prototype's lock rate within its interval at about 0.6 ms per
  call; numbers in `docs/performance.md`. `tools/bead_eval/coupled_eval.py` runs it as the
  `rust` method, with `--split` over the registry split.

- **Continuous derivative-of-Gaussian profiles.** `vm_primitives::edge::ProfileSampler`
  samples the smoothed intensity and its derivative along any direction at continuous
  points, with a Gaussian tapered by `(1 − d²/r²)²` to zero at `r = 4σ`, so both are C¹.
  A sample whose support leaves the image or touches a masked pixel is `None`. It is
  allocation-free once warm, with Python parity (`ProfileSampler`).
  `measure::Derivative::Continuous` (Python `derivative="continuous"`) uses it in every
  caliper placement and the bead tracker's stages, and refines each gradient peak on the
  continuous response. Over the phase sweep it stops locking to the pixel grid at σ 2.5 px,
  unblurred steps included, where the default strip still locks; the default does not
  change. The sweep's rows per σ, the bead tracker's and the costs are in
  `docs/performance.md`.
  `phase_histogram.py --refine sampler` runs the same diagnostic with the library's
  sampler.

- **Sub-pixel locking evidence.** `tests/accuracy/phase.rs` sweeps every sub-pixel edge
  locator over 20 phases × 4 angles × 3 blurs and pins its worst per-phase bias, σ and
  locking index (the max/min ratio of a 10-bin histogram of fractional positions over a
  dense phase sweep under noise). `tools/registration_eval/phase_histogram.py` computes
  the same histogram over a `sequence.json` manifest without ground truth, with a
  continuous derivative-of-Gaussian reference. Results are in `docs/performance.md`; the
  sweep found the `Edge2DDetector` defect under Fixed.

- **Local masked similarity, experimental** (`corr::SimilarityEstimator`, behind the
  non-default `corr-experimental` feature; in Python, `vision_metrology.experimental`).
  Outside the semver promise until the evidence supports promotion. Previous-to-current
  `Similarity2f`, explicit prediction/bounds, robust photometry, motion rank checks,
  covariance and independent regional map comparisons; native scratch reuse and
  matching Python bindings. Development tooling (`tools/registration_eval`) reads a
  neutral sequence manifest and adds reciprocal seed anchors and a standalone overlay
  viewer.

- **Masked subpixel translation** (`corr::TranslationEstimator`): reusable scratch,
  independent per-image validity masks, bounded spatial registration with gain/offset
  refinement, typed acceptance, photometric residuals, covariance and regional motion
  consistency. Generic over u8/u16/f32, with Python bindings and allocation/accuracy gates.

- **Shape-based object detection** (`matching`).
  - `ShapeModel` / `ShapeMatcher`: gradient-orientation similarity with
    `Polarity::{Match, IgnoreGlobal, IgnoreLocal}`, coarse-to-fine search over translation,
    rotation and uniform scale, and `Refinement::{None, Interpolate, LeastSquares}`.
  - Models can be built from images, edgels, directed points or polylines.
  - `ShapeModelBuilder::build_with_mask` teaches from an inclusion mask.
  - `ShapeModelConfig::reference_angle` sets the model's canonical 0°.
  - `ShapeModel::{model_geometry, reference_geometry, reference_points}` expose the learned
    geometry.
  - `ShapeSearchConfig` keeps the search's effort settings in `tuning`
    (`ShapeSearchTuning`), and its `min_contrast` is a `Contrast::{Raw, FractionOfRange}`,
    so the threshold carries its unit.
  - `ShapeMatch::{model_frame_map, model_frame_pose}` with `CropSpec` produce
    canonical-pose crops.
  - `matching::diagnostics::match_point_scores`.
- **Model persistence** (`serde` feature): `ShapeModel::{save, load, to_bytes, from_bytes}`,
  in an opaque, versioned format.
- **Scale invariance** (`scale`): `ShapeModel::resample_at`, `estimate_scale_moments`,
  `estimate_scale_logpolar` and `find_scale_invariant`.
- **1-D edge operators** (`vm-primitives::edge`): `Derivative1D::SmoothThenCentral`
  (Gaussian, then central differences, both in `f64`), `SubpixRefine::Gaussian3`
  (log-parabola peak fit), `Edge1DDetector::{response, smooth_in_ref}`, and
  `DoGKernel1D::with_radius`.
- **Level crossings** (`vm-primitives::edge`): `LevelCrossing1D` with `end_levels` (the
  median of the samples at each end), `crossings` (every crossing of a level, linearly
  interpolated between the two samples it falls between) and `half_contrast` (an edge
  moved, iteration by iteration, to the crossing of the mean of its two flank medians),
  with `HalfContrastConfig`, `LevelEdge` and `LevelOutcome`.
- **Calipers and metrology models** (`measure`).
  - `Caliper` with `MeasureRect` / `MeasureArc` / `MeasureRadial` / `MeasureStrip`
    placements and an optional obliquity gate. `Caliper::measure` returns
    `Result<&[MeasureEdge], RejectReason>`, with a typed reason when nothing is found, and
    `Caliper::measure_pairs` returns `MeasurePair`s (bar and gap widths).
  - `MeasureStrip` (`Caliper::strip`, `Caliper::set_strip`): a straight scan with exact
    endpoints, optional explicit `samples` and `across` counts, and `t` measured from
    `start`.
  - `MeasureConfig` holds what counts as an edge (`threshold`, `polarity`, `select`,
    `locate`, `max_obliquity_deg`), and `MeasureConfig::profile` (`ProfileConfig`) how the
    profile is built: `sigma`, `derivative` (`Derivative`), `step`, `border` and
    `off_image` (`OffImage::{Fill, Reject}`, whether a placement that leaves the image is
    measured or rejected).
  - `Locate` chooses how an edge is located: `GradientPeak { refine }` (a derivative
    extremum with subpixel refinement), `MidpointCrossing` (one edge where the profile
    crosses the mean of its two end levels) or `HalfContrast` (gradient edges moved to
    their local half-contrast crossing), with `RejectReason::{LowContrast, NoCrossing}`
    and `Caliper::levels`.
  - `EdgeSelect::StrongestInOrder(EdgeSequence)`: one or two edges in scan order, each
    the strongest of its polarity after the previous one, with
    `RejectReason::IncompleteSequence` when a later one is missing.
  - `MetrologyModel` applies line and circle objects at a fixture pose and fits them.
    `MetrologyModel::apply` returns one `Result` per object, in object order.
  - `measure::diagnostics`: `layout` gives caliper placements without an image; `explain`
    traces one measurement (`CaliperTrace`: the profile, its smoothed
    version and derivative, the candidates before `select`, the level crossings, and the
    edges or rejection `measure` returns); `explain_model` traces a whole
    `MetrologyModel` in one pass, one `ObjectTrace` per object with every caliper measured
    once. `Caliper::spacing` gives the distance between profile samples.
  - With the `serde` feature, `CaliperTrace` serializes, and `MeasureEdge`,
    `RejectReason`, `EdgePolarity` and `LevelEdge` (de)serialize.
  - Python: `Caliper.{rect, arc, radial, strip}`, `Caliper.move_to_{rect, arc, radial,
    strip}`, `Caliper.{measure, measure_pairs, levels, spacing, explain}`,
    `MeasureConfig(select="in_order", sequence=[...], derivative=..., kernel_radius_px=...,
    off_image=...)`, `vm.Locate.{gradient_peak, midpoint_crossing, half_contrast}`,
    `MetrologyModel.{apply, layout, explain}`, `vm.CaliperTrace` and `vm.ObjectTrace`.
- **Bead tracking** (`measure`).
  - `BeadTracker` refines a prior polyline from caliper evidence and measures the bead
    along the refined curve. Stations uniform in arc length, a strip caliper along each
    station's normal, the bead's edge pair chosen through typed gates, one robust,
    regularised solve for the normal corrections (a banded `LDLᵀ` in `f64` under IRLS)
    with a fold guard, and a separate, stricter final stage that measures without moving
    the curve.
  - `BeadConfig`: `polarity` (`BeadPolarity::{Light, Dark}`), `min_width`, `max_width`,
    `spacing`, `clearance`, `min_margin`, a `BeadCaliper` per stage (`track`, `measure`;
    `BeadCaliper::to_measure_config`) and `BeadTuning` (passes, tolerance, damping, the
    tension and bending lengths, the `RobustLoss`, IRLS iterations, the tangent window and
    the minimum support).
  - `TrackedBead`: the refined `centerline`, which is the next frame's prior; one
    `BeadSample` per station with a `BeadHit` (a `MeasurePair`, its offset and confidence)
    or a `BeadReject` (`Caliper(RejectReason)`, `NoPair`, `Width`, `Offset`, `Clearance`,
    `Ambiguous`); a `BeadSummary` (support, longest gap, `BeadStats`, rejections by
    reason); and a `BeadTrack` (one `BeadPass` per pass, with a `BeadSolve` when the pass
    solved, and `BeadStop::{Converged, PassLimit, TooFewValid}`). `BeadReject` and
    `BeadStop` have `as_str`.
  - `measure::diagnostics::explain_bead` tracks once, through the same code as `track`,
    and returns a `BeadTrace`: `track`'s result to the bit; one `BeadPassTrace` per pass
    with each station's `BeadStationTrace` (point, tangent, normal, offset window, strip,
    `CaliperTrace`, and pair or rejection), the solve's weights and the corrections
    applied; and the final stage's stations. With the `serde` feature, `BeadTrace` and
    `MeasureStrip` serialize.
  - `RejectReason` derives `Hash`. With the `serde` feature, `MeasurePair` and the bead
    results (de)serialize. The prelude gains `BeadTracker`, `BeadConfig` and
    `TrackedBead`.
  - Python: `vm.BeadTracker(config).track(image, prior)` with `config` read and assigned
    and a `float32` or `float64` prior, `vm.TrackedBead` (per-station arrays, reject
    strings, statistics, and `vm.BeadPass` records with an optional `vm.BeadSolve`),
    `vm.BeadConfig`, `vm.BeadCaliper` (`to_measure_config`) and `vm.BeadTuning`.
    `BeadTracker.explain(image, prior)` returns a `vm.BeadTrace`: each pass as a
    `vm.BeadPassTrace` of per-station arrays with a `vm.CaliperTrace` per station, and the
    final stage as `vm.BeadStationTrace`s.
  - `docs/performance.md` gives the tracker's accuracy, convergence basins and speed, how
    it behaves on real concrete cracks (the DamSegment dataset), and how well a ridge
    detector finds a prior when there is none. `tools/bead_eval/` reproduces the
    real-data numbers offline. It also evaluates a prototype that chooses both walls
    along the whole curve at once, against the tracker, on the cracks and on synthetic
    beads with known walls.
- **Robust fitting** (`fit`): `fit_line`, `fit_circle` (Taubin then Gauss–Newton) and
  `fit_ellipse`, with `RobustLoss::{Huber, Tukey}` (annealed) and `RansacConfig`. Every fit
  reports `rms`, `max_dev` and `n_used`.
- **Segmentation** (`segment`): Otsu and adaptive (local-mean) thresholding,
  connected-component labelling with C4 or C8 connectivity and per-component
  `ComponentStats`, marker-based `watershed` that partitions plateaus and draws 1 px
  boundaries, and `grow_regions`, which grows regions bounded by a `ContourGraph`.
- **Contour geometry** (`contour`): `ContourBuildConfig::record_geometry` with per-edge
  `tangents`, `curvatures` and `arc_params`,
  `ContourGraph::{iter_edges_by_length, filter_edges_min_length}`, and
  `contour::smooth_polyline` (Gaussian polyline smoothing).
- **Image warping** (`warp`): `Map::{affine, projective, polar, log_polar, from_fn}` and
  `apply` / `apply_with_mask` with a validity mask.
- **Calibration bridge** (`metric`).
  - `CameraModel`, `PinholeIntrinsics`, `BrownConrady5`, `Pose3`, `Plane3`, `PlaneGrid`.
  - `pixel_to_plane`, `plane_grid_map`, `undistort_map`.
  - Importers for calibration-rs rig exports and `table_calibration` JSON.
- **Cross-correlation** (`corr`): `CorrTemplate`, `find`, `find_topk` over corrmatch, and
  `displacement` with optional Lucas–Kanade refinement.
- **LSD line segments** (`lsd`).
- **Primitives.**
  - `Pixel` trait over `u8`/`u16`/`f32` with one generic entry point per algorithm.
  - `Pyramid` with optional binomial pre-smoothing (`PyramidConfig`, `PreSmooth`), and
    `level_to_base` / `base_to_level`.
  - `DirectionField` with lazy tiling (`TiledField`).
  - `Circle2f` / `Ellipse2f` / `Conic2f`, `Rect2f`, transform helpers, and a `prelude` in
    both crates.
  - Morphology over a `StructuringElement` (`Square` or `Disk` of any radius):
    `erode_binary`, `dilate_binary`, `open_binary`, `close_binary`, plus `thin_binary`
    (Zhang–Suen) and `chamfer_distance` (Borgefors 3-4-5). The 3×3 alias functions are
    removed (`StructuringElement::Square(1)` covers them).
- **Python bindings** (`vm-python`, import name `vision_metrology`) for 2-D edges,
  morphology and every domain module except `laser`, with `uint8`/`uint16`/`float32`
  dispatch, `.pyi` stubs and `py.typed`. The vm-python README lists what is bound.
- **Examples:** one per module (`pyramid`, `edge_1d`, `edge_2d`, `contour_graph`,
  `morphology`, `line_segments`, `segmentation`, `laserline`, `shape_matching`,
  `measure_circles`); end-to-end programs (`inspect_canend`, `align_crops`, `pose_audit`,
  `birdseye_mosaic`); `bead_track`, which tracks a synthetic bead from a perturbed prior
  and draws its rejected stations by reason; and `caliperbench_run`, which runs strip
  calipers over a CaliperBench requests file through its JSONL protocol. Its
  `gradient_parabolic`, `gradient_integer` and `midpoint_crossing` methods return the same
  rows as CaliperBench's baselines (a golden cross-check pins it). Python scripts are in
  `examples/python/`.
- **Docs:** guides for shape matching, measurement and bead tracking, and a performance and
  accuracy page.
- **Public datasets** (`tools/datasets/`): a registry of the external datasets used for
  real-data numbers, with each one's licence as stated at its source, a standard-library
  fetch script that verifies SHA-256 checksums into the git-ignored `data/`, and committed
  dev/test splits of IDs. DamSegment (split by image) and HPatches (split by sequence)
  are registered.
- **Synthetic sequence benchmark** (`tools/sequence_bench/`): a deterministic generator of
  image sequences with exact truth, in the neutral `sequence.json` manifest. A curved
  ribbon with asymmetric, variable-width walls is laid on a textured substrate that moves
  rigidly under one to three affine or projective views, with box-integrated rendering
  and a camera handover. Each nuisance is switchable: camera-fixed highlights and shading,
  occlusions, a parallel line, a distractor also present in the blank, dropped frames, a
  gap, injected registration error, camera motion and a bead that slides on its
  substrate. The truth holds the poses per frame, the walls per station, the visibility per
  frame, view and station, and the cap rims. Named presets cover the synthetic acceptance
  cases of fusion, the planar rig and bead ends. A self-check measures the rendered walls
  independently. Byte-identical output and the truth are tested in CI.
- **Cross-section annotation** (`tools/registration_eval`). `annotate.py` serves a
  loopback page that proposes stations on a curve per frame: uniform with a fixed seed,
  plus hard spans and stations the annotator adds. The annotator places both boundaries
  on a cubic or `ProfileSampler` profile along the normal, sampled every 0.05 px, with
  0.05 px nudges and a not-visible mark. Every section is annotated twice in two
  shuffled, blind passes. Annotations go to a file that the manifest's `annotations`
  names, and that file stays with the data. `annotations_eval.py` reports an operator's
  wall bias and σ, its width error and its coverage, with the annotator's σ from pass 1
  against pass 2 beside them. It writes aggregates only by default. The README holds the
  protocol: how to choose sections, how many, and how to keep held-out sequences apart.
- **Hand-annotated cross-section benchmark, stations frozen** (`tools/bead_eval`,
  `tools/datasets/annotations/`). HRF (retinal vessels, CC BY 4.0) is registered with
  checksums and a split by image. It has 12 dev and 33 test images.
  `crosssections.py` derives centrelines from the HRF vessel masks and the DamSegment
  crack masks, and picks 120 stations per dataset, 36 dev and 84 test. The stations are
  chosen by a seeded rule, stratified by width and contrast, away from junctions and
  isolated across the normal. It writes a `sequence.json` per dataset that `annotate.py`
  opens. The stations are committed with no annotations yet, under CC BY 4.0 with
  attribution to the source datasets. `crosssection_eval.py` runs the tracker in its
  per-station and coupled pairing modes along each annotated curve. It reports wall bias
  and σ, width error and coverage with 90% bootstrap intervals over images, beside the
  annotator's σ. `crosssection_synth.py` writes synthetic mask-wall annotations for
  testing, outside the repository only. `tools/check-invariants.py` checks that a
  committed annotation file belongs to a verified dataset, carries a licence and is
  never synthetic. Frames of a manifest may share a file, and `annotate.py` keeps a
  resumed file's profile reach.
- An accuracy regression suite with pinned envelopes; its strip and caliper rows run on
  CaliperBench's pixel-integrated image model: each `Locate` method on steps, bar centre
  and width, oblique strips, and rect, arc and radial calipers; its bead rows pin the
  tracker's centre, width and refined curve. Benches for matching, measure, bead tracking,
  warp, corr, segment, LSD with fitting, morph and edge1d.

### Changed

- **Breaking:** dropped redundant `_u8`/`_f32` suffixes from `sample_bilinear`,
  `filter::{box_mean, binomial, gaussian}`,
  `morph::{erode_binary, dilate_binary, open_binary, close_binary, thin_binary, chamfer_distance}`,
  and `segment::{otsu_threshold, adaptive_threshold, label_connected_components}`, and
  removed the four `morph::*_3x3_binary_u8` aliases.
- **Breaking:** `contour::build_graph_from_detector_output` (and Python
  `build_contour_graph`) and `matching::diagnostics::match_point_scores` are now generic over
  `Pixel` (`u8`, `u16`, `f32`).
- **Breaking:** public extensible enums across `vm-primitives` and `vision-metrology` are
  marked `#[non_exhaustive]` (dichotomies such as `Connectivity` and `EdgePolarity` stay
  exhaustive).
- Derived `Debug` (`CorrTemplate`, `TranslationEstimator`, `SimilarityEstimator`,
  `LsdDetector`, `CcLabel`, `GradientBuffers`, `TiledField`) and `PartialEq`
  (`LaserExtractConfig`, `LaserExtractTuning`, `LaserLine`, `Node`, `ComponentStats`,
  `DoGKernel1D`, `LevelCrossing1D`).
- **Breaking:** `DoGKernel1D` fields are private behind `sigma()`, `radius()`, `g()`, and
  `dg()` getters.
- **Breaking:** removed inert/dead surface: `Edge2DConfig::border` (and Python
  `EdgeConfig.{border_mode, border_constant}`), `CorrSearchTuning::parallel` (and Python
  `CorrSearchTuning.parallel`), and `Image::as_contiguous_slice_mut`; privatized
  `measure::diagnostics::layout_object`.
- **Breaking:** decoupled the `serde` Cargo feature of `vision-metrology` from `matching`;
  enabling `serde` alone no longer pulls in `matching`, while `ShapeModel` persistence
  requires both `matching` and `serde`.
- The pyramid's `PreSmooth::Binomial121` now runs through the `filter` FIR. The result is the
  same filter, and the output differs only in `f32` rounding order.
- **Breaking:** each domain module of `vision-metrology` is a default-on Cargo feature.
  Names live at their module path; the flat crate-root re-export of domain types is gone,
  and `prelude` replaces it.
- **Breaking:** the `_u8`/`_u16`/`_f32` variants of one operation merge into one function
  generic over `Pixel`, for example `Edge2DDetector::detect` and
  `Edge1DDetector::{detect_in, detect_in_ref}`.
- **Breaking:** `Edge2DConfig::hysteresis` (`Hysteresis::{Auto, Manual { low, high }}`)
  replaces `low_thresh` / `high_thresh`, whose `0.0` meant "choose for me", and
  `Edge2DConfig::pre_smooth` is removed: `SmoothKind::None` switches pre-smoothing off.
- **Breaking:** `LaserExtractConfig` keeps what counts as a stripe (`axis`, `min_score`,
  `min_width`, `max_width`) and moves the search fields into `tuning`
  (`LaserExtractTuning`). `enable_smoothing` becomes `tuning.smoothing`
  (`CenterSmoothing::{None, Median { half_window }}`); 0.1.0's smoothing is
  `Median { half_window: 2 }`.
- **Breaking:** `LaserExtractor::extract_line` replaces `extract_line_{u8,u16,f32}` and
  returns `Result`: a missing or mismatched transposed view is an `Error::InvalidConfig`
  instead of a panic. `best_pair_with_prior` and `coarse_center_{u8,u16,f32}` are not
  public.
- **Breaking:** `PyramidF32` becomes `Pyramid`, with one generic `build` (and
  `build_with` for a `PyramidConfig`) in place of `build_from_{u8,u16,f32}`; `ensure` is
  private. Levels are `f32`. The `downsample2x2_mean_*` functions are not public;
  `Pyramid` is the entry point.
- **Breaking:** `Edge1DConfig` gains a `derivative` field (`Derivative1D`), and the
  parabolic peak offset is clamped to ±0.5 samples, the most a strict local maximum can
  produce (±1.0 in 0.1.0).
- **Breaking:** `Point2f` / `Vec2f` are nalgebra aliases (`Point2<f32>` /
  `Vector2<f32>`), so nalgebra is a dependency. `Vec2fExt` adds `perp`, `cross` and
  `normalized_or_zero`, which returns the zero vector for a zero input; nalgebra's
  `normalize` returns `NaN` there.
- The crates accept nalgebra `>=0.34, <0.36`, so a crate that also uses calibration-rs
  (nalgebra 0.34) can depend on them with one nalgebra in its graph. Cargo picks 0.35 for
  a fresh lock; run `cargo update -p nalgebra@0.35.0 --precise 0.34.<n>` once to unify.
  CI tests 0.34.0 and the newest 0.35, and builds such a downstream crate.
- **Breaking:** `Error` is `#[non_exhaustive]` and adds `InsufficientData`, `Degenerate`
  and `InvalidConfig`.
- The crates declare `rust-version = "1.91"`.
- **Breaking:** `ShapeModel`, `ShapeModelLevel` and `ModelPoint` no longer implement
  `Serialize`/`Deserialize`. The stored format is private document types, unchanged byte
  for byte, so files saved before still load. Persist a model with
  `ShapeModel::{save, load, to_bytes, from_bytes}`.
- **Breaking:** `ShapeModelLevel` and `ModelPoint` are private, and
  `ShapeModel::{levels, level, smooth, pre_smooth}` are gone.
  `ShapeModel::level_info(i)` returns a `matching::diagnostics::LevelInfo` (`points`,
  `radius`, `angle_step`, `scale_step`); `point_count(i)` counts a level's points, and
  `model_geometry(i)` copies them out. Python adds `ShapeModel.level_info` and
  `vm.LevelInfo`.
- **Breaking:** `ShapeModelConfig` keeps what the model is (`min_contrast`, `origin`,
  `reference_angle`, `angle_range`, `scale_range`, `polarity`) and moves the extraction
  effort into `tuning` (`ShapeModelTuning`: `num_levels`, `edge`, `pre_smooth`,
  `max_points`, `min_points_per_level`), as `ShapeSearchConfig` does. Write
  `cfg.tuning.max_points`, or `tuning: ShapeModelTuning { max_points, ..Default::default() }`
  in a literal. Python's `ShapeModelConfig` keeps its flat keywords.
- **Breaking:** `Fit::inliers` always lists the indices of the points the fit used, in
  ascending order, so `inliers.len() == n_used`; it is no longer empty when every point
  was used. Drop any `inliers.is_empty()` "all points" check.
- **Breaking:** `MetrologyFit::{rms, max_dev, n_used}` are removed; they repeated
  `MetrologyResult::{rms, max_dev, n_used}`. Read the residuals off the result, or off
  the matched `Fit` (`MetrologyFit::Circle(f) => f.rms`).
- **Breaking:** the `vision-metrology` prelude is an explicit list, with no glob of the
  `vm-primitives` prelude. `DirectionField` leaves both preludes (import
  `vm_primitives::edge::DirectionField`), and `corr::{find, find_topk, displacement}` leave
  it (call them by module path). It gains `MeasureRect`, `MeasureStrip`, `EdgeSequence`,
  `ScaleHint`, `ScaleInvariantConfig` and `component_stats`.
- **Breaking:** the `vision-metrology` root re-exports only `vm-primitives` types. The free
  functions `sample_bilinear_at`, `sample_bilinear_f32`, `sample_nearest`,
  `similarity_from_parts`, `similarity_parts`, `transform_point`, `transform_vec` and
  `wrap_angle` are reached through `vision_metrology::vm_primitives::…`.
- **Breaking:** `measure::diagnostics::ObjectTrace` drops its parallel `placements` and
  `calipers` vectors for one `calipers: Vec<CaliperDiagnostics>`, each with the caliper's
  `placement` and its `trace`. Read `c.placement` and `c.trace` instead of zipping. Python
  mirrors it: `ObjectTrace.calipers` is a list of `vm.CaliperDiagnostics`, and
  `ObjectTrace.placements` is gone. The lab's HTTP and Tauri outputs are unchanged.
- Internal: `measure` holds two crate-private numerical cores (ADR-0020). One is an exact
  layered min-path with max-marginals, for the coupled two-boundary extraction and the
  bead-end rim. The other is a robust Whittaker smoother, on which `BeadTracker`'s
  regularised solve now runs, with its results unchanged to the bit. No public API
  changes, and there is nothing new to bind.

### Removed

- The unused `rayon` feature and the `vm-gallery` crate.
- The dev-only `trace-cands` feature and its stderr instrumentation in
  `ShapeMatcher::find`. Time the call from outside.
- The hidden `pyr::bench_downsample2x2_mean_to_f32_into` hook. `Pyramid::build` is the
  way in; the `downsample` bench measures one level through it under the same IDs.
- **Breaking:** `core::{to_f32, to_f32_u16}`. Level 0 of a `Pyramid` is the `f32` copy
  (`pyr.build(&view, 1); pyr.level(0)`), or map a row with `Pixel::to_f32`.
- **Breaking:** `edge::best_edge_pair_in_row_u8`. Call
  `best_edge_pair(det.detect_in_ref(view.row(y), &cfg), &pair_cfg)`.
- **Breaking:** `core::map_index` is crate-private; sample through `BorderMode` with
  `sample_nearest` / `sample_bilinear_f32`.
- `core::Angle`, `fit::fit_conic` and its Bookstein solver, and
  `metric::{normalized_to_pixel, pixel_to_normalized_linear}` (the last two are now
  crate-private). Use `wrap_angle` for angles, `fit_ellipse` for ellipses (it reports
  residuals), and `distort_pixel` / `undistort_pixel` for the camera model.
- **Breaking:** `contour::Node::degree`; read `incident_edges.len()`. `Node::idx` is
  crate-private (`p` is the node's position).
- `GraphEdge::compute_geometry` and `ContourGraph::compute_all_geometry`; set
  `ContourBuildConfig::record_geometry` to get `tangents`, `curvatures` and `arc_params`.
- `Pixel`'s accumulator items (`Acc`, `to_acc`, `acc_to_f32`, `as_f32_slice`) move to its
  sealed supertrait, and the unused `acc_mean4` is gone. `Pixel` keeps `ZERO`, `to_f32`
  and `from_f32_sat`.

### Fixed

- **Behaviour change: `Edge2DDetector` edgels no longer stay on pixel centres.**
  `Subpix2D::ParabolicAlongNormal` fitted its parabola to the non-maximum-suppressed
  magnitude, whose two neighbours on a one-pixel ridge are zero, so it never moved an
  edgel. It now fits the pre-suppression gradient magnitude at the pixel and its two
  neighbours along the image axis closest to the normal, and suppression compares along
  the same axis. Edgel positions move by up to ½ px, and an edge at 30° or 45° gives one
  edgel per row instead of two, so detection returns fewer edgels on oblique edges.
  Shape models built from edgels change with them. The phase-sweep and real-data numbers
  are in `docs/performance.md` (issue #99). `Edge2DConfig::border` is documented as
  having no effect, which was already the case.
- **Contour graphs shattered into fragments** because the edgel mask was not thinned.
  `ContourBuildConfig::thin` (on by default) thins it before tracing.
- **A reused `Edge1DDetector` could differ from a fresh one**, because it kept its kernel
  for any σ within `f32::EPSILON` of the cached one, and it allocated a new kernel for any
  other σ. It now compares σ exactly and refills its kernel buffers in place, so a caliper
  moved across strips of slightly different spacing no longer allocates, and a reused
  detector matches a fresh one bit for bit.
- **`cargo test --release` failed the caliper bit pin** on aarch64 macOS. An optimised
  build lowers a `sin`/`cos` pair to one `sincos` call, which differs from separate
  `sinf`/`cosf` by an ulp on some inputs. The pin now holds one hash per build profile and
  documents what it guarantees. A new CI job runs the workspace tests in release on Linux,
  Windows and macOS.

### Lab

- **An interactive workbench** in `lab/`. The browser build runs over a FastAPI server and
  the Python bindings; the desktop build (Tauri) calls the Rust library directly. Contract
  fixtures keep the two in agreement.
- **Screens:** Library, Teach, Find, Verify, Measure (pixels, or millimetres with a
  calibration loaded), Align, Motion and Mosaic (browser only).
- **Teach** is a workbench: an editable region; a contour inventory linked to the canvas
  (sort, filter, keep or drop, keyboard stepping, sweep-select); a datum handle for the
  origin and 0° direction; and per-level model point counts.
- **Find** lists its matches in an inventory linked to the canvas: score, position, angle,
  scale and support, sortable by column. Hovering a row or a match highlights both, a
  click selects on either side, `↑` / `↓` step, `F` frames the match and `Esc` clears it.
  The selected match is the instance Verify compares. On the desktop, Find runs the same
  search across every frame; each frame shows its own matches, and the frame strip and
  menu mark the frames where the model was not found.
- **Measure** lists every caliper of every object, linked to the canvas the same way: hit
  or rejection reason, edge position, residual against the fit and amplitude, filtered to
  all, hits or rejected. The selected caliper's intensity profile is drawn along the
  caliper, with the nominal and found edges marked.
- **The canvas** keeps image and overlays registered at any window size and zoom, with
  pixel-centre-correct overlays, standard zoom controls and layer toggles. Frames open at
  fit. The focused region moves with the arrow keys (Shift ×10) and resizes with Alt +
  arrows. Contours are drawn batched and picked through a spatial index, and a sweep
  selects every contour it touches.
- **Frames and files.** A strip of thumbnails in the header switches frames on every
  screen, and `[` / `]` step through them. The Library takes images dropped anywhere on
  the window, or picked; the desktop app opens them by path, and the browser build uploads
  them.
- **The inspector** is resizable and remembers its width. Region, datum origin and crop
  rectangle are edited as vectors with units, and a numeric field keeps what is typed
  while it is focused.
- **The desktop app** opens folders by path, caches image tiers on disk, runs heavy work
  off the UI thread, batch-finds across a set, and shows a crash screen instead of a blank
  window.

## [0.1.0] – 2026-02-08

### Added

- Initial release:
  - a 2×2 mean image pyramid;
  - 1-D derivative-of-Gaussian edges and opposite-polarity edge pairs;
  - laser stripe centrelines with coarse-to-fine ROI and continuity;
  - 2-D subpixel edgels;
  - a junction-aware contour graph;
  - 3×3 binary morphology (erode, dilate, open, close).
