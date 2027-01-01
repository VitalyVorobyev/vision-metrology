# Performance and accuracy

How fast the operators are, how accurate they are, and where they fail. This page holds
the headline numbers. The full tables, settings and failure analysis are in the
[evidence files](#evidence-files).

- **Accuracy** is measured on synthetic images, where the true geometry is known. The test
  suite enforces it.
- **Real images** show behaviour under stated conditions. Their references are read by eye
  or drawn by hand, so they test robustness, not subpixel accuracy. Reduced photographs are
  the exception: the shift between two reductions is known exactly.
- **Timings** use one thread on an Apple M4 Pro in release mode. They depend on the image
  and the settings, so each row names its scene. They were measured with
  little other work on the machine, except the comparisons with libblur.

## What is proven

- **Proven:** a number against truth that does not come from this library, on real images that chose no setting.
- **Partly:** on real images, but the truth is approximate, the second image was computed from the first, the images chose a setting,
  or only a part of the task was checked.
- **Not proven:** on simulated or drawn data only, or real images say otherwise.

No task is fully proven.

| Task | Verdict | Data | Result | What is missing |
|---|---|---|---|---|
| Find a textured patch again, to a fraction of a pixel | **Partly** | 96 patches of 16 public photographs. The second image is computed from the same photo, so the shift is known | [0.005 px](evidence/reduced-photographs.md#correlation-before-and-after) with the subpixel phase; 0.8% at another place | Two exposures of one scene, and scenes that repeat the patch |
| Find a taught part | **Partly** | Private can ends in six folders; one circuit board | [256 of 256](evidence/matching.md#real-data-shape-matching) frames; [42 of 43 pads](evidence/pcb.md#pcb-examples). Models of few points match in [wrong places](evidence/reduced-photographs.md#what-it-shows), at a median score of 0.98 | Labelled poses, hidden parts, several boards |
| Measure a length in millimetres | **Partly** | 30 images of a printed board | [1.35 mm: 0.03 µm off](evidence/physical.md#table-set-lengths), spread 2.8 µm. A white square reads 7 µm too wide | A certified size: scale and truth are the same print. Edges above the plane |
| Repeat a dimension on a real part | **Partly** | 35 private pressed parts under three lights | [0.11 to 0.21 px](evidence/repeatability.md) on 8 of 10 lengths, up to 0.77 px on the others | A part of certified size |
| Trust the stated standard deviation | **Not proven** | The same parts; the printed board | [Too small for 6 of 12](evidence/repeatability.md#is-the-stated-sigma-right) dimensions, by up to 2.8 times, and [about 5 times](evidence/physical.md#table-set-lengths) on the board. It is right for [independent noise](evidence/dimensions.md) | What all calipers read alike: [add an allowance](dimensions.md#what-the-standard-deviation-covers) |
| Trace outlines as lines and arcs | **Partly** | A part of one photo; an AI model, not a person, read the outlines and widths from it | [99% within 2 px](evidence/pcb.md#outlines-and-widths-of-traces), 72 right pieces and 1 false; widths 0.35 px rms, where two readings differ by 0.37 px | Labels by a person, other photos, solder joints |
| Find straight edges as segments | **Partly** | Seven edges of one photo | [81% covered](evidence/pcb.md#straight-edges), 0.21 px off | Ends, false segments, other photos |
| Follow a ribbon or a crack | **Partly** | 8680 public cracks with hand-drawn masks | [85% of the calls](evidence/ribbon.md#real-data-ribbon-tracking-on-damsegment-cracks) lock. Of the others 91% still report good support, 0.5 or more | The width, and a real ribbon of adhesive |
| Follow one edge | **Partly** | Straight and round edges on reduced photographs | [0.012 and 0.003 px](evidence/reduced-photographs.md#reduced-4-times-lens-noise-of-1-grey-level) with the phase | Wrong locks on real images |
| Pick parts by blob analysis | **Not proven** | One photo, which chose the threshold and the area | [41 of 43 pad holes, 6 extra](evidence/pcb.md#pad-holes-as-blobs) | Labelled regions in uneven light, and parts that touch |
| Find defective parts | **Partly** | 107 private parts | [Missed](evidence/surface.md#good-and-defective-parts) 1 to 15 of 28 defective parts of one product, by light, and 12 of 33 of the other; false alarms on 0 to 3 of 22 or 24 good ones. AUC 0.099 higher than with one good part | Where the defect is |
| Register two frames | **Partly** | Two private sequences; reduced photographs | [6 to 27%](evidence/registration.md#real-data-masked-translation) of the pairs accepted; [0.007 px](evidence/reduced-photographs.md#masked-registration-before-and-after) on parts and 0.005 px on images of the eye, and no result on 16% and 23% of the tries. The strips and the photographs that the method was not chosen on were run with version 0.5.0 only. With a background clipped to black or white, shifts of drawn scenes with hard edges are good to about 0.1 px (rms) only | A real motion that is known |
| Join cameras to a mosaic | **Partly** | One pair of cameras | [1 µm short](evidence/physical.md#table-set-heights-and-mosaic) over 1.35 mm across the seam | A plane whose height is known from elsewhere |
| Read a height from a laser stripe | **Partly** | 117 profiles of a flat plate | [0.003 mm off, spread 0.08 mm](evidence/physical.md#laser-set); 1.4% false points. With a lit target in view and no stripe, [52% of the columns](laser.md#a-lit-target-in-view) report one by default | A known height, and shiny surfaces |
| Measure steps, gaps, ribbons and volumes on profiles | **Not proven** | Simulated scans | [Gap to 0.04 mm, step to 0.001 mm](#accuracy-envelopes) (bias) | Scans of parts with known heights |

## Speed

On photographs. All but the 2-D edges are the times of the
[examples](https://vitalyvorobyev.github.io/vision-metrology/performance/), which have the date and the commit of each:

| Operation | Scene | Time |
|---|---|---:|
| Shape matching, full 360° | 43 pads on a circuit board, 960×720, score 0.65 | 36.9 ms |
| 2-D edges | Traces on a circuit board, 960×699 | 2.8 ms |
| Contours | The same photo: edges, graph, lines and arcs, before the present choice of lines and arcs | 28.1 ms |
| Line segments | Arduino board, 960×720, full resolution, 1124 segments | 28.5 ms |
| Calipers and circle fit | 48 calipers on the far rim of a bearing's bore | 0.33 ms |
| Ribbon tracking | A crack in concrete, 197 stations | 1.0 ms |
| Masked translation | A tabletop photo and its shifted copy, 480×320, before its last change | 5.6 ms |

On synthetic frames of 1280×1024:

| Operation | Scene | Time |
|---|---|---:|
| Shape matching, full 360° | 800-point model, clean / heavily cluttered | 1.6 / 2.7 ms |
| Shape matching, tracked | ±60 px, ±10° around a prior | 0.70 ms |
| Shape matching over scale | 0.8–1.25×, full 360° | 7.8 ms |
| 2-D edges | one slanted step | 2.0 ms |
| Gaussian, σ 2 | an `f32` image | 1.33 ms |
| Median, 3×3 | a `u8` image | 0.24 ms |
| Ribbon tracking | 300 stations, 3 passes and the final stage | 2.7 ms |
| Masked translation | with refinement and the regional check, before its last change | 34 ms |

Edge detection costs more on a textured photo than on a clean frame, because its cost grows
with the number of edges. All operators are in [speed](evidence/speed.md), and the filters are
compared with libblur in [filters](evidence/filters.md).

## Accuracy in ordinary conditions

On synthetic data, with known truth. Each row is the worst of its conditions, so most are better.

| Operator | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| `Edge2DDetector`, one edge point | px | 0.031 | 0.029 | 0.046 / 0.043 |
| `Edge1DDetector`, one edge point | px | 0.032 | 0.057 | 0.048 / 0.086 |
| `Caliper` (rect), one edge point | px | 0.070 | 0.019 | 0.105 / 0.029 |
| `fit_circle` radius and centre, arcs of 90° and more | px | 0.0332 | 0.1349 | 0.05 / 0.21 |
| `ShapeMatcher` translation | px | 0.003 | 0.011 | 0.02 / 0.03 |
| `ShapeMatcher` rotation | deg | 0.000 | 0.001 | 0.05 / 0.05 |
| `LsdDetector` position across the segment | px | 0.0450 | 0.0302 | 0.07 / 0.046 |
| `corr::find` position, oblique texture | px | 0.0107 | 0.0046 | 0.016 / 0.007 |

- **One edge point:** a straight edge at 0 to 45°, without blur up to a blur of σ 1 px, without noise and with a noise
  of σ 2 grey levels. The settings are the defaults, with a σ of 1 px for `Edge1DDetector`. The error depends on where
  the edge lies between pixels, and the bias is that of the worst place. For a caliper it falls to 0.044 px at a blur
  of σ 1 px ([phase sweep](evidence/edges-and-calipers.md#sub-pixel-phase-sweep-and-the-locking-index)).
- **`fit_circle`:** 40 points with a uniform noise of up to 0.15 px, and up to 10% of them outliers.
- **`ShapeMatcher`:** images without noise and `Refinement::LeastSquares`. The bias is the mean over the places or angles.
- **`LsdDetector`:** a blur of up to σ 2 px and a uniform noise of up to 5 grey levels. **`corr::find`:** up to 1
  grey level.
- **A real part adds its own errors.** The light on a rounded edge moved one edge by 0.03 to 0.19 px on
  [pressed parts](evidence/repeatability.md#how-much-one-edge-is-off).

## Accuracy envelopes

The same operators and more, up to conditions in which they are hard to use, such as a blur of σ 3 px with 5 grey
levels of noise. **These are the limits, not what to expect.** The rows of `Edge1DDetector`, `Edge2DDetector` and
`Caliper` do not look for the worst place within a pixel, so without much blur the bias above is the larger one.

Masked translation: analytic f32 texture at nine subpixel shifts,
independent masks excluding a central rectangle, gain 1.3 and offset 17, and five
deterministic trials per cell. The noisy sweep adds independent uniform noise up to
5 grey levels to both images; values below are the worst per-axis cell bias and spread.

| Operator | Unit | Worst bias | Worst σ | Envelope bias / σ |
|---|---|---|---|---|
| masked translation, clean | px | 0.0000 | 0 (deterministic repeats) | 0.002 / 0.000001 |
| masked translation, noise 0/2/5 GL | px | 0.0021 | 0.0109 | 0.0035 / 0.016 |
| translation, fine texture (blur of σ 1 px), noise 3 GL | px | 0.0104 | 0.0041 | 0.016 / 0.0065 |
| translation, blur of σ 1.5 px, noise 3 GL | px | 0.0044 | 0.0052 | 0.007 / 0.008 |
| translation, blur of σ 3 px, noise 3 GL | px | 0.0041 | 0.0110 | 0.0065 / 0.017 |

The last three rows are Gaussian-blurred white noise with a contrast of 25 grey levels in a 96 px window, `u8`, with 24 draws
of Gaussian noise at each of 15 subpixel shifts, whole pixels and their neighbourhood included.

Additional tests cover independent validity masks, excluded non-finite pixels, static
distractors, odd dimensions, strided views, unequal image sizes, predicted motion,
forward/backward closure, repetitive patterns, search limits, refinement budgets,
noise-dependent covariance and intensity-unit invariance. An observable 0.01 rad
rotation is rejected as a translation-model mismatch. A single textured quadrant
reports that regional consistency is unavailable. The stated standard
deviation is 0.92 to 0.98 times the scatter in the last three rows; it does not include the bias.

Each row sweeps a synthetic fixture with known subpixel ground truth. It reports the worst
bias and standard deviation found anywhere in the sweep. The envelope is what
`tests/accuracy.rs` enforces, at about 1.5× the measured value.

The first table's fixtures are anti-aliased edges from an analytic Gaussian-CDF profile,
with seeded uniform noise of up to 5 LSB, quantized to `u8`.

| Operator | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| `Edge1DDetector` position | px | 0.042 | 0.095 | 0.07 / 0.15 |
| `Edge2DDetector` position | px | 0.100 | 1.596 | 0.15 / 2.40 |
| `Edge2DDetector`, pieces too many of the two sides of a bar | count | 0 | 0 | 0.1 / 0.1 |
| `Edge2DDetector`, length lost where a bar fades | % | 1.25 | 1.37 | 1.9 / 2.1 |
| `Caliper` (rect) position | px | 0.026 | 0.062 | 0.05 / 0.12 |
| `fit_circle` radius and centre | px | 0.400 | 1.038 | 0.50 / 1.75 |
| the same, arcs of 90° and more | px | 0.0332 | 0.1349 | 0.05 / 0.21 |
| `ShapeMatcher` translation | px | 0.003 | 0.011 | 0.02 / 0.03 |
| `ShapeMatcher` rotation | deg | 0.000 | 0.001 | 0.05 / 0.05 |
| `ShapeMatcher` distance to the true position, part covered or cut by the frame | px | 0.022 | 0.009 | 0.034 / 0.014 |
| the same with `Refinement::SingleFit` | px | 0.022 | 0.017 | 0.036 / 0.024 |
| `ShapeMatcher` scale, 0.5–2.0× | fraction | 0.0013 | 0.0002 | 0.003 / 0.001 |
| `ShapeMatcher` position under scale, 0.5–2.0× | px | 0.0191 | 0.0048 | 0.04 / 0.01 |
| estimate-then-verify scale, 0.5–2.0× | fraction | 0.0013 | 0.0002 | 0.003 / 0.001 |
| estimate-then-verify position | px | 0.0191 | 0.0048 | 0.04 / 0.01 |
| rectified crop repeatability | 8-bit grey levels | 0.88 | 1.69 | 1.3 / 2.5 |
| `corr::find` position, oblique texture | px | 0.0107 | 0.0046 | 0.016 / 0.007 |
| the same, turned copies | px | 0.0115 | 0.0059 | 0.017 / 0.009 |
| `corr::find` angle, oblique texture | deg | 0.0060 | 0.0041 | 0.009 / 0.006 |
| `corr::displacement`, `Refine::None` | px | 0.0059 | 0.0077 | 0.01 / 0.012 |
| the same on oblique texture | px | 0.2376 | 0.1013 | 0.36 / 0.15 |
| `corr::displacement`, Lucas–Kanade | px | 0.0059 | 0.0088 | 0.01 / 0.014 |
| `fit_ellipse` axes and centre | px | 0.1555 | 0.4420 | 0.24 / 0.67 |
| Ellipse object of a `MetrologyModel`, part of it covered | px | 0.0261 | 0.0498 | 0.04 / 0.075 |
| Rectangle object, half a side covered | px | 0.0198 | 0.0316 | 0.03 / 0.048 |
| Slot object, half a side covered | px | 0.0119 | 0.0487 | 0.018 / 0.073 |
| `LsdDetector` position across the segment | px | 0.0450 | 0.0302 | 0.07 / 0.046 |
| `LsdDetector` angle | deg | 0.0515 | 0.0327 | 0.08 / 0.05 |
| `LsdDetector` ends, half resolution | px | 2.7319 | 4.1180 | 4.1 / 6.2 |
| the same, without blur σ 2 px and 5 LSB noise together | px | 1.5892 | 1.0331 | 2.4 / 1.55 |
| `LaserExtractor` stripe centre | px | 0.0433 | 0.1149 | 0.065 / 0.18 |
| `blob_features` axes and box | px | 0.9666 | 0.4714 | 1.45 / 0.71 |
| `segment_polyline` fillet radius | px | 0.0113 | 0.0268 | 0.025 / 0.046 |
| `segment_polyline` on rounded polygons, noise up to 2 LSB | wrong pieces | 0 | 0 | 0.05 / 0.05 |
| the same, noise of 5 LSB | wrong pieces | 1.1000 | 0.9434 | 1.8 / 1.5 |
| `boundaries`, distance to a rasterised circle | px | 0.1065 | 0.3139 | 0.16 / 0.47 |
| `boundaries`, distance to a rasterised concave polygon | px | 0.2106 | 0.4588 | 0.32 / 0.69 |
| `boundaries`, topology failures / area minus pixel count | count / px² | 0 | 0 | 0 / 0 (exact) |
| `iso_contours`, distance to a blurred disc's edge | px | 0.0251 | 0.0260 | 0.038 / 0.039 |
| `fit_rigid` rotation | deg | 0.0042 | 0.0633 | 0.0065 / 0.095 |
| `fit_rigid` position at the support centroid | point units | 0.0044 | 0.0424 | 0.0066 / 0.064 |
| `fit_similarity` rotation | deg | 0.0077 | 0.0670 | 0.012 / 0.10 |
| `fit_similarity` scale | fraction | 0.0001 | 0.0011 | 0.0003 / 0.0017 |
| `profile::step`, 0.1 to 10 mm at 15° to 45° | mm | 0.0014 | 0.0136 | 0.0021 / 0.021 |
| `profile::seam` gap, sharp and rounded edges | mm | 0.0411 | 0.0571 | 0.062 / 0.086 |
| the same, flush | mm | 0.0017 | 0.0076 | 0.0026 / 0.012 |
| `profile::corner` angle | rad | 0.0004 | 0.0014 | 0.0006 / 0.0021 |
| `Profile::circle` radius of a 90° bend | mm | 0.0007 | 0.0292 | 0.003 / 0.044 |
| `Profile::area`, ribbons of 0.8 and 14 mm² | mm² | 0.0076 | 0.0217 | 0.012 / 0.033 |
| `Profile::extremum`, the crown of the same | mm | 0.0004 | 0.0068 | 0.001 / 0.01 |
| `HeightMap::volume`, 9.4 mm³ | mm³ | 0.0131 | 0.0190 | 0.02 / 0.029 |
| `plane_step`, 0.8 mm | mm | 0.0000 | 0.0006 | 0.0005 / 0.001 |

- **`Edge2DDetector`.** The worst cell is blur σ = 3 with 5 LSB noise at 45°. Its σ is
  noise edgels chained to the line: a quarter of that cell's edgels lie more than 1.5 px
  off it, and the rest have σ 0.69 px and no bias. Every other cell is under 0.35 px, and
  at 30° and 45° up to blur σ = 1 under 0.05 px.
- **`Edge2DDetector` at every angle.** A bar 40 px wide at nine angles from 0° to 133°, six of them within 5° of a
  diagonal, with a blur of σ 1 px. Its two sides must be two edges of the contour graph, with up to 5 LSB of noise.
  In the second row its contrast falls to a tenth along the bar: [evidence](evidence/edges-and-calipers.md#edges-near-45-in-noise).
- **`ShapeMatcher` with hidden parts.** An L-shape 70 px across with 0, 5, 10 or 20 px of an
  arm painted over, or its left side 0, 1 or 5 px outside the frame, at edge blur σ 0.8 and
  1.5 px.
- **`ShapeMatcher` scale.** The worst cell is 0.57×, which reads 0.0013 low. The σ is at
  most 0.0002 at every scale.
- **`LsdDetector` ends.** The worst cell is blur σ 2 px with 5 LSB noise at 90°, where noise
  splits an edge. Position and angle also cover full resolution; the ends do not, because
  splitting is more frequent there. The second row leaves out that blur with that noise, at every
  angle: up to σ 1 px with 5 LSB, or σ 2 px with 2 LSB. Its worst cells are at 7°.
- **`fit_circle`.** The worst cell is a 30° arc (nearly a chord) with 10% gross outliers.
  The second row holds the arcs of 90°, 180° and 360°, with the same noise of up to 0.15 px and the same
  outliers. Its worst cells are at 90°.
- **The stated standard deviation** of a fit and of a dimension agrees with the spread of the
  central 68 % of repeated fits to within 12 %, for independent noise. It leaves out bias, and it is
  too small when calipers overlap or when a fit through few points keeps an outlier:
  [evidence](evidence/dimensions.md).
- **`profile`.** Rendered laser scans at 0.05 mm per pixel, where one pixel is 0.07 to 0.19 mm of
  height, with speckle and noise. The stated standard deviation is 0.9 to 1.3 times the spread for
  most features, and up to 2 times for a gap with a floor or with rounded edges. It does not show
  points that are wrong together, such as a reflection over a whole piece:
  [evidence](evidence/profiles.md#wrong-and-sure-of-it).
- **Scale rows.** Every scale in the sweep found every rotation.
- **`boundaries`.** The masks are binary, rasterised by the pixel-centre rule with no
  anti-aliasing or noise, over 49 phases of the shape against the grid; the polygon is an
  L at five rotations. Distance is signed, positive outside, sampled every quarter pixel
  along the loop. The loop runs on cell boundaries, so its distance to the outline is
  grid quantisation: no point is further than half a pixel diagonal (0.7071 px), which
  the suite also asserts (measured maximum 0.7063 px). Topology (loops, holes, parents,
  clipped flags) and area are exact in every cell, under C4 and C8.
- **`segment_polyline` on rounded polygons.** Polygons with corners of 120° to 45° and radii of 3 to 40 px, with
  `min_segment_points` at 5, where the rounding takes 0.75 px or more off a corner. The value is the mean number of missing or wrong pieces in
  the worst cell, which at 5 LSB is a radius of 12 px at 45°: [evidence](evidence/pcb.md#rounded-corners).
- **`iso_contours`.** A disc with a Gaussian edge profile of σ 0.6, 1 and 2 px at radii
  5.3, 14 and 37.6 px, contoured at half height over the same 49 phases; the error is
  linear interpolation of that profile plus the chords between vertices. It is the
  distance to the mask's own level set, not an accuracy on the image behind the mask.
- **`fit_rigid` and `fit_similarity`.** Their fixture is point pairs, not an image:
  [Pose from point correspondences](evidence/pose-and-rig.md#pose-from-point-correspondences).

## On real images

| What | Result | Conditions |
|---|---|---|
| [Shape matching on a circuit board](evidence/pcb.md#pcb-examples) | 42 of 43 pads, no extras | One board. The score cutoff of 0.65 was chosen on it; at 0.70, 38 are found |
| [Contours on a circuit board](evidence/pcb.md#pcb-examples) | Every probe on traces and bores covered; 50 of 72 on a reflective solder rim. One chain follows 66 to 72 of 72 positions on three mounting holes, and 48 on the fourth | Two photos, probes within 2.5 px |
| [Outlines and widths of traces](evidence/pcb.md#outlines-and-widths-of-traces) | 99% of the outlines within 2 px, 72 right pieces and 1 false. Widths: rms error 0.35 px, mean −0.20 px | A part of one photo without solder joints; labels read from it by an AI model, not a person, whose two readings of a width differ by 0.37 px |
| [Straight edges](evidence/pcb.md#straight-edges) | Segments cover 81% of seven edges, 63 to 98% of each, 0.21 px off on average, checked to 0.5 px | One photo, edges read by eye, within 1.5 px |
| [Template search on reduced photographs](evidence/reduced-photographs.md) | `corr::find` errs by 0.005 px with the subpixel phase, and turned copies by 0.004 px and 0.005°; 0.8% and 1.8% are over 0.5 px off, at another place | 16 held-out public photographs of parts, 96 patches, reduced 4 times, noise of 1 grey level |
| [Calipers on reduced photographs](evidence/reduced-photographs.md) | 0.005 px with the phase on clean edges, as on synthetic ones | The same photographs of parts, 199 edges |
| [Shape matching on can ends](evidence/matching.md#real-data-shape-matching) | 256 of 256 frames, median ZNCC 0.913–0.971 | Six private folders, each with its own model and contrast setting |
| [Rim measurement on can ends](evidence/matching.md#real-data-the-can-end-chain) | Radius σ 0.28–0.31 px over different cans | Two private folders, 50 frames each |
| [Dimensions on can ends under three lights](evidence/repeatability.md) | Error 0.11–0.21 px on 8 of 10 lengths, 0.44 and 0.77 px where an edge is double or the shape does not fit; the stated `sigma` is 0.36–1.38 times the error | 35 held-out private parts; 42 defective ones agree |
| [One contrast threshold for many images](evidence/contrast.md) | Teaching: no unit works on 90% of held-out images, the best on 85% and 43%. Finding: any low value works on 98% | 342 images of private can ends, less the 28 (teaching) and 25 (finding) on which no value works, and 81 HPatches sequences |
| [Defective parts by a learned reference](evidence/surface.md) | AUC above the difference to one good part, for each condition: +0.137, +0.034 (not certain), +0.150 and +0.076; the mean is +0.099 (0.062–0.135) | 107 held-out private parts of two products, the four of six conditions without a known difference in recording. Labels per part: it tells parts apart, not that a defect was found |
| [Ribbon tracking on concrete cracks](evidence/ribbon.md#real-data-ribbon-tracking-on-damsegment-cracks) | 85% (84–86) of 156,240 calls lock onto the crack | 8680 cracks, priors up to 8 px off; the whole dataset, no held-out split |
| [Lengths on a printed board](evidence/physical.md#table-set-lengths) | Distance of like edges, 1.35 mm: bias 0.03 µm, spread 2.8 µm, of which 0.8 µm (0.06 px) is the measurement. A white square reads 7 µm too wide, which depends on the edge operator. The stated `sigma` is 0.19 times the measurement's spread | 30 held-out images of two private cameras, 0.013 mm per pixel; scale and truth come from the same print |
| [Laser stripe against a flat plate](evidence/physical.md#laser-set) | Median of a profile: bias 0.003 mm, spread 0.08 mm; one point scatters by 0.24 px, which is 0.05 to 0.23 mm at 9° between sheet and ray. 1.4% are false, nearly all where there is no light | 117 held-out profiles of a private head with six cameras. A robot supports the scale of its plate to 2%; no height is known |
| [Masked translation on camera strips](evidence/registration.md#real-data-masked-translation) | 6–27% of held-out pairs accepted, by version 0.5.0 | Two private held-out sequences; most rejects are real departures from a pure translation |

**What these do not show.** No row compares a measurement with a calibrated physical size.
The board results come from one board. A crack tracker that locks onto the wrong line
usually still reports good support, so check the lock another way.

## Reproduce

```bash
# the accuracy tables, with their envelopes
cargo test --release -p vision-metrology --all-features --test accuracy -- --nocapture
# photographs: coverage checks, then stage timings
cargo test --release -p vision-metrology --all-features --test real_images
cargo bench -p vision-metrology --all-features --bench real_pcb
# any other operator
cargo bench -p vision-metrology --all-features --bench match_shape
cargo bench -p vm-primitives
```

The crack study needs the public DamSegment dataset; its
[README](../tools/ribbon_eval/README.md) downloads it and runs it. The private folders are
not distributed.

## Evidence files

| File | Contents |
|---|---|
| [pcb](evidence/pcb.md) | Matching and contours on board photos: scores, pose limits, stage timings, allocations |
| [edges-and-calipers](evidence/edges-and-calipers.md) | 1-D and 2-D edges, calipers, subpixel bias, laser profiles |
| [dimensions](evidence/dimensions.md) | The stated standard deviation of fits and dimensions, overlapping calipers, ellipse, rectangle and slot objects |
| [profiles](evidence/profiles.md) | Steps, gaps, bends, ribbons and height maps on rendered laser scans: errors, stated standard deviation, confident wrong results |
| [repeatability](evidence/repeatability.md) | Dimensions on real parts: error between lights, variation of the parts, stated `sigma`, what fails |
| [physical](evidence/physical.md) | Millimetres on real images: lengths, heights, a mosaic, a laser stripe |
| [ribbon](evidence/ribbon.md) | Ribbon tracking: accuracy, ends, convergence, concrete cracks |
| [edge-tracker](evidence/edge-tracker.md) | Single-edge tracking on open and closed curves |
| [curve](evidence/curve.md) | Curve length, frames, projection, offsets |
| [pose-and-rig](evidence/pose-and-rig.md) | Mosaics, pose from point pairs, planar rigs |
| [registration](evidence/registration.md) | Masked translation: phase bias, private strips, the regional check |
| [correlation](evidence/correlation.md) | Template search by correlation: recall over size, blur and rotation |
| [matching](evidence/matching.md) | Matching and measuring can ends |
| [contrast](evidence/contrast.md) | Whether one gradient threshold transfers between images |
| [reduced-photographs](evidence/reduced-photographs.md) | Phase bias, scatter and gross errors on real texture at known shifts |
| [surface](evidence/surface.md) | Defective parts by a learned reference, known defects on drawn parts, thin lines |
| [speed](evidence/speed.md) | Timings of every benchmarked operator |
| [filters](evidence/filters.md) | Filters against libblur |
