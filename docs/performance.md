# Performance and accuracy

Speed depends on image content, search settings and hardware. Timings use one
thread on an Apple M4 Pro in release mode unless stated otherwise. Synthetic
sweeps measure error against known geometry. The real-image examples below
illustrate performance under specific conditions.

## PCB examples

The [Pico board](assets/sources/pico2_pcb.png) has 20 castellated pads on each
long side and three on the right. One top pad supplies the model and counts
toward the total. A detection must be within 5 px of a labelled hole centre.
Each pad and each detection count at most once. The positions are approximate visual labels.

| Proposal minimum | Final cutoff | Grid only | Interpolated | Least squares |
|---|---|---:|---:|---:|
| 0.70 | 0.70 | 42/43 | 41/43 | 39/43 |
| 0.65 | 0.70 | 42/43 | 42/43 | 40/43 |
| 0.65 | 0.65 | 43/43 | 43/43 | 43/43 |

The middle row uses a separate proposal threshold. The lower search
minimum admits more candidates throughout the pyramid. Only one additional
least-squares fit clears 0.70. All searches reached the candidate cap.

There were no extra detections. At 0.65 with least squares, the largest
orientation difference from the nominal board axes was 2.73°. The same
settings found no pads in the bearing or trace photos. Masking three pads
left 40 detections on the 40 visible pads. Rotating the board by 90° and
darkening it by 15 intensity levels gave 43 hits and no extras. The threshold was
selected on this board. Other boards, lighting and distractors need independent checks.

Excluding the teaching pad leaves 42 targets on the same board. With least
squares, a shared cutoff of 0.65 found 42/42 and 0.70 found 38/42. Proposing
at 0.65 and accepting at 0.70 found 39/42. The four
misses at 0.70 were on the bottom row and the right edge. All three settings
produced zero extras on the board and the two negative photos. Every scene
hit the candidate cap.

On this 960×720 board, a shared 0.70 threshold took 57.0 ms per search,
compared with 64.3 ms for the split thresholds and 62.9 ms for a shared
0.65 threshold (Criterion, 15 samples, 1 s warm-up, 4 s measurement).
The extra recall at a final cutoff of 0.70 costs about 7 ms on this scene.

On the [trace photo](assets/sources/pcb_traces.png), count the labelled locations
within 2.5 px of a detected boundary at each stage. The solder rim is an
approximate circle on a reflective joint. Its outline is partly obscured.

| Probe | Edgels | Graph points | Fitted lines and arcs |
|---|---:|---:|---:|
| Two sides of a straight run | 180/180 | 180/180 | 180/180 |
| Diagonal after a bend | 60/60 | 60/60 | 60/60 |
| Two via bores | 72/72 | 72/72 | 72/72 |
| Solder rim | 48/72 | 46/72 | 49/72 |

A fit can cross a gap between observations, which can increase coverage.
These local checks cannot establish connectivity or subpixel accuracy.
The upper boundary continues around the bend and the lower boundary stays
separate along the straight run. Both bore contours close without branches.
A junction marks connected image edges. Reflections also produce junctions.

### Contour continuity

At each reference position, a graph point within 2.5 px counts once.
The best single edge column limits the count to one edge of the graph.
The last column counts consecutive unsupported positions after fitting,
including runs that cross the circle's starting point. Each circle uses
72 positions at 5° spacing. The [Arduino mounting holes](assets/sources/arduino_uno.png)
are approximate 19 px radius circles read from the photograph.

| Rim | Graph coverage | Best single edge | Fitted coverage | Longest missed run |
|---|---:|---:|---:|---:|
| Reflective solder joint | 46/72 | 14/72 | 49/72 | 8 |
| North mounting hole | 72/72 | 37/72 | 72/72 | 0 |
| East mounting hole | 72/72 | 30/72 | 72/72 | 0 |
| Southeast mounting hole | 72/72 | 72/72 | 72/72 | 0 |
| Southwest mounting hole | 72/72 | 31/72 | 66/72 | 5 |

Every hole has complete graph coverage. Only the southeast hole has a single
edge near every sample. Joining fragments indiscriminately could connect the
rim to background texture. These probes cannot distinguish a real junction
from a reflection.

### Pose limits

A synthetic L-shaped bracket is searched at a minimum score of 0.6.
One grid spans ±3° and scales 0.97–1.03. The other spans 177–183° at unit
scale. Each has seven poses near, on and beyond the limits, each with and
without a nine-column occluder. Of the 28 actual poses, 16 are inside and
12 outside. The table counts a hit within 5 px of the transformed model
origin. No run truncated or returned extra instances.

| Policy | Hits | Estimates outside grid | Hits with actual pose outside | Worst position (px) | Worst angle (°) | Worst relative scale (%) |
|---|---:|---:|---:|---:|---:|---:|
| Grid only | 28 | 8 | 12 | 0.647 | 1.000 | 3.163 |
| Interpolation | 28 | 20 | 12 | 0.308 | 0.616 | 3.163 |
| Least squares | 28 | 20 | 12 | 0.026 | 0.0064 | 0.050 |
| Reject fits outside | 8 | 0 | 0 | 0.025 | 0.0008 | 0.035 |
| Fall back to an earlier result | 20 | 0 | 4 | 0.647 | 1.000 | 2.135 |

Errors cover accepted hits only. Even grid-only search allows local steps
beyond the interval during pyramid descent. Strict rejection loses eight
valid poses. Choosing the highest-scoring in-range result from separate
grid and interpolation searches recovers them but also admits four
out-of-range parts. Each result carries its own score and support. This
comparison uses a single object and does not establish a safe inspection
tolerance. Check the fitted pose and measurement uncertainty separately.

### PCB stage timings

Apple M4 Pro, single thread, Rust 1.100 release build, 20 Criterion samples
per operation. These estimates exclude image decoding, Python conversion
and overlay rendering. The machine was shared with other workloads.
Use within-run comparisons. The gallery separately reports short-run medians.

| Operation | Estimate | Confidence interval |
|---|---:|---:|
| Teach one 25 × 31 pad | 44 µs | 42–47 µs |
| Search 960 × 720, score 0.70 | 74.7 ms | 71.6–78.5 ms |
| Search 960 × 720, score 0.65 | 82.0 ms | 80.5–83.4 ms |
| Detect edges on 960 × 699 traces | 20.4 ms | 20.1–20.6 ms |
| Build graph from edgels | 18.6 ms | 18.0–19.1 ms |
| Fit primitives on graph edges | 16.6 ms | 16.1–17.2 ms |
| Detect, build and fit together | 40.6 ms | 40.4–40.8 ms |

In a paired run on the trace photo, recomputing every adjacent fit and copying
each span took 50.0 ms for fitting and 74.7 ms for the full pipeline. Borrowing
contiguous spans and caching unchanged fits gave the last two rows. The rendered
boundaries were identical. Individual edge and graph times were measured
separately under different load.

Caching and borrowing reduced segmentation requests from 533,903 (93.7 MB)
to 122,766 (25.4 MB). Totals include output containers and count the full
request on reallocation. Peak memory can differ.

### Reusing search and stripe buffers

Reuse one matcher for a stream of similar scenes. On the board above, a
cold search made 46 allocation requests (26.3 MB). The next search needed
one request for the result. The number of bytes depends on the platform.

| Warm operation | Allocation requests | Bytes requested |
|---|---:|---:|
| Find all 43 pads | 1 | 2,064 |
| Return at most three matches | 1 | 144 |
| Return one match | 1 | 48 |
| Gather 512 columns from a 512 × 1280 u8 stripe image | 2 | 20,480 |
| Use an existing transpose of that stripe image | 2 | 20,480 |

The stripe extractor returns two vectors, samples and points. It retains
a separate column buffer for each pixel type used. The transpose cost is
excluded. These checks use default smoothing and a continuous six-pixel stripe.

Larger candidate sets can require more scratch. Switching the same matcher
from a two-level model to one level required six requests (11.1 MB), and
returning to two levels took two requests (0.69 MB). Repeating each model
without a depth change needed only the output allocation.

## Speed

Shape matching on a 1280×1024 scene with an 800-point model:

| Operation | Time |
|---|---|
| model creation | 0.49 ms |
| full 360° `find`, clean scene | 3.4 ms |
| full 360° `find`, heavily cluttered scene | 6.5 ms |
| tracked `find` (±60 px ROI, ±10° prior) | 1.5 ms |
| full 360° `find`, `greediness = 0.0` | 5.3 ms |
| `find` over a 0.8–1.25× scale range | 16.8 ms |
| full-frame direction field (not computed during `find`) | 4.0 ms |
| 2-D edge detection, `u8`, full frame | 5.6 ms |

On the cluttered scene the time splits into the top-level sweep (about 2.3 ms) and the
descent of well-scoring candidates (about 4.2 ms).

Scale-invariant search (estimate, resample, verify) is about 2.2–2.4× faster than scanning
the equivalent scale range on the same scene, with the same found-rate and accuracy.

Continuous profiles (`ProfileSampler`, measured 2026-10-16) on a 1280×1024 `u8` frame,
stations on a circle of radius 300 px with radial directions, offsets 0.5 px apart:

| Operation | σ 1 px | σ 2.5 px |
|---|---:|---:|
| 100 stations × 11 offsets | 128 µs | 572 µs |
| 100 stations × 41 offsets | 495 µs | 2.05 ms |
| 400 stations × 11 offsets | 510 µs | 2.17 ms |
| 400 stations × 41 offsets | 2.00 ms | 6.29 ms |
| one strip caliper, 40 px, 41 samples (`Derivative::Continuous`) | 5.4 µs | 23.5 µs |

A sample costs about 0.12 µs at σ 1 px and 0.4–0.5 µs at σ 2.5 px, growing with the
support's `π (4σ)²` pixels. The same strip with the default derivative takes 0.39 µs.

Other operators:

| Operation | Time |
|---|---|
| `fit_circle`, 500 points | 2.6 µs |
| `fit_circle`, 500 points, Tukey loss | 4.2 µs |
| `fit_line`, 500 points | 1.7 µs |
| `fit_ellipse`, 100 points | 1.6 µs |
| `fit_ellipse` with RANSAC, 1000 points | 430 µs |
| `fit_rigid` / `fit_similarity`, 100 pairs | 1.06 / 1.08 µs |
| `fit_rigid`, 100 pairs, Tukey loss | 2.2 µs |
| `fit_rigid`, 1000 pairs | 8.3 µs |
| `fit_rigid` / `fit_similarity`, 100 pairs, RANSAC (200 draws) and Tukey | 20 / 34 µs |
| `fit_rigid` / `fit_similarity`, 1000 pairs, RANSAC (200 draws) and Tukey | 170 / 287 µs |
| `warp::Map::apply`, affine, 640×480, bilinear | 510 µs |
| `warp::Map::apply`, polar, 640×480, bilinear | 494 µs |
| `corr::find`, VGA scene, 64×64 template, rotation off / on | 4.60 / 22.1 ms |
| `corr::displacement`, 320×97 window, quadratic / + Lucas–Kanade | 1.60 / 1.71 ms |
| `corr::TranslationEstimator`, prepared two-mask 320×97, successful refinement and regions | 2.64 ms |
| `corr::TranslationEstimator`, prepared two-mask 1280×1024, successful refinement and regions | 114 ms |
| `corr::SimilarityEstimator`, prepared two-mask f32 320×97, native refinement and regions | 4.66 ms |
| `corr::SimilarityEstimator`, prepared two-mask f32 1280×1024, nearby prediction | 187 ms |
| `segment::boundaries`, 1280×1024 label map, 832 washers (1632 loops, 77 k corners) | 1.72 ms |
| `segment::boundaries_of_mask`, the same mask, labelling included | 4.41 ms |
| `segment::iso_contours`, the same washers as an `f32` coverage image | 4.57 ms |
| `metric::rig::RigPoseEstimator::estimate`, 1000 steps × 2 / 3 / 8 views | 1.02 / 1.50 / 2.43 ms |
| `metric::laser_line_to_profile`, 1024 samples, camera / reference frame | 131 / 139 µs |
| `metric::rig::RigPoseEstimator::estimate`, 10 000 steps × 3 views | 14.9 ms |
| `metric::rig::RigPoseEstimator::smooth`, 1000 / 10 000 steps | 93 µs / 0.93 ms |
| `curve::Curve::closed`, 1000 / 10 000 vertices | 2.0 / 20.5 µs |
| `curve::Curve::resample_count`, 1000 / 10 000 vertices | 4.0 / 41 µs |
| `curve::Curve::frames`, 1000 / 10 000 vertices, 5 px window | 33 / 413 µs |
| `curve::Curve::nearest`, one query, 1000 / 10 000 vertices | 4.9 / 48 µs |
| `curve::Curve::at`, one query, 1000 / 10 000 vertices | 19 / 25 ns |
| `curve::Curve::offset`, 1000 / 10 000 vertices, 20 px inwards, round joins | 232 µs / 9.3 ms |
| `curve::Curve::offset`, 1000 / 10 000 vertices, 20 px outwards, round / miter joins | 281 / 268 µs, 12.1 / 7.9 ms |
| `curve::Curve::offset`, 1000 / 10 000 vertices, 200 px inwards (folds) | 1.64 / 142 ms |

The masked registration timings were measured 2026-10-16 on Apple M4 Pro (Criterion
defaults), paired on the same machine with the code before registration calibration:
translation 3.10 → 2.64 ms (320×97) and 131.9 → 113.7 ms (1280×1024), similarity
6.85 → 4.66 ms and 247.7 → 187.2 ms. The gains come from the frozen observation set (a
per-pixel flag walked in row order), two robust-scale passes per refinement instead of
one per iteration, and similarity's search-only initializer. Inputs are deterministic
analytic texture with a central foreground exclusion, displacement `(0.7, −0.3)` and
default settings; the benches assert acceptance, so these include correlation,
photometry refinement, covariance and all regional checks. Preparation, I/O and caller
filtering are excluded. The native allocation gate finds zero allocations after
preparation even when masks change. Both 320×97 cases fit a 5 ms frame budget; this is
not a claim that a complete application sustains that rate.

### Bead tracking

Times are ranges of Criterion point estimates across three runs on a shared
Apple M4 Pro (release, 10–20 samples per run, 1 s warm-up, 2–3 s measurement).
The machine load varied substantially. These ranges show the scale of the work
and do not establish small performance differences.

The 1280×1024 frame contains an S-shaped bead 50 px wide and 1080 px long.
The prior is 2 px off and bent by a further 1 px. Every configured pass runs.

| Operation | Time |
|---|---|
| `track`, 100 stations, 1 pass | 0.56–1.67 ms |
| `track`, 300 stations, 1 pass | 1.75–3.03 ms |
| `track`, 300 stations, 3 passes | 3.13–6.79 ms |
| Same, reach ±30 px | 3.82–7.07 ms |
| Same as 3 passes at default reach, 30% gaps and a distractor | 3.37–6.03 ms |
| `explain_bead`, 300 stations, 3 passes | 5.54–11.36 ms |

Each pass measures one strip per station. The final stage adds another
strip at each station, for 1200 strips with 300 stations and three passes.
A gap still requires sampling the strips.

The narrow case uses the same bend, a 6 px bead, width bounds of 2–12 px,
a reach of ±8 px and 300 stations. The tracking grid is 1 px and the final
grid is 0.5 px.

| Pairing and sampling | Time |
|---|---|
| Per station, 3 passes | 1.50–2.19 ms |
| Coupled, 1 pass | 2.22–3.94 ms |
| Coupled, 3 passes | 3.80–5.41 ms |
| Coupled, 1 pass, continuous derivatives | 24.28–33.37 ms |
| Same continuous call with an all-visible mask | 26.73–42.86 ms |

Continuous sampling in both stages dominates the cost of enabling visibility.
The all-visible mask keeps the work comparable and gives an identical result.
It excludes mask construction and says little about scenes with large holes.

### Measured bead ends

On the 50 px bead, the default `BeadCapConfig` fans 61 rays out to two half
chords, 25 px here, sampled every 0.25 px. That gives 6,161 continuous
derivative samples per end. The sample count grows with bead width.

| Operation | Time |
|---|---|
| `track`, 300 stations, 3 passes, both ends measured | 8.00–9.71 ms |
| `BeadCapper::measure`, one end | 1.84–2.44 ms |

`measure`'s crate-private numerical cores, measured 2026-10-16 on an Apple M4
Pro (`benches/measure_numeric.rs`):

| Operation | Time |
|---|---|
| robust Whittaker smoother, 1 000 samples, 1 + 5 Huber solves | 116 µs |
| robust Whittaker smoother, 10 000 samples | 1.22 ms |
| robust Whittaker smoother, 100 000 samples | 12.1 ms |
| min-path, 300 layers × 65 × 21 cells × 2 planes, bands 8 and 2 | 2.99 ms |
| min-path, 61 rays × 113 radii, band 8, ends pinned | 25.0 µs |

The periodic variants against the open ones, measured together on 2026-12-03:

| Operation | Open | Periodic |
|---|---:|---:|
| robust Whittaker smoother, 1 000 samples | 113 µs | 264 µs |
| robust Whittaker smoother, 10 000 samples | 1.18 ms | 2.74 ms |
| robust Whittaker smoother, 100 000 samples | 11.7 ms | 27.3 ms |
| min-path, 300 layers × 41 bins × 2 planes, band 8, with every layer's rival | 172 µs | 387 µs |
| the same, path only | | 167 µs |

- **The smoother is linear in its length.** It takes about 20 ns per sample and solve at
  every size: 119, 132 and 123 ns per sample over its six solves. The bead tracker's own
  solves are a few hundred samples long.
- **The min-path is linear in its states.** It costs about 3.7 ns per state for the
  forward pass, the backward pass and the backtrack together. Most of that is the band
  passes.
- **The cyclic smoother is 2.3 times the open one.** The loop's system is the open band
  with two corner blocks, solved exactly with one factorisation and three banded solves
  where the open one takes one.
- **The ring's min-path explores a few states of one layer.** The exact best cycle
  needs a path solve for every state of the layer where the ring is cut that could
  still win; bounds from two half passes rule the rest out. Here 2 of 82 states are
  solved, and 2 or 3 on every tracked scene of the test suite, so the path alone costs
  what an open solve with its backward pass does, and reading every layer's rival
  doubles it.
- **A ring with nothing to follow is the ring's worst case.** On 300 layers of random
  candidates, 40 rings per size, path only:

  | Bins × planes | States solved, median / most | Time, median / most | Open path |
  |---|---:|---:|---:|
  | 41 × 2 | 1 / 29 of 82 | 0.25 / 2.4 ms | 0.12 ms |
  | 81 × 2 | 3 / 76 of 162 | 0.45 / 6.9 ms | 0.13 ms |
  | 201 × 2 | 14 / 111 of 402 | 2.5 / 18 ms | 0.20 ms |

  The states to solve grow with the bin count and so does each solve: the worst time
  grows with the square of the bin count. The path stays exact; only the margins' work
  is capped, by the edge tracker.
- **The bench's state space is the Python prototype's.** It has a ±8 px reach on a ¼ px
  grid, widths of 2–12 px on a ½ px grid, and present and absent planes. The tracker's
  coupled pairing runs on its stages' profile grids instead (1 px when tracking, 0.5 px
  in the final stage), and prunes the planes a layer lacks; its `track` call is in the
  [speed table](#speed).

## Linear filters

Apple M4 Pro (NEON), 1280×1024, best of 25 after 3 warm-up, single thread; libblur measured
in the same session. Ratios are libblur's time divided by ours, so above 1 means we are faster.

| case | ours | libblur | libblur / ours |
|---|---|---|---|
| box `u8`, r = 1, 2, 4, 8 (exact) | 0.63 to 1.06 ms | 0.83 to 0.91 ms | 1.3x, 0.93x, 0.79x (r = 1, 4, 8) |
| Gaussian `f32`, σ = 1 | 0.85 ms | 0.69 ms | 0.81x |
| Gaussian `f32`, σ = 2 | 1.33 ms | 1.21 ms | 0.92x |
| Gaussian `f32`, σ = 4 | 2.13 ms | 2.43 ms | 1.14x |
| Gaussian `f32`, σ = 6 | 3.52 ms | 3.89 ms | 1.10x |
| binomial `u8`, order 2, 4, 6 | 0.63, 0.87, 1.11 ms | no comparator | n/a |
| median `u8`, r = 1 / 3, 7, 15 (exact) | 0.28 ms / 28.0, 29.1, 19.9 ms | no comparator | n/a |
| grayscale erode `u8`, r = 1, 5, 15 (exact) | 1.32, 1.15, 1.13 ms | no comparator | n/a |
| grayscale open / top-hat `u8`, r = 5 (exact) | 2.46, 2.47 ms | no comparator | n/a |

x86_64 (GitHub `ubuntu-latest`, same run, single thread): the box is 1.8x to 2.3x faster
than libblur on the default target, and 0.91x to 1.13x on `x86-64-v3` (AVX2, FMA). The
Gaussian is behind libblur on x86_64: 0.47x to 0.67x on the default target, and 0.57x to
0.99x with AVX2 and FMA. The cause is not identified. Fusing the tap update gains at most
10%, and only where FMA is hardware: without it `mul_add` is a library call, 10 to 20
times slower. The shared runner moved timings by up to 40% between runs, so only ratios
within one run count.

The box is exact on every target; libblur's box differs from the rounded integer mean by
up to 1 LSB. The Gaussian is exact below σ = 8 and a three-box cascade above it, about
4.5 to 4.8 ms at every σ from 8 on the M4, so it is flat in σ. Median uses a vectorized 3×3 sorting network at r = 1 (0.28 ms on 1280×1024)
and an L1-striped `u16` Perreault–Hébert histogram for larger radii, keeping cost constant in
radius in safe Rust. Grayscale morphology (`erode_gray`, `dilate_gray`, `open_gray`,
`close_gray`, `morph_gradient`, `top_hat`, `black_hat`) uses separable van Herk–Gil-Werman
scans, staying at 1.13–1.32 ms per single pass and ~2.46 ms per two-pass composite op across
radii on 1280×1024.

## Accuracy envelopes

Masked translation, measured 2026-10-12: analytic f32 texture at nine subpixel shifts,
independent masks excluding a central rectangle, gain 1.3 and offset 17, and five
deterministic trials per cell. The noisy sweep adds independent uniform noise up to
5 grey levels to both images; values below are the worst per-axis cell bias and spread.

| Operator | Unit | Worst bias | Worst σ | Envelope bias / σ |
|---|---|---|---|---|
| masked translation, clean | px | 0.0011 | 0 (deterministic repeats) | 0.002 / 0.000001 |
| masked translation, noise 0/2/5 GL | px | 0.0871 | 0.0104 | 0.14 / 0.016 |

Additional tests cover independent validity masks, excluded non-finite pixels, static
distractors, odd dimensions, strided views, unequal image sizes, predicted motion,
forward/backward closure, repetitive patterns, search limits, refinement budgets,
noise-dependent covariance and intensity-unit invariance. An observable 0.01 rad
rotation is rejected as a translation-model mismatch. A single textured quadrant
reports that regional consistency is unavailable. Covariance is a local approximation;
the suite does not certify its statistical coverage or include systematic bias in it.

Each row sweeps a synthetic fixture with known subpixel ground truth. It reports the worst
bias and standard deviation found anywhere in the sweep. The envelope is what
`tests/accuracy.rs` enforces, at about 1.5× the measured value.

The first table's fixtures are anti-aliased edges from an analytic Gaussian-CDF profile,
with seeded uniform noise of up to 5 LSB, quantized to `u8`.

| Operator | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| `Edge1DDetector` position | px | 0.042 | 0.095 | 0.07 / 0.15 |
| `Edge2DDetector` position | px | 0.097 | 1.608 | 0.15 / 2.40 |
| `Caliper` (rect) position | px | 0.026 | 0.062 | 0.05 / 0.12 |
| `fit_circle` radius and centre | px | 0.325 | 1.135 | 0.50 / 1.75 |
| `ShapeMatcher` translation | px | 0.003 | 0.011 | 0.02 / 0.03 |
| `ShapeMatcher` rotation | deg | 0.000 | 0.001 | 0.05 / 0.05 |
| `ShapeMatcher` scale, 0.5–2.0× | fraction | 0.0017 | 0.0012 | 0.003 / 0.0018 |
| `ShapeMatcher` position under scale, 0.5–2.0× | px | 0.0191 | 0.0048 | 0.04 / 0.01 |
| estimate-then-verify scale, 0.5–2.0× | fraction | 0.0013 | 0.0002 | 0.003 / 0.001 |
| estimate-then-verify position | px | 0.0191 | 0.0048 | 0.04 / 0.01 |
| rectified crop repeatability | 8-bit grey levels | 0.88 | 1.69 | 1.3 / 2.5 |
| `corr::displacement`, quadratic | px | 0.0239 | 0.0164 | 0.04 / 0.025 |
| `corr::displacement`, Lucas–Kanade | px | 0.0204 | 0.0141 | 0.035 / 0.022 |
| `fit_ellipse` axes and centre | px | 0.4459 | 1.2979 | 0.67 / 1.95 |
| `LsdDetector` position across the segment | px | 0.0450 | 0.0302 | 0.07 / 0.046 |
| `LsdDetector` angle | deg | 0.0515 | 0.0327 | 0.08 / 0.05 |
| `LsdDetector` ends, half resolution | px | 2.7319 | 4.1180 | 4.1 / 6.2 |
| `LaserExtractor` stripe centre | px | 0.0433 | 0.1149 | 0.065 / 0.18 |
| `blob_features` axes and box | px | 0.9666 | 0.4714 | 1.45 / 0.71 |
| `segment_polyline` fillet radius | px | 0.0148 | 0.0301 | 0.025 / 0.046 |
| `boundaries`, distance to a rasterised circle | px | 0.1065 | 0.3139 | 0.16 / 0.47 |
| `boundaries`, distance to a rasterised concave polygon | px | 0.2106 | 0.4588 | 0.32 / 0.69 |
| `boundaries`, topology failures / area minus pixel count | count / px² | 0 | 0 | 0 / 0 (exact) |
| `iso_contours`, distance to a blurred disc's edge | px | 0.0251 | 0.0260 | 0.038 / 0.039 |
| `fit_rigid` rotation | deg | 0.0042 | 0.0633 | 0.0065 / 0.095 |
| `fit_rigid` position at the support centroid | point units | 0.0044 | 0.0424 | 0.0066 / 0.064 |
| `fit_similarity` rotation | deg | 0.0077 | 0.0670 | 0.012 / 0.10 |
| `fit_similarity` scale | fraction | 0.0001 | 0.0011 | 0.0003 / 0.0017 |

How to read the hard rows:
- **`Edge2DDetector`.** The worst cell is blur σ = 3 with 5 LSB noise at 45°. Its σ is
  noise edgels chained to the line: a quarter of that cell's edgels lie more than 1.5 px
  off it, and the rest have σ 0.69 px and no bias. Every other cell is under 0.35 px, and
  at 30° and 45° up to blur σ = 1 under 0.05 px.
- **`ShapeMatcher` scale.** The worst cell is 1.37×, where the 120° and 240° scenes read
  0.0025 high and the 0° scene reads true. Every other scale's σ is at most 0.0002.
- **`fit_circle`.** The worst cell is a 30° arc (nearly a chord) with 10% gross outliers.
  At arcs of 90° or more it is well inside 0.05 px.
- **Scale rows.** Every scale in the sweep found every rotation.
- **`boundaries`.** The masks are binary, rasterised by the pixel-centre rule with no
  anti-aliasing or noise, over 49 phases of the shape against the grid; the polygon is an
  L at five rotations. Distance is signed, positive outside, sampled every quarter pixel
  along the loop. The loop runs on cell boundaries, so its distance to the outline is
  grid quantisation: no point is further than half a pixel diagonal (0.7071 px), which
  the suite also asserts (measured maximum 0.7063 px). Topology (loops, holes, parents,
  clipped flags) and area are exact in every cell, under C4 and C8.
- **`iso_contours`.** A disc with a Gaussian edge profile of σ 0.6, 1 and 2 px at radii
  5.3, 14 and 37.6 px, contoured at half height over the same 49 phases; the error is
  linear interpolation of that profile plus the chords between vertices. It is the
  distance to the mask's own level set, not an accuracy on the image behind the mask.
- **`fit_rigid` and `fit_similarity`.** Their fixture is point pairs, not an image:
  [Pose from point correspondences](#pose-from-point-correspondences).

### Laser profiles

`metric::laser_line_to_profile` end to end, measured 2026-12-02: a 640×480 camera with
Brown–Conrady distortion (`k1 = −0.15`) and a light sheet at about 27° to the optical
axis, over a tilted plane, a 30 mm step and a cylinder of radius 60 mm. The stripe is a
Gaussian of σ 1.5 px drawn through the lens, extracted by `LaserExtractor` (row and
column scans, `min_score` 20) and lifted; noise-free and 2 LSB of uniform noise over three
seeds. Position error is the signed 3-D error along the direction the point moves with
the stripe centre, on scan lines that cross the profile once (the rows beside the step's
riser excluded). The conditioning figure `mm_per_px` (about 0.87 mm/px here) is compared
with a central difference of an independent `f64` lift.

| Row | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| position, tilted plane | mm | 0.0004 | 0.0117 | 0.0006 / 0.018 |
| position, step | mm | 0.0007 | 0.0103 | 0.001 / 0.016 |
| position, cylinder | mm | 0.0023 | 0.0159 | 0.0035 / 0.024 |
| `mm_per_px` against a finite difference | relative | 2.1·10⁻⁸ | 3.1·10⁻⁸ | 10⁻⁶ / 10⁻⁶ |

The conditioning envelope is held at the `f32` undistortion's resolution rather than
1.5× the measurement.

### Strips and calipers on CaliperBench's image model

These rows use the image model of CaliperBench's synthetic tiles:

- straight edges blurred by a Gaussian PSF of σ 0, 0.6, 1.2 or 2.5 px and integrated
  exactly over each pixel;
- edges at 0, 10, 30 and 45° to the pixel grid, at subpixel phases 0, ¼, ½ and ¾;
- seeded Gaussian noise of 0, 2 or 5 DN on a 160 DN step, quantized to 8 bits.

Strips are 40 px long with 81 samples and use CaliperBench's textbook settings: σ of one
sample, a radius-3 Gaussian then central differences, `threshold` 0.01 on a `[0, 1]`
image. The rect, arc and radial calipers use the default `MeasureConfig`.

| Operator | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| strip step, `GradientPeak` (parabola) | px | 0.176 | 0.805 | 0.27 / 1.2 |
| strip step, `GradientPeak` (log-parabola) | px | 0.176 | 0.805 | 0.27 / 1.2 |
| strip step, `MidpointCrossing` | px | 0.032 | 0.175 | 0.05 / 0.27 |
| strip step, `HalfContrast` | px | 0.045 | 0.170 | 0.07 / 0.26 |
| strip bar centre, widths 2–10 px | px | 0.191 | 0.735 | 0.29 / 1.1 |
| strip bar width, 10 px, noise-free | px | 0.071 | 0.120 | 0.11 / 0.18 |
| strip bar width, 2 and 3 px, noise-free | px | 3.379 | 0.224 | 5.1 / 0.34 |
| strip 15° off the edge normal, 3 px wide | px | 0.083 | 0.659 | 0.13 / 1.0 |
| strip 30° off the edge normal, 3 px wide | px | 0.168 | 0.801 | 0.26 / 1.2 |
| `Caliper` (rect), pixel-integrated step | px | 0.067 | 0.304 | 0.10 / 0.46 |
| `Caliper` (radial and arc), radii 20 and 40 px | px | 0.074 | 0.229 | 0.11 / 0.35 |

A separate border check uses 10 px bars at 15°, 30° and 45°, four phases,
blur σ 1.2 px and no noise. Extending the strip 30 px beyond its original
start leaves both edges visible. Strict mode rejects every clipped strip.
Fill changes the width by less than 0.001 px. Reusing the original strip
reproduces its width exactly. The largest absolute mean bias is 0.0081 px
rounded up. This synthetic check excludes calibration and camera drift.

How to read them:
- **The worst cell is PSF σ 2.5 px with 5 DN noise, in every row.**
  - The textbook smoothing, one 0.5 px sample, leaves the broad gradient peak of such an
    edge to the noise. That is where the gradient rows' σ of 0.8 px comes from.
  - The level methods read the smoothed profile itself and stay under 0.18 px.
  - Without noise, every step row is within 0.06 px of bias and 0.07 px of σ.
- **Narrow bars read wide.**
  - A bar of 2 or 3 px under a 2.5 px PSF reads up to 3.4 px too wide. The two edges'
    responses overlap and push their peaks apart.
  - At 10 px the width is within 0.07 px.
  - The bar's centre is unbiased by symmetry, and its rows include noise.
- **Radial and arc calipers.** `MeasureRadial` reads the disc's radius with at most 0.022
  px of bias at any caliper width, which is the reason it averages along the arc.
  `MeasureArc` reads a spoke's position along the arc to 0.074 px.

### Sub-pixel phase sweep and the locking index

A locator can be unbiased at phases 0, ¼, ½ and ¾ and biased between them. These rows
(`tests/accuracy/phase.rs`, measured 2026-10-16) sweep the phase finely on the same
pixel-integrated step, 40 to 200 DN:

- 20 sub-pixel phases × edges at 0, 15, 30 and 45° × no blur, PSF σ 0.5 and σ 1.0 px;
- noise-free and under 2 DN of seeded Gaussian noise (6 trials);
- worst |bias| and σ are per phase, so a bias that changes sign between phases is not
  averaged away;
- the **locking index** is the max/min bin ratio of a 10-bin histogram of the located
  positions' fractional pixel `x`, over 200 phases × 3 trials under 2 DN. The sweep moves
  every sample's true position by exactly one pixel in equal steps, so an unbiased
  locator gives about 1. An empty bin makes it ∞.

Errors are along the true normal. The strips use CaliperBench's textbook settings (above)
except "default strip", which uses `MeasureConfig::default()` (one sample per pixel,
derivative of Gaussian σ 1 px). The rect caliper is the default `MeasureConfig`, 5 px wide.
`Edge1DDetector` (σ 1 px) runs on each image row; `Edge2DDetector` uses its default
config, and an edgel's `x` is where its tangent crosses its own pixel row.

| Locator | Worst \|bias\| (px) | Worst σ (px) | Locking index, no blur / σ 0.5 / σ 1.0 | Envelope (bias / σ / index) |
|---|---:|---:|---|---|
| strip, `GradientPeak` (parabola) | 0.101 | 0.079 | 4.26 / 1.81 / 1.35 | 0.15 / 0.12 / 5.9 |
| strip, `GradientPeak` (log-parabola) | 0.109 | 0.078 | 3.66 / 1.72 / 1.31 | 0.17 / 0.12 / 5.0 |
| strip, `MidpointCrossing` | 0.054 | 0.063 | 1.83 / 1.20 / 1.12 | 0.08 / 0.094 / 2.25 |
| strip, `HalfContrast` | 0.055 | 0.060 | 1.81 / 1.21 / 1.12 | 0.084 / 0.09 / 2.2 |
| default strip, `GradientPeak` | 0.065 | 0.064 | 1.79 / 1.48 / 1.37 | 0.097 / 0.095 / 2.2 |
| `Caliper` (rect), default | 0.070 | 0.019 | 2.10 / 1.54 / 1.35 | 0.105 / 0.029 / 2.65 |
| `Edge1DDetector`, `Parabolic3` | 0.032 | 0.057 | 1.24 / 1.50 / 1.39 | 0.048 / 0.086 / 1.75 |
| `Edge1DDetector`, `Gaussian3` | 0.043 | 0.052 | 1.69 / 1.10 / 1.07 | 0.065 / 0.078 / 2.05 |
| `Edge1DDetector`, `Centroid { radius: 2 }` | 0.181 | 0.186 | 2.88 / 111 / ∞ | 0.27 / 0.28 / ∞ |
| `Edge2DDetector`, `ParabolicAlongNormal` | 0.031 | 0.029 | 1.49 / 1.47 / 1.40 | 0.046 / 0.043 / 1.74 |

The index envelope is `1 + 1.5 (index − 1)`.

How to read them:
- **Every locator locks above 1.2 on an unblurred step**, the worst blur here. With σ 0.5
  px of optical blur only the level methods and the log-parabola come down to about 1.2.
  The worst bias is also at no blur, about 0.1 px for the textbook gradient strips.
- **At σ 1.0 px the gradient-peak profiles still lock at 1.31–1.39**: the textbook and
  default strips, the rect caliper and the 1-D parabola. The level methods (1.12) and
  the 1-D log-parabola (1.07) show what an index this close to 1 looks like at this noise.
  The continuous profile below is the remedy.
- **`Edgel`s are as close to the edge as a 1-D profile.** `ParabolicAlongNormal` fits
  the pre-suppression gradient magnitude at the edgel's pixel and its two neighbours along
  the image axis closest to the normal, the axis suppression compares along; the 1-D
  parabola's index (1.39 at σ 1.0) is its counterpart. Fitting the suppressed magnitude
  instead leaves two neighbours on a one-pixel ridge at zero, so every edgel stays on its
  pixel centre (bias 0.45 px, index ∞ at every blur); that is why the fit uses the
  pre-suppression magnitude. Suppression along the
  diagonal also kept two pixels per row of a 30° or 45° edge; along the axis it keeps one.
- **`Centroid { radius: 2 }` locks badly** once the response is wider than its window: the
  window's truncation pulls the centroid to the peak sample. The response's σ is about
  `√(σ² + σ_psf² + 1/12)` samples (1.04, 1.16 and 1.47 here). Measured at σ 1.0 px of
  blur, radius 3 locks at 7.1, radius 4 at 1.54 and radius 5 at 1.27; a radius of at
  least 3× the response's σ keeps the index under about 1.5 at every blur here.

#### Continuous profiles

`Derivative::Continuous` samples the tapered 2-D derivative of Gaussian at each profile
point (`ProfileSampler`) and refines each peak on that continuous response. The rows are
the default strip (one sample per pixel, `Strongest` rising edge) on the same sweep,
changing only the derivative and σ:

| Strip | Worst \|bias\| (px) | Worst σ (px) | Locking index, no blur / σ 0.5 / σ 1.0 | Envelope (bias / σ / index) |
|---|---:|---:|---|---|
| default derivative, σ 1 px (the row above) | 0.065 | 0.064 | 1.79 / 1.48 / 1.37 | 0.097 / 0.095 / 2.2 |
| default derivative, σ 2.5 px | 0.039 | 0.050 | 1.45 / 1.13 / 1.22 | 0.059 / 0.076 / 1.7 |
| `Continuous`, σ 1 px | 0.080 | 0.037 | 2.66 / 1.38 / 1.15 | 0.12 / 0.056 / 3.5 |
| `Continuous`, σ 1.5 px | 0.032 | 0.020 | 1.47 / 1.08 / 1.09 | 0.048 / 0.031 / 1.71 |
| `Continuous`, σ 2.5 px | 0.012 | 0.013 | 1.19 / 1.07 / 1.07 | 0.018 / 0.019 / 1.2 |

The worst |bias| per σ and blur, over angles, phases and noise:

| Strip | No blur | PSF σ 0.5 px | PSF σ 1.0 px |
|---|---:|---:|---:|
| default derivative, σ 1 px | 0.065 | 0.064 | 0.046 |
| default derivative, σ 2.5 px | 0.039 | 0.028 | 0.022 |
| `Continuous`, σ 1 px | 0.080 | 0.029 | 0.014 |
| `Continuous`, σ 1.5 px | 0.032 | 0.010 | 0.008 |
| `Continuous`, σ 2.5 px | 0.012 | 0.007 | 0.006 |

How to read them:
- **At σ 2.5 px the continuous profile stays at or under 1.2 over the whole sweep,**
  unblurred steps included, and its worst bias is 0.012 px. Its index row is pinned at
  1.2 rather than 1.5× the measured value. From PSF σ 0.5 px, σ 1.5 px is enough (1.08).
- **A wider σ does not fix the bilinear profile.** The default derivative at σ 2.5 px still
  locks at 1.45 unblurred and 1.22 at PSF σ 1.0 px, with 3× the continuous profile's
  bias: the interpolation's knots, not the smoothing, cause it.
- **The unblurred step is the hard case for any linear locator.** A pixel-integrated step
  with no optical blur aliases into the kernel's passband, which gives a bias odd in the
  phase that falls with σ (0.080, 0.032 and 0.012 px at σ 1, 1.5 and 2.5 px) and with blur.
  At σ 1 px the continuous profile is unbiased to 0.014 px with PSF σ 1.0 px and locks
  less than the default there (1.15 against 1.37), but locks more on the unblurred step.
- **Its spread is lower** at every σ: the 2-D kernel also averages across the scan.

The same check on the whole bead tracker (`tests/accuracy/bead_phase.rs`): a straight light
bar 16 px wide with its normal along +x, the angle at which the strips lock most; the
three blurs; 2 DN of noise; a prior 2 px off; 200 phases. The rows read both final-stage
edges of every station:

| `BeadTracker` | Worst \|bias\| (px) | Locking index, no blur / σ 0.5 / σ 1.0 | Envelope (bias / index) |
|---|---:|---|---|
| default config | 0.045 | 1.76 / 1.16 / 1.13 | 0.067 / 2.15 |
| both stages `Continuous`, σ 2.5 px | 0.015 | 1.17 / 1.07 / 1.06 | 0.022 / 1.2 |

#### The diagnostic on real data

`tools/registration_eval/phase_histogram.py` computes the same histogram over a
`sequence.json` manifest, without ground truth. It takes `detect_edges` edgels whose normal
is within 25° of an axis and whose pixel lies in the eroded mask. A flat histogram is
necessary, not sufficient, for an unbiased locator. `--refine dog` re-locates the same
edgels with a continuous derivative of Gaussian (σ 1 px, tapered to zero at 4σ) as a
reference that does not lock. `--refine sampler` does it with the library's
`ProfileSampler`, which also honours the mask.

On private development sequences A–D, with the visibility mask, eroded by 5 px:

| Sequence | Edgels | Detector index | Detector normalized range | DoG reference index | Reference range |
|---|---:|---:|---|---:|---|
| A | 100,897 | 1.31 | 0.84–1.10 | 1.06 | 0.97–1.02 |
| B | 73,132 | 1.45 | 0.80–1.15 | 1.07 | 0.97–1.03 |
| C | 14,213 | 1.41 | 0.79–1.12 | 1.07 | 0.96–1.03 |
| D | 9,331 | 1.35 | 0.85–1.15 | 1.18 | 0.92–1.09 |
| all | 197,573 | 1.32 | 0.85–1.12 | 1.06 | 0.96–1.03 |

The normalized range is the lowest and highest bin as a multiple of the uniform rate.
With the current fit. The earlier suppressed-magnitude fit, on 214,678 edgels (more, since
suppression kept two pixels per row of an oblique edge), gave an index of 81–316 per sequence
and 140 pooled, with bins at up to 5× the uniform rate: its edgels sat on pixel centres. With
the registration-validity mask instead (76,193 edgels, the tracked object excluded), the
pooled detector index is 1.33, against 69 before the fix, and the reference's 1.08. The
detector is now about as flat on real data as on the synthetic sweep; the derivative of
Gaussian is flatter still.

With `--refine sampler` at σ 1 px, on the same edgels, the indices are A 1.06, B 1.07,
C 1.07, D 1.18 and 1.06 pooled, the reference's to within 0.01: the library's sampler
reproduces it, and no edgel's support reaches the eroded mask's edge. At σ 2.5 px the
tool is not a fair test of the wider kernel. It re-locates each edgel within ±1.1 px of
the detector's fine-scale position, and the wider kernel's peak can lie beyond that. On
the 165,837 edgels whose support stays in the mask, it gives 1.06 pooled.

### The bead tracker

`BeadTracker` with the default config tracks the bead fixture of `tests/accuracy/bead.rs`:
- a line at 17°, an arc of radius 150 px, or a sine of amplitude 8 px and period 160 px;
- a light bead 8, 30 or 60 px wide, blurred by σ 0.8 or 1.5 px across the centreline and
  integrated over each pixel;
- seeded Gaussian noise of 0, 2 or 5 DN on 140 DN of contrast, quantized to 8 bits;
- a prior 2 px off the centreline and bent by a further 1 px over the bead's length.

The width range is half to one and a half times the bead's width. A cell pools every
station of 5 noisy trials.

| Quantity | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| final centre, distance from the true centreline | px | 0.0113 | 0.0869 | 0.017 / 0.13 |
| final width, minus the true width | px | 0.0213 | 0.1696 | 0.032 / 0.25 |
| refined centreline, distance from the true one | px | 0.0119 | 0.0487 | 0.018 / 0.073 |

With coupled pairing the same sweep gives the same rows to the third decimal (0.0113 /
0.0868, 0.0213 / 0.1696, 0.0120 / 0.0487): the walls snap to the same caliper edges.
`tests/accuracy/bead_coupled.rs` adds the hard cases on a light bead 8 px wide at 60 DN
contrast under 2 DN, along a line, an arc and a sine, from a prior 2 px off. Each row is
both walls' signed error over every final hit, worst over the curves:

| Case | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---:|---:|---|
| clean | 0.0025 | 0.0578 | 0.004 / 0.087 |
| clean, both stages on `Derivative::Continuous` (σ 1 px) | 0.0041 | 0.0674 | 0.0062 / 0.10 |
| width from 6 to 12 px along the curve | 0.0055 | 0.0608 | 0.0083 / 0.091 |
| a 3 px stripe 2 px outside the `+n` wall (that wall only) | 0.4561 | 0.0513 | 0.68 / 0.077 |
| no bead over 30 px (no hit inside the gap) | 0.0028 | 0.0579 | 0.0042 / 0.087 |
| a 1.5 px highlight inside the bead, off centre | 0.1722 | 0.2142 | 0.26 / 0.32 |

- **The snap uses the default derivative.** At this blur the continuous profile's walls
  are noisier, so coupled pairing refines on the stage's own caliper edges and leaves
  `Derivative::Continuous` a stage setting.
- **A merge in the derivative stays a bias.** The stripe 2 px outside a wall pulls it
  0.46 px inwards, and the highlight, whose edge lies 2 px inside the `+n` wall, biases
  the walls by −0.17 px on average with a σ of 0.21 px: the path chooses between edges and
  cannot separate them.
- **A parallel bead flags itself.** From a prior midway between two identical beads 14 px
  apart, the first pass's margin is 0.02, against 9.1 for one bead alone
  (`tests/bead.rs`).
- **Occluded profiles.** On the synthetic profiles with an occluder, with the given occlusion and the
  `+n` side off the image from station 45, the path chooses absence where every sample is
  occluded and keeps the `−n` wall alone in the one-sided stretch; the walls are within
  0.003 px of the truth away from the three stations next to each end and break, when a
  clearance of 4 px keeps the internal reversal's edge from standing in for the wall.
  Without it the reversal, as strong as the wall, pairs with the visible wall along the
  whole curve.

A separate border check uses 10 px bars at 15°, 30° and 45°, four phases,
blur σ 1.2 px and no noise. Extending the strip 30 px beyond its original
start leaves both edges visible. Strict mode rejects every clipped strip.
Fill changes the width by less than 0.001 px. Reusing the original strip
reproduces its width exactly. The largest absolute mean bias is 0.0081 px
rounded up. This synthetic check excludes calibration and camera drift.

How to read them:
- **The worst cell is σ 1.5 px with 5 DN of noise, in every row.** Without noise, every bias
  is under 0.011 px and every spread under 0.016 px, at every width.
- **The refined centreline is quieter than the final centres.** A final centre is one
  station's pair; the curve is the regularised solve over all of them.
- **On the arc, the curve sits up to 0.01 px towards the centre of curvature.** A tracking
  strip averages lines up to 2 px either side of its station, and on a bend a straight
  strip reads the centre towards the concave side ([limitations](bead.md#limitations)).
  On a 50 px bead along the same arc, a tracking `half_width` of 0 instead of 2 takes the
  curve's mean offset from 0.010 to 0.004 px.

#### Bead ends

`tests/accuracy/bead_cap.rs` measures ends of a light bead 20 px wide, 140 DN on 40 DN,
blurred by σ 1 px, with the bead's axis at 0°, 17° and 108° and two sub-pixel phases,
clean and under 5 DN of noise (5 trials). Every rim point is scored by its exact signed
distance from the end's outline, positive outside the bead; a cell pools a sweep cell's
points, and each row is the worst cell. The capper rows start from the walls' exact
points on the chord; the tracker row starts from a prior 2 px off that runs 10 px past
both ends of a bead 160 px long.

| End | Worst \|bias\| (px) | Worst σ (px) | Envelope (bias / σ) | Worst point (px) / bound |
|---|---:|---:|---|---|
| half disc | 0.0403 | 0.0587 | 0.061 / 0.089 | 0.125 / 0.19 |
| square, half a half chord past the chord | 0.0518 | 0.2625 | 0.078 / 0.40 | 1.03 / 1.6 |
| cut at 20° | 0.0723 | 0.3160 | 0.11 / 0.48 | 1.55 / 2.3 |
| half disc, one side off the image (points with evidence) | 0.0418 | 0.0642 | 0.063 / 0.097 | 0.26 / 0.4 |
| square, with a step 30 DN darker 4 px beyond it | 0.0498 | 0.2618 | 0.075 / 0.40 | 1.03 / 1.6 |
| tracker, a half disc at one end and a square end at the other | 0.0505 | 0.2218 | 0.076 / 0.34 | 1.06 / 1.6 |

- **A square end's spread is its corners.** The blur rounds a corner, and the rim cuts
  across it: the worst points, 1–1.5 px, are there. Along the end's straight part and on
  a half disc the rim is within a few hundredths of a pixel.
- **An end off the image is measured over what is left.** The points without evidence
  form one run at the side off the image, at most 23 of the 61 rays (bounded at 30), and
  the points with evidence sit as well as on a whole end.
- **A missing end is not measured.** With no end within two half chords, from a prior
  stopping 30 px short of it, or with the bead running off the image about 25 px past the
  end station, the end is `Open` or `Unobserved`: the front rays, which the walls cannot
  reach, find nothing (`tests/bead_cap.rs`, and the capper's unit tests at 16, 20 and
  30 px from the image's edge).
- **A noise pair past the end does not move the end.** Under 25 DN of noise and a caliper
  threshold of 5, the final stage's last hit can pair noise 8–10 px past a square end;
  the measured end station stays inside the bead, and its rim's median distance from
  the outline is 0.2–0.3 px (`tests/bead_cap.rs`).

#### End placement on synthetic sequences

A 20 px stripe on a textured background ends in a half disc, a square
cut or a 30° cut. The table compares the default `BeadCapper` starting at
the labelled wall endpoints with starting 5 px back along both walls.
Each row uses one generated frame (seed 86), the visibility mask and a
known heading. This isolates end measurement from wall tracking.

| End | At labelled endpoints | 5 px back | Mean radial error (px) | σ (px) | Max absolute error (px) |
|---|---|---|---:|---:|---:|
| Half disc | 59/59 | 59/59 | +0.106 | 0.106 | 0.305 |
| Square | Weak | 59/59 | −0.030 | 0.322 | 1.263 |
| 30° cut | Weak | 59/59 | +0.067 | 0.344 | 1.263 |
| Half disc beyond the frame | Unobserved | Unobserved | — | — | — |
| Half disc with a dark edge beyond it | 59/59 | 59/59 | +0.106 | 0.106 | 0.305 |

Errors use the 5 px placement and only interior rays with evidence. Positive
means beyond the first crossing of the outline. The two fixed anchors are
excluded. A rejection leaves all 59 interior rays unmeasured.

At the labelled endpoints both complete half discs have mean error +0.024 px
and σ 0.060 px. For straight cuts the chord coincides with the end, leaving
no forward distance to the edge along interior rays. Setting the anchors
back gives the detector space to locate the transition. These two placements
illustrate the trade-off on this geometry. The preferred distance depends on
the width, shape and available image support.

### The edge tracker

`EdgeTracker` follows one wall of the bead fixture's ribbon (`tests/accuracy/edge_track.rs`):
40 px wide, 60 DN of contrast, 2 DN of seeded noise over five trials, along a line, an arc
and a sine, with the default config for the wall's polarity (the edge expected on the
prior, width 7 px) and stations every 4 px. Each case
runs both selections on the same images; a cell is the worst of the three curves.

- **Position** is the RMS distance of the refined curve from the true wall, and **angle**
  the RMS error of its normal over a 10 px window, at the stations where the wall exists.
- **Wrong locks** is the share of observations further than 1.5 px from the wall or where
  there is no wall; **coverage** the share of stations with a wall that observed it within
  1.5 px. Stations within 6 px of a gap's or an occluder's boundary are not counted.

| Case | Independent: position px / angle ° / wrong locks / coverage | Coupled: position px / angle ° / wrong locks / coverage |
|---|---|---|
| clean, blur σ 1 px, prior 2 px off and bent | 0.037 / 0.36 / 0 / 100% | 0.037 / 0.36 / 0 / 100% |
| dark ribbon (rising wall) | 0.040 / 0.40 / 0 / 100% | 0.040 / 0.40 / 0 / 100% |
| blur σ 0.6 px | 0.022 / 0.35 / 0 / 100% | 0.022 / 0.35 / 0 / 100% |
| blur σ 2 px | 0.155 / 0.68 / 0 / 100% | 0.155 / 0.68 / 0 / 100% |
| blur σ 3 px | 0.364 / 1.69 / 1.2% / 98.8% | 0.361 / 1.66 / 0.7% / 99.3% |
| 40 px gap | 0.037 / 0.35 / 0 / 100% | 0.037 / 0.35 / 0 / 100% |
| masked occluder, radius 14 px | 0.039 / 0.31 / 0 / 100% | 0.039 / 0.31 / 0 / 100% |
| 40 px gap beside a parallel stripe, 40 DN | 0.195 / 4.57 / 12.5% / 100% | 0.037 / 0.35 / 0 / 100% |
| parallel stripe, 90 DN, stronger than the wall | 4.62 / 14.4 / 29.1% / 70.9% | 0.042 / 0.37 / 0 / 100% |
| prior 6 px off | 0.038 / 0.35 / 0 / 100% | 0.038 / 0.35 / 0 / 100% |
| prior rotated by 3° | 0.038 / 0.37 / 0 / 100% | 0.038 / 0.37 / 0 / 100% |

The suite pins every cell at 1.5 times its value.

- **The selections differ only where something competes.** Without a second edge in the
  window the coupled path chooses what each station would choose alone.
- **In a gap beside a parallel stripe** the independent selection takes the stripe's edge
  at every station of the gap. The coupled path calls them absent.
- **A stripe stronger than the wall** wins at every station where the prior is nearer to
  it when stations choose alone. The path stays on the wall.
- **The expectation is what holds both of those rows.** Without it
  (`expected: None`) a parallel edge can take the whole curve with full support and no
  rejection. `tests/edge_tracker_rivals.rs` pins the boundary on a 120 DN step (53 DN
  per px) with a parallel step 8 px away, 71 stations, the prior on the wall:

  | Gap in the wall | Parallel step | Wrong locks, `expected: None` | Wrong locks, default |
  |---|---|---:|---:|
  | none | 40 / 83 / 115 DN | 0 / 0 / 0 | 0 / 0 / 0 |
  | 40 px | 40 / 83 / 115 DN | 7 / 71 / 71 | 0 / 0 / 0 |
  | 80 px | 40 / 83 / 115 DN | 17 / 71 / 71 | 0 / 0 / 0 |
  | 160 px | 83 / 115 DN | 71 / 71 | 0 / 33 |

  71 is every station. With the default, the gap's stations are absent, and the support
  falls with them. The last cell is the default's limit: the rival is followed through
  the gap and the wall outside it ([limitations](edge-tracker.md#limitations)).
- **The expectation costs reach.** The same step alone is observed at every station with
  the prior 8 px off and at none with it 9.7 px off; without the expectation it is
  observed at 9.7 px.
- **At a blur σ of 3 px** the wall's derivative is about 8 DN per px against a threshold of 5,
  and under 1% of the observations are noise. The caliper's derivative of Gaussian on a
  bilinear profile (`Derivative::DerivativeOfGaussian`) measures 0.24 px there and
  0.097 px at σ 2 px, and 0.031 px at σ 0.6 px, where the continuous default measures
  0.022 px.

Speed, on a 1280×1024 frame along an S-bend 1080 px long, search half-width 10 px (the
`edge_tracker` bench, Apple M4 Pro, measured 2026-12-03):

| Operation | Time |
|---|---|
| `track`, 100 stations, coupled | 1.20 ms |
| `track`, 300 stations, coupled | 3.44 ms |
| `track`, 300 stations, independent | 3.31 ms |
| `track`, 300 stations, coupled, derivative of Gaussian on a bilinear profile | 0.29 ms |
| `track`, 300 stations, coupled, 30% of the edge in gaps, with a mask | 3.46 ms |
| `explain_edge`, 300 stations, coupled | 3.52 ms |

The continuous profile dominates the default's time; the path costs about 0.13 ms at 300
stations. A warmed-up tracker allocates only its result (`tests/edge_tracker_alloc.rs`).

#### Closed priors

A closed prior is tracked round a disc of radius 70 px and a kidney (an outer arc of
radius 88 px, a concave inner arc of radius 36 px and round ends of radius 26 px)
(`tests/accuracy/edge_track_closed.rs`): 60 DN of contrast, 2 DN of seeded noise over
five trials, the prior 2 px off and bent, stations every 4 px. A cell is the worse of the
two shapes; position, angle, wrong locks and coverage are as above.

| Case | Independent: position px / angle ° / wrong locks / coverage | Coupled: position px / angle ° / wrong locks / coverage |
|---|---|---|
| clean, blur σ 1 px | 0.040 / 0.15 / 0 / 100% | 0.040 / 0.15 / 0 / 100% |
| blur σ 2 px | 0.158 / 0.63 / 0 / 100% | 0.158 / 0.63 / 0 / 100% |
| 40 px gap | 0.040 / 0.21 / 0 / 100% | 0.040 / 0.19 / 0 / 100% |
| masked occluder, radius 14 px | 0.040 / 0.15 / 0 / 99.4% | 0.040 / 0.15 / 0 / 99.4% |

| Seam and start vertex | Measured | Pinned |
|---|---:|---:|
| step of the refined offset at the first station, against the median step | 1.01 × | 1.5 × |
| bend of the refined curve at the first station, against the median bend | 1.07 × | 1.5 × |
| worst distance between the curves from 16 start vertices, px | 0.049 | 0.075 |

- **The seam rows** are medians over 80 seams per shape: the prior starts at 16 vertices
  in each of five trials, so the first station falls all round the outline.
- **The start vertex moves the stations, not the edge.** The 0.049 px is the two curves'
  noise, each measured at its own stations. With stations that coincide the curves agree
  to 2·10⁻⁵ px, and across a 40 px gap on the seam to 0.01 px
  (`tests/edge_tracker_closed.rs`).
- **The open rows above are unchanged** by the periodic variants: the open results are
  identical to the bit.

Speed, closed against open at 300 stations on the same frame size (a disc of radius
172 px, as long round as the S-bend; measured together on 2026-12-03, on a machine running
about 8% slower than for the table above):

| Operation | Open | Closed |
|---|---:|---:|
| `track`, 300 stations, coupled | 3.72 ms | 4.04 ms |
| `track`, 300 stations, independent | 3.62 ms | 3.74 ms |
| `track`, 300 stations, coupled, derivative of Gaussian on a bilinear profile | 0.32 ms | 0.53 ms |

The closed coupled path costs about 0.3 ms more than the open one: the bounds, a second
conditioned solve and the margins' refinement. A warmed-up tracker still allocates only
its result.

Frames with no edge to follow are where a closed path costs most, because pricing every
station's rival exactly takes a solve for many states. The tracker refines its margins at
most 8 times and reads the solver's bound for a rival it has not priced: a lower bound on
the margin. 300 stations round a circle of radius 172 px, coupled, on a clean disc, on a
texture of 6 px blocks and on 25 DN of noise (measured 2026-12-03):

| Scene, search half-width | Open | Closed, refined to the end | Closed, at most 8 refinements |
|---|---:|---:|---:|
| disc, 10 px | 3.88 ms | 3.92 ms | 4.00 ms |
| disc, 40 px | 10.1 ms | 10.4 ms | 10.5 ms |
| blocky texture, 10 px | 6.32 ms | 11.1 ms | 7.40 ms |
| blocky texture, 40 px | 19.3 ms | 48.0 ms | 21.7 ms |
| noise, 10 px | 8.81 ms | 10.7 ms | 9.87 ms |
| noise, 40 px | 27.3 ms | 31.6 ms | 29.9 ms |

- **The cap is not reached on an edge**: the disc takes one refinement, and its margins
  are exact.
- **Where it is reached, only the large margins move.** The blocky texture needs 41
  refinements at 10 px and 106 at 40 px. With 8, the sum of its stations' margins falls
  from 123 to 71, and the lower quartile, the run's `margin`, is unchanged at 0.399; on
  the noise it is unchanged at 0.248.
- **The path was one solve on all six**, and is exact whatever it takes
  ([the ring's worst case](#speed)).

## Bead tracking: convergence

The basins are pinned by `tests/bead.rs`, which fails if one shrinks by more than 10%.

**The fixtures.** The arc (R = 150 px, 210 px long) and a sine (amplitude 12 px, period
160 px, 253 px long), each with a bead 30 px wide, blurred by σ 1.2 px, under 2 DN of
noise. They are tracked with the default config, except that `min_width` is 20 px.

**The perturbations.** The prior is the true centreline from 15 px in from each end,
moved off it by one of the perturbations below.

**Converging** means that after the default 3 passes every refined station is within
0.1 px of the true centreline. A basin is the largest perturbation that converges.

| Perturbation of the prior | Arc | Sine |
|---|---:|---:|
| translation along the normal, either way | 15.0 px | 15.0 px |
| rotation about its midpoint | 21.0° | 15.9° |
| a sine of wavelength `L/2` along the normal (105 and 126 px) | 7.2 px | 12.8 px |
| a sine of wavelength `L/4` (53 and 63 px) | 3.3 px | 4.1 px |
| a Gaussian bump at the middle, σ 5 px of arc | 0.91 px | 0.69 px |
| a Gaussian bump, σ 15 px | 15.5 px | 16.4 px |
| 5 px of translation, plus a rotation | 16.9° | 16.3° |
| 5 px of translation, plus a bump of σ 15 px | 10.3 px | 10.0 px |

How to read it:
- **A translation converges up to the tracking reach, `track.max_offset`.** Beyond it, every
  station is rejected: with `Offset`, then with `NoPair` once a strip holds only one of
  the bead's edges, then with `Caliper(NoEdge)`. At no translation tried, up to 80 px,
  does a station take anything but the bead for a hit.
- **A rotation converges well beyond the reach at the ends.** 21° moves the arc's ends by
  38 px. A rotation is a straight correction, which the bending penalty does not resist,
  so the stations within reach carry the rest.
- **Local error is what the bending length decides.** A bump 5 px wide converges only
  below 1 px.
- **Past a rotation's or a sine's basin, the stations left off the bead are at the curve's
  ends;** past a bump's, they are at the bump.

### The bending length

The local-deformation basins on the arc, and the noise the refined centreline keeps on a
straight bead 30 px wide whose prior is 2 px off and bent by a further 1 px, averaged over
8 seeds:

| `bending_px` | Bump σ 5 px | Bump σ 15 px | Sine at `L/4` | Coarsest polygon | Curve rms / max, 2 DN | Curve rms / max, 5 DN |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 0.22 px | 3.0 px | 0.62 px | a vertex every 14 px | 0.009 / 0.023 px | 0.021 / 0.049 px |
| 4 (default) | 0.91 px | 15.5 px | 3.3 px | every 17 px | 0.011 / 0.027 px | 0.028 / 0.064 px |
| 3 | 2.0 px | 15.5 px | 9.6 px | every 32 px | 0.013 / 0.030 px | 0.030 / 0.071 px |
| 2 | 13.2 px | 15.5 px | 10.5 px | its two ends | 0.014 / 0.033 px | 0.034 / 0.079 px |

- **A shorter bending length widens every local basin and lets more noise into the curve.**
  The noise columns do not change with more passes, because the curve converges in fewer.
- **More passes help little.** With 6 passes instead of 3, no basin widens by more than
  1.7 px, except that `bending_px` 2 then converges from a bump of σ 15 px as tall as
  24 px, beyond the reach.
- **A schedule that shortens the bending length from call to call pays only with more
  passes.** It was tried by feeding each result to the next call as its prior.
  - 8, 4 and 2 px with one pass each lets in the noise of 3 px, but its local basins are
    no wider than those of a fixed 3 px over the same 3 passes, and some narrower.
  - With two passes each, every basin is wider than a fixed 3 px over the same 6 passes,
    at the same noise; it converges even from the polygon of the arc's two ends.

## Real data: bead tracking on DamSegment cracks

A crack in concrete is a dark line a few pixels wide, with rough walls, in a textured
surface. Cracks test whether the tracker locks onto a real curvilinear structure from a
perturbed prior and follows it. The data is DamSegment, by V. Gharehbaghi, C. R. Bennett,
R. Lequesne, H. Zhao and J. Li: Mendeley Data,
[doi:10.17632/z5z6gtt5t4.1](https://doi.org/10.17632/z5z6gtt5t4.1), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It holds 1500 photographs of
concrete, 640×640, in Easy, Medium and Hard sets of 500, with hand-drawn crack masks.

**The reference.** Each crack mask is skeletonised and split at its junctions into
non-branching paths of at least 80 px: 8680 paths (995, 2793 and 4892 per set). The
reference width is the mask's, `2·EDT − 1`. The masks are rasterised polygons, about
twice as wide as the dark line, and their centreline lies a pixel or two from it. The
reference is pixel-level, so these numbers measure robustness, not subpixel accuracy:
the synthetic rows above measure that.

**The runs.** Each path is tracked from itself and from 22 perturbations of it, 199,640
calls in all:
- translations of 1 to 12 px;
- rotations that move its ends by 2 to 12 px;
- a sine of wavelength `L/2` with an amplitude of 1 to 6 px;
- a Gaussian bump, σ 10 px, 2 to 12 px high;
- Douglas–Peucker polygons of 10 and 6 vertices;
- a quarter of its length cut off one end.

The image is BT.601 luma. The config is the default, except:
- `polarity` dark;
- a width range of `max(2, w/4)` to `2w` for a mask width `w`;
- a reach (`track.max_offset`) of 8 px and a `spacing` of 2 px;
- a `threshold` of 3;
- no obliquity gate in the final stage.

**What counts.** A station is *on the crack* within half the mask's width of its
centreline, plus 1 px. A call is *locked* when 90% of its stations are on the crack. It is
*converged* when 90% lie within 1 px of the curve tracked from the unperturbed path, a
test that needs no annotation.

From the 18 perturbations within the reach (displacements up to 8 px, the polygons and the
truncation):

| Set | Paths | Centre from the mask's centreline, median / p95 | Support | Width, measured / mask | Locked from the path itself | Locked | Converged | Time per call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Easy | 995 | 1.59 / 5.69 px | 91% | 6.3 / 10.9 px | 91% | 87% | 62% | 0.45 ms |
| Medium | 2793 | 1.74 / 5.02 px | 90% | 4.8 / 9.5 px | 92% | 88% | 74% | 0.34 ms |
| Hard | 4892 | 1.33 / 4.09 px | 86% | 3.9 / 6.6 px | 89% | 83% | 82% | 0.23 ms |
| all | 8680 | 1.51 / 4.78 px | 88% | 4.4 / 8.2 px | 90% | 85% | 77% | 0.27 ms |

The basin, over all three sets. The last column counts the calls that did not lock but
still report a support of at least 0.5:

| Perturbation of the prior | Prior on the crack | Locked | Converged | Not locked, support ≥ 0.5 |
|---|---:|---:|---:|---:|
| translation, 2 px | 99% | 89% | 82% | 10% |
| translation, 4 px | 45% | 87% | 69% | 12% |
| translation, 6 px | 7% | 78% | 54% | 20% |
| translation, 8 px (the reach) | 1% | 51% | 29% | 42% |
| translation, 10 px | 0% | 21% | 10% | 55% |
| translation, 12 px | 0% | 6% | 2% | 51% |
| rotation, ends moved 8 px | 6% | 72% | 48% | 26% |
| rotation, ends moved 12 px | 1% | 28% | 12% | 67% |
| sine, amplitude 6 px | 14% | 83% | 57% | 16% |
| bump, 8 px high | 31% | 85% | 80% | 14% |
| bump, 12 px high | 15% | 62% | 50% | 35% |
| polygon of 6 vertices | 97% | 90% | 88% | 9% |

Against scikit-image's `active_contour`, on 120 of the paths (40 per set) from the same
priors within the reach. The snake is open, with free ends, `w_line = −1` and
scikit-image's other defaults, on the luma smoothed by a Gaussian of σ 3 px:

| Method | Centre, median / p95 | On the crack | Locked | Converged | Time per call |
|---|---:|---:|---:|---:|---:|
| `BeadTracker` | 1.37 / 4.78 px | 96% | 86% | 76% | 0.31 ms |
| `active_contour` | 1.56 / 13.18 px | 82% | 64% | 92% | 523 ms |

How to read them:
- **The reference is good to about 1.5 px.** From the path itself, the tracked curve sits
  a median 1.46 px from the mask's centreline. That includes an offset of 0.6 px in +y and
  none in x, roughly uniform over the image. On a synthetic line the same config reads
  the centre exactly, so the offset is the annotation's registration or the cracks'
  lighting, not the tracker. The 10% of paths that do not lock even from themselves are
  mostly narrow masks: in the ones inspected, the tracker sits on the dark line and the
  mask's centreline runs beside it. The masks are about twice as wide as the dark line
  the tracker measures, so the width column is a sanity check, not an error.
- **The tracker locks to about its reach, but where exactly it ends depends on the prior.**
  - Locked stays at 87% from a 4 px translation and 78% from 6 px, and falls past the
    8 px reach.
  - Converged falls faster. From 4 px off, 69% of calls end within 1 px of the curve
    tracked from the path itself.
  - A strip on rough concrete can hold more than one dark pair, and the score favours the
    pair nearer the station, so the prior decides between them.
  - Three passes almost never bring every station's correction under `tol` on a rough
    crack: 99.9% of calls stop on `PassLimit`. On a subset of 387 paths, 6 or 10 passes
    raise converged by 6 to 12 points and lower locked by 2 to 3.
  - The corrections shrink from pass to pass, then level off. On 300 paths with 10
    passes, the median rms correction falls from 0.25 px at the third pass to 0.09 px at
    the tenth, about a tenth of the stations' scatter about the solved curve, and the
    median largest correction to 0.33 px. Only 13% of those calls end `Converged`.
- **Failure is mostly silent.** 91% of the calls that do not lock still report a support
  of at least 0.5: a median of 0.84, against 0.94 for a call that locked. Neither
  support, `center_rms` nor `longest_gap` tells the two apart well.
  - Nor do the final stage's `confidence` or a `min_margin`. Over 5400 calls on 300 paths,
    the chance that a locked call scores better than one that did not (the AUC) is 0.71
    for support, 0.68 for the longest gap, 0.59 for `center_rms` and 0.48 for the
    median `confidence`. With a `min_margin` of 0.1 to 0.3, it is 0.66 to 0.68 for
    support, and one more call in a hundred locks.
  - A support threshold that keeps 90% of the locked calls still passes 65% of those
    that did not lock.
  - Beyond the reach, the tracker takes the next dark structure for the crack: a pit, a
    shadow, a parallel crack. It measures that structure as it would the bead.
  - The synthetic fixtures have nothing beyond the reach to lock onto. On a textured
    surface, keep the prior within the reach, or check the result some other way.
- **The library's defaults for the final stage suit clean edges, not rough ones.** With
  the default threshold of 5 and the final stage's obliquity gate of 30°, support falls
  from 88% to 55%, while locked and converged do not change: the final stage only
  measures. Most of the lost
  stations are `NoPair`, where one edge of the pair fails the obliquity gate: a rough
  crack wall's gradient direction is not a reliable test. Most of the rest are
  `Caliper(NoEdge)`, below the threshold.
- **`active_contour`** converges more consistently, 92%, and from further: 45% of its calls
  lock from a 10 px translation, against 21%.
  - Its free ends slide along the crack and past it, in some calls off the image, so only
    64% of its calls stay on the crack.
  - It takes 523 ms per call, median: up to 2500 iterations on one core.
- **Speed.** A call takes 0.27 ms, median, and 0.89 ms at p95, through the Python bindings.
  That is 4.2 µs per station, for a median of 64 stations, each measured in 3 tracking
  passes and the final stage.

The dataset is not distributed with this repository.
[`tools/bead_eval/README.md`](../tools/bead_eval/README.md) downloads it and reproduces the
numbers.

## Finding a bead without a prior, and choosing both walls

Two offline evaluations on DamSegment cracks. Methods and full tables are in
[`tools/bead_eval/README.md`](../tools/bead_eval/README.md#results).

- **Acquisition:** a detected path seeds the tracker about as well as the truth does, so a
  ridge detector's sub-pixel output adds nothing. The open problem is choosing the bead
  among other lines.
- **Coupled pairing** locks
  more often and accepts fewer wrong locks at equal coverage. Its margin does not separate
  the wrong locks that remain (AUC about 0.5).

## Real data: shape matching

`examples/pose_audit` checks every recovered pose against corrmatch's masked ZNCC of the
pose-warped reference against the scene, an independent algorithm over different data.
The data is 1280×1024 beverage can ends: the model is built from the first frame of each
folder, the search is full 360°, and `min_contrast` is tuned per folder (see the
[shape-matching guide](shape-matching.md#getting-a-clean-model)).

| Folder | Found | Median score | Median ZNCC | Min ZNCC | Angle coverage | Median time |
|---|---|---|---|---|---|---|
| dome illumination | 50 / 50 | 0.998 | 0.961 | 0.916 | 321° | 5.6 ms |
| bright field | 50 / 50 | 0.997 | 0.915 | 0.850 | 322° | 6.6 ms |
| dark field | 50 / 50 | 0.962 | 0.953 | 0.847 | 321° | 8.3 ms |
| second product, dome | 48 / 48 | 0.997 | 0.939 | 0.907 | 336° | 26.0 ms |
| third product, bright field | 19 / 19 | 0.998 | 0.929 | 0.821 | 231° | 11.2 ms |
| production line, bright field | 39 / 39 | 0.978 | 0.921 | 0.823 | 46° | 9.5 ms |

Angle coverage is 360° minus the largest gap between recovered angles. A deliberately wrong
angle or a 25 px offset lowers the ZNCC by 0.3 or more, which `tests/corrmatch_bridge.rs`
pins.

`pose_audit xcheck` runs corrmatch's own rotation-enabled search next to `ShapeMatcher` and
compares the two poses. Over 20 frames per folder, the disagreement is |Δpos| p95
0.87–1.31 px and |Δangle| p95 0.35–0.66°. These figures add up both matchers' errors,
including corrmatch's rotation-grid quantization.

## Real data: the can-end chain

`examples/inspect_canend` locates the tab, takes its pose as the fixture, measures the rim
with 96 radial calipers in the tab's frame, and fits a circle with a Tukey (2 px) loss.
Tolerance is 2 px on `max_dev`.

| Folder | Frames measured | Mean radius | σ | Per-frame rms |
|---|---|---|---|---|
| dome illumination | 50 / 50 | 365.237 px | 0.282 px | 0.20–0.54 px |
| dark field | 50 / 50 | 365.696 px | 0.307 px | 0.28–0.60 px |

All 96 calipers survive the robust fit in every frame. σ is an upper bound on
repeatability, because it is measured over different physical cans, so part-to-part
variation of the rim is inside it.

The can-end dataset is not distributed with this repository.

## Pose from point correspondences

`fit::fit_rigid` and `fit::fit_similarity`, measured 2026-12-02. The fixture
(`tests/fit_pose/fixture.rs`) is 40 points scattered over a 100 × 80 box, a known
transform, Gaussian noise of σ per axis on the destinations, and a fraction of destinations
replaced by points drawn uniformly over the destinations' bounding box (wrong matches). The
units are arbitrary: read them as millimetres.

The rows in [Accuracy envelopes](#accuracy-envelopes) sweep σ ∈ {0.01, 0.05, 0.2} and 0, 20
and 40% wrong matches, 100 trials per cell, each with its own support and a rotation
within ±170°, under one setting: RANSAC with 200 draws, a tolerance of 0.75 and at
least 12 pairs, then a Tukey loss of 1.0. Every worst cell is σ = 0.2 with 40% wrong
matches, where 24 true pairs remain; the σ there is what least squares gives on 24 pairs
(0.2 / √24 = 0.041 in position). `tests/accuracy/pose.rs` pins the rest:

| Quantity | Measured | Enforced |
|---|---:|---|
| True pairs used, worst cell | 100% | ≥ 99.5% |
| Wrong matches used, worst cell | 0.19% | ≤ 0.3% |
| Unrelated point sets accepted as a pose (500 sets, each model) | 0 | 0 |
| Largest consensus chance gathers among 40 unrelated pairs, rigid / similarity | 3 / 3 | ≤ 5 |
| Predicted σ over Monte Carlo σ, least squares, per parameter | 0.970–0.998 | 0.9–1.1 |
| The same, on a 4 × 4 cluster 360 from the origin | 0.968–0.991 | 0.9–1.1 |
| The same, RANSAC and Tukey with 20% wrong matches | 0.981–1.014 | 0.9–1.1 |

The covariance rows compare the root of the mean reported variance with the spread of the
estimate at σ = 0.05, over 2000 trials (400 for the robust row), for `(θ, tx, ty)` and the
similarity's `ln s`. The covariance describes random error in the pairs used and nothing
else.

What `tests/fit_pose.rs` checks beside these:
- **Near-coincident support.** Points within about eight `f32` steps of each other are an
  error. A tight cluster is a valid support with a weak rotation, and its covariance says
  so: the far-away origin is uncertain, a point inside the cluster is not.
- **Repeated geometry.** A grid matched one pitch off, every feature alike, fits with no
  residual and the wrong translation. The fit cannot detect it. With a third of the pairs
  one pitch off, the larger consistent group is returned.
- **Mirrored pairs.** Never a reflection: an error on a square part and under RANSAC, and
  on an elongated part a rotation whose RMS is as large as the part is wide.

The speed rows use the `fit_pose` bench: the same box with σ = 0.05, and 30% wrong matches
in the RANSAC cases, whose time is the 200 hypotheses each scored against every pair.

## Planar rig substrate pose

`metric::rig::RigPoseEstimator`, measured 2026-10-16. The speed rows above use the
`rig` bench: one view 3 px wrong every tenth step, so the biweight runs from both starts
there. A step costs about 0.5 µs per view.

### Synthetic accuracy

The fixture (`tests/rig/fixture.rs`) has three affine views 120° apart around the plane
origin, 30 mm out, at 20 px/mm with their own shear and aspect, and a known per-step
increment: 0.4 mm along x with a slow sine across it and 0.011° of rotation per step on
average. Shifts get 0.05 px of Gaussian noise per axis, and the estimator runs with its
defaults (shift floor 0.05 px). Per-step increment error over 300 steps and eight seeds:

| Component | Bias | σ |
|---|---:|---:|
| tx | −0.000005 mm | 0.0015 mm |
| ty | 0.00002 mm | 0.0015 mm |
| θ | −0.00002° | 0.0028° |

The accuracy suite pins the worst seed: translation |bias| 0.0002 mm and σ 0.0016 mm
(envelope 0.0004 / 0.0025), rotation |bias| 0.0003° and σ 0.0029° (envelope 0.0005 /
0.0045). The cases `tests/rig_pose.rs` checks:

- **Noise-free** shifts give every increment to 2·10⁻⁵ mm and 2·10⁻⁶ rad, and the
  300-step pose to 2·10⁻³ mm.
- **The final pose** after 300 noisy steps lies within 4σ of its reported covariance in
  every seed.
- **A bridged step** carries the previous increment with a larger covariance; after three
  bridged steps in 60 the pose is within 0.05 mm.
- **A gross view** 3 px (~60σ) wrong is rejected by the biweight, leaving the step within
  0.004 mm and 10⁻⁴ rad. Huber alone gives it weight below 0.1 but leaves at least twice
  that error.
- **A single-view step** holds the previous rotation increment (or zero), and its
  translation is off by the rotation error times the lever to the origin.
- **The smoother** brings the increment RMS below 0.6 of the raw one at 0.2 px of noise,
  fills a three-step gap to 0.02 mm and gates a consistent 0.5 mm spike.
- **A 1% plane-height error** leaves the views agreeing to 10⁻³ mm while the path-length
  ratio reads 0.990.

### Synthetic sequence benchmark

`tools/sequence_bench` presets `rig-bridged`, `rig-gross` and `rig-single-view`, seed 86,
measured 2026-10-16 on `main` at 2d3294b with this operator, by
`tools/sequence_bench/rig_eval.py`. The settings were frozen before the run:
`TranslationEstimator` defaults except `region_check=None` (the substrate rotates
0.48° per frame on the arc, so one view's regions disagree by design), the shift lifted
at the centroid of the previous frame's registration mask, and `RigPoseEstimator`
defaults anchored at the given frame-0 pose. Errors are per-step increment errors over
the 39 steps against `truth.poses`.

| Preset | tx bias / σ (su) | ty bias / σ (su) | θ bias / σ (°) | Provenance | Path ratio |
|---|---|---|---|---|---:|
| rig-bridged | 0.033 / 0.018 | −0.008 / 0.003 | −0.0007 / 0.0083 | bridged at frames 20, 21; all others measured | 0.987 |
| rig-gross | 0.035 / 0.021 | 0.018 / 0.016 | 0.0016 / 0.0082 | the moving camera rejected on all ten steps it moves (times 14→15 to 23→24), the other two weighted ≥ 0.96 | 0.988 |
| rig-single-view | 0.034 / 0.018 | −0.003 / 0.020 | −0.0007 / 0.0083 | single-view at frames 20, 21, with view 0 | 0.988 |

The translation bias is the registration's, not the lift's: against the exact image motion
of each lift point, the accepted shifts err by 0.002 ± 0.037 px in x and 0.052 ± 0.034 px
in y (111 shifts, rig-bridged), and the 1.2% path shortfall follows from it. Under that
error, the steps' residual scale has median 1.00 at the default 0.05 px shift floor; the
registration's own covariances (σ 0.003–0.005 px) would put every view 10–50σ off.
Re-run with the registration-calibration solver (frozen observations, 30 iterations), the
same presets move by at most 0.004 su in translation bias and σ and 0.002° in rotation, the
accepted shifts err by 0.004 ± 0.038 px in x and 0.054 ± 0.034 px in y, and the path
ratios are unchanged (0.987–0.988).

## Planar curve geometry

`curve::Curve`, measured 2026-12-02. The speed rows above use the `curve` bench: a closed
three-lobed outline about 2000 px long. A nearest-point query visits every segment, so
its cost is linear in the vertex count; `at` is a binary search. `offset` (measured
2026-12-03) checks each output span against the source segments within `|d|` of it, so
its cost grows with the number of segments in `2|d|` of arc: 20 at 1000 vertices and 200
at 10 000 for a 20 px offset. The 200 px offset folds round all three lobes and crosses
itself between them.
### Synthetic accuracy

The fixture (`tests/accuracy/curve.rs`) is a logarithmic spiral, `r = a·e^{0.15θ}` over one
turn. Its arc length, tangent and curvature are closed forms, and its curvature falls by a
factor of 2.6 along it. Vertices are placed on the true curve at a uniform true spacing
`h` and stored in `f32`, without noise, so the rows show the polyline's own discretisation
and the `f32` storage. In pixels the spiral runs from r = 80 to 205 px: 844 px long, with
curvature from 0.0124 down to 0.0048 1/px. Each spacing is swept over three sub-pixel
offsets of the centre, and the table gives the worst.

| Spacing `h` | Arc length, px | Position at arc length, px | Normal angle, degrees | Curvature, fraction |
|---|---:|---:|---:|---:|
| 0.5 px | −0.0003 ± 0.0001 | 0.0004 ± 0.0001 | −0.0001 ± 0.0003 | 0.000002 ± 0.00096 |
| 1 px | −0.0014 ± 0.0006 | 0.0016 ± 0.0004 | −0.0003 ± 0.0002 | 0.000004 ± 0.00025 |
| 2 px | −0.0055 ± 0.0023 | 0.0064 ± 0.0016 | −0.0014 ± 0.0008 | 0.00002 ± 0.00006 |
| 4 px | −0.0219 ± 0.0092 | 0.0254 ± 0.0065 | −0.0054 ± 0.0030 | 0.00007 ± 0.00004 |

- **Arc length** is each vertex's cumulative chord length minus its true arc length. The
  chords fall short by the fraction `h²κ²/24`, which accumulates: 0.03 px at the end of
  the curve at `h` = 4 px.
- **Position** is the distance from `at(s)` to the true point at arc length `s`, every
  0.37 px: the chord's sagitta `h²κ/8` across the curve and the arc-length shortfall along
  it.
- **Normal angle** and **curvature** are from `frames` at the window `2h`, over the
  vertices at least `3h` from an end. Curvature is the estimate over the truth, minus one.
  Its bias grows with `h²`; its spread grows as `h` falls, because the `f32` rounding of
  the points (about 3·10⁻⁵ px at these coordinates) is divided by a shorter chord.
- **At the two end vertices** of an open curve the chord is one-sided, and the tangent is
  off by about `κh/2`: 1.4° at `h` = 4 px on this curve, 0.2° at 0.5 px.

On a calibrated plane, the same spiral in millimetres (r = 20 to 51 mm) lies on a plane
tilted about 30° to a camera with lens distortion, 450 mm away at about 5 px/mm. Its
vertices are projected to `f32` pixels and mapped back with `Curve::to_plane`:

| Spacing `h` | Position, µm | Normal angle, degrees | Curvature, fraction |
|---|---:|---:|---:|
| 0.25 mm | 0.023 ± 0.010 | −0.0003 ± 0.0008 | 0.000002 ± 0.0015 |
| 0.5 mm | 0.023 ± 0.010 | −0.0014 ± 0.0009 | 0.00002 ± 0.0004 |
| 1 mm | 0.023 ± 0.010 | −0.0054 ± 0.0030 | 0.00007 ± 0.0001 |

The position error is the round trip through `f32` pixels and the iterative undistortion.
The frames are taken in the plane, where the spiral is a spiral: their biases are the
pixel table's at the same number of vertices, and their spread is the rounding of the
mapped points.

The accuracy suite pins the worst cell of each column:

| Quantity | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| vertex arc length | px | 0.0219 | 0.0092 | 0.033 / 0.014 |
| position at arc length | px | 0.0254 | 0.0065 | 0.038 / 0.0098 |
| frame normal angle | degrees | 0.0054 | 0.0030 | 0.0081 / 0.0045 |
| frame curvature | fraction | 0.00007 | 0.00096 | 0.00012 / 0.0015 |
| position on the plane | µm | 0.023 | 0.010 | 0.035 / 0.016 |
| frame normal angle on the plane | degrees | 0.0054 | 0.0030 | 0.0081 / 0.0045 |
| frame curvature on the plane | fraction | 0.00007 | 0.0015 | 0.00012 / 0.0023 |

`tests/curve.rs` checks the cases around them: lines, circles in both orientations, a
concave polygon and a sine; the seam of a closed curve; duplicate and zero-length
samples; and nearest points that are ambiguous at the centre of a circle and between two
branches.

### Offsets

`Curve::offset`, measured 2026-12-03 (`tests/accuracy/curve_offset.rs`). Every offset is
sampled at its points and three points inside each span. Each spacing is the worst cell over
the distances and joins listed:

| Spacing `h` | Circle r = 100 px, d = +10, −10, +40 px, round and miter | Spiral, d = ±10 px, round |
|---|---:|---:|
| 0.5 px | −0.00024 ± 0.00013 | +0.00015 ± 0.00009 |
| 1 px | −0.0010 ± 0.0005 | +0.0006 ± 0.0004 |
| 2 px | −0.0039 ± 0.0021 | +0.0024 ± 0.0015 |
| 4 px | −0.0155 ± 0.0083 | +0.0097 ± 0.0061 |

- **The circle** row is each sample's distance from the centre minus `r − d`. The
  offset of an inscribed polygon falls inside the true offset as the polygon falls inside
  the circle, by about two thirds of its sagitta `h²κ/8` on average. Inner corners are
  cut exactly and miter points lie on the circle's normals, so the two joins agree.
- **The spiral** row is each sample's distance from the true spiral minus 10 px, found by
  a golden-section search on the closed form. Towards the centre of curvature the offset
  is further than 10 from the spiral by its chords' sagitta, and away from it nearer.

On the calibrated plane of the table above, a 30 mm circle offset by ±5 mm and the spiral
offset by ±3 mm, both in millimetres after `to_plane`:

| Spacing `h` | Circle, µm | Spiral, µm |
|---|---:|---:|
| 0.25 mm | −0.18 ± 0.09 | +0.16 ± 0.09 |
| 0.5 mm | −0.72 ± 0.36 | +0.62 ± 0.37 |
| 1 mm | −2.88 ± 1.45 | +2.46 ± 1.49 |

These are the chords' sagitta again: the offset in the plane adds nothing measurable to
the mapping.

**Fold extent.** An ellipse with semi-axes 120 and 60 px, offset inwards by 40 and 50 px,
past its smallest radius of curvature (30 px) but not its semi-minor axis, folds about
both ends of its major axis. Its swallowtails close on the axis, where
`√(a² sin² t + b² cos² t) = d·a/b`. Each detected end of a fold's stretch, minus the true
one in true arc length, positive when the stretch is reported longer (worst cell over
three sub-pixel offsets of the centre):

| Spacing `h` | Error, px |
|---|---:|
| 0.5 px | −0.033 ± 0.061 |
| 1 px | −0.073 ± 0.122 |
| 2 px | +0.053 ± 0.243 |
| 4 px | −0.149 ± 0.492 |

The ends are where two offset polylines cross at a shallow angle, so the sagitta of each
moves the crossing along them by about `h/8`.

| Quantity | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| offset distance, circle | px | 0.0155 | 0.0083 | 0.023 / 0.0125 |
| offset distance, spiral | px | 0.0097 | 0.0061 | 0.015 / 0.0092 |
| offset distance, circle on the plane | µm | 2.88 | 1.45 | 4.3 / 2.2 |
| offset distance, spiral on the plane | µm | 2.46 | 1.49 | 3.7 / 2.2 |
| ends of a fold's stretch, ellipse | px | 0.149 | 0.492 | 0.22 / 0.74 |

`tests/curve_offset.rs` checks the exact cases: a line, a concave polygon with both joins
(every corner and arc point exact), a circle inwards past its radius (a collapse), the
ellipse's fold, a slot narrower than `2|d|` (a fold), a neck the offset crosses and the end
of an open curve (self-intersections at known arc lengths), reversed orientation, the seam
of a closed curve, duplicate vertices and a zero distance.

## Real data: masked translation

Evaluated 2026-10-12 on all adjacent pairs of six private 320×97 camera-strip sequences:
development sequences A–D, which select settings, and held-out sequences E and F, which use
the identical frozen configuration. Each frame belongs to one camera group, and a group
change is a handover, counted as an explicit failure. Caller masks exclude stationary
foreground, unlit regions, the tracked bead's support and registered blank-difference
support; foreground is dilated by 3 px. Caller preprocessing uses masked normalized DoG at
sigma 1/4 px; registration uses the native estimator defaults. Source images and
annotations are not distributed.

| Split / run | Accepted / pairs | Coverage (before; at 0.06 px) | Closure median / p95 px (p95 before; at 0.06 px) | Python estimate median (ms) |
|---|---|---|---|---|
| development A | 265 / 484 | 54.8% (58.7%; 30.8%) | 0.0102 / 0.0386 (0.0398; 0.0316) | 3.24 |
| development B | 205 / 546 | 37.5% (59.9%; 19.4%) | 0.0243 / 0.2667 (0.3112; 0.2740) | 2.88 |
| development C | 63 / 139 | 45.3% (50.4%; 16.5%) | 0.0230 / 0.0321 (0.0753; 0.0241) | 2.99 |
| development D | 20 / 259 | 7.7% (18.1%; 2.7%) | 0.0147 / 0.1296 (0.1383; 0.0334) | 1.87 |
| held out E | 54 / 197 | 27.4% (52.8%; 5.1%) | 0.0157 / 0.0318 (0.0331; 0.0941) | 3.68 |
| held out F | 15 / 237 | 6.3% (6.8%; 4.2%) | 0.0782 / 0.1458 (0.2079; 0.1499) | 1.35 |

"Before" is the fixed 0.5 px regional limit and the previous solver, on the same inputs.
The regional check is now the covariance-normalized `RegionCheck` with its default
`bias_floor_px` of 0.1 px, a tolerance chosen by the user; "at 0.06 px" is the
calibrated minimum floor (registration calibration, below). E and F ran once at each
floor, with the settings frozen. Coverage counts every pair, including camera handovers. Closure statistics include only
pairs accepted in both directions. Python estimate times include image/mask conversion
but exclude I/O, mask preparation and filtering; those preparation costs are separately
reported by the evaluator. Their p95 can exceed the 5 ms online budget.

The failure counts (model mismatch / ambiguity / refinement budget / camera handover)
are 158/60/1/0, 326/5/9/1, 74/2/0/0, 236/3/0/0, 141/0/0/2 and 128/93/0/1 in table
order (before: 103/60/37/0, 147/5/66/1, 67/2/0/0, 204/3/5/0, 89/0/2/2 and 126/93/1/1).
Low coverage is a material limitation: translation alone does not cover these runs. Most
regional disagreement here is a real departure from translation, not noise (below). Even accepted estimates have
nonzero closure, and local covariance does not account for accumulated drift. Similarity
registration and anchored sequence consistency need separate validation.

Median distances to another estimator's saved raw motion estimates are 0.024, 0.074,
0.047, 0.065, 0.020 and 0.153 px. Those saved estimates are generated comparisons,
not independent motion ground truth. Blank differences give foreground support;
precise bead boundaries still come from original bead images.

In the local propagation demonstration (measured with the previous regional check), a saved
generated ribbon at frame 150 of sequence A is transported independently in both
directions. It produces 67 backward and 55 forward accepted measurements before explicit
motion-model rejection. Transported independent
walls, centerline and sections remain separate from caliper observations and the tracker's
regularized curve. Unsupported sections have typed rejection results; observations
never feed back into the immutable seed or registration. Overlays show transported walls
and local wall measurements. No image or annotation artifacts are committed.

## Registration calibration: the regional check

Measured 2026-10-16. The regional check compares independently refined quadrants by a
covariance-normalized χ² (`RegionCheck { max_chi2, bias_floor_px }`; translation 13.8 and
0.1 px, similarity 18.5 and 0.06 px; [registration.md](registration.md)). False rejects
are `ModelMismatch` results of motions the model represents exactly. 0.06 px is the
calibrated minimum floor for both estimators; translation's default 0.1 px is a
tolerance above it, chosen by the user after the private results, and the translation
rows below were re-run at it (the HPatches test split included, as a tolerance decision
rather than tuning).

### Synthetic false rejects

`tools/registration_eval/false_reject.py`: 320×97, a fresh band-limited texture per trial
(cosines with frequencies drawn from the masked DoG band's power, pixel-area
integrated), a 21-row band excluded from both masks, a translation within ±3 px or, for
similarity, also ±2 mrad and ±0.1% scale, Gaussian read noise and 8-bit quantization,
then the evaluators' masked DoG (σ 1/4 px). The stated noise is texture 4 DN under 4 DN
of read noise: it reproduces the development sequences' median formal translation σ
(about 0.007 px against 0.005–0.017 px). 1000 trials per cell after (seed 2; the
defaults were chosen on seed 1), 400 before.

| Texture / noise / preprocessing | Translation before → after (at 0.06 px) | Similarity before → after |
|---|---|---|
| 4 DN / 2 DN / DoG | 0.0% → 0.0% (0.0%) | 0.3% → 0.0% |
| **4 DN / 4 DN / DoG (stated)** | **0.0% → 0.0% (0.1%)** | **37.2% → 0.0%** |
| 4 DN / 8 DN / DoG | 0.3% → 4.5% (17.4%) | 93.8% → 8.5% |
| 12 DN / 1 DN / none | 0.0% → 0.0% (0.0%) | 0.0% → 0.0% |
| 12 DN / 4 DN / none | 0.0% → 0.2% (0.7%) | 4.8% → 0.4% |

The local covariance assumes independent residuals; after a band-pass they are
correlated, so at heavier noise the covariance is optimistic and false rejects grow. Rejection of the negative controls at the stated noise, after (before), 200
trials (100 before):

| Departure | Rejected |
|---|---|
| rotation 0.001 / 0.002 / 0.003 / 0.005 / 0.01 rad, translation | 0.5% / 36% / 100% / 100% / 100% (0% / 3% / 68% / 100% / 100%; at 0.06 px 20% / 100% / 100% / 100% / 100%) |
| anisotropic scale ±0.1 / 0.2 / 0.3 / 0.5 / 1%, similarity | 0% / 0.5% / 8.5% / 98.5% / 100% (43% / 72% / 95% / 100% / –) |

Before, similarity rejected small anisotropy only because it rejected nearly everything at
this noise.

### Real texture: HPatches

`tools/registration_eval/hpatches.py` on HPatches (MIT; `tools/datasets/registry.json`),
split by sequence (`tools/datasets/splits/hpatches.json`): 35 development sequences
(17 `i_`, 18 `v_`) tuned the similarity floor (0.035 → 0.06 px); the 81 test sequences
(40 `i_`, 41 `v_`) ran once with the settings frozen. Crops of 320×97 on a 194×388 px
grid of image 1, against images 2–6; masked DoG σ 1/4 px. Rates are of the pairs that
reached the regional check. Test split, after (before); translation at 0.06 px in
brackets:

| Pairs | Model | `i_` | `v_` |
|---|---|---|---|
| self, known motion: false rejects | translation | 0.45% (0.10%) [0.86%] | 0.19% (0.08%) [0.38%] |
| self, known motion: false rejects | similarity | 0.55% (2.9%) | 0.92% (2.8%) |
| self, + 2 DN noise: false rejects | translation | 2.8% (2.1%) [6.3%] | 0.46% (0.4%) [1.4%] |
| self, + 2 DN noise: false rejects | similarity | 5.8% (21.5%) | 2.0% (8.7%) |
| self, + 0.01 rad rotation: rejected | translation | 99.4% (99.4%) [99.7%] | 100% (99.8%) [100%] |
| self, + 0.5% anisotropic scale: rejected | similarity | 83.8% (94.7%) | 79.0% (91.4%) |
| rectified through H, + 0.01 rad rotation: rejected | translation | 97.7% [98.3%] | 98.8% [98.9%] |
| rectified through H, + 0.5% anisotropic scale: rejected | similarity | 82.7% | 92.3% |
| rectified through H, known motion: rejected | translation | 44.8% (34.8%) [64.1%] | 82.0% (73.0%) [92.0%] |
| rectified through H, known motion: rejected | similarity | 49.8% (75.3%) | 70.9% (91.7%) |

Self pairs (about 2 000–2 600 per row) resample image 1 by the known map: real texture, exact
model; accepted corner error median 0.006 px (translation) and 0.012–0.014 px
(similarity). Rectified pairs resample image k through the ground-truth homography:
real illumination (`i_`) or viewpoint (`v_`) change, but the homography's own error at
crop scale is in the truth. With the check off, accepted rectified translations are
0.43 (`i_`) and 0.70 px (`v_`) from it at the median, so those rejections are mostly
real disagreement rather than false rejects. On the development split the self-pair
false rejects are 0.36% / 0.30% (translation; 0.53% / 0.30% at 0.06 px) and
0.90% / 0.89% (similarity).

### Private sequences: what the regional disagreement is

With the check disabled (`--region-check off`) on development sequences A–D, translation's
regional disagreement has median 0.32, 0.38, 0.47 and 0.95 px, against a median formal σ
of 0.005–0.017 px: 40–60 times what noise explains. Its rank correlation with
forward/backward closure is weak (0.28, 0.10, −0.06, 0.31): closure is a consistency
check, insensitive to a model error both directions share. On A and B, refitting the
quadrant shifts as a similarity leaves 0.09 and 0.15 px median (D 0.61 px); the
rotation-like part, about 1 mrad, correlates 0.5–0.6 with the similarity estimator's
angle. With the check off, similarity's chained steps disagree with direct anchors by
0.79–2.0 px median per eight steps.

At the calibrated minimum floor the test therefore rejects much more on these strips
than the old check: translation coverage at 0.06 px is 30.8%, 19.4%, 16.5% and 2.7% (E
5.1%, F 4.2%). The default 0.1 px tolerates more of that model error, close to the old
limit, with closure p95 no worse than before on A–F (table above). That is a tolerance
choice, not a calibration.

### Convergence

Two fixtures reproduce `RefinementFailed`: a masked DoG of 10% speckle masks with shifts
within 0.01 px of an integer (7 of 12 failed: taps entering and leaving validity), and a
sparse texture on an exactly flat background (failed: a near-zero robust scale makes
the solve creep). The frozen observation set fixes the first, the 30-iteration budget the
second. With the check off, translation's refinement failures on A–D fall from
37/66/0/5 to 1/9/0/0; accepted shifts move by 0.003–0.014 px median (p95 0.015–0.08 px)
from the previous solver.

## Local masked similarity and anchored sequence experiments

Known-transform accuracy and the private-sequence results (updated with the calibrated
regional check) are in
[`tools/registration_eval/README.md`](../tools/registration_eval/README.md#results). The
similarity estimator stays behind `corr-experimental` until the evidence supports promotion.
