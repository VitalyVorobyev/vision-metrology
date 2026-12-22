# Speed

Timings of every benchmarked operator. One thread on an Apple M4 Pro in release mode unless stated otherwise.
The headline numbers are in the [performance guide](../performance.md).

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

Continuous profiles (`ProfileSampler`) on a 1280×1024 `u8` frame,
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

The masked registration rows are Criterion defaults. Inputs are deterministic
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

`measure`'s crate-private numerical cores (`benches/measure_numeric.rs`):

| Operation | Time |
|---|---|
| robust Whittaker smoother, 1 000 samples, 1 + 5 Huber solves | 116 µs |
| robust Whittaker smoother, 10 000 samples | 1.22 ms |
| robust Whittaker smoother, 100 000 samples | 12.1 ms |
| min-path, 300 layers × 65 × 21 cells × 2 planes, bands 8 and 2 | 2.99 ms |
| min-path, 61 rays × 113 radii, band 8, ends pinned | 25.0 µs |

The periodic variants against the open ones, measured together:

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
- **The bench's state space** has a ±8 px reach on a ¼ px
  grid, widths of 2–12 px on a ½ px grid, and present and absent planes. The tracker's
  coupled pairing runs on its stages' profile grids instead (1 px when tracking, 0.5 px
  in the final stage), and prunes the planes a layer lacks; its `track` call is in the
  [speed table](#speed).
