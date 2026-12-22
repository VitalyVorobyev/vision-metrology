# Speed

Timings of every benchmarked operator: Criterion estimates, one thread, Apple M4 Pro, idle
machine, Rust 1.100 release build.
The headline numbers are in the [performance guide](../performance.md).

## Speed

Shape matching on a 1280×1024 scene with an 800-point model:

| Operation | Time |
|---|---|
| model creation | 0.24 ms |
| full 360° `find`, clean scene | 1.9 ms |
| full 360° `find`, heavily cluttered scene | 3.3 ms |
| tracked `find` (±60 px ROI, ±10° prior) | 0.70 ms |
| full 360° `find`, `greediness = 0.0` | 2.8 ms |
| `find` over a 0.8–1.25× scale range | 12.7 ms |
| full-frame direction field (not computed during `find`) | 1.75 ms |
| 2-D edge detection, `u8`, full frame, a slanted step | 2.6 ms |

Scale-invariant search (estimate, resample, verify) is about 2.2–2.4× faster than scanning
the equivalent scale range on the same scene, with the same found-rate and accuracy.

Continuous profiles (`ProfileSampler`) on a 1280×1024 `u8` frame,
stations on a circle of radius 300 px with radial directions, offsets 0.5 px apart:

| Operation | σ 1 px | σ 2.5 px |
|---|---:|---:|
| 100 stations × 11 offsets | 101 µs | 425 µs |
| 100 stations × 41 offsets | 379 µs | 1.57 ms |
| 400 stations × 11 offsets | 415 µs | 1.69 ms |
| 400 stations × 41 offsets | 1.50 ms | 6.27 ms |
| one strip caliper, 40 px, 41 samples (`Derivative::Continuous`) | 4.2 µs | 15.9 µs |

A sample costs about 0.09 µs at σ 1 px and 0.4 µs at σ 2.5 px, growing with the
support's `π (4σ)²` pixels. The same strip with the default derivative takes 0.29 µs.

Other operators:

| Operation | Time |
|---|---|
| `fit_circle`, 500 points | 2.0 µs |
| `fit_circle`, 500 points, Tukey loss | 4.1 µs |
| `fit_line`, 500 points | 0.92 µs |
| `fit_ellipse` with RANSAC, 1000 points | 473 µs |
| `fit_rigid` / `fit_similarity`, 100 pairs | 1.08 / 1.10 µs |
| `fit_rigid`, 100 pairs, Tukey loss | 2.2 µs |
| `fit_rigid`, 1000 pairs | 8.5 µs |
| `fit_rigid` / `fit_similarity`, 100 pairs, RANSAC (200 draws) and Tukey | 20 / 32 µs |
| `fit_rigid` / `fit_similarity`, 1000 pairs, RANSAC (200 draws) and Tukey | 163 / 276 µs |
| `warp::Map::apply`, affine, 640×480, bilinear | 624 µs |
| `warp::Map::apply`, polar, 640×480, bilinear | 607 µs |
| `corr::find`, VGA scene, 64×64 template, rotation off / on | 4.68 / 22.4 ms |
| `corr::displacement`, 320×97 window, quadratic / + Lucas–Kanade | 1.58 / 1.72 ms |
| `corr::TranslationEstimator`, prepared two-mask 320×97, successful refinement and regions | 2.58 ms |
| `corr::TranslationEstimator`, prepared two-mask 1280×1024, successful refinement and regions | 112 ms |
| `corr::SimilarityEstimator`, prepared two-mask f32 320×97, native refinement and regions | 4.53 ms |
| `corr::SimilarityEstimator`, prepared two-mask f32 1280×1024, nearby prediction | 182 ms |
| `segment::boundaries`, 1280×1024 label map, 832 washers (1632 loops, 77 k corners) | 1.69 ms |
| `segment::boundaries_of_mask`, the same mask, labelling included | 4.30 ms |
| `segment::iso_contours`, the same washers as an `f32` coverage image | 4.42 ms |
| `metric::rig::RigPoseEstimator::estimate`, 1000 steps × 2 / 3 / 8 views | 1.04 / 1.52 / 2.43 ms |
| `metric::laser_line_to_profile`, 1024 samples, camera / reference frame | 134 / 140 µs |
| `metric::rig::RigPoseEstimator::estimate`, 10 000 steps × 3 views | 15.0 ms |
| `metric::rig::RigPoseEstimator::smooth`, 1000 / 10 000 steps | 94 µs / 0.92 ms |
| `curve::Curve::closed`, 1000 / 10 000 vertices | 2.0 / 20.4 µs |
| `curve::Curve::resample_count`, 1000 / 10 000 vertices | 4.0 / 41 µs |
| `curve::Curve::frames`, 1000 / 10 000 vertices, 5 px window | 32 / 394 µs |
| `curve::Curve::nearest`, one query, 1000 / 10 000 vertices | 4.8 / 48 µs |
| `curve::Curve::at`, one query, 1000 / 10 000 vertices | 19 / 25 ns |
| `curve::Curve::offset`, 1000 / 10 000 vertices, 20 px inwards, round joins | 245 µs / 9.6 ms |
| `curve::Curve::offset`, 1000 / 10 000 vertices, 20 px outwards, round / miter joins | 283 / 276 µs, 12.3 / 8.0 ms |
| `curve::Curve::offset`, 1000 / 10 000 vertices, 200 px inwards (folds) | 1.70 / 145 ms |

The masked registration rows are Criterion defaults. Inputs are deterministic
analytic texture with a central foreground exclusion, displacement `(0.7, −0.3)` and
default settings; the benches assert acceptance, so these include correlation,
photometry refinement, covariance and all regional checks. Preparation, I/O and caller
filtering are excluded. The native allocation gate finds zero allocations after
preparation even when masks change. Both 320×97 cases fit a 5 ms frame budget; this is
not a claim that a complete application sustains that rate.

### Bead tracking

The 1280×1024 frame contains an S-shaped bead 50 px wide and 1080 px long.
The prior is 2 px off and bent by a further 1 px. Every configured pass runs.

| Operation | Time |
|---|---|
| `track`, 100 stations, 1 pass | 0.47 ms |
| `track`, 300 stations, 1 pass | 1.39 ms |
| `track`, 300 stations, 3 passes | 2.71 ms |
| Same, reach ±30 px | 3.16 ms |
| Same as 3 passes at default reach, 30% gaps and a distractor | 2.70 ms |
| `explain_bead`, 300 stations, 3 passes | 3.78 ms |

Each pass measures one strip per station. The final stage adds another
strip at each station, for 1200 strips with 300 stations and three passes.
A gap still requires sampling the strips.

The narrow case uses the same bend, a 6 px bead, width bounds of 2–12 px,
a reach of ±8 px and 300 stations. The tracking grid is 1 px and the final
grid is 0.5 px.

| Pairing and sampling | Time |
|---|---|
| Per station, 3 passes | 0.99 ms |
| Coupled, 1 pass | 1.52 ms |
| Coupled, 3 passes | 2.46 ms |
| Coupled, 1 pass, continuous derivatives | 16.2 ms |
| Same continuous call with an all-visible mask | 17.3 ms |

Continuous sampling in both stages dominates the cost of enabling visibility.
The all-visible mask keeps the work comparable and gives an identical result.
It excludes mask construction and says little about scenes with large holes.

### Measured bead ends

On the 50 px bead, the default `BeadCapConfig` fans 61 rays out to two half
chords, 25 px here, sampled every 0.25 px. That gives 6,161 continuous
derivative samples per end. The sample count grows with bead width.

| Operation | Time |
|---|---|
| `track`, 300 stations, 3 passes, both ends measured | 5.38 ms |
| `BeadCapper::measure`, one end | 1.32 ms |

`measure`'s crate-private numerical cores (`benches/measure_numeric.rs`):

| Operation | Time |
|---|---|
| robust Whittaker smoother, 1 000 samples, 1 + 5 Huber solves | 112 µs |
| robust Whittaker smoother, 10 000 samples | 1.16 ms |
| robust Whittaker smoother, 100 000 samples | 11.5 ms |
| min-path, 300 layers × 65 × 21 cells × 2 planes, bands 8 and 2 | 3.02 ms |
| min-path, 61 rays × 113 radii, band 8, ends pinned | 24.3 µs |

The periodic variants against the open ones, measured together:

| Operation | Open | Periodic |
|---|---:|---:|
| robust Whittaker smoother, 1 000 samples | 112 µs | 249 µs |
| robust Whittaker smoother, 10 000 samples | 1.16 ms | 2.60 ms |
| robust Whittaker smoother, 100 000 samples | 11.5 ms | 25.6 ms |
| min-path, 300 layers × 41 bins × 2 planes, band 8, with every layer's rival | 166 µs | 377 µs |
| the same, path only | | 163 µs |

- **The smoother is linear in its length.** It takes about 20 ns per sample and solve at
  every size: 112, 116 and 115 ns per sample over its six solves. The bead tracker's own
  solves are a few hundred samples long. The smoother's rows, open and periodic, are for a
  banded factorisation of its normal equations. The solve in use now took 0.78 of the open
  times and 0.45 of the periodic ones when the two ran in turn.
- **The min-path is linear in its states.** It costs about 3.7 ns per state for the
  forward pass, the backward pass and the backtrack together. Most of that is the band
  passes.
- **The cyclic smoother costs about 1.3 times the open one.** It eliminates the samples
  once, with three right-hand sides where the open one has one.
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
