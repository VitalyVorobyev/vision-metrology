# Pose from correspondences and planar rigs

Accuracy of `mosaic`, `fit_rigid`, `fit_similarity` and `RigPoseEstimator`.
The headline numbers are in the [performance guide](../performance.md).

## Mosaic

Three cameras with lens distortion, two of them turned by 3°, over a plane tilted in the reference frame. `mosaic`
draws them on one grid of 0.96 mm per pixel, fitted by `PlaneGrid::covering`. Seven discs of 10 mm radius, some at the seams, lie within
0.006 mm of their true place (`tests/mosaic.rs` allows 0.02 mm). All pixels but at most 2 of 163,520 come from the camera that
the rule names, computed another way. The width of the grid holds what all
pixels of all images see to 0.05 mm, and its height is rounded to whole pixels. On a real pair, joined
in the middle of the overlap instead, a length across the seam is [2 µm short](physical.md#table-set-heights-and-mosaic).

## Pose from point correspondences

The fixture for `fit::fit_rigid` and `fit::fit_similarity`
(`tests/fit_pose/fixture.rs`) is 40 points scattered over a 100 × 80 box, a known
transform, Gaussian noise of σ per axis on the destinations, and a fraction of destinations
replaced by points drawn uniformly over the destinations' bounding box (wrong matches). The
units are arbitrary: read them as millimetres.

The rows in [Accuracy envelopes](../performance.md#accuracy-envelopes) sweep σ ∈ {0.01, 0.05, 0.2} and 0, 20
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
| The same, RANSAC and Tukey with 20% wrong matches | 0.986–1.020 | 0.9–1.1 |
| The same, 12 and 40 pairs, a loss that cuts into the noise: Tukey at 3.5 and 5 σ, Huber at 1 σ | 0.92–1.05 | 0.9–1.1 |
| The same, 8 pairs | 0.89–1.06 | 0.85–1.1 |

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

The speed rows of `metric::rig::RigPoseEstimator` use the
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
- **Views close together** give a rotation that is averaged with the previous step's. The table
  has two views at 1 px per mm with 0.05 px of noise, 400 steps and 40 seeds, defaults, in mrad.
  "Still" is the RMS rotation per step of a substrate that does not turn. The others are for a
  steady 5 mrad per step, 2000 in all.

  | Distance | Still, per step | 5 mrad: mean error of the sum | RMS error | Reported σ |
  |---:|---:|---:|---:|---:|
  | 0.1 px | 0.010 | −2000 | 2000 | 4627 |
  | 10 px | 0.49 | −533 | 546 | 1634 |
  | 30 px | 0.48 | −68 | 84 | 233 |
  | 50 px | 0.46 | −27 | 40 | 91 |
  | 99 px | 0.40 | −7.8 | 17 | 29 |
  | 101 px | 0.40 | −7.4 | 17 | 28 |
  | 200 px | 0.34 | −1.7 | 7.7 | 10 |
  | 500 px | 0.14 | −0.6 | 3.1 | 4.1 |

  Most of the mean error comes from the first steps, which expect no rotation. From 320 px the
  prior has no weight.
- **The smoother** brings the increment RMS below 0.6 of the raw one at 0.2 px of noise,
  fills a three-step gap to 0.02 mm and gates a consistent 0.5 mm spike.
- **The smoother's gate** rejects one step that is 3 mm wrong at any place in a sequence of
  30, first and last included, and two that disagree. When the speed changes at once
  by up to 4 mm per step, it rejects no good step, and the smoothed positions stay within
  0.05 mm of the unsmoothed ones.

### Scale against an external length

Three cameras 400 mm from the plane, tilted by up to 8°, 0.05 px of noise, 100 steps of 0.4 mm. With
the plane where the calibration has it, and 4 mm (1%) nearer:

| Plane | `scale_ratio` | σ | Median residual between views |
|---|---:|---:|---:|
| As calibrated | 1.0006 | 0.0007 | 2.1 µm |
| 4 mm nearer | 1.0106 | 0.0007 | 2.1 µm |

A false accusation of a calibration that is right is the worst result here. On each of these
paths the plane is right, with the default configuration and three affine views. Lengths are in standard deviations of
one step along one axis (1.4 µm). The seeds are 10,001 to 10,500; the rule was written on seeds 1 to 100. No
path had a ratio more than 3 σ from 1 in any seed. The last column is how often a plane height that
is wrong by 1% is more than 3 σ off.

| Path | Mean ratio | Mean σ | No ratio | 1% found |
|---|---:|---:|---:|---:|
| Straight, 100 steps of 100 | 1.000 | 0.0015 | 0 | 100% |
| Straight, 400 steps of 30 | 1.000 | 0.0026 | 0 | 88% |
| Straight, 400 steps of 20 | 1.000 | 0.0039 | 0 | 23% |
| Straight, 400 steps of 5 | 1.000 | 0.019 | 0 | 0 |
| Straight, 400 steps of 2 | 1.055 | 0.086 | 97% | 0 |
| 400 steps of 5 with a jitter of 1 | 0.962 | 0.038 | 0 | 0 |
| Jitter of 10 or 40 in place | | | 100% | 0 |
| Zigzag, 30 forward and 30 across | 0.847 | 0.110 | 0 | 0 |
| 4 steps of 100, then 5 of 9 back | 0.899 | 0.059 | 0 | 0 |
| 20 steps of 100, then 150 of 2 across | 0.872 | 0.085 | 0 | 0 |
| To and fro over 300, steps of 30 | 0.869 | 0.095 | 0 | 0 |
| To and fro over 200, steps of 10 | | | 100% | 0 |
| To and fro over 1030, steps of 100 | 0.941 | 0.035 | 0 | 0 |
| Circle of 1 mm, steps of 2 | 0.801 | 0.199 | 0.4% | 0 |
| Circle of 5 mm, steps of 100 | 1.000 | 0.0006 | 0 | 100% |
| Closed square of 2000, steps of 50 | 0.999 | 0.0028 | 0 | 78% |
| Closed square of 2050, steps of 100 | 0.993 | 0.0052 | 0 | 0 |
| 0.4 mm at every 20th step, at rest between | 1.000 | 0.051 | 0 | 0 |

In the to-and-fro of 1030 and the square of 2050 the part turns between two frames. A straight
stretch with long steps finds a small error, and other motion says that it cannot.

Lost frames widen σ. Scans of 300 steps of 3 mm, seeds 30,001 to 30,500, with 1%, 5% or 20% of the steps
lost at random or in one run in the middle. No scan had a ratio more than 3 σ from 1 in any seed:

| Scan | σ at 1% lost | σ at 5% | 20% |
|---|---:|---:|---|
| Bridged at random, straight | 0.006 | 0.029 | no ratio |
| Bridged at random, turning by 10 mrad per step | 0.006 | 0.030 | no ratio |
| Bridged at random, 20 steps on and 20 at rest | 0.013 | 0.056 | no ratio |
| Bridged in one run, the speed changing by ±30% | 0.007 | no ratio | no ratio |
| Bridged in one run at the peak of a ramp of speed | 0.012 | no ratio | no ratio |
| One view in one run, turning by up to ±4 mrad, a point 40 mm off | 0.009 | 0.042 | no ratio |

Without the limit on the length of a run, a scan that creeps at 0.5 mm per step and loses a burst of 15
steps of 3 mm reads 20% short at a σ of 5%. A burst of up to three steps that is lost in full is still not seen.

Noise lengthens a path. On straight paths of 400 steps with shift covariances that are exact, over 200 seeds:

| Step | `path_length_ratio`, error | `scale_ratio`, error | Spread | Reported σ |
|---|---:|---:|---:|---:|
| 2 | +14.5% | +0.09% | 2.5% | 8.9% |
| 3 | +6.2% | +0.06% | 1.7% | 4.1% |
| 5 | +2.2% | +0.03% | 0.99% | 1.8% |
| 10 | +0.58% | +0.01% | 0.50% | 0.69% |
| 30 | +0.08% | 0.00% | 0.17% | 0.21% |
| 100 | +0.02% | 0.00% | 0.05% | 0.06% |

The σ is above the spread because it holds the length that the chords may miss, which on a straight
path is none, and because the residual scale is never below 1. It does not hold a bias of the
shifts, which made the path of the
[sequence benchmark](#synthetic-sequence-benchmark) 1.2% short. A focal length that is
1% too long gives 0.990. A plane tilted by 5° gives 0.996, and there the views disagree, by 3.5 µm.
`cargo test --release -p vision-metrology --all-features --test rig_scale -- --ignored --nocapture`
prints the last three tables, and more paths.

### The smoother's gate under motion

Three views at 1 px per mm, 0.04 px of noise, default settings, 80 steps and 40 seeds. The
error of the final position, median and the largest error anywhere on the path, in mm:

| Motion | Unsmoothed, median | Smoothed, median / largest |
|---|---:|---:|
| Start and stop at 2.5 mm per step | 0.3 | 0.3 / 0.8 |
| Speeding up by 0.6 mm per step | 0.8 | 1.1 / 2.4 |
| Speeding up by 1.5 mm per step | 1.8 | 2.5 / 5.5 |
| 3 mm per step, turning by 15° per step | 0.3 | 0.3 / 0.9 |
| Oscillation of ±3 mm per step over 16 steps | 0.3 | 0.3 / 1.1 |
| Stop and go: 0, 0, 3 mm per step | 0.5 | 0.3 / 0.7 |
| Stop and go: 0, 3 mm per step | 0.6 | 0.3 / 0.8 |
| Oscillation of ±3 mm per step over 5 steps | 0.6 | 0.3 / 1.0 |
| Stop and go: 3 mm at every 20th step | 0.3 | 11.9 / 12.3 |
| The same, `motion_noise` 1 mm | 0.3 | 0.3 / 0.6 |

With three single wrong steps of 1 to 5 mm in the sequence, the final position of a substrate
at rest is off by 0.3 mm (4.8 mm unsmoothed). Pairs that disagree give 0.3 mm (6.3 mm). Pairs
that agree, and three wrong steps in a row, pass as motion: the result is about the
unsmoothed one, 10 mm for the pairs.

Over nine stop-and-go motions the gate rejects nearly all the single wrong steps, but the
move at such a step is lost with it, about 3 mm. While the substrate speeds up beyond the
gate, about one single wrong step in four passes. With `motion_noise` 1 mm nearly all of them
pass, at rest too.

### Synthetic sequence benchmark

`tools/sequence_bench` presets `rig-bridged`, `rig-gross` and `rig-single-view`, seed 86, by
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
