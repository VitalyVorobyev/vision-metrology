# Masked registration

What `TranslationEstimator` accepts, rejects and gets wrong.
The headline numbers are in the [performance guide](../performance.md).

## Bias over the subpixel phase

Gaussian-blurred white noise with a contrast of 25 grey levels, 96×96 px, `u8`, rounded, moved by a known
shift. The numbers are the largest mean error along an axis, in px, over 48 draws of the noise, 4 textures and 32 phases:
0, 0.01, 0.05, 0.1, ¼, 0.4, ½ and ¾ along x with 0, 0.05, ¼ and ½ along y. The fit is the
library's, with gain, offset and robust weights. It differs in two ways: which image gives the slopes in
its equations, and how the current image is read between its pixels.

| Slopes of | Read with | No noise, blur σ 1 / 1.5 / 3 px | Noise of 3 grey levels |
|---|---|---|---|
| current image | 2 points, bilinear | 0.014 / 0.007 / 0.003 | 0.031 / 0.058 / 0.152 |
| current image | 4 points, Lagrange | 0.006 / 0.002 / 0.000 | 0.020 / 0.037 / 0.128 |
| previous image | 2 points, bilinear | 0.027 / 0.013 / 0.005 | 0.027 / 0.013 / 0.005 |
| **previous image** | **4 points, Lagrange** | **0.009 / 0.003 / 0.000** | **0.010 / 0.004 / 0.004** |

- **The first row is the estimator of 0.5.0, the last is the library.** Each change repairs one error: the slopes the
  one from noise, the four points the one from interpolation.
- With noise, the slopes of the current image are worst within 0.05 px of a whole pixel. The library is worst near a
  quarter of a pixel, where interpolation is.
- **The gain does not come from the border.** With the outer pixels masked, the first row has 0.031 / 0.058 / 0.153.
- **The stated standard deviation is that of the scatter:** 0.95 to 0.98 times at a noise of 3.

**Where the image does not fix the shift, the covariance says so.** On 40 000 small random images, a quarter of them
with stripes only, the estimator of 0.5.0 accepted 2761 shifts that were more than 0.5 px off with a stated deviation under
0.15 px. The noise of the current image looked like texture to its own slopes. Now there are 8.
Such shifts are still `Accepted`, with a large covariance.

## Many dead pixels

Drawn textures of contrast 25 grey levels with a noise of 3, blur of σ 1.5 px, shifts within ±3 px, 100 pairs per
number. The dead pixels are scattered at random and masked, at the same places in both images or at other places in each: the two
numbers of a cell. Errors are distances in px, of the accepted pairs.

| Dead | Size, px | 0.5.0: accepted % | Now | `min_support` 100 | Filled, no mask |
|---:|---:|---|---|---|---|
| 10% | 96 | 100 / 81 | 100 / 81 | – | 100 / 100 |
| 15% | 96 | 100 / 100 | 89 / 89 | 100 / 100 | 100 / 100 |
| 20% | 96 | 100 / 100 | 13 / 0 | 100 / 100 | 100 / 100 |
| 20% | 128 | 100 / 100 | 47 / 0 | 100 / 100 | 100 / 100 |
| 20% | 160 | 100 / 100 | 91 / 83 | 100 / 100 | 100 / 100 |
| 30% | 96 | 3 / 0 | 0 / 0 | 10 / 0 | 100 / 100 |
| 30% | 160 | 100 / 100 | 2 / 0 | 29 / 0 | 100 / 100 |

| At 20% | Median error | 95% | Error over stated deviation (rms) |
|---|---|---|---|
| 0.5.0 | 0.026 to 0.033 | 0.058 to 0.070 | 2.3 to 4.0 |
| `min_support` 100 | 0.016 to 0.037 | 0.041 to 0.079 | 1.1 to 1.2 |
| Filled | 0.005 to 0.008 | 0.008 to 0.017 | 1.3 to 1.7 |

- **The loss is new.** A pixel now needs a valid 3×3 block in the previous image for its slope, and at 20% only 13% have one. The
  status is `InsufficientSupport`, not a wrong shift.
- **Filling is better than masking, already at 5%.** Each dead pixel gets the mean of the valid pixels in its 3×3 block, in both images. At σ 1
  and 3 px and 128 px the median error is 0.007 to 0.010 px at 5 to 30%, and 0.011 to 0.049 px with the mask at 5 to 20%. On fine
  texture the errors of filled images are up to 2.4 times the stated deviation. Not tested on photographs.
- **`min_support` below 100 changes nothing at 20%.** At 30%, 25 accepts 1 to 96% with errors of up to 0.23 px. A low value
  also admits coarser levels to the search: at 15% and 160 px up to 16% were then refused as `LowScore`.

## Real data: masked translation

Evaluated on all adjacent pairs of six private 320×97 camera-strip sequences:
development sequences A–D, and held-out sequences E and F. Each frame belongs to one camera group, and a group
change is a handover, counted as an explicit failure. Caller masks exclude stationary
foreground, unlit regions, the tracked ribbon's support and registered blank-difference
support; foreground is dilated by 3 px. Caller preprocessing uses masked normalized DoG at
sigma 1/4 px; registration uses the native estimator defaults. Source images and
annotations are not distributed.

| Development run | Accepted / pairs, 0.5.0 → now | Closure median, px | Closure p95, px |
|---|---|---|---|
| A | 265 → 263 / 484 | 0.010 → 0.008 | 0.035 → 0.048 |
| B | 205 → 175 / 546 | 0.024 → 0.057 | 0.281 → 0.110 |
| C | 63 → 13 / 139 | 0.023 → 0.041 | 0.032 → 0.052 |
| D | 20 → 19 / 259 | 0.015 → 0.023 | 0.130 → 0.046 |
| all | 553 → 470 / 1428 | 0.015 → 0.018 | 0.193 → 0.099 |

**Fewer pairs are accepted, and the worst ones close better.** 137 pairs are lost and 54 gained. All the lost ones are now
`ModelMismatch`. On C, which loses 50 of its 63, one quadrant really moves differently, by 0.58 px in an independent fit that treats both images alike.
The old pull towards half pixels hid it. The median closure is no better. Closure is a check of consistency: an error that both directions share does not show in it.

**Acceptance depends on the order of the two images**, because the slopes come from the first. With the images exchanged,
593 of the 1428 pairs are accepted, and were 528:

| Accepted, 0.5.0 → now | A | B | C | D | all |
|---|---|---|---|---|---|
| in the order of the frames | 265 → 263 | 205 → 175 | 63 → 13 | 20 → 19 | 553 → 470 |
| exchanged | 266 → 280 | 216 → 216 | 25 → 75 | 21 → 22 | 528 → 593 |
| both | 251 → 248 | 167 → 151 | 25 → 13 | 16 → 15 | 459 → 427 |

A caller for whom a wrong acceptance is costly can require both orders.

| Held-out run, estimator of 0.5.0 | Accepted / pairs | Closure median / p95, px |
|---|---|---|
| E | 54 / 197 (27.4%) | 0.0157 / 0.0318 |
| F | 15 / 237 (6.3%) | 0.0782 / 0.1458 |

E and F ran once, with settings frozen, and are not repeated for the new fit. On them, expect fewer
accepted pairs, as on A–D. Coverage counts every pair, including camera handovers. Closure statistics include only
pairs accepted in both directions.

The failure counts of A–D (model mismatch / ambiguity / refinement / low texture / camera handover)
are 161/60/0/0/0, 354/5/10/1/1, 124/2/0/0/0 and 237/3/0/0/0.
Low coverage is a material limitation: translation alone does not cover these runs. Most
regional disagreement here is a real departure from translation, not noise (below). Even accepted estimates have
nonzero closure, and local covariance does not account for accumulated drift.

**A local similarity did not help.** With scale and rotation added to the same fit, 95% of the accepted pairs of A–D closed
within 0.27 px, against 0.10 px for translation (medians 0.077 and 0.018 px), at the same coverage. That is the largest
distance at a corner of the strip. At its centre it is 0.11 px in 95% and 0.027 px in the median, still no better than translation. The
library therefore has no such estimator. The comparison ran on an earlier state of the new fit, without its step for
sharp edges, where translation accepted 483 of the pairs and not 470. A second check on the 289 pairs that both accept gave
0.276 against 0.095 px at the corners.

In the local propagation demonstration, run with a fixed 0.5 px regional limit, a saved
generated ribbon at frame 150 of sequence A is transported independently in both
directions. It produces 67 backward and 55 forward accepted measurements before explicit
motion-model rejection. Transported independent
walls, centerline and sections remain separate from caliper observations and the tracker's
regularized curve. Unsupported sections have typed rejection results; observations
never feed back into the immutable seed or registration. Overlays show transported walls
and local wall measurements. No image or annotation artifacts are committed.

## Registration calibration: the regional check

The regional check compares independently refined quadrants by a
covariance-normalized χ² (`RegionCheck { max_chi2, bias_floor_px }`; 13.8 and
0.1 px; [registration.md](../registration.md)). False rejects
are `ModelMismatch` results of motions the model represents exactly. 0.06 px is the
calibrated minimum floor, found with the estimator of 0.5.0. The default of 0.1 px is a
tolerance above it, chosen after the private results.

### Synthetic false rejects

`tools/registration_eval/false_reject.py`: 320×97, a fresh band-limited texture per trial
(cosines with frequencies drawn from the masked DoG band's power, pixel-area
integrated), a 21-row band excluded from both masks, a translation within
±3 px, Gaussian read noise and 8-bit quantization,
then the evaluators' masked DoG (σ 1/4 px). The stated noise is texture 4 DN under 4 DN
of read noise: it reproduces the development sequences' median formal translation σ
(about 0.007 px against 0.005–0.017 px). 1000 trials per cell (seed 2; the
defaults were chosen on seed 1).

| Texture / noise / preprocessing | 0.5.0 | Now |
|---|---|---|
| 4 DN / 2 DN / DoG | 0.0% | 0.0% |
| **4 DN / 4 DN / DoG (stated)** | **0.0%** | **0.0%** |
| 4 DN / 8 DN / DoG | 4.5% | 0.1% |
| 12 DN / 1 DN / none | 0.0% | 0.0% |
| 12 DN / 4 DN / none | 0.2% | 0.0% |

The local covariance assumes independent residuals; after a band-pass they are
correlated, so at heavier noise the covariance is optimistic. Rejection of a rotation at the stated noise, 200 trials:

| Rotation, rad | 0.001 | 0.002 | 0.003 | 0.005 | 0.01 |
|---|---|---|---|---|---|
| Rejected, 0.5.0 | 0.5% | 36% | 100% | 100% | 100% |
| Rejected, now | 0% | 46% | 100% | 100% | 100% |

### Real texture: HPatches

`tools/registration_eval/hpatches.py` on HPatches (MIT; `tools/datasets/registry.json`),
split by sequence (`tools/datasets/splits/hpatches.json`): 35 development sequences
(17 `i_`, 18 `v_`) and 81 test sequences
(40 `i_`, 41 `v_`). Crops of 320×97 on a 194×388 px
grid of image 1, against images 2–6; masked DoG σ 1/4 px. Rates are of the pairs that
reached the regional check.

| Development pairs, 0.5.0 → now | `i_` | `v_` |
|---|---|---|
| self, known motion: false rejects | 0.1 → 0.1% | 0.2 → 0.0% |
| the same: error of the accepted, median / p95 | 0.006 → 0.002 / 0.021 → 0.006 px | 0.007 → 0.002 / 0.023 → 0.007 px |
| self, + 2 DN noise: false rejects | 1.0 → 0.2% | 0.8 → 0.5% |
| rectified through H, known motion: rejected | 45 → 41% | 85 → 87% |
| the same: error of the accepted, median | 0.33 → 0.33 px | 0.29 → 0.29 px |

Self pairs resample image 1 by the known map: real texture, exact
model. Rectified pairs resample image k through the ground-truth homography:
real illumination (`i_`) or viewpoint (`v_`) change, but the homography's own error at
crop scale is in the truth. With the check off, accepted rectified translations of the test split were
0.43 (`i_`) and 0.70 px (`v_`) from it at the median, so those rejections are mostly
real disagreement rather than false rejects.

The test split ran with the estimator of 0.5.0, and is not repeated: false rejects of 0.45% (`i_`) and 0.19% (`v_`) of the
self pairs, 2.8% and 0.46% with 2 DN of noise, and 99.4% and 100% rejected with a rotation of 0.01 rad.

### Private sequences: what the regional disagreement is

With the check disabled (`--region-check off`) on development sequences A–D, the regional disagreement has
median 0.35, 0.59, 0.59 and 1.58 px, which is far more than noise explains. Its rank correlation with
forward/backward closure is weak (0.27, 0.35, −0.17, 0.35): closure is a consistency
check, insensitive to a model error both directions share.

With the estimator of 0.5.0 the medians were 0.32, 0.38, 0.47 and 0.95 px. There, refitting the
quadrant shifts with a rotation and a scale left 0.09 and 0.15 px on A and B, and 0.61 px on D.

### Convergence

Two inputs are hard for the refinement: a masked DoG of 10% speckle masks with shifts
within 0.01 px of an integer, where taps enter and leave validity, and a sparse texture on
an exactly flat background, where a near-zero robust scale makes the solve creep. The
frozen observation set, with two points beside masks, handles the first and the 30-iteration budget the second. With the
regional check off, the refinement fails on 0, 10, 0 and 0 pairs of A–D.
