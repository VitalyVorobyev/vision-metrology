# Masked registration

What the translation and similarity estimators accept, reject and get wrong.
The headline numbers are in the [performance guide](../performance.md).

## Real data: masked translation

Evaluated on all adjacent pairs of six private 320×97 camera-strip sequences:
development sequences A–D, which select settings, and held-out sequences E and F, which use
the identical frozen configuration. Each frame belongs to one camera group, and a group
change is a handover, counted as an explicit failure. Caller masks exclude stationary
foreground, unlit regions, the tracked ribbon's support and registered blank-difference
support; foreground is dilated by 3 px. Caller preprocessing uses masked normalized DoG at
sigma 1/4 px; registration uses the native estimator defaults. Source images and
annotations are not distributed.

| Split / run | Accepted / pairs | Coverage (at a 0.06 px floor) | Closure median / p95 px (p95 at 0.06 px) | Python estimate median (ms) |
|---|---|---|---|---|
| development A | 265 / 484 | 54.8% (30.8%) | 0.0102 / 0.0386 (0.0316) | 3.24 |
| development B | 205 / 546 | 37.5% (19.4%) | 0.0243 / 0.2667 (0.2740) | 2.88 |
| development C | 63 / 139 | 45.3% (16.5%) | 0.0230 / 0.0321 (0.0241) | 2.99 |
| development D | 20 / 259 | 7.7% (2.7%) | 0.0147 / 0.1296 (0.0334) | 1.87 |
| held out E | 54 / 197 | 27.4% (5.1%) | 0.0157 / 0.0318 (0.0941) | 3.68 |
| held out F | 15 / 237 | 6.3% (4.2%) | 0.0782 / 0.1458 (0.1499) | 1.35 |

The regional check is the covariance-normalized `RegionCheck` with its default
`bias_floor_px` of 0.1 px, a chosen tolerance; "at 0.06 px" is the calibrated minimum
floor (registration calibration, below). E and F ran once at each
floor, with the settings frozen. Coverage counts every pair, including camera handovers. Closure statistics include only
pairs accepted in both directions. Python estimate times include image/mask conversion
but exclude I/O, mask preparation and filtering; those preparation costs are separately
reported by the evaluator. Their p95 can exceed the 5 ms online budget.

The failure counts (model mismatch / ambiguity / refinement budget / camera handover)
are 158/60/1/0, 326/5/9/1, 74/2/0/0, 236/3/0/0, 141/0/0/2 and 128/93/0/1 in table
order.
Low coverage is a material limitation: translation alone does not cover these runs. Most
regional disagreement here is a real departure from translation, not noise (below). Even accepted estimates have
nonzero closure, and local covariance does not account for accumulated drift. Similarity
registration and anchored sequence consistency need separate validation.

Median distances to another estimator's saved raw motion estimates are 0.024, 0.074,
0.047, 0.065, 0.020 and 0.153 px. Those saved estimates are generated comparisons,
not independent motion ground truth. Blank differences give foreground support;
precise ribbon boundaries still come from original ribbon images.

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
covariance-normalized χ² (`RegionCheck { max_chi2, bias_floor_px }`; translation 13.8 and
0.1 px, similarity 18.5 and 0.06 px; [registration.md](../registration.md)). False rejects
are `ModelMismatch` results of motions the model represents exactly. 0.06 px is the
calibrated minimum floor for both estimators; translation's default 0.1 px is a
tolerance above it, chosen after the private results. The HPatches test split was run
once more at that tolerance.

### Synthetic false rejects

`tools/registration_eval/false_reject.py`: 320×97, a fresh band-limited texture per trial
(cosines with frequencies drawn from the masked DoG band's power, pixel-area
integrated), a 21-row band excluded from both masks, a translation within ±3 px or, for
similarity, also ±2 mrad and ±0.1% scale, Gaussian read noise and 8-bit quantization,
then the evaluators' masked DoG (σ 1/4 px). The stated noise is texture 4 DN under 4 DN
of read noise: it reproduces the development sequences' median formal translation σ
(about 0.007 px against 0.005–0.017 px). 1000 trials per cell (seed 2; the
defaults were chosen on seed 1).

| Texture / noise / preprocessing | Translation (at 0.06 px) | Similarity |
|---|---|---|
| 4 DN / 2 DN / DoG | 0.0% (0.0%) | 0.0% |
| **4 DN / 4 DN / DoG (stated)** | **0.0% (0.1%)** | **0.0%** |
| 4 DN / 8 DN / DoG | 4.5% (17.4%) | 8.5% |
| 12 DN / 1 DN / none | 0.0% (0.0%) | 0.0% |
| 12 DN / 4 DN / none | 0.2% (0.7%) | 0.4% |

The local covariance assumes independent residuals; after a band-pass they are
correlated, so at heavier noise the covariance is optimistic and false rejects grow. Rejection of the negative controls at the stated noise, 200 trials:

| Departure | Rejected |
|---|---|
| rotation 0.001 / 0.002 / 0.003 / 0.005 / 0.01 rad, translation | 0.5% / 36% / 100% / 100% / 100% (at 0.06 px 20% / 100% / 100% / 100% / 100%) |
| anisotropic scale ±0.1 / 0.2 / 0.3 / 0.5 / 1%, similarity | 0% / 0.5% / 8.5% / 98.5% / 100% |

### Real texture: HPatches

`tools/registration_eval/hpatches.py` on HPatches (MIT; `tools/datasets/registry.json`),
split by sequence (`tools/datasets/splits/hpatches.json`): 35 development sequences
(17 `i_`, 18 `v_`) tuned the similarity floor; the 81 test sequences
(40 `i_`, 41 `v_`) ran once with the settings frozen. Crops of 320×97 on a 194×388 px
grid of image 1, against images 2–6; masked DoG σ 1/4 px. Rates are of the pairs that
reached the regional check. Test split; translation at 0.06 px in brackets:

| Pairs | Model | `i_` | `v_` |
|---|---|---|---|
| self, known motion: false rejects | translation | 0.45% [0.86%] | 0.19% [0.38%] |
| self, known motion: false rejects | similarity | 0.55% | 0.92% |
| self, + 2 DN noise: false rejects | translation | 2.8% [6.3%] | 0.46% [1.4%] |
| self, + 2 DN noise: false rejects | similarity | 5.8% | 2.0% |
| self, + 0.01 rad rotation: rejected | translation | 99.4% [99.7%] | 100% [100%] |
| self, + 0.5% anisotropic scale: rejected | similarity | 83.8% | 79.0% |
| rectified through H, + 0.01 rad rotation: rejected | translation | 97.7% [98.3%] | 98.8% [98.9%] |
| rectified through H, + 0.5% anisotropic scale: rejected | similarity | 82.7% | 92.3% |
| rectified through H, known motion: rejected | translation | 44.8% [64.1%] | 82.0% [92.0%] |
| rectified through H, known motion: rejected | similarity | 49.8% | 70.9% |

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
than a fixed 0.5 px limit would: translation coverage at 0.06 px is 30.8%, 19.4%, 16.5% and 2.7% (E
5.1%, F 4.2%). The default 0.1 px tolerates more of that model error (table above). That
is a tolerance choice, not a calibration.

### Convergence

Two inputs are hard for the refinement: a masked DoG of 10% speckle masks with shifts
within 0.01 px of an integer, where taps enter and leave validity, and a sparse texture on
an exactly flat background, where a near-zero robust scale makes the solve creep. The
frozen observation set handles the first and the 30-iteration budget the second. With the
regional check off, translation's refinement fails on 1, 9, 0 and 0 pairs of A–D.

## Local masked similarity and anchored sequence experiments

Known-transform accuracy and the private-sequence results are in
[`tools/registration_eval/README.md`](../../tools/registration_eval/README.md#results). The
similarity estimator stays behind `corr-experimental` until the evidence supports promotion.
