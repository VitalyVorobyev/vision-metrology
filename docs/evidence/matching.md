# Shape matching on can ends

Matching and a full locate-and-measure chain on a private industrial dataset.
The headline numbers are in the [performance guide](../performance.md).

## Real data: shape matching

`examples/pose_audit` checks every recovered pose against corrmatch's masked ZNCC of the
pose-warped reference against the scene, an independent algorithm over different data.
The data is 1280×1024 beverage can ends: the model is built from the first frame of each
folder and the search is full 360°. The floor is the model's `min_contrast` in `Contrast::Raw`
units (see the [shape-matching guide](../shape-matching.md#getting-a-clean-model)): the lowest
multiple of 200 at which the median score reaches 0.97, except in the dark field, where the next
table shows why not.

| Folder | Floor | Found | Median score | Median ZNCC | Min ZNCC | Angle coverage |
|---|---:|---|---|---|---|---|
| dome illumination | 400 | 50 / 50 | 0.997 | 0.967 | 0.930 | 321° |
| bright field | 1000 | 50 / 50 | 0.986 | 0.913 | 0.851 | 322° |
| dark field | 600 | 50 / 50 | 0.921 | 0.971 | 0.904 | 321° |
| second product, dome | 400 | 48 / 48 | 0.998 | 0.953 | 0.927 | 336° |
| third product, bright field | 600 | 19 / 19 | 0.975 | 0.930 | 0.827 | 231° |
| production line, bright field | 400 | 39 / 39 | 0.973 | 0.943 | 0.834 | 46° |

Angle coverage is 360° minus the largest gap between recovered angles. A deliberately wrong
angle or a 25 px offset lowers the ZNCC by 0.3 or more, which `tests/corrmatch_bridge.rs`
pins.

**A high score is not a good pose.** In the dark field the floor decides the score, while the
median ZNCC stays between 0.967 and 0.973. The angle, whose spread is taken against the part's
rim, gets worse where the score is best:

| Floor | 0 | 350 | 600 | 800 | 1000 | 1200 |
|---|---:|---:|---:|---:|---:|---:|
| Median score | 0.781 | 0.812 | 0.921 | 0.943 | 0.999 | 0.999 |
| Angle σ | 2.1° | 2.0° | 2.0° | 2.2° | 3.7° | 8.9° |

A model built under dome illumination (floor 400) and searched against the *dark-field*
images of the same parts — fully inverted contrast — is found in all 50 frames
at median score 0.847 with `Polarity::IgnoreGlobal` and is not found at all
with `Polarity::Match`. The independent ZNCC of those poses is **negative**
(median −0.54): an anti-correlated intensity patch at a high-scoring gradient
pose is exactly what a correct pose under inverted illumination must look
like.

## Real data: how accurate the poses are

`examples/pose_truth` measures the pose error on the same 50 parts without taking a matcher as
the reference, for both refinements and for corrmatch's own rotation search. All values are rms
over the parts other than the taught one, with a 95% bootstrap interval over parts where it is
wider than 0.015.

**Known motion.** Each frame is turned and shifted by eight known motions, and the poses are
carried back. Their scatter is the part of the error that depends on where the part lies. An error
that turns with the part does not show.

| Light | `SingleFit` | `LeastSquares` | corrmatch |
|---|---|---|---|
| dome | 0.004 px, 0.002° | 0.003 px, 0.002° | 0.040 px, 0.040° |
| dark field | 0.023 px [0.014, 0.032], 0.029° [0.013, 0.043] | 0.043 px [0.008, 0.065], 0.097° [0.007, 0.164] | 0.050 px, 0.018° |

**The same part under another light.** The tab is not fixed to the panel: from part to part it is
turned by −2.6° to 0.6° against the first one. A separate fit measured each body by itself. The
tab's angle agrees between dome and bright field to 0.03° and the panel's between dark and bright
field to 0.10°, so both serve as a truth. The dome model holds the tab's outline alone, and the
dark-field model mostly the panel. A second group is 41 parts with defects, whose tabs are turned
by −1.0° to 6.5°:

| Angle error | `SingleFit` | `LeastSquares` | corrmatch |
|---|---|---|---|
| dome, against the tab | 0.03° [0.02, 0.04] | 0.03° [0.03, 0.04] | 0.60° [0.52, 0.67] |
| dark field, against the panel | 0.20° [0.17, 0.23] | 0.29° [0.14, 0.45] | 0.42° [0.37, 0.48] |
| second group, dome, against the tab | 0.05° [0.04, 0.06] | 0.07° [0.05, 0.08] | 0.44° [0.37, 0.51] |
| second group, dark field, against the panel | 0.69° [0.29, 1.04] | 0.61° [0.22, 0.96] | 0.52° [0.41, 0.62] |

- **The fitted pose follows the body that most model points lie on.** In the dark field it takes
  up a tenth of the tab's turn. corrmatch, which maximises a score over the whole region, takes up
  a third there and half under the dome, and is right for neither body.
- **Sometimes it follows the other body.** With tabs turned by 1.8° to 3.1°, 3 of the 90
  dark-field parts have a pose more than 1° from the panel: one with `LeastSquares` alone, two of
  the second group with both. Without them the error is 0.15° to 0.31°.
- **Two refinements that disagree show it.** They were more than 0.5° apart on two of these three
  parts, and at most 0.34° on all others. A low score is the weaker sign: with `SingleFit`, 15 of
  the 90 were over 0.05 below their group's median, these three among them. Both limits were set
  on these parts, not on independent ones.

`pose_audit xcheck` compares the two matchers directly. Over the first 20 frames, |Δpos| p95 is
0.55 px and |Δangle| p95 0.91° under the dome (floor 400), and 0.67 px and 0.56° in the dark field
(floor 600). Most of the angle is the tab's turn and not an error of either search.

The parts shift by 0.5 to 0.8 px between the exposures, so the lights compare angles only. The
absolute position of a pose on real frames is not measured.

## Real data: the can-end chain

`examples/inspect_canend` locates the tab, takes its pose as the fixture, measures the rim
with 96 radial calipers in the tab's frame, and fits a circle with a Tukey (2 px) loss.
Tolerance is 2 px on `max_dev`.

| Folder | Frames measured | Mean radius | σ | Per-frame rms |
|---|---|---|---|---|
| dome illumination (floor 400) | 50 / 50 | 365.238 px | 0.283 px | 0.20–0.58 px |
| dark field (floor 350) | 50 / 50 | 365.695 px | 0.306 px | 0.20–0.67 px |

The robust fit keeps all 96 calipers in every dome frame, and at least 93 in the dark field. σ is an upper bound on
repeatability, because it is measured over different physical cans, so part-to-part
variation of the rim is inside it.

The can-end dataset is not distributed with this repository.
