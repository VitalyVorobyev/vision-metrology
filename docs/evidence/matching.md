# Shape matching on can ends

Matching and a full locate-and-measure chain on a private industrial dataset.
The headline numbers are in the [performance guide](../performance.md).

## Real data: shape matching

`examples/pose_audit` checks every recovered pose against corrmatch's masked ZNCC of the
pose-warped reference against the scene, an independent algorithm over different data.
The data is 1280×1024 beverage can ends: the model is built from the first frame of each
folder, the search is full 360°, and the model's `min_contrast` is tuned per folder (see the
[shape-matching guide](../shape-matching.md#getting-a-clean-model)). A score is comparable only at
the same floor, in `Contrast::Raw` units. Where it says "–" the floor was not recorded.

| Folder | Floor | Found | Median score | Median ZNCC | Min ZNCC | Angle coverage | Median time |
|---|---:|---|---|---|---|---|---|
| dome illumination | 400 | 50 / 50 | 0.997 | 0.963 | 0.925 | 321° | 5.6 ms |
| bright field | – | 50 / 50 | 0.997 | 0.915 | 0.850 | 322° | 6.6 ms |
| dark field | 600 | 50 / 50 | 0.921 | 0.969 | 0.899 | 321° | – |
| second product, dome | – | 48 / 48 | 0.997 | 0.939 | 0.907 | 336° | 26.0 ms |
| third product, bright field | – | 19 / 19 | 0.998 | 0.929 | 0.821 | 231° | 11.2 ms |
| production line, bright field | – | 39 / 39 | 0.978 | 0.921 | 0.823 | 46° | 9.5 ms |

The floor decides the score of the dark-field folder, and a high score is not a good pose. The
last column is the spread of the angle against the part's rim:

| Floor | Median score | Median ZNCC | Angle σ |
|---:|---:|---:|---:|
| 0 | 0.781 | 0.965 | 2.1° |
| 350 | 0.812 | 0.967 | 2.0° |
| 600 | 0.921 | 0.969 | 2.0° |
| 800 | 0.943 | 0.967 | 2.2° |
| 1000 | 0.999 | 0.967 | 3.7° |
| 1200 | 0.999 | 0.964 | 8.9° |

At a floor of 350 the score was 0.833 in 0.4.2 and 0.822 in 0.4.4. Since then the pose lies on the
edges of the scene and no longer on the maximum of the score, which is flat over several pixels
there and highest beside them.

Angle coverage is 360° minus the largest gap between recovered angles. A deliberately wrong
angle or a 25 px offset lowers the ZNCC by 0.3 or more, which `tests/corrmatch_bridge.rs`
pins.

A model built under dome illumination and searched against the *dark-field*
images of the same parts — fully inverted contrast — is found in all 50 frames
at median score 0.936 with `Polarity::IgnoreGlobal` and is not found at all
with `Polarity::Match`. The independent ZNCC of those poses is **negative**
(median −0.52): an anti-correlated intensity patch at a high-scoring gradient
pose is exactly what a correct pose under inverted illumination must look
like.

`pose_audit xcheck` runs corrmatch's own rotation-enabled search next to `ShapeMatcher` and
compares the two poses. Over 20 frames per folder, the disagreement is |Δpos| p95 0.72 px and
|Δangle| p95 0.87° under dome illumination (floor 400), and 0.74 px and 0.76° in the dark field
(floor 600). These figures add up both matchers' errors, including corrmatch's rotation-grid
quantization.

## Real data: how often a search loses the part

A part is lost when a pose with a score of at least 0.7 exists and the search, at the default
`min_score` of 0.5, returns nothing or a pose that scores at least 0.05 less at another place. The
poses that exist come from searches with other floors, other ranges and one pyramid level less.
The data is 23 folders of can ends with 893 frames, models taught at 8 floors from 0 to 1200, and
full turns that begin at two to four different angles: 15 816 searches. Every second frame served to
find the causes, and the others to confirm them.

| | Lost before | Lost now |
|---|---:|---:|
| all searches | 0.59% | 0.51% |
| the turn begins one coarse angle step after the part, 1391 searches | 7.7% | 0.7% |
| coarsest level of 24 points or more, 12 568 searches | 0.21% | 0.10% |
| coarsest level of fewer points, 3248 searches | 2.1% | 2.1% |

- **The beginning of the turn.** A part shortly before it can win its best coarse pose on the first
  angle of the grid, and the finer levels could then not step back across the beginning. They can
  now.
- **Few points on the coarsest level.** Eight or ten points score above 0.95 over a ridge several
  angle steps long and at many wrong places. The ridge can peak where the finer levels no longer
  reach the part. The score at the part itself is 0.95 to 1.00 there, so neither
  `coarse_score_factor` nor `greediness` nor `max_candidates` helps.

On 797 synthetic scenes with weak contrast, clutter, a hidden corner, shading and parallel bars,
one part was lost. On a part of fine lines, whose coarsest level has 10 points, it was 18 of 120.

## Real data: the can-end chain

`examples/inspect_canend` locates the tab, takes its pose as the fixture, measures the rim
with 96 radial calipers in the tab's frame, and fits a circle with a Tukey (2 px) loss.
Tolerance is 2 px on `max_dev`.

| Folder | Frames measured | Mean radius | σ | Per-frame rms |
|---|---|---|---|---|
| dome illumination | 50 / 50 | 365.238 px | 0.283 px | 0.20–0.58 px |
| dark field | 50 / 50 | 365.695 px | 0.306 px | 0.20–0.67 px |

The robust fit keeps all 96 calipers in every dome frame, and at least 93 in the dark field. σ is an upper bound on
repeatability, because it is measured over different physical cans, so part-to-part
variation of the rim is inside it.

The can-end dataset is not distributed with this repository.
