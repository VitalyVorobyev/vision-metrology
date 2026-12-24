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

`examples/pose_truth` measures the pose error on the same 50 parts, and on 42 more with defects,
without a matcher as the reference. It teaches on every fifth part in turn, 10 and 9 parts, and finds
the others. Tables give the median over taught parts of their rms error, and its range in brackets.

**Known motion.** Each frame is turned and shifted by eight known motions and the poses are carried
back. Their scatter is the error that depends on where the part lies; one that turns with the part
does not show. Over both groups, less up to two wrong places in 859 pairs:

| Light | `SingleFit` | `LeastSquares` | corrmatch |
|---|---|---|---|
| dome | 0.005 px, 0.003° (0.002–0.24) | 0.005 px, 0.002° (0.002–0.24) | 0.05 px, 0.06° (0.02–0.18) |
| dark field | 0.08 px, 0.19° (0.02–0.66) | 0.11 px, 0.30° (0.006–0.69) | 0.05 px, 0.04° (0.01–0.19) |
| **the same, tab masked out** | 0.005 px, 0.001° (0.001–0.005) | 0.004 px, 0.001° (0.001–0.004) | |

**The same part under another light.** The tab is not fixed to the panel: from part to part it is
turned by up to 3.2°, and by up to 7.6° in the second group. A separate fit measured each body by
itself under the bright field, which serves as the truth: the tab's angle agrees with the dome to
0.04°, the panel's with the dark field to 0.08° and 0.12°. A share is that of poses over 1° off, with
its 95% bootstrap interval over taught and found parts:

| Angle error | `SingleFit` | `LeastSquares` | corrmatch |
|---|---|---|---|
| dome, against the tab | 0.04° (0.03–0.07), none | 0.05° (0.03–0.08), none | 0.47° (0.35–0.64), 2% [0, 4] |
| dark field, against the panel | 0.49° (0.12–0.99), 9% [3, 16] | 0.64° (0.10–1.09), 16% [8, 24] | 0.36° (0.31–0.68), 1% [0, 4] |
| **the same, tab masked out** | 0.08° (0.06–0.14), none | 0.08° (0.06–0.14), none | |
| second group, dome, against the tab | 0.05° (0.03–0.08), none | 0.05° (0.04–0.10), none | 0.40° (0.32–0.55), 1% [0, 4] |
| second group, dark field, against the panel | 0.92° (0.55–5.98), 18% [4, 40] | 0.97° (0.46–6.07), 21% [5, 43] | 0.52° (0.32–3.64), 14% [0, 36] |
| **the same, tab masked out** | 0.12° (0.08–0.37), none | 0.12° (0.08–0.36), none | |

- **Masking the tab out removes the errors**: none of 856 pairs of a taught and a found part is over
  1° off, and with the tab taught alone 1 of 852. Only a mask 12 px wider than the tab was tried.
- **Without a mask a pose lies on either body.** Where the two are turned by over 1° against each
  other, 176 of 358 `LeastSquares` poses are on the panel, 151 on the tab and 31 on neither;
  corrmatch, which maximises a score over the whole region, is on neither in 316.
- **The body that holds the rotation wins.** In thirds of the 19 taught parts by the panel's share of
  the model's squared lever arms about the region's centre (0.27–0.50, 0.52–0.57, 0.58–0.63), one of
  the refinements is over 1° off in 37%, 15% and 6% of the pairs, 157 of 855 in all. The rank
  correlation is −0.86, that of its share of points −0.58, and that of its contrast −0.11.
- **Few signs show it**: of these 157 pairs, a gap of over 0.5° between the refinements marks 44, and
  a score over 0.05 below its median 22.

The parts shift by up to 1.2 px (rms) between the exposures, so the lights compare angles only. The
absolute position of a pose on real frames is not measured. `pose_audit xcheck` compares the two
matchers directly: over the first 20 frames, |Δpos| p95 is 0.55 px and |Δangle| p95 0.91° under the
dome (floor 400), and 0.67 px and 0.56° in the dark field (floor 600).

## Real data: how often a search loses the part

A part is lost when a pose with a score of at least 0.7 exists and the search, at the default
`min_score` of 0.5, returns nothing or a pose that scores at least 0.05 less at another place. The
poses that exist come from searches with other floors, other ranges and one pyramid level less.
The data is 23 folders of can ends with 893 frames, models taught at 8 floors from 0 to 1200, and
full turns that begin at two to four different angles: 15 816 searches. Every second frame served to
find the causes, and the others to confirm them. The table is without the second descent
[below](#few-points-on-the-coarsest-level).

| | Lost when the turn is cut at its beginning | Lost when it is closed, as now |
|---|---:|---:|
| all searches | 0.59% | 0.51% |
| the turn begins one coarse angle step after the part, 1391 further searches | 7.7% | 0.7% |
| coarsest level of 24 points or more, 12 568 searches | 0.21% | 0.10% |

- **The beginning of the turn.** A part shortly before it can win its best coarse pose on the first
  angle of the grid, and the finer levels could then not step back across the beginning. They can
  now.
- **Few points on the coarsest level.** Eight or ten points score above 0.95 over a ridge several
  angle steps long and at many wrong places. The ridge can peak where the finer levels no longer
  reach the part. A search that finds nothing from the peaks now descends a second time, from the
  best positions of the single angles.

On 797 synthetic scenes with weak contrast, clutter, a hidden corner, shading and parallel bars,
one part was lost.

### Few points on the coarsest level

Models with fewer than 24 points there, without and with the second descent:

| | Searches | Lost without | Lost with |
|---|---:|---:|---:|
| 77 parts, a model of one rigid body with 11 points | 77 | 8 | 1 |
| 91 parts, 6 such models of one body, turns that begin at four angles | 1092 | 31 | 3 |
| the confirmation frames, every second one of the 23 folders | 2572 | 75 | 57 |
| of these, the search found nothing | | 22 | 4 |
| of these, the search found a wrong pose | | 53 | 53 |

- **What is left** is nearly all wrong poses that score above `min_score`, 44 of the 53 in one folder.
  A search that finds something does not descend again, so its result is the same, bit for bit.
- **Cost, in instructions.** With the part found, 0.3% more on average and 2.3% for the dearest model.
  On photographs without the part, with the default `max_candidates`, 10% more on average and at most 63%. With 24 points or more on the
  coarsest level it is 2% and 25% there.
- **False matches.** 29 models that match under 10% of 85 unrelated photographs found 16 in 2465
  searches, without and with it. The other 8 models found 481 without and 492 with it, in 680.
- **How many positions.** The second descent takes a quarter of `max_candidates` and at most 32. **This number was
  chosen after the confirmation frames had been seen, so the results on them are optimistic.** In
  688 of the 1092 searches 22 parts were lost without it, 6 with 16 positions and none with 32. With 128 the
  confirmation frames lose no fewer, and on 40 of the photographs the models that match few of
  them found 14 instead of 7.
- **Two parts in one image**, on 400 synthetic images of a part of fine lines with 10 points there: one was
  missing in 59, and still is in 56, because a search that finds one part does not descend again. With one
  level less none was missing in the first 100, where the default missed one in 12.
- **Fewer levels**, so that the coarsest has 16 points, lose none of the 77 parts, but take 16 times
  the instructions with the part and 24 times without, and change most results.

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
