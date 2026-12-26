# Shape matching on can ends

Matching and a full locate-and-measure chain on a private industrial dataset.
The headline numbers are in the [performance guide](../performance.md).

## Real data: shape matching

`examples/pose_audit` checks every recovered pose against corrmatch's masked ZNCC of the
pose-warped reference against the scene, an independent algorithm over different data.
The data is 1280×1024 beverage can ends: the model is built from the first frame of each
folder and the search is full 360°. The floor is the model's `min_contrast` in `Contrast::Raw`
units (see the [shape-matching guide](../shape-matching.md#getting-a-clean-model)), chosen for each folder
with an earlier version that scored detailed models lower. The score alone would now allow lower ones: with no floor
the dome has a median of 0.983.

| Folder | Floor | Found | Median score | Median ZNCC | Min ZNCC | Angle coverage |
|---|---:|---|---|---|---|---|
| dome illumination | 400 | 50 / 50 | 0.998 | 0.967 | 0.930 | 321° |
| bright field | 1000 | 50 / 50 | 0.995 | 0.913 | 0.851 | 322° |
| dark field | 600 | 50 / 50 | 0.998 | 0.971 | 0.905 | 321° |
| second product, dome | 400 | 48 / 48 | 0.998 | 0.953 | 0.927 | 336° |
| third product, bright field | 600 | 19 / 19 | 0.994 | 0.931 | 0.835 | 231° |
| production line, bright field | 400 | 39 / 39 | 0.980 | 0.943 | 0.834 | 46° |

Angle coverage is 360° minus the largest gap between recovered angles. A deliberately wrong
angle or a 25 px offset lowers the ZNCC by 0.3 or more, which `tests/corrmatch_bridge.rs`
pins.

**A high score does not prove the pose.** In the dark field the median score is 0.97 or more at every floor, and
the median ZNCC stays between 0.967 and 0.973. But at floor 350 five of the 50 angles are 1.2° to 1.9° off those found
under the bright field, less the median difference, and at floor 400 one is. At the other floors 95% agree within 0.3°. At 1000 a search takes ten times as long as at 600. Both angles come from a search with one taught
part, so an error that they share does not show. The [next section](#real-data-how-accurate-the-poses-are)
measures the error itself:

| Floor | 0 | 350 | 600 | 800 | 1000 | 1200 |
|---|---:|---:|---:|---:|---:|---:|
| Median score | 0.967 | 0.978 | 0.998 | 0.998 | 0.999 | 0.999 |
| Angle, 95% within | 0.20° | 1.57° | 0.14° | 0.17° | 0.17° | 0.19° |
| Time | 7.9 ms | 8.5 ms | 6.3 ms | 7.4 ms | 62 ms | 43 ms |

A model built under dome illumination (floor 400) and searched against the *dark-field*
images of the same parts — fully inverted contrast — is found in all 50 frames
at median score 0.844 with `Polarity::IgnoreGlobal` and is not found at all
with `Polarity::Match`. The independent ZNCC of those poses is **negative**
(median −0.53): an anti-correlated intensity patch at a high-scoring gradient
pose is exactly what a correct pose under inverted illumination must look
like.

## Real data: how accurate the poses are

`examples/pose_truth` measures the pose error on the same 50 parts, and on 42 more with defects,
without a matcher as the reference. It teaches on every fifth part in turn, 10 and 9 parts, and finds
the others. Tables give the median over taught parts of their rms error, and its range in brackets.

**Known motion.** Each frame is turned and shifted by eight known motions and the poses are carried
back. Their scatter is the error that depends on where the part lies; one that turns with the part
does not show. Over both groups, 859 pairs, none at a wrong place:

| Light | `SingleFit` | `LeastSquares` | corrmatch |
|---|---|---|---|
| dome | 0.005 px, 0.003° (0.002–0.03) | 0.005 px, 0.002° (0.002–0.02) | 0.05 px, 0.06° (0.02–0.18) |
| dark field | 0.07 px, 0.20° (0.01–0.75) | 0.11 px, 0.27° (0.007–0.75) | 0.05 px, 0.04° (0.01–0.19) |
| **the same, tab masked out** | 0.005 px, 0.001° (0.001–0.012) | 0.004 px, 0.001° (0.001–0.004) | |

**The same part under another light.** The tab is not fixed to the panel: from part to part it is
turned by up to 3.2°, and by up to 7.6° in the second group. A separate fit measured each body by
itself under the bright field, which serves as the truth: the tab's angle agrees with the dome to
0.04° and 0.05°, the panel's with the dark field to 0.07° and 0.11°. A share is that of poses over 1° off, with
its 95% bootstrap interval over taught and found parts:

| Angle error | `SingleFit` | `LeastSquares` | corrmatch |
|---|---|---|---|
| dome, against the tab | 0.04° (0.03–0.06), none | 0.04° (0.03–0.06), none | 0.47° (0.35–0.61), 2% [0, 4] |
| dark field, against the panel | 0.38° (0.12–1.06), 10% [2, 18] | 0.57° (0.11–1.34), 18% [7, 31] | 0.36° (0.31–0.69), 1% [0, 4] |
| **the same, tab masked out** | 0.07° (0.06–0.13), none | 0.08° (0.06–0.13), none | |
| second group, dome, against the tab | 0.04° (0.04–0.07), none | 0.05° (0.04–0.09), none | 0.41° (0.33–0.56), 1% [0, 4] |
| second group, dark field, against the panel | 0.93° (0.46–6.00), 19% [4, 41] | 0.95° (0.45–6.06), 23% [7, 44] | 0.51° (0.32–3.66), 13% [0, 36] |
| **the same, tab masked out** | 0.12° (0.08–0.41), none | 0.12° (0.08–0.37), none | |

- **Masking the tab out removes the errors**: none of 856 pairs of a taught and a found part is over
  1° off, and with the tab taught alone none of 859. Only a mask 12 px wider than the tab was tried.
- **Without a mask a pose lies on either body.** Where the two are turned by over 1° against each
  other, 159 of 361 `LeastSquares` poses are on the panel, 175 on the tab and 27 on neither;
  corrmatch, which maximises a score over the whole region, is on neither in 322.
- **With the direction of one edge point in each model point**, as [now](#models-of-more-points-than-the-cap), more
  unmasked poses go to the tab. Ten taught parts, each searched in 50 dark-field frames at floors of 350, 400 and 600: 109 of 1500 poses are
  over 1° off, 102 of them on the tab's angle. With mean directions and the earlier edge detector 90 were, 76 of them on the tab's.
- **The body that holds the rotation wins.** In thirds of the 19 taught parts by the panel's share of
  the model's squared lever arms about the region's centre (0.28–0.51, 0.52–0.57, 0.58–0.63), one of
  the refinements is over 1° off in 41%, 16% and 6% of the pairs, 173 of 856 in all. The rank
  correlation is −0.69, that of its share of points −0.57, and that of its contrast 0.10.
- **Few signs show it**: of these 173 pairs, a gap of over 0.5° between the refinements marks 49, and
  a score over 0.05 below its median 22.

The parts shift by up to 1.2 px (rms) between the exposures, so the lights compare angles only. The
absolute position of a pose on real frames is not measured. `pose_audit xcheck` compares the two
matchers directly: over the first 20 frames, |Δpos| p95 is 0.55 px and |Δangle| p95 0.91° under the
dome (floor 400), and 0.67 px and 0.55° in the dark field (floor 600).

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
  reach the part. For such models the search now also descends from the best positions of the single
  angles.

On 797 synthetic scenes with weak contrast, clutter, a hidden corner, shading and parallel bars,
one part was lost.

### Few points on the coarsest level

Models with fewer than 24 points there tell the part from its neighbourhood badly, and their best coarse
pose can lie where the descent no longer reaches the part. The search therefore also descends from the best
positions of single angles: a quarter of `max_candidates` and at most 32. "Nothing found" is the rule that does
so only when the first descent finds nothing. "As now" also does so when it finds something, unless one match is
asked for and one scores 0.95 or more.

| | Searches | Lost, nothing found | Lost, as now | Lost, always |
|---|---:|---:|---:|---:|
| odd frames of the 23 folders, on which 0.95 was chosen | 2640 | 48 | 18 | 18 |
| even frames, to confirm | 2572 | 55 | 18 | 18 |

- **What was lost** was nearly always hidden by a wrong pose that scores above `min_score`, from 0.52 to 0.95.
  With a limit of 0.9 the odd frames lose 22, and the even ones 33. A part of the even frames had been
  counted when the limit was set.
- **What is left** is 32 wrong poses in one of the folders and 4 empty results in another.
- **What moves.** Where a match scored below 0.95, a better one may take its place, on the seven frames that move
  most from a score of 0.53–0.64 to 0.73–1.00. Other moves were up to 1.9 px and 10° in that same folder and up to
  0.4 px and 0.3° in four more, mostly under 0.1 px. The accuracy tables above are measured with it.
- **Cost, in instructions.** On these frames 4% more on average, and up to 1.5 times for a single search. On
  85 photographs without the part 3% more on average over 37 models, and 1.6 times for the dearest. With
  `max_matches: None` every search takes the second descent when it finds something, which is 1.6 times
  the instructions on the cluttered bench scene, and 1.76 times on one of 12 parts with a model of 17 points
  there. With one match asked for, the bench scenes take under 1%
  more and return the same result, bit for bit.
- **False matches do not change.** 31 models that match under 10% of the 85 photographs found 20 in 2635
  searches before and after, and the other 6 found 469 in 510.
- **How many positions.** The number was chosen after the even frames had been seen, on 688 searches: 22 parts
  were lost without any, 6 with 16 positions and none with 32. With 128 the frames lost no fewer, and more
  photographs matched.
- **Two parts in one image**, on 400 synthetic images of a part of fine lines with 10 points there: one was
  missing in 59, and now in 1.
- **Fewer levels**, so that the coarsest has 16 points, lose none of 77 parts, but take 16 times
  the instructions with the part and 24 times without, and change most results.

## How well the points fix the pose

`ShapeModel::constraint` counts the points that hold the position in its weakest direction. The test cuts
random patches of 24 to 96 px from 19 [reduced photographs](reduced-photographs.md), 7 of parts and 12 of the
fundus, teaches a model from each and searches the whole of three other reductions of the same photograph. A
match is in a wrong place when it is more than 1.5 px off.

| Points that hold the position | under 0.5 | 0.5–1 | 1–2 | 2–4 | 4–8 | 8–16 | 16 and more |
|---|---:|---:|---:|---:|---:|---:|---:|
| Searches | 525 | 156 | 168 | 276 | 285 | 315 | 1695 |
| In a wrong place | 311 (59%) | 20 (13%) | 14 (8%) | 14 (5%) | 6 (2%) | 4 (1%) | 6 (0.4%) |
| on parts alone | 53 of 81 | 3 of 12 | 5 of 12 | 4 of 30 | 5 of 48 | 4 of 75 | 5 of 1002 |

- **It tells a loose model better than the number of points**: a wrong match has the lower figure than a right
  one in 95% of the pairs, and the lower number of points in 87%. **The score tells nothing.** The
  wrong matches score higher than the right ones in 77% of the pairs.
- **There is no limit that is right for every part**, so a loose model is reported and not refused. Bars of
  300 to 1800 × 3 px with all their points count 3 and were found to 0.3 px. Three slots of unlike length, taught by their sides
  alone, count 0, and all 40 poses were within 1 px.
- **A corner is loose only when the scale is searched.** With arms of 60 to 250 px and scales of 0.9 to 1.1 it
  counts 0.22 or less, and 120 of 160 noisy poses were more than 1.5 px off. Of one size it counts 32 or more,
  and none was.
- **Above 4 points** 0.7% of all matches were in a wrong place, and 1.2% of those on parts. That is for a
  search of the whole photograph at every angle. A narrow `roi` and `angle_range` leave fewer wrong places.

## Models of more points than the cap

A model keeps at most `max_points` points, 512 by default. Where several edge points share a cell of the grid
that thins them, the strongest stands for the cell, with its own direction. The mean direction of the cell belongs to none of its edges.

| | Mean direction of the cell | Own direction, as now |
|---|---:|---:|
| Score on the image it was taught from, 7 regions of the photographs in `docs/assets/sources`, lowest | 0.60 | 1.00 |
| Patches of 96 to 200 px of 24 photographs of parts, 720 searches: score of the right matches, 5th percentile | 0.65 | 0.98 |
| the same: nothing found | 11 | 6 |
| the same: in a wrong place | 3 | 3 |
| the same: found in 696 images without the part, at 0.5 or more | 31 | 32 |
| Patches of 24 to 96 px, 723 of 36 photographs of parts and of the fundus, 2169 searches: in a wrong place | 109 (5.0%) | 109 (5.0%) |

Each patch is searched in three other reductions of its photograph, at every angle. With the edge detector that
[closes gaps near 45°](edges-and-calipers.md#edges-near-45-in-noise) the last row is 112 (5.2%), the others stay within one, and the
search takes 2% more instructions.

## One part, one match

4800 synthetic parts of ten shapes, one or two in an image, whole or under a cover of 30 to 60 px, with
`max_matches: None` and noise of 3 grey levels.

| | Reported twice | Missing |
|---|---:|---:|
| before: overlap of the model's points alone | 520 | 25 |
| now: also dropped when more than half of the scene edges under it belong to a better match | 31 | 9 |

The second match was the same part turned by 90° or 180°, or moved along itself, at a score of 0.5 to 0.73. Half
of its points lay on the part's edges, and the others on nothing vouched for a second part. The missing
parts are of fine lines, and the [further positions](#few-points-on-the-coarsest-level) found 16 of them.

**Packed parts** keep edges of their own: the facing edges of two neighbours are close, and their gradients are
opposite. Ten 4×4 grids of 40 px squares and of 60×36 px blocks, 160 parts for each row, with `max_overlap` at
0.5 and `max_matches: None`:

| | Gap | Found before | Found now | False matches before | False matches now |
|---|---:|---:|---:|---:|---:|
| squares | 2 px | 148 | 148 | 1 | 1 |
| squares | 3 px | 157 | 157 | 1 | 0 |
| blocks | 2 px | 118 | 118 | 58 | 33 |
| blocks | 3 px | 140 | 140 | 36 | 21 |

With `max_overlap` at 0 the same parts are found, and with it at 1, which drops nothing, no more: the rest are lost
in the search. Of an outline with a smaller one of the same shape inside, at 0.6 to 0.9 of its size, no fewer of
either are found than before.

In 3000 images with two to four of ten shapes, drawn over each other or side by side with 0 to 6 px between them,
8196 of the 8725 parts that a search at the right place finds were reported, where 8144 were before. Matches that
belong to no part fell from 1992 to 540. Most of those left are of four equal bars, which also fit when moved by
one bar.

## Real data: the can-end chain

`examples/inspect_canend` locates the tab, takes its pose as the fixture, measures the rim
with 96 radial calipers in the tab's frame, and fits a circle with a Tukey (2 px) loss.
Tolerance is 2 px on `max_dev`.

| Folder | Frames measured | Mean radius | σ | Per-frame rms |
|---|---|---|---|---|
| dome illumination (floor 400) | 50 / 50 | 365.238 px | 0.283 px | 0.20–0.58 px |
| dark field (floor 350) | 50 / 50 | 365.695 px | 0.307 px | 0.20–0.67 px |

The robust fit keeps all 96 calipers in every dome frame, and at least 93 in the dark field. σ is an upper bound on
repeatability, because it is measured over different physical cans, so part-to-part
variation of the rim is inside it.

The can-end dataset is not distributed with this repository.
