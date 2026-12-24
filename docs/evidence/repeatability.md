# Dimensions on real parts

How well dimensions repeat on real parts, and whether `sigma` is right there. [What to do about
it](../dimensions.md#what-the-standard-deviation-covers).

**Data.** Private images of can ends, each part once under three lights (bright field, dark field, dome), not turned in between. Of
the 50 parts of group 1, 15 chose the settings and 35 are in the tables. Group 2, in brackets, is 42 defective parts. The [method
and the plan](../../tools/repeatability/README.md) were fixed before these parts were measured, once.

**The model** is `value = light + part + error`. In the bright field the rim's calipers find another line of it, 15 px further in, so its error
holds the real difference of two lines.  Between lights a diameter changes by 3 to 37 px on all parts alike: calibrate a
gauge under its own light. What still differs for one part is the error. The rim is 730 px across.

| Dimension | Error between lights, 95 % interval | Parts differ by | Stated `sigma` | Stated / error | Known motion | Noise alone |
|---|---:|---:|---:|---:|---:|---:|
| Rim, diameter | 0.11 (0.08–0.12) [0.15] | 0.58 [0.37] | 0.14 | 1.38 [0.94] | 0.008 | 0.013 |
| Panel, diameter | 0.15 (0.12–0.17) [0.16] | 0.09 [0.07] | 0.11 | **0.77** [0.69] | 0.007 | 0.012 |
| Rivet, diameter | 0.13 (0.09–0.17) [0.25] | 0.17 [0.32] | 0.15 | 1.18 [0.63] | 0.032 | 0.032 |
| Rim to panel, centres | 0.16 (0.11–0.20) [0.16] | 0.17 [0.17] | 0.13 | 0.83 [0.78] | 0.008 | 0.014 |
| Hole in the tab, width | 0.14 (0.12–0.15) [0.20] | 0.21 [0.29] | 0.19 | 1.37 [0.93] | 0.006 | 0.008 |
| Hole, length as a slot | 0.77 (0.64–0.87) [0.98] | 0.22 [0.00] | 0.45 | **0.58** [0.46] | 0.059 | 0.114 |
| Tab, width | 0.44 (0.35–0.51) [0.51] | 0.00 [0.00] | 0.20 | **0.46** [0.42] | 0.034 | 0.041 |
| Embossed bead, width | 0.21 (0.17–0.25) [0.23] | 0.19 [0.23] | 0.08 | **0.36** [0.35] | 0.012 | 0.018 |
| Two flanks of the bead, angle | 0.11° (0.09–0.13) [0.11] | 0.04° [0.03] | 0.08° | **0.69** [0.75] | 0.015° | 0.021° |
| Tab to panel, angle | 0.20° (0.16–0.24) [0.18] | 0.79° [0.62] | 0.27° | 1.37 [1.72] | 0.017° | 0.023° |
| Rivet to hole | 0.14 (0.11–0.16) [0.13] | 0.10 [0.16] | 0.15 | 1.11 [1.17] | 0.024 | 0.045 |
| Rivet to bead | 0.18 (0.14–0.22) [0.19] | 0.21 [0.17] | 0.12 | **0.69** [0.64] | 0.020 | 0.038 |

*Known motion* is the scatter over eight turns and shifts of one image, *noise* that over eight images with their pixel noise of 0.5
to 0.8 grey levels added again. A row counts the parts that passed the [checks](#what-fails) under every light: 27 to 34 [25 to 42].

## Is the stated `sigma` right?

![The column "Stated / error" of the table, for both groups](../assets/chart-stated-sigma.svg)

- **It is too small for 6 of the 12 dimensions [8], by up to 2.8 times.** Of the pairs of lights, 0 to 40 % differ by over 2 `sigma`
  [1 to 52 %], where 5 % should. By the plan's rule (a ratio of 0.8–1.25, at most 10 % of the pairs) it is right for 2 [3], and too
  large, which is safe, for the rim, the hole's width and the tab's angle.
- **It is not the noise of the image**, which explains 3 to 23 times less. On the rim 57–61 % and on the hole 58–97 % of the residuals'
  variance is the same on every part, so there it is the shape of the edge. On the bead it is at most 35 %. Where `sigma` comes near the error, that is luck.
- **What it leaves out is what all calipers read alike.** Each light puts the bead's flanks elsewhere on their round shoulders,
  differently on each part, while the points stay within 0.1 to 0.3 px of a line.

## How much one edge is off

The error divided by the effect of one edge on the dimension (2 for a diameter, √2 for a gap):

| | Pixel grid (known motion) | Between lights |
|---|---:|---:|
| Rim, panel, rivet | 0.004–0.016 px | 0.05–0.07 px [0.07–0.12]; rim, dark field to dome alone 0.03 [0.05] |
| Hole's width, bead, rivet to bead | 0.004–0.020 px | 0.10–0.18 px [0.14–0.19] |
| Tab's width, hole's length: a double line in the dark field | 0.02–0.03 px | 0.31–0.39 px [0.36–0.49] |

**The guide's allowance for the pixel grid, 0.04 px for each edge, is not enough**: up to 35 % [41 %] of the pairs still lie beyond
2 `sigma`. These edges are blurred over 3 to 10 px, so the light matters and the grid does not. With 0.15 px at most 4 % do [5 %],
apart from the last row. That number was found on these parts, after the run.

## A gauge

The tolerance (±) above which a check with `k = 2` always decides 95 % of the measurements of group 1:

| | Rim | Panel | Rivet | Centres | Hole width | Hole length | Tab | Bead | Flanks | Tab angle | Rivet–hole | Rivet–bead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| With the stated `sigma` | 1.63 | 0.66 | 0.78 | 0.76 | 0.90 | 2.79 | 1.79 | 0.79 | 0.52° | 2.05° | 0.72 | 0.86 |
| With the error of the first table | 1.65 | 0.61 | 0.61 | 0.81 | 0.82 | 3.57 | 1.90 | 1.16 | 0.52° | 1.84° | 0.65 | 0.89 |
| 95 % of the values lie within | 1.41 | 0.31 | 0.37 | 0.45 | 0.55 | 2.02 | 1.01 | 0.69 | 0.28° | 1.42° | 0.37 | 0.52 |

The parts need most of it. With limits as narrow as one standard deviation of the parts, two lights call the same bead a pass and a
fail in 7 % of the pairs [12 %] with the stated `sigma`, and never with the observed error.

## What fails

- **Not located: 8 of 77 panels in the bright field.** The others scored 0.98 or more. The coarsest level of the model has 11
  points, a [known cause](matching.md#few-points-on-the-coarsest-level). A search that finds nothing now tries again, and loses 1 of the 77.
- **Another ring, 8 px too wide, for 5 of 33 rivets in the bright field.** `n_used` under 75 % and the nominal value show all 5.
- **Over 1 px from the other lights in the dark field, and no check sees it: 18 of 34 lengths of the hole [26 of 42] and 6 of 34
  widths of the tab [8 of 42].** The hole's ends are flatter than the half circles of a slot, and the tab's edge is a double line.
  The fits converged on enough calipers.
- **Moving the nominal shape by 2 px is a hint for the shape and no check of a part**, looked at afterwards. The hole's length changes by
  over 0.3 px on 56 % of the parts [67 %], but in the dark field on 12 of 16 right ones and 7 of 18 wrong ones. It shows none of the 6 wrong tabs [3 of 8].
- **Half as many calipers** change a dimension by 0.03 to 0.3 px, more than the noise does.

**What this cannot show.** An error that all three lights share counts as a difference between parts. No part has a certified size.
One part was taught, on one camera, and the edges are pressed sheet metal, blurred and rounded.
