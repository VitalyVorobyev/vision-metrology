# Edges, calipers and laser profiles

Accuracy of the 1-D and 2-D edge locators, the calipers built on them, and laser profiles.
The headline numbers are in the [performance guide](../performance.md).

## Laser profiles

`metric::laser_line_to_profile` end to end: a 640×480 camera with
Brown–Conrady distortion (`k1 = −0.15`) and a light sheet at about 27° to the optical
axis, over a tilted plane, a 30 mm step and a cylinder of radius 60 mm. The stripe is a
Gaussian of σ 1.5 px drawn through the lens, extracted by `LaserExtractor` (row and
column scans, `min_score` 20) and lifted; noise-free and 2 LSB of uniform noise over three
seeds. Position error is the signed 3-D error along the direction the point moves with
the stripe centre, on scan lines that cross the profile once (the rows beside the step's
riser excluded). The conditioning figure `mm_per_px` (about 0.87 mm/px here) is compared
with a central difference of an independent `f64` lift.

| Row | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| position, tilted plane | mm | 0.0004 | 0.0117 | 0.0006 / 0.018 |
| position, step | mm | 0.0007 | 0.0103 | 0.001 / 0.016 |
| position, cylinder | mm | 0.0023 | 0.0159 | 0.0035 / 0.024 |
| `mm_per_px` against a finite difference | relative | 2.1·10⁻⁸ | 3.1·10⁻⁸ | 10⁻⁶ / 10⁻⁶ |

The conditioning envelope is held at the resolution of the `f32` undistorted point rather
than 1.5× the measurement.

## Choosing the stripe

`LaserExtractor` at its defaults on the 726 simulated scenes of `tests/laser_scenes.rs`, 5 images of 200 lines each: lines within 1 px of the
stripe, and lines with a wrong centre or a false one. 0.5.0 followed the stripe from line to line. The path of
[ADR-0031](../dev/adr/0031-laser-stripe-path.md) chooses it over all lines.

| Scene | 0.5.0: right / wrong | Path: right / wrong |
|---|---:|---:|
| Mean of the 701 scenes without a brighter reflection | 68.7 / 19.4% | 69.8 / **1.0%** |
| A reflection 2 to 12 times as bright from line 10 on, 25 scenes | 89.6 / 7.1% | **4.9** / 95.0% |
| No stripe, even noise of 1 grey level | 67.1% false | **0%** |
| No stripe, a brightness step of 70 | 66.4% false | **0%** |
| Stripe at 5 times the noise, 4 px wide | 99.3 / 0.7% | 99.6 / 0.4% |
| Stripe at 10 times the noise crosses a step of 70 | 86.3 / 8.2% | 90.4 / 2.1% |
| Stripe of 40, noise 2, dashes of 20 lines, gaps of 10 | 52.5 / 22.6% | 64.9 / 2.7% |
| The same, gaps of 100 | 8.5 / 58.9% | 10.0 / 0% |
| Stripe 8 px wide, 6 times the noise, flanks of 1 and 3.5 px | 73.7 / 26.2% | 77.3 / 19.3% |

- **A faint stripe below the edge thresholds is lost.** Of a stripe of 15 grey levels in noise of 4, with thresholds of 4, 0.5.0 finds 28.6% of the lines
  and the path none, because only noise lifts some edges over the threshold and the lines are too scattered for a piece. With thresholds of 0,
  the default, it is 92.7 and 95.4%.
- **Lines that count little among rivals** (edges about as strong within 100 px) are for uneven noise and texture. Without that rule the mean of wrong
  lines over the 701 scenes is 2.2%, not 1.0%.
- **`min_lines` stays at 12.** At 8 the mean is the same, but a crop of 30 px with a brightness step and no stripe has false lines on 62%, not on 26%.
- **Grooves still count as a stripe where there is none.** The scene with ripples of 15 px and 10 grey levels has no false line, but with another phase of the ripples 98% are false,
  and 100% with 0.5.0.

**Steps, kinks and reflections.** 200 lines, a stripe of 100 grey levels, noise 1, 10 images each: lines within 1.5 px of the stripe, and
wrong ones. The reflection is 60 px away and unbroken.

| Scene | 0.5.0: right / wrong | Path: right / wrong |
|---|---:|---:|
| 1 to 3 dark lines, or a step of 6 or 20 px; a reflection of 10 to 95% | 97 to 100 / 0% | 100 / 0.1% or less |
| 12 dark lines in a row, a reflection of 30 or 60% | 45.5 / 54.2% | 99.8 / 5.0% |
| 6 dark lines in a row, a reflection of 95% | 100 / 0% | 87.6 / 13.2% |
| Any of these, a reflection of 110% | 0 / 100% | 0 / 100% |
| V grooves with flanks of 5 to 8 lines | 100 / 0% | 99.5 to 100 / 0% |
| Ribs 5 px high, 10 lines wide | 100 / 0% | 100 / 0% |
| Straight, σ 12 px, noise 2, `max_width` 60 | 100 / 0% | 100 / 0% |
| Slope of 8 px a line, widened to match | 93.8 / 6.2% | **91.4** / 8.6% |
| Slope of 10 px a line, widened to match | 88.8 / 11.2% | **86.2** / 13.8% |

- **A line pays λ · (1 − *p*/*b*)** for a pair of strength *p* beside light of strength *b*, the strongest on the line. A missing line costs 1.5.
- **A course may begin again at a jump**, for less than a new piece costs. Without that a groove or a rib shorter than `min_lines` is lost.
- **Tolerances grow with the width of the stripe**, from 7.5 px on. The edges of a wide stripe lie on flat flanks, where noise moves them further.

**How much brightness counts.** Scans of 300 random stripes with one step of 2 to 12 px beside a reflection of 15 to 70%, read by rows, by columns and bottom-up. Grooves and ribs of 5 to 20 lines beside
a straight reflection of 60%. And from how many lines on a reflection takes the place of a dim stretch of the stripe, 50 to 140 px away: on the first of 12 images, and on all.

| λ | Random steps lost | Grooves, ribs wrong | Dim 20% beside 80% | 40% beside 80% | 20% beside 30% |
|---:|---:|---:|---:|---:|---:|
| 0.5.0 | 0, 0, 0 | 0, 0.1% | over 100 | over 100 | over 100 |
| 0.75 | 0, 0, 0 | 39, 39% | 24 to 42 lines | 42 to 60 | 72 to 84 |
| 1 | 0, 0, 0 | 28, 22% | 18 to 29 | 29 to 48 | 54 to 66 |
| 1.25 | 0, 0, 0 | 6, 6% | 15 to 24 | 24 to 42 | 48 to 54 |
| 1.35 | 0, 0, 0 | 0, 0% | 14 to 22 | 22 to 36 | 42 to 54 |
| **1.5** | 0, 0, 0 | 0, 0% | 12 to 19 | 20 to 30 | 42 to 48 |

From 1.35 on every stripe is kept. The smallest value would gain a dim stretch of a few lines, so the factor is the cost of a missing line. The ribs count as 0.5.0 finds them, which leaves
up to 71% of the lines of some of them empty. On images that took no part in the choice, 1.5 gives the same, and at a reflection of 80% loses 39% of the grooves and 35% of the ribs. The rows other than 1.5 were measured before light on three lines in a row counted ([ADR-0031](../dev/adr/0031-laser-stripe-path.md)).

**A stripe that is not on all lines.** 2,400 random scans of 200 to 1000 lines: the stripe begins late, ends early or is dark for 15 to 60 lines, beside a slanted reflection of 15 to 85%, 40 to 150 px away, that runs along with it.
Read by rows, by columns, bottom-up and mirrored, none has more than 30% of the stripe's lines on the reflection. Read from its last line, the result differs on up to 4 lines where the path changes from one light to the other.
A stripe that begins at a slope of 8 px a line is lost in 2 of 10 scans beside a reflection of 80%.

**A reflection brighter than the stripe wins, where 0.5.0 kept the stripe.** That is the one large loss among the scenes: in 25 of the 726 a reflection 2 to 12 times as bright begins 10 lines after the stripe.
There 4.8% of the lines are right, the first ten of each scan, and 89.6% with 0.5.0. In the other 521 scenes with a stripe the path finds 93.9% of the lines, and 0.5.0 92.5%. 0.5.0, with its defaults, kept it only when the scan began before the reflection did. Of a stripe of 200 lines beside a reflection 2.5 times as
bright from line 10 on, it finds 100% of the lines from the top and 2% from the bottom. The path finds 5% in both.

**Real images** of a stripe in the dark, from eleven sets of three private heads, cameras of 720×540 px. Columns with a stripe:

| | Thresholds | Columns | 0.5.0 | Path |
|---|---:|---:|---:|---:|
| [Laser set](physical.md#laser-set) | 0 | 95,040 | 87,314 | 85,399 |
| | 4 | 95,040 | 71,696 | 70,776 |
| Second head | 0 | 86,400 | 79,742 | 78,312 |
| | 4 | 86,400 | 53,827 | 51,780 |
| Third head, 9 sets | 0 | 777,600 | 734,820 | 719,435 |
| | 4 | 777,600 | 445,851 | 417,488 |

The columns that go are dashes shorter than 12 lines, dim ends of the stripe, and stray centres off the stripe, which 0.5.0 counted.
The constants were tuned on the simulated scenes and two poses of the laser set, and a first prototype was run on
all poses of that set. The rules for steps, wide stripes and reflections were chosen on drawn scenes and checked on six real images.

**Cost**, in millions of instructions for all columns of 2448×2048 px. Wall-clock time was not measured.

| | Thresholds 4: 0.5.0 | Path | Thresholds 0: 0.5.0 | Path |
|---|---:|---:|---:|---:|
| Clean stripe | 23 | 88 | 31 | **707** |
| Stripe with a reflection | 187 | 100 | 31 | **698** |
| Noise, no stripe | 517 | 74 | 987 | 692 |
| Black | 22 | 87 | 24 | 201 |

0.5.0 looked at 64 px about a stripe that it followed. The path needs the edges of whole lines, and with thresholds of 0 every ripple of
the noise is one. **With thresholds above the noise a clean stripe costs an eighth of that.** In Rust they are `edge_cfg.pos_thresh` and `neg_thresh`.

## Edges near 45° in noise

`Edge2DDetector` keeps a pixel whose gradient magnitude peaks along the image axis closest to its
gradient. Near 45° noise decides which axis that is, two neighbours can suppress each other, and the edge
gets a gap. So within about 10° of a diagonal a pixel that peaks along the other axis alone stays too, where
it joins two pieces of the ridge that nothing else joins.

The two sides of a bar 40 px wide in 300 × 300 px, 120 grey levels of contrast, blur of σ 1 px and noise of σ 5 grey levels.
The table has the mean number of edges of `build_contour_graph` with all defaults over 20 seeds, where 2 is right:

| Angle | 0° | 40° | 43° | 45° | 47° | 50° | 133° |
|---|---:|---:|---:|---:|---:|---:|---:|
| closest axis alone | 2.0 | 2.8 | 8.5 | 7.0 | 8.3 | 3.8 | 8.9 |
| as now | 2.0 | 2.0 | 2.05 | 2.0 | 2.0 | 2.0 | 2.0 |

- The one edge too many at 43° is a piece of 3 points at the frame of the image. On 400 further seeds no
  angle from 30° to 55° had a gap. The width of 10° was chosen on them.
- **A faint end is followed further.** The hysteresis goes along an edge from pixel to pixel, so a gap ended it.
  Where the contrast of the bar falls to a tenth along its length, at most 1.25% of a side is lost on average at any of nine
  angles, where it was 16.5%.
- **On photographs it also joins weak texture.** Only the circuit traces, with their long diagonal edges, get fewer
  and longer edges. The five other [photographs](../assets/ATTRIBUTION.md) get more edges, junctions and short pieces, at
  nearly the same length: half of the total length is in edges of at least the length in the last row.
- **A model can take up a few weak points more**, and small parts then score a little lower. With each of the
  43 [pads](pcb.md#pcb-examples) taught in turn, 1230 of the 1849 pads are found at a cutoff of 0.65, where 1259 were. At cutoffs
  from 0.60 to 0.75, 1 to 2% fewer are found, and there are no extras.
- **Fitting lines and arcs** to the longer edges of the traces takes 1.45 times as long.

`build_contour_graph` with all defaults, closest axis alone → as now:

| | Traces | Arduino | Pico | Bearing | Objects | Crack |
|---|---:|---:|---:|---:|---:|---:|
| Edgels | +1.8% | +1.2% | +1.1% | +3.3% | +2.2% | +5.2% |
| Edges | 1705 → 1273 | 5354 → 5511 | 3782 → 3970 | 8389 → 8933 | 5684 → 6006 | 8094 → 8977 |
| the same | −25% | +3% | +5% | +6% | +6% | +11% |
| Junctions | +66% | +14% | +10% | +16% | +21% | +40% |
| Edges shorter than 4 px | +1% | +6% | +8% | +9% | +9% | +16% |
| Length, median by length | 136 → 706 px | 31 → 32 px | 33 → 34 px | 12 → 12 px | 23 → 23 px | 14 → 13 px |

## Strips and calipers on CaliperBench's image model

These rows use the image model of CaliperBench's synthetic tiles:

- straight edges blurred by a Gaussian PSF of σ 0, 0.6, 1.2 or 2.5 px and integrated
  exactly over each pixel;
- edges at 0, 10, 30 and 45° to the pixel grid, at subpixel phases 0, ¼, ½ and ¾;
- seeded Gaussian noise of 0, 2 or 5 DN on a 160 DN step, quantized to 8 bits.

Strips are 40 px long with 81 samples and use CaliperBench's textbook settings: σ of one
sample, a radius-3 Gaussian then central differences, `threshold` 0.01 on a `[0, 1]`
image. The rect, arc and radial calipers use the default `MeasureConfig`.

| Operator | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| strip step, `GradientPeak` (parabola) | px | 0.176 | 0.805 | 0.27 / 1.2 |
| strip step, `GradientPeak` (log-parabola) | px | 0.176 | 0.805 | 0.27 / 1.2 |
| strip step, `MidpointCrossing` | px | 0.032 | 0.175 | 0.05 / 0.27 |
| strip step, `HalfContrast` | px | 0.045 | 0.170 | 0.07 / 0.26 |
| strip bar centre, widths 2–10 px | px | 0.191 | 0.735 | 0.29 / 1.1 |
| strip bar width, 10 px, noise-free | px | 0.071 | 0.120 | 0.11 / 0.18 |
| strip bar width, 2 and 3 px, noise-free | px | 3.379 | 0.224 | 5.1 / 0.34 |
| strip 15° off the edge normal, 3 px wide | px | 0.083 | 0.659 | 0.13 / 1.0 |
| strip 30° off the edge normal, 3 px wide | px | 0.168 | 0.801 | 0.26 / 1.2 |
| `Caliper` (rect), pixel-integrated step | px | 0.067 | 0.304 | 0.10 / 0.46 |
| `Caliper` (radial and arc), radii 20 and 40 px | px | 0.074 | 0.229 | 0.11 / 0.35 |

A separate border check uses 10 px bars at 15°, 30° and 45°, four phases,
blur σ 1.2 px and no noise. Extending the strip 30 px beyond its original
start leaves both edges visible. Strict mode rejects every clipped strip.
Fill changes the width by less than 0.001 px. Reusing the original strip
reproduces its width exactly. The largest absolute mean bias is 0.0081 px
rounded up. This synthetic check excludes calibration and camera drift.

How to read them:
- **The worst cell is PSF σ 2.5 px with 5 DN noise, in every row.**
  - The textbook smoothing, one 0.5 px sample, leaves the broad gradient peak of such an
    edge to the noise. That is where the gradient rows' σ of 0.8 px comes from.
  - The level methods read the smoothed profile itself and stay under 0.18 px.
  - Without noise, every step row is within 0.06 px of bias and 0.07 px of σ.
- **Narrow bars read wide.**
  - A bar of 2 or 3 px under a 2.5 px PSF reads up to 3.4 px too wide. The two edges'
    responses overlap and push their peaks apart.
  - At 10 px the width is within 0.07 px.
  - The bar's centre is unbiased by symmetry, and its rows include noise.
- **Radial and arc calipers.** `MeasureRadial` reads the disc's radius with at most 0.022
  px of bias at any caliper width, which is the reason it averages along the arc.
  `MeasureArc` reads a spoke's position along the arc to 0.074 px.

## Sub-pixel phase sweep and the locking index

A locator can be unbiased at phases 0, ¼, ½ and ¾ and biased between them. These rows
(`tests/accuracy/phase.rs`) sweep the phase finely on the same
pixel-integrated step, 40 to 200 DN:

- 20 sub-pixel phases × edges at 0, 15, 30 and 45° × no blur, PSF σ 0.5 and σ 1.0 px;
- noise-free and under 2 DN of seeded Gaussian noise (6 trials);
- worst |bias| and σ are per phase, so a bias that changes sign between phases is not
  averaged away;
- the **locking index** is the max/min bin ratio of a 10-bin histogram of the located
  positions' fractional pixel `x`, over 200 phases × 3 trials under 2 DN. The sweep moves
  every sample's true position by exactly one pixel in equal steps, so an unbiased
  locator gives about 1. An empty bin makes it ∞.

Errors are along the true normal. The strips use CaliperBench's textbook settings (above)
except "default strip", which uses `MeasureConfig::default()` (one sample per pixel,
derivative of Gaussian σ 1 px). The rect caliper is the default `MeasureConfig`, 5 px wide.
`Edge1DDetector` (σ 1 px) runs on each image row; `Edge2DDetector` uses its default
config, and an edgel's `x` is where its tangent crosses its own pixel row.

| Locator | Worst \|bias\| (px) | Worst σ (px) | Locking index, no blur / σ 0.5 / σ 1.0 | Envelope (bias / σ / index) |
|---|---:|---:|---|---|
| strip, `GradientPeak` (parabola) | 0.101 | 0.079 | 4.26 / 1.81 / 1.35 | 0.15 / 0.12 / 5.9 |
| strip, `GradientPeak` (log-parabola) | 0.109 | 0.078 | 3.66 / 1.72 / 1.31 | 0.17 / 0.12 / 5.0 |
| strip, `MidpointCrossing` | 0.054 | 0.063 | 1.83 / 1.20 / 1.12 | 0.08 / 0.094 / 2.25 |
| strip, `HalfContrast` | 0.055 | 0.060 | 1.81 / 1.21 / 1.12 | 0.084 / 0.09 / 2.2 |
| default strip, `GradientPeak` | 0.065 | 0.064 | 1.79 / 1.48 / 1.37 | 0.097 / 0.095 / 2.2 |
| `Caliper` (rect), default | 0.070 | 0.019 | 2.10 / 1.54 / 1.35 | 0.105 / 0.029 / 2.65 |
| `Edge1DDetector`, `Parabolic3` | 0.032 | 0.057 | 1.24 / 1.50 / 1.39 | 0.048 / 0.086 / 1.75 |
| `Edge1DDetector`, `Gaussian3` | 0.043 | 0.052 | 1.69 / 1.10 / 1.07 | 0.065 / 0.078 / 2.05 |
| `Edge1DDetector`, `Centroid { radius: 2 }` | 0.181 | 0.186 | 2.88 / 111 / ∞ | 0.27 / 0.28 / ∞ |
| `Edge2DDetector`, `ParabolicAlongNormal` | 0.031 | 0.029 | 1.49 / 1.47 / 1.40 | 0.046 / 0.043 / 1.74 |

The index envelope is `1 + 1.5 (index − 1)`.

How to read them:
- **Every locator locks above 1.2 on an unblurred step**, the worst blur here. With σ 0.5
  px of optical blur only the level methods and the log-parabola come down to about 1.2.
  The worst bias is also at no blur, about 0.1 px for the textbook gradient strips.
- **At σ 1.0 px the gradient-peak profiles still lock at 1.31–1.39**: the textbook and
  default strips, the rect caliper and the 1-D parabola. The level methods (1.12) and
  the 1-D log-parabola (1.07) show what an index this close to 1 looks like at this noise.
  The continuous profile below is the remedy.
- **`Edgel`s are as close to the edge as a 1-D profile.** `ParabolicAlongNormal` fits
  the pre-suppression gradient magnitude at the edgel's pixel and its two neighbours along
  the image axis closest to the normal, the axis suppression compares along; the 1-D
  parabola's index (1.39 at σ 1.0) is its counterpart. Fitting the suppressed magnitude
  instead leaves two neighbours on a one-pixel ridge at zero, so every edgel stays on its
  pixel centre (bias 0.45 px, index ∞ at every blur); that is why the fit uses the
  pre-suppression magnitude. Suppression along the
  diagonal also kept two pixels per row of a 30° or 45° edge; along the axis it keeps one. Near 45° the peak may be on
  the [other axis](#edges-near-45-in-noise), and the fit follows it.
- **`Centroid { radius: 2 }` locks badly** once the response is wider than its window: the
  window's truncation pulls the centroid to the peak sample. The response's σ is about
  `√(σ² + σ_psf² + 1/12)` samples (1.04, 1.16 and 1.47 here). Measured at σ 1.0 px of
  blur, radius 3 locks at 7.1, radius 4 at 1.54 and radius 5 at 1.27; a radius of at
  least 3× the response's σ keeps the index under about 1.5 at every blur here.

### Continuous profiles

`Derivative::Continuous` samples the tapered 2-D derivative of Gaussian at each profile
point (`ProfileSampler`) and refines each peak on that continuous response. The rows are
the default strip (one sample per pixel, `Strongest` rising edge) on the same sweep,
changing only the derivative and σ:

| Strip | Worst \|bias\| (px) | Worst σ (px) | Locking index, no blur / σ 0.5 / σ 1.0 | Envelope (bias / σ / index) |
|---|---:|---:|---|---|
| default derivative, σ 1 px (the row above) | 0.065 | 0.064 | 1.79 / 1.48 / 1.37 | 0.097 / 0.095 / 2.2 |
| default derivative, σ 2.5 px | 0.039 | 0.050 | 1.45 / 1.13 / 1.22 | 0.059 / 0.076 / 1.7 |
| `Continuous`, σ 1 px | 0.080 | 0.037 | 2.66 / 1.38 / 1.15 | 0.12 / 0.056 / 3.5 |
| `Continuous`, σ 1.5 px | 0.032 | 0.020 | 1.47 / 1.08 / 1.09 | 0.048 / 0.031 / 1.71 |
| `Continuous`, σ 2.5 px | 0.012 | 0.013 | 1.19 / 1.07 / 1.07 | 0.018 / 0.019 / 1.2 |

![Error over the phase of a default caliper and of two continuous ones, at 15° and along the grid](../assets/chart-phase-bias.svg)

The chart is of the default `Caliper::rect`, 5 px wide, without blur or noise. At 15° a continuous profile takes
the bias away. Along the pixel grid the order turns: the samples of the default lie on pixel centres, and the
continuous profile feels the unblurred step. The worst |bias| per σ and blur of the strips, over angles, phases and noise:

| Strip | No blur | PSF σ 0.5 px | PSF σ 1.0 px |
|---|---:|---:|---:|
| default derivative, σ 1 px | 0.065 | 0.064 | 0.046 |
| default derivative, σ 2.5 px | 0.039 | 0.028 | 0.022 |
| `Continuous`, σ 1 px | 0.080 | 0.029 | 0.014 |
| `Continuous`, σ 1.5 px | 0.032 | 0.010 | 0.008 |
| `Continuous`, σ 2.5 px | 0.012 | 0.007 | 0.006 |

How to read them:
- **At σ 2.5 px the continuous profile stays at or under 1.2 over the whole sweep,**
  unblurred steps included, and its worst bias is 0.012 px. Its index row is pinned at
  1.2 rather than 1.5× the measured value. From PSF σ 0.5 px, σ 1.5 px is enough (1.08).
- **A wider σ does not fix the bilinear profile.** The default derivative at σ 2.5 px still
  locks at 1.45 unblurred and 1.22 at PSF σ 1.0 px, with 3× the continuous profile's
  bias: the interpolation's knots, not the smoothing, cause it.
- **The unblurred step is the hard case for any linear locator.** A pixel-integrated step
  with no optical blur aliases into the kernel's passband, which gives a bias odd in the
  phase that falls with σ (0.080, 0.032 and 0.012 px at σ 1, 1.5 and 2.5 px) and with blur.
  At σ 1 px the continuous profile is unbiased to 0.014 px with PSF σ 1.0 px and locks
  less than the default there (1.15 against 1.37), but locks more on the unblurred step.
- **Its spread is lower** at every σ: the 2-D kernel also averages across the scan.

The same check on the whole ribbon tracker (`tests/accuracy/ribbon_phase.rs`): a straight light
bar 16 px wide with its normal along +x, the angle at which the strips lock most; the
three blurs; 2 DN of noise; a prior 2 px off; 200 phases. The rows read both final-stage
edges of every station:

| `RibbonTracker` | Worst \|bias\| (px) | Locking index, no blur / σ 0.5 / σ 1.0 | Envelope (bias / index) |
|---|---:|---|---|
| default config | 0.045 | 1.76 / 1.16 / 1.13 | 0.067 / 2.15 |
| both stages `Continuous`, σ 2.5 px | 0.015 | 1.17 / 1.07 / 1.06 | 0.022 / 1.2 |

### The diagnostic on real data

`tools/registration_eval/phase_histogram.py` computes the same histogram over a
`sequence.json` manifest, without ground truth. It takes `detect_edges` edgels whose normal
is within 25° of an axis and whose pixel lies in the eroded mask. A flat histogram is
necessary, not sufficient, for an unbiased locator. `--refine dog` re-locates the same
edgels with a continuous derivative of Gaussian (σ 1 px, tapered to zero at 4σ) as a
reference that does not lock. `--refine sampler` does it with the library's
`ProfileSampler`, which also honours the mask.

On private development sequences A–D, with the visibility mask, eroded by 5 px:

| Sequence | Edgels | Detector index | Detector normalized range | DoG reference index | Reference range |
|---|---:|---:|---|---:|---|
| A | 100,897 | 1.31 | 0.84–1.10 | 1.06 | 0.97–1.02 |
| B | 73,132 | 1.45 | 0.80–1.15 | 1.07 | 0.97–1.03 |
| C | 14,213 | 1.41 | 0.79–1.12 | 1.07 | 0.96–1.03 |
| D | 9,331 | 1.35 | 0.85–1.15 | 1.18 | 0.92–1.09 |
| all | 197,573 | 1.32 | 0.85–1.12 | 1.06 | 0.96–1.03 |

The normalized range is the lowest and highest bin as a multiple of the uniform rate.
With the registration-validity mask instead (76,193 edgels, the tracked object excluded),
the pooled detector index is 1.33 and the reference's 1.08. The detector is about as flat
on real data as on the synthetic sweep; the derivative of Gaussian is flatter still.

With `--refine sampler` at σ 1 px, on the same edgels, the indices are A 1.06, B 1.07,
C 1.07, D 1.18 and 1.06 pooled, the reference's to within 0.01: the library's sampler
reproduces it, and no edgel's support reaches the eroded mask's edge. At σ 2.5 px the
tool is not a fair test of the wider kernel. It re-locates each edgel within ±1.1 px of
the detector's fine-scale position, and the wider kernel's peak can lie beyond that. On
the 165,837 edgels whose support stays in the mask, it gives 1.06 pooled.
