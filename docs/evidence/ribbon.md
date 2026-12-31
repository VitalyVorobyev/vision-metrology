# Ribbon tracking

How the tracker works, its accuracy on synthetic ribbons, how far a prior may be off, and what
happens on real cracks.
The headline numbers are in the [performance guide](../performance.md).

## How the tracker works

```text
prior ─► stations ─► strips along the normals ─► edge pairs ─► robust, regularised solve
            ▲                                                         │
            └──────────── move along the normals, resample ◄──────────┘   (tracking passes)

refined stations ─► stricter strips ─► one hit or reason per station + statistics   (final stage)
```

**Stations.** A prior of length `L` gets `round(L / spacing) + 1` stations, at least 2, uniform in arc
length. The number is fixed for the call. A station's tangent is the chord over
`±tangent_window_px` of arc length, which shrinks near the ends. A strip reaches
`max_offset + max_width/2 + clearance + 3σ + step` to each side.

**Choosing the pair.** Per station, a pair of edges passes these checks in order: the polarity
(`NoPair`), the width (`Width`), the offset of its midpoint (`Offset`) and the clearance
(`Clearance`). A rejected station names the check that removed the last pair. Edges between the two
walls are allowed, so a highlight inside the ribbon does not break its pair. On a bend of curvature `κ` the offset
window stops at `0.9 / |κ|` on the concave side. The best score wins, for the edge amplitudes `a₁`
and `a₂`:

```text
s = min(a₁, a₂) / (1 + (offset / max_offset)²)
```

The margin that `min_margin` limits (`Ambiguous`) is `1 − s₂/s₁`, against the best other pair.
`RibbonHit::confidence` is that margin times `min(a₁, a₂) / max(a₁, a₂)`. No check reads it.

**Correcting the curve.** A pass observes an offset `d̂ᵢ` at each station with a pair, and solves for the
corrections `dᵢ` that minimise

```text
Σ wᵢ ρ(dᵢ − d̂ᵢ)  +  λ0 Σ dᵢ²  +  (ℓ1/h)² Σ (Δd)ᵢ²  +  (ℓ2/h)⁴ Σ (Δ²d)ᵢ²
```

with `damping` `λ0`, `tension_px` `ℓ1`, `bending_px` `ℓ2`, the station spacing `h`, and weight 0 at a
station without a pair.
- **What passes.** A correction with the angular frequency `ω` along the curve passes at
  `1 / (1 + λ0 + ℓ1²ω² + ℓ2⁴ω⁴)`. The penalties are lengths, so the result does not depend on the
  spacing.
- **What is penalised** is the correction and not the curve, so the tracker prefers no shape. Station
  noise is held back in every pass.
- **Tension** keeps a long gap or a bare end from tilting the curve. The default of 2 px costs a
  fraction of a percent of the correction of a rotated prior.
- **Without any penalty** a gap is bridged by a straight line between the corrections at its two sides,
  and a bare end takes the correction of the last station with a pair.
- **The loss `ρ`** is Huber with a constant of 1 px. A least-squares solve is followed by up to
  `irls_iters` reweighted ones. Tukey anneals over them from the largest residual to its constant. A
  robust loss also holds back a large local error of the prior.
- **The step is shortened** where it would fold the curve. No station moves more than 0.9 of the way to
  its centre of curvature, and each segment keeps at least a tenth of its length along its old
  direction.

**Measuring an end.** The end station comes from the walls: the outermost hit whose weaker edge is at
least half the median and whose neighbour is one too, moved in by a quarter of the ribbon's width. It
never passes the middle between the two ends. Rays fan out from the middle of its chord over the half
turn that the end faces, and one exact path chooses a radius on each. The walls alone would look like
a strong rim to the rays near the chord. So the front rays, the middle third by default, must find
the end themselves.

## The ribbon tracker

`RibbonTracker` with the default config tracks the ribbon fixture of `tests/accuracy/ribbon.rs`:
- a line at 17°, an arc of radius 150 px, or a sine of amplitude 8 px and period 160 px;
- a light ribbon 8, 30 or 60 px wide, blurred by σ 0.8 or 1.5 px across the centreline and
  integrated over each pixel;
- seeded Gaussian noise of 0, 2 or 5 DN on 140 DN of contrast, quantized to 8 bits;
- a prior 2 px off the centreline and bent by a further 1 px over the ribbon's length.

The width range is half to one and a half times the ribbon's width. A cell pools every
station of 5 noisy trials.

| Quantity | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| final centre, distance from the true centreline | px | 0.0113 | 0.0869 | 0.017 / 0.13 |
| final width, minus the true width | px | 0.0214 | 0.1697 | 0.032 / 0.25 |
| refined centreline, distance from the true one | px | 0.0120 | 0.0487 | 0.018 / 0.073 |

With coupled pairing the same sweep gives the same rows to the third decimal (0.0113 /
0.0868, 0.0214 / 0.1697, 0.0120 / 0.0487): the walls snap to the same caliper edges.
`tests/accuracy/ribbon_coupled.rs` adds the hard cases on a light ribbon 8 px wide at 60 DN
contrast under 2 DN, along a line, an arc and a sine, from a prior 2 px off. Each row is
both walls' signed error over every final hit, worst over the curves:

| Case | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---:|---:|---|
| clean | 0.0025 | 0.0578 | 0.004 / 0.087 |
| clean, both stages on `Derivative::Continuous` (σ 1 px) | 0.0041 | 0.0674 | 0.0062 / 0.10 |
| width from 6 to 12 px along the curve | 0.0055 | 0.0609 | 0.0083 / 0.091 |
| a 3 px stripe 2 px outside the `+n` wall (that wall only) | 0.4557 | 0.0513 | 0.68 / 0.077 |
| no ribbon over 30 px (no hit inside the gap) | 0.0028 | 0.0579 | 0.0042 / 0.087 |
| a 1.5 px highlight inside the ribbon, off centre | 0.1730 | 0.2142 | 0.26 / 0.32 |

- **The snap uses the default derivative.** At this blur the continuous profile's walls
  are noisier, so coupled pairing refines on the stage's own caliper edges and leaves
  `Derivative::Continuous` a stage setting.
- **A merge in the derivative stays a bias.** The stripe 2 px outside a wall pulls it
  0.46 px inwards, and the highlight, whose edge lies 2 px inside the `+n` wall, biases
  the walls by −0.17 px on average with a σ of 0.21 px: the path chooses between edges and
  cannot separate them.
- **A parallel ribbon flags itself.** From a prior midway between two identical ribbons 14 px
  apart, the first pass's margin is 0.02, against 9.1 for one ribbon alone
  (`tests/ribbon.rs`).
- **Occluded profiles.** On the synthetic profiles with an occluder, with the given occlusion and the
  `+n` side off the image from station 45, the path chooses absence where every sample is
  occluded and keeps the `−n` wall alone in the one-sided stretch; the walls are within
  0.003 px of the truth away from the three stations next to each end and break, when a
  clearance of 4 px keeps the internal reversal's edge from standing in for the wall.
  Without it the reversal, as strong as the wall, pairs with the visible wall along the
  whole curve.

How to read them:
- **The worst cell is σ 1.5 px with 5 DN of noise, in every row.** Without noise, every bias
  is under 0.011 px and every spread under 0.016 px, at every width.
- **The refined centreline is quieter than the final centres.** A final centre is one
  station's pair; the curve is the regularised solve over all of them.
- **On the arc, the curve sits up to 0.01 px towards the centre of curvature.** A tracking
  strip averages lines up to 2 px either side of its station, and on a bend a straight
  strip reads the centre towards the concave side ([limitations](../ribbon.md#limitations)).
  On a 50 px ribbon along the same arc, a tracking `half_width` of 0 instead of 2 takes the
  curve's mean offset from 0.010 to 0.004 px.

### Ribbon ends

`tests/accuracy/ribbon_cap.rs` measures ends of a light ribbon 20 px wide, 140 DN on 40 DN,
blurred by σ 1 px, with the ribbon's axis at 0°, 17° and 108° and two sub-pixel phases,
clean and under 5 DN of noise (5 trials). Every rim point is scored by its exact signed
distance from the end's outline, positive outside the ribbon; a cell pools a sweep cell's
points, and each row is the worst cell. The capper rows start from the walls' exact
points on the chord; the tracker row starts from a prior 2 px off that runs 10 px past
both ends of a ribbon 160 px long.

| End | Worst \|bias\| (px) | Worst σ (px) | Envelope (bias / σ) | Worst point (px) / bound |
|---|---:|---:|---|---|
| half disc | 0.0403 | 0.0587 | 0.061 / 0.089 | 0.125 / 0.19 |
| square, half a half chord past the chord | 0.0518 | 0.2625 | 0.078 / 0.40 | 1.03 / 1.6 |
| cut at 20° | 0.0723 | 0.3160 | 0.11 / 0.48 | 1.55 / 2.3 |
| half disc, one side off the image (points with evidence) | 0.0418 | 0.0642 | 0.063 / 0.097 | 0.26 / 0.4 |
| square, with a step 30 DN darker 4 px beyond it | 0.0498 | 0.2618 | 0.075 / 0.40 | 1.03 / 1.6 |
| tracker, a half disc at one end and a square end at the other | 0.0505 | 0.2218 | 0.076 / 0.34 | 1.06 / 1.6 |

- **A square end's spread is its corners.** The blur rounds a corner, and the rim cuts
  across it: the worst points, 1–1.5 px, are there. Along the end's straight part and on
  a half disc the rim is within a few hundredths of a pixel.
- **An end off the image is measured over what is left.** The points without evidence
  form one run at the side off the image, at most 23 of the 61 rays (bounded at 30), and
  the points with evidence sit as well as on a whole end.
- **A missing end is not measured.** With no end within two half chords, from a prior
  stopping 30 px short of it, or with the ribbon running off the image about 25 px past the
  end station, the end is `Open` or `Unobserved`: the front rays, which the walls cannot
  reach, find nothing (`tests/ribbon_cap.rs`, and the capper's unit tests at 16, 20 and
  30 px from the image's edge).
- **A noise pair past the end does not move the end.** Under 25 DN of noise and a caliper
  threshold of 5, the final stage's last hit can pair noise 8–10 px past a square end;
  the measured end station stays inside the ribbon, and its rim's median distance from
  the outline is 0.2–0.3 px (`tests/ribbon_cap.rs`).

### End placement on synthetic sequences

A 20 px stripe on a textured background ends in a half disc, a square
cut or a 30° cut. The table compares the default `RibbonCapper` starting at
the labelled wall endpoints with starting 5 px back along both walls.
Each row uses one generated frame (seed 86), the visibility mask and a
known heading. This isolates end measurement from wall tracking.

| End | At labelled endpoints | 5 px back | Mean radial error (px) | σ (px) | Max absolute error (px) |
|---|---|---|---:|---:|---:|
| Half disc | 59/59 | 59/59 | +0.106 | 0.106 | 0.305 |
| Square | Weak | 59/59 | −0.030 | 0.322 | 1.263 |
| 30° cut | Weak | 59/59 | +0.067 | 0.344 | 1.263 |
| Half disc beyond the frame | Unobserved | Unobserved | — | — | — |
| Half disc with a dark edge beyond it | 59/59 | 59/59 | +0.106 | 0.106 | 0.305 |

Errors use the 5 px placement and only interior rays with evidence. Positive
means beyond the first crossing of the outline. The two fixed anchors are
excluded. A rejection leaves all 59 interior rays unmeasured.

At the labelled endpoints both complete half discs have mean error +0.024 px
and σ 0.060 px. For straight cuts the chord coincides with the end, leaving
no forward distance to the edge along interior rays. Setting the anchors
back gives the detector space to locate the transition. These two placements
illustrate the trade-off on this geometry. The preferred distance depends on
the width, shape and available image support.

## Ribbon tracking: convergence

The basins are pinned by `tests/ribbon.rs`, which fails if one shrinks by more than 10%.

**The fixtures.** The arc (R = 150 px, 210 px long) and a sine (amplitude 12 px, period
160 px, 253 px long), each with a ribbon 30 px wide, blurred by σ 1.2 px, under 2 DN of
noise. They are tracked with the default config, except that `min_width` is 20 px.

**The perturbations.** The prior is the true centreline from 15 px in from each end,
moved off it by one of the perturbations below.

**Converging** means that after the default 3 passes every refined station is within
0.1 px of the true centreline. A basin is the largest perturbation that converges.

| Perturbation of the prior | Arc | Sine |
|---|---:|---:|
| translation along the normal, either way | 15.0 px | 15.0 px |
| rotation about its midpoint | 21.0° | 15.9° |
| a sine of wavelength `L/2` along the normal (105 and 126 px) | 7.2 px | 12.8 px |
| a sine of wavelength `L/4` (53 and 63 px) | 3.3 px | 4.1 px |
| a Gaussian bump at the middle, σ 5 px of arc | 0.91 px | 0.69 px |
| a Gaussian bump, σ 15 px | 15.5 px | 16.4 px |
| 5 px of translation, plus a rotation | 16.9° | 16.3° |
| 5 px of translation, plus a bump of σ 15 px | 10.3 px | 10.0 px |

How to read it:
- **A translation converges up to the tracking reach, `track.max_offset`.** Beyond it, every
  station is rejected: with `Offset`, then with `NoPair` once a strip holds only one of
  the ribbon's edges, then with `Caliper(NoEdge)`. At no translation tried, up to 80 px,
  does a station take anything but the ribbon for a hit.
- **A rotation converges well beyond the reach at the ends.** 21° moves the arc's ends by
  38 px. A rotation is a straight correction, which the bending penalty does not resist,
  so the stations within reach carry the rest.
- **Local error is what the bending length decides.** A bump 5 px wide converges only
  below 1 px.
- **Past a rotation's or a sine's basin, the stations left off the ribbon are at the curve's
  ends;** past a bump's, they are at the bump.

### The bending length

The local-deformation basins on the arc, and the noise the refined centreline keeps on a
straight ribbon 30 px wide whose prior is 2 px off and bent by a further 1 px, averaged over
8 seeds, as measured by `measure_the_bending_length` in
[`basins.rs` of 0.5.0](https://github.com/VitalyVorobyev/vision-metrology/blob/v0.5.0/crates/vision-metrology/tests/bead/basins.rs):

| `bending_px` | Bump σ 5 px | Bump σ 15 px | Sine at `L/4` | Coarsest polygon | Curve rms / max, 2 DN | Curve rms / max, 5 DN |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 0.22 px | 3.0 px | 0.62 px | a vertex every 14 px | 0.009 / 0.023 px | 0.021 / 0.049 px |
| 4 (default) | 0.91 px | 15.5 px | 3.3 px | every 17 px | 0.011 / 0.027 px | 0.028 / 0.064 px |
| 3 | 2.0 px | 15.5 px | 9.6 px | every 32 px | 0.013 / 0.030 px | 0.030 / 0.071 px |
| 2 | 13.2 px | 15.5 px | 10.5 px | its two ends | 0.014 / 0.033 px | 0.034 / 0.079 px |

- **A shorter bending length widens every local basin and lets more noise into the curve.**
  The noise columns do not change with more passes, because the curve converges in fewer.
- **More passes help little.** With 6 passes instead of 3, no basin widens by more than
  1.7 px, except that `bending_px` 2 then converges from a bump of σ 15 px as tall as
  24 px, beyond the reach.
- **A schedule that shortens the bending length from call to call pays only with more
  passes.** It was tried by feeding each result to the next call as its prior.
  - 8, 4 and 2 px with one pass each lets in the noise of 3 px, but its local basins are
    no wider than those of a fixed 3 px over the same 3 passes, and some narrower.
  - With two passes each, every basin is wider than a fixed 3 px over the same 6 passes,
    at the same noise; it converges even from the polygon of the arc's two ends.

## Real data: ribbon tracking on DamSegment cracks

A crack in concrete is a dark line a few pixels wide, with rough walls, in a textured
surface. Cracks test whether the tracker locks onto a real curvilinear structure from a
perturbed prior and follows it. The data is DamSegment, by V. Gharehbaghi, C. R. Bennett,
R. Lequesne, H. Zhao and J. Li: Mendeley Data,
[doi:10.17632/z5z6gtt5t4.1](https://doi.org/10.17632/z5z6gtt5t4.1), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It holds 1500 photographs of
concrete, 640×640, in Easy, Medium and Hard sets of 500, with hand-drawn crack masks.

**The reference.** Each crack mask is skeletonised and split at its junctions into
non-branching paths of at least 80 px: 8680 paths (995, 2793 and 4892 per set). The
reference width is the mask's, `2·EDT − 1`. The masks are rasterised polygons, about
twice as wide as the dark line, and their centreline lies a pixel or two from it. The
reference is pixel-level, so these numbers measure robustness, not subpixel accuracy:
the synthetic rows above measure that.

**The runs.** Each path is tracked from itself and from 22 perturbations of it, 199,640
calls in all:
- translations of 1 to 12 px;
- rotations that move its ends by 2 to 12 px;
- a sine of wavelength `L/2` with an amplitude of 1 to 6 px;
- a Gaussian bump, σ 10 px, 2 to 12 px high;
- Douglas–Peucker polygons of 10 and 6 vertices;
- a quarter of its length cut off one end.

The image is BT.601 luma. The config is the default, except:
- `polarity` dark;
- a width range of `max(2, w/4)` to `2w` for a mask width `w`;
- a reach (`track.max_offset`) of 8 px and a `spacing` of 2 px;
- a `threshold` of 3;
- no obliquity gate in the final stage.

**What counts.** A station is *on the crack* within half the mask's width of its
centreline, plus 1 px. A call is *locked* when 90% of its stations are on the crack. It is
*converged* when 90% lie within 1 px of the curve tracked from the unperturbed path, a
test that needs no annotation.

From the 18 perturbations within the reach (displacements up to 8 px, the polygons and the
truncation). In brackets: 90% bootstrap intervals over images, because the cracks of one
image share its light and texture:

| Set | Paths | Centre from the mask's centreline, median / p95 | Support | Width, measured / mask | Locked from the path itself | Locked | Converged | Time per call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Easy | 995 | 1.59 / 5.69 px | 91% (91–92) | 6.3 / 10.9 px | 91% (90–93) | 87% (85–88) | 62% (60–64) | 0.45 ms |
| Medium | 2793 | 1.74 / 5.02 px | 90% (90–91) | 4.8 / 9.5 px | 92% (91–93) | 88% (87–89) | 74% (73–75) | 0.34 ms |
| Hard | 4892 | 1.33 / 4.09 px | 86% (85–87) | 3.9 / 6.6 px | 89% (88–90) | 83% (82–84) | 82% (81–83) | 0.23 ms |
| all | 8680 | 1.51 / 4.78 px | 88% (87–89) | 4.4 / 8.2 px | 90% (89–91) | 85% (84–86) | 77% (76–78) | 0.27 ms |

The basin, over all three sets. The last column counts the calls that did not lock but
still report a support of at least 0.5:

| Perturbation of the prior | Prior on the crack | Locked | Converged | Not locked, support ≥ 0.5 |
|---|---:|---:|---:|---:|
| translation, 2 px | 99% | 89% | 82% | 10% |
| translation, 4 px | 45% | 87% | 69% | 12% |
| translation, 6 px | 7% | 78% | 54% | 20% |
| translation, 8 px (the reach) | 1% | 51% | 29% | 42% |
| translation, 10 px | 0% | 21% | 10% | 55% |
| translation, 12 px | 0% | 6% | 2% | 51% |
| rotation, ends moved 8 px | 6% | 72% | 48% | 26% |
| rotation, ends moved 12 px | 1% | 28% | 12% | 67% |
| sine, amplitude 6 px | 14% | 83% | 57% | 16% |
| bump, 8 px high | 31% | 85% | 80% | 14% |
| bump, 12 px high | 15% | 62% | 50% | 35% |
| polygon of 6 vertices | 97% | 90% | 88% | 9% |

Against scikit-image's `active_contour`, on 120 of the paths (40 per set) from the same
priors within the reach. The snake is open, with free ends, `w_line = −1` and
scikit-image's other defaults, on the luma smoothed by a Gaussian of σ 3 px:

| Method | Centre, median / p95 | On the crack | Locked | Converged | Time per call |
|---|---:|---:|---:|---:|---:|
| `RibbonTracker` | 1.37 / 4.78 px | 96% | 86% | 76% | 0.31 ms |
| `active_contour` | 1.56 / 13.18 px | 82% | 64% | 92% | 523 ms |

How to read them:
- **The reference is good to about 1.5 px.** From the path itself, the tracked curve sits
  a median 1.46 px from the mask's centreline. That includes an offset of 0.6 px in +y and
  none in x, roughly uniform over the image. On a synthetic line the same config reads
  the centre exactly, so the offset is the annotation's registration or the cracks'
  lighting, not the tracker. The 10% of paths that do not lock even from themselves are
  mostly narrow masks: in the ones inspected, the tracker sits on the dark line and the
  mask's centreline runs beside it. The masks are about twice as wide as the dark line
  the tracker measures, so the width column is a sanity check, not an error.
- **The tracker locks to about its reach, but where exactly it ends depends on the prior.**
  - Locked stays at 87% from a 4 px translation and 78% from 6 px, and falls past the
    8 px reach.
  - Converged falls faster. From 4 px off, 69% of calls end within 1 px of the curve
    tracked from the path itself.
  - A strip on rough concrete can hold more than one dark pair, and the score favours the
    pair nearer the station, so the prior decides between them.
  - Three passes almost never bring every station's correction under `tol` on a rough
    crack: 99.9% of calls stop on `PassLimit`. On a subset of 387 paths, 6 or 10 passes
    raise converged by 6 to 12 points and lower locked by 2 to 3.
  - The corrections shrink from pass to pass, then level off:
    [when the loop stops](#when-the-tracking-loop-stops).
- **Failure is mostly silent.** 91% of the calls that do not lock still report a support
  of at least 0.5: a median of 0.84, against 0.94 for a call that locked. Neither
  support, `center_rms` nor `longest_gap` tells the two apart well.
  - Nor do the final stage's `confidence` or a `min_margin`. Over 5400 calls on 300 paths,
    the chance that a locked call scores better than one that did not (the AUC) is 0.71
    for support, 0.68 for the longest gap, 0.59 for `center_rms` and 0.48 for the
    median `confidence`. With a `min_margin` of 0.1 to 0.3, it is 0.66 to 0.68 for
    support, and one more call in a hundred locks.
  - A support threshold that keeps 90% of the locked calls still passes 65% of those
    that did not lock.
  - Beyond the reach, the tracker takes the next dark structure for the crack: a pit, a
    shadow, a parallel crack. It measures that structure as it would the ribbon.
  - The synthetic fixtures have nothing beyond the reach to lock onto. On a textured
    surface, keep the prior within the reach, or check the result some other way.
- **The library's defaults for the final stage suit clean edges, not rough ones.** With
  the default threshold of 5 and the final stage's obliquity gate of 30°, support falls
  from 88% to 55%, while locked and converged do not change: the final stage only
  measures. Most of the lost
  stations are `NoPair`, where one edge of the pair fails the obliquity gate: a rough
  crack wall's gradient direction is not a reliable test. Most of the rest are
  `Caliper(NoEdge)`, below the threshold.
- **`active_contour`** converges more consistently, 92%, and from further: 45% of its calls
  lock from a 10 px translation, against 21%.
  - Its free ends slide along the crack and past it, in some calls off the image, so only
    64% of its calls stay on the crack.
  - It takes 523 ms per call, median: up to 2500 iterations on one core.
- **Speed.** A call takes 0.27 ms, median, and 0.89 ms at p95, through the Python bindings.
  That is 4.2 µs per station, for a median of 64 stations, each measured in 3 tracking
  passes and the final stage.

The dataset is not distributed with this repository.
[`tools/ribbon_eval/README.md`](../../tools/ribbon_eval/README.md) downloads it and reproduces the
numbers.

### When the tracking loop stops

The loop ends as `Converged` after a pass whose largest correction is below `tol`, 0.05 px.
The alternative measured here ends it when the pass's **rms** correction is below
`max(tol_px, tol_rel · residual rms)`. The residual rms is the scatter of the stations'
observed centres about the solved curve. The data is the dev split of DamSegment: 897
paths on 385 images, 16,146 calls from the priors within the reach, with the config above.

A rule had to meet two conditions with both pairings:
- of the calls it stops as `Converged` before the tenth pass, 95% end within a quarter of
  their scatter of their own curve after 10 passes (rms over the stations);
- its lock rate is at most one point below that of 10 passes.

**No `tol_rel` meets them.** With up to 10 passes, and 90% bootstrap intervals over images:

| Pairing | Stop when | Converged | Mean passes | Within a quarter of the scatter | Difference / scatter, p95 | Locked, against 10 passes |
|---|---|---:|---:|---:|---:|---:|
| per station | largest < 0.05 px (the library) | 10% | 9.8 | 86% (81–90) | 0.36 | +0.0 points |
| per station | rms, 0.01 px, `tol_rel` 0.02 | 3% | 10.0 | 98% (96–99) | 0.21 | +0.0 |
| per station | rms, 0.05 px, `tol_rel` 0.1 | 71% | 7.3 | 64% (63–66) | 0.53 | +0.8 |
| per station | rms, 0.05 px, `tol_rel` 0.25 | 99% | 4.1 | 12% (12–13) | 0.82 | +2.4 |
| coupled | largest < 0.05 px (the library) | 15% | 9.7 | 76% (73–80) | 0.48 | +0.0 |
| coupled | rms, 0.01 px, `tol_rel` 0.02 | 3% | 9.9 | 94% (91–97) | 0.27 | +0.0 |
| coupled | rms, 0.05 px, `tol_rel` 0.1 | 42% | 8.4 | 27% (25–29) | 0.84 | +0.1 |
| coupled | rms, 0.05 px, `tol_rel` 0.25 | 64% | 6.9 | 9% (8–10) | 0.99 | +0.4 |

- **A small correction does not mean little is left to correct.** The corrections have a
  long tail, and a curve's remaining way is several of them. Between the third and the
  tenth pass, the median rms correction falls from 0.24 to 0.08 px per station and from
  0.18 to 0.10 px coupled.
- **Ten passes do not reach a fixed point.** One pass earlier, 89% of the per-station
  curves are within a quarter of the scatter of the tenth, and 41% of the coupled ones. In
  40% of the coupled calls the eighth curve is nearer the tenth than the ninth is: the
  curve moves back and forth. So the first condition is strict, above all for coupled
  pairing, and the library's own rule does not meet it either.
- **The bar decides the result.** At half the scatter instead of a quarter, `tol_px` 0.01
  with `tol_rel` 0.1 would qualify: 96% within it with both pairings, no locks lost, and the
  synthetic basins whole. Within the default 3 passes that rule stops 3% of the calls per
  station and none coupled.
- **The lock rate does not limit the rule.** It falls as passes are added, from 85.3%
  after 3 to 81.5% after 10 per station and from 88.9% to 88.1% coupled, so stopping early
  costs no locks on average.
- **The rms hides a local error.** On the [synthetic basins](#ribbon-tracking-convergence),
  the rule with `tol_px` 0.05 shrinks the basin of the 5 px bump from 0.91 to 0.62 px on
  the arc and from 0.69 to 0.22 px on the sine, whatever `tol_rel` is: a few stations'
  correction is small in the rms over all of them. They stay whole at `tol_px` 0.01 with
  `tol_rel` up to 0.5, and shrink at 0.015. The accuracy rows stay inside their envelopes
  at the three settings tried: 0.05 px with `tol_rel` 0 and 0.25, and 0.01 px with 0.25.

**`Converged` does not mean that the tracker is on the right line.** It says that the curve
stopped moving, and a curve on the wrong line stops too:

| Pairing | Stop when | Locked, of `Converged` | Locked, of `PassLimit` | Difference, points |
|---|---|---:|---:|---:|
| per station | largest < 0.05 px (the library) | 88.9% (85–93) | 80.7% (79–83) | +8 (+4 to +12) |
| per station | rms, 0.05 px, `tol_rel` 0.1 | 84.7% (83–87) | 76.4% (73–80) | +8 (+5 to +11) |
| coupled | largest < 0.05 px (the library) | 90.3% (87–93) | 87.9% (86–90) | +2 (−1 to +5) |
| coupled | rms, 0.05 px, `tol_rel` 0.1 | 89.1% (87–91) | 87.8% (86–90) | +1 (−1 to +4) |

- Per station the two are weakly related; with coupled pairing no relation shows. With the
  library's rule one `Converged` call in nine per station, and one in ten coupled, is not
  locked, and most of those report a support of at least 0.5 (94% and 86%).
- With the default 3 passes the library's rule stops 1 of the 16,146 calls per station and
  4 coupled, so there `Converged` says nothing about cracks either way.

The test split has not been run, because no setting was chosen. The reference is each
call's own later curve and the lock is judged against pixel-level masks, so none of this
measures accuracy, and cracks are rougher than most ribbons. `tools/ribbon_eval/stop_rule.py`
reproduces the tables.

## Finding a ribbon without a prior, and choosing both walls

Two offline evaluations on DamSegment cracks. Methods and full tables are in
[`tools/ribbon_eval/README.md`](../../tools/ribbon_eval/README.md#results).

- **Acquisition:** a detected path seeds the tracker about as well as the truth does, so a
  ridge detector's sub-pixel output adds nothing. The open problem is choosing the ribbon
  among other lines.
- **Coupled pairing** locks
  more often and accepts fewer wrong locks at equal coverage. Its margin does not separate
  the wrong locks that remain (AUC about 0.5).
