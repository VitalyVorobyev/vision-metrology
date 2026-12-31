# Operators on reduced photographs

How the operators behave on real texture when the same scene moves by a known fraction of a
pixel. A photograph is reduced 4 or 8 times by averaging, from 16 different starting offsets,
so any two reductions are shifted by an exactly known amount. The method, the settings and the
definition of every number are in the [tool's README](../../tools/decimation_eval/README.md).

## What it shows

- **A parabola along each axis misplaces a correlation peak that is elongated obliquely.** With
  it, matches have a bias amplitude of 0.05–0.06 px on photographs of parts and 0.10 px on the
  fundus, and 1–6% of them are more than 0.5 px off.
- **`corr::find` and `displacement` fit the grey values instead, and have 0.005 px** or less on 16
  new photographs of parts, upright and turned. The gross errors that are left are
  [other places that the search took](#correlation-before-and-after).
- **The default Lucas–Kanade mode of `displacement` never had the bias:** 0.007 px on parts and
  0.003 px on the fundus. On parts 2.3% (0.0–5.6) of its shifts are gross errors, from 3 of 17
  photographs.
- **Calipers behave as on synthetic edges.** The default has an amplitude of 0.005 px on clean
  edges and 0.009 px on crowded ones. `Derivative::Continuous` at σ 2.5 px has 0.000 px, with a p90
  of 0.005. On the crowded edges of the fundus 1.5–3.4% of the readings are gross errors, except
  for `MidpointCrossing`, which has 0.1% and gives no reading at 40% of them.
- **`ShapeMatcher` is accurate where the patch has enough edges,** with 0.006–0.012 px, and has 9–10%
  gross errors on the fundus. On its 12 development photographs these come from models of few
  points:

  | Model points | under 40 | 40–79 | 80–159 | 160 and more |
  |---|---:|---:|---:|---:|
  | Patches | 3 | 11 | 14 | 39 |
  | Gross errors | 44% (0–87) | 21% (5–45) | 10% (0–25) | 0% |

  The 34 patches of parts with 160 points and more have none either. So the direction is clear,
  while the shares of the small models rest on few patches. The score does not show the error: its
  median is 0.98 for the wrong matches and 0.96 for the others.
- **`TranslationEstimator` has 0.007 to 0.008 px on parts and 0.005 px on the fundus**, at noises of 0 to 3 grey levels, on the
  [development photographs](#masked-registration-before-and-after). Of 59 660 accepted shifts none is a gross
  error. It gives no result on 16% of the tries on parts and 23% on the fundus, nearly always as `Ambiguous`.
- **Undersampling at least doubles the bias of many operators.** Without a lens blur, on parts and
  without noise, the default caliper goes from 0.006 to 0.013 px and the straight `EdgeTracker` from 0.012 to 0.076 px.

## Compared with synthetic images

The [accuracy tables](../performance.md#accuracy-envelopes) give the worst bias of a sweep, the
photographs the median over photographs and the 90th percentile over places, so only large
differences mean something. *Drawn* scenes go through the same code as the photographs.

| Operator | Synthetic, worst bias | Drawn | Parts (p90) | Fundus |
|---|---:|---:|---:|---:|
| `Caliper`, default, clean edge | 0.026 | 0.005 | 0.005 (0.028) | 0.001 |
| `displacement`, Lucas–Kanade | 0.006 | 0.002 | 0.007 (0.011) | 0.003 |
| `displacement`, `Refine::None` | 0.006, oblique texture 0.24 | 0.002 | 0.005 (0.022) * | 0.005 * |
| `corr::find` | 0.011 | 0.001 | 0.005 (0.007) * | 0.002 * |
| `ShapeMatcher`, position | **0.003** | 0.008 | **0.012** (0.026) | **0.007** |
| `TranslationEstimator` | 0.010 | – | 0.007 † | 0.005 † |

\* Parts from the 16 new photographs, the fundus from the 12 of its development split. † The development split,
reduced 4 and 8 times, box and `lens`.

Some drawn patches hold little but smooth texture, on which `ShapeMatcher` has 14–15% gross errors.

## Correlation before and after

*Before* is one parabola per axis, which corrmatch returned up to 0.3. *After* is what the library does:
`corr::find` takes the peak of a quadratic surface through the 3×3 scores and then three steps of
Lucas–Kanade, with the angle when it is searched. `Refine::None` fits the surface twice. Reduced 4
times, `lens`, noise of 1 grey level.

The method was chosen on the development photographs. The new ones are
`commons-parts-2`, registered before anything was measured on them, and run once. Amplitudes
compare the places that are usable in both states.

| New photographs: 16 of parts, 96 patches | Before | After | Usable patches |
|---|---:|---:|---:|
| `corr::find`: amplitude, px | 0.062 (0.047–0.091) | 0.005 (0.004–0.005) | 92 → 94 |
| p90 | 0.145 | 0.007 | |
| gross % | 1.9 (0.3–4.0) | 0.8 (0.0–2.3) | |
| `corr::find`, turned: distance, px | 0.101 (0.083–0.131) | 0.004 (0.003–0.005) | 384 searches |
| angle, degrees | 0.142 (0.117–0.181) | 0.005 (0.004–0.007) | |
| gross % | 4.4 (1.8–7.6) | 1.8 (0.3–3.6) | |
| `displacement`, `Refine::None`: amplitude, px | 0.075 (0.068–0.089) | 0.004 (0.003–0.006) | 85 → 93 |
| gross % | 4.9 (2.2–8.1) | 1.7 (0.0–4.7) | |
| `displacement`, Lucas–Kanade: amplitude, px | 0.005 (0.004–0.006) | 0.005 (0.004–0.006) | 92 → 93 |
| gross % | 2.0 (0.0–4.9) | 1.7 (0.0–4.7) | |

| Development photographs, `corr::find` | Before | After | Usable patches |
|---|---:|---:|---:|
| 7 of parts, 42 patches: amplitude, px | 0.048 (0.034–0.062) | 0.006 (0.006–0.008) | 42 → 42 |
| gross %, upright and turned | 0.6 and 4.2 | 0.0 and 0.0 | |
| 12 of the fundus, 70 patches: amplitude, px | 0.077 (0.044–0.117) | 0.002 (0.000–0.005) | 61 → 70 |
| gross %, upright and turned | 5.0 and 4.3 | 0.0 and 0.0 | |

- **What is left are places that the search took wrongly.** All 11 gross errors of the upright
  search are on two patches of one photograph, a lens barrel with ribs, and lie one rib away. The 7
  of the turned search are 1.7 to 11.7 px off, and were wrong before. The refinement moves a match
  by about 1 px at most and cannot repair these. In the tables above no patch of `corr::find` has
  more gross errors than before. At a noise of 3 grey levels one development patch and one drawn
  patch have one, and had none.
- **`displacement` got a few gross errors** on one patch of a typewriter, reduced 8 times: 6 before
  and 8 after with Lucas–Kanade, 10 and 14 without. Its texture has a contrast of 4 grey levels
  and hardly any along x. It is a real loss on that patch: over 300 draws of the noise the share grows
  from 43 to 52% with Lucas–Kanade, whose three steps are too few there, and from 74 to 94% without.
- **Both now say when the image does not fix the place.** `displacement` has the status `NotFixed`
  and a match `fixed: false` where a standard deviation is over 0.15 px. The limit was chosen on
  the development split and then run on `commons-parts-2`. That was run a second time, with the
  limit unchanged, after the error of the interpolation was added to the covariance:

  | `displacement`, Lucas–Kanade | development, 18,810 tries | `commons-parts-2`, 17,280 tries |
  |---|---|---|
  | accepted and more than 0.5 px off, before → after | 98 → 12 | 224 → 114 |
  | `NotFixed` | 555 | 167 |
  | of these less than 0.1 px off | 111 | 23 |

  The 114 are all on the lens barrel with ribs, and the 12 on a façade: a place that the search took
  wrongly has a small standard deviation. The typewriter and two more patches have none left. Of the
  matches of `corr::find` 0.1 to 1.3% are not fixed.
- **The stated standard deviation is that of the noise and the interpolation.** The errors of
  `displacement` are 0.9 to 1.0 times as large on the development photographs, and 0.7 to 0.9 times
  on `commons-parts-2`. The ratio is smallest without noise.
- **Texture in one direction** fixes the pose across it only. On drawn stripes and edges the
  error across is at most 0.03 px, against 0.33 before. Along them the position was arbitrary
  before and still is, at a high score.
- **Without a lens blur** the amplitude of `corr::find` is 0.008 px, and was 0.098.

## Masked registration, before and after

*Before* is `TranslationEstimator` of 0.5.0, which read the current image with bilinear weights and took the slopes from it.
*After* is what the library does: [slopes of the previous image, four points](registration.md#bias-over-the-subpixel-phase).
The 7 photographs of parts and 12 of the fundus of the development split, reduced 4 and 8 times, box and `lens`. The masks
hold in both images. The error is the distance to the known shift: its 95th percentile over the accepted tries, in px.

| Photographs, mask | Noise | Accepted % | Amplitude | p95 | Over 0.5 px off |
|---|---:|---:|---:|---:|---:|
| Parts, none | 0 | 59 → 84 | 0.021 → 0.008 | 0.101 → 0.027 | 14 → 0 |
| | 1 | 63 → 84 | 0.013 → 0.007 | 0.089 → 0.026 | 8 → 0 |
| | 3 | 70 → 84 | 0.020 → 0.008 | 0.097 → 0.027 | 12 → 0 |
| Fundus, none | 0 | 53 → 77 | 0.010 → 0.005 | 0.071 → 0.013 | 0 → 0 |
| | 1 | 74 → 77 | 0.023 → 0.005 | 0.125 → 0.018 | 5 → 0 |
| | 3 | 59 → 76 | 0.079 → 0.005 | 0.795 → 0.053 | 543 → 0 |
| Parts, blobs | 3 | 70 → 84 | 0.019 → 0.009 | 0.103 → 0.032 | 11 → 0 |
| Parts, strips | 3 | 69 → 82 | 0.020 → 0.011 | 0.107 → 0.046 | 12 → 0 |
| Parts, 1% dead pixels | 3 | 70 → 84 | 0.018 → 0.009 | 0.099 → 0.030 | 13 → 0 |
| Fundus, blobs | 3 | 58 → 75 | 0.072 → 0.006 | 0.805 → 0.063 | 529 → 0 |
| Fundus, strips | 3 | 58 → 75 | 0.073 → 0.009 | 0.799 → 0.084 | 548 → 0 |
| Fundus, 1% dead pixels | 3 | 59 → 76 | 0.084 → 0.007 | 0.795 → 0.060 | 539 → 0 |
| Parts, 10% dead pixels, 6 photographs | 3 | 64 → 76 | 0.013 → 0.019 | 0.258 → 0.072 | 40 → 6 |
| Fundus, 10% dead pixels, 6 photographs | 3 | 48 → 68 | 0.067 → 0.013 | 0.903 → 0.143 | 261 → 0 |

- **More tries are accepted, because the quadrants agree:** the regional check rejected 4391 of the 75 240 before, and rejects 183.
  Refinements that failed fell from 8526 to none. `Ambiguous` did not change: it comes from the search.
- **With 10% of dead pixels the median amplitude on parts is larger than before**, also on the patches that both
  states register: 0.018 against 0.013 px. Nearly every pixel is then next to a
  dead one and is read with two points. The worst errors are still smaller.
- **The stated deviation is right on noisy images only:** the errors are 0.7 to 1.2 times as large at a noise of 3, and 1.6 to 1.7
  times without noise, when interpolation is all that is left. Before, they were 3 to 18 times as large.

## Tables

- The README defines [the numbers](../../tools/decimation_eval/README.md#numbers). Brackets hold the
  95% interval over photographs. 0.000 means that no amplitude was detectable.
- **The rows *one parabola per axis* and *TranslationEstimator of 0.5.0* are not the library any more**: see
  above. The test photographs were run once, with them.
  The `ShapeMatcher` rows are from a second run, after a change that no photograph of this set was used for.
- The amplitude needs 12 good readings of a place. On the fundus 27 of 198 patches have too few for
  `corr.find`, and 116 for `TranslationEstimator` of 0.5.0.
- **Finding**: `bias` is an amplitude above 0.02 px, `gross` a share above 1%, at `lens` and a noise
  of 1 grey level, reduced 4 or 8 times. With a question mark the interval reaches below the limit.

Parts are 17 test photographs, the fundus is 33 and the drawn scenes are 6. Reduced 4 times, parts have
199 clean and 200 crowded edges, 156 pairs, 94 lines, 22 circles in 5 photographs and 102 patches;
the fundus has 396 and 396 edges, 92 pairs and 198 patches. Each place is
measured 16 times, and the shift operators compare 15 reductions with the first.

### Reduced 4 times, lens, noise of 1 grey level

| Operator | Parts: amplitude | p90 | gross % | Fundus: amplitude | gross % | Drawn: amplitude | gross % | Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean edge: gradient peak, parabola (default) | 0.005 (0.003–0.013) | 0.028 | 0.0 (0.0–0.0) | 0.001 (0.000–0.002) | 0.0 (0.0–0.0) | 0.005 | 0.8 |  |
| clean edge: gradient peak, log-parabola | 0.005 (0.004–0.014) | 0.027 | 0.0 (0.0–0.0) | 0.001 (0.000–0.002) | 0.0 (0.0–0.0) | 0.005 | 0.8 |  |
| clean edge: gradient peak, centroid of radius 2 | 0.004 (0.003–0.005) | 0.015 | 0.1 (0.0–0.3) | 0.000 (0.000–0.002) | 0.2 (0.0–0.4) | 0.003 | 2.2 |  |
| clean edge: gradient peak, continuous, sigma 1 | 0.003 (0.001–0.006) | 0.015 | 0.1 (0.0–0.3) | 0.003 (0.000–0.005) | 0.0 (0.0–0.0) | 0.004 | 3.0 |  |
| clean edge: gradient peak, continuous, sigma 2.5 | 0.000 (0.000–0.002) | 0.005 | 0.0 (0.0–0.0) | 0.000 (0.000–0.001) | 0.0 (0.0–0.0) | 0.001 | 0.0 |  |
| clean edge: half contrast | 0.003 (0.002–0.007) | 0.013 | 0.0 (0.0–0.0) | 0.000 (0.000–0.000) | 0.0 (0.0–0.0) | 0.004 | 0.3 |  |
| clean edge: midpoint crossing | 0.003 (0.002–0.007) | 0.014 | 0.0 (0.0–0.0) | 0.000 (0.000–0.000) | 0.0 (0.0–0.0) | 0.002 | 0.0 |  |
| clean edge: baseline: centroid of the gradient | 0.006 (0.004–0.010) | 0.034 | 0.2 (0.0–0.5) | 0.000 (0.000–0.004) | 0.0 (0.0–0.0) | 0.000 | 3.7 |  |
| crowded edge: gradient peak, parabola (default) | 0.009 (0.004–0.014) | 0.035 | 0.2 (0.0–0.5) | 0.005 (0.003–0.009) | 2.4 (1.6–3.4) | 0.013 | 0.3 | fundus: gross |
| crowded edge: gradient peak, log-parabola | 0.010 (0.004–0.016) | 0.034 | 0.2 (0.0–0.5) | 0.006 (0.003–0.009) | 2.4 (1.6–3.4) | 0.012 | 0.3 | fundus: gross |
| crowded edge: gradient peak, centroid of radius 2 | 0.004 (0.002–0.005) | 0.023 | 0.4 (0.0–0.9) | 0.003 (0.001–0.007) | 2.5 (1.7–3.4) | 0.007 | 9.2 | fundus: gross |
| crowded edge: gradient peak, continuous, sigma 1 | 0.004 (0.001–0.007) | 0.018 | 0.3 (0.0–0.7) | 0.006 (0.000–0.008) | 3.4 (2.4–4.5) | 0.006 | 5.3 | fundus: gross |
| crowded edge: gradient peak, continuous, sigma 2.5 | 0.000 (0.000–0.001) | 0.005 | 0.1 (0.0–0.2) | 0.000 (0.000–0.004) | 1.9 (1.0–2.9) | 0.000 | 0.0 | fundus: gross? |
| crowded edge: half contrast | 0.004 (0.003–0.010) | 0.026 | 0.1 (0.0–0.3) | 0.003 (0.000–0.007) | 1.5 (0.9–2.0) | 0.004 | 0.0 | fundus: gross? |
| crowded edge: midpoint crossing | 0.006 (0.001–0.013) | 0.028 | 0.3 (0.0–0.7) | 0.007 (0.000–0.009) | 0.1 (0.0–0.2) | 0.006 | 0.0 |  |
| crowded edge: baseline: centroid of the gradient | 0.011 (0.005–0.021) | 0.055 | 0.8 (0.2–1.4) | 0.007 (0.000–0.011) | 6.9 (5.3–8.7) | 0.011 | 13.0 | parts: gross?; fundus: gross |
| Caliper pair (default), centre | 0.008 (0.005–0.016) | 0.033 | 1.5 (0.4–2.9) | 0.005 (0.002–0.010) | 5.9 (2.8–9.5) | 0.000 | 1.3 | parts: gross?; fundus: gross |
| Caliper pair (default), width | 0.013 (0.004–0.026) | 0.066 | 1.3 (0.2–2.8) | 0.010 (0.002–0.018) | 5.0 (2.4–8.4) | 0.000 | 6.8 | parts: bias?, gross?; fundus: gross |
| 10 calipers and fit_line | 0.004 (0.002–0.022) | 0.028 | 0.2 (0.0–0.6) | – | – | 0.002 | 0.0 | parts: gross? |
| 10 calipers and fit_line, angle, degrees | 0.012 (0.004–0.020) | 0.044 | 0.2 (0.0–0.6) | – | – | 0.004 | 0.0 | parts: gross? |
| 32 calipers and fit_circle, centre | 0.004 (0.004–0.004) | 0.007 | 6.2 (0.0–45.8) | – | – | 0.002 | 0.0 | parts: gross? |
| 32 calipers and fit_circle, radius | 0.003 (0.002–0.004) | 0.006 | 6.0 (0.0–43.8) | – | – | 0.001 | 0.0 | parts: gross? |
| EdgeTracker, straight edge | 0.012 (0.004–0.015) | 0.022 | 0.0 (0.0–0.0) | – | – | 0.006 | 0.0 |  |
| EdgeTracker, circle | 0.003 (0.000–0.006) | 0.017 | 0.2 (0.0–0.4) | – | – | 0.003 | 0.0 |  |
| RibbonTracker, centre | – | – | – | 0.000 (0.000–0.000) | 0.0 (0.0–0.1) | – | – |  |
| RibbonTracker, width | – | – | – | 0.002 (0.000–0.011) | 0.1 (0.0–0.2) | – | – |  |
| corr.find, one parabola per axis | 0.050 (0.045–0.070) | 0.124 | 1.2 (0.4–2.0) | 0.101 (0.080–0.116) | 5.3 (4.1–6.6) | 0.028 | 3.7 | parts: bias, gross?; fundus: bias, gross |
| corr.displacement, Lucas-Kanade (default) | 0.007 (0.006–0.008) | 0.011 | 2.3 (0.0–5.6) | 0.003 (0.002–0.004) | 0.0 (0.0–0.0) | 0.002 | 2.8 | parts: gross? |
| corr.displacement, one parabola per axis | 0.063 (0.055–0.082) | 0.153 | 3.9 (1.2–7.2) | 0.102 (0.083–0.117) | 6.4 (5.1–7.9) | 0.030 | 5.4 | parts: bias, gross; fundus: bias, gross |
| TranslationEstimator of 0.5.0 | 0.009 (0.007–0.011) | 0.015 | 0.0 (0.0–0.0) | 0.054 (0.050–0.058) | 0.1 (0.0–0.2) | 0.024 | 0.0 | fundus: bias |
| baseline: phase correlation | 0.094 (0.091–0.097) | 0.107 | 0.1 (0.0–0.3) | 0.058 (0.051–0.063) | 0.2 (0.1–0.4) | 0.126 | 68.9 | parts: bias; fundus: bias |
| ShapeMatcher, SingleFit (default) | 0.012 (0.011–0.014) | 0.026 | 0.8 (0.0–2.4) | 0.007 (0.005–0.013) | 8.9 (5.4–13.1) | 0.008 | 14.3 | fundus: gross |
| ShapeMatcher, LeastSquares | 0.010 (0.008–0.012) | 0.030 | 0.7 (0.0–2.2) | 0.006 (0.004–0.010) | 9.8 (6.1–14.1) | 0.003 | 15.0 | fundus: gross |
| ShapeMatcher, SingleFit (default), angle, degrees | 0.021 (0.013–0.022) | 0.045 | 0.6 (0.0–1.6) | 0.006 (0.000–0.011) | 3.2 (1.5–5.1) | 0.005 | 15.0 | fundus: gross |
| ShapeMatcher, LeastSquares, angle, degrees | 0.017 (0.014–0.026) | 0.055 | 0.6 (0.0–1.8) | 0.005 (0.001–0.008) | 3.7 (2.0–5.5) | 0.008 | 15.2 | fundus: gross |

### Other conditions

Amplitude, scatter and lost places, all in the median. Unless a column says otherwise: reduced 4
times, `lens`, noise of 1 grey level.

| Operator | Box, no noise: parts | drawn | 1/8: parts | fundus | Scatter, parts: noise 0 | 1 | 3 | Lost %: parts | fundus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean edge: gradient peak, parabola (default) | 0.013 | 0.006 | 0.005 | 0.002 | 0.002 | 0.008 | 0.022 | 0.0 | 0.0 |
| clean edge: gradient peak, log-parabola | 0.015 | 0.007 | 0.006 | 0.002 | 0.002 | 0.007 | 0.020 | 0.0 | 0.0 |
| clean edge: gradient peak, centroid of radius 2 | 0.009 | 0.005 | 0.005 | 0.003 | 0.002 | 0.005 | 0.015 | 0.0 | 0.0 |
| clean edge: gradient peak, continuous, sigma 1 | 0.016 | 0.002 | 0.004 | 0.002 | 0.002 | 0.008 | 0.023 | 0.0 | 0.0 |
| clean edge: gradient peak, continuous, sigma 2.5 | 0.004 | 0.000 | 0.000 | 0.000 | 0.002 | 0.005 | 0.016 | 0.5 | 0.0 |
| clean edge: half contrast | 0.010 | 0.005 | 0.004 | 0.000 | 0.002 | 0.007 | 0.019 | 0.5 | 0.0 |
| clean edge: midpoint crossing | 0.009 | 0.005 | 0.005 | 0.000 | 0.002 | 0.007 | 0.021 | 0.0 | 0.0 |
| clean edge: baseline: centroid of the gradient | 0.013 | 0.003 | 0.007 | 0.001 | 0.003 | 0.011 | 0.028 | 0.0 | 0.0 |
| crowded edge: gradient peak, parabola (default) | 0.017 | 0.006 | 0.008 | 0.001 | 0.002 | 0.007 | 0.019 | 0.0 | 0.0 |
| crowded edge: gradient peak, log-parabola | 0.018 | 0.006 | 0.009 | 0.003 | 0.002 | 0.007 | 0.020 | 0.0 | 0.0 |
| crowded edge: gradient peak, centroid of radius 2 | 0.012 | 0.001 | 0.004 | 0.003 | 0.002 | 0.006 | 0.018 | 0.0 | 0.0 |
| crowded edge: gradient peak, continuous, sigma 1 | 0.022 | 0.010 | 0.004 | 0.000 | 0.002 | 0.008 | 0.024 | 0.0 | 0.0 |
| crowded edge: gradient peak, continuous, sigma 2.5 | 0.006 | 0.002 | 0.000 | 0.002 | 0.002 | 0.005 | 0.017 | 0.0 | 0.0 |
| crowded edge: half contrast | 0.014 | 0.004 | 0.004 | 0.006 | 0.003 | 0.010 | 0.030 | 1.5 | 3.3 |
| crowded edge: midpoint crossing | 0.023 | 0.004 | 0.006 | 0.007 | 0.004 | 0.012 | 0.033 | 8.0 | 40.3 |
| crowded edge: baseline: centroid of the gradient | 0.027 | 0.003 | 0.015 | 0.004 | 0.004 | 0.012 | 0.032 | 0.0 | 0.0 |
| Caliper pair (default), centre | 0.020 | 0.002 | 0.012 | 0.003 | 0.002 | 0.007 | 0.017 | 0.0 | 0.0 |
| Caliper pair (default), width | 0.042 | 0.002 | 0.028 | 0.012 | 0.006 | 0.013 | 0.039 | 0.0 | 0.0 |
| 10 calipers and fit_line | 0.010 | 0.003 | 0.008 | – | 0.001 | 0.003 | 0.007 | 0.0 | – |
| 10 calipers and fit_line, angle, degrees | 0.030 | 0.004 | 0.016 | – | 0.003 | 0.009 | 0.023 | 0.0 | – |
| 32 calipers and fit_circle, centre | 0.010 | 0.004 | 0.005 | – | 0.002 | 0.004 | – | 0.0 | – |
| 32 calipers and fit_circle, radius | 0.007 | 0.003 | 0.002 | – | 0.001 | 0.003 | – | 0.0 | – |
| EdgeTracker, straight edge | 0.076 | 0.012 | 0.010 | – | 0.003 | 0.011 | – | 0.0 | – |
| EdgeTracker, circle | 0.018 | 0.002 | 0.004 | – | 0.003 | 0.011 | – | 0.1 | – |
| RibbonTracker, centre | – | – | – | – | – | – | – | – | 0.3 |
| RibbonTracker, width | – | – | – | – | – | – | – | – | 0.3 |
| corr.find, one parabola per axis | 0.117 | 0.036 | 0.046 | 0.090 | 0.038 | 0.038 | 0.043 | 0.0 | 0.0 |
| corr.displacement, Lucas-Kanade (default) | 0.010 | 0.001 | 0.006 | 0.004 | 0.001 | 0.003 | 0.008 | 0.0 | 0.0 |
| corr.displacement, one parabola per axis | 0.119 | 0.044 | 0.045 | 0.102 | 0.056 | 0.053 | 0.057 | 0.0 | 0.0 |
| TranslationEstimator of 0.5.0 | 0.057 | 0.002 | 0.010 | 0.026 | 0.003 | 0.004 | 0.016 | 33.5 | 49.7 |
| baseline: phase correlation | 0.155 | 0.174 | 0.095 | 0.071 | 0.027 | 0.031 | 0.050 | 0.0 | 0.0 |
| ShapeMatcher, SingleFit (default) | 0.020 | 0.009 | 0.011 | 0.010 | 0.005 | 0.008 | 0.017 | 1.0 | 1.5 |
| ShapeMatcher, LeastSquares | 0.017 | 0.001 | 0.009 | 0.009 | 0.004 | 0.006 | 0.015 | 1.0 | 1.5 |
| ShapeMatcher, SingleFit (default), angle, degrees | 0.037 | 0.005 | 0.019 | 0.008 | 0.010 | 0.015 | 0.032 | 1.0 | 1.5 |
| ShapeMatcher, LeastSquares, angle, degrees | 0.032 | 0.013 | 0.017 | 0.011 | 0.007 | 0.012 | 0.026 | 1.0 | 1.5 |

### Turned scenes

The patch is taught upright and found in the scene turned by −7.3, −2.1, 3.4 and 9.6°.
Reduced 4 times, `lens`, noise of 1 grey level. Distance in px, angle in degrees.

| Operator | Parts: distance | Parts: angle | Parts: gross % | Fundus: distance | Fundus: angle | Fundus: gross % | Drawn: distance | Drawn: angle | Drawn: gross % | Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| corr.find, with rotation, one parabola per axis | 0.082 (0.067–0.109) | 0.121 (0.090–0.149) | 3.4 (1.5–5.6) | 0.133 (0.113–0.145) | 0.116 (0.098–0.135) | 4.4 (2.9–6.1) | 0.054 | 0.133 | 9.7 | parts: gross; fundus: gross |
| ShapeMatcher, SingleFit (default) | 0.029 (0.022–0.033) | 0.030 (0.027–0.042) | 1.7 (0.0–3.7) | 0.064 (0.057–0.084) | 0.038 (0.033–0.049) | 10.0 (5.6–15.2) | 0.099 | 0.100 | 18.1 | parts: gross?; fundus: gross |
| ShapeMatcher, LeastSquares | 0.026 (0.020–0.034) | 0.027 (0.025–0.033) | 1.2 (0.0–2.9) | 0.064 (0.054–0.076) | 0.034 (0.031–0.044) | 10.2 (5.8–15.2) | 0.110 | 0.082 | 16.0 | parts: gross?; fundus: gross |

## What it cannot show

- **Not the absolute position of an edge.** An operator that is wrong by the same amount at every
  phase looks perfect here. Positions are judged about their own median.
- **Not a lens or a sensor.** Averaging is an ideal pixel; the noise is Gaussian and independent.
  The photographs are 8-bit JPEG files, and the ones of parts were already scaled down
  and sharpened by their host.
- **Round edges are few.** 5 photographs carry the circles, and all gross errors are on two of
  them, one circle each, so the interval says little.
- **The photographs are not a sample of anyone's parts.** They were picked for sharp, straight and
  round edges. The fundus has no straight edges and little contrast.
- **The limits are applied to many rows** without a correction for their number. The large
  findings do not depend on that; one just above its limit may.
- **The settings are not tuned per photograph.** The threshold of the calipers and the contrast
  of the models were set on the development split. The test split ran once and is spent for
  these settings.
