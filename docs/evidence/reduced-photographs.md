# Operators on reduced photographs

How the operators behave on real texture when the same scene moves by a known fraction of a
pixel. A photograph is reduced 4 or 8 times by averaging, from 16 different starting offsets,
so any two reductions are shifted by an exactly known amount. The method, the settings and the
definition of every number are in the [tool's README](../../tools/decimation_eval/README.md).

## What it shows

- **Two correlation readings are biased on real texture.** `corr::find` and the quadratic mode of
  `corr::displacement` have a bias amplitude of 0.05–0.06 px on photographs of parts and 0.10 px
  on the fundus, and 1–6% of their shifts are more than 0.5 px off. On synthetic texture the
  quadratic mode's worst bias is 0.024 px. They fit one parabola along x and one along y, which
  misplaces a correlation peak that is elongated obliquely.
- **Fitting one surface to the 3×3 scores instead** (the *prototype* rows, not in the library)
  leaves 0.025–0.028 px and no gross error on either set of photographs.
- **The default Lucas–Kanade mode of `displacement` does not have the bias:** 0.007 px on parts and
  0.003 px on the fundus. On parts 2.3% (0.0–5.6) of its shifts are gross errors, from 3 of 17
  photographs.
- **Calipers behave as on synthetic edges.** The default has an amplitude of 0.005 px on clean
  edges and 0.009 px on crowded ones. `Derivative::Continuous` at σ 2.5 px has 0.000 px, with a p90
  of 0.005. On the crowded edges of the fundus 1.5–3.4% of the readings are gross errors, except
  for `MidpointCrossing`, which has 0.1% and gives no reading at 40% of them.
- **`ShapeMatcher` is accurate where the patch has enough edges,** with 0.007–0.013 px, and has 9–10%
  gross errors on the fundus. On its 12 development photographs these come from small models:

  | Model points | under 40 | 40–79 | 80–159 | 160 and more |
  |---|---:|---:|---:|---:|
  | Matches | 45 | 165 | 210 | 585 |
  | Gross errors | 44% | 21% | 10% | 0% |

  A model whose edges all run one way can slide along them. Of the models under 160 points, those
  with one main direction have 31% gross errors, those with edges in many directions none of 75.
  The score does not show it: its median is 0.98 for the wrong matches and 0.96 for the others.
- **`TranslationEstimator` refuses rather than errs.** It gives no result on 34% of the patches of
  parts and 50% of the fundus, on the development photographs mostly as `Ambiguous`. At a noise of
  1 grey level it has at most 0.1% gross errors, and a bias of 0.009 px on parts and 0.054 px on
  the fundus. At a noise of 3 the fundus gives 0.122 px and 19% gross errors.
- **Undersampling at least doubles the bias of many operators.** Without a lens blur, on parts and
  without noise, the default caliper goes from 0.006 to 0.013 px, the straight `EdgeTracker` from 0.012 to 0.076 px and
  `TranslationEstimator` from 0.018 to 0.057 px.

## Compared with synthetic images

The [accuracy tables](../performance.md#accuracy-envelopes) give the worst bias of a sweep, the
photographs the median over photographs and the 90th percentile over places, so only large
differences mean something. *Drawn* scenes go through the same code as the photographs.

| Operator | Synthetic, worst bias | Drawn | Parts (p90) | Fundus |
|---|---:|---:|---:|---:|
| `Caliper`, default, clean edge | 0.026 | 0.005 | 0.005 (0.028) | 0.001 |
| `displacement`, Lucas–Kanade | 0.006 | 0.002 | 0.007 (0.011) | 0.003 |
| `displacement`, quadratic | **0.024** | 0.030 | **0.063** (0.153) | **0.102** |
| `corr::find` | not in the suite | 0.028 | **0.050** (0.124) | **0.101** |
| `ShapeMatcher`, position | **0.003** | 0.000 | **0.013** (0.024) | **0.007** |
| `TranslationEstimator` | 0.001 clean, 0.087 at 5 grey levels | 0.024 | 0.009 (0.015) | 0.054 |

Some drawn patches hold little but smooth texture, on which `ShapeMatcher` has 15% gross errors.

## Tables

- **Amplitude**: size of the error's first harmonic over the subpixel phase, in px or degrees.
- **Gross**: more than 0.5 px or 0.5° off (1° for turned scenes). Left out of the other numbers.
- **p90** is over all places. The shares count all measurements together. Every other number is
  the median over photographs of the median place. Brackets hold the 95% interval of a bootstrap
  over photographs.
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
| BeadTracker, centre | – | – | – | 0.000 (0.000–0.000) | 0.0 (0.0–0.1) | – | – |  |
| BeadTracker, width | – | – | – | 0.002 (0.000–0.011) | 0.1 (0.0–0.2) | – | – |  |
| corr.find | 0.050 (0.045–0.070) | 0.124 | 1.2 (0.4–2.0) | 0.101 (0.080–0.116) | 5.3 (4.1–6.6) | 0.028 | 3.7 | parts: bias, gross?; fundus: bias, gross |
| prototype: corr.find, joint parabola | 0.025 (0.023–0.030) | 0.046 | 0.0 (0.0–0.0) | 0.028 (0.020–0.031) | 0.0 (0.0–0.0) | 0.004 | 2.4 | parts: bias; fundus: bias |
| corr.displacement, Lucas-Kanade (default) | 0.007 (0.006–0.008) | 0.011 | 2.3 (0.0–5.6) | 0.003 (0.002–0.004) | 0.0 (0.0–0.0) | 0.002 | 2.8 | parts: gross? |
| corr.displacement, quadratic | 0.063 (0.055–0.082) | 0.153 | 3.9 (1.2–7.2) | 0.102 (0.083–0.117) | 6.4 (5.1–7.9) | 0.030 | 5.4 | parts: bias, gross; fundus: bias, gross |
| TranslationEstimator | 0.009 (0.007–0.011) | 0.015 | 0.0 (0.0–0.0) | 0.054 (0.050–0.058) | 0.1 (0.0–0.2) | 0.024 | 0.0 | fundus: bias |
| baseline: phase correlation | 0.094 (0.091–0.097) | 0.107 | 0.1 (0.0–0.3) | 0.058 (0.051–0.063) | 0.2 (0.1–0.4) | 0.126 | 68.9 | parts: bias; fundus: bias |
| ShapeMatcher, SingleFit (default) | 0.013 (0.011–0.014) | 0.024 | 0.8 (0.0–2.4) | 0.007 (0.005–0.010) | 9.2 (5.7–13.5) | 0.000 | 14.8 | fundus: gross |
| ShapeMatcher, LeastSquares | 0.011 (0.009–0.012) | 0.031 | 0.7 (0.0–2.2) | 0.007 (0.003–0.011) | 9.8 (6.2–14.0) | 0.000 | 15.7 | fundus: gross |
| ShapeMatcher, SingleFit (default), angle, degrees | 0.020 (0.014–0.022) | 0.049 | 0.6 (0.0–1.6) | 0.006 (0.003–0.009) | 3.0 (1.5–4.6) | 0.000 | 16.1 | fundus: gross |
| ShapeMatcher, LeastSquares, angle, degrees | 0.015 (0.014–0.019) | 0.051 | 0.6 (0.0–1.8) | 0.004 (0.000–0.009) | 3.7 (2.1–5.4) | 0.015 | 15.7 | fundus: gross |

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
| BeadTracker, centre | – | – | – | – | – | – | – | – | 0.3 |
| BeadTracker, width | – | – | – | – | – | – | – | – | 0.3 |
| corr.find | 0.117 | 0.036 | 0.046 | 0.090 | 0.038 | 0.038 | 0.043 | 0.0 | 0.0 |
| prototype: corr.find, joint parabola | 0.084 | 0.010 | 0.022 | 0.026 | 0.011 | 0.013 | 0.013 | 0.0 | 0.0 |
| corr.displacement, Lucas-Kanade (default) | 0.010 | 0.001 | 0.006 | 0.004 | 0.001 | 0.003 | 0.008 | 0.0 | 0.0 |
| corr.displacement, quadratic | 0.119 | 0.044 | 0.045 | 0.102 | 0.056 | 0.053 | 0.057 | 0.0 | 0.0 |
| TranslationEstimator | 0.057 | 0.002 | 0.010 | 0.026 | 0.003 | 0.004 | 0.016 | 33.5 | 49.7 |
| baseline: phase correlation | 0.155 | 0.174 | 0.095 | 0.071 | 0.027 | 0.031 | 0.050 | 0.0 | 0.0 |
| ShapeMatcher, SingleFit (default) | 0.019 | 0.011 | 0.013 | 0.010 | 0.006 | 0.008 | 0.018 | 1.0 | 1.5 |
| ShapeMatcher, LeastSquares | 0.016 | 0.003 | 0.010 | 0.011 | 0.004 | 0.007 | 0.015 | 1.0 | 1.5 |
| ShapeMatcher, SingleFit (default), angle, degrees | 0.037 | 0.006 | 0.016 | 0.010 | 0.010 | 0.017 | 0.034 | 1.0 | 1.5 |
| ShapeMatcher, LeastSquares, angle, degrees | 0.032 | 0.011 | 0.016 | 0.010 | 0.007 | 0.011 | 0.026 | 1.0 | 1.5 |

### Turned scenes

The patch is taught upright and found in the scene turned by −7.3, −2.1, 3.4 and 9.6°.
Reduced 4 times, `lens`, noise of 1 grey level. Distance in px, angle in degrees.

| Operator | Parts: distance | Parts: angle | Parts: gross % | Fundus: distance | Fundus: angle | Fundus: gross % | Drawn: distance | Drawn: angle | Drawn: gross % | Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| corr.find, with rotation | 0.082 (0.067–0.109) | 0.121 (0.090–0.149) | 3.4 (1.5–5.6) | 0.133 (0.113–0.145) | 0.116 (0.098–0.135) | 4.4 (2.9–6.1) | 0.054 | 0.133 | 9.7 | parts: gross; fundus: gross |
| ShapeMatcher, SingleFit (default) | 0.032 (0.026–0.036) | 0.034 (0.028–0.040) | 1.7 (0.0–3.9) | 0.064 (0.054–0.079) | 0.036 (0.031–0.046) | 10.6 (6.1–15.9) | 0.111 | 0.098 | 18.1 | parts: gross?; fundus: gross |
| ShapeMatcher, LeastSquares | 0.024 (0.020–0.032) | 0.026 (0.021–0.031) | 1.5 (0.0–3.7) | 0.066 (0.055–0.077) | 0.036 (0.030–0.042) | 10.7 (6.3–15.8) | 0.097 | 0.083 | 16.7 | parts: gross?; fundus: gross |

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

## To repeat it

```bash
python tools/decimation_eval/run.py --split test --out /tmp/test.json
python tools/decimation_eval/run.py --dataset synthetic --out /tmp/synthetic.json
python tools/decimation_eval/tables.py /tmp/test.json /tmp/synthetic.json
python tools/decimation_eval/failures.py      # the model points and the refusals, development split
```

The [README](../../tools/decimation_eval/README.md) says what to install and download first.
