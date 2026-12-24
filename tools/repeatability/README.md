# Repeatability of dimensions on real parts

How well do dimensions repeat on real parts, how much of their spread is the measurement, and is the
`sigma` that the library states the right one? The tool runs on any set of images in which the same
parts were photographed under several lights. The results on private images are in
[the evidence](../../docs/evidence/repeatability.md), and the advice drawn from them is in
[dimensions and tolerances](../../docs/dimensions.md).

```bash
pip install numpy pillow pytest                # and the bindings, from crates/vm-python
python tools/repeatability/measure.py manifest.json --split dev --out dev.jsonl
python tools/repeatability/analyse.py dev.jsonl --manifest manifest.json --freeze frozen.json
python tools/repeatability/measure.py manifest.json --split test --out test.jsonl
python tools/repeatability/analyse.py test.jsonl --manifest manifest.json --frozen frozen.json
python -m pytest tools/repeatability           # the self-test on drawn parts, without data
```

50 parts under three lights take about 20 minutes with two processes, nearly all of it for the known
motions. `--what settings` leaves them out.

## The manifest

A JSON file, kept outside the repository when the images are private. All shapes are drawn on the
image of one part, `teach`. Lengths are in pixels, angles in degrees.

| Key | Holds |
|---|---|
| `teach` | the part on which the models and the shapes are taught |
| `lights.<light>` | `frames`: part → path, and `floor`: body → the least gradient of a model point |
| `bodies.<body>` | what moves as one rigid piece: `roi`, and `mask`, a list of `[255 or 0, polygon]` |
| `features.<name>` | `body`, `kind` (`line` with `a`, `b`; `circle` with `center`, `radius`; `slot`), `calipers`, `half_len`, `half_width`, `loss`, `polarity`; `lights.<light>` overrides any of them |
| `dimensions.<name>` | `[kind, feature, feature]`, a kind of `measure.dimension` |
| `all_test` | `true` for a second group of parts that no setting was chosen on |

## The plan

Written before the first run of the test parts.

- **Data.** Private images of 1280 × 1024 px, each part once under each of three lights without being
  turned. Group 1: 50 parts, of which 30 % drawn by a fixed seed are development parts (15, with the
  taught one) and 35 are test parts. Group 2: 42 parts of the same kind, sorted out as defective, all
  test, with the settings of group 1.
- **Dimensions**, by a rule set before the first result: one for each kind in the guide's table that
  the part offers (a diameter, a concentricity, a gap, an angle, a point to a point and to a line), on
  edges that the eye sees on the taught part under every light, on either of its two bodies. Where one
  kind has edges of clearly different blur or size, it is taken on each. That gave the 12 of the tables.
- **Settings follow the guide**: the strongest edge of a given polarity, calipers with a gap between
  them, a Tukey radius of 5 times the scatter of the points. The development parts gave the radius,
  the shape of the hole (two short lines for its width, since its sides are curved), and `max_iters` =
  100, because the default of 20 left 2 of 44 fits of one edge without a covariance.
- **Model**: `value = light + part + error`. The offset of a light is the same for all parts. A gauge
  calibrates it away, so it is reported apart and is not an error. *Error between lights* is the
  root of the residual variance, and *parts differ by* that of the covariance between lights. With
  three lights, the covariances also give the error under each (Grubbs' estimator).
  The error holds noise, the place on the pixel grid and what the light does to the edges of this very
  part. An error that is the same under all three lights counts as a difference between parts.
- **Which measurements count**: those that pass the checks of the guide under every light. The part is
  located, the fits converged with a covariance, they use 75 % of their calipers, and the value lies
  within 5 robust spreads (at least 1 px or 1°) of the development parts' median.
- **Wrong edge**: a value over 1 px or 1° off the mean of the other two lights, which agree to 1.
- **Known motion**: each image turned and shifted eight times by the motions of `pose_truth`, with one
  resampling. **Noise**: the pixel noise, estimated per image, added eight times. **Settings**: one
  change at a time, on the same images.
- **`sigma` is honest** for a dimension when stated over observed error is within 0.8–1.25 and at most
  10 % of the pairs of lights differ by more than 2 combined `sigma` (5 % expected).
- **The guide's allowance** (0.07 px as a standard deviation, 0.04 px for each edge) stands if with it
  at most 10 % of the pairs lie beyond 2 `sigma`, in every dimension. Otherwise the guide says so.
- **Verdict of a gauge**: the narrowest symmetric tolerance about the median above which
  `Tolerance::check` with `k = 2` always decides 95 % of the measurements, with the stated `sigma` and
  with the observed error.
- **Intervals** are 95 % bootstrap intervals over parts, 2000 draws.
- The test parts run once. Their images were used before to judge the matcher, never for a dimension.

**After the run.** The matcher was changed since: a search loses no part near the ends of the turn. Measured again
with it, as photographed, one tab in the dark field is found that was lost, and no value moves by more
than 0.001 px. The published tables are of the first run.
