# Operators on reduced photographs

How far does a measurement move when the same real scene is shifted by a known fraction of a
pixel? A photograph is reduced by averaging `n` × `n` pixels into one, starting at an offset
of `(i, j)` source pixels. Two reductions of one photograph show the same scene, shifted by
exactly `(i/n, j/n)` output pixels: real texture and real edges, with a relative truth that
nobody had to annotate. The results are in
[the evidence](../../docs/evidence/reduced-photographs.md).

It measures the **phase bias** (the error as a function of the subpixel position), the
repeatability and the gross errors. It cannot say where an edge is in absolute terms, nor
what a real lens and sensor add.

```bash
pip install numpy scipy pillow scikit-image pytest      # and the bindings, from crates/vm-python
python3 tools/datasets/fetch.py commons-parts           # 62 MB, 4 minutes: it waits between files
python3 tools/datasets/fetch.py commons-parts-2         # 31 MB, to confirm a change
python3 tools/datasets/fetch.py hrf                     # 76 MB
python tools/decimation_eval/run.py --split test --out /tmp/test.json
python tools/decimation_eval/run.py --dataset synthetic --out /tmp/synthetic.json
python tools/decimation_eval/tables.py /tmp/test.json /tmp/synthetic.json    # as published
python tools/decimation_eval/run.py --tables /tmp/test.json       # every number, as Markdown
python tools/decimation_eval/failures.py                # why the matcher errs, on the dev split
python -m pytest tools/decimation_eval                  # the self-test, without data
```

A photograph takes about a minute per job, and `--jobs` is 4 by default. `--split dev` is for
choosing settings. The test split is run once per frozen configuration.
`--dataset commons-parts-2 --split test` runs 16 other photographs, all test.

The published tables were run when `corr` still took one parabola per axis. A new run of the
correlation rows gives the smaller numbers of the section on correlation before and after.

## Method

- **Photographs.** `commons-parts` (machines, tools, electronics, buildings) in luma, and `hrf`
  (the eye's fundus) in green. The split is by photograph, and every interval resamples
  photographs, not edges. `synthetic` is six drawn scenes that go through the same code.
- **Conditions.** `n` is 4 or 8, with 16 offsets in steps of a quarter of an output pixel. Averaging
  alone is a box point spread, sharper than most lenses, so it aliases more than a camera does:
  that is `box`. `lens` puts a Gaussian of 0.6 output pixels before it. Each comes without
  noise and with Gaussian noise of 1 and 3 grey levels, then rounded to `u8`. The trackers and
  the circles skip the noise of 3, and so do the turned scenes.
- **Places** are chosen once per photograph and `n` on the full-resolution image, by `places.py`,
  which does not call the library. An edge is `clean` when no other response within the scan
  reaches 30% of its own, and `crowded` otherwise. The circles are read by eye
  (`annotations/commons-parts`), the vessels come from HRF's own segmentations.
- **Priors miss the edge** by up to 1.5 px, and the windows of the shift operators by (3, −2) px.
- **Settings** are in `operators.py`. They are the defaults, except a caliper threshold of 1
  grey level per pixel, `select` = `strongest`, widths and lengths, and a model contrast of
  160 (a step of about 10 grey levels).
- **Turned scenes** are resampled once at full resolution with cubic splines. The self-test bounds
  the error of that, with the matcher's own, at 0.02 px and 0.03°.

## Numbers

One place gives 16 errors, or 15 where reductions are compared with the first. Operators that measure in one image are judged about the median of
their own place, those that compare two images against the known shift.

- **Lost**: the operator gave no measurement. **Gross**: more than 0.5 px off (or 0.5° for an
  angle; on turned scenes 0.5 px or 1°). Both are counted apart and left out of the rest.
- **Amplitude**: of the first harmonic of the error over the phase along x and y together,
  with the share that the scatter alone would give taken off.
- **Scatter**: the standard deviation of what the harmonic leaves. **RMS**: of the whole error.

A photograph gives the median of its places, a table the median of the photographs with a 95%
bootstrap interval. `p90` is over all places. The shares count all measurements together, the lost
ones too: where many are lost, the share of gross errors among the answers is higher.

## Decision rule

Fixed before the test split was run. At `lens` and a noise of 1 grey level, an operator has a
finding when its amplitude is above 0.02 px or its gross errors are above 1%, on either
dataset and either `n`, and the lower end of the interval is above the limit too. An estimate
above the limit whose interval reaches below it is undecided.
