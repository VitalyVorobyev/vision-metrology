# Do the surface methods find defects?

Scores `surface::ReferenceModel` with `SurfaceInspector`, and detectors of thin lines, against simpler methods. Development
tooling, not library code. The results are in [the evidence](../../docs/evidence/surface.md), and
[the decisions](../../docs/dev/adr/0028-surface-inspection.md) in an ADR.

```bash
pip install numpy scipy scikit-image opencv-python-headless   # and the bindings of this checkout
python -I tools/surface_eval/parts.py --manifest M --out-dir O --split dev    # about 5 min
python -I tools/surface_eval/parts.py --manifest M --out-dir O --split test   # once
python -I tools/surface_eval/synthetic.py                                     # about 2 min
python tools/datasets/fetch.py dagm-2007 && python tools/datasets/fetch.py damsegment
python -I tools/surface_eval/thin_lines_eval.py tune --data-root data         # about 1 h
python -I tools/surface_eval/thin_lines_eval.py score --split dev --data-root data   # about 10 min
```

- **`parts.py`**: photographs of good and defective parts under several lights. The images are
  private, so the manifest and the output stay outside the repository.
- **`synthetic.py`**: a drawn part with defects of known contrast and size, moved and relit.
- **`thin_lines_eval.py`**: detectors of thin lines against the library's operators, on public textures and
  cracks. `tune` finds the settings on development images, and `score` compares the chosen ones. The test
  images were scored once, with `--split test`, and are spent. The rule, the metrics and the result are in
  [the evidence](../../docs/evidence/surface.md#thin-lines-not-in-the-library).
- `thin_lines.py`: the data, the metrics' parts and the detectors of that study, tested by
  `test_thin_lines.py`.
- `common.py`: the split of the parts, the score of an image, the AUC and the intervals, tested by
  `test_common.py`, and those of `parts.py` by `test_parts.py`.

## The manifest

JSON, `{"conditions": [...]}`, one entry per product and light:

| Key | Holds |
|---|---|
| `product`, `light` | labels for the report |
| `parts` | a list of `{part, label, path}`; `label` is `good` or `defective`, and `part` is the same under every light |
| `centre`, `teach_radius`, `inspect_radius` | the round part in the first good development image, in pixels |
| `exclude` | a polygon `[[x, y], ...]` around a body that moves on the part |
| `contrast` | the edge threshold of the shape model, raw units |

## Method

- **Split, by part.** Within a product and a label, parts are ranked by
  `sha256("surface-v1|<product>|<label>|<part>")`. The first 26 good parts and the first third of the
  defective ones are for development, the rest for the test. All lights of a part stay together.
- **Alignment.** A shape model of the first good development part finds the others, and the part is
  rectified into its place. A part that is not found is an alarm.
- **Score** of an image: the largest threshold at which it still raises an alarm. An alarm is a region
  of `A` or more pixels, 8-connected, that deviates by more than the threshold.
- **Baseline.** The difference to one good part. Every good development part is that one in turn, with
  its own threshold from the others, and the results are averaged. The interval resamples these
  parts together with the test parts.
- **Threshold**, per product, light and method: at most one good development part exceeds it. Good
  development parts are scored against a reference that did not see them, in five folds.
- **Settings** were chosen on development parts by the mean AUC over the conditions, for all methods.
  They are constants in `parts.py`.
- **Brightness.** `level` scores the median brightness of the whole part, which finds no defect. Where it
  tells good from defective development parts with an AUC above 0.8, the two groups were recorded
  differently. The conditions without this lead the report, and the others come after them, marked.
- `parts.py` refuses to score the test parts twice into the same folder. They were scored twice in all: the
  first run compared with a single good part of each product, and the second averages over all of
  them. The split and the settings of `parts.py` were the same. The `contrast` of the manifest was not, by mistake:
  600, 250 and 400 for the three lights, in place of 800, 150 and 600.
