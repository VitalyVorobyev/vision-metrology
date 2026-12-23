# Does a learned reference find surface defects?

Scores `surface::ReferenceModel` with `SurfaceInspector` against simpler methods. Development
tooling, not library code. The results are in [the evidence](../../docs/evidence/surface.md), and
[the decisions](../../docs/dev/adr/0028-surface-inspection.md) in an ADR.

```bash
pip install numpy opencv-python-headless   # and the bindings of this checkout
python -I tools/surface_eval/parts.py --manifest M --out-dir O --split dev    # about 5 min
python -I tools/surface_eval/parts.py --manifest M --out-dir O --split test   # once
python -I tools/surface_eval/synthetic.py                                     # about 2 min
python tools/datasets/fetch.py dagm-2007
python -I tools/surface_eval/lines.py --data-root data                        # about 30 min
```

- **`parts.py`**: photographs of good and defective parts under several lights. The images are
  private, so the manifest and the output stay outside the repository.
- **`synthetic.py`**: a drawn part with defects of known contrast and size, moved and relit.
- **`lines.py`**: a ridge detector against a local threshold on public textures, development images
  only.
- `common.py`: the split of the parts, the score of an image, the AUC and the intervals, tested by
  `test_common.py`.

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
- **Threshold**, per product, light and method: at most one good development part exceeds it. Good
  development parts are scored against a reference that did not see them, in five folds.
- **Settings** were chosen on development parts by the mean AUC over the conditions, for all methods.
  They are constants in `parts.py`.
- **Controls.** `level` scores the brightness of the whole part, which finds no defect. Where it tells
  good from defective parts on development data with an AUC above 0.8, the two groups were recorded differently.
  The comparison is repeated without those conditions, and with the light fitted.
- The test parts are scored once: `parts.py` refuses a second run into the same folder.
