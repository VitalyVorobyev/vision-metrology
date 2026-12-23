# Which unit of gradient threshold transfers?

`Contrast` is the gradient floor of shape matching: below it an edge is left out of the
model, and a scene gradient out of the score. This tool asks whether one value of a relative
unit works on most images, so that it can be recommended, where one value of `Contrast::Raw`
does not. Development tooling, not library code. The results are in
[the evidence](../../docs/evidence/contrast.md).

## Units

A threshold is a value `f` times one number measured on the image, in Scharr units: on the
taught region when teaching and on the whole scene when searching, as the library does.

| Candidate | Number measured |
|---|---|
| raw | 1 |
| a, range (`FractionOfRange`) | 16 (max − min) |
| b, percentile range | 16 (p99.9 − p0.1), or 16 (p99 − p1) |
| c, gradient percentile | p90, p95 or p99 of the gradient magnitude |
| d, noise | σ of a gradient component under the image's noise, estimated from the median or the mean of Immerkaer's 3×3 mask |

## What "works" means

**Parts, teaching.** A model is taught on one image at the threshold and searched, with the
default configuration, in 5 other images of the same condition (set and light). The threshold
works when the model has at least 64 level-0 points, all 5 parts are found within 3 px and 1°
of their pose with no false match above 0.5, and the median score is at least 0.9: at most
about a tenth of the model's points do not repeat.

**Parts, finding.** The threshold is swept in the scene, with a model taught on another image
at the middle of that image's teaching range. It works when the part is found at its pose,
with no false match, at a score of at least 0.9.

**The true pose** is the best of six reference models by the correlation (ZNCC) of the grey
values, which no threshold enters. A frame below 0.8 is left out. An extra match with a ZNCC
of 0.8 is another real part.

**HPatches.** The points a threshold keeps in the central half of image 1 are mapped by the
known homographies into images 2 to 6, where the same value of the same unit sets the
threshold. A point repeats if an edge lies within 2 px, with its direction within 22.5°. The rate
is corrected for chance, measured 15 px off to each side. A value works when at least 128
points are kept and the rate is at least 0.9 of the best that any unit and value reach on
that sequence.

A second run (`--scene-floor 10`) sets the value in image 1 only and keeps the search's
default floor in images 2 to 6, which is how the two settings are used apart. It was added
after the dev run and before the test run, because an edge just above a shared floor in one
image falls just below it in the next. It is reported beside the first and does not enter the
rule.

## Rule

Fixed before any run:

1. An image with no working threshold says nothing about units. It is counted and left out.
2. The variant of b, c and d, and the value of every unit, are chosen on dev: the highest
   mean of the two shares, parts (teaching) and HPatches. The scene value is chosen apart.
3. **A unit transfers if its value works on at least 90% of the held-out images, on the parts
   and on HPatches, and `raw` does not reach that.** For finding, on the parts.
4. Test runs once with the frozen values. The variants (blur, smoothing, pixel type) run on
   test images with the same values and choose nothing.

Splits: parts by part id, 30% dev by a fixed hash, so that images of one part under several
lights stay on one side; HPatches by sequence, from
[`tools/datasets`](../datasets/README.md). A part split leaves every product and light on
both sides, so `--dev-parts` also scores each set with a value chosen without it. Intervals are bootstrap intervals
over conditions (parts) and sequences (HPatches).

## Run

The parts manifest is JSON with opaque labels, written by a private adapter:

```json
{"conditions": [{"set": "A", "light": "1", "roi": [420, 350, 420, 320],
                 "frames": [{"part": "7", "path": "/abs/7.bmp"}]}]}
```

`roi` is the taught region in the first frame. Write every output outside the repository.

```bash
python3 tools/datasets/fetch.py hpatches
cd tools/contrast_eval
HP="--root ../../data/hpatches/extracted/hpatches-sequences-release --ids ../datasets/splits/hpatches.json"
run() { cargo run --release -- "$@"; }
run parts --manifest $M --split dev --out $O/parts-dev.json
run hpatches $HP --split dev --out $O/hp-dev.json
python3 report.py choose --parts $O/parts-dev.json --hpatches $O/hp-dev.json --out frozen.json
# the same with --scene-floor 10 on the HPatches run gives frozen-floor.json
run parts --manifest $M --split test --out $O/parts-test.json
run hpatches $HP --split test --out $O/hp-test.json
python3 report.py score --parts $O/parts-test.json --hpatches $O/hp-test.json \
    --frozen frozen.json --dev-parts $O/parts-dev.json --sensitivity --ranges
# --sets AB runs part of the manifest; report.py takes several files
# --variant blur1|blur2|no-smooth|pyramid-smooth|u16|f32, --cap N images per condition
run cost --image $IMAGE_1280x1024
```
