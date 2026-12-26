# One contrast threshold for many images

Whether a value of `Contrast` can be recommended. The headline is in the
[performance guide](../performance.md#on-real-images), and the method, with the decision rule
fixed before the runs, in
[`tools/contrast_eval` of 0.5.0](https://github.com/VitalyVorobyev/vision-metrology/blob/v0.5.0/tools/contrast_eval/README.md).

**Teaching: no.** No unit has a value that works on 90% of held-out images, neither
`FractionOfRange` nor the three alternatives tried. Even a value picked on the test images
themselves does not. Choose the model's `min_contrast` for each part and light.

**Finding: any low value works.** The default `Raw(10.0)` and `FractionOfRange(0.0025)` both
work on 98% of the 317 held-out images on which some value does. Of all 342, `Raw(10.0)` finds
the part at the right pose on 96%, and on 91% also at a score of 0.9 or more. A relative unit is no better there than `Raw` on 8-bit
images; it only carries over to other pixel types.

**The study used the models of 0.5.0**, which scored parts with more edges than `max_points`
[lower](matching.md#models-of-more-points-than-the-cap). A value had to reach a median score of 0.9, so more values may
work for teaching now. The study was not repeated.

**`FractionOfRange(0.1)` is not a safe setting.** It works on 23% of the images for teaching and
61% for finding.

## Held-out images

A threshold is a value times one number measured on the image. A value works for teaching
when a model of at least 64 points finds all 5 other parts within 3 px and 1°, without a
false match, at a median score of at least 0.9; for finding, when the part is found that way
in the scene. On HPatches it works when the points it keeps repeat under the known
homographies at 0.9 or more of the best rate any unit reaches on that sequence.

Share of images on which the value chosen on the development split works, with 95% bootstrap
intervals over conditions (can ends) and sequences (HPatches):

| Unit | Value | Can ends, teach | HPatches | Value | Can ends, find |
|---|---|---|---|---|---|
| `Raw` | 320 | 36% (18–55) | 22% (14–31) | 39 | 98% (96–99) |
| 16 (max − min), `FractionOfRange` | 0.21 | 57% (40–72) | 10% (4–17) | 0.016 | 97% (96–99) |
| 16 (p99 − p1) | 0.23 | 75% (61–85) | 10% (4–17) | 0.024 | 98% (97–99) |
| p90 of the gradient magnitude | 1.56 | 85% (76–92) | 43% (33–54) | 0.23 | 98% (97–99) |
| noise σ of the gradient | 116 | 50% (33–67) | 22% (14–32) | 4.5 | 98% (96–99) |
| best value on these images, any unit | | 85% | 57% | | 98% |

- **Data.** Private can ends: 8 sets under 2 or 3 lights, 23 conditions, 342 test images. No
  threshold works for teaching on 28 of them and for finding on 25; those are left out of the
  shares. HPatches (MIT): 81 test sequences.
- **One value for both teaching columns.** It is the best compromise between can ends and
  HPatches on the development split. Chosen for can ends alone, `Raw` is 755 instead of 320
  and works on 43% of them.
- **Choice.** The value and the percentiles were chosen on 149 other can-end images and 35
  other sequences. The test split ran once and is spent for this question.
- **Why no value works.** The working range depends on the part and the light, and it is
  narrow. Its median is 795 to 1374 Scharr units in one condition and 128 in another. Too low
  a threshold keeps faint edges that dilute the score; too high a one loses the pose, often
  with hundreds of points left.
- **The gradient percentile comes closest.** It reaches 90% in 13 of 23 conditions and 0% in the
  worst. Chosen without the set it is scored on, it works on 82% of the images, the range on
  54% and `Raw` on 18%.
- **For finding**, 90% of the images work at any value from 0 up to 136 for `Raw`, and up to 0.042
  for `FractionOfRange`.

On HPatches the value sets the threshold in both images of a pair, so an edge can pass in one
and fail in the other. With the value in the taught image only and the search default in the
other, a run added after the development results, the shares are 56%, 59%, 57%, 78% (p99 of the
gradient) and 44%, in the order of the table. No unit reaches 90% there either.

The verdict does not hang on the 0.9. With a score limit of 0.8, 0.85 or 0.95 the best teaching
share is 83%, 83% and 78%.

## Pixel type, smoothing and blur

The same values on up to 6 test images per condition, 138 in all. Teaching / finding:

| Images | `Raw` | range | p99 − p1 | gradient p90 | noise |
|---|---|---|---|---|---|
| as captured, `u8` | 40 / 100% | 59 / 99% | 79 / 100% | 88 / 100% | 60 / 99% |
| the same as `u16`, × 257 | 0 / 100% | 59 / 99% | 79 / 100% | 88 / 100% | 60 / 99% |
| the same as `f32`, 0 to 1 | 0 / 0% | 59 / 99% | 79 / 100% | 88 / 100% | 60 / 100% |
| blurred, σ 1 px | 42 / 97% | 60 / 96% | 74 / 96% | 89 / 98% | 11 / 99% |
| blurred, σ 2 px | 50 / 94% | 40 / 95% | 62 / 94% | 83 / 99% | 35 / 100% |
| `SmoothKind::None` in the detector | 33 / 99% | 76 / 98% | 77 / 98% | 92 / 99% | 17 / 98% |
| `PreSmooth::Binomial121` in the pyramid | 40 / 99% | 57 / 98% | 73 / 98% | 84 / 99% | 57 / 99% |

Every relative unit carries over between pixel types, as `FractionOfRange` promises. On `u16`,
`Raw` still finds because its floor is then close to zero.

One pixel of 10,000 in an 8-bit image multiplies the range by more than 50 and moves the
percentile units by less than 1% (`cargo test` in the tool).

**Cost.** On a 1280×1024 `u8` image, one thread, in one session on a loaded machine: a
percentile range takes about 10 times the min/max pass of `FractionOfRange`, and a gradient
percentile about 22 times, more than one run of the edge detector.

## What this does not show

- **Can ends are one kind of part**, low in relief and shiny, and the library was developed
  with some of these folders. The split is by part, so every set and light is on both sides.
- **The truth is a matcher's pose**, accepted when the grey values correlate at 0.8 or more. 59 of
  682 test images fail that, 47 of them in one set, and are not in the table.
- **HPatches measures whether edges repeat**, not whether a part is found.
- **The relative units are measured on the upright box around the taught region**, as the
  library does. The regions here are rotated, so the box holds pixels outside them. Measured
  inside the region only, on 115 development images, the best values work on more of them: 76%
  instead of 58% for the range, 83% instead of 75% for p99 − p1, and 90% instead of 85% for the
  gradient's p95. HPatches, where no unit comes near 90%, is not affected.
- The regions were not hand-picked: each condition uses the same rectangle in the first frame,
  carried to the other frames by the pose.
