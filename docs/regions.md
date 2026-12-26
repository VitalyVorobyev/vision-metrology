# From an image to measured regions

A region is a connected set of pixels that belong together: a part on a belt, a hole, a
stain. This guide goes from a grey image to a list of regions with their size, place and
brightness, and says which operator to use at each step.

Work with regions when the question is *is it there, how many, how large, how bright*. A
region is made of whole pixels, so its outline is only as good as the threshold that made it.
When the question is *how wide, to a tenth of a pixel*, use the region to find the place and
measure the edges there with [calipers](measure.md).

![Washers in uneven light, the same with even light, the mask, and the chosen washers](assets/showcase-regions.png)

The drawn washers of the example below. Top: the image, and the same with the light taken out. Bottom: the mask, and the
result. Green outlines the two washers that are measured, amber is the largest circle that fits into the ring, and
red crosses mark the washers left out: one is stained, one is cut by the border.

## One example

Four washers lie on a belt that is lit from the left. One reaches out of the image, and one is
stained. We want the position, area and ring width of every whole and clean washer.

```python
import numpy as np
import vision_metrology as vm

# The scene, and an image of the empty belt painted in one grey: the light alone.
y, x = np.mgrid[0:240, 0:320]
light = 1.0 - 0.5 * x / 320
paint = np.full((240, 320), 60.0)
for cx, cy, level in [(70, 70, 180), (170, 70, 180), (250, 160, 110), (70, 235, 180)]:
    r = np.hypot(x - cx, y - cy)
    paint[(r < 30) & (r > 8)] = level
noise = np.random.default_rng(1).normal(0, 3, paint.shape)
image = (paint * light + noise).round().astype(np.uint8)
flat = (200 * light).round().astype(np.uint8)

# 1. Is the image usable? Little of a front-lit scene may be black or white.
check = vm.check_image(image, (0, 255))
print(check.clipped_dark + check.clipped_bright < 0.01)  # True

# 2. Take the uneven light out.
even = vm.ShadingCorrection.from_flat(flat).apply(image)

# 3. Mark the washers. The opening removes specks up to 4 px wide.
mask = vm.open_binary(vm.threshold_hysteresis(even, 65, 75), "disk", 2)

# 4. Number the regions, and leave out the one that the image cuts.
labels, n = vm.remove_border_regions(vm.label_components(mask)[0])
print(n)  # 3

# 5. Measure, choose, and number the chosen ones again.
gray = vm.gray_features(labels, n, even)
clean, count = vm.keep_regions(labels, [
    g.label for g in gray if g.contrast is not None and g.contrast > 60
])
print(count)  # 2

blobs = vm.blob_features(clean, count)
print([(round(b.cx), round(b.cy), round(b.pixel_count, -2)) for b in blobs])  # [(70, 70, 2600), (170, 70, 2600)]
print([round(2 * c.r) for c in vm.inscribed_circles(clean, count)])  # [21, 21]
```

The washers are drawn with an area of 2626 px² and a ring 22 px wide.

```rust
use vision_metrology::prelude::*;

// The scene, and an image of the empty belt painted in one grey: the light alone.
let light = |x: usize| 1.0 - 0.5 * x as f32 / 320.0;
let washers = [(70.0, 70.0, 180.0), (170.0, 70.0, 180.0), (250.0, 160.0, 110.0), (70.0, 235.0, 180.0)];
let image = Image::from_fn(320, 240, |x, y| {
    let level = washers.iter().find_map(|&(cx, cy, level)| {
        let r = (x as f32 - cx).hypot(y as f32 - cy);
        (r > 8.0 && r < 30.0).then_some(level)
    });
    (level.unwrap_or(60.0) * light(x)).round() as u8
});
let flat = Image::from_fn(320, 240, |x, _| (200.0 * light(x)).round() as u8);

// 1. Is the image usable? Little of a front-lit scene may be black or white.
let check = check_image(&image, [0.0, 255.0], None)?;
assert!(check.clipped_dark + check.clipped_bright < 0.01);

// 2. Take the uneven light out.
let even = ShadingCorrection::from_flat(&flat, None, 10.0)?.apply(&image)?;

// 3. Mark the washers. The opening removes specks up to 4 px wide.
let mask = threshold_hysteresis(&even, 65.0, 75.0, Connectivity::C8)?;
let mask = open_binary(&mask, &StructuringElement::Disk(2));

// 4. Number the regions, and leave out the one that the image cuts.
let labels = remove_border_regions(&label_components(&mask, Connectivity::C8));
assert_eq!(labels.count(), 3);

// 5. Measure, choose, and number the chosen ones again.
let gray = gray_features(&labels, &even, &GrayFeatureConfig::default())?;
let clean = gray.iter().filter(|g| g.contrast.is_some_and(|c| c > 60.0)).map(|g| g.label);
let clean = keep_regions(&labels, clean);
assert_eq!(clean.count(), 2);

let (blobs, circles) = (blob_features(&clean, 1), inscribed_circles(&clean, 1));
assert!((blobs[1].centroid - Point2f::new(170.0, 70.0)).norm() < 0.1);
// The ring is 30 − 8 = 22 px wide.
assert!((2.0 * circles[1].circle.radius - 22.0).abs() < 1.5);
# Ok::<(), vision_metrology::Error>(())
```

Three things are the same in every step:

- **A mask** is an 8-bit image. 0 is background and any other value is foreground. Every
  function here returns 0 and 255.
- **Labels** give each pixel the number of its region, with 0 for the background. In Rust that
  is a `LabelMap`. In Python it is an `int32` array and the number of regions.
- **Coordinates** are pixel centres: the first pixel is at (0, 0), and x runs to the right and
  y down.

## Which operator for what

### Before the threshold

| Problem | Operator | Note |
|---|---|---|
| Is this frame fit to measure? | `check_image` | Shares of black and white pixels, mean, percentiles, sharpness |
| Uneven light or lens shading, camera and light fixed | `ShadingCorrection.from_flat` | Take the flat image once, of an even surface. Add a dark image if the camera's black is not 0 |
| Uneven light, no flat image | `ShadingCorrection.from_image` | **Mask the parts out.** Only for a background that fills most of the image |
| Colour image | `to_luma`, in Rust a method of `ColorView` | The channel in which part and background differ most often beats luma |
| 10 to 16 bits, to look at or for an 8-bit operator | `stretch_contrast` | The levels change with the content. `linear_map` with fixed numbers keeps a fixed threshold valid |
| Two images, or an image and a number | `combine_images`, `linear_map` | An integer result stays within its range and does not wrap round |
| Noise | `median`, `gaussian` | A median keeps edges in place |

Judge clipping where grey values matter. Behind a backlit part the background is white on
purpose, over most of the image: pass a `mask` of the places you measure, and leave the rest out.

`sharpness` compares frames of one scene: note its value for a sharp frame and refuse one that
falls well below. It says nothing about two different scenes, and noise raises it.

### From an image to a mask

| The object is | Operator |
|---|---|
| brighter or darker than everything else | `otsu_threshold`, which finds the level, and `threshold_binary` |
| between two grey values | `threshold_band` |
| bright in its core and faint towards its end, like a scratch | `threshold_hysteresis` |
| small, with light that changes across the image | `threshold_local_contrast` |
| the same, with a fixed offset to the local mean | `adaptive_threshold` (8 bits) |

All but the marked one take 8-bit, 16-bit and `float32` images.

`threshold_local_contrast` has three numbers. `radius` must make the window wider than the
object: in the middle of an object that fills its window nothing stands out. `min_contrast` is in
grey levels and keeps the noise of empty areas out. Set it to three or four times the noise; the
default of 10 suits 8 bits only. `deviations` asks for more where the neighbourhood itself
varies more.

### From a mask to a better mask

| Problem | Operator |
|---|---|
| Specks and thin bridges | `open_binary` |
| Pinholes and cracks | `close_binary` |
| Holes, all or up to an area | `fill_holes` |
| Two masks together, one without the other | `combine_masks`, `invert_mask` |
| Touching parts | `watershed` on the negated `euclidean_distance` to the background. Its markers are one pixel in each part: `erode_binary` until the parts separate, and take the centres of `inscribed_circles` |

Opening and closing cost the same at every radius. A closing works on an image that is larger
by the radius on every side, so a radius as large as the image takes several times the memory.

### From a mask to numbers

| Question | Operator |
|---|---|
| Which pixels belong together? | `label_components` |
| Which regions does the image cut? | `remove_border_regions` |
| How large, where, what shape? | `component_stats`, `blob_features` |
| Which way does it point? | `orientation` of `blob_features`: the long axis, in radians from x towards y, the same after half a turn. It means little when `elongation` is near 1 |
| How many holes, and how large? | `boundaries`: loops of kind `"hole"`, whose `signed_area` is minus the area |
| How bright, how even, how different from around it? | `gray_features` |
| How thick at most, and where? | `inscribed_circles` |
| Only those that pass | `keep_regions` with their labels |
| The outline as points | `boundaries` |

`gray_features` compares a region with a ring around it. The ring starts `ring_gap` pixels from
the region, because the edge itself is neither object nor background, and it leaves out the
surroundings of every other region. A region between close neighbours can have no ring, and
then no contrast.

`keep_regions` gives new numbers. A measurement taken before it has the old ones.

## Limits

- **A threshold moves the outline.** With an edge blurred over several pixels, a threshold a few
  grey levels higher makes every region smaller. Set it halfway between object and background
  when the area matters.
- **The area counts whole pixels.** The error is about the outline's length times a fraction of a
  pixel, so small regions are the least certain.
- **An inscribed circle has its centre on a pixel.** Its radius is up to 1.2 px too small and up
  to 0.5 px too large.
- **A weighted centroid needs a dark background.** The grey values are its weights, so a bright
  background draws it to the middle of the region. Subtract the background first.
- **A shading correction keeps the mean level, not the light.** After it a grey value can be
  compared across the image, and across images only if the lamp itself is steady. Pixels that
  would need a gain above `max_gain` are corrected only in part, and `limited` counts them.
- **A correction from the image itself** takes every pixel that it is given for background. A
  part or a large stain that is not masked out makes the background less even than before.
  When the fitted light falls to 0 there is an error, but a smaller mistake goes unnoticed.
- **Not finite pixels.** In `float32` a NaN is background for `threshold_band` and
  `threshold_hysteresis`. The operators that average refuse it with an error.

The [book](../book/src/segmentation/regions-and-blobs.md) has the definitions of the shape
features and of the boundaries.
