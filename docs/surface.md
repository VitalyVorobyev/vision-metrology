# Surface inspection

Find what does not belong on a part: a scratch, a stain, a dent, dirt. You photograph a number
of good parts, the library learns what they look like, and it marks where the next part differs.

1. **Align.** Every image must show the part in the same place. [Shape matching](shape-matching.md)
   finds the part, and a map cuts it out in a fixed position.
2. **Learn.** A `ReferenceModel` takes the good images one at a time. For every pixel it keeps the
   mean and the *spread*: how much that pixel varies from one good part to the next.
3. **Inspect.** A `SurfaceInspector` marks the pixels that differ from the mean by more than the good
   parts do. Connected pixels are one defect.

## From good images to a list of defects

`part` is the rectangle around the part in the first good image: x, y, width and height in pixels.

### Python

```python
import vision_metrology as vm


def cut_out(image, model, crop):
    """The part, moved to where it lies in the first good image, and a mask of valid pixels."""
    found = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.6)).find(image, model)
    if not found:
        raise RuntimeError("no part in the image")
    return found[0].model_frame_map(crop).apply_with_mask(image, border_mode="constant")


def learn(good_images, part):
    model = vm.ShapeModel(good_images[0], part)
    crop = vm.CropSpec(part, px_per_unit=1.0)
    reference = vm.ReferenceModel(*crop.output_size)
    for image in good_images:
        reference.add(*cut_out(image, model, crop))
    return model, crop, reference


def defects(image, model, crop, reference):
    limit = vm.Limit(absolute=10, relative=5)
    inspector = vm.SurfaceInspector(reference, vm.InspectConfig(bright=limit, dark=limit))
    found = inspector.inspect(*cut_out(image, model, crop))
    labels, n = vm.label_components(found.mask)
    return [d for d in vm.blob_features(labels, n) if d.pixel_count >= 8]
```

Each defect has its size (`pixel_count`), its place (`cx`, `cy`, in the cut-out) and its shape
(`elongation`, `min_area_rect`). An empty list means that nothing was found.

### Rust

```rust
use vision_metrology::prelude::*;

/// The part, moved to where it lies in the first good image, and a mask of valid pixels.
fn cut_out(
    image: &Image<u8>,
    model: &ShapeModel,
    crop: &CropSpec,
) -> Result<Option<(Image<u8>, Image<u8>)>, Error> {
    let search = ShapeSearchConfig { min_score: Some(0.6), ..Default::default() };
    let found = ShapeMatcher::new().find(image, model, &search)?;
    let Some(part) = found.first() else { return Ok(None) };
    let (w, h) = crop.output_size()?;
    let (mut cut, mut valid) = (Image::zeros(w, h), Image::zeros(w, h));
    part.model_frame_map(crop)?.apply_with_mask(
        image, cut.data_mut(), valid.data_mut(), Interp::Bilinear, BorderMode::Constant(0),
    )?;
    Ok(Some((cut, valid)))
}

fn defects(good: &[Image<u8>], image: &Image<u8>, part: Rect2f) -> Result<Vec<BlobFeatures>, Error> {
    let model = ShapeModelBuilder::new().build(&good[0], part, &ShapeModelConfig::default())?;
    let crop = CropSpec::new(part, 1.0);
    let (w, h) = crop.output_size()?;
    let mut reference = ReferenceModel::new(w, h)?;
    for image in good {
        if let Some((cut, valid)) = cut_out(image, &model, &crop)? {
            reference.add(&cut, Some(valid.as_view()))?;
        }
    }

    let limit = Some(Limit { absolute: 10.0, relative: 5.0 });
    let config = InspectConfig { bright: limit, dark: limit, ..Default::default() };
    let mut inspector = SurfaceInspector::new(&reference, &config)?;
    let (cut, valid) = cut_out(image, &model, &crop)?.expect("a part in the image");
    let found = inspector.inspect(&cut, Some(valid.as_view()))?;
    let regions = label_connected_components(&found.mask(), Connectivity::C8);
    Ok(blob_features(&regions, 8))
}
```

In a program, learn once, [save the model](#saving-a-reference), and keep the inspector for all images.
The example `surface_inspection` is a complete program on drawn parts:

```bash
cargo run --release -p vision-metrology --example surface_inspection
```

## The good images

- **Take 20 or more, of different parts.** Ten is the least to start with. From three to five
  images the spread is a guess: on our test parts such a reference was no better than the plain
  difference to one good part.
- **They must hold every variation that is allowed:** other batches, the light at another time of
  day, the usual play of the alignment. What they do not hold is marked as a defect.
- **Look at each of them first.** One defective part among ten hides its own defect and weakens
  the rest.
- Collect them over time: `add` takes one more image at any time, and `merge` joins two models that
  were learned apart. An inspector keeps the state that it was built from.
- `spread()` is an image. View it: it is bright where the reference is unsure, for example along an edge
  that is not always in the same place.

## The limits

A pixel is marked when it differs by more than **both** limits. `bright` and `dark` have their own.

- `relative` is in units of the pixel's spread. Start with 5. Six conditions on our test parts needed 5 to 8.
- `absolute` is in grey levels of the image. It keeps a pixel quiet that happened to vary very
  little. For an 8-bit image, start with 10, and scale it for other pixel types.

Then ignore regions of a few pixels: noise exceeds a limit in single pixels, a defect in many
together.

To choose the limits, inspect good parts **that the reference did not learn from**, for example by
leaving out one part in five in turn. Raise the limits until as many of them pass as your process
needs, then check how many defective parts are still found. On the images that it learned from, a
reference looks better than it is.

## Options

- **`shift_tolerance`**, in pixels, for parts that lie further off than the good images did. A pixel
  is then compared with all values of the reference within that distance. Defects on an edge are seen
  less well. It is not needed when the good images went through the same alignment.
- **`fit_light`** fits a gain and an offset to each image, for a lamp that ages or an exposure that
  varies. `light` in the result says what was taken out. It hides a part that is too bright or too
  dark as a whole, so leave it off if that is a defect.
- **`mask`** in `add` and `inspect` leaves pixels out. Mask what may move on the part, such as a
  tab or a printed date.
- **`min_images`**: pixels learned from fewer images are not judged.

## Reading the result

| | Holds |
|---|---|
| `bright`, `dark` | 255 where the part is brighter or darker than allowed |
| `mask` | both together: a scratch is often bright on one side and dark on the other |
| `deviation` | the difference to the reference, in grey levels, with its sign |
| `judged` | the number of pixels that were compared |
| `light` | the gain and offset that were taken out |

Check `judged`. A pixel outside the mask, or one that too few good images covered, is never marked, so
a wrong mask looks like a perfect part.

## Saving a reference

`save` and `load` write and read a file of 20 bytes a pixel. A file that is damaged, or of an unknown
version, is an error.

## Uneven light without a reference

`local_stats` gives the mean, the standard deviation and the number of valid pixels in a square
around each pixel, at a cost that does not grow with the square. A pixel far from its local mean
stands out on a surface without texture, however uneven the light.

```python
import numpy as np
import vision_metrology as vm

surface = np.tile(np.linspace(60, 160, 200), (100, 1)).astype(np.uint8)
surface[50:53, 90:94] -= 30
around = vm.local_stats(surface, radius=10)
dark = (surface < around.mean - 15).astype(np.uint8)
print(dark.sum())  # 12
```

## What it does not do

- **It finds differences, not defects.** A part from another batch, or one photographed at another
  exposure, differs everywhere and is marked. Record good and defective parts in the same
  way, or a test of your settings measures the recording.
- **It misses defects.** On our test parts, with limits at which about one good part in 20 raised an
  alarm, it missed from none to 15 in 28 of the defective parts, depending on the light.
  [The measurements](evidence/surface.md) are listed for each light. Which light shows a defect matters more than any setting.
- **It cannot see what varies among good parts.** Reflections and brushed texture that change
  from part to part have a large spread, and a scratch in them needs a strong contrast.
- **It does not find thin, faint lines in a texture of lines**, and has no detector for them.
- **The part must be rigid.** Teach the shape model on one rigid body, and mask the others.
