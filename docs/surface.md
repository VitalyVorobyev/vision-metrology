# Surface inspection

Find what does not belong on a part: a scratch, a stain, a dent, dirt. You photograph a number
of good parts, the library learns what they look like, and it marks where the next part differs.

1. **Align.** Every image must show the part in the same place. [Shape matching](shape-matching.md)
   finds the part, and a map cuts it out in a fixed position.
2. **Learn.** A `ReferenceModel` takes the good images one at a time. For every pixel it keeps the
   mean and the *spread*: how much that pixel varies from one good part to the next.
3. **Inspect.** A `SurfaceInspector` marks the pixels that differ from the mean by more than the good
   parts do. Connected pixels are one defect.

![A good part, the spread learned from 20 parts, a part with a scratch and a stain, and both marked](assets/showcase-surface.png)

Drawn parts. Top left: a good part. Top right: the spread learned from 20 good parts, brightest along the
edges. Bottom: a part with a scratch and a faint stain, and the two regions found on it. On another good part nothing is found.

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


def defects(image, model, crop, reference, limit=vm.Limit(absolute=6, relative=3), smallest=8):
    inspector = vm.SurfaceInspector(reference, vm.InspectConfig(bright=limit, dark=limit))
    found = inspector.inspect(*cut_out(image, model, crop))
    labels, n = vm.label_components(found.mask)
    return [d for d in vm.blob_features(labels, n) if d.pixel_count >= smallest]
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

    let limit = Some(Limit { absolute: 6.0, relative: 3.0 });
    let config = InspectConfig { bright: limit, dark: limit, ..Default::default() };
    let inspector = SurfaceInspector::new(&reference, &config)?;
    let (cut, valid) = cut_out(image, &model, &crop)?.expect("a part in the image");
    let found = inspector.inspect(&cut, Some(valid.as_view()))?;
    let regions = label_components(&found.mask(), Connectivity::C8);
    Ok(blob_features(&regions, 8))
}
```

In a program, learn once, [save the model](#saving-a-reference), and keep the inspector for all images.
The example `surface_inspection` is a complete program on drawn parts:

```bash
cargo run --release -p vision-metrology --example surface_inspection
```

## The good images

- **Take 20 or more, of different parts.** On our test parts, a reference learned from 3, 5 or 10 was not
  certainly better than the plain difference to one good part; one learned from 26 was.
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

- `relative` is in units of the pixel's spread. In a `u8` or `u16` image the spread counts as at least
  0.29 grey levels, the error of rounding.
- `absolute` is in grey levels of the image. It keeps a pixel quiet that happened to vary very
  little. Twice the relative limit suits an 8-bit image. Scale it for other pixel types.

**Always drop small regions.** Single pixels exceed any useful limit by chance: with a relative limit of 5
alone, 1% of the pixels of a good part after 5 good images, 0.1% after 10 and 0.01% after 20. They
seldom touch: the largest region was 4 px.

**Find the lowest limits that your good parts allow.** The 6 and 3 of the example suited a drawn part with 20 good
images. Higher ones look safe and are blind: with 10 and 5, a defect of three times the noise was never found.

![Share of defects found over their diameter: all from 10 px with limits 6 and 3, none of any size with 10 and 5](assets/chart-defects-found.svg)

The numbers are in [known defects on a drawn part](evidence/surface.md#known-defects-on-a-drawn-part). Your light
and surface need other limits. To choose:

1. Decide on the smallest region that matters, in pixels.
2. Photograph good parts that the reference did **not** learn from. On the images that it learned from, it
   looks better than it is.
3. Lower the limits until the first of these parts shows such a region, and go back one step.

```python
def choose_limit(good_images, model, crop, reference, smallest=8):
    """The lowest limit at which good parts that `reference` did not learn from stay clean."""
    chosen = None
    for relative in (10, 8, 6, 5, 4, 3.5, 3, 2.5, 2):
        limit = vm.Limit(absolute=2 * relative, relative=relative)
        if any(defects(i, model, crop, reference, limit, smallest) for i in good_images):
            break
        chosen = limit
    return chosen
```

The more parts you check, the surer the limit: 30 clean parts still allow a false alarm on one
part in ten. `None` means that even the highest limit marks a good part: look at what it marks. Then
check on defective parts what is still found.

## Options

- **`shift_tolerance`**, in pixels, for parts that lie further off than the good images did. A pixel
  is then compared with all values of the reference within that distance. Defects on an edge are seen
  less well. It is not needed when the good images went through the same alignment.
- **`mask`** in `add` and `inspect` leaves pixels out. Mask what may move on the part, such as a
  tab or a printed date.
- **`min_images`**: pixels learned from fewer images are not judged. The default is 10, because the spread
  of a few images is often too small by chance. [`judged`](#reading-the-result) says how many pixels were judged.

## Reading the result

| | Holds |
|---|---|
| `bright`, `dark` | 255 where the part is brighter or darker than allowed |
| `mask` | both together: a scratch is often bright on one side and dark on the other |
| `deviation` | the difference to the reference, in grey levels, with its sign |
| `judged` | the number of pixels that were compared |

Check `judged`. A pixel outside the mask, or one that too few good images covered, is never marked, so
a wrong mask looks like a perfect part.

## Saving a reference

`save` and `load` write and read a file of 20 bytes a pixel. A file that was cut short, holds impossible
numbers or is of an unknown version is an error. There is no checksum: a changed byte that leaves a
possible number is not noticed, so keep a checksum of your own where files can be damaged.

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

### Thin lines without a reference

On a surface with texture, ask for a difference in units of the local standard deviation, and smooth the image
by about half the width of the line first:

```python
def dark_lines(image, radius=31, deviations=2.5, sigma=2.0, smallest=8):
    around = vm.local_stats(image, radius=radius)
    depth = around.mean - vm.gaussian(image, sigma)
    labels, n = vm.label_components((depth > deviations * around.std).astype(np.uint8))
    return [d for d in vm.blob_features(labels, n) if d.pixel_count >= smallest]
```

Choose `deviations` on good images, as [above](#the-limits). It trades missed lines for false alarms. On
[generated images](evidence/surface.md#thin-lines-not-in-the-library) of a pattern of rays, with a faint line
about 4 px wide in the bad ones:

| `deviations` | Lines found | Good images marked |
|---|---|---|
| 2.5 | 78 of 105 | 0 of 700 |
| 2.3 | 97 of 105 | 45 of 700 |

Other surfaces need other settings, or another method:

- **Generated lines across a dense texture of lines.** They were darker than nearly all of the texture, so a
  fixed grey value finds most: `black_hat` with a radius of 63, a square of 127 px, found 92 of 105, with 5% of the good images
  marked.
- **Photographs of cracks in concrete.** With `sigma` 1, a limit of 0.9 and only regions 96 px long or more, a
  third of the length of the cracks was found, with about one false find per image.

## What it does not do

- **It finds differences, not defects.** A part from another batch, or one photographed at another
  exposure, differs everywhere and is marked. Record good and defective parts in the same
  way, or a test of your settings measures the recording.
- **It misses defects.** On our test parts, with limits at which about one good part in 20 raised an
  alarm, it missed from 1 to 15 of 28 defective parts of one product, depending on the light.
  [The measurements](evidence/surface.md) are listed for each light. Which light shows a defect matters more than any setting.
- **It is not better in every light.** Under the bright field, on one of our two products, it missed 12 of 33
  defective parts. The difference to one good part missed as many on average, and only 5 with the
  luckiest choice of that part, though with more false alarms.
- **It was tested on whole parts.** We know that it tells good from defective parts, not that what it marks is
  the defect. Look at the marks.
- **It does not follow the light.** An exposure or a lamp that changes marks the whole part. Keep both
  constant. [Shading correction](regions.md) takes a fixed unevenness out of all images, good ones too.
- **It cannot see what varies among good parts.** Reflections and brushed texture that change
  from part to part have a large spread, and a scratch in them needs a strong contrast.
- **It has no detector for thin lines** such as scratches. [What finds some of them](#thin-lines-without-a-reference)
  misses many on a rough surface.
- **The part must be rigid.** Teach the shape model on one rigid body, and mask the others.
