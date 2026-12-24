# ADR-0028: Surface inspection compares with a mean and a spread learned per pixel

- Status: Accepted
- Date: 2026-12-24

## Context

A surface defect is whatever good parts do not show. One good image as the reference cannot tell a
defect from what varies between good parts: reflections, texture, edges that lie a fraction of a pixel off. The
candidates had to beat that baseline on parts held out before any setting was chosen, and an option had to
change a result to be kept ([evidence](../../evidence/surface.md),
[method](../../../tools/surface_eval/README.md)).

## Decision

- **The model is a mean and a sum of squares per pixel**, updated one image at a time (Welford) with a
  count per pixel, so masks may differ between images and models can be merged. It keeps no image.
- **The spread is the sample standard deviation** (`n − 1`), in grey levels. The absolute and the relative limit
  are both lower bounds: a pixel must exceed the larger. Bright and dark have a limit each.
- **Deviation is measured to a range**: with a shift tolerance, the range of the bilinearly interpolated
  mean within that distance; without one, the mean. The tolerance belongs to the inspector, so one
  model serves several.
- **An integer image is judged with at least the spread of its rounding**, 1/√12 grey level. Good images that
  round to one value have no spread, and a step of one level would be marked. The rule goes by the inspected
  image, since the model keeps no pixel type; so an `f32` image of the same values can be marked where
  the `u8` one is not.
- **A pixel without enough images is not judged**, and the result counts the judged ones, so that a
  wrong mask is visible.
- **The result is masks and a signed map.** Regions, their features and the verdict come from `segment` and
  the caller.
- **The stored model is a binary document** with a version and a frozen fixture. Its size must match its
  header before anything is allocated, and impossible numbers are refused. Like the other
  formats it has no checksum ([ADR-0005](0005-stored-model-format.md) for the conventions).

## Alternatives

- **A robust model** (extremes dropped, or a median). It helps with one bad image among twenty and
  hurts with one among ten, and it needs the images or more memory. The guide asks for checked images
  instead.
- **A correction of the light**, a robust gain and offset per image. A stain on half of a small bright area looks
  like a lower gain and turned the clean half into a defect. A fit that refuses such images also refused most good
  images of real parts under four of six lights. Shading correction and constant light come first.
- **Learning from shifted copies of each image.** It gives what the range of the mean gives, at five
  times the work of learning, and fixes the tolerance in the model.
- **A detector of thin lines** for scratches: a ridge detector (Steger), and one that weighs each direction by
  the texture's own spread in it. The second beat the local mean and the black-hat on public textures and on
  photographs of cracks in nine of ten comparisons. It is left out because the rule asked for all
  ten. The rule was written before anything was scored for it, and changed twice before the test images were
  ([evidence](../../evidence/surface.md#thin-lines-not-in-the-library)). The guide says how far
  `local_stats` goes. Reopening it takes data that no choice has seen: scratches on real parts.

## Consequences

- A lot or an exposure that the good images do not hold is marked all over.
- The model needs 20 bytes a pixel and 20 good parts or more.
- A robust or per-region model would be a new type or a new format version, not a flag.
