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
- **Light is a gain and an offset**, fitted by trimmed least squares over the judged pixels from a robust
  start, and off by default. The gain stays 1 where the reference is too even to tell it from an
  offset.
- **A pixel without enough images is not judged**, and the result counts the judged ones, so that a
  wrong mask is visible.
- **The result is masks and a signed map.** Regions, their features and the verdict come from `segment` and
  the caller.
- **The stored model is a binary document** with a version and a frozen fixture. Its size must match its
  header before anything is allocated, and impossible numbers are refused
  ([ADR-0005](0005-stored-model-format.md) for the conventions).

## Alternatives

- **A robust model** (extremes dropped, or a median). It helps with one bad image among twenty and
  hurts with one among ten, and it needs the images or more memory. The guide asks for checked images
  instead.
- **Learning from shifted copies of each image.** It gives what the range of the mean gives, at five
  times the work of learning, and fixes the tolerance in the model.
- **A ridge detector for scratches** (Steger). The rule set before the comparison was a higher AUC than
  a local threshold in two of three classes of public textures. It was met as written, and the detector is
  left out all the same: both leads are within the noise and near chance, and in the third class it
  loses clearly. This overrides the rule after the result was seen. A detector enters when its lead is
  clear of zero.

## Consequences

- A lot or an exposure that the good images do not hold is marked all over.
- The model needs 20 bytes a pixel and at least about ten good parts.
- A robust or per-region model would be a new type or a new format version, not a flag.
