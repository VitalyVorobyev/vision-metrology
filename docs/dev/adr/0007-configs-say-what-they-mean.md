# ADR-0007: Configs say what they mean

- Status: Accepted
- Date: 2026-12-31

## Context

Invariant 10 sets the rule: plain config structs with `Default`, and no sentinel values.
Three problems recur under it:

- configs that mix **what is searched for** with **how hard the search works**;
- pairs of fields that encode one decision, so half-set combinations are representable and
  meaningless;
- thresholds whose meaning silently changes with the pixel type.

## Decision

- **Flat structs, no builders.** A config past about 8 fields keeps its "what" fields at the
  top level and moves the effort fields into a nested `tuning: XTuning` with its own
  `Default`. Examples: `ShapeSearchConfig`, `LaserExtractConfig`.
- **One decision, one type.** Coupled fields are one enum:
  - `Hysteresis::{Auto, Manual { low, high }}`: both thresholds derived, or both given;
  - `SmoothKind::{None, Binomial3}`: whether to pre-smooth and with what, in one value;
  - `CenterSmoothing::{None, Median { half_window }}`: the filter and its window are
    named, not hidden behind a boolean.
- **A bad config is an error where it is given.** A function or a detector that takes a config
  checks it at every call. An object that keeps one (`Caliper`, the trackers) checks it in its
  constructor and in every setter, which return a `Result`, and never again. A setter that
  fails changes nothing. Nothing is clamped unless the field's documentation says so.
- **A name says what the value is.** `caliper_half_len` reaches that far to each side;
  `max_levels` is a limit, and `num_levels` what a model has.
- **Edge thresholds carry a unit type,** `Contrast`, in the matcher, the calipers, the
  trackers and the ribbon caps:
  - `Raw(v)` is the operator's own response: Scharr in the matcher, the derivative of the
    profile in the others.
  - `GrayLevels { levels, full_scale }` is grey levels of an 8-bit image, `levels · full_scale
    / 255`. The caller states the full scale: a camera of 12 bits delivers `u16`, and the
    type says nothing of it. It is the default of the calipers and trackers, with a full
    scale of 255 for every pixel type.
  - `FractionOfRange(f)` is `f · (max − min)` of the image.
  - The matcher multiplies the last two by 16, Scharr's response to an ideal unit step.

  The model resolves it against the reference ROI and the search against the scene; the
  calipers against the whole image, where the mask is set. A model built from bare edgels
  has no image, so it takes `Raw` only.
- **A threshold out of reach is diagnosed, not repaired.** Where nothing was found and the
  values that were read differ by less than the threshold, the result says so
  (`measure::BelowThreshold`) and names the full scale.

## Alternatives

- **Builders.** More API for the same expressiveness, and they don't cross into Python.
- **Sentinels such as `0 = auto`.** A magic value is indistinguishable from a legitimate one,
  does not survive a language boundary (`None` is what a Python caller writes), and the
  compiler cannot check it.

- **Reading the full scale from the image**: from the brightest pixel, or from the pixel
  type. One hot pixel anywhere then changes the threshold, and with it which edges exist.

## Consequences

- Python mirrors each config as a class with keyword arguments; nested `tuning` structs
  become nested classes.
- At the default an image of 0 to 1 has no edges, and one of 12 bits a threshold 16 times too
  low, until the caller states the full scale.
- One bright pixel moves `FractionOfRange`.
- `FractionOfRange`'s 16× gain assumes an ideal step and is optimistic on blurred edges. It
  carries a value between pixel types, not between parts or lights: no value of it
  suits teaching on 90% of images ([evidence](../../evidence/contrast.md)).
