# Measuring a located part

Matching answers *where the part is*. `measure` answers *what its dimensions
are*: it turns a found pose into a set of subpixel edge positions and a fit
you can gate a tolerance on.

```text
ShapeMatcher::find  ->  ShapeMatch::reference_pose  ->  MetrologyModel::apply  ->  Fit + residuals
       where                     fixture                    measure + fit         the measurement
```

![Two lengths between like sides of the white squares of a printed board](assets/showcase-calipers.png)

Two lengths on a printed board, both 2.70 mm in the print, from calipers (cyan) on like sides of two white squares. On two
images they read 2.697 to 2.701 mm. The scale comes from the same print, so this is no certified size. The
errors reach 10 times the standard deviation that the library states, and 3 times the one with an allowance of 0.04 px for each edge:
[what it covers](dimensions.md#what-the-standard-deviation-covers).

## What a caliper is

A [`Caliper`] places a geometry on the image, averages intensity *across* it
into a 1-D profile, and runs the subpixel `Edge1DDetector` *along* that
profile. The averaging is where the precision comes from: `n`
interpolated samples per profile entry drop noise by `1/√n` while leaving an
edge perpendicular to the scan exactly as sharp as it was.

That last part is also the constraint: widen a caliper (`half_width`) only
while the edge stays parallel to the averaging direction. On a curved edge, a
wide caliper starts averaging across the transition rather than along it,
which is exactly the problem the next section is about.

```rust
use vision_metrology::measure::{Caliper, MeasureConfig, MeasureRect};
use vision_metrology::{Image, Point2f};

// A vertical step: dark left of x = 30, bright from x = 30 on.
let mut data = vec![20u8; 64 * 64];
for y in 0..64 {
    for x in 30..64 {
        data[y * 64 + x] = 200;
    }
}
let img = Image::from_vec(64, 64, data).unwrap();

let mut cal = Caliper::rect(
    MeasureRect {
        center: Point2f::new(32.0, 32.0),
        angle: 0.0,
        half_len: 20.0,
        half_width: 10.0,
    },
    MeasureConfig::default(),
)
.expect("a caliper that can run");

let edges = cal.measure(&img.as_view()).expect("an edge");
println!("edge at {:.3}", edges[0].p.x); // 29.5 — the pixel-centre convention
```

## Rect, arc, radial and strip

There are four placements, and the choice is about the geometry of the edge
being crossed, not a style preference:

| Placement | Scans | Averages | Use for |
|---|---|---|---|
| [`MeasureRect`] | along its own axis | across, on a **straight chord** | a straight edge, at any angle |
| [`MeasureArc`] | along a circular arc | radially | a feature that *crosses* a circular path (a gear tooth, a slot, the tab on a can end) |
| [`MeasureRadial`] | radially | along the arc, at constant radius | the circular edge itself |
| [`MeasureStrip`] | from `start` to `end` | across, on a straight line | a scan with exact endpoints and sample counts ([below](#strips)) |

`MeasureRect` and `MeasureArc` sound interchangeable with `MeasureRadial` for
measuring a circle, and picking wrong is a bias you won't see unless you go
looking for it.

**The chord-bias story.** A rect caliper averages along a straight *chord*.
Place one radially across a circle of radius 40 with `half_width = 5`, and the
samples 5 px to either side of the centre line don't sit at radius 40 — they
sit at radius `√(40² + 5²) ≈ 40.31`, on the far side of the true edge. The
averaged profile is contaminated by pixels that belong to the wrong side of
the transition, and the detected edge reads **low**. Measured on an
anti-aliased disc (so the true edge sits at exactly the nominal radius, not
wherever the pixel grid happens to fall): a 32-caliper rect-based fit measured
**39.88 px** against a true radius of 40.00 — a −0.12 px bias that *grows*
with `half_width` and shrinks with radius, which is the worst kind of bias
because it moves depending on how you tuned an unrelated parameter.

`MeasureRadial` scans **radially** and averages **along the arc** instead: at
whatever radius a sample sits, its cross-offset is applied as an angle
(`s / radius`), not a straight perpendicular. Every averaged sample lands at
the *same* radius as the caliper centre, so the profile is never contaminated
across the edge. The same setup measures **39.990 px** — a twelvefold
reduction in bias, and it does not grow with `half_width`.
`MetrologyShape::Circle` uses `MeasureRadial` for exactly this reason; reach
for `MeasureArc` only when the feature you are measuring *crosses* the circle
rather than *is* the circle.

## Strips

A [`MeasureStrip`] is a straight scan from `start` to `end`, averaged across.
It covers the same ground as a rect, but it is specified sample for sample,
which is what reproducing another implementation's numbers, or a scan line
taken from a drawing, needs:

- **Exact endpoints.** `samples` points include both ends, `length / (samples − 1)`
  apart, and the last one sits exactly on `end`.
- **Explicit counts.** `across` lines are spread evenly over `±half_width`:
  `half_width = 7.0, across = 15` is one line per pixel over a 15 px strip.
  Left as `None`, a count follows the rect rule: one sample per `profile.step`
  along, about one line per pixel across.
- **`t` from the start.** An edge's `t` is its distance from `start`, in pixels,
  not a signed offset from a centre. Reversing the strip moves an edge from `t`
  to `length − t`.
- **`sigma` stays in pixels.** The same `sigma` smooths the same distance at any
  `samples`.

```rust
use std::num::NonZeroUsize;
use vision_metrology::measure::{Caliper, MeasureConfig, MeasureStrip, OffImage, ProfileConfig};
use vision_metrology::{Contrast, Image, Point2f};

// A bright bar on columns 16..48.
let data: Vec<f32> = (0..9 * 64)
    .map(|i| if (16..48).contains(&(i % 64)) { 1.0 } else { 0.0 })
    .collect();
let img = Image::from_vec(64, 9, data).unwrap();

let strip = MeasureStrip {
    start: Point2f::new(0.0, 4.0),
    end: Point2f::new(63.0, 4.0),
    half_width: 0.0,
    samples: NonZeroUsize::new(64),
    across: NonZeroUsize::new(1),
};
let cfg = MeasureConfig {
    threshold: Contrast::Raw(0.01),
    profile: ProfileConfig { off_image: OffImage::Reject, ..ProfileConfig::default() },
    ..MeasureConfig::default()
};
let mut cal = Caliper::strip(strip, cfg).expect("a caliper that can run");
let edges = cal.measure(&img.as_view()).expect("two edges");
println!("{:.2} {:.2}", edges[0].t, edges[1].t); // 15.50 47.50
```

A reference usually also wants strict bounds. With `profile.off_image =
OffImage::Reject`, a placement with any sample outside `[0, w − 1] × [0, h − 1]`
is rejected with `RejectReason::OffImage` before edges are searched. The
default, `OffImage::Fill`, samples the outside with `profile.border` and
measures anyway. Both apply to every placement, not only strips.

## Bars and gaps: `measure_pairs`

`Caliper::measure_pairs` reads every bar or gap the caliper crosses as one
[`MeasurePair`]: two opposite-polarity edges, with their midpoint (`center`)
and the distance between them along the scan (`width`, in pixels). Pairs are
formed greedily in scan order: each edge is matched with the next edge of the
opposite polarity, and both are consumed. A pair whose `first` edge is
`Rising` is a bright bar on a dark ground; one whose `first` edge is `Falling`
is a dark gap on a bright one.

```rust
use std::num::NonZeroUsize;
use vision_metrology::measure::{Caliper, MeasureConfig, MeasureStrip};
use vision_metrology::{Contrast, Image, Point2f};

// Two bright bars, on columns 10..20 and 34..50.
let data: Vec<f32> = (0..9 * 64)
    .map(|i| {
        let x = i % 64;
        if (10..20).contains(&x) || (34..50).contains(&x) { 1.0 } else { 0.0 }
    })
    .collect();
let img = Image::from_vec(64, 9, data).unwrap();

let strip = MeasureStrip {
    start: Point2f::new(0.0, 4.0),
    end: Point2f::new(63.0, 4.0),
    half_width: 0.0,
    samples: NonZeroUsize::new(64),
    across: NonZeroUsize::new(1),
};
let cfg = MeasureConfig { threshold: Contrast::Raw(0.01), ..MeasureConfig::default() };
let mut cal = Caliper::strip(strip, cfg).expect("a caliper that can run");
for pair in cal.measure_pairs(&img.as_view()).expect("edges") {
    println!("centre {:.2}, width {:.2}", pair.center.x, pair.width);
}
// centre 14.50, width 10.00
// centre 41.50, width 16.00
```

Without any edge, `measure_pairs` returns the [`RejectReason`](#rejectreason) that `measure`
returns, such as `OffImage`. Where there are edges and no two of them form a pair, it returns
an empty slice. To see why, run `diagnostics::explain` on a caliper with `select: EdgeSelect::All`
and `polarity: PolaritySelect::Any`: `candidates` lists every edge found, and `response` is what they were
found in. With `OffImage::Fill`, paired measurements use the configured border
sampling and can return pairs from the partly filled profile.

Pairing needs every edge, so `measure_pairs` ignores `select` and `polarity`.
`locate` still applies, except that `MidpointCrossing` finds a single edge and
so never forms a pair.

## Locating the edge

`MeasureConfig::locate` decides what "the edge" means on a profile. There are
three methods:

| Method | The edge is where the smoothed profile… | Edges | Use for |
|---|---|---|---|
| `Locate::GradientPeak { refine }` (default) | changes fastest | every one over `threshold` | most measurements, several edges per caliper, pairs |
| `Locate::MidpointCrossing { endpoint_samples, min_contrast }` | crosses the mean of its two end levels | one, the crossing nearest the middle | a single edge between two flat, clean levels |
| `Locate::HalfContrast { flank_near_px, flank_far_px, tol_px, max_iter, min_contrast }` | crosses the mean of the levels just either side of it | each gradient edge, refined | asymmetric edges, shaded backgrounds |

On a clean, symmetric edge the three agree. They part when the edge is not
symmetric: a shadow on one side, a bevel, a long tail. The gradient peak
follows the steepest point of the transition; the two level methods follow its
50 % point, which on such an edge is somewhere else. The 50 % point is what a
drawing usually means by a width or a datum. Both level methods read the
profile after the Gaussian smoothing of `profile.sigma`.

**`MidpointCrossing`** takes its two levels from the ends of the profile: the
medians of the first and last `endpoint_samples` samples. It is the simplest
definition and the most fragile. The scan has to start and end on flat material
on either side of exactly one edge, and anything that moves the ends moves the
answer: shading, a second edge, a scratch near the end. Its checks run in a
fixed order, and each failure names itself:

1. the end levels differ by less than `min_contrast`: `LowContrast`;
2. their order (rising when the far end is brighter) is not the polarity asked
   for, by `polarity` or by the first entry of a `StrongestInOrder` sequence:
   `WrongPolarity`;
3. the profile never crosses the mean level with that polarity: `NoCrossing`.

`threshold` plays no part, and the edge's `amplitude` is the contrast between
the two levels.

**`HalfContrast`** starts from the gradient edges (a three-point parabola,
then `threshold`, `polarity` and `select` as usual) and moves each to the
crossing of its *local* level. The levels are the medians `flank_near_px` to
`flank_far_px` before and after the current position, the crossing nearest it
within `flank_near_px` is the next position, and the flanks are re-centred
until the position moves by `tol_px` or less. Because the flanks sit around the
crossing they define, the answer does not depend on where the gradient put the
seed. Shading along the scan moves both flanks alike, so it does not move the
edge; a second edge further than `flank_far_px` away does not either. The
method needs room: an edge closer than `flank_far_px` to the end of the profile
has no flank there and reports `NoCrossing`, as does one whose crossing ends
up more than `flank_near_px` from its gradient peak. Two gradient edges that
converge on one crossing (a staircase read as two steps) report
`IncompleteSequence`.

```rust
use std::num::NonZeroUsize;
use vision_metrology::measure::{Caliper, Locate, MeasureConfig, MeasureStrip};
use vision_metrology::{Contrast, Image, Point2f};

// A step at column 16 on a [0, 1] image.
let data: Vec<f32> = (0..9 * 64).map(|i| if i % 64 >= 16 { 1.0 } else { 0.0 }).collect();
let img = Image::from_vec(64, 9, data).unwrap();
let strip = MeasureStrip {
    start: Point2f::new(0.0, 4.0),
    end: Point2f::new(63.0, 4.0),
    half_width: 0.0,
    samples: NonZeroUsize::new(64),
    across: NonZeroUsize::new(1),
};
let cfg = MeasureConfig {
    threshold: Contrast::Raw(0.01),
    locate: Locate::HalfContrast {
        flank_near_px: 3.0,
        flank_far_px: 8.0,
        tol_px: 0.01,
        max_iter: NonZeroUsize::new(5).unwrap(),
        min_contrast: 0.05,
    },
    ..MeasureConfig::default()
};
let mut cal = Caliper::strip(strip, cfg).expect("a caliper that can run");
let t = cal.measure(&img.as_view()).expect("one edge")[0].t;
let level = cal.levels()[0];
println!("{t:.2} between {:.2} and {:.2}", level.before, level.after); // 15.50 between 0.00 and 1.00
```

`Caliper::levels` reports, for the last call, the levels each level-located
edge sits between, the level crossed and how many iterations it took. Its `x`
is in profile samples.

Under noise the level methods are also the steadier ones when the smoothing is
light. A blurred edge's gradient peak is broad, and noise moves its top. A level
crossing reads the profile itself, where noise only shifts the crossing by
its own amplitude over the edge's slope. The [accuracy table](evidence/edges-and-calipers.md#strips-and-calipers-on-caliperbenchs-image-model)
has both on the same fixtures.

## `MeasureConfig`

The fields, with their defaults, are in rustdoc.

- **`threshold`** — the minimum `|derivative response|` to report an edge, a `Contrast`:
  a number with its unit. `MidpointCrossing` does not use it.
  - `Contrast::GrayLevels { levels, full_scale }`: grey levels of an 8-bit image, `levels · full_scale / 255`.
    `Contrast::gray_levels(5.0)`, the default, has a full scale of 255. State that of your image:

    | Image | Python |
    |---|---|
    | 8 bits | `vm.Contrast.gray_levels(5)` |
    | 10 bits | `vm.Contrast.gray_levels(5, full_scale=1023)` |
    | 12 bits | `vm.Contrast.gray_levels(5, full_scale=4095)` |
    | 16 bits | `vm.Contrast.gray_levels(5, full_scale=65535)` |
    | 0 to 1 | `vm.Contrast.gray_levels(5, full_scale=1)` |

  - `Contrast::Raw(v)`: the number itself, in the image's own values.
  - `Contrast::FractionOfRange(f)`: a fraction of the image's largest value less its smallest. **One
    hot pixel anywhere moves it**, so prefer the others here. It also reads the whole image at every
    call: for many calipers on one image, use a `MetrologyModel`, or resolve the threshold once with
    `Contrast::resolve_slope_for`.

  **No edge at all, in a clear image?** Then the threshold is often for another full scale.
  `Caliper::below_threshold` says so, and in Python the `hint` of the result.

  The `min_contrast` of `MidpointCrossing` and `HalfContrast` is a plain number in the image's values.
- **`polarity`** (`PolaritySelect::{Any, Rising, Falling}`) — which
  transitions count. A caliper that should only ever see a dark-to-bright
  edge and instead reports a bright-to-dark one is a useful signal that
  something is wrong with the part, not just noise to filter.
- **`select`** (`EdgeSelect::{All, First, Last, Strongest, StrongestInOrder}`) —
  which of the surviving edges to keep when more than one crosses the threshold.
  `Strongest` is the sane default once a model's geometry is already
  approximately right (`MetrologyObject::new` picks it) — a caliper on a
  nominal edge should report *that* edge, not every edge it happens to cross.
  `StrongestInOrder(EdgeSequence { first, second })` reads one or two edges in
  scan order — a bar is `Rising` then `Falling`. For each entry it takes the
  strongest edge of that polarity strictly after the previous choice (equal
  strength: the earlier one). "After" is along the profile, not along `t`,
  which runs backwards on an arc with a negative extent.
- **`locate`** — how an edge position is found on the profile
  ([above](#locating-the-edge)). `Locate::GradientPeak { refine }` takes a local
  extremum of the derivative and refines it with `SubpixRefine::Parabolic3` (the
  default), `Gaussian3` (a parabola through the logarithms, exact for a
  Gaussian-shaped peak), `Centroid` or `None`.
- **`profile.sigma`** — the Gaussian σ of the smoothing, in pixels. Roughly the
  edge blur to expect: too small and noise produces spurious edges, too large and
  neighbouring edges merge.
- **`profile.derivative`** — `Derivative::DerivativeOfGaussian` (the default)
  convolves with the analytic derivative of a Gaussian of radius `⌈3σ⌉`;
  `Derivative::SmoothThenCentral { radius_px }` smooths with a Gaussian of the given
  half-width and takes central differences, the textbook operator. It smooths and
  differences in `f64`, so a broad, flat derivative peak lands where a `float64`
  reference puts it. `Derivative::Continuous` does not interpolate a profile at all: it
  samples the 2-D derivative of a Gaussian of σ, tapered to zero at 4σ, straight from the
  pixels at each profile point, and refines each peak on that continuous response
  (`vm_primitives::edge::ProfileSampler`). A bilinear profile's derivative has knots at
  the pixel boundaries, so located edges cluster at particular sub-pixel phases; the
  continuous one does not, at several times the cost. Its profile is the smoothed
  intensity, which the level methods read as it is. A sample whose support leaves the
  image reads 0 and is never evidence: `border` is not used, gradient peaks are found on
  the rest of the profile, and a level method rejects it with `OffImage`. The
  [phase sweep](evidence/edges-and-calipers.md#sub-pixel-phase-sweep-and-the-locking-index) gives the bias and
  locking per σ.

  ![Error over the shift of a sharp edge within a pixel: up to 0.04 px for the default caliper at 15°](assets/chart-phase-bias.svg)

  A lens blurs every edge a little, and that helps: with a blur of σ 0.5 px the worst error of the continuous profile at
  σ 1.5 px falls from 0.032 to 0.010 px.
- **`profile.step`** — profile sampling step along the scan axis, in pixels.
  `1.0` is one entry per pixel; oversampling (`0.5`) buys resolution on a
  sharp edge at proportional cost. A caliper spreads its samples evenly over its full
  span, so they sit slightly more than `step` apart when the span is not a whole
  number of steps; `Caliper::spacing` gives the exact distance. `sigma` and the other
  settings in pixels are converted to samples with that distance.
- **`profile.border`** — sampling behaviour when the caliper overhangs the image.
- **`profile.off_image`** — `OffImage::Fill` (the default) measures a caliper
  that overhangs the image, sampling the outside with `profile.border`. An edge
  located outside the image is never returned, and a model does not count it;
  `OffImage::Reject` rejects it with `RejectReason::OffImage` before looking for
  edges.
- **`max_obliquity`** — the obliquity gate. A caliper that crosses an edge
  at a glancing angle reports a position along its own scan axis rather than
  the edge's true normal, and the two differ by `1/cos θ`; at a corner there
  is no meaningful crossing at all. Comparing the local image gradient
  against the scan direction and rejecting beyond this angle is what keeps a
  bad caliper *out* of a fit rather than merely down-weighted. In radians; `π`
  disables the check.

## `RejectReason`

`Caliper::measure` returns `Result<&[MeasureEdge], RejectReason>` — a caliper
that finds nothing is a *result*, not an error, and which gate rejected it is
the difference between "the part is missing" and "the search window is too
short":

| Reason | Meaning |
|---|---|
| `ProfileTooShort` | fewer than 3 profile samples — the scan is too short for the `step` (a `half_len` close to 0) |
| `NoEdge` | no response reached `threshold` anywhere in the window |
| `WrongPolarity` | edges were found, but none had the polarity `MeasureConfig::polarity` (or the first entry of an `EdgeSequence`) asked for |
| `TooOblique` | the best edge crossed at more than `max_obliquity` from the scan direction |
| `OffImage` | the caliper reached outside the image: always with `OffImage::Reject`, and with `Fill` when the partly filled profile held no edge (in place of `NoEdge`, `LowContrast` or `NoCrossing`) |
| `IncompleteSequence` | `StrongestInOrder` found its first edge but no edge of the next polarity after it, or `HalfContrast` moved edges out of order |
| `LowContrast` | the levels a `MidpointCrossing` or `HalfContrast` edge sits between differ by less than `min_contrast` |
| `NoCrossing` | a level method found no crossing: none of the midpoint level with the expected polarity, or none near a half-contrast edge |

A caliper that can measure no image is an error instead, and you get it when you make the
caliper, move it or change its config: a setting is NaN, a length is infinite, 0 or negative,
or the scan needs millions of samples. It is `Error::InvalidConfig`, `ConfigError` in Python. After such an error the caliper is as it was. `MetrologyModel::add` refuses an object for the same reasons.

An empty slice without a reason cannot occur: `Ok(&[])` is not a result of `measure`. In
Python, `cal.measure(img)` returns `CaliperEdges`, a sequence that is empty when nothing was
found, with the reason in `reject`: `"no_edge"`, `"too_oblique"` and so on. `measure_pairs`
returns `CaliperPairs`, whose `reject` is `None` when there are edges but no two form a pair. On a production line the distinction
between `NoEdge` and `TooOblique` is the difference between "the part is
missing" and "the recipe is mis-taught", and only a typed reason tells you
which without staring at the image.

## Seeing why

`measure` returns edges or a reason and keeps little else. When a caliper does
something unexpected, `measure::diagnostics::explain` measures again and keeps
every intermediate:

```rust
use vision_metrology::measure::diagnostics::explain;
use vision_metrology::measure::{Caliper, MeasureConfig, MeasureRect, RejectReason};
use vision_metrology::{Image, Point2f};

let flat = Image::from_vec(64, 64, vec![128u8; 64 * 64]).unwrap();
let rect = MeasureRect {
    center: Point2f::new(32.0, 32.0),
    angle: 0.0,
    half_len: 20.0,
    half_width: 4.0,
};
let mut cal = Caliper::rect(rect, MeasureConfig::default()).expect("a caliper that can run");
let trace = explain(&mut cal, &flat.as_view());
assert_eq!(trace.reject, Some(RejectReason::NoEdge));
let peak = trace.response.iter().fold(0.0f32, |m, r| m.max(r.abs()));
println!("strongest response {peak} against a threshold of {}", trace.threshold);
```

| `CaliperTrace` field | What it holds |
|---|---|
| `profile` | the averaged profile: `samples` entries, `spacing` px apart, `across` lines averaged into each |
| `smoothed` | the profile after the Gaussian of `profile.sigma`, which the level methods read |
| `response` | the derivative the gradient peaks are found on, to compare with `threshold` |
| `candidates` | the edges that passed threshold, polarity and the obliquity gate, before `select` |
| `levels` | the levels each level-located edge sits between (`Caliper::levels`) |
| `edges`, `reject` | what `measure` returned |

Reading a failure off it:

- **`NoEdge`.** The highest `response` against `threshold` says whether the
  threshold is too high or the window misses the edge; `profile` shows which.
- **`WrongPolarity`.** `candidates` is empty, but `response` has a peak of the
  other sign: the scan runs the other way round, or the part is.
- **`IncompleteSequence`, or an edge in the wrong place.** `candidates` lists
  everything `select` chose from.
- **`LowContrast`, `NoCrossing`.** `levels` and `smoothed` show the levels a level
  method read and whether the profile crosses them.

The trace's edges and rejection are exactly what `measure` returns for the same
caliper and image, and explaining leaves the caliper's later measurements
unchanged. It allocates, so it belongs in a tool that shows why a caliper
failed, not in the loop that measures. With the `serde` feature, `CaliperTrace`
serializes. In Python, `cal.explain(img)` returns the same fields, with
`profile`, `smoothed` and `response` as `float32` arrays and `reject` as the
reason string.

A whole [`MetrologyModel`] is explained in one pass with
`measure::diagnostics::explain_model(&model, img, fixture)`. It returns one
`ObjectTrace` per object, in `objects()` order:

| `ObjectTrace` field | What it holds |
|---|---|
| `result` | what `apply` returns for the object: the fit and its hits, or the error |
| `calipers` | one `CaliperDiagnostics` per caliper, in caliper order: its `placement`, as `layout` places it, and its `trace`, a `CaliperTrace` |

Each caliper is measured once. A caliper hit when its trace has edges, and its
first edge is the one the fit used, so `result` is exactly what `apply` returns
for the same model, image and fixture. An object whose fit failed (too few
hits) still has every caliper's trace, which is usually where the reason is.
In Python, `model.explain(img, match)` takes `apply`'s arguments and returns `ObjectTrace`s whose `result` is a
`MetrologyResult` or a `MetrologyError`.

A ribbon tracker's run is explained the same way, every station of every pass, with
`measure::diagnostics::explain_ribbon` ([Tracking a ribbon](ribbon.md#seeing-why)).

## Running CaliperBench

[CaliperBench](https://github.com/VitalyVorobyev/caliperbench) runs this crate as a black box
through `examples/caliperbench_run.rs`: one JSON request per line in, one prediction row per
line out. Its methods map to `MeasureConfig::locate` (`gradient_parabolic`, `gradient_integer`,
`midpoint_crossing`, `gradient_gaussian`, `half_contrast`). The first three match CaliperBench's
own baselines to 1e-4 px. The golden fixture and its regeneration are in
[CONTRIBUTING](../CONTRIBUTING.md#tests).

## The metrology model: `find → pose → apply → fit`

A single caliper measures one edge. [`MetrologyModel`] is what scales that up
to a part: it holds nominal primitives (lines, circles, arcs) in the part's
**own frame** — the frame the part was taught in — distributes calipers along
each, and fits the measured points robustly with the `fit` module.

```rust
use vision_metrology::measure::{
    MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape,
};
use vision_metrology::{Image, Point2f, Similarity2f};

// A bright disc of radius 30 centred at (64, 64), anti-aliased so the true
// edge sits at exactly r = 30.
let (w, h) = (128usize, 128usize);
let data: Vec<u8> = (0..w * h)
    .map(|i| {
        let (x, y) = ((i % w) as f32 - 64.0, (i / w) as f32 - 64.0);
        let cover = (30.5 - (x * x + y * y).sqrt()).clamp(0.0, 1.0);
        (20.0 + 180.0 * cover).round() as u8
    })
    .collect();
let img = Image::from_vec(w, h, data).unwrap();

let mut model = MetrologyModel::new();
model.add(MetrologyObject::new(MetrologyShape::Circle {
    center: Point2f::new(64.0, 64.0),
    radius: 30.0,
    arc: None,
})).expect("an object that can be measured");

// Identity fixture: the model is already in image coordinates.
let results = model.apply(&img.as_view(), &Similarity2f::identity());
let MetrologyFit::Circle(fit) = &results[0].as_ref().expect("measured").fit else {
    panic!("a circle")
};
println!("r = {:.3}, rms = {:.3}, n_used = {}", fit.model.radius, fit.rms, fit.n_used);
```

`fixture` is normally [`ShapeMatch::reference_pose`] from a shape-matching search — that
is the whole point of the pattern: **draw the objects once, in the image the shape model was
taught from, then let the pose carry them to wherever the part actually landed.**
`MetrologyModel::apply` returns one `Result<MetrologyResult, Error>` **per
object, in `objects()` order** — index `i` is always object `i`, so a failed
measurement is visible as `Err` at its own slot rather than silently
shortening the output. `MetrologyResult::hits` carries the caliper edges the
fit actually used, which is the fastest way to see *why* a fit came out the
way it did (usually one caliper that latched onto the wrong nearby edge).

**Check `status()` before the numbers.** `n_used()` of `n_placed` calipers hold the fit. When that is
less than `MetrologyObject::min_share`, half of them by default, the status is
`FitStatus::LowCoverage`. With two thirds of a bore covered, 13 of 32 calipers still fit a circle with a
small RMS, and its diameter was 0.2 px off. Raise `min_share` where the whole outline must be seen, and
lower it where a part of it is all there is. A dimension from a fit that is not converged never
passes a [`Tolerance`](dimensions.md).

In Python, `model.apply(img, match)` takes one match from `ShapeMatcher.find` with its whole pose. For a
pose from elsewhere, write `model.apply(img, x, y, angle, scale, origin=(ox, oy))`, where `origin` is the
point of the model that lands at `(x, y)`, and `angle` that of a match less the
`reference_angle` of its model. Without `origin`, a model that was drawn in an image raises
`ConfigError`.

A rotating, scaling fixture moves the calipers with the part: `caliper_half_len`
and `caliper_half_width` scale with `fixture.scaling()`, and a `MetrologyShape::Circle`'s
arc start angle rotates with `fixture`'s rotation. `MetrologyObject::fit`
carries a `FitConfig`, and a robust loss there is what keeps a single
bad caliper — a scratch, a print defect, a highlight — from moving the fitted
geometry: it still shows up in `max_dev`, just not in the answer.

A line object is measured the same way. Its calipers sit along the nominal
segment and scan across it:

```rust
use vision_metrology::measure::{
    MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape,
};
use vision_metrology::{Image, Point2f, Similarity2f};

// Dark above row 40 and bright from row 40 down: the edge is at y = 39.5.
let data: Vec<u8> = (0..128 * 96).map(|i| if i / 128 >= 40 { 200 } else { 20 }).collect();
let img = Image::from_vec(128, 96, data).unwrap();

let mut model = MetrologyModel::new();
model.add(MetrologyObject::new(MetrologyShape::Line {
    a: Point2f::new(20.0, 42.0), // the nominal edge, 2.5 px from the real one
    b: Point2f::new(108.0, 42.0),
})).expect("an object that can be measured");
let results = model.apply(&img.as_view(), &Similarity2f::identity());
let MetrologyFit::Line(fit) = &results[0].as_ref().expect("measured").fit else {
    panic!("a line")
};
println!("y = {:.2}, rms = {:.3}", fit.model.p.y, fit.rms); // y = 39.50, rms = 0.000
```

## Drawing calipers without an image

An overlay that shows where the calipers will sit, before there is an image to
measure or for calipers that found nothing, needs the same geometry `apply`
measures at. `measure::diagnostics::layout(&model, &fixture)` returns it, one entry per
object: an error that says why the object has no place, such as a circle without a radius, or
one [`CaliperPlacement`] per caliper, with its `object_index`, its `caliper_index`
within the object, and its `shape`, a `CaliperShape::Rect` (`MeasureRect`, for
straight edges) or a `CaliperShape::Radial` (`MeasureRadial`, for round
ones). For a radial caliper, `center` is the centre of the circle under it, not the
caliper's position on it. `layout(&model, &fixture)` works without an
image even for objects added programmatically.

```rust
use vision_metrology::measure::diagnostics::{CaliperShape, layout};
use vision_metrology::measure::{MetrologyModel, MetrologyObject, MetrologyShape};
use vision_metrology::{Point2f, Similarity2f, Vec2f};

let mut edge = MetrologyObject::new(MetrologyShape::Line {
    a: Point2f::new(20.0, 40.0),
    b: Point2f::new(100.0, 40.0),
});
edge.n_calipers = 4;
let mut model = MetrologyModel::new();
model.add(edge).expect("an object that can be measured");

// The part, found 5 px right of where it was taught and turned by 10°.
let fixture = Similarity2f::new(Vec2f::new(5.0, 0.0), 10f32.to_radians(), 1.0);
for p in layout(&model, &fixture).into_iter().flatten().flatten() {
    if let CaliperShape::Rect(r) = p.shape {
        println!("caliper {}: centre ({:.1}, {:.1}), angle {:.3} rad",
                 p.caliper_index, r.center.x, r.center.y, r.angle);
    }
}
// caliper 0: centre (17.8, 42.9), angle 1.745 rad
// ...
```

In Python, `MetrologyModel.layout(match)`, or `layout(x, y, ...)` as in `apply`, returns a list of
`CaliperPlacement`s for each object, or a `MetrologyError` in its place. The shape is
flattened into `kind`, `center`, `angle`, `half_len`, `half_width` and `radius`.

## Worked example: `inspect_canend`

`examples/inspect_canend.rs` runs the whole chain on real can-end frames and
is the reference for how the pieces fit together:

1. **Teach**, once, on the first frame: build a `ShapeModel` of the tab from
   an ROI, find it to get a `taught_pose`, and separately fit the rim
   directly (`fit_circle` with RANSAC, no fixture yet — there's nothing to
   apply one to). Express the rim's centre and radius **in the tab's own
   frame** by undoing `taught_pose`: `rim_center_model = taught_pose.inverse() * rim.center`.
2. **Build the model** once: a `MetrologyModel` with one `MetrologyObject::new(MetrologyShape::Circle { center: rim_center_model, radius: rim_radius_model, .. })`,
   tuned with `Tukey` loss since print, dents and the tab itself put other
   edges near the rim.
3. **Inspect**, per frame: `matcher.find(...)` locates the tab and gives a
   fresh pose; `metrology.apply(&img, &m.reference_pose)` measures the rim *in that
   frame's tab pose*, wherever the tab actually turned up; `fit.max_dev`
   against a tolerance is the pass/fail.

That last step is what makes the reported repeatability mean something: every
frame re-derives the rim from wherever the tab was found, so the spread of
the measured radius across frames is the fixture *and* the measurement
combined, not a restatement of where the part happened to sit under a fixed
camera. The measured repeatability is in
[performance and accuracy](evidence/matching.md#real-data-the-can-end-chain).

```text
cargo run --release -p vision-metrology --example inspect_canend -- \
  --scene-dir /path/to/canend/set1/normal/dome \
  --roi 420,350,420,320 --rim-radius 367 --tolerance 2
```

The can-end dataset is not distributed with this repository.

Units are **pixels** throughout `measure`. To report millimetres, convert the edge points and fit them
there: with the [millimetres per pixel](metric.md#a-hole-diameter-from-millimetres-per-pixel) in a few lines, or through a
[camera calibration](metric.md#measure-on-a-plane).

## See also

- [Dimensions and tolerances](dimensions.md) — ellipses, rectangles and slots, distances and
  gaps between fitted features with their standard deviation, and a pass or fail.
- [Shape-based object detection](shape-matching.md) — how `ShapeMatch::reference_pose`,
  the fixture this module applies, is found in the first place.
- [Tracking a ribbon](ribbon.md) — strip calipers along a prior curve, refined into a
  centreline and measured station by station.
- [Tracking an edge](edge-tracker.md) — one boundary followed along a prior curve by
  strip calipers and a coupled selection.
- [Performance and accuracy](performance.md) — the caliper's measured bias and
  noise envelope, and the can-end reference numbers.

[`Caliper`]: ../crates/vision-metrology/src/measure/caliper.rs
[`MeasureRect`]: ../crates/vision-metrology/src/measure/placement.rs
[`MeasureArc`]: ../crates/vision-metrology/src/measure/placement.rs
[`MeasureRadial`]: ../crates/vision-metrology/src/measure/placement.rs
[`MeasureStrip`]: ../crates/vision-metrology/src/measure/placement.rs
[`MeasurePair`]: ../crates/vision-metrology/src/measure/select.rs
[`CaliperPlacement`]: ../crates/vision-metrology/src/measure/diagnostics.rs
[`MetrologyModel`]: ../crates/vision-metrology/src/measure/model.rs
[`ShapeMatch::reference_pose`]: ../crates/vision-metrology/src/matching/found.rs
