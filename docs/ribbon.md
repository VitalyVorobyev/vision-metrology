# Tracking a ribbon

[`RibbonTracker`] measures a ribbon: any long, narrow band with two walls, and so a centreline and a width.
Use it for adhesive and sealant beads, seams and cracks.
You give it the image and a rough path of the band, the *prior*. It returns the refined
centreline, the width at every station along it, and the statistics that say how far to trust both.

![A concrete crack with its tracked walls and centreline](assets/showcase-ribbon.png)

A crack in concrete, turned by 90°. The dashed cyan line is the coarse prior, up to 16 px off. Green is the smoothed centreline, and all of
it lies on the [hand-drawn mask](evidence/ribbon.md#real-data-ribbon-tracking-on-damsegment-cracks) of the crack (white), 1.1 px from its middle in
the median. The dots are the walls found at each station: amber on the mask, and rose for the 57 of 392 outside it, where another edge
was taken. The mask is about twice as wide as the crack, so it cannot check the width, and it checks the place
to 4 px across the crack only.

## When to use it

Use it when the band follows an open curve and you know roughly where it runs. The prior can come
from a reference part, the previous frame, a fixture pose or a robot program. It may be shifted
or turned by up to the tracking reach, 15 px by default. A bend may be less: 7 to 13 px where it repeats
about every 100 px, and 3 to 4 px every 50 to 60 px ([how far exactly](evidence/ribbon.md#ribbon-tracking-convergence)).

Use something else for:
- **Lines and circles of a located part:** a [`Caliper`](measure.md) or a `MetrologyModel`.
- **One edge instead of two walls:** an [`EdgeTracker`](edge-tracker.md).
- **A laser stripe roughly parallel to an image axis:** the [`laser` module](laser.md), which needs
  no prior.
- **Closed or branching curves:** the tracker does not handle them. Track several ribbons with one
  call each.
- **A ribbon with no known path:** find one first. On a clean part a skeletonised ridge filter is
  enough, because the tracker measures the centre and the width itself
  ([tests](../tools/ribbon_eval/README.md#results)).

## Track a ribbon

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::{RibbonConfig, RibbonTracker};
use vision_metrology::{Image, Point2f};

// A vertical light ribbon 40 px wide, centred on x = 100.
let img = Image::from_fn(200, 160, |x, _| match x {
    81..=119 => 200u8,
    80 | 120 => 120,
    _ => 40,
});

// The prior: 6 px off the ribbon's centreline.
let prior = Curve::open(vec![Point2f::new(94.0, 20.0), Point2f::new(94.0, 140.0)])
    .expect("two different points");
let mut tracker = RibbonTracker::new(RibbonConfig::default()).expect("a valid config");
let ribbon = tracker.track(&img, &prior, None).expect("a usable prior");

for s in &ribbon.samples {
    match s.hit {
        Ok(hit) => println!("{:?}: width {:.3}", s.point, hit.pair.width),
        Err(reason) => println!("{:?}: {}", s.point, reason.as_str()),
    }
}
let stats = ribbon.summary.stats.expect("the ribbon was found");
assert_eq!(ribbon.summary.support, 1.0);
assert!((stats.width_mean - 40.0).abs() < 0.05);
```

```python
import numpy as np
import vision_metrology as vm

image = np.full((160, 200), 40, dtype=np.uint8)  # or uint16, float32
image[:, 81:120] = 200
image[:, [80, 120]] = 120

prior = np.array([[94, 20], [94, 140]], dtype=np.float32)  # (N, 2)
tracker = vm.RibbonTracker(vm.RibbonConfig())
ribbon = tracker.track(image, prior)
print(ribbon.support, round(ribbon.width_mean, 2))  # 1.0 40.0
```

The defaults expect a *light* ribbon, 30 to 80 px wide. Set `polarity`, `min_width` and `max_width` for
yours first.

The tracker places stations every 4 px along the prior and looks for the two walls across each one.
It moves the curve onto what it found, up to three times by default. A stricter final stage then
measures along the refined curve and no longer moves it.

Reuse one tracker over a sequence: it keeps its buffers. A missing ribbon is not an error: every
station is rejected, with a reason. An invalid config or an unusable prior is an error, in Python a
`ValueError`.

## Read the result

| What | Rust, in [`TrackedRibbon`] | Python |
|---|---|---|
| Refined centreline, one point per station | `centerline` | `centerline` |
| Width and centre at a station | `samples[i].hit`: `pair.width`, `pair.center` | `width[i]`, `center[i]`, NaN where rejected |
| Why a station was rejected | `samples[i].hit`, the `Err` | `reject[i]` |
| Fraction of stations measured | `summary.support` | `support` |
| Longest run without a measurement, px | `summary.longest_gap` | `longest_gap` |
| Distance of the measured centres from the curve, px | `summary.stats`: `center_rms`, `center_max_dev` | `center_rms`, `center_max_dev` |
| Width over all stations, px | `summary.stats`: `width_mean`, `width_std`, `width_min`, `width_max` | the same names |
| Rejections, counted by reason | `summary.rejects` | `rejects` |
| Why the tracking stopped | `track.stop` | `stop` |

`stats` is `None` when no station was measured, and so are its values in Python.

The scan at a station runs along its `normal`, which points to the right of travel as drawn on
screen. `pair.first` is the wall to the left of travel, `pair.second` the one to the right. Reversing
the prior swaps them.

### Gate an inspection

Check these fields, not the curve alone:

```rust
use vision_metrology::measure::{RibbonStop, TrackedRibbon};

fn ribbon_ok(ribbon: &TrackedRibbon) -> bool {
    let Some(stats) = ribbon.summary.stats else {
        return false; // nothing was found
    };
    ribbon.track.stop != RibbonStop::TooFewValid
        && ribbon.summary.support >= 0.95
        && ribbon.summary.longest_gap <= 20.0      // px: the longest allowed interruption
        && stats.center_rms <= 0.25              // px: the curve sits on the measurements...
        && stats.center_max_dev <= 0.5           // ...everywhere, not just on average
        && stats.width_min >= 45.0               // px: the width your part allows
        && stats.width_max <= 55.0
}
```

- **In a gap the curve is a guess.** Where no station found the ribbon, the centreline is
  interpolated or extrapolated. `longest_gap` says how far.
- **`Converged` does not mean that the curve sits on the ribbon.** It says that the curve stopped
  moving. `center_rms` and `center_max_dev` are the evidence of fit.
- **`TooFewValid`** means that a pass found the ribbon at fewer than `min_support` of the stations, 20% by
  default, and left the curve where it was.

### Is it the right line?

**No number says so.** The tracker can follow a scratch, a shadow or a parallel ribbon, and measures it
as well as it would the ribbon. Every gate above then passes. This happens when the prior is beyond
the reach, or on a textured surface. Keep the prior within the reach, and check the width and the
position against what the part allows.

With [coupled pairing](#coupled-pairing) two numbers together say how good the found line is:
- `summary.support`;
- the `evidence` of the first pass, in `track.passes[0].path` (Python:
  `passes[0].path_evidence`): how much the walls stand out. It grows with their contrast.

The path's `margin` (`path_margin`) is low when a parallel line was nearly as good, and the station's `margin` says where.

On cracks in concrete, tracked from a prior up to 8 px off, a gate of support ≥ 0.55 and evidence ≥ 0.4 still accepts 32% of the calls
that left the crack, and rejects 28% of the good ones. Of the calls it accepts 4% are wrong, against
9% of all calls ([numbers](../tools/ribbon_eval/README.md#the-librarys-operator)). Set both limits on
images of your own surface, wrong lines included. With the default pairing only the support is
available, and it separates less.

## Choose the settings

| Setting | Default | Change it when |
|---|---|---|
| `polarity` | light | The ribbon is darker than its background |
| `min_width`, `max_width` | 30, 80 px | Always: set the range that the part allows, with some room |
| `track.max_offset` | 15 px | The prior can be further off than this. A wider reach also reaches more wrong lines |
| `track.threshold`, `measure.threshold` | 5 grey levels | Faint walls are missed (lower), or texture is taken for walls (raise). It is a [`Contrast`](measure.md#measureconfig) |
| `measure.max_obliquity` | 30°, in radians | The walls are [rough](#rough-or-faint-walls) |
| `measure.max_offset` | 3 px | The ribbon wiggles more tightly than the curve follows, and stations are rejected with `Offset` |
| `spacing` | 4 px | You need more or fewer stations. It does not change how stiff the curve is |
| `clearance` | off | Another edge close beside the ribbon could bias a wall: reject the station if one is nearer than this |
| `min_margin` | off | Two pairs of edges at a station are nearly as good: reject it. In (0, 1) |
| `tuning.bending_px` | 4 px | The prior is wrong locally, or the curve is noisy: [see below](#a-coarse-or-locally-wrong-prior) |
| `tuning.passes` | 3 | 1 with coupled pairing |

`track` holds the wide search of the tracking, `measure` the strict one of the final stage.

**In Python, `cfg.measure.sigma = 2` changes nothing,** and gives no error: `track`, `measure` and
`tuning` are copies. Change the copy and assign it back:
`m = cfg.measure; m.sigma = 2; cfg.measure = m`. A new `RibbonCaliper()` has the tracking defaults, also
when you use it for `measure`.

**The intensity settings are for an image of 0 to 255.** Both thresholds, `saturation` and
`absent_level` of [`RibbonCoupling`], and `saturation` of [`RibbonCapConfig`] are
`Contrast::GrayLevels`. For any other image state the full scale in each of them: 1023 for 10 bits,
4095 for 12, 65535 for 16 and 1 for 0 to 1
([how](measure.md#measureconfig)). When no station could have had an edge,
`summary.below_threshold` says so, in Python `hint`.

### Rough or faint walls

The final stage suits clean edges. On rough walls, such as those of a crack, it rejects many
stations that the tracking found, as `NoPair` or `NoEdge`. Set `measure.max_obliquity` to π,
which switches that check off, and lower `measure.threshold`. Neither changes where the curve goes,
only how many stations are measured
([on real cracks](evidence/ribbon.md#real-data-ribbon-tracking-on-damsegment-cracks)).

### A coarse or locally wrong prior

Each pass suppresses corrections shorter than about `2π · bending_px` along the curve, 25 px by
default. This holds back noise and single wrong pairs. It also means that a kink, a short bump or the
chords of a coarse polygon are corrected slowly, and can remain after the last pass.
`center_max_dev` shows what is left.

- **The prior is coarse or locally wrong:** set `bending_px` to 2 or 3. More noise reaches the
  curve. More passes help less.
- **The prior is smooth and the ribbon noisy:** set it up to 8.

The [measured trade-off](evidence/ribbon.md#the-bending-length) has the figures. A densely sampled
prior, or the previous result, avoids the problem.

### Coupled pairing

By default each station picks its walls on its own, so a wrong pair that is as strong as the ribbon's
is measured as well as the ribbon would be. `RibbonPairing::Coupled` chooses the walls of all stations
together, as one path along the curve. On cracks it stays on the right line
[more often](../tools/ribbon_eval/README.md#the-librarys-operator).

- Use it with `passes = 1`: a later pass searches around the line already chosen.
- `min_margin` must be `None`, and `clearance` becomes a cost instead of a gate.
- Where one wall is masked or off the image, the other is still measured. The station is then
  `OneSided` and has no width. The wall is in `samples[i].wall` (Python: `wall`, and `wall_side` for which of the two).
- [Judge the result](#is-it-the-right-line) by its support and its evidence together.

The next section shows it in code.

## Excluding an occluder

Pass a `u8` mask of the image's size: 0 hides a pixel, any other value keeps it. Both stages must use
the continuous derivative, or the call is an error.

```rust
use std::num::NonZeroUsize;
use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    RibbonConfig, RibbonCoupling, RibbonPairing, RibbonTracker, Derivative, TrackedRibbon,
};
use vision_metrology::{Error, ImageView};

fn masked(
    img: &ImageView<'_, u8>,
    mask: ImageView<'_, u8>,
    prior: &Curve,
) -> Result<TrackedRibbon, Error> {
    let mut cfg = RibbonConfig {
        pairing: RibbonPairing::Coupled(RibbonCoupling::default()),
        ..RibbonConfig::default()
    };
    cfg.tuning.passes = NonZeroUsize::MIN; // one pass
    cfg.track.profile.derivative = Derivative::Continuous;
    cfg.measure.profile.derivative = Derivative::Continuous;
    RibbonTracker::new(cfg)?.track(img, prior, Some(mask))
}
```

```python
import numpy as np
import vision_metrology as vm

image = np.full((160, 200), 40, dtype=np.uint8)
image[:, 81:120] = 200
image[60:80] = 255                               # something lies across the ribbon
mask = np.full(image.shape, 255, dtype=np.uint8)
mask[60:80] = 0
prior = np.array([[94, 20], [94, 140]], dtype=np.float32)

tracker = vm.RibbonTracker(vm.RibbonConfig(
    track=vm.RibbonCaliper(derivative="continuous"),
    # Not the defaults of RibbonCaliper, but those of the final stage:
    measure=vm.RibbonCaliper(derivative="continuous", max_offset=3, half_width=1, step=0.5,
                           max_obliquity=np.radians(30)),
    pairing=vm.RibbonCoupling(),
    tuning=vm.RibbonTuning(passes=1),
))
ribbon = tracker.track(image, prior, mask=mask)
print(ribbon.longest_gap)
ribbon.passes[0].path_evidence, ribbon.passes[0].path_margin
```

A sample that touches a hidden pixel is not used, so leave a margin around the walls you want to
measure. With `OffImage::Reject`, or with half-contrast edges, one hidden pixel rejects the
whole station.

## Measuring the ends

The stations measure across the ribbon, so they do not say where it stops. **A station past the end
can even pair noise.** Set `ends` to measure each end as an outline, whether round, square or cut at an
angle:

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::{RibbonCapConfig, RibbonConfig, RibbonTracker};
use vision_metrology::{Error, ImageView};

fn ends(img: &ImageView<'_, u8>, prior: &Curve) -> Result<(), Error> {
    let mut tracker = RibbonTracker::new(RibbonConfig {
        ends: Some(RibbonCapConfig::default()),
        ..RibbonConfig::default()
    })?;
    let ribbon = tracker.track(img, prior, None)?;
    let ends = ribbon.ends.expect("ends were asked for");
    for end in [&ends.start, &ends.end] {
        match &end.cap {
            Ok(cap) => println!("reaches {:.2} px past its chord", cap.extent),
            Err(why) => println!("not measured: {}", why.as_str()),
        }
    }
    Ok(())
}
```

```python
import numpy as np
import vision_metrology as vm

image = np.full((160, 200), 60, dtype=np.uint8)
image[10:150, 71:121] = 180                      # stops 10 px from the top and bottom
prior = np.array([[94, 20], [94, 140]], dtype=np.float32)

ends = vm.RibbonTracker(vm.RibbonConfig(ends=vm.RibbonCapConfig())).track(image, prior).ends
for end in (ends.start, ends.end):
    if end.cap is not None:
        end.station, end.cap.rim, end.cap.extent  # rim: (K, 2)
    else:
        end.reject                                # "open", "weak", ...
```

- **The outline at an end** is the walls up to `station`, then the `rim`. Drop the stations beyond
  `station`: they stay in the result as they were measured, noise included.
- **`extent`** is how far the rim reaches past the line between the two walls at `station`, its chord.
- **Not measured:**
  - `NoWalls`: no station to start from;
  - `Geometry`: the walls there are degenerate;
  - `Unobserved`: too much of the end is off the image or hidden;
  - `Weak`: the end's edge is too faint;
  - `Open`: nothing closes the ribbon within `reach`, 2 half widths by default. The prior may stop too
    short of the end.

  A faint end is `Weak` or `Open`: lower `min_evidence` for it.
- **Check `rim_evidence`.** Where it is low, or `None` (NaN in Python), nothing was seen there, and
  the rim only continues smoothly.
- **The corners of a square end are the least precise part:** the rim cuts across them
  ([accuracy](evidence/ribbon.md#ribbon-ends)).
- An end that curls back over itself cannot be measured.

`RibbonCapper` measures one end on its own, from two wall points and a direction.

## From frame to frame

The refined centreline is the next frame's prior: `Curve::open(ribbon.centerline.clone())` in Rust,
`ribbon.centerline` in Python. When the part moves, move the prior with it. A `ShapeMatch::reference_pose`, or
any other `Similarity2f` or `Affine2f`, maps each point: `reference_pose * p`.

`corr::displacement` measures a pure shift between two frames:

```rust
use vision_metrology::corr::{DisplacementConfig, DisplacementStatus, displacement};
use vision_metrology::{Error, ImageView, Point2f, Rect2f};

fn shifted(
    prev: &ImageView<'_, u8>,
    curr: &ImageView<'_, u8>,
    prior: &[Point2f],
) -> Result<Vec<Point2f>, Error> {
    let cfg = DisplacementConfig {
        // A textured window that moves with the ribbon.
        window: Rect2f { x: 300.0, y: 200.0, width: 96.0, height: 96.0 },
        ..DisplacementConfig::default()
    };
    let d = displacement(prev, curr, &cfg)?;
    match (d.status, d.shift) {
        (DisplacementStatus::Accepted, Some(shift)) => {
            Ok(prior.iter().map(|&p| p + shift).collect())
        }
        _ => Err(Error::Degenerate("the window was not found")),
    }
}
```

- **Set `search`** to the largest motion you expect, 12 px by default.
- **Keep the window at least `search` pixels from every image edge.** If its content leaves the
  image, the call can return a wrong shift with a high score. The status is mostly, not always,
  `ImageEdge` then.
- **Use a window with texture in both directions.** A straight ribbon alone does not fix the shift along
  itself, and the status is `NotFixed` or `SearchBoundary`. If the ribbon runs within a few degrees of
  an image axis, set that axis's search radius to 0: the shift along it is then 0.

## In millimetres

Measure in pixels, then convert. For the width at a station, convert its two wall points,
`pair.first.p` and `pair.second.p` (Python: `first` and `second`), with
[`pixel_to_plane`](metric.md#measure-on-a-plane), and take their distance.
[`Curve::to_plane`](metric.md#a-traced-curve-in-millimetres) converts the centreline.

## When it fails

Start with the most frequent reason in `rejects`:

| Reason (Python) | Usual cause |
|---|---|
| `Caliper(NoEdge)` (`"no_edge"`) | The ribbon is missing there, or the threshold is too high |
| `Caliper(OffImage)` (`"off_image"`) | The station's walls lie outside the image |
| `NoPair` (`"no_pair"`) | Only one wall was found, or `polarity` is wrong. On rough walls: [the obliquity check](#rough-or-faint-walls) |
| `Caliper(TooOblique)` (`"too_oblique"`) | No edge passed the obliquity check |
| `Width` (`"width"`) | The width range does not fit the ribbon |
| `Offset` (`"offset"`) | The ribbon is further from the curve than the stage's `max_offset`: the prior is too far off, or the tracking did not get there |
| `Clearance` (`"clearance"`) | Another edge lies beside the ribbon |
| `Ambiguous` (`"ambiguous"`) | A second pair scores nearly as well |
| `Absent`, `OneSided` (`"absent"`, `"one_sided"`) | Coupled pairing found no wall, or only one |

A large `center_rms` or `center_max_dev` has other causes:
- the tracking ran out of passes: `stop` is `PassLimit`, and the last pass's
  `solve.correction_max` is large;
- the prior is [wrong locally](#a-coarse-or-locally-wrong-prior);
- the ribbon itself bends within less than `2π · bending_px`.

### Seeing why

`explain_ribbon`, in Python `tracker.explain`, tracks once more and keeps the evidence of every
station. The result is the same as that of `track`. It allocates much more, so keep it out of
the inspection loop.

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::RibbonTracker;
use vision_metrology::measure::diagnostics::explain_ribbon;
use vision_metrology::{Error, ImageView};

fn why(tracker: &mut RibbonTracker, img: &ImageView<'_, u8>, prior: &Curve) -> Result<(), Error> {
    let trace = explain_ribbon(tracker, img, prior, None)?;
    for (i, st) in trace.measure.iter().enumerate() {
        if let Err(reason) = st.hit {
            let edges = st.caliper.edges.len();
            println!("station {i}: {}, {edges} edges, window {:?}", reason.as_str(), st.window);
        }
    }
    Ok(())
}
```

```python
import numpy as np
import vision_metrology as vm

image = np.full((160, 200), 40, dtype=np.uint8)  # no ribbon
prior = np.array([[94, 20], [94, 140]], dtype=np.float32)
trace = vm.RibbonTracker(vm.RibbonConfig()).explain(image, prior)
for i, st in enumerate(trace.measure):
    if st.reject is not None:
        i, st.reject, len(st.caliper.edges), st.window
```

- `measure` holds the final stage's stations, `passes` those of each tracking pass.
- `window` is where the middle of a pair had to lie, in pixels along the normal.
- `caliper` is the station's [caliper trace](measure.md#seeing-why), with every edge it found. With
  `"off_image"`, all of these lie outside the image.
- In a pass, a measured station with a weight near 0 disagreed with its neighbours and was ignored.

## Limitations

- **An edge within about 2 px of a wall merges with it.** The wall is then biased, and
  `clearance` does not see it ([how much](evidence/ribbon.md#the-ribbon-tracker)).
- **Tight bends bias the centre.** On a bend of radius `R` it is pulled towards the inside by about
  `half_width² / (6R)`. The `half_width` of `track` and `measure` is how far each strip averages
  along the curve, 2 and 1 px by default: lower it there.
- **A tilted normal makes the width read long,** by `1 / cos` of the tilt. A larger
  `tangent_window_px`, 10 by default, tilts it where the curvature changes. A smaller one is noisier
  on a coarse prior.
- **Errors of the prior shorter than `2π · bending_px`** shrink from pass to pass and can remain, even
  under `Converged` ([what to do](#a-coarse-or-locally-wrong-prior)).
- **`Locate::HalfContrast` is fragile near other edges:** one edge that cannot be located rejects the
  whole station. `Locate::MidpointCrossing` is not allowed.

## See also

- [Accuracy, ends, convergence and real cracks](evidence/ribbon.md), and
  [how the tracker works](evidence/ribbon.md#how-the-tracker-works).
- [Speed](evidence/speed.md#ribbon-tracking).
- [`examples/ribbon_track.rs`](../crates/vision-metrology/examples/ribbon_track.rs): a synthetic ribbon
  with gaps and an interfering line.
- [Measuring a located part](measure.md): the caliper that the tracker is built on.

[`RibbonTracker`]: ../crates/vision-metrology/src/measure/ribbon/mod.rs
[`TrackedRibbon`]: ../crates/vision-metrology/src/measure/ribbon/result.rs
[`RibbonCoupling`]: ../crates/vision-metrology/src/measure/ribbon/coupling.rs
[`RibbonCapConfig`]: ../crates/vision-metrology/src/measure/ribbon/cap_config.rs
