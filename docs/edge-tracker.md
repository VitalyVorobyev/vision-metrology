# Tracking an edge

A part outline, a seam or a step usually has a path that is already roughly known: from a
segmentation mask, a CAD outline placed by a pose, or the previous frame. `EdgeTracker`
takes that path as a prior [`Curve`](curve.md), open or closed, and returns:
- the refined curve, one vertex per station;
- the native observation at every station: the edge a strip caliper found there, or the
  reason it found none;
- a summary that says how much of the curve rests on observations.

```text
prior ─► stations ─► strips along the normals ─► edge candidates
                                                      │
              one candidate or none per station ◄─────┘   (independent, or one coupled path)
                          │
                          ├─► observations: an edge or a reason, per station
                          └─► robust smoothing, bridged across the gaps ─► refined curve
```

Its cost grows with the number and length of the strips, not with the image area.

## When to use it

- **One boundary along a known approximate curve.** Each station measures along its own
  normal, so the tool follows any curve, open or closed, whose prior is within the
  search half-width of the edge.
- **Use [`RibbonTracker`](ribbon.md) instead** when the object has two walls and a width.
- **Use a [`Caliper`](measure.md) or a `MetrologyModel` instead** for the lines and
  circles of a located part.

## A first call

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::{EdgeTrackConfig, EdgeTracker, PolaritySelect};
use vision_metrology::{Image, Point2f};

// A vertical step at x = 99.5: dark on the left, bright on the right.
let (w, h) = (200usize, 160usize);
let data: Vec<u8> = (0..w * h).map(|i| if i % w >= 100 { 200 } else { 40 }).collect();
let img = Image::from_vec(w, h, data).unwrap();

// A prior 4 px off the edge, running down the image: its normal points to −x, so the
// step falls from bright to dark along each scan.
let prior = Curve::open(vec![Point2f::new(96.0, 20.0), Point2f::new(96.0, 140.0)]).unwrap();
let cfg = EdgeTrackConfig::new(PolaritySelect::Falling);
let mut tracker = EdgeTracker::new(cfg).unwrap();
let edge = tracker.track(&img.as_view(), &prior, None).unwrap();

assert!(edge.curve.points().iter().all(|p| (p.x - 99.5).abs() < 0.05));
assert_eq!(edge.summary.support, 1.0);
```

`EdgeTracker` owns its caliper and every buffer. Reuse it from frame to frame: after the
first call at a given size, `track` allocates only its result.

## Conventions

- **Stations.** An open prior is resampled to `round(L / spacing) + 1` stations, uniform
  in arc length, in the prior's direction. A closed prior gets `round(L / spacing)` of
  them, at least 3, one per interval round the loop, the first on the prior's first
  vertex. The tracker measures once on them and does not move them.
- **Normal.** A station's tangent `t` is the chord over `±tangent_window_px` of arc
  length; its normal is `n = (−t_y, t_x)`. With y down, that is to the right of travel as
  drawn on screen. Reversing the prior reverses both.
- **Offsets** are signed distances along `+n`, in pixels.
- **Polarity.** Each strip scans from `−n` to `+n`. `PolaritySelect::Rising` is dark to
  bright along that scan, `Falling` bright to dark. The config has no default for it:
  `EdgeTrackConfig::new(polarity)` takes it. `Any` accepts either and remains available,
  but on a thin bar or a line, whose two walls both lie in the search window, which wall
  is followed is then arbitrary.

## The config

| Field | Default | Meaning |
|---|---|---|
| `polarity` | none: required | The edge's polarity along the scan |
| `spacing` | 4 px | Station spacing along the prior |
| `max_offset` | 10 px | Search half-width along the normal |
| `caliper` | half-width 1 px, threshold 5 grey levels per px, continuous profile, σ 1 px | The strip caliper of every station |
| `saturation` | 10 grey levels per px | The derivative response at which an edge's score is half its ceiling |
| `expected` | on the prior, width 7 px, weight 1 | The expected offset and its scoring width |
| `selection` | `Coupled` | How one candidate per station is chosen |
| `tuning` | bending 4 px, Huber 1 px, `min_support` 0.2 | The smoothing and the run-level rejection |

`EdgeTrackConfig::new(polarity)` fills in every other field. `EdgeTracker::new` returns
`Error::InvalidConfig` for a value out of range.

The threshold, the saturation and the absent level are derivative responses
per pixel of scan, whatever the profile's `step`. Each is a
[`Contrast`](measure.md#measureconfig), by default in grey levels of an 8-bit image, so the
defaults also fit `u16` and `f32` images.

### Selection

Every edge of the configured polarity inside the search window is a candidate. Its score
is a saturating function of its strength `g`, the derivative response per px:
`e(g) = (g/s)/(1 + g/s)` with `s = saturation`, so that an edge twice as strong as an
already clear one is not twice as convincing.

- **`EdgeSelection::Independent`** takes each station's best candidate on its own. It is
  the right choice only when nothing in the window competes with the edge.
- **`EdgeSelection::Coupled(EdgeCoupling)`**, the default, chooses all stations together
  as one exact path. A step in offset between neighbouring stations costs
  `stiffness · Δ² / spacing` and may not exceed `max_slope` px per px of curve; a station
  may also be absent, which scores as an edge of strength `absent_level` would, and
  switching between present and absent costs `switch_cost`. A weaker edge that continues
  the curve beats a stronger one that does not, and inside a gap the path prefers
  absence to a stray edge.

### The expected offset

Strength and continuity cannot tell two parallel edges of the same polarity apart. The
expectation does: `EdgeExpectation { offset, width, weight }` takes
`weight · (1 − exp(−z²/2))` off a candidate's score, with
`z = (candidate offset − offset) / width`. The default expects the edge on the prior
(`offset` 0) with a width of 7 px and a weight of 1, the full score of a saturated edge.

It has two effects:

- **The nearer edge wins.** A parallel edge 8 px from the prior loses 0.48 of score to an
  edge on the prior, and a station in a gap prefers absence to it.
- **The search narrows.** Absence loses nothing, so the coupled path calls an edge absent
  once its score less the loss falls below the absent level's. With the defaults that is
  about 5 px from the prior for an edge at the saturation response (10 per px) and about
  9 px for a strong one (50 per px). A 120 DN step is observed with the prior 8 px off
  and absent with it 9.7 px off.

Set `offset` when the edge is known to sit to one side of the prior. For a prior that may
be further off than the default allows, widen `width`, or track twice: the second call
starts from the first call's refined curve.

`expected: None` removes the term. Then nothing but strength and continuity separates the
edge from a parallel one, and the result can be silently wrong
([limitations](#limitations)). Use it only when nothing in the search window runs parallel
to the edge.

### The mask

`track` takes an optional `u8` mask the size of the image; 0 excludes a pixel. An edge is
a candidate only when no excluded pixel lies within the derivative kernel's reach of it,
`4σ + 1` px, along the scan or beyond the strip's sides. Every pixel of that box is
tested, so one excluded pixel is enough at any orientation. A station that the mask leaves
without a candidate is rejected as `Masked`. Mask the things that produce edges but are not
the object: a clamp, a glare patch, an occluding part.

## Reading the result

`TrackedEdge` keeps the smoothed curve and the observations apart.

- `curve`: the refined `Curve`, one vertex per station: the station moved by `smoothed`
  along its normal. Across stations without an observation the curve is bridged by the
  smoothing; past the last observation of an open curve it continues on its last slope.
  It is closed when the prior is.
- `stations[i]`: the station's `point`, `tangent` and `normal`, its `smoothed` offset,
  and `hit`:
  - `Ok(EdgeHit)`: the caliper's `edge` (its subpixel point, strength and polarity), its
    `offset`, its `strength` per px, its `residual` to the smoothed curve and the
    `weight` the robust smoothing gave it;
  - `Err(EdgeReject)`: `Caliper(reason)` when the strip found nothing (`NoEdge`,
    `OffImage`, ...), `Masked`, `Offset` when its edges were outside the window, and
    `Absent` when the coupled path passed over the candidates it had.
- `stations[i].margin`: how much more the best different answer at that station costs.
  A different answer is an edge further than `margin_tol_px` from the chosen one, or,
  with the coupled selection, absence. It is always finite, and small where a second
  edge competes. It is `None` where the station observed nothing, and where there is no
  different answer: with independent selection, a station whose strip holds one
  candidate.

A bridged station is never an observation. Code that fits a model to the edge should use
the observations with their weights; code that needs a continuous path uses the curve.

`summary` describes the run:

| Field | Meaning |
|---|---|
| `n_observed`, `support` | Stations with an observation, and their fraction |
| `longest_gap` | The longest run of stations without one, in px of curve; on a closed curve a run may pass the first station |
| `residual_rms`, `residual_max` | The observations against the refined curve, px |
| `margin` | The lower quartile of the stations' margins: low when a parallel edge competes |
| `rejects` | Counts by reason |
| `reject` | `None`, or why the run is not to be trusted: `TooFewObserved` (support below `min_support`), `GapTooLong` (above `max_gap`) |

An edge that is missing, partly or wholly, is an `Ok` result with those stations
rejected. `track` returns an error only for arguments it cannot track: a mask of another
size, or a prior whose stations coincide.

## Closed priors

A prior built with `Curve::closed` is tracked once round as a loop. The selection, the
margins and the smoothing all wrap, so the loop has no seam:

- **The first station is a station like any other.** The coupled path is the best closed
  path, exactly, and the smoothing penalises the bend between the last station and the
  first as it does every other. On the accuracy fixtures the step and the bend of the
  refined curve at the first station are within 7% of the median elsewhere.
- **The start vertex changes the stations, not the edge.** A prior that starts at another
  vertex puts its stations elsewhere along the same loop. The refined curves agree to
  the accuracy of the measurement (0.05 px at worst on the fixtures, at 2 DN of noise),
  and to 2·10⁻⁵ px when the stations coincide.
- **A gap or a masked region across the first station** is bridged as it is anywhere
  else, and `longest_gap` counts it as one run.
- **Direction.** A closed curve with a positive `signed_area` runs clockwise on screen and
  its normals point inwards. `segment::boundaries_of_mask` returns outer loops that way,
  so a bright part on a dark ground is `PolaritySelect::Rising`.

**A rough prior shows in the result.** The tracker moves the prior by a smooth offset, so
the corners of a coarse polygon stay in the refined curve at the scale of their sagitta.
For a prior taken from a mask, track twice: first with `tuning.bending_px` at 1 px, which
lets the curve follow each station's edge, then from that curve with the defaults. The
[example](#example) does this.

**Margins on a closed prior can be lower bounds.** Pricing a rival of a closed path
exactly can take many solves when nothing in the window stands out, so the tracker spends
at most eight refinements on it. A rival it has not priced exactly counts as the least it
could cost: a margin is never overstated, and the small margins, at the ambiguous
stations, are exact. On a clear edge every margin is exact.

A closed prior costs one more path solve when the coupled selection is used: about 8% of
a call at the defaults, and up to 16% on the measured frames with no edge to follow
([performance](evidence/edge-tracker.md#the-edge-tracker)).

## From frame to frame

The tracker does no temporal bookkeeping. The caller supplies each frame's prior: the
previous refined curve moved by the predicted motion.

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::{EdgeTracker, TrackedEdge};
use vision_metrology::{Error, ImageView, Vec2f};

fn next_frame(
    tracker: &mut EdgeTracker,
    frame: &ImageView<'_, u8>,
    previous: &TrackedEdge,
    predicted_shift: Vec2f,
) -> Result<TrackedEdge, Error> {
    let moved = previous.curve.points().iter().map(|&p| p + predicted_shift).collect();
    tracker.track(frame, &Curve::open(moved)?, None)
}
```

Check `summary.reject` and `summary.support` before handing a result on: a curve bridged
over most of its length follows the prior, not the image.

A prior that is further off than `max_offset`, or rotated so that its ends leave the
window, needs a wider window or a second call from the first call's refined curve.

## Seeing why

`measure::diagnostics::explain_edge` runs the same track and keeps every station's
evidence: its search window, its strip, and the caliper's whole trace (the profile, the
derivative, every edge and the caliper's own rejection). `trace.result` is exactly what
`track` returns for the same arguments.

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::EdgeTracker;
use vision_metrology::measure::diagnostics::explain_edge;
use vision_metrology::{Error, Image};

fn why(tracker: &mut EdgeTracker, img: &Image<u8>, prior: &Curve) -> Result<(), Error> {
    let trace = explain_edge(tracker, &img.as_view(), prior, None)?;
    for (station, seen) in trace.result.stations.iter().zip(&trace.stations) {
        if station.hit.is_err() {
            println!("{:?}: {} edges on the strip", station.hit, seen.caliper.edges.len());
        }
    }
    Ok(())
}
```

## Limitations

- **Without an expectation a parallel edge can take the whole curve, silently.** With
  `expected: None`, an edge of the same polarity that runs parallel to the true one inside
  the search window is a second complete path. Moving between two edges several pixels
  apart costs the path a fixed amount, and strength saturates, so once the true edge has
  a gap, staying on the parallel edge from end to end is the cheaper path. On a 120 DN
  step with a gap of 40 px and a parallel step of 83 DN 8 px away, every one of 71
  stations locks onto the parallel edge, with a support of 1.0, residuals below 0.05 px
  and no rejection: nothing in the result shows it. A 40 DN parallel step is followed
  only through the gap. The default expectation is the remedy: with it the same scenes,
  up to a parallel step of 115 DN and a gap of 80 px, give no wrong lock, and the gap's
  stations are absent.
- **A very long gap beside an equally strong parallel edge.** With the default
  expectation, a parallel step of 115 DN 8 px from a 120 DN wall is followed through a
  gap of 160 px, 57% of the curve; the wall is still followed outside the gap, and an
  83 DN one is not followed. Mask the gap, narrow `max_offset`, lower the expectation's
  `width`, or set `max_gap` so that such a run is rejected.
- **The expectation limits how far off the prior can be**
  ([The expected offset](#the-expected-offset)).
- **Heavy blur.** At a blur σ of 3 px the position RMS on the fixture is 0.36 px, and
  under 1% of the stations lock onto noise
  ([performance and accuracy](evidence/edge-tracker.md#the-edge-tracker)).
  `Derivative::DerivativeOfGaussian` in `caliper.profile` is about a third quieter there
  and an order of magnitude faster; the continuous default is more accurate on sharp
  edges.
- **Corners.** The smoothing rounds a corner over about `2π · bending_px`, and stations
  near it scan obliquely. Split the prior at corners.
- **One call measures once.** The stations stay on the prior. Tangents and normals are
  the prior's, not the edge's.

## Python

```python
import numpy as np
import vision_metrology as vm

# A step at x = 98, bright on the right, and a dark disc with `outline` just inside its rim.
yy, xx = np.mgrid[0:160, 0:200]
image = np.where(xx < 98, 60, 120).astype(np.uint8)
disc = np.where(np.hypot(xx - 100, yy - 80) < 50, 60, 120).astype(np.uint8)
t = np.radians(np.arange(0, 360, 5))
outline = np.stack([100 + 48 * np.cos(t), 80 + 48 * np.sin(t)], axis=1).astype(np.float32)
mask = np.full(image.shape, 255, dtype=np.uint8)

tracker = vm.EdgeTracker(vm.EdgeTrackConfig("falling", max_offset=10.0))  # polarity is required
prior = np.array([[96.0, 20.0], [96.0, 140.0]], dtype=np.float32)   # (N, 2), open
edge = tracker.track(image, prior)             # uint8, uint16 or float32
edge = tracker.track(image, prior, mask=mask)  # uint8, zeros excluded
loop = tracker.track(disc, outline, closed=True)   # the last point joins the first
loop.closed            # True: `loop.curve` is a closed curve

edge.curve             # (N, 2) float32: the refined curve
edge.observed          # (N,) bool
edge.edge, edge.offset, edge.strength, edge.residual   # NaN where not observed
edge.station_reject    # per station: None, or "no_edge", "masked", "offset", "absent", ...
edge.support, edge.longest_gap, edge.residual_rms, edge.margin
edge.reject            # None, "too_few_observed" or "gap_too_long"

cfg = vm.EdgeTrackConfig("falling", selection="independent")
cfg = vm.EdgeTrackConfig("falling", expected=vm.EdgeExpectation(offset=2.0, width=4.0))
cfg = vm.EdgeTrackConfig("falling", expected=None)   # no expectation: see Limitations
trace = tracker.explain(image, prior)   # trace.result, trace.windows, trace.calipers
```

An invalid config, a prior with fewer than two points (three when closed), a non-finite
point or no length, or a mask of another size raises `ValueError`. A missing edge does not
raise.

## Example

[`examples/edge_tracker.rs`](../crates/vision-metrology/examples/edge_tracker.rs) follows
one wall of a synthetic ribbon from a perturbed prior, past a gap beside a parallel
stripe, with both selections, checks the result against the truth and writes an overlay.

```text
cargo run --release -p vision-metrology --example edge_tracker -- --out edge.png
```

[`examples/part_outline.rs`](../crates/vision-metrology/examples/part_outline.rs) measures
a part's outline in millimetres: a threshold, the mask's boundary as a closed prior, the
edge tracked round it on the image, the curve mapped onto the calibrated plane, and offset
paths taken there. Every step is scored against the known outline; the tracked outline is
within 0.007 mm RMS at 5 px per mm.

```text
cargo run --release -p vision-metrology --example part_outline
```
