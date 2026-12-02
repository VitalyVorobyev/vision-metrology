# Tracking an edge

A part outline, a seam or a step usually has a path that is already roughly known: from a
segmentation mask, a CAD outline placed by a pose, or the previous frame. `EdgeTracker`
takes that path as an open prior [`Curve`](curve.md) and returns:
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
  normal, so the tool follows any open curve whose prior is within the search half-width
  of the edge.
- **Use [`BeadTracker`](bead.md) instead** when the object has two walls and a width.
- **Use a [`Caliper`](measure.md) or a `MetrologyModel` instead** for the lines and
  circles of a located part.
- **It does not cover** closed curves: `track` rejects a closed prior. Open the curve
  and track it in overlapping pieces.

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
let cfg = EdgeTrackConfig { polarity: PolaritySelect::Falling, ..Default::default() };
let mut tracker = EdgeTracker::new(cfg).unwrap();
let edge = tracker.track(&img.as_view(), &prior, None).unwrap();

assert!(edge.curve.points().iter().all(|p| (p.x - 99.5).abs() < 0.05));
assert_eq!(edge.summary.support, 1.0);
```

`EdgeTracker` owns its caliper and every buffer. Reuse it from frame to frame: after the
first call at a given size, `track` allocates only its result.

## Conventions

- **Stations.** The prior is resampled to `round(L / spacing) + 1` stations, uniform in
  arc length, in the prior's direction. The tracker measures once on them and does not
  move them.
- **Normal.** A station's tangent `t` is the chord over `±tangent_window_px` of arc
  length; its normal is `n = (−t_y, t_x)`. With y down, that is to the right of travel as
  drawn on screen. Reversing the prior reverses both.
- **Offsets** are signed distances along `+n`, in pixels.
- **Polarity.** Each strip scans from `−n` to `+n`. `PolaritySelect::Rising` is dark to
  bright along that scan, `Falling` bright to dark, `Any` either. Set it whenever it is
  known: it removes half of the wrong candidates before any selection.

## The config

| Field | Default | Meaning |
|---|---|---|
| `polarity` | `Any` | The edge's polarity along the scan |
| `spacing` | 4 px | Station spacing along the prior |
| `max_offset` | 10 px | Search half-width along the normal |
| `caliper` | half-width 1 px, threshold 5, continuous profile, σ 1 px | The strip caliper of every station |
| `saturation` | 10 per px | The derivative response at which an edge's score is half its ceiling |
| `expected` | `None` | An expected offset and its scoring width |
| `selection` | `Coupled` | How one candidate per station is chosen |
| `tuning` | bending 4 px, Huber 1 px, `min_support` 0.2 | The smoothing and the run-level rejection |

`EdgeTracker::new` returns `Error::InvalidConfig` for a value out of range.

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

Continuity cannot tell two parallel edges apart when the wrong one is stronger everywhere.
`expected: Some(EdgeExpectation { offset, width, weight })` adds a bounded penalty,
`weight · (1 − exp(−z²/2))` with `z = (candidate offset − offset) / width`, in units of a
saturated edge's score. Use it when the prior is known to be closer to the true edge than
to its neighbour, with `width` about the prior's uncertainty.

### The mask

`track` takes an optional `u8` mask the size of the image; 0 excludes a pixel. An edge is
a candidate only when no excluded pixel lies within the smoothing kernel's reach of it,
`⌈3σ⌉` px, along the scan or beyond the strip's sides. A station that the mask leaves
without a candidate is rejected as `Masked`. Mask the things that produce edges but are not
the object: a clamp, a glare patch, an occluding part.

## Reading the result

`TrackedEdge` keeps the smoothed curve and the observations apart.

- `curve`: the refined `Curve`, one vertex per station: the station moved by `smoothed`
  along its normal. Across stations without an observation the curve is bridged by the
  smoothing; past the last observation it continues on its last slope.
- `stations[i]`: the station's `point`, `tangent` and `normal`, its `smoothed` offset,
  and `hit`:
  - `Ok(EdgeHit)`: the caliper's `edge` (its subpixel point, strength and polarity), its
    `offset`, its `strength` per px, its `residual` to the smoothed curve and the
    `weight` the robust smoothing gave it;
  - `Err(EdgeReject)`: `Caliper(reason)` when the strip found nothing (`NoEdge`,
    `OffImage`, ...), `Masked`, `Offset` when its edges were outside the window, and
    `Absent` when the coupled path passed over the candidates it had.
- `stations[i].margin`: how much worse the best different answer at that station is,
  absence or an edge further than `margin_tol_px` away. A small margin means a competing
  edge; infinity means none.

A bridged station is never an observation. Code that fits a model to the edge should use
the observations with their weights; code that needs a continuous path uses the curve.

`summary` describes the run:

| Field | Meaning |
|---|---|
| `n_observed`, `support` | Stations with an observation, and their fraction |
| `longest_gap` | The longest run of stations without one, in px of curve |
| `residual_rms`, `residual_max` | The observations against the refined curve, px |
| `margin` | The lower quartile of the stations' margins: low when a parallel edge competes |
| `rejects` | Counts by reason |
| `reject` | `None`, or why the run is not to be trusted: `TooFewObserved` (support below `min_support`), `GapTooLong` (above `max_gap`) |

An edge that is missing, partly or wholly, is an `Ok` result with those stations
rejected. `track` returns an error only for arguments it cannot track: a closed prior, a
mask of another size, or a prior whose stations coincide.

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
use vision_metrology::measure::diagnostics::explain_edge;

let trace = explain_edge(&mut tracker, &img.as_view(), &prior, None)?;
for (station, seen) in trace.result.stations.iter().zip(&trace.stations) {
    if station.hit.is_err() {
        println!("{:?}: {} edges on the strip", station.hit, seen.caliper.edges.len());
    }
}
```

## Limitations

- **A parallel edge through a long gap.** The coupled path calls a gap absent as long as
  what it would gain by following a stray edge through it is less than what leaving and
  rejoining the true edge costs. That gain grows with the gap's length and the cost does
  not, so a parallel edge that continues through a long enough gap is followed. On the accuracy fixture a stripe two thirds as strong as the edge, 9 px
  from it, is ignored through a 40 px gap; one stronger than the edge is followed.
  Mask the gap, set `expected`, narrow `max_offset`, or raise `switch_cost`.
- **A stronger parallel edge everywhere** wins without `expected`.
- **Heavy blur.** At a blur σ of 3 px the position RMS on the fixture is 0.4 px, and
  about 1% of the stations lock onto noise
  ([performance and accuracy](performance.md#the-edge-tracker)).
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

tracker = vm.EdgeTracker(vm.EdgeTrackConfig(polarity="falling", max_offset=10.0))
prior = np.array([[96.0, 20.0], [96.0, 140.0]], dtype=np.float32)   # (N, 2), open
edge = tracker.track(image, prior)             # uint8, uint16 or float32
edge = tracker.track(image, prior, mask=mask)  # uint8, zeros excluded

edge.curve             # (N, 2) float32: the refined curve
edge.observed          # (N,) bool
edge.edge, edge.offset, edge.strength, edge.residual   # NaN where not observed
edge.station_reject    # per station: None, or "no_edge", "masked", "offset", "absent", ...
edge.support, edge.longest_gap, edge.residual_rms, edge.margin
edge.reject            # None, "too_few_observed" or "gap_too_long"

cfg = vm.EdgeTrackConfig(selection="independent")
cfg = vm.EdgeTrackConfig(expected=vm.EdgeExpectation(offset=0.0, width=3.0))
trace = tracker.explain(image, prior)   # trace.result, trace.windows, trace.calipers
```

An invalid config, a prior with fewer than two points, a non-finite point or no length, or
a mask of another size raises `ValueError`. A missing edge does not raise.

## Example

[`examples/edge_tracker.rs`](../crates/vision-metrology/examples/edge_tracker.rs) follows
one wall of a synthetic ribbon from a perturbed prior, past a gap beside a parallel
stripe, with both selections, checks the result against the truth and writes an overlay.

```text
cargo run --release -p vision-metrology --example edge_tracker -- --out edge.png
```
