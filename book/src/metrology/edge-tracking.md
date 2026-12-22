# Single-Edge Tracking

A part outline, a seam or a step is one boundary along a curve that is already roughly
known. `vision_metrology::measure::EdgeTracker` follows it from a prior
[`Curve`](curve-geometry.md), open or closed: a strip caliper at every station along the prior's normal, a
selection of one edge or none per station, and a robust smoothing of the chosen offsets.

## Candidates and Their Score

Each strip scans from $-\mathbf{n}$ to $+\mathbf{n}$ and keeps every edge of the configured
polarity inside the search window as a candidate. A candidate of strength $g$ (the
derivative response per pixel) scores

$$e(g) = \frac{g/s}{1 + g/s}$$

with $s$ the `saturation`, so strength saturates: an edge twice as strong as a clear one is
not twice as convincing. An expected offset $u_0$ with scoring width $w$ adds the bounded
penalty $\lambda\,(1 - e^{-z^2/2})$, $z = (u - u_0)/w$. By default the edge is expected
on the prior ($u_0 = 0$, $w = 7$ px, $\lambda = 1$): this is what separates the edge from a
parallel one of the same polarity. Without it a parallel edge can take the whole curve
with nothing in the result to show it.

The polarity has no default. `EdgeTrackConfig::new(polarity)` takes it; `Any` is
selectable, but on a thin bar the wall it follows is arbitrary.

## The Coupled Selection

`EdgeSelection::Independent` takes each station's best candidate. `EdgeSelection::Coupled`,
the default, chooses all stations together: the path that minimises

$$\sum_i h\,c_i(u_i) \;+\; \sum_i \beta\,\frac{(u_{i+1} - u_i)^2}{h} \;+\; \gamma\,\#\text{switches}$$

over one offset or *absent* per station, where $h$ is the station spacing, $c_i$ the
negated score, and absence costs what an edge of strength `absent_level` would earn. The
minimum is exact, by dynamic programming on the same layered min-path core the bead
tracker's coupled pairing uses. A weaker edge that continues the curve beats a stronger one
that does not, and a gap is called absent instead of being filled with a stray edge.

Each station's *margin* is the extra cost of the best path that answers differently
there. It is always finite. The summary reports the lower quartile: it drops when a
parallel edge competes.

## Observations and the Curve

The result keeps two things apart:

- `stations[i].hit` is the native observation: `Ok(EdgeHit)` with the caliper's subpixel
  edge, its offset, strength, residual and smoothing weight, or `Err(EdgeReject)` with the
  reason (the caliper's, `Masked`, `Offset` or `Absent`);
- `curve` is the Huber-weighted Whittaker smoothing of the observed offsets, bridged
  across the stations without one.

A bridged station is never reported as observed. `summary` gives the support fraction, the
longest gap, the residuals, and a typed rejection when the run should not be trusted.

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::curve::Curve;
use vision_metrology::measure::{EdgeTrackConfig, EdgeTracker, PolaritySelect};
# use vision_metrology::{Image, Point2f};
#
# let image = Image::<u8>::from_fn(200, 100, |_, y| if y < 50 { 180 } else { 60 });
# let prior = Curve::open(vec![Point2f::new(20.0, 48.0), Point2f::new(180.0, 48.0)])?;

let cfg = EdgeTrackConfig::new(PolaritySelect::Falling);
let mut tracker = EdgeTracker::new(cfg)?;
let edge = tracker.track(&image, &prior, None)?;
if edge.summary.reject.is_none() {
    let refined: &Curve = &edge.curve;
    let observed = edge.stations.iter().filter_map(|s| s.hit.ok());
#     assert!((refined.points()[0].y - 49.5).abs() < 0.2);
#     assert!(observed.count() > 0);
}
# assert!(edge.summary.reject.is_none());
# Ok(())
# }
```

## Choosing a Selection

On a clean scene the two selections give the same curve. They differ beside a parallel stripe:
where the edge fades or the stripe is stronger, the independent selection jumps to the stripe and
the coupled one stays on the edge. The
[performance report](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/performance.md)
has the measurements.

## Closed Curves

A closed prior is tracked once round, with one station per interval and none repeated.
The path is then the cheapest *cycle*: the step from the last station back to the first
costs what every other step costs. The solver cuts the ring at its least ambiguous
station, bounds every state of that station from below with two half passes, and solves
an ordinary path for the states in the order of their bounds until the next bound is no
better than the best cycle found.
The smoother's penalty wraps in the same way, and its system, a band with two corner
blocks, is solved exactly by eliminating the last two unknowns. Neither is an
approximation: the first station is a station like any other, and the result does not
depend on where the prior starts beyond the measurement's own noise.
