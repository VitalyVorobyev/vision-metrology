# ADR-0024: The single-edge tracker is the one-wall case of the coupled extraction

- Status: Accepted
- Date: 2026-12-02

## Context

A part outline, a seam or a step is one boundary along a known approximate curve. The
bead tracker (ADR-0018) measures two walls and reports a width, and its coupled pairing
(ADR-0019) chooses both walls of every station as one exact path. One boundary needs the
same machinery with a smaller state: a caliper per station along the prior's normal, a
selection among each strip's edges, and a smoothing that bridges the stations without
one. A per-station strongest edge takes any parallel edge that happens to be stronger,
and inside a gap it takes whatever is there.

## Decision

- **`measure::EdgeTracker` is ADR-0019 with one boundary plane.** Its path has two planes
  on `numeric::minpath::LayeredPath`: an offset per station where an edge is present, and
  absence. The costs keep ADR-0019's units: data per px of curve, a saturating response
  `e(g) = (g/s)/(1 + g/s)`, a quadratic step cost in offset divided by the spacing, a
  slope band, a switch cost, and an absent state that pays `−e(absent_level)`. A
  station's margin is its max-marginal gap to the best answer that differs: absence, or
  an offset further than a tolerance.
- **What is shared, without a fork.** The min-path and the Whittaker smoother
  (ADR-0020) are used as they are. The station helpers both trackers need (the banded
  offset solve's wrapper, the fold-free offset window, the range checks, the longest
  missing run) moved from `measure/bead/` to `measure/stations.rs`, crate-private, with
  no change in behaviour: the bead tracker's results are bit-identical. The strip
  caliper, `PolaritySelect`, `RejectReason`, `RobustLoss` and `curve::Curve` are reused
  as public types; the tracker adds no vocabulary of its own for polarity.
- **What differs from the bead tracker.**
  - *One stage, no passes.* The tracker measures once on the prior's stations and does
    not move them. A caller whose prior is far off or rotated tracks again from the
    refined curve. Stations that do not move make the observations native: each is an
    edge on its own strip, at a known offset from a known station.
  - *The curve and the observations are separate.* `TrackedEdge::curve` is the smoothed
    curve, bridged across the stations without an observation;
    `TrackedEdge::stations` holds each station's `Result<EdgeHit, EdgeReject>`. A
    bridged station is never an observation.
  - *Continuous profiles by default* (ADR-0021), because the result is a position and
    the strips are oblique to the pixel grid.
  - *A validity mask*: an edge with an excluded pixel within the kernel's reach is not a
    candidate, and a station left without candidates by the mask says so.
  - *An expected offset*: an optional bounded penalty on a candidate's distance from an
    expected offset, with a scoring width. It is the tool against a parallel edge that
    is stronger than the true one, which continuity alone cannot tell apart.
  - *Independent selection is kept* as `EdgeSelection::Independent`: the baseline the
    accuracy rows compare against, and the cheaper choice on a clean scene.
- **The quality summary rejects with a type.** Support, the longest gap, the residuals
  and the lower-quartile margin are reported; `EdgeSummary::reject` says when the run as
  a whole is not to be trusted. An absent edge is an `Ok` result (ADR-0006).
- **Closed priors are rejected**, as an invalid argument. A closed curve needs a periodic
  path and a cyclic smoother in `measure::numeric`, which are a separate change.

## Consequences

- One exact path per call on an `N × (2·max_offset / bin_px)` grid; the caliper
  dominates the run time, not the path.
- The path's costs are tuned on the one-wall ribbon fixture. A parallel edge that
  continues through a gap is followed once its gain over absence exceeds what leaving and
  rejoining the true edge costs: a strong distractor through a long gap. The guide
  states the limit, and the expected offset is the remedy.
- Past the last observation the smoothed curve continues on its last slope.
- `measure/stations.rs` is the place for helpers a third station-based tracker needs.
