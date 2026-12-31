# ADR-0024: The single-edge tracker is the one-wall case of the coupled extraction

- Status: Accepted
- Date: 2026-12-02

## Context

A part outline, a seam or a step is one boundary along a known approximate curve. The
ribbon tracker (ADR-0018) measures two walls and reports a width, and its coupled pairing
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
  missing run) live in `measure/stations.rs`, crate-private. The strip
  caliper, `PolaritySelect`, `RejectReason`, `RobustLoss` and `curve::Curve` are reused
  as public types; the tracker adds no vocabulary of its own for polarity.
- **What differs from the ribbon tracker.**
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
  - *An expected offset, on by default*: a bounded penalty on a candidate's distance
    from an expected offset, with a scoring width. The default expects the edge on the
    prior. It is what separates the edge from a parallel one; `None` remains available.
  - *The polarity has no default.* `EdgeTrackConfig::new(polarity)` takes it, so a
    caller cannot follow either wall of a thin bar by omission. `PolaritySelect::Any`
    is selectable.
  - *Per-pixel units.* The caliper threshold, the saturation and the absent level are
    responses per pixel of scan at any profile step.
  - *Independent selection is kept* as `EdgeSelection::Independent`: the baseline the
    accuracy rows compare against, and the cheaper choice on a clean scene.
- **The quality summary rejects with a type.** Support, the longest gap, the residuals
  and the lower-quartile margin are reported; `EdgeSummary::reject` says when the run as
  a whole is not to be trusted. An absent edge is an `Ok` result (ADR-0006).
- **A closed prior is tracked as a loop**, on the periodic path and the cyclic smoother
  of ADR-0020. It has one station per interval, `round(L / spacing)` and at least 3, and
  none repeated at the seam; the tangents, the gap statistics, the margins and the
  smoothing wrap, and `TrackedEdge::curve` is closed. Whether a curve is closed is the
  prior's to say: the config has no flag for it.

## Alternatives

- **The strongest edge per station.** It is kept as `EdgeSelection::Independent`, the
  baseline. Alone it takes any parallel edge that is stronger than the wall, and in a gap
  it takes whatever is there.
- **The ribbon tracker's coupled path with one wall.** Its two-wall state space carries a
  width and one-wall planes that a single boundary has no use for. The one-boundary path
  has a single offset per station and absence, on the same cores.
- **A second path implementation for one boundary.** It would fork the min-path and the
  smoother that ADR-0019 and ADR-0020 keep in one place.
- **Prototyping in Python first.** ADR-0019's prototype already settled the coupled
  path; this operator only reduces its state, so the accuracy rows, not a prototype gate,
  decide the defaults.
- **A flag for closed priors.** Whether a curve is closed is the prior's to say, so a
  second source of truth in the config could disagree with it.

## Consequences

- One exact path per call on an `N × (2·max_offset / bin_px)` grid; the caliper
  dominates the run time, not the path.
- **Without an expectation the result can be silently wrong.** A parallel edge of the
  same polarity inside the search window is a second complete path. A move between two
  edges several pixels apart has to pass through the absent plane, at a fixed cost, and
  the saturation compresses the difference in evidence between a strong edge and a
  weaker one. Once the true edge has a gap, the path that stays on the parallel edge
  from end to end is cheaper than the one that leaves the true edge and returns: every
  station locks onto the wrong edge, with full support, near-zero residuals and no
  rejection. A gap and a strong enough rival are enough; `tests/edge_tracker_rivals.rs`
  pins the boundary ([performance](../../evidence/edge-tracker.md#the-edge-tracker)).
- **The expectation is the remedy, and it is why it is the default.** It charges the
  parallel edge at every station. With the default (width 7 px, weight 1) the same
  scenes give no wrong lock up to a long gap. It fails when the gap is a large part of
  the curve beside a strong rival: the rival is followed through the gap, and the wall
  outside it. Its cost is reach: absence is not charged, so an edge far from the
  expectation is called absent. The width and weight were chosen on the accuracy rows
  and on those probes ([performance](../../evidence/edge-tracker.md#the-edge-tracker)); a width of 3 px and a weight of 0.5 lost all coverage
  when the prior was 6 px off.
- **A margin is finite or absent.** With independent selection a station without a
  second candidate has no margin; with the path, absence is always a rival.
- Past the last observation the smoothed curve of an open prior continues on its last
  slope.
- **A closed prior has no seam, and costs one more path solve.** The first station's step
  and bend are those of any other station, and a prior that starts at another vertex
  gives the same curve to the measurement's noise. The coupled selection takes somewhat
  longer than on an open prior of the same station count ([performance](../../evidence/edge-tracker.md#closed-priors)).
- **A closed prior's margins are refined at most 8 times.** Exact rivals of a cycle can
  need a path solve for half the states of a station when nothing stands out, as on a
  frame of blocky texture ([performance](../../evidence/edge-tracker.md#closed-priors)). A rival above the solver's bound then counts as the
  bound, so a margin is a lower bound, never an overstatement. The path itself is never
  approximated.
- **The refined curve keeps the prior's roughness.** It is the prior moved by a smooth
  offset, so a coarse polygon's corners remain at the scale of their sagitta. A prior
  from a mask boundary is tracked twice, the first time with a short bending length.
- `measure/stations.rs` is the place for helpers a third station-based tracker needs.
