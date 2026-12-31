# ADR-0018: Tracked curves: a prior, two caliper stages, a regularised normal solve and measured ends

- Status: Accepted
- Date: 2026-12-03

## Context

An elongated ribbon or stripe usually has a path that is already roughly known: from a
reference part, the previous frame, a fixture pose or a robot program. Typical cases are a
line of adhesive or sealant, a seam, or a stripe seen at an angle. The task is not to find
edges anywhere in the image. It is to place reliable measurement poses along the ribbon, and
to report its position and width there.

A caliper's pose is a point, a tangent and a normal; the normal is the measurement
direction. Calipers placed independently along a prior measure on the wrong normal wherever
the prior is off. Their raw midpoints also carry wrong edge pairs (reflections, a
neighbouring edge), gaps and misses. ADR-0008 already keeps centreline refinement and the
ribbon-specific gates out of `Caliper`.

An inspection also checks where a ribbon starts and stops. Stations measure across the
ribbon, so the last one with a hit says only that the ribbon reaches at least that far: the
end itself lies up to a spacing beyond it, with any shape, round, square or skewed. Under
noise and a low threshold, a station past the end can pair noise and extend the ribbon by
several pixels.

## Decision

- **A ribbon is tracked from a prior, not segmented.** `measure::RibbonTracker` takes an open
  polyline and returns three things: the refined centreline, a final measurement per
  station, and quality statistics. The work scales with the number and length of the search
  profiles, not with the image area.
- **The loop is an Active Shape Model search without a statistical shape model.** One pass
  runs these steps:
  - stations uniform in arc length;
  - a tangent and a normal at each station;
  - a strip caliper along each normal, which yields the ribbon's edge pair;
  - one global, regularised solve for the normal offsets;
  - the curve moves along its normals and is resampled.

  A fixed number of passes repeats this.
- **Stations.**
  - The prior is resampled uniformly in arc length, in `f64`. The station count is fixed
    for the call, so station `i` keeps its identity across passes.
  - Tangents are chords over a ± window that shrinks near the ends, so each chord stays
    centred on its station. A centred chord is exact on a circle and smooths a coarse
    prior's corners. A chord clamped one-sided at the ends would tilt the end normals by
    about half the window times the curvature, and a width measured along a tilted normal
    reads long.
  - The normal is `t.perp()`, and offsets are signed along it.
- **Edge evidence reuses the caliper.** Each station measures with `Caliper::measure` on a
  `MeasureStrip`, keeping every candidate edge of either polarity. An edge located outside
  the image, in border fill, is dropped: it is not evidence. The tool then picks the pair
  itself:
  - the polarity order, from the ribbon's appearance;
  - a width range;
  - the admissible offset window;
  - an optional clearance: no other edge just outside the ribbon;
  - an optional ambiguity margin over the best competing pair.

  The score is the weaker edge's amplitude, discounted by the offset.
  - `measure_pairs` is not used: its greedy pairing has no width or position gate.
  - Edge location (the derivative, refinement, half contrast) stays the caliper's, so the
    tool adds no second edge detector.
- **The global update is a robust, regularised least-squares problem on the normal
  offsets.**
  - It minimises
    `Σ wᵢ ρ(dᵢ − d̂ᵢ) + λ0 Σ dᵢ² + (ℓ1/h)² Σ (Δd)ᵢ² + (ℓ2/h)⁴ Σ (Δ²d)ᵢ²`.
    This is the discretisation of a continuous energy, so the result does not depend on
    the station spacing `h`.
  - `λ0` is trust in the prior. `ℓ1` and `ℓ2` are lengths: corrections much shorter than
    `ℓ2` are suppressed.
  - Rejected stations have zero weight. `ρ` is `fit::RobustLoss`, applied by IRLS.
  - It is solved in O(N) (ADR-0002) by the robust smoother that `measure` shares
    (ADR-0020), as accurately at any stiffness.
  - A curvature guard clips the offset window on the concave side, so no observation asks
    a station to cross its centre of curvature. The window gates evidence only. Folding
    is prevented by a step scale α ≤ 1:
    - no station moves more than 0.9 of the way to its centre of curvature;
    - every segment between adjacent stations keeps a tenth of its length along its old
      direction.
- **Tracking and measuring are separate stages with separate settings.**
  - Tracking evidence establishes where the ribbon is, with a wide, permissive search.
  - The reported dimensions come from a second set of calipers, placed on the refined curve
    with stricter settings. That stage has no regularisation and no feedback into the curve.
  - Its midpoints' residual against the refined curve is reported (invariant 21).
- **Absence is a result** (ADR-0006).
  - Each station carries a hit or a typed rejection.
  - A ribbon that is not there is still a result, with every station rejected. An error
    means an invalid configuration or prior.
  - Quality is reported as the support fraction, the longest unsupported gap, each pass's
    correction and residual, the reason the loop stopped, width statistics, and rejections
    counted by reason.
- **The result is the next prior.** The refined centreline is a polyline in image
  coordinates, and passing it back as the next call's prior is temporal tracking. The caller
  applies a known motion to the prior: a similarity or affine transform, or a
  `corr::displacement` shift. There is no tracking framework.
- **Explaining runs the same code once.** The algorithm runs over a probe.
  - The quiet probe measures.
  - The tracing probe measures through `diagnostics::explain` and records every station.

  `diagnostics::explain_ribbon` therefore returns `track`'s result to the bit, with each
  station's evidence beside it.
- **A ribbon's ends are measured on request, as a rim pinned to its walls.** With
  `RibbonConfig::ends` set, the tracker measures each end of the final stage; it is off by
  default, and turning it on changes nothing else in the result.
  - **The end station comes from the walls, not from the last hit.** A station counts as
    a wall station when its weaker edge is at least half the median over the hits. The
    outermost wall station whose inward neighbour is also one is taken, and the rim
    starts half a half chord further in, but not past the midpoint between the two ends'
    starting stations. A lone noise pair past the end does not move it, and a square
    end's corners are not seen only at grazing angles. The outline at an end is the
    walls up to the end station, then the rim; stations beyond it stay in the result as
    measured.
  - **The rim is a polar path.** Rays fan over the half turn from the middle of the chord
    between the end station's two walls: from the `−n` wall, through the outward
    direction, to the `+n` wall, out to `reach` half chords. A sample's evidence is the
    saturated continuous derivative-of-Gaussian response along its ray (ADR-0021), from
    ribbon to background. One exact min-path over the rays (ADR-0020) chooses a radius per
    ray, with a quadratic cost on the radius step per unit of arc and a bound on it. The
    first and last rays are pinned softly to the walls' radius, and a parabola refines
    each radius below the bin.
  - **What cannot be seen costs nothing.** A sample whose support leaves the image or
    the mask, or that lies on the slope of an edge whose peak cannot be located, is not
    evidence; neither is a response inside a small dead zone. Such samples, and positive
    evidence weaker than the least a rim may have, cost the path what featureless
    background does: nothing. Near the chord's middle the rays crowd together, and one
    noise blob would otherwise give several of them an aligned, weak pull. Each rim point
    reports its own evidence, or none, and the pinned points are the walls' own.
  - **An end must be seen in front.** A ray within `acos(1/reach)` of the chord meets a
    wall's continuation within the search, so a ribbon with no end in reach still gives the
    rim strong mean evidence. The front rays, the others, are the ones only an end can
    explain: the end is measured only when enough of their points are observed, their
    mean evidence reaches the rim's least, and the rim in front stops short of the
    search's edge.
  - **Absence is a typed result** (ADR-0006): no walls to start from, degenerate geometry,
    too little of the rim or its front observed, too little evidence along it, or no end
    in front (`Open`).
  - **One core, three entry points.** `RibbonCapper` measures one end from walls the caller
    gives; the tracker and `diagnostics::explain_ribbon` run the same code, and the trace
    keeps each ray's responses and which samples counted.
- **Scope.** The tool handles open, non-branching curves that have a prior. It does not
  cover closed or branching curves, or curved strip placements.
- **Acquisition without a prior is not built as a library module.** Acquisition means
  candidate centrelines found from the image alone, for a first frame or a lost track,
  for example by a Steger ridge detector. The caller supplies the first prior: a
  reference part, a CAD or robot path, a taught frame, or any offline detector. The
  reasons come from an offline evaluation of ridge detectors as prior sources, on
  synthetic ribbons and on real cracks:
  - **The tracker does not need a precise prior.** It needs a path within its reach. From
    a skeleton-level path, it ends on the same curve as from the true centreline. The
    sub-pixel centre and width that set a Steger detector apart are what the tracker
    already measures.
  - **The hard part is choosing, and a ridge detector does not choose.** On a clean part
    every detector tried finds the ribbon, and some also report an edge beside it or noise
    ridges. On a textured surface, ridge evidence finds most of the line, but broken at
    gaps and junctions and among many other dark lines. Picking the ribbon out of those
    takes knowledge of where it runs, how wide it is and how it contrasts: a prior in
    another form.
  - **A lost track has a prior: the last good result.** Re-tracking from it with a wider
    reach searches a band around a known path, with the existing tool. On a textured
    surface the band can hold other lines, which is the same choice again, but over a
    band instead of the whole image.
  - **The cost is the image, not the ribbon.** A ridge detector filters the whole image
    with kernels as wide as the ribbon. The tracker is built to cost in proportion to its
    profiles. A correct detector also needs a real scale space (ADR-0016), line linking
    and junction handling: a module with its own accuracy obligations and bindings.

  A real case with no prior, and a way to choose the curve among other lines, would reopen this.

## Alternatives

- **A caliper option.** Rejected for the reasons in ADR-0008.
- **Connecting raw midpoints.** Wrong pairs, gaps and misses would go straight into the
  curve.
- **Snakes with an internal energy.** The elasticity term shrinks and straightens the curve
  by itself, which biases a metrology result. Here the penalties act on the offsets, and the
  data term is explicit edge evidence.
- **An Active Shape Model with a PCA shape model.** It needs training sets. The regulariser
  stands in for the shape prior without one.
- **Fitting a spline.** It adds knot choices and gives no advantage over the station model
  at this sampling density.
- **Extending `laser`.** It scans the rows or columns of a stripe that stays roughly
  parallel to the image axis; a ribbon follows an arbitrary curve.
- **A dense solve.** It costs O(N³) per reweighting iteration.
- **Global acquisition on every frame.** It spends full-image work on an answer the prior
  already gives.
- **A built-in ridge detector for the first frame.** It is rejected for the reasons in the
  Decision.
- **The last hit, or the centreline extrapolated, as the end.** Both inherit the station
  spacing and a noise pair past the end, and neither says what shape the end has.
- **A caliper along the tangent.** It measures one point of the end, and a round or skewed
  end has none that stands for it. The tangent at the end is also where the curve is known
  least well.
- **An edge per ray, chosen independently.** A distractor or a missing edge on one ray
  breaks the rim. The path keeps the rim continuous and says where it was not observed.
- **An active contour round the end.** It iterates from an initial guess and can stop in a
  local minimum; the path over the fan is exact.
- **Scoring an unseen sample as the rim's least evidence**, so the path crosses an
  unobserved stretch on purpose. It also beats valid background and weak true edges,
  and it hid a missing end behind a rim that ran along the image's border.
- **Evidence weighted by radius**, the rim's true arc length. It favours the outer side
  of every edge's response and biased a half disc outwards by most of a pixel.
- **Refining a chosen bin onto a neighbouring maximum.** A bin beside a maximum is where
  the path's smoothness held the rim; moving it measured worse on every end fixture.

## Consequences

- New `measure` API, with Python parity, accuracy rows and a bench.
- The banded solve is the library's first structured solver. ADR-0002 states the rule it
  follows.
- A width measured along the refined curve's normal is only as good as that curve. The
  residuals and support statistics show when it is not.
- The penalties act on each pass's increment, so high-frequency error in the prior decays
  over passes rather than in one. Because they act on the increment, the curve converges
  towards the measured centres: the regulariser sets how robustly and how fast, and the
  pass count bounds how much station noise reaches the centreline. `Converged` therefore
  means the corrections stopped. The final stage's residuals are the evidence that the
  curve fits.
- Strips are straight, and on a curved ribbon their averaging biases the centre towards the
  concave side. The bias grows with the strip's half width and falls with the radius.
- The first prior is the caller's. `tools/ribbon_eval/acquire_eval.py` keeps the acquisition
  evaluation, so the decision can be re-run against a new case.
- Measured ends are opt-in, and a result without them is unchanged to the bit. Their cost
  is mostly the rim's samples, which grow with the ribbon's width; it is in
  [the performance notes](../../performance.md).
- A rim has one radius per ray, so an end must be star-shaped from the middle of its
  chord: an end that curls back over itself cannot be represented.
- The rim's accuracy rows score it against an exact outline (`tests/accuracy/ribbon_cap.rs`);
  a square end's spread is at its blurred corners.
