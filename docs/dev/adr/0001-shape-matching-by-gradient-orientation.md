# ADR-0001: Locate parts by gradient-orientation shape matching

- Status: Accepted
- Date: 2026-12-23

## Context

Every measurement starts from a part located at subpixel pose under rotation, uniform
scale, partial occlusion, clutter and illumination change. The locator's pose becomes the
fixture that calipers are placed in, so its bias propagates into every measured dimension.

## Decision

`matching` implements Steger's similarity measure (the algorithm behind HALCON
`find_shape_model`): `S = (1/n) Σ (R·tᵢ)·ĝ(pᵢ)` over the model's edge points, with three
polarity modes.

- Coarse-to-fine search over a box-mean pyramid with 3-D (x, y, angle) local maxima, greedy
  early termination checked once per 8-point chunk, and correspondence-free least-squares
  pose refinement. A motion the edges do not observe, such as the rotation of a disc, is an
  eigenvalue of the normal matrix that is tiny against the total weight, and stays zero.
- The score is flat over the whole flank of an edge, so its maximum does not locate a partly
  hidden part. Refinement starts by capturing the edges: each model point climbs the gradient
  magnitude along its normal to the nearest crest, over a reach that shrinks as the pose
  settles. Climbing, and not the strongest crest in a window, keeps a neighbouring edge from
  taking the pose. `SingleFit` returns the captured pose, and the peak of the score only
  where too few edges are visible to capture one.
  A captured scale more than 10% outside the search range is not believed, and the capture is
  repeated with the scale held: along a thin bar with a covered end, position and scale look
  alike.
- The coarsest level of fewer than 24 points cannot tell the part from its neighbourhood, so the
  best positions of single angles descend too, unless one match is asked for and one scores 0.95.
- Two poses are one part when more than `max_overlap` of the points of the worse one lie on those of the
  better one, or more than that and half of the scene edges under it. The first rule alone passes a second
  pose on a part, half of whose points lie on nothing. An edge is the same only within 1 px and with the
  same gradient direction: the facing edges of two packed parts are as close, and run opposite.
- How well the points fix a pose is reported (`PoseConstraint`), for the model and for the match, and is
  never an error. No limit is right for every part: a disc fixes no rotation, and parts whose edges all run
  in one direction have been located by their ends. What a rotation or a scaling can hide is bounded by the
  range searched, in pixels at the rim, so that the figure does not grow with the length of loose edges.
- The score divides by the **full** model point count (invariant 4), so
  `score ≈ 1 − occluded_fraction` and `min_score` has a physical meaning.
- Model and scene are built from the same pyramid kernel (invariant 3).
- The dense, gated unit-gradient field per pyramid level, `DirectionField`, lives in
  `vm-primitives::edge`. It is an image primitive with no matching semantics, and the search
  fills it lazily in tiles around the candidates it actually visits.
- One search can run on several threads (feature `rayon`, off by default), and the result does not
  depend on their number: each task writes to its own slot, and the slots are read in the order of the
  sequential search. Only the sweep of the coarsest level and the candidates of one level are shared
  out. The threads belong to the matcher and are asked for by number, so the feature alone, which any
  crate in a build can turn on, starts none. The caller's thread only waits. When it belongs to another
  rayon pool, a plain thread enters the matcher's pool in its place: rayon would let it take up other tasks
  of its own pool meanwhile, and they may want the same matcher.

## Alternatives

- **Threads from rayon's global pool, or as many as there are cores.** A station that runs one matcher
  per camera would then oversubscribe without having asked for it. Rejected.
- **Chamfer distance matching.** It ignores gradient orientation, so it latches onto any
  edge of the right shape. Rejected.
- **Correlation (ZNCC) as the locator.** Photometric, so it tracks illumination and surface
  texture rather than geometry, and it has no scale search. Kept as a separate tool (`corr`,
  ADR-0011) and as an independent cross-check of the matcher, not as its replacement.
- **Holding `GradientBuffers` per pyramid level.** They borrow the 2-D edge detector, so they
  cannot be stored across levels, and running the full edge pipeline (NMS, hysteresis, edgel
  build) per level is about twice the necessary work.

## Consequences

- The model's `min_contrast` decides real-world performance. On low-relief parts, faint
  surface shading admits model points that never repeat, and because of invariant 4 they
  dilute every score rather than merely not helping. The tuning guide is `docs/shape-matching.md`.
- Scoring takes about half of a full search on a clean frame, 57% in clutter and 90% on photographs of
  boards. The gradient tiles take 36%, 28% and at most 5%, and 60% when tracking. This is why the fields
  are tiled lazily.
- `morph::chamfer_distance` remains as an independent primitive.
