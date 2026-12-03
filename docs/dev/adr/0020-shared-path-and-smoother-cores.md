# ADR-0020: The shared min-path and smoother cores stay inside `measure`

- Status: Accepted
- Date: 2026-10-16

## Context

Three planned `measure` features choose a sequence of states under a continuity penalty:
- the coupled two-boundary extraction (ADR-0019), over (centre, width) bins per
  station;
- the bead-end rim, over a radius per ray, with its end rays pinned to the walls;
- the fusion of boundary evidence.

Each needs an exact layered min-path and its max-marginals. ADR-0018's regularised offset
solve is a robust Whittaker smoother, which also removes the bin quantisation a path
leaves. ADR-0002 put that banded solve beside its only caller, and it is about to have
more than one caller.

## Decision

- **One module, `measure::numeric`, holds both cores, crate-private.**
  - `minpath::LayeredPath` is the exact min-path.
  - `whittaker::Smoother` is the robust smoother, with its banded `LDLᵀ`.

  Every caller is in `measure`, and no module outside it needs either core now. A public
  operator would carry a semver promise, Python parity and accuracy rows for a generic
  optimiser whose output is not a measurement. The public API is also under revision.
- **The files depend on nothing else in the crate.** The bench and the allocation gate
  compile them directly through `#[path]`, so the cores are measured and gated without
  being exposed.
- **The min-path.**
  - Every layer has the same grid: planes, each a row-major grid of one or two
    dimensions. A layer with fewer states marks the missing ones with `+∞` unaries.
  - A step costs a switch cost between planes plus a quadratic cost per dimension,
    bounded by a band. The cost is separable, so the minimum over predecessors is one
    banded pass per dimension. ADR-0019's (centre, width) state fits this, since
    `Δl² + Δr² = 2Δc² + Δw²/2`.
  - Forward and backward passes give the path and the max-marginals; a caller that needs
    only the path runs the forward pass alone.
  - A plane with no finite unary in a layer is skipped in both passes. It holds `+∞`
    there, which is exact, so a plane that exists only at a few layers costs nothing
    elsewhere.
  - Soft pins are strong finite unaries.
  - Ties go to the lower state index.
- **Precision.** Costs are stored in `f32`, each layer relative to its own minimum, and
  those minima accumulate in `f64`. The stored values stay small near the optimum
  whatever the path's length. This halves the tables against `f64`, and on random
  instances the max-marginals still match an `f64` brute force.
- **The smoother.** It has ADR-0018's penalty (damping, tension and bending lengths over
  the spacing) and per-sample base weights: 0 is a gap and a heavy weight is a pin. It
  runs IRLS under a schedule from the caller, so `fit::RobustLoss` and its annealing stay
  in the bead adaptor. ADR-0018's solve now runs on it, and its results are unchanged to
  the bit.
- **Periodic variants sit beside the open ones, behind the same entries** (amended
  2026-12-03, for closed priors). The open code paths are untouched, and their results
  are unchanged to the bit.
  - *The ring.* `LayeredPath::reset_periodic` adds the step from the last layer back to
    the first. The best cycle is found exactly by cutting the ring at one layer, the one
    whose cheapest unary leads its runner-up by most. Two half passes give every state
    of the cut layer a lower bound on the best cycle through it. The states are then
    solved as ordinary paths that start and end on them, in the order of their bounds,
    until the next bound is no better than the best cycle found.
  - *Ties.* The best cost is unique. Among cycles that tie for it exactly, the one
    returned is the first found: by the cut layer's state in search order, a later start
    winning only when strictly cheaper, then the open rule while backtracking. The cut
    moves with the ring's start, so the tied cycle can differ between rotations of one
    ring, which is weaker than the open path's lowest-state rule. A given input always
    gives the same result.
  - *Its max-marginals* are the minimum over the solved states, which is exact for every
    value at or below the next state's bound, `bound()`. A caller that needs larger ones
    calls `refine()` until they are covered.
  - *Its cost* is one pass for the bounds and one per solved state, two with
    max-marginals; the worst case solves every state of the cut layer. Measured on the
    edge tracker's state space (300 layers, 82 states): 2 states solved, and 2 or 3 on
    every tracked scene of the test suite.
  - *Its worst case is a ring with nothing to follow.* On 300 layers of random
    candidates the path alone took up to 29 of 82 states (2.4 ms), 76 of 162 (6.9 ms)
    and 111 of 402 (18 ms), with medians of 1, 3 and 14 states: the states to solve grow
    with the bin count and so does each solve, so the worst time grows with its square.
    The path is not approximated. Max-marginals are the caller's to bound: a rival above
    `bound()` needs a solve for every state whose bound is under it, and the edge
    tracker stops after 8 refinements and reads the bound instead (ADR-0024).
  - *The cyclic smoother.* `Penalty::cyclic()` wraps the difference penalty round the
    loop. The system is the open band plus two corner blocks. The first `n − 2`
    unknowns keep the open pentadiagonal band, a principal submatrix and so positive
    definite; the last two are eliminated through a 2 × 2 Schur complement. One banded
    factorisation and three banded solves per solve, exact for any weights, gaps
    included; 2.3 times the open solve.
  - Neither allocates after the warm-up at a given size.
- **Invariant 13 is amended.** A structured solve that nalgebra lacks lives beside its
  callers, in the module that owns them, rather than beside its only caller.

## Alternatives

- **Public operators, for example a `numeric` module at the crate root.** That means a
  generic optimiser with a semver promise, bindings and no inspection case of its own.
  Reopen it when a module outside `measure` needs a core, by moving the core to a
  crate-private module first.
- **Keeping the banded solve inside `bead`.** The coupled extraction would then
  duplicate the solve or reach into another tool's internals.
- **`f64` tables.** They are simpler, but they double the tables' memory and halve the
  vector width of the band passes, which take most of the min-path's time, for no
  accuracy that the tests can see.
- **A different state count per layer.** A banded step needs grids that line up, so the
  layers share one grid and `+∞` marks the states a layer lacks.
- **A ring solved once per state of the cut layer.** That is exact too, and 82 times an
  open solve on the edge tracker's state space where the bounds leave 2 or 3.
- **Unrolling the ring twice and reading the middle.** It costs two open solves and is
  not exact: nothing makes the path return to the state it left.
- **A dynamic-programming crate.** None offers banded separable transitions with
  max-marginals, and ADR-0002 keeps the dependency list short.

## Consequences

- ADR-0019's coupled pairing is the min-path's first caller; the bead-end rim will be the
  second, and the first to pin.
- `benches/measure_numeric.rs` tracks both cores. Its numbers are in
  `docs/performance.md`.
- A caller's costs and units, such as ADR-0019's per-unit-length data and `1/h`
  smoothness, belong to the caller. The core only sees grid steps.
