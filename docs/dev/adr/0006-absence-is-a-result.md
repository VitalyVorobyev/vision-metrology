# ADR-0006: A measurement that found nothing is a result

- Status: Accepted
- Date: 2026-12-31

## Context

A metrology call that finds nothing has a reason: the part is missing, the window is too
short, the only edge has the wrong polarity, the scan left the image. Returning an empty
slice throws that diagnosis away. Keeping a second "checked" twin of each call doubles the
API and invites the lossy one. A batch call that skips failed items also renumbers its
results, so the caller cannot tell which item failed.

## Decision

- `Caliper::measure` returns `Result<&[MeasureEdge], RejectReason>`. `Ok(&[])` cannot occur:
  an extraction that found nothing always carries a typed `RejectReason`.
- `Caliper::measure_pairs` returns the same `RejectReason` when there is no edge. Edges of
  which no two form a pair are `Ok(&[])`: the measurement ran, and there is no bar.
- **Every operator follows one rule.** `Err(Error::InvalidConfig)` is a request that no image
  can answer. `Err(Error::Degenerate)` and its neighbours are an input that cannot be
  processed, such as a NaN pixel or too few points. Nothing found is an empty list
  (`ShapeMatcher::find`, `LsdDetector::detect`, `corr::find_topk`), a `None` (`corr::find`) or
  a typed status (`corr::displacement`, `TranslationEstimator`), never an error.
- **A status keeps the evidence.** A `Displacement` below its score floor or outside its search
  radius carries the shift and the score it had. A name that two status types share, such as
  `LowScore`, means the same in both.
- **A fit that stopped early is a result with a status** (`Fit::status`): converged, out of
  iterations, or an ellipse whose axis reached its limit. The caller has the numbers and
  decides.
- **An object of a model that rests on few of its calipers is `LowCoverage`**, not converged
  (`MetrologyObject::min_share`). Its residuals are small because so few points remain, so they
  cannot show that it is off. The result says how many calipers were placed.
- **`MetrologyModel::add` refuses an object that no image can be measured with**, as a caliper is
  refused when it is made. A bad object is the caller's mistake, not the part's.
- `MetrologyModel::apply` returns one `Result` per object, in `objects()` order. The caliper
  hits travel inside each result rather than in a parallel array.
- Cheap borrowing accessors (`profile()`, …) stay on the detector. Diagnostic
  **computation** (layout without an image, per-caliper explanation) lives in a
  `diagnostics` module, off the hot path.
- **Explaining runs the same code, once.** `measure` keeps only what the next call reuses,
  so its hot path stays allocation-free. `measure::diagnostics::explain` measures through
  the same `Caliper` and then copies out the intermediates (profile, smoothed profile,
  derivative, candidates before `select`, level crossings), so its edges and rejection are
  `measure`'s to the bit. `diagnostics::explain_model` explains a whole model in one pass:
  it places each caliper with `apply`'s placement code, measures it once through
  `explain`, and fits through the loop `apply` runs. Each object's result is `apply`'s,
  with every caliper's placement and trace beside it, so a tool needs no second
  measurement per caliper. `diagnostics::explain_ribbon` runs the ribbon tracker once, through
  the run `RibbonTracker::track` uses, with a tracing probe in place of the one that only
  measures: every strip is measured through `explain`. Its result is `track`'s to the bit,
  with each station's strip, caliper trace and pair or rejection beside it, in every pass
  and in the final stage.
- **Python raises only for errors:** `ConfigError` for `Error::InvalidConfig` and `ValueError`, its
  base class, for every other. It returns `None`, an empty list or a `status` where Rust does. Where
  Rust has a typed reason in the `Err` of a `Result`, the Python result has it as a string in
  `reject`: `CaliperEdges`, `CaliperPairs` and `RibbonEnd`.

## Alternatives

- **An empty slice or `Option`.** It loses the reason.
- **A Python exception that carries the reason.** A part with a missing edge is an ordinary part, and a
  loop over calipers needs the reason beside the other results.
- **`measure` plus `measure_checked`.** The same computation twice, with one variant
  discarding the diagnosis.

## Consequences

- Callers handle `Err` explicitly. A fixture reporting the dominant rejection reason across
  its calipers separates "part missing" from "caliper misplaced".
- New rejection modes are new `RejectReason` variants, which is a public API change.
