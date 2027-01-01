# System design

The architecture of `vision-metrology` as it is: layering, invariants, and the index of
design decisions. With [`roadmap.md`](roadmap.md) (what is next) and
[`backlog.md`](backlog.md) (known debt), [`literature.md`](literature.md) (what is published), and the rules in [`team.md`](team.md), it is the starting context for any work session.

## Layering

```
vm-primitives  ──►  vision-metrology  ──►  vm-python
(low-level)         (domain algorithms)    (PyO3 bindings, wheel only)
                                      └─►  vm-wasm  ──►  playbook/wasm
                                           (npm package)   (browser playground)

lab/  (FastAPI + React + Tauri, outside the Cargo workspace; uses vm-python and vision-metrology)
```

- **`vm-primitives`** holds image containers, sampling, geometry, pyramids, 1-D/2-D edges,
  filters, binary morphology and the preparation of an image. Its module table is in
  [`crates/vm-primitives/README.md`](../../crates/vm-primitives/README.md).
- **`vision-metrology`** holds the domain modules, each a default-on Cargo feature. Its
  module and feature tables are in
  [`crates/vision-metrology/README.md`](../../crates/vision-metrology/README.md). These two
  READMEs are the crate-level rustdoc, and they are the only module tables in the repo.
- **`vm-python`** is numpy in, numpy out. Its coverage table is in
  [`crates/vm-python/README.md`](../../crates/vm-python/README.md).
- **`vm-wasm`** is the npm package `@vitavision/vision-metrology`: a few tools, each a JSON
  config document with a schema ([ADR-0025](adr/0025-the-npm-package.md)).
- **`doc-snippets`** is unpublished and has no API: it runs the Rust snippets of the user
  documentation as doctests.
- **`lab/`** is described in [`lab/ARCHITECTURE.md`](../../lab/ARCHITECTURE.md) and
  [ADR-0015](adr/0015-the-lab.md).

Dependencies point one way. A name lives at its module path; each library crate has a
curated `prelude`, and crate-root re-exports are explicit lists.

## The measurement chain

```
acquire → [metric: undistort / rectify] → matching: locate → pose as fixture
        → measure: calipers → metric: edge points in millimetres
        → fit: primitives + residuals + covariance → relate: dimensions → pass / fail
```

`warp` does the resampling; `corr` and `scale` assist the locator. `contour`, `segment`, `lsd` and
`laser` are standalone extractors. `surface` compares a rectified part with a reference learned from
good ones, and hands its masks to `segment`. `profile` measures on lifted stripes with `fit` and
`relate`, and collects them into height maps. `curve` is the geometry of what they and the ribbon
tracker return: one polyline type with arc length, frames, nearest-point queries and signed offsets.
Its `f64` station kernels are the ribbon tracker's too, and it maps onto a plane through `metric`,
point by point, so derivatives and offsets are taken in millimetres. An offset reports its folds and
self-intersections and repairs none. `examples/inspect_canend.rs` runs the chain end to end on real
frames; its reference numbers are in [`docs/performance.md`](../performance.md).

`corr::TranslationEstimator` registers masked image content with explicit support, photometric
residuals, uncertainty and motion-model diagnostics. It is a reusable operator, not a sequence or
inspection framework.
Callers transport geometry between native images; image filtering, annotations and
reference learning stay outside it.
The specialized two-mask algorithm is the narrow native exception in ADR-0011.

## Invariants

Breaking an invariant is a design change: it needs an ADR, or an update to an existing one.

**The numbering is an API.** Source files cite invariants by number, so numbers are
append-only: never renumber, never reuse. A retired invariant keeps its number with a
`(retired)` note naming its replacement. `tools/check-invariants.py` (a CI job) checks that
the list is contiguous and that every citation resolves.

1. **Pixel centres.** Integer coordinate `i` means position `i as f32`. Edgels, ROIs,
   poses and the pyramid mapping all assume it. A box of pixels, which is an ROI or the
   `bbox` of a region, names whole pixels: `x` is the first column and `width` the number of
   columns, so its pixels cover `x − 0.5` to `x + width − 0.5`. `MinAreaRect` is geometry and
   stays in pixel-centre coordinates.
2. **Pyramid coordinate mapping.** The level-`l` coordinate of a level-0 point is
   `L_l(p) = (p − (2^l − 1)/2) / 2^l`; candidate propagation is `q_l = 2·q_{l+1} + 0.5`.
   `pyr::level_to_base` / `base_to_level` are the only implementation; nothing re-derives
   it inline.
3. **Model and scene alias the same way.** A shape model's level-`l` points come from
   running the edge detector on level `l` of the reference ROI's own pyramid, never from
   decimating level-0 points. Model build and scene search use the same downsample kernel.
4. **Score semantics.** The shape-matching score divides by the full model point count
   `n`, never by the contributing count, so `score ≈ 1 − occluded_fraction`. Model points
   are decimated spatially uniformly for the same reason.
5. **Rust-native.** No OpenCV and no FFI in the library crates.
6. **Hot paths are allocation-free per call.** Detectors own reusable scratch; the only
   per-call allocation allowed is the output container.
7. **`unsafe` policy.** Only small, justified blocks, each with a `// SAFETY:` comment.
   A guarding `assert!` and the block it protects move together in any refactor.
   `unsafe_op_in_unsafe_fn` is denied workspace-wide. The sanctioned public `unsafe fn`
   accessors are `get_unchecked` and `get_unchecked_mut` on `ImageView` / `ImageViewMut`, each
   documenting the caller bounds contract and backed by a `// SAFETY:` block.
8. **Error type.** `vm_primitives::Error` everywhere, with `&'static str` payloads only.
9. **`'static` public outputs.** No lifetimes in public result types (PyO3 compatibility).
   The sanctioned exception is the borrowed inspection view `GradientBuffers<'a>` (returned by
   `Edge2DDetector::detect_with_gradients`), which is not bound in `vm-python`. `TiledField<'a>`
   is public for the matcher only, and hidden from the docs like `DoGKernel1D`.
10. **Config struct plus reusable detector, and no sentinel values.** A config is a plain
    `pub` struct with `Default`, built with `..Default::default()`. A detector owns its
    scratch and is reused across calls. "Absent", "automatic" and "unlimited" are written in
    the type (`Option<T>`, `Option<NonZeroUsize>`, a named enum), never as `0`, `0.0` or an
    empty range. A config past about 8 fields splits its effort fields into a nested
    `tuning` struct, and thresholds that depend on the pixel type carry a unit type
    ([ADR-0007](adr/0007-configs-say-what-they-mean.md)). What a call returns when it does not
    succeed follows one rule ([ADR-0006](adr/0006-absence-is-a-result.md)):
    - wrong input or configuration is an error, and an exception in Python;
    - a search that finds nothing returns an empty list or `None`;
    - a measurement of a given object that cannot be made returns its result with a status or a
      reason, never an exception. In Rust the reason may be the `Err` of a `Result` whose error
      type is the reason, not `Error`.
11. **The default border mode is `Clamp`** in core and edge, unless configured otherwise.
12. **Determinism.** No unseeded RNG in library code: a sampler such as RANSAC takes its seed
    from the config. Tests use synthetic fixtures, seeded if
    randomness is unavoidable. f32 sort ties are broken explicitly, e.g. `(−score, x, y)`.
    A result does not depend on the number of threads, to the last bit.
13. **Toolchain.** Edition 2024; the MSRV is `rust-version` in the root `Cargo.toml`;
    nalgebra is `>=0.34, <0.36`, so a downstream crate can share one nalgebra with
    calibration-rs. `Cargo.lock` stays on the newest version, and CI tests both ends of
    the range plus a downstream build with calibration-rs. Linear algebra that nalgebra
    provides is never re-implemented; a structured solve it lacks lives beside its callers,
    in the module that owns them ([ADR-0002](adr/0002-dependency-and-toolchain-policy.md),
    [ADR-0020](adr/0020-shared-path-and-smoother-cores.md)).
14. **File size.** Soft cap of about 600 code lines per source file (tests excluded).
    Crossing it means splitting in the same change. `tools/check-invariants.py` fails on
    any file over 600 code lines, unless the size-cap item in `backlog.md`'s Code health
    section lists it.
15. **vm-python parity.** A change that adds public Rust API updates the bindings, the
    `.pyi` stubs and a Python test in the same PR, unless the vm-python README lists the
    item as not bound.
16. **Docs as memory.** A change to scope, decisions or invariants updates
    `docs/dev/system-design.md` (and the ADR it touches), `roadmap.md` or `backlog.md` in
    the same PR, rewriting the affected entry rather than appending to it.
17. **One canonical path per name.** No glob re-exports across crate boundaries. `prelude`
    is a curated convenience, and any crate-root re-export is an explicit list.
    `vision-metrology` re-exports the `vm_primitives` crate, plus an explicit list of its
    most-used *types* at its root; free functions stay at their `vm_primitives` path.
18. **Every domain module is feature-gated**, default-on. A new module ships with its
    feature, `required-features` on every example, bench and test that uses it, and a row
    in the crate's feature table. CI checks each feature on its own.
19. **One entry point per algorithm**, generic over `Pixel`. No `_u8`/`_u16`/`_f32` variants
    of the same operation. A `_f32` suffix marks something that only takes `f32`.
20. **Storage in f32, accumulation in f64.** Pixel coordinates are stored as `f32`; every
    normal-equation, moment or residual sum runs in `f64`.
21. **Every measurement reports its residual.** A fitting or measuring operation returns the
    statistics that qualify it (`rms`, `max_dev`, points used), not just the parameters.
22. **One form of call.** The image that is searched or measured comes first, then the model or
    template. Operators on two images of one kind take (previous, current). A mask is
    `Option<ImageView<'_, u8>>` by value, where 0 means "do not use"; in Python it is a `uint8` or
    `bool` array. Angles are in radians.

## Decisions

One file per decision in [`adr/`](adr/). Each has a Status and a Date, then the sections
Context, Decision, Alternatives and Consequences. An ADR states the decision as it stands:
no change log, and no measured numbers, which live in
[`docs/performance.md`](../performance.md). When a decision changes, rewrite its ADR and
update its status and date. Do not append a contradicting one.

| ADR | Decision |
|---|---|
| [0001](adr/0001-shape-matching-by-gradient-orientation.md) | Locate parts by gradient-orientation shape matching |
| [0002](adr/0002-dependency-and-toolchain-policy.md) | Dependency and toolchain policy (crates.io only, MSRV, nalgebra, release profile) |
| [0003](adr/0003-metric-calibration-bridge.md) | `metric`: the calibration bridge from pixels to millimetres |
| [0004](adr/0004-core-raster-and-geometry.md) | `raster` is nalgebra-free; `geom` holds nalgebra geometry and transforms |
| [0005](adr/0005-stored-model-format.md) | The stored shape model is opaque, read-only and versioned |
| [0006](adr/0006-absence-is-a-result.md) | A measurement that found nothing is a result |
| [0007](adr/0007-configs-say-what-they-mean.md) | Configs say what they mean |
| [0008](adr/0008-calipers.md) | Calipers and their placements |
| [0009](adr/0009-robust-fitting.md) | Robust fitting: algebraic start, geometric refinement, reported residuals |
| [0010](adr/0010-warp-and-rectified-crops.md) | `warp` gathers from the source; rectified crops are sized by their spec |
| [0011](adr/0011-corr-delegates-to-corrmatch.md) | Cross-correlation delegates to corrmatch |
| [0012](adr/0012-mosaic-compositing.md) | Mosaics pick one camera per pixel and never blend |
| [0013](adr/0013-scale-invariance.md) | Scale invariance is estimate-then-verify |
| [0014](adr/0014-masked-teaching-and-reference-angle.md) | Masked teaching and the model's reference angle |
| [0015](adr/0015-the-lab.md) | The lab: one frontend, two transports, shared UI packages |
| [0016](adr/0016-scope-what-we-do-not-build.md) | Scope: what this library builds, and what it does not |
| [0017](adr/0017-textbook-edge-location.md) | Textbook edge location and CaliperBench compatibility |
| [0018](adr/0018-tracked-curves.md) | Tracked curves: a prior, two caliper stages, a regularised normal solve and measured ends |
| [0019](adr/0019-coupled-two-boundary-extraction.md) | Coupled two-boundary extraction: one exact path over both walls |
| [0020](adr/0020-shared-path-and-smoother-cores.md) | The shared min-path and smoother cores stay inside `measure` |
| [0021](adr/0021-continuous-profiles.md) | Continuous profiles: a tapered derivative of Gaussian sampled at the point |
| [0022](adr/0022-planar-rig-substrate-pose.md) | Planar rig substrate pose lives in `metric::rig`: one-point lifts, Huber then a two-start biweight, bridges |
| [0023](adr/0023-linear-filter-module.md) | The `filter` module: exact linear filters built in-house, gated on measured headroom against libblur |
| [0024](adr/0024-single-edge-tracker.md) | The single-edge tracker: the one-wall case of the coupled extraction, on the shared cores |
| [0025](adr/0025-the-npm-package.md) | The npm package: a few tools behind JSON config documents |
| [0026](adr/0026-dimensions-and-their-uncertainty.md) | Dimensions: fits with a covariance, relations between features, and a tolerance check |
| [0028](adr/0028-surface-inspection.md) | Surface inspection compares with a mean and a spread learned per pixel |
| [0029](adr/0029-laser-profiles-and-height-maps.md) | Laser profiles and height maps: what a step, a gap, an area, a flatness and a volume are, and what correlated samples do to their `sigma` |
| [0031](adr/0031-laser-stripe-path.md) | The laser stripe is one path over all scan lines, with an absent state |
| [0032](adr/0032-deviation-from-a-nominal-contour.md) | The deviation from a nominal contour is a relation between points, as placed by default; an unseen stretch never passes |
