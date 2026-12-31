# ADR-0005: The stored shape model is opaque, read-only and versioned

- Status: Accepted
- Date: 2026-10-16

## Context

A saved `ShapeModel` is the one artefact of this crate that outlives a build. Every change
to its contents can invalidate files on disk. The search also trusts several of its derived
quantities.

## Decision

- **Opaque.** The API is `save`/`load` and `to_bytes`/`from_bytes`. The encoding (JSON) is
  not a promise, and the format version is `pub(crate)`. `load` refuses a foreign or
  too-old document with an error instead of mis-reading it.
- **Every number is finite.** The loader refuses a document with a number beyond `f32`, and
  `to_bytes` refuses a model with an infinite pose range. So what is saved loads, and is the
  same model. The fuzz target `shape_model` asserts it.
- **The document is its own set of types.** Private document structs in
  `crates/vision-metrology/src/matching/model/persist.rs` are the only serde types; the
  in-memory model and its levels derive nothing. A caller cannot build a `ShapeModel` from
  arbitrary JSON past the version gate, and the in-memory layout can change without
  touching the format. `tests/model_format.rs` keeps a frozen format-5 document that must
  load and write back byte for byte.
- **The levels are private.** Point order is load-bearing (greedy termination evaluates a
  prefix, which must sample the whole contour), and `radius`, `angle_step` and `scale_step`
  are derived, so callers neither build nor walk a level. They read a level's numbers
  through `ShapeModel::level_info` (a `matching::diagnostics::LevelInfo`), and its points
  through `model_geometry` / `reference_geometry`, which copy them out in one frame.
- **The model carries its own `PreSmooth`.** `ShapeMatcher::find` reads it off the model,
  which makes invariant 3 impossible to break from the search config.
- **Breaking bumps are batched; additive bumps are backward-loading.**
  - Format 3 is the minimum that `load` accepts, because below it the document shape differs.
  - Bumps above it are additive: each adds `#[serde(default)]` fields, and an older document
    reads the value the field always implicitly meant.
  - A field that only some models have is left out of the others, which are then written in the
    format before it, so that an older release still reads them.
  - The current format is `FORMAT_VERSION`. What each format added is the table in its
    comment, in `crates/vision-metrology/src/matching/model/persist.rs`.

## Alternatives

- **A documented wire format with a public version constant.** It makes every internal field
  a compatibility obligation, and the constant only helps callers hand-assemble documents
  that this crate should be the only writer of.
- **A breaking bump per change.** It invalidates users' models for additions that have a
  natural default.

## Consequences

- Removing or re-meaning a field is a breaking bump, batched with others and recorded in the
  changelog.
- Models are portable across releases at and above the minimum format.
