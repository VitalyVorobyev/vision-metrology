# ADR-0025: The npm package exposes a few tools behind JSON config documents

- Status: Accepted
- Date: 2026-12-22

## Context

Browser applications want to run measurements on images without a server. The library's
API is a set of Rust types with scratch-owning detectors, too wide and too unstable to
mirror in JavaScript one to one.

## Decision

- `crates/vm-wasm` is published to npm as `@vitavision/vision-metrology`. The crate itself
  is not published to crates.io.
- It exposes tools, not types: a run function per tool over an 8-bit image, taking the
  geometry as arguments and everything else as one JSON config document, and returning
  JSON.
- Every config has a default taken from the library's `Default`, refuses unknown fields and
  ships as a JSON Schema generated from the Rust type.
- The config types are declared in `vm-wasm` and converted naming every library field, so a
  new field is a compile error until someone decides about it.
- Coordinates are pixel centres (invariant 1), as everywhere else.
- The browser playground calls the same code.

## Alternatives

- **Schema derives on the library's config types.** It adds a `schemars` feature to the
  public API and ties the documents' field names and units to the Rust types.
- **Stateful JavaScript classes per detector.** Reuses scratch buffers, at the cost of a
  wider surface and manual `free()` in the caller. Teaching and searching cost little
  enough to run per call.

## Consequences

- A new tool, or a new option of one, is a deliberate addition with a schema and a test.
- A caller that searches many images for one taught shape re-teaches each time; a stored
  model would be a new function.
