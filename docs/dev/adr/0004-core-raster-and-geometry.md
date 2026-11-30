# ADR-0004: Separate `raster` (nalgebra-free) and `geom` (nalgebra) modules

- Status: Accepted
- Date: 2026-11-30

## Context

Image buffers are the piece most often duplicated across vision crates. A crate that pins a
different nalgebra major version cannot share an image type with this one if the two live in
the same module. Separately, points and vectors need arithmetic, and the geometry types
(`Similarity2f`, …) already put nalgebra in the public API. Wrapping both under a module named
`core` also shadowed Rust's standard `::core` crate.

## Decision

- `vm_primitives` exposes `raster` and `geom` as distinct top-level modules rather than a single
  `core` module:
  - **`raster`** (`Image<T>`, `ImageView<T>`, `ImageViewMut<T>`, `AsImageView`, the sealed `Pixel`
    trait over u8/u16/f32, sampling `sample_nearest` / `sample_bilinear`, `BorderMode<T>`,
    `Error`) **names no linear-algebra type**. `sample_bilinear` takes bare `f32` coordinates and
    a uniform `BorderMode<T>` (matching `sample_nearest`).
  - **`geom`** holds the nalgebra aliases `Point2f`/`Vec2f`/`Similarity2f`/…, the `Vec2fExt`
    trait, transforms, conic shapes, and [`sample_bilinear_at`](../../crates/vm-primitives/src/geom/mod.rs).
- `Point2f` and `Vec2f` are nalgebra aliases rather than crate-local structs, so points cross
  into calibration-rs and corrmatch unconverted.

## Alternatives

- **Crate-local point and vector structs.** A parallel type system of conversion functions
  and hand-written operators, which contradicts ADR-0002.
- **One flat `core` module.** Shadows `::core`, hides the nalgebra boundary inside private
  submodules, and makes extracting a shared raster crate less explicit.

## Consequences

- `::core` is never shadowed inside or outside `vm-primitives`.
- nalgebra's `normalize` divides unconditionally, so a zero vector becomes `NaN`, and a guard
  like `t.norm() < 0.5` is false for `NaN`. Every site that normalizes a possibly degenerate
  gradient or tangent calls `Vec2fExt::normalized_or_zero`, which a test pins.
- Vectors serialize as flat `[x, y]` arrays (nalgebra's serde form).
- `vm_primitives::raster` can be extracted as a shared substrate later without touching geometry
  or changing module names inside downstream crates that import flat paths.
