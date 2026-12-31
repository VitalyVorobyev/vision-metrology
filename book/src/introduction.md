# Introduction

**`vision-metrology`** is a classical computer vision and industrial metrology library written in
Rust, with Python bindings and deterministic subpixel algorithms.

The library focuses on the problems where analytical geometry, continuous signal modeling, and
predictable latency matter most:

- **Image filtering & morphology:** separable box, binomial and Gaussian filters, exact
  $O(1)$-per-radius median filtering, van Herk–Gil-Werman grayscale morphology, and binary
  morphology with thinning and distance transforms.
- **Subpixel edge & contour analysis:** 1-D derivative-peak and half-contrast level crossings,
  Steger/Devernay 2-D directional subpixel edgels, junction-aware contour graphs, and line/arc
  primitive segmentation.
- **Segmentation & region geometry:** Otsu and adaptive thresholding, connected-component labeling,
  distance-transform watershed, region growing, moments, convex hull, and rotating-calipers
  minimum-area bounding rectangles.
- **Geometric fitting & metrology:** orthogonal-distance lines, Gauss–Newton circles, Fitzgibbon
  ellipses, IRLS and RANSAC estimators, rect/circle/annulus calipers, fixtured metrology models,
  laser-stripe extraction, and ribbon tracking.
- **Shape matching, registration & mosaicking:** gradient-orientation shape matching, scale
  estimation, masked translation registration, camera calibration bridges, and bird's-eye
  mosaicking.

## Architecture & Crates

The library ships as two Rust crates, a Python package and an npm package:

| Package | Purpose | Surface |
| --- | --- | --- |
| `vm-primitives` | Contiguous strided `Image` buffers, interpolation, pyramids, linear filters, exact median, binary/grayscale morphology, 1-D/2-D subpixel edges | Rust |
| `vision-metrology` | High-level metrology algorithms (`contour`, `corr`, `curve`, `fit`, `laser`, `lsd`, `matching`, `measure`, `metric`, `profile`, `relate`, `scale`, `segment`, `surface`, `warp`) and a `prelude` that also covers `vm-primitives` | Rust, one Cargo feature per module |
| `vision-metrology` on PyPI | Bindings over NumPy arrays (`uint8`, `uint16`, `float32`), matching the Rust configuration and result types | Python `>= 3.10` |
| `@vitavision/vision-metrology` on npm | Shape matching, calipers, laser stripes and contour primitives as WebAssembly | JavaScript / TypeScript |

Each domain module of the `vision-metrology` crate has its own Cargo feature. All of them are on by
default; to build a subset, set `default-features = false` and name the ones you need. Three features
are off by default: `serde` (serialization of configurations and models), `rayon` (one shape search on
several threads) and `corr-experimental`.

The library is written in Rust. Some hot paths (sampling, warping, 1-D convolution and the laser scan)
contain small `unsafe` blocks, each with a written safety argument. Everything else is safe Rust.

## Design Principles

1. **Pixel-center coordinate convention.** Pixel `(x, y)` spans $[x - 0.5, x + 0.5] \times [y - 0.5, y + 0.5]$
   in image coordinates, with `+x` pointing right and `+y` pointing down. All operators — interpolation,
   pyramids, calipers, contour graphs, fitting, and matching — agree on this single convention so
   results compose without half-pixel shifts.
2. **Subpixel precision from continuous signal models.** For example, averaging intensity across a
   caliper strip of width $n$ samples suppresses uncorrelated sensor noise according to

   $$\sigma_{\text{profile}} = \frac{\sigma_{\text{pixel}}}{\sqrt{n}}$$

   while parabolic or zero-crossing interpolation localizes the gradient extremum well below one
   pixel.
3. **Reusable workspaces.** Keep detectors and filter workspaces across frames.
   This reduces allocation traffic. Some operators still allocate temporary storage
   and return owned results.
4. **Deterministic execution.** Algorithms avoid unseeded randomness. Allow for
   floating-point rounding differences across platforms.

## Where to Go Next

- Return to the [Documentation Portal](/vision-metrology/) for links across every hosted resource.
- Try algorithms live in your browser in the [Interactive WASM Playbook](/vision-metrology/playbook/).
- In a web app, [`@vitavision/vision-metrology`](https://www.npmjs.com/package/@vitavision/vision-metrology) runs shape matching, calipers, laser stripes and contour primitives as WebAssembly.
- Start running code immediately in the [Quickstart](quickstart.md).
- Browse the generated [Rust API Reference](/vision-metrology/api/) for full struct and function
  signatures.
- Read the [Performance & Accuracy Report](/vision-metrology/performance/) for single-thread
  benchmarks, deterministic accuracy envelopes, and real-data results.
- Inspect the runnable Rust examples in `crates/vision-metrology/examples/` and Python examples in
  `examples/python/` inside the repository.
