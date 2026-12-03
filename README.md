[![CI](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/ci.yml)
[![Security Audit](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/audit.yml)
[![Publish Rust Docs](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/publish-docs.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/publish-docs.yml)

# vision-metrology

High-precision image processing for industrial machine-vision metrology, in pure Rust with
Python bindings. Locate a part, measure it with subpixel calipers, fit primitives robustly,
and report the result in millimetres through a camera calibration.

No OpenCV, no FFI. Coordinates follow the **pixel-centre** convention: integer `i` means
coordinate `i as f32`.

<table>
<tr>
<td width="33%"><img src="docs/assets/showcase-shape-matching.png" alt="360° shape matching on Raspberry Pi Pico 2 castellated pads"><br><strong>Shape matching:</strong> 1 taught pad locates 39 rotated instances on a PCB</td>
<td width="33%"><img src="docs/assets/showcase-calipers.png" alt="Radial calipers and Tukey circle fit on a steel ball bearing"><br><strong>Calipers &amp; fit:</strong> 104 radial calipers fit bore &amp; outer rim with Tukey rejection</td>
<td width="33%"><img src="docs/assets/showcase-contours.png" alt="Subpixel contour graph segmented into lines and circular arcs on PCB traces"><br><strong>Contour graph:</strong> copper traces split into lines, circular arcs &amp; junctions</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-lsd.png" alt="LSD subpixel line segments detected on an Arduino Uno board"><br><strong>LSD lines:</strong> NFA-validated segments over QFP pins, headers &amp; connectors</td>
<td width="33%"><img src="docs/assets/showcase-morphology.png" alt="3x3 median, white top-hat, and morphological gradient pipeline on a PCB"><br><strong>Filter &amp; morph:</strong> exact median, white top-hat flattening &amp; morph gradient</td>
<td width="33%"><img src="docs/assets/showcase-blobs.png" alt="Thresholding, connected components, and oriented blob boxes on PCB pads"><br><strong>Blobs &amp; CCL:</strong> separated pads with oriented <code>MinAreaRect</code> boxes &amp; axes</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-bead.png" alt="Coupled bead tracking along a concrete crack in DamSegment"><br><strong>Bead tracking:</strong> coarse prior snaps to subpixel walls on a concrete crack</td>
<td width="33%"><img src="docs/assets/showcase-registration.png" alt="Masked subpixel translation registration under gain shift and occlusion"><br><strong>Registration:</strong> subpixel shift recovery with masked-out foreground glare</td>
<td width="33%"><img src="docs/assets/birdseye-mosaic.png" alt="Bird's-eye mosaic from two calibrated cameras"><br><strong>Bird's-eye mosaic:</strong> two calibrated cameras rectified onto a shared plane</td>
</tr>
</table>

*Real-image overlays rendered directly from `cargo run --release --example gen_showcase --all-features` — see [source attributions](docs/assets/ATTRIBUTION.md).*

## What it does

```
undistort / rectify → locate the part → use its pose as a fixture → calipers
                    → robust fit with residuals → millimetres → pass / fail
```

Alongside that chain: 1-D/2-D subpixel edges, exact integer `filter`s (box mean, binomial,
`O(1)` median, van Herk–Gil-Werman grayscale morphology) and `f32` Gaussian smoothing,
junction-aware contour graphs and primitive segmentation (lines and circular arcs), laser
stripe extraction, LSD line segments, thresholding, watershed, region growing, connected
components with shape descriptors (`blob_features`), ordered region boundaries and
iso-contours, cross-correlation and inter-frame displacement, image warping, and binary
morphology. Planar curves with offset paths (`curve`), single-edge tracking
(`EdgeTracker`), a pose from point pairs (`fit_rigid`, `fit_similarity`) and laser profiles
in millimetres (`LaserPlane`) cover the geometry around a measurement.

| Crate | What it is |
|---|---|
| [`vision-metrology`](crates/vision-metrology) | The domain algorithms. It re-exports `vm-primitives`, so it is the only dependency you need. Module and feature tables are in its README. |
| [`vm-primitives`](crates/vm-primitives) | Building blocks: images and sampling, geometry, pyramids, filters, edges, morphology. |
| [`vm-python`](crates/vm-python) | Python bindings, installed as `vision-metrology` and imported as `vision_metrology`. |

## Quick start

```bash
cargo add vision-metrology
```

or in `Cargo.toml`:

```toml
[dependencies]
vision-metrology = "0.2"
```

Requires Rust 1.91 or newer.

```rust
use vision_metrology::prelude::*;

let img = Image::from_fn(64, 64, |x, _y| if x < 32 { 20u8 } else { 200 });
let mut det = Edge2DDetector::new();
let edgels = det.detect(&img, &Edge2DConfig::default());
println!("{} {:?}", edgels.len(), edgels.first());
```

Runnable programs are in [`crates/vision-metrology/examples/`](crates/vision-metrology/examples):

```bash
cargo run -p vision-metrology --example measure_circles
cargo run -p vision-metrology --example shape_matching -- --help
```

### Python

Python 3.10 or newer:

```bash
pip install vision-metrology
```

To build from source with [maturin](https://www.maturin.rs/):

```bash
cd crates/vm-python && maturin develop --release
```

```python
import numpy as np
import vision_metrology as vm

img = np.zeros((64, 64), dtype=np.uint8)
img[:, 32:] = 200

edgels = vm.EdgeDetector(vm.EdgeConfig()).detect(img)
print(len(edgels), edgels[0])
```

More runnable Python Playbook recipes are indexed in [`examples/python/README.md`](examples/python/README.md),
and the full binding overview is in the [vm-python README](crates/vm-python/README.md).

## Guides

- [Shape-based object detection](docs/shape-matching.md): building a model, polarity,
  contrast tuning, reading the score, scale invariance, saving models.
- [Measuring a located part](docs/measure.md): calipers, rect, arc, radial and strip
  placement, where an edge is located (gradient peak, midpoint or half-contrast), the
  metrology model, reading `RejectReason`, and tracing a failure with `explain`.
- [Tracking a bead](docs/bead.md): a prior curve refined by strip calipers, the pair gates,
  the regulariser, reading the quality statistics, and moving a prior from frame to frame.
- [Tracking an edge](docs/edge-tracker.md): one boundary followed along an open or closed
  prior curve, the coupled selection, the mask and the expected offset, and reading the
  observations and the quality summary.
- [Registration](docs/registration.md): masked translation between frames, its support,
  uncertainty and motion-model diagnostics.
- [Planar curve geometry](docs/curve.md): arc length and resampling, tangent frames and
  curvature over a stated window, corners, nearest-point queries and their ambiguity,
  signed offsets with their folds and self-intersections reported, and mapping a pixel curve
  onto a calibrated plane.
- Documentation portal: [vitalyvorobyev.github.io/vision-metrology](https://vitalyvorobyev.github.io/vision-metrology/)
- [Performance and accuracy](docs/performance.md): speed, accuracy envelopes on
  synthetic ground truth, and real-data results ([published report](https://vitalyvorobyev.github.io/vision-metrology/performance/)).
- Book & tutorials: [The vision-metrology Book](https://vitalyvorobyev.github.io/vision-metrology/book/)
  (build locally with `./tools/build-book.sh`).
- Interactive browser playground: [vision-metrology Playbook](https://vitalyvorobyev.github.io/vision-metrology/playbook/)
  (compiled from safe Rust to WebAssembly; build locally with `./tools/build-playbook.sh`).
- API reference: `cargo doc --open`, or the
  [published rustdoc](https://vitalyvorobyev.github.io/vision-metrology/api/).

## Lab

[`lab/`](lab/README.md) is an interactive workbench over the library. You can open
captures, teach a shape model from picked contours, find it across a set, rectify, measure
with calipers in pixels or millimetres, and see every caliper's hit or rejection reason.
It runs in a browser (over the Python bindings) or as a desktop app (calling the Rust
library directly).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
