[![CI](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/ci.yml)
[![Security Audit](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/audit.yml)
[![Publish Rust Docs](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/publish-docs.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/publish-docs.yml)

# vision-metrology

High-precision image processing for industrial machine-vision metrology, in pure Rust with
Python bindings. Locate a part, measure it with subpixel calipers, fit primitives robustly,
and report the result in millimetres through a camera calibration.

[Start with a width measurement](#measure-a-width) in Rust or Python, or [browse the guides](#guides).

<table>
<tr>
<td width="33%"><img src="docs/assets/showcase-shape-matching.png" alt="360° shape matching on Raspberry Pi Pico 2 castellated pads"><br><strong>Shape matching:</strong> 43/43 labelled pads, including the teaching pad, on one PCB</td>
<td width="33%"><img src="docs/assets/showcase-calipers.png" alt="Radial calipers and Tukey circle fit on a steel ball bearing"><br><strong>Calipers &amp; fit:</strong> 104 radial calipers fit bore &amp; outer rim with Tukey rejection</td>
<td width="33%"><img src="docs/assets/showcase-contours.png" alt="Subpixel contour graph segmented into lines and circular arcs on PCB traces"><br><strong>Contour graph:</strong> trace boundaries fitted with lines and arcs, with graph junctions marked</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-lsd.png" alt="LSD subpixel line segments detected on an Arduino Uno board"><br><strong>LSD lines:</strong> NFA-validated segments over QFP pins, headers &amp; connectors</td>
<td width="33%"><img src="docs/assets/showcase-morphology.png" alt="3x3 median, white top-hat, and morphological gradient pipeline on a PCB"><br><strong>Filter &amp; morph:</strong> exact median, white top-hat flattening &amp; morph gradient</td>
<td width="33%"><img src="docs/assets/showcase-blobs.png" alt="Thresholding, connected components, and oriented blob boxes on PCB pads"><br><strong>Blobs &amp; CCL:</strong> bright regions with oriented <code>MinAreaRect</code> boxes &amp; axes</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-bead.png" alt="Coupled bead tracking along a concrete crack in DamSegment"><br><strong>Bead tracking:</strong> wall estimates along a supplied crack path</td>
<td width="33%"><img src="docs/assets/showcase-registration.png" alt="Masked subpixel translation registration under gain shift and occlusion"><br><strong>Registration:</strong> simulated shift and glare on a real photograph</td>
<td width="33%"><img src="docs/assets/birdseye-mosaic.png" alt="Bird's-eye mosaic from two calibrated cameras"><br><strong>Bird's-eye mosaic:</strong> two calibrated cameras rectified onto a shared plane</td>
</tr>
</table>

The pad search uses a score threshold of 0.65 chosen on this image.
[See the measurements and limitations](docs/performance.md#pcb-examples)
and [image credits](docs/assets/ATTRIBUTION.md).

## Measure a width

Both examples measure a bright bar occupying columns 20 through 40. Its edges
lie at 19.5 and 40.5, so the width is **21 pixels**. Integer coordinates mark
pixel centres. To measure a physical length, [map the edges to a calibrated plane](docs/measure.md).

### Rust

In a Rust 1.91+ project, run `cargo add vision-metrology` and put this in `src/main.rs`.

```rust
use vision_metrology::prelude::*;

fn main() {
    let img = Image::from_fn(64, 48, |x, _| if (20..41).contains(&x) { 200u8 } else { 20 });
    let strip = MeasureStrip {
        start: Point2f::new(5.0, 24.0),
        end: Point2f::new(58.0, 24.0),
        half_width: 4.0,
        samples: None,
        across: None,
    };
    let mut cal = Caliper::strip(strip, MeasureConfig::default());
    for pair in cal.measure_pairs(&img) {
        println!("{:.1} px", pair.width);
    }
}
```

### Python

With Python 3.10+, run `python -m pip install vision-metrology`.

```python
import numpy as np
import vision_metrology as vm

img = np.full((48, 64), 20, dtype=np.uint8)
img[:, 20:41] = 200
cal = vm.Caliper.strip((5.0, 24.0), (58.0, 24.0), half_width=4.0)
bar, = cal.measure_pairs(img)
print(bar.width)  # 21.0
```

For real images, check the number of pairs before using a width. See the
[caliper guide](docs/measure.md) for polarity, thresholds and rejected measurements.

From a checkout, run `cargo run -p vision-metrology --example measure_circles`
to fit three circles and inspect the residuals. Explore the [Python recipes](examples/python/README.md)
or browse [domain algorithms](crates/vision-metrology), [image primitives](crates/vm-primitives)
and [Python bindings](crates/vm-python).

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
- Book & tutorials: [The vision-metrology Book](https://vitalyvorobyev.github.io/vision-metrology/book/).
- Interactive browser playground: [vision-metrology Playbook](https://vitalyvorobyev.github.io/vision-metrology/playbook/).
- JavaScript / WebAssembly: [`@vitavision/vision-metrology`](crates/vm-wasm/README.md)
  (`npm install @vitavision/vision-metrology`) runs shape matching, calipers, laser stripes
  and contour primitives in the browser.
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
