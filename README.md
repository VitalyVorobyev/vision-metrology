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
<td width="33%"><img src="docs/assets/showcase-shape-matching.png" alt="Castellated pads located on a Raspberry Pi Pico 2 board"><br><strong>Shape matching:</strong> one pad taught (cyan), all 43 found</td>
<td width="33%"><img src="docs/assets/showcase-calipers.png" alt="Calipers and a circle fitted to the bore of a ball bearing"><br><strong>Calipers and fits:</strong> a bore circle that rejects bad edge points (rose)</td>
<td width="33%"><img src="docs/assets/showcase-contours.png" alt="Circuit board traces outlined by fitted lines and arcs"><br><strong>Contours:</strong> traces as fitted lines (green) and arcs (amber)</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-lsd.png" alt="Line segments found on an Arduino Uno board"><br><strong>Line segments:</strong> straight edges over a whole board</td>
<td width="33%"><img src="docs/assets/showcase-morphology.png" alt="Input, median, top-hat and gradient of a circuit board"><br><strong>Filters:</strong> input, median, top-hat and gradient</td>
<td width="33%"><img src="docs/assets/showcase-blobs.png" alt="Bright regions of a circuit board with oriented boxes"><br><strong>Blobs:</strong> bright regions with their oriented boxes</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-bead.png" alt="A concrete crack with its tracked walls and centreline"><br><strong>Bead tracking:</strong> both walls and the centreline of a crack</td>
<td width="33%"><img src="docs/assets/showcase-registration.png" alt="Two frames and their difference before and after registration"><br><strong>Registration:</strong> the difference before and after a masked subpixel shift</td>
<td width="33%"><img src="docs/assets/showcase-laser.png" alt="A laser stripe with its centreline and the error per column"><br><strong>Laser profiles:</strong> a simulated stripe, and its error per column</td>
</tr>
</table>

The pad search uses a score threshold of 0.65 chosen on this image.
[See the measurements and limitations](docs/evidence/pcb.md#pcb-examples)
and [image credits](docs/assets/ATTRIBUTION.md).

## Measure a width

Both examples measure a bright bar occupying columns 20 through 40. Its edges
lie at 19.5 and 40.5, so the width is **21 pixels**. Integer coordinates mark
pixel centres. To measure a physical length, [map the edges to a calibrated plane](docs/metric.md).

### Rust

In a Rust 1.91+ project, run `cargo add vision-metrology` and put this in `src/main.rs`.

```rust
use vision_metrology::prelude::*;

fn main() -> Result<(), Error> {
    let img = Image::from_fn(64, 48, |x, _| if (20..41).contains(&x) { 200u8 } else { 20 });
    let strip = MeasureStrip {
        start: Point2f::new(5.0, 24.0),
        end: Point2f::new(58.0, 24.0),
        half_width: 4.0,
        samples: None,
        across: None,
    };
    let mut cal = Caliper::strip(strip, MeasureConfig::default())?;
    match cal.measure_pairs(&img) {
        Ok(pairs) => pairs.iter().for_each(|pair| println!("{:.1} px", pair.width)),
        Err(reason) => println!("no edge: {reason:?}"),
    }
    Ok(())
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
- [Dimensions and tolerances](docs/dimensions.md): slot widths, diameters and squareness in
  millimetres, each with its standard deviation, and a pass or fail.
- [Tracking a bead](docs/bead.md): a prior curve refined by strip calipers, the pair gates,
  the regulariser, reading the quality statistics, and moving a prior from frame to frame.
- [Tracking an edge](docs/edge-tracker.md): one boundary followed along an open or closed
  prior curve, the coupled selection, the mask and the expected offset, and reading the
  observations and the quality summary.
- [Regions](docs/regions.md): from an image to measured blobs, and which operator for what:
  checking and evening out the image, thresholds, masks, selection and features.
- [Surface inspection](docs/surface.md): a reference learned from good parts, what differs from
  it, choosing the limits, and what it misses.
- [Laser stripes and profiles](docs/laser.md): stripe centres per row or column, and
  3-D points in millimetres from a calibrated light sheet.
- [Measuring on laser profiles](docs/profiles.md): a step, gap, bead section, flatness or volume in
  millimetres, with its standard deviation. Experimental.
- [Metric measurement](docs/metric.md): pixels to millimetres on a plane, poses,
  rectified views and calibration import.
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
