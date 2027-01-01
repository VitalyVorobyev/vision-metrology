[![CI](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/ci.yml)
[![Security Audit](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/audit.yml)
[![Publish Rust Docs](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/publish-docs.yml/badge.svg?branch=main)](https://github.com/VitalyVorobyev/vision-metrology/actions/workflows/publish-docs.yml)

# vision-metrology

High-precision image processing for industrial machine-vision metrology, in pure Rust with
Python bindings. Locate a part, measure it with subpixel calipers, fit primitives robustly,
and report the result in millimetres through a camera calibration.

[Start with a width measurement](#measure-a-width) in Rust or Python, or [browse the guides](#guides).

**[What is proven](docs/performance.md#what-is-proven)** says, task by task, which results were checked on real images, and what
is missing. Green is what the library found, and rose is what it missed or got wrong.

<table>
<tr>
<td width="33%"><img src="docs/assets/showcase-shape-matching.png" alt="Pads of a Raspberry Pi Pico 2 board, with a cross on the one that was missed"><br><strong>Shape matching:</strong> one pad taught (cyan), 42 of 43 found, none extra, with a score cutoff chosen on this photo; places checked to 2 px</td>
<td width="33%"><img src="docs/assets/showcase-calipers.png" alt="Two lengths between squares of a printed board"><br><strong>Lengths:</strong> 2.70 mm in the print reads 2.697 to 2.701 mm. The scale comes from the same print</td>
<td width="33%"><img src="docs/assets/showcase-contours.png" alt="Traces of a circuit board outlined by fitted lines and arcs"><br><strong>Contours:</strong> 99% of the outlines followed within 2 px, 3 false pieces, trace widths to 0.4 px (rms). An AI model read the outlines and widths from the photo</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-lsd.png" alt="Seven straight edges of an Arduino Uno board, covered by segments except for some gaps"><br><strong>Line segments:</strong> 81% of seven straight edges covered, 0.2 px off on average, checked to 0.5 px</td>
<td width="33%"><img src="docs/assets/showcase-blobs.png" alt="Holes of the pads of a circuit board in boxes, with six other regions"><br><strong>Blobs:</strong> chosen by area alone, 41 of 43 pad holes and 6 other regions (amber); places checked to 4 px</td>
<td width="33%"><img src="docs/assets/showcase-ribbon.png" alt="A concrete crack with its tracked walls and centreline inside the outline of a mask"><br><strong>Ribbon tracking:</strong> all of the centreline lies on the hand-drawn mask of the crack (white), 1.1 px from its middle in the median, checked to 4 px</td>
</tr>
<tr>
<td width="33%"><img src="docs/assets/showcase-registration.png" alt="Two frames and their difference before and after registration"><br><strong>Registration:</strong> a simulated shift recovered to 0.02 px</td>
<td width="33%"><img src="docs/assets/showcase-laser.png" alt="A laser stripe with its centreline and the error per column"><br><strong>Laser profiles:</strong> a simulated stripe, 0.12 px off (rms) and 0.58 px at worst</td>
<td width="33%"><img src="docs/assets/showcase-morphology.png" alt="Input, median, top-hat and gradient of a circuit board"><br><strong>Filters:</strong> illustration of a median, a top-hat and a gradient</td>
</tr>
</table>

[How the figures were measured](docs/evidence/pcb.md#the-figures) and [image credits](docs/assets/ATTRIBUTION.md).

## Measure a width

Both examples measure a bright bar occupying columns 20 through 40. Its edges
lie at 19.5 and 40.5, so the width is **21 pixels**. Integer coordinates mark
pixel centres. To measure a physical length, [map the edges to millimetres](docs/metric.md).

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
- [Comparing an outline with a drawing](docs/contour-deviation.md): the signed deviation along a
  contour, where it is outside the limits, and what was not seen.
- [Tracking a ribbon](docs/ribbon.md): the width and centre of a band along a rough path, when to
  trust them, the settings, the ends, and following the ribbon from frame to frame.
- [Tracking an edge](docs/edge-tracker.md): one boundary followed along an open or closed
  prior curve, the coupled selection, the mask and the expected offset, and reading the
  observations and the quality summary.
- [Regions](docs/regions.md): from an image to measured blobs, and which operator for what:
  checking and evening out the image, thresholds, masks, selection and features.
- [Surface inspection](docs/surface.md): a reference learned from good parts, what differs from
  it, choosing the limits, and what it misses.
- [Laser stripes and profiles](docs/laser.md): stripe centres per row or column, and
  3-D points in millimetres from a calibrated light sheet.
- [Measuring on laser profiles](docs/profiles.md): a step, gap, ribbon section, flatness or volume in
  millimetres, with its standard deviation. Experimental.
- [Metric measurement](docs/metric.md): pixels to millimetres, from a scale or a calibration, poses,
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
