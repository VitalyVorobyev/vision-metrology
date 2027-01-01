# Calipers & Metrology Models

Object matching tells you *where* a part landed; `vision_metrology::measure` answers *what its true
dimensions are*. A `MetrologyModel` attaches calipers to nominal object primitives in model space,
moves them to any detected pose, extracts subpixel edge points, fits the shapes robustly, and
reports the residuals of each fit.

<figure>
  <img src="../assets/showcase-calipers.png" alt="Two lengths between like sides of the white squares of a printed board" width="640" />
  <figcaption>Two lengths on a printed board, both 2.70 mm in the print. Calipers (cyan) read the points (amber) of like sides of two white squares. On two images the lengths are 2.697 to 2.701 mm. The scale comes from the same print, so this is no certified size. The errors reach 10 times the standard deviation that the library states, and 3 times the one with an allowance of 0.04 px for each edge.</figcaption>
</figure>

## Anatomy of a Caliper

Four placement geometries cover the standard industrial inspection patterns:

- **`MeasureRect`** scans along a straight axis and averages across it. It takes `center`, the scan
  direction `angle`, `half_len` and `half_width`. Use it for straight edges.
- **`MeasureRadial`** scans along a radius of a circle and averages along the arc. Use it to measure a
  circular edge itself, such as a bore or a rim.
- **`MeasureArc`** scans *along* a circular arc and averages radially. Use it for features that *cross*
  the circular path, such as gear teeth or slots. It does not measure the circle's own edge.
- **`MeasureStrip`** scans in a straight line from `start` to `end`, with sample counts you can fix. Use
  it when the endpoints matter, for example across a curve along its normal.

Across each scan line of length $L$, the caliper averages `n` bilinear (or continuous Gaussian) samples
perpendicular to the scan vector, suppressing uncorrelated sensor noise by $\frac{1}{\sqrt{n}}$:

$$\sigma_{\text{profile}} = \frac{\sigma_{\text{pixel}}}{\sqrt{n}}$$

The crucial geometry trade-off: widen `half_width` to beat noise *only* while the physical edge remains
parallel to the averaging axis; widening across high curvature blurs the transition and biases the slope.

## Derivative & Edge Location Modes

`ProfileConfig` and `MeasureConfig` select how derivatives and exact transition positions are computed:

| Setting | Choices | When to Choose |
| --- | --- | --- |
| `Derivative` | `DerivativeOfGaussian` (default), `SmoothThenCentral { radius_px }`, `Continuous` | `DerivativeOfGaussian` handles general edges quickly; `Continuous` evaluates an analytic $C^1$ 2-D DoG response via `ProfileSampler`, eliminating subpixel phase clustering on tilted subpixel edges at higher compute cost |
| `Locate` | `GradientPeak { refine }`, `MidpointCrossing { .. }`, `HalfContrast { .. }` | `GradientPeak` finds the maximum slope. `MidpointCrossing` finds the midpoint between the levels at the two ends of the scan. `HalfContrast` finds the midpoint between the levels on either side of the edge, which suits asymmetric transitions |
| `PolaritySelect` | `Any`, `Rising`, `Falling` | Filter out opposing contrast transitions from adjacent features or surface glare |
| `EdgeSelect` | `All`, `First`, `Last`, `Strongest`, `StrongestInOrder(EdgeSequence)` | Isolate single walls, bars (`Rising` then `Falling`), or grooves reliably |

## Fixturing with `MetrologyModel`

You describe each feature once, as a `MetrologyObject` in model coordinates. Its shape is a
`MetrologyShape::Line`, `Circle`, `Ellipse`, `Rectangle` or `Slot`; a circle can be limited to an arc. The object also
sets the number of calipers, their half-length and half-width, and the measuring and fitting configuration.

`model.apply(&scene, &pose)` moves every caliper by the `Similarity2f` pose, finds the edges and fits the
shapes. It returns one `Result<MetrologyResult, Error>` per object, in the order they were added, so one
failed feature does not hide the others. A `MetrologyResult` holds:

- `fit`: a `MetrologyFit` of the same kind in image coordinates, with `rms()`, `max_dev()`
  and `n_used()`.
- `hits`: the `MeasureEdge` of every caliper that found an edge.
- `n_placed`: how many calipers there were. When the fit used less than `min_share` of them, by default
  half, `status()` is `FitStatus::LowCoverage`.

To see why a caliper found nothing, call `measure::diagnostics::explain_model` with the same scene and pose. It
gives each caliper's `RejectReason`, such as `OffImage`, `LowContrast`, `WrongPolarity` or
`IncompleteSequence`.

```rust
use vision_metrology::prelude::*;

// A bore of radius 40 px, drawn around the model origin.
let mut model = MetrologyModel::new();
model.add(MetrologyObject {
    n_calipers: 24,
    caliper_half_len: 15.0,
    caliper_half_width: 4.0,
    ..MetrologyObject::new(MetrologyShape::Circle {
        center: Point2f::new(0.0, 0.0),
        radius: 40.0,
        arc: None,
    })
}).expect("an object that can be measured");

// A dark disc of radius 41 px on a bright background.
let scene = Image::<u8>::from_fn(256, 256, |x, y| {
    let d = (x as f32 - 128.0).hypot(y as f32 - 128.0) - 41.0;
    (120.0 + 80.0 * d.clamp(-1.0, 1.0)) as u8
});
let pose = Similarity2f::new(Vec2f::new(128.0, 128.0), 0.0, 1.0);

for object in model.apply(&scene, &pose) {
    match object {
        Ok(result) => println!("{:?}, rms {:.3} px", result.fit, result.rms()),
        Err(why) => println!("not measured: {why}"),
    }
}
# let fitted = model.apply(&scene, &pose).remove(0).unwrap();
# let MetrologyFit::Circle(fit) = &fitted.fit else { panic!("expected a circle") };
# assert!((fit.model.radius - 41.0).abs() < 0.1, "{}", fit.model.radius);
```
