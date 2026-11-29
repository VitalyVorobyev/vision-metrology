# Calipers & Metrology Models

Object matching tells you *where* a part landed; `vision_metrology::measure` answers *what its true
dimensions are*. A `MetrologyModel` attaches calipers to nominal object primitives in model space,
warps them to any detected pose, extracts subpixel edge points, fits target shapes robustly, and
reports per-feature residuals and rejection diagnostics.

<figure>
  <img src="../assets/caliper-anatomy.png" alt="Caliper geometry over an edge and extracted 1D intensity profile" width="520" />
  <figcaption>A rectangular caliper averages across its width into a low-noise 1-D profile, then localizes the subpixel transition along the scan axis.</figcaption>
</figure>

## Anatomy of a Caliper

Four placement geometries cover the standard industrial inspection patterns:

- **`MeasureRect`** — straight scan strip parameterized by center, scan direction $\theta$, `length`, and `half_width`.
- **`MeasureArc`** — curved scan swath along a circular arc (preserves sharpness on tight curved rims).
- **`MeasureRadial`** — radial spokes outward/inward around a circle center.
- **`MeasureStrip`** — polyline-normal cross-section strip used directly along general curves and beads.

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
| `Locate` | `GradientPeak { refine }`, half-contrast level crossing variants | `GradientPeak` hits maximum slope; half-contrast midpoint tracks physical edges even on asymmetric shadows, bevels, or saturation |
| `PolaritySelect` | `Any`, `Rising`, `Falling` | Filter out opposing contrast transitions from adjacent features or surface glare |
| `EdgeSelect` | `All`, `First`, `Last`, `Strongest`, `StrongestInOrder(EdgeSequence)` | Isolate single walls, bars (`Rising` then `Falling`), or grooves reliably |

## Fixturing with `MetrologyModel`

You define `MetrologyObject` features (lines, circles, rectangles, ellipses) once in nominal model
coordinates. Every call to `model.apply(&scene, pose)` transforms every caliper to `pose`, executes
selection and geometric fitting (`fit_line` / `fit_circle` / `fit_ellipse`), and populates a
`MetrologyResult` with:

- Fitted `MetrologyShape` and `MetrologyFit` (`rms`, `max_dev`, `n_used`) per feature.
- Per-caliper `MeasureEdge` hits and structured `RejectReason` (`OffImage`, `LowContrast`,
  `WrongPolarity`, `IncompleteSequence`, etc.) so failed inspections can always be explained and debugged.

```rust
use vision_metrology::measure::{MeasureConfig, MetrologyModel, MetrologyShape};
use vision_metrology::{Circle2f, Image, Isometry2f, Point2f};

let mut model = MetrologyModel::new();
model.add_circle(Circle2f { center: Point2f::new(0.0, 0.0), radius: 40.0 }, 24, 15.0, 4.0, MeasureConfig::default());

let scene = Image::<u8>::new_fill(256, 256, 0);
let fixture = Isometry2f::translation(128.0, 128.0);
let result = model.apply(&scene.as_view(), &fixture);
for obj in &result.objects {
    println!("fit={:?}", obj.fit);
}
```
