# Dimensions and tolerances

This guide goes from an image to a pass or fail: a slot width, a hole diameter or the
squareness of two edges in millimetres, each with its standard deviation.

```text
image → matching: locate → measure: calipers at the pose → metric: edge points in mm
      → fit: lines, circles, rectangles → relate: dimensions → Tolerance::check
```

`part_dimensions` runs the whole chain on a drawn plate of known size, and checks its own
numbers: [in Rust](../crates/vision-metrology/examples/part_dimensions.rs) and
[in Python](../examples/python/part_dimensions.py). How calipers find an edge is in
[measuring a located part](measure.md), and the camera is in [metric measurement](metric.md).

## In short

```rust
use vision_metrology::Point2f;
use vision_metrology::fit::{FitConfig, fit_circle, fit_line};
use vision_metrology::relate::{
    GapReference, Measured, Tolerance, Verdict, diameter, gap, point_line_distance,
};

// Edge points in millimetres: two sides of a plate, and a hole. Each is off by 0.004 mm.
let off = |i: i32| if i % 4 < 2 { 0.004 } else { -0.004 };
let side = |y: f32| -> Vec<Point2f> {
    (0..20).map(|i| Point2f::new(3.0 * i as f32, y + off(i))).collect()
};
let rim: Vec<Point2f> = (0..24)
    .map(|i| {
        let (sin, cos) = (i as f32 * 15f32.to_radians()).sin_cos();
        Point2f::new(20.0 + (6.0 + off(i)) * cos, 15.0 + (6.0 + off(i)) * sin)
    })
    .collect();

let cfg = FitConfig::default();
let (lower, upper) = (fit_line(&side(0.0), &cfg)?, fit_line(&side(40.0), &cfg)?);
let hole = fit_circle(&rim, &cfg)?;

let width = gap(&lower, &upper, GapReference::Mean, 0.05)?.width.expect("they face each other");
let from_edge = point_line_distance(&hole, &lower);
println!("width    {:.3} ± {:.4}", width.middle.value, width.middle.sigma.unwrap());
println!("diameter {:.3} ± {:.4}", diameter(&hole).value, diameter(&hole).sigma.unwrap());

// Random error, and 0.005 mm for what the fit cannot know.
let sigma = from_edge.sigma.map(|s| s.hypot(0.005));
let limits = Tolerance { lower: Some(14.95), upper: Some(15.05) };
assert_eq!(limits.check(Measured { sigma, ..from_edge }, 2.0)?, Verdict::Pass);
# Ok::<(), vision_metrology::Error>(())
```

```python
import math
import numpy as np
import vision_metrology as vm

i = np.arange(20)
off = np.where(i % 4 < 2, 0.004, -0.004)  # edge points in mm, each off by 0.004
lower = vm.fit_line(np.stack([3.0 * i, off], axis=1))
upper = vm.fit_line(np.stack([3.0 * i, 40.0 + off], axis=1))

width = vm.gap(lower, upper, "mean", max_angle=0.05).width.middle
print(round(width.value, 3), round(width.sigma, 4))  # 40.0 0.0013

# Random error, and 0.005 mm for what the fit cannot know.
total = vm.Measured(width.value, math.hypot(width.sigma, 0.005))
print(vm.Tolerance(39.95, 40.05).check(total, k=2))  # pass
print(vm.Tolerance(40.005, 40.05).check(total, k=2))  # uncertain
```

## Fit in millimetres

**Convert the edge points, then fit.** `MetrologyResult::hits` holds the points in pixels. Map
each with `pixel_to_plane`, and fit the results. Converting a fitted shape is wrong under a
tilted camera, where a circle is an ellipse, and it loses the covariance.

- **Lengths in `FitConfig` are in the unit of the points.** A Tukey radius of 0.3 px is 0.06 at
  0.2 mm per pixel.
- **Choose the robust radius from the noise**, at 4 to 6 times the scatter of the edge points. With
  a larger one, points that are off by less than the radius stay in the fit and shift it. With one
  below 3 times the scatter, good points are lost.
- **The plane must be the surface that carries the edge.** See
  [metric measurement](metric.md#measure-on-a-plane).

## What the standard deviation covers

`Fit::covariance` is computed from the residuals, and each dimension carries it on as
`Measured::sigma`. On generated points it agrees with the spread of the central 68 % of repeated
fits, to within 11 % in the [cases tested](evidence/dimensions.md#fits), with and without a robust loss.
A few fits can land far outside it: see below.

| Error | In `sigma`? | What to do |
|---|---|---|
| Noise of the image, independent from caliper to caliper | Yes | |
| Calipers that share pixels | **No: `sigma` is too small**, by 1.1 side by side, 1.6 at half overlap, up to 2.6 at three quarters | Leave a gap of a third of the caliper's width, or two pixels |
| An edge that every caliper reads too far to one side | No | Add an allowance. A default caliper is up to [0.07 px off](evidence/edges-and-calipers.md) on an edge without blur, by an amount that depends on where the edge lies between two pixels; and it reads a small hole too small |
| Blur, shading, a bevel | No | Measure a part of known size |
| The camera calibration, the height of the plane | No | Measure a part of known size |
| An outlier that the fit kept | No | Look at `max_dev` and `n_used`; use more points |

**With a good image the part that is not covered is the larger one.** In the example, noise makes
about 0.001 mm and the position of the edge up to 0.008 mm. Add the two before you check a tolerance:
`sigma.hypot(allowance)`.

The covariance is `None` when a fit did not converge or has no more points than parameters. If
you know the scatter of one point, set it: `fit.with_point_sigma(0.004)`.

**Few points and many outliers are a risk of their own.** Of the fits of a half circle through 10
points of which 2 are outliers, one in 20 keeps an outlier and lands far off, with a small `sigma`.
With 32 points it is one in 1000 for a circle, and one in 70 for an ellipse seen over 240°. A RANSAC
start does not help.

## The dimensions

| Function | Value | Definition |
|---|---|---|
| `point_point_distance` | length | Between points, or the centres of circles, ellipses, rectangles and slots |
| `point_line_distance` | length | From the infinite line, never negative |
| `line_circle_distance` | length | From the line to the outline. Negative when the line cuts the circle |
| `circle_circle_distance` | length | Between the outlines: the clearance, or the thinnest wall when one is inside the other. Negative when they cross |
| `diameter` | length | |
| `concentricity` | two lengths | The distance of the centres, and the diameter of the zone, twice that. **A drawing limits the zone** |
| `line_line_intersection` | point | The corner, with its covariance. `None` for parallel lines |
| `line_line_angle` | radians | The smaller angle, 0 to π/2, without a sign |
| `gap` | three lengths | The width of a slot, a tab or a seam: [below](#gaps-and-slot-widths) |
| `parallelism`, `perpendicularity` | length, radians | The width of the zone that holds the measured edge over its own length, parallel or square to the reference. **A drawing limits the zone**; the angle with its sign is beside it |

**The features must be independent.** Two that share edge points vary together, and so do two
dimensions from the same edge. The library does not know it.

**Near zero, read the value with care.** A distance or a zone cannot be negative, so noise only
makes it larger: two circles with one centre never measure 0. Below about two `sigma` the value
is too large on average. A limit that far down is below what the measurement can tell anyway.

A datum that you did not fit, such as a machine axis, is `Fit::known` in Rust and `Line.known`
or `Circle.known` in Python. A covariance of zeros says that it is exact.

### Gaps and slot widths

Two fitted edges are never exactly parallel, so their distance depends on where you take it. `gap`
takes it over the stretch where both edges have points: in the `middle`, and at the ends, where it
is `smallest` and `largest`.

- It is measured perpendicular to the mean of the two edges, or to one of them when a drawing names
  it as the datum (`GapReference`).
- You say up to which angle two edges still form a gap. Above it the reason is `TooOblique`, and
  without a common stretch `NoCommonExtent`.
- For a fit limit, check `smallest` for a part that has to go in, and `largest` for play. For edges
  that are parallel to within the noise, the two differ from `middle` by chance alone.

## Rectangles, slots and ellipses

`MetrologyShape` has `Line`, `Circle`, `Ellipse`, `Rectangle` and `Slot`. A rectangle or a slot is
fitted as one shape: all its points share one centre and one angle, so a short side takes its
direction from the long ones. Each side is fitted alone too.

```rust
use vision_metrology::measure::{MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape};
use vision_metrology::relate::perpendicularity;
use vision_metrology::{Image, Point2f, Similarity2f, Vec2f};

// A dark 120 × 80 px rectangle around (128, 96).
let img = Image::from_fn(256, 192, |x, y| {
    let inside = (60.0 - (x as f32 - 128.0).abs()).min(40.0 - (y as f32 - 96.0).abs());
    (200.0 - 160.0 * (inside + 0.5).clamp(0.0, 1.0)) as u8
});
let mut model = MetrologyModel::new();
model.add(MetrologyObject {
    n_calipers: 24,
    ..MetrologyObject::new(MetrologyShape::Rectangle {
        center: Point2f::new(0.0, 0.0),
        half_size: Vec2f::new(60.0, 40.0),
        angle: 0.0,
    })
});
let found = model.apply(&img, &Similarity2f::new(Vec2f::new(128.0, 96.0), 0.0, 1.0));
let MetrologyFit::Rectangle(fit) = &found[0].as_ref().expect("measured").fit else {
    panic!("a rectangle")
};
let rect = &fit.rect.as_ref().expect("all four sides").model;
assert!((rect.half_size - Vec2f::new(60.0, 40.0)).norm() < 0.02);

// The sides alone say whether the corner is square.
let [Ok(right), Ok(bottom), ..] = &fit.sides else { panic!("two sides") };
let square = perpendicularity(right, bottom).expect("an edge with a length");
assert!(square.zone.value < 0.02);
```

- **The calipers are shared out over the sides and ends**, and stay clear of the corners by
  `corner_margin`, 3 px by default. Raise it for rounded corners or a strong blur. The corner radius
  comes on top.
- **When a side is missing**, the status is `FitStatus::Incomplete`. There is no rectangle, the
  other sides are there, and each missing one holds its error. `explain_model` says for each caliper
  why it found nothing.
- **A rectangle does not say that its corners are not square.** It has right angles by
  construction, and only its residuals grow. Use the sides, as above.
- **Outside a model**, `fit_rect` and `fit_slot` take points by side. That is how to fit in
  millimetres.
- **Do not fit an ellipse to a circle.** Its two axes come out too different: the longer one is
  always called the major axis.

## Check a tolerance

`Tolerance::check(measured, k)` leaves a zone of `k` `sigma` on either side of each limit:

| Verdict | The value is |
|---|---|
| `Pass` | within the limits, by at least `k` `sigma` |
| `Fail` | outside a limit, by more than `k` `sigma` |
| `Uncertain` | too near a limit to tell. Measure again, or better |

- `k = 2` leaves about 1 part in 40 on the wrong side of a limit it seems to keep, if `sigma` holds
  everything. `k = 0` compares the value alone.
- One limit may be open: a squareness has only an upper one.
- A value that is not a number, or without `sigma` where `k` needs one, is an error. It never passes.

The zone is the idea of ISO 14253-1. A verdict here is not a statement of conformity to that
standard, which needs the full uncertainty of the measurement and not only `sigma`.

## Accuracy

The measured bias and spread of each shape, the check of each stated `sigma`, and the cost are in
the [evidence](evidence/dimensions.md).
