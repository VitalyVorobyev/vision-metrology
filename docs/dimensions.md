# Dimensions and tolerances

This guide goes from an image to a pass or fail: a slot width, a hole diameter or the
squareness of two edges in millimetres, each with its standard deviation.

```text
image → matching: locate → measure: calipers at the pose → metric: edge points in mm
      → fit: lines, circles, rectangles → relate: dimensions → Tolerance::check
```

![A plate with a hole: its outline, length and height in green, the hole and its diameter in red](assets/showcase-dimensions.png)

The drawn plate of the example, found at a new place and angle. Cyan are the calipers, amber the edge points. The
length and the height are within their limits, green, and within 0.01 mm of the drawing. The hole was drawn 12.10 mm wide and measures
12.092 mm, more than its limit of 12.05, red.

`part_dimensions` runs the whole chain on a drawn plate of known size, and checks its own
numbers: [in Rust](../crates/vision-metrology/examples/part_dimensions.rs) and
[in Python](../examples/python/part_dimensions.py). How calipers find an edge is in
[measuring a located part](measure.md), and the camera is in [metric measurement](metric.md). If you know only the millimetres per
pixel, start with [this short script](metric.md#a-hole-diameter-from-millimetres-per-pixel).

## In short

```rust
use vision_metrology::prelude::*;
use vision_metrology::relate::{GapReference, Verdict};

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

// Random error, and an allowance of 0.008 mm for the edge of the side.
let total = from_edge.with_allowance(0.008)?;
let limits = Tolerance { lower: Some(14.95), upper: Some(15.05) };
assert_eq!(limits.check(total, 2.0)?, Verdict::Pass);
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

# Random error, and an allowance of 0.008 mm for each of the two edges.
total = width.with_allowance(0.008 * math.sqrt(2))
print(vm.Tolerance(39.95, 40.05).check(total, k=2))  # pass
print(vm.Tolerance(40.005, 40.05).check(total, k=2))  # uncertain
```

## Fit in millimetres

**Convert the edge points, then fit.** `MetrologyResult::hits` holds the points in pixels. For a line or a
circle, `fit_line_on_plane` and `fit_circle_on_plane` take them with the fit in the image and repeat it in
millimetres, from a calibration or from the [millimetres per pixel alone](metric.md#a-hole-diameter-from-millimetres-per-pixel). For another shape map each with
`ImageToPlane::map`, and fit the results. Such a fit does not know how many calipers missed: check
`MetrologyResult::status` first. Converting a fitted shape is wrong under a
tilted camera, where a circle is an ellipse, and it loses the covariance.

- **Lengths in `FitConfig` are in the unit of the points**, except for the two functions above, which take pixels
  and convert them. A Tukey radius of 0.3 px is 0.06 at
  0.2 mm per pixel. Scale `tol` too: its default of 1e-4 suits pixels, and becomes 2e-5 in millimetres
  or 2e-8 in metres. Too large a `tol` stops a fit early, and it still says `Converged`.
- **Choose the robust radius from the scatter of the edge points**, at 4 to 6 times. With
  a larger one, points that are off by less than the radius stay in the fit and shift it. With one
  below 3 times the scatter, good points are lost. Take the scatter over several parts.
- **The plane must be the surface that carries the edge.** See
  [metric measurement](metric.md#measure-on-a-plane).

## What the standard deviation covers

`Fit::covariance` is computed from the residuals, and each dimension carries it on as
`Measured::sigma`. On generated points it agrees with the spread of the central 68 % of repeated
fits, to within 12 % in the [cases tested](evidence/dimensions.md#fits), with and without a robust loss.

**On real parts it is often too small.** On [pressed parts under three lights](evidence/repeatability.md) it was
0.35 to 1.7 times the error, and below 0.8 for half of the dimensions. There the residuals are mostly the shape of
the edge, not noise.

![Stated standard deviation over the observed error for twelve dimensions, from 0.35 to 1.7 times](assets/chart-stated-sigma.svg)

| Error | In `sigma`? | What to do |
|---|---|---|
| Noise of the image, independent from caliper to caliper | Yes | |
| Calipers that share pixels | **No: `sigma` is too small**, by 1.1 side by side, 1.6 at half overlap, up to 2.6 at three quarters | Leave a gap of a third of the caliper's width, or two pixels |
| A tilted camera: equal noise in pixels is unequal in millimetres | In part: for a length between two sides along the tilt `sigma` is 0.96, 0.86 and 0.79 of the spread at 20, 45 and 60°. For the centre of a full circle it is [0.95 along the tilt and 1.10 across it](evidence/dimensions.md#a-tilted-plane) at 45°, and 0.89 and 1.20 at 60° | Look at the plane squarely |
| An edge that every caliper reads too far to one side: the light on a rounded or bevelled edge | No | Add an allowance |
| Blur, shading, a bevel, the camera calibration, the [scale](metric.md#what-a-single-number-leaves-out), the height of the plane | No | Measure a part of known size |
| An outlier that the fit kept, or a wrong edge | No | Check the fit first |

**Add an allowance for each edge**, with `Measured::with_allowance`. What `sigma` leaves out is often the larger part, and points without
noise state a `sigma` of 0 and leave no guard at all. How much it is depends on the edge:

| Edges | Allowance for one edge, as a standard deviation |
|---|---|
| Sharp, flat and lit evenly, as in a drawn image | 0.04 px: a default caliper reads an edge up to [0.07 px off](evidence/edges-and-calipers.md), depending on where it lies between two pixels, and 0.07 / √3 = 0.04 |
| Round outlines of a [pressed part](evidence/repeatability.md#how-much-one-edge-is-off) | 0.03 to 0.12 px |
| Its embossed and bevelled edges | 0.10 to 0.19 px |
| An edge that is a double line under some light | 0.3 to 0.5 px: measure another edge, or under another light |

The last three rows come from one kind of part and one camera, and were found on the parts that they describe.
Take them as a first guess.

A diameter takes twice the allowance and a gap √2 times: 0.15 px for each edge is 0.3 px for a diameter. The examples are
drawn, at 0.2 mm per pixel, so they use 0.04 px = 0.008 mm for each edge.

**Better, measure it.** Photograph about 30 parts twice, with the light changed in between, check that the calipers
found the same line of the part both times, and take off the median difference. The standard deviation of what is
left, over √2, says how much the dimension depends on the light. It is an upper estimate for a light that never changes,
and an error common to both lights is not in it: for that, measure a part of known size. Two photographs of an untouched part under one light show only the noise. Turning or shifting it adds little: on these
parts, moved by calculation, 0.01 to 0.06 px, against 0.1 to 0.8 px from the light.

**Check the fit before the tolerance.** [Two wrong edges](evidence/dimensions.md#wrong-and-sure-of-it) came
out `Converged`, with a `max_dev` under 0.04 px and a `sigma` under 0.01 px: a cover 0.6 px outside half a
side, and a stronger edge 6 px beside the right one.
- Compare `n_used` with the number of calipers. Below half of them the status is
  `FitStatus::LowCoverage`, and `MetrologyObject::min_share` sets another limit. The cover left 21 of 24, the stronger edge all 24. On real
  parts a limit of 75 % found 5 of 5 rivets that were measured on the wrong ring.
- Compare the value with the nominal size. Further off than the part can be made is a wrong edge, not a
  bad part.
- Check once that the shape fits the part. A slot fitted to a hole with flatter ends was [over 1 px
  off](evidence/repeatability.md#what-fails) on half of the parts under one light, and no check of the single part
  showed it. A hint is a dimension that changes by over 0.3 px on many parts when the nominal shape is moved by
  2 px. It does not tell which parts are wrong.
- Use more than 10 points where outliers are likely. A robust fit through few points can keep one and land
  far off with a small `sigma`, and a RANSAC start does not help. With 2 outliers among 10 points on a half
  circle, 0.3 % of the parts far outside a limit [pass, and 0.7 % of good ones
  fail](evidence/dimensions.md#wrong-verdicts); with 6 among 32, none of 6000. **An ellipse needs more**: with
  2 outliers among 12 points on two thirds of it, one fit in seven keeps an outlier.

The covariance is `None` when a fit did not converge or has no more points than parameters. If
you know the scatter of one point, set it: `fit.with_point_sigma(0.004)`.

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
| `parallelism`, `perpendicularity` | length, radians | The width of the zone, parallel or square to the reference, that holds an edge of the `length` you give. **A drawing limits the zone, over the whole side.** Calipers stop short of the corners, so `Fit::extent` is shorter and would let a bad part pass. The angle with its sign is beside it |

**The features must be independent.** Two that share edge points vary together, and so do two
dimensions from the same edge. The library does not know it.

**Near zero, read the value with care.** A distance or a zone cannot be negative, so noise only
makes it larger: two circles with one centre never measure 0. Below about two `sigma` the value
is too large on average.

A datum that you did not fit, such as a machine axis, is `Fit::known` in Rust and `Line.known`
or `Circle.known` in Python. A covariance of zeros says that it is exact. When you store a
covariance as text, write 8 digits or more: that of a short arc, rounded to 6, can be one that no
measurement has, and is refused.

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
- **A tapered slot is narrower at its corner than `smallest`**, which is taken at the last caliper. The
  difference is the `angle` times the distance from there to the corner: subtract it before you check
  the limit, and add it to `largest`.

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
}).expect("an object that can be measured");
let found = model.apply(&img, &Similarity2f::new(Vec2f::new(128.0, 96.0), 0.0, 1.0));
let MetrologyFit::Rectangle(fit) = &found[0].as_ref().expect("measured").fit else {
    panic!("a rectangle")
};
let rect = &fit.rect.as_ref().expect("all four sides").model;
assert!((rect.half_size - Vec2f::new(60.0, 40.0)).norm() < 0.02);

// The sides alone say whether the corner is square.
let [Ok(right), Ok(bottom), ..] = &fit.sides else { panic!("two sides") };
let square = perpendicularity(right, bottom, 80.0).expect("a positive length");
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
  millimetres: map the points first. Such a fit knows nothing of the calipers that found no edge, so it
  can be `Converged`, and pass, where the one in the model is `LowCoverage`. `fit_ellipse` is the same. Check the
  status in pixels too.
- **Do not fit an ellipse to a circle.** Its two axes come out too different: the longer one is
  always called the major axis.

## Check a tolerance

`Tolerance::check(measured, k)` leaves a zone of `k` `sigma` on either side of each limit:

| Verdict | The value is |
|---|---|
| `Pass` | within the limits, by at least `k` `sigma` |
| `Fail` | outside a limit, by more than `k` `sigma` |
| `Uncertain` | too near a limit to tell, or from a fit that is not converged. Measure again, or better |

- `k = 0` compares the value alone. One limit may be open: a squareness has only an upper one.
- A value that is not a number, or without `sigma` where `k` needs one, is an error. It never passes.
- `Measured::status` is that of the fits the value is from. When one is not `Converged`, such as
  `LowCoverage`, the value may fail but not pass, whatever `k` is: `sigma` does not hold that error.

**`k = 2` lets 1 in 40 parts that lie exactly on a limit pass, and more with few points**, because `sigma`
is then itself uncertain. What counts is the number of points over the number of parameters: 2 for a
line, 3 for a circle, 5 for an ellipse, a rectangle or a slot.

| Points over parameters | 1 | 2 | 4 | 7 | 10 | 30 |
|---|---:|---:|---:|---:|---:|---:|
| On the limit and passed at `k = 2` | 15 % | 9 % | 6 % | 4 % | 4 % | 3 % |
| `k` for 1 in 40 (Student's t) | 12.7 | 4.3 | 2.8 | 2.4 | 2.2 | 2.0 |

The zone is the idea of ISO 14253-1. A verdict here is not a statement of conformity to that
standard, which needs the full uncertainty of the measurement and not only `sigma`.
