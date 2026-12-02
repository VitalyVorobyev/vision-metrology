# Planar curve geometry

A measured contour is a run of points: a traced edge, a tracked bead's centreline, a
laser profile. What consumes it asks geometric questions. Where is the curve at arc
length `s`? Which way does it run there, and which way is across? How sharply does it
bend? Which of its points is nearest to this one, and on which side of it am I?
[`Curve`] answers them, for open and closed curves, in pixels or in millimetres.

```rust
use vision_metrology::curve::{Curve, Side};
use vision_metrology::Point2f;

// A circle of radius 50 about (100, 80), traced by 360 points.
let points: Vec<Point2f> = (0..360)
    .map(|i| {
        let a = (i as f32).to_radians();
        Point2f::new(100.0 + 50.0 * a.cos(), 80.0 + 50.0 * a.sin())
    })
    .collect();
let circle = Curve::closed(points)?;
assert!((circle.length() - 314.155).abs() < 0.01);

// One point per 5 units of arc length, then a frame at every point.
let even = circle.resample(5.0)?;
let frames = even.frames(10.0)?;
assert_eq!(even.points().len(), 63);
assert!((frames.curvature[20] - 1.0 / 50.0).abs() < 1e-4);

// A point inside, 20 from the outline.
let hit = circle.nearest(Point2f::new(130.0, 80.0), 0.5)?;
assert!((hit.distance - 20.0).abs() < 0.01);
assert_eq!(hit.side, Side::Positive);
assert!(!hit.ambiguous);
# Ok::<(), vision_metrology::Error>(())
```

## The curve

A `Curve` holds ordered points and a closed flag.

- **`Curve::open(points)`** needs two points or more.
- **`Curve::closed(points)`** needs three or more and joins the last to the first. The
  first point is not stored twice: a last point equal to the first is taken as the
  closing repeat and dropped.
- Both reject a non-finite point and a curve whose points are all the same, with an
  `Error`. Consecutive duplicate points are allowed and kept. They add no length, and
  every query skips them.

**Units are yours.** A curve built from pixel coordinates (pixel centres at integers)
measures in pixels; one built from plane coordinates measures in millimetres. Lengths
and distances come back in that unit and curvature in its inverse. Points are stored in
`f32`; lengths and derivatives are accumulated in `f64`.

**The normal is the tangent turned a quarter turn**, `n = (−t_y, t_x)`, and every sign
follows from it:

| Quantity | Positive when |
|---|---|
| curvature | the curve turns towards `+n`: the centre of curvature is on the `+n` side |
| `Side::Positive`, `signed_distance()` | the query point is on the `+n` side |
| `signed_area()` | `+n` points into the closed curve |

A closed curve of positive area runs counter-clockwise when `y` points up and clockwise
on screen, where `y` points down. `reversed()` runs the curve the other way and flips all
three signs; a closed curve keeps its first vertex.

## Arc length and resampling

`length()` is the sum of the chords, the closing one included on a closed curve.
`arc_lengths()` gives each vertex's distance along the curve from the first vertex.

`resample(spacing)` and `resample_count(n)` place points uniformly along the curve's
length:

- **Open:** `round(L / spacing) + 1` points, at least two. Both ends are kept exactly.
- **Closed:** `round(L / spacing)` points, at least three, evenly round the loop from the
  first vertex, which is kept exactly. The closing chord is as long as the others.

The points lie on the original polyline, so the resampled curve cuts corners between
them: its own chords are shorter than the spacing where the curve bends.

## Frames: tangent, normal, curvature

`frames(window)` returns the unit tangent, the unit normal and the signed curvature at
every vertex. `window` is a half-length of arc, in the curve's unit, and it is the only
smoothing there is.

- **Tangent:** the direction of the chord from arc length `s − window` to `s + window`.
  Near the ends of an open curve the chord shrinks to stay symmetric, and the two end
  vertices use the chord to their neighbour. On a closed curve the chord runs across the
  seam, so the first vertex is like any other. A symmetric chord is exact on a circle.
- **Curvature:** the turn between the tangents of the two neighbouring vertices, divided
  by the arc length between them. It draws on the curve up to `window` plus one vertex
  spacing to either side.

Choose the window for the data. A few vertex spacings average sampling noise. Features
shorter than the window are rounded. Curvature compares neighbouring vertices, so it
needs vertices closer together than the features it should resolve: resample a polygon
that is given by its corners alone before asking for its curvature.

## Corners

A corner is a discontinuity of the tangent, and neither tangent on offer smooths it away
beyond what you ask for:

- **`at(s)`** returns the polyline's own tangent, the direction of the segment `s` falls
  in. It is constant along a segment and jumps at a vertex. At a vertex it takes the
  segment that starts there; the last vertex of an open curve takes the one that ends
  there.
- **`frames(window)`** gives the bisector of the two sides at the corner vertex. A vertex
  further than `window` from the corner does not see it. On a finely sampled curve the
  corner shows in the curvature as a peak about `2·window` wide whose integral is the
  corner's turn.

## Queries

**`at(s)`** returns the point at arc length `s` with the tangent and normal above. An open
curve has arc lengths from 0 to `length()` and returns `None` outside them. A closed
curve wraps: any finite `s` is taken modulo its length.

**`nearest(p, tolerance)`** returns the nearest point of the curve to `p`: its arc
length, the point, the distance, the side and an ambiguity flag. The search is exact on
the polyline and visits every segment, so its cost is linear in the vertex count.

The nearest point is not always a meaningful answer. Take the part of the curve that is
no more than `tolerance` further from `p` than the nearest point. When that part is one
stretch around the nearest point, the answer is unambiguous. `ambiguous` is set when it
is

- **in several pieces:** another branch of the curve is as near, as midway between the two
  sides of a slot; or
- **the whole curve:** every point is as near, as at the centre of a circle.

`tolerance` is a distance in the curve's unit. Set it above the curve's own roughness:
its noise, and the sagitta `h²κ/8` of its chords (spacing `h`, curvature `κ`), because a
query on the inner side of a sampled arc is nearest to two neighbouring chords at once.
With `tolerance = 0` only exact ties are flagged, such chord pairs included. Between
equally near points the one with the smaller arc length is returned.

`side` is `On` when the query is on the curve, and also when it lies past an open end
exactly along the end's tangent.

## Millimetres: mapping a pixel curve onto a plane

With the `metric` feature, `to_plane(&camera, &pose, &plane)` maps a pixel curve onto a
calibrated plane, vertex by vertex through
[`metric::pixel_to_plane`](../crates/vision-metrology/README.md), and returns a curve in
the plane's millimetres with the same closed flag.

```text
pixel curve ─► to_plane ─► curve in mm ─► resample / frames / nearest, all metric
```

Take frames from the mapped curve. A tangent or normal computed in pixels is not a metric
one under perspective or lens distortion, and no function here transforms pixel-space
normals. A vertex that does not map (its ray is parallel to the plane or meets it behind
the camera) is an `Error`; none is dropped. The result is again a polyline, so a pixel
curve with long segments should be resampled before it is mapped.

`examples/curve.rs` runs the whole path on a slot seen at a tilt through a distorting
lens, and checks the perimeter, area and curvature it reads against the slot's closed
form.

## Accuracy and cost

The measured numbers are in
[performance and accuracy](performance.md#planar-curve-geometry). In short, on a smooth
curve sampled at spacing `h` the polyline's errors are those of its chords: a point is
off the true curve by up to the sagitta `h²κ/8`, and arc length falls short by the
fraction `h²κ²/24`. Tangent and curvature errors at the window `2h` are small against
both until the points' own `f32` rounding shows, which it does for curvature below about
1 px of spacing.

## Python

`vision_metrology.Curve(points, closed=False)` takes an `(N, 2)` array and has the same
methods; `side` is a string.

```python
import numpy as np
import vision_metrology as vm

a = np.radians(np.arange(360))
circle = vm.Curve(np.stack([100 + 50 * np.cos(a), 80 + 50 * np.sin(a)], axis=1), closed=True)
frames = circle.resample(5.0).frames(10.0)
hit = circle.nearest((130.0, 80.0), 0.5)
print(round(hit.distance, 2), hit.side, hit.ambiguous)  # 20.0 positive False
```

[`Curve`]: ../crates/vision-metrology/src/curve/mod.rs
