# Planar Curve Geometry

A traced edge, a tracked bead's centreline and a laser profile are all the same object once
measured: an ordered run of points. `vision_metrology::curve::Curve` gives that run the
geometry downstream code asks for: arc length, uniform resampling, tangent frames, signed
curvature, and the nearest point to a query. It works on open and closed curves, in pixels or
in millimetres.

## The Curve and Its Conventions

A `Curve` is a polyline with an explicit closed flag, built by `Curve::open(points)` or
`Curve::closed(points)`. A closed curve joins its last point to its first and does not store
the first point twice. Its unit is the unit of its points.

Every sign follows from one choice, the normal as the tangent turned a quarter turn:

$$\mathbf{n} = (-t_y,\; t_x)$$

- Curvature $\kappa$ is positive where the curve turns towards $+\mathbf{n}$.
- A query point is on the `Positive` side when it lies on the $+\mathbf{n}$ side.
- The signed area of a closed curve is positive when $+\mathbf{n}$ points inwards.

`reversed()` runs the curve the other way and flips all three.

## Arc Length and Resampling

Arc length is the cumulative chord length, accumulated in `f64` over `f32` points:

$$s_i = \sum_{k < i} \lVert \mathbf{p}_{k+1} - \mathbf{p}_k \rVert$$

`resample(spacing)` places points uniformly in $s$. An open curve keeps both ends exactly. A
closed curve keeps its first vertex and divides the loop evenly, so the chord across the seam
is as long as every other.

Against a smooth curve sampled at spacing $h$, the chords cost two things: a point is off the
true curve by up to the sagitta, and arc length falls short.

$$\delta \le \frac{h^2 \kappa}{8}, \qquad \frac{\Delta s}{s} \approx \frac{h^2 \kappa^2}{24}$$

## Frames Over a Stated Window

`frames(window)` returns the tangent, normal and curvature at every vertex. The tangent at
arc length $s$ is the direction of a symmetric chord of half-length $w$:

$$\mathbf{t}(s) = \frac{\mathbf{p}(s + w) - \mathbf{p}(s - w)}{\lVert \mathbf{p}(s + w) - \mathbf{p}(s - w) \rVert}$$

A symmetric chord is exact on a circle. Near the ends of an open curve $w$ shrinks so the chord
stays symmetric; on a closed curve the chord runs across the seam. Curvature is the turn between
the tangents of a vertex's two neighbours over the arc length between them:

$$\kappa_i = \frac{\angle(\mathbf{t}_{i-1},\, \mathbf{t}_{i+1})}{s_{i+1} - s_{i-1}}$$

The window is the only smoothing. A few vertex spacings average sampling noise; features
shorter than the window are rounded.

## Corners Are Not Smoothed Away

- `at(s)` returns the polyline's own tangent: the direction of the segment $s$ falls in. It
  jumps at a vertex, where it takes the segment that starts there.
- `frames(window)` gives the bisector of the two sides at a corner vertex, and a vertex further
  than the window from the corner does not see it. On a finely sampled curve the corner appears
  in the curvature as a peak about $2w$ wide whose integral is the corner's turn.

## Nearest Point and Ambiguity

`nearest(p, tolerance)` returns the arc length, the point, the distance, the side and an
`ambiguous` flag. The flag looks at the part of the curve within `tolerance` of the nearest
distance $d$:

$$N = \{\, \mathbf{x} \in \text{curve} : \lVert \mathbf{x} - \mathbf{p} \rVert \le d + \tau \,\}$$

The answer is unambiguous when $N$ is one stretch around the nearest point. It is ambiguous
when $N$ is in several pieces (another branch is as near) or is the whole curve (the centre of
a circle). Set $\tau$ above the curve's roughness: its noise and the sagitta of its chords.

## From Pixels to Millimetres

With the `metric` feature, `to_plane(&camera, &pose, &plane)` maps a pixel curve onto a
calibrated plane vertex by vertex and returns a curve in millimetres. Frames are then taken
from the mapped curve, in the plane. A tangent or normal computed in pixels is not a metric
one under perspective or lens distortion, and nothing here transforms pixel-space normals.

```rust,ignore
let slot_mm = pixel_curve.to_plane(&camera, &pose, &Plane3::xy())?.resample(0.5)?;
let frames = slot_mm.frames(2.0)?;            // tangent, normal, curvature in mm and 1/mm
let hit = slot_mm.nearest(tool_xy, 0.05)?;    // distance and side of a tool position
```

In Python the same type is `vm.Curve(points, closed=False)` with the same methods. The
runnable example is `examples/curve.rs`; measured accuracy is in
[Accuracy Envelopes & Performance Budgets](../reference/accuracy-and-performance.md).
