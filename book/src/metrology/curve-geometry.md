# Planar Curve Geometry

A traced edge, a tracked ribbon's centreline and a laser profile are all the same object once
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

$$\kappa_i = \frac{\angle(\mathbf{t}_{i-1},\, \mathbf{t}_{i+1})}{\sigma_{i+1} - \sigma_{i-1}}$$

Here $\sigma_i$ is the arc length at which the curve has the direction $\mathbf{t}_i$: the vertex
itself where vertices are evenly spaced, and the middle of the end segment for an end vertex of
an open curve, which uses its own tangent and its one neighbour's. A circular arc therefore has
$\kappa = 1/R$ at every vertex, ends included, with even or uneven spacing.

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

## Offset Curves, With Their Invalid Stretches

`offset(d, &cfg)` shifts every segment by the signed distance $d$ along its normal, positive
towards $+\mathbf{n}$. At an inner corner the two shifted segments are cut where they meet,
$d \tan(\theta/2)$ before the vertex for a turn $\theta$. At an outer corner the gap is
joined by `Join::Round` (an arc of radius $|d|$ in chords of at most `max_angle`) or
`Join::Miter` (the corner extended to $|d| / \cos(\theta/2)$, bevelled past `limit`·$|d|$).

A naive offset folds over where the distance reaches the radius of curvature and can cross
itself far from any corner. Nothing here repairs that. A point of the offset is valid when
no part of the source curve is nearer to it than $|d|$:

$$\text{valid}(\mathbf{x}) \iff \min_{s} \lVert \mathbf{x} - \mathbf{c}(s) \rVert \ge |d|$$

Every span is split where it crosses that boundary and tagged. Each invalid stretch is a
defect with a reason: a `Fold` where $|d\,\kappa| \ge 1$ (a shifted segment turns round
after its corners are cut; on a smooth curve a swallowtail between two cusps), a
`SelfIntersection` where another part of the curve is nearer than $|d|$ without a fold, or
the `Collapse` of a closed curve with nothing valid left. Every output point keeps the arc
length of the source point it came from, and `valid_pieces()` returns the valid stretches
as separate open pieces.

On an ellipse with semi-axes $a > b$ offset inwards by $b^2/a < d < b$, the offset folds
about both ends of the major axis and the swallowtail closes on the axis, where
$\sqrt{a^2 \sin^2 t + b^2 \cos^2 t} = d\,a/b$. The reported stretches end there to within
about an eighth of the vertex spacing.

## From Pixels to Millimetres

With the `metric` feature, `to_plane(&image_to_plane)` maps a pixel curve onto a
calibrated plane vertex by vertex and returns a curve in millimetres. Frames are then taken
from the mapped curve, in the plane. A tangent or normal computed in pixels is not a metric
one under perspective or lens distortion, and nothing here transforms pixel-space normals.

```rust
# use vision_metrology::curve::{Curve, OffsetConfig};
# use vision_metrology::metric::{CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3};
# use vision_metrology::{Error, Point2f, Vec3f};
# fn main() -> Result<(), Error> {
# let camera = CameraModel {
#     intrinsics: PinholeIntrinsics { fx: 1000.0, fy: 1000.0, cx: 320.0, cy: 240.0, skew: 0.0 },
#     distortion: Default::default(),
# };
# let pose = Pose3::translation(0.0, 0.0, 500.0);
# let pixel_curve = Curve::closed((0..180).map(|i| {
#     let t = (i as f32 * 2.0).to_radians();
#     Point2f::new(320.0 + 80.0 * t.cos(), 240.0 + 80.0 * t.sin())
# }).collect())?;
# let tool_xy = Point2f::new(45.0, 0.0);
let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
let slot_mm = pixel_curve.to_plane(&to_mm)?.resample(0.5)?;
let frames = slot_mm.frames(2.0)?;            // tangent, normal, curvature in mm and 1/mm
let hit = slot_mm.nearest(tool_xy, 0.05)?;    // distance and side of a tool position
let path = slot_mm.offset(5.0, &OffsetConfig::default())?; // 5 mm inside, in mm
# assert!((hit.distance - 5.0).abs() < 0.1);
# assert!(!path.valid_pieces().is_empty() && !frames.tangents.is_empty());
# Ok(())
# }
```

Offset in the plane, after `to_plane`. A pixel offset mapped afterwards is not at a
constant metric distance: the scale varies across a tilted plane and through distortion.

In Python the same type is `vm.Curve(points, closed=False)` with the same methods. The
runnable example is `examples/curve.rs`; measured accuracy is in
[Accuracy Envelopes & Performance Budgets](../reference/accuracy-and-performance.md).
