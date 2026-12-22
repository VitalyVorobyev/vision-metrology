# Curve geometry

Accuracy of `Curve`: length, frames, projection and offsets.
The headline numbers are in the [performance guide](../performance.md).

## Planar curve geometry

The speed rows of `curve::Curve` use the `curve` bench: a closed
three-lobed outline about 2000 px long. A nearest-point query visits every segment, so
its cost is linear in the vertex count; `at` is a binary search. `offset` (measured
2026-12-03) checks each output span against the source segments within `|d|` of it, so
its cost grows with the number of segments in `2|d|` of arc: 20 at 1000 vertices and 200
at 10 000 for a 20 px offset. The 200 px offset folds round all three lobes and crosses
itself between them.

### Synthetic accuracy

The fixture (`tests/accuracy/curve.rs`) is a logarithmic spiral, `r = a·e^{0.15θ}` over one
turn. Its arc length, tangent and curvature are closed forms, and its curvature falls by a
factor of 2.6 along it. Vertices are placed on the true curve at a uniform true spacing
`h` and stored in `f32`, without noise, so the rows show the polyline's own discretisation
and the `f32` storage. In pixels the spiral runs from r = 80 to 205 px: 844 px long, with
curvature from 0.0124 down to 0.0048 1/px. Each spacing is swept over three sub-pixel
offsets of the centre, and the table gives the worst.

| Spacing `h` | Arc length, px | Position at arc length, px | Normal angle, degrees | Curvature, fraction |
|---|---:|---:|---:|---:|
| 0.5 px | −0.0003 ± 0.0001 | 0.0004 ± 0.0001 | −0.0001 ± 0.0003 | 0.000002 ± 0.00096 |
| 1 px | −0.0014 ± 0.0006 | 0.0016 ± 0.0004 | −0.0003 ± 0.0002 | 0.000004 ± 0.00025 |
| 2 px | −0.0055 ± 0.0023 | 0.0064 ± 0.0016 | −0.0014 ± 0.0008 | 0.00002 ± 0.00006 |
| 4 px | −0.0219 ± 0.0092 | 0.0254 ± 0.0065 | −0.0054 ± 0.0030 | 0.00007 ± 0.00004 |

- **Arc length** is each vertex's cumulative chord length minus its true arc length. The
  chords fall short by the fraction `h²κ²/24`, which accumulates: 0.03 px at the end of
  the curve at `h` = 4 px.
- **Position** is the distance from `at(s)` to the true point at arc length `s`, every
  0.37 px: the chord's sagitta `h²κ/8` across the curve and the arc-length shortfall along
  it.
- **Normal angle** and **curvature** are from `frames` at the window `2h`, over the
  vertices at least `3h` from an end. Curvature is the estimate over the truth, minus one.
  Its bias grows with `h²`; its spread grows as `h` falls, because the `f32` rounding of
  the points (about 3·10⁻⁵ px at these coordinates) is divided by a shorter chord.
- **At the two end vertices** of an open curve the chord is one-sided, and the tangent is
  off by about `κh/2`: 1.4° at `h` = 4 px on this curve, 0.2° at 0.5 px.

On a calibrated plane, the same spiral in millimetres (r = 20 to 51 mm) lies on a plane
tilted about 30° to a camera with lens distortion, 450 mm away at about 5 px/mm. Its
vertices are projected to `f32` pixels and mapped back with `Curve::to_plane`:

| Spacing `h` | Position, µm | Normal angle, degrees | Curvature, fraction |
|---|---:|---:|---:|
| 0.25 mm | 0.023 ± 0.010 | −0.0003 ± 0.0008 | 0.000002 ± 0.0015 |
| 0.5 mm | 0.023 ± 0.010 | −0.0014 ± 0.0009 | 0.00002 ± 0.0004 |
| 1 mm | 0.023 ± 0.010 | −0.0054 ± 0.0030 | 0.00007 ± 0.0001 |

The position error is the round trip through `f32` pixels and the iterative undistortion.
The frames are taken in the plane, where the spiral is a spiral: their biases are the
pixel table's at the same number of vertices, and their spread is the rounding of the
mapped points.

The accuracy suite pins the worst cell of each column:

| Quantity | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| vertex arc length | px | 0.0219 | 0.0092 | 0.033 / 0.014 |
| position at arc length | px | 0.0254 | 0.0065 | 0.038 / 0.0098 |
| frame normal angle | degrees | 0.0054 | 0.0030 | 0.0081 / 0.0045 |
| frame curvature | fraction | 0.00007 | 0.00096 | 0.00012 / 0.0015 |
| position on the plane | µm | 0.023 | 0.010 | 0.035 / 0.016 |
| frame normal angle on the plane | degrees | 0.0054 | 0.0030 | 0.0081 / 0.0045 |
| frame curvature on the plane | fraction | 0.00007 | 0.0015 | 0.00012 / 0.0023 |

`tests/curve.rs` checks the cases around them: lines, circles in both orientations, a
concave polygon and a sine; the seam of a closed curve; duplicate and zero-length
samples; and nearest points that are ambiguous at the centre of a circle and between two
branches.

### Offsets

`Curve::offset`, measured 2026-12-03 (`tests/accuracy/curve_offset.rs`). Every offset is
sampled at its points and three points inside each span. Each spacing is the worst cell over
the distances and joins listed:

| Spacing `h` | Circle r = 100 px, d = +10, −10, +40 px, round and miter | Spiral, d = ±10 px, round |
|---|---:|---:|
| 0.5 px | −0.00024 ± 0.00013 | +0.00015 ± 0.00009 |
| 1 px | −0.0010 ± 0.0005 | +0.0006 ± 0.0004 |
| 2 px | −0.0039 ± 0.0021 | +0.0024 ± 0.0015 |
| 4 px | −0.0155 ± 0.0083 | +0.0097 ± 0.0061 |

- **The circle** row is each sample's distance from the centre minus `r − d`. The
  offset of an inscribed polygon falls inside the true offset as the polygon falls inside
  the circle, by about two thirds of its sagitta `h²κ/8` on average. Inner corners are
  cut exactly and miter points lie on the circle's normals, so the two joins agree.
- **The spiral** row is each sample's distance from the true spiral minus 10 px, found by
  a golden-section search on the closed form. Towards the centre of curvature the offset
  is further than 10 from the spiral by its chords' sagitta, and away from it nearer.

On the calibrated plane of the table above, a 30 mm circle offset by ±5 mm and the spiral
offset by ±3 mm, both in millimetres after `to_plane`:

| Spacing `h` | Circle, µm | Spiral, µm |
|---|---:|---:|
| 0.25 mm | −0.18 ± 0.09 | +0.16 ± 0.09 |
| 0.5 mm | −0.72 ± 0.36 | +0.62 ± 0.37 |
| 1 mm | −2.88 ± 1.45 | +2.46 ± 1.49 |

These are the chords' sagitta again: the offset in the plane adds nothing measurable to
the mapping.

**Fold extent.** An ellipse with semi-axes 120 and 60 px, offset inwards by 40 and 50 px,
past its smallest radius of curvature (30 px) but not its semi-minor axis, folds about
both ends of its major axis. Its swallowtails close on the axis, where
`√(a² sin² t + b² cos² t) = d·a/b`. Each detected end of a fold's stretch, minus the true
one in true arc length, positive when the stretch is reported longer (worst cell over
three sub-pixel offsets of the centre):

| Spacing `h` | Error, px |
|---|---:|
| 0.5 px | −0.033 ± 0.061 |
| 1 px | −0.073 ± 0.122 |
| 2 px | +0.053 ± 0.243 |
| 4 px | −0.149 ± 0.492 |

The ends are where two offset polylines cross at a shallow angle, so the sagitta of each
moves the crossing along them by about `h/8`.

| Quantity | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) |
|---|---|---:|---:|---|
| offset distance, circle | px | 0.0155 | 0.0083 | 0.023 / 0.0125 |
| offset distance, spiral | px | 0.0097 | 0.0061 | 0.015 / 0.0092 |
| offset distance, circle on the plane | µm | 2.88 | 1.45 | 4.3 / 2.2 |
| offset distance, spiral on the plane | µm | 2.46 | 1.49 | 3.7 / 2.2 |
| ends of a fold's stretch, ellipse | px | 0.149 | 0.492 | 0.22 / 0.74 |

`tests/curve_offset.rs` checks the exact cases: a line, a concave polygon with both joins
(every corner and arc point exact), a circle inwards past its radius (a collapse), the
ellipse's fold, a slot narrower than `2|d|` (a fold), a neck the offset crosses and the end
of an open curve (self-intersections at known arc lengths), reversed orientation, the seam
of a closed curve, duplicate vertices and a zero distance.
