# Contour Graphs & Primitive Segmentation

Isolated subpixel edgels know *where* an edge passes and which direction it faces, but metrology and
inspection need connected curves, closed boundaries, corners, straight segments, and circular arcs.
`vision_metrology::contour` turns unordered edgels into a clean topological graph and decomposes its
polylines into geometric primitives.

<figure>
  <img src="../assets/showcase-contours.png" alt="Traces of a circuit board outlined by fitted lines and arcs" width="640" />
  <figcaption>Part of a circuit board without solder joints, at four times the photo's size. Fitted lines (green) and arcs (amber) follow 99% of the outlines within 2 px. An AI model, not a person, read the outlines and the widths from the photo. The false piece (rose) is a bright spot in a via, the rose dots are points of the outlines that no piece follows, and the violet stretch is neither a line nor an arc. At the 16 cyan stations the width of the trace has an rms error of 0.35 px, where its two readings differ by 0.37 px. Outlines moved by 1 px fail the check.</figcaption>
</figure>

## Building `ContourGraph`

Detect subpixel edgels with `Edge2DDetector` and build a topology graph via
`build_graph_from_edgels(w, h, &edgels, &contour_cfg)`. `build_graph_from_detector_output` does both steps
in one call.

Inside construction:

1. **Occupancy thinning (optional, default `true`):** because `Edge2DDetector` performs axis-aligned
   NMS rather than strict topological thinning, corners and noisy diagonal runs can leave pixels 1–2 px
   thick. With `ContourBuildConfig::thin = true`, Zhang–Suen morphological thinning reduces occupancy to
   an 8-connected 1-pixel skeleton while keeping the original subpixel `Point2f` coordinates anchored to
   every surviving grid cell.
2. **Crossing-number node classification:** each foreground pixel counts transitions around its 8
   neighbors (`Connectivity::C8` default, or `C4`):
   - **Degree `1`** → `NodeKind::End`
   - **Degree `>= 3`** → `NodeKind::Junction`
   - **Degree `2`** → interior chain vertex traced into a `GraphEdge`
3. **Component filtering & optional attributes:** components smaller than `min_component_size` are
   pruned. Setting `record_strengths = true` keeps per-vertex gradient magnitude; `record_geometry = true`
   computes tangents, curvature $\kappa$ (positive where the arc turns from $+x$ towards $+y$, clockwise on
   screen), and arc-length parameterizations along every `GraphEdge`.

## Following one boundary

A boundary ends an edge at every junction and at every gap, so an outline comes as several edges.
`ContourGraph::chains` joins those that continue each other:

```rust
use vision_metrology::contour::{ChainConfig, ContourBuildConfig, build_graph_from_edgels};
use vision_metrology::{Edgel, Point2f, Vec2f};

// A horizontal edge with 3 px missing, and a vertical one that ends on it.
let row = (5..60).filter(|x| !(40..43).contains(x)).map(|x| (x, 30, Vec2f::y()));
let column = (5..30).map(|y| (20, y, Vec2f::x()));
let edgels: Vec<Edgel> = row
    .chain(column)
    .map(|(x, y, n)| Edgel::new(Point2f::new(x as f32, y as f32), n, 1.0, (x, y)))
    .collect();
let graph = build_graph_from_edgels(64, 64, &edgels, &ContourBuildConfig::default());
assert_eq!(graph.edges.len(), 4);

let chains = graph.chains(&ChainConfig::default()).unwrap();
let longest = chains.iter().max_by_key(|c| c.points.len()).unwrap();
assert_eq!(longest.edges.len(), 3);
let bridged: Vec<f32> = longest.edges.iter().map(|e| e.gap).filter(|&g| g > 0.0).collect();
assert_eq!(bridged, [4.0]);
assert!((longest.to_curve().unwrap().length() - 54.0).abs() < 1.0);
```

In Python, `graph.chains()` returns the same, and `chain.to_curve()` a `vm.Curve`.

- **What is joined.** Two ends join when each continues the other best: they lie within `max_gap`,
  one line or one arc no tighter than `min_radius` passes through both, and the same side is bright.
- **What ends a chain.** A corner, a change of the bright side, a gap wider than `max_gap`.
- **A chain is a proposal.** Where another edge leaves the boundary at a small angle, the chain can
  follow it. On [rendered scenes](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/evidence/pcb.md#chains-on-rendered-scenes)
  about 1 scored join in 75 was wrong, and with texture against a rim 1 in 20. Joins inside texture have
  no known answer and are not scored. Raise `max_gap` only as far
  as the gaps are wide, and check a chain that matters against the shape you expect, for example
  with `fit_circle`.

## Polyline Smoothing & Simplification

- **`smooth_polyline(&points, sigma)`** attenuates high-frequency staircasing and discretization jitter
  along a polyline using a 1-D Gaussian over arc-neighboring vertices. The end vertices keep their
  place, and a straight line stays as long as it was.
- **`simplify_polyline_rdp(points, epsilon)`** implements **Ramer–Douglas–Peucker** recursive
  chord-distance decimation, returning the sorted vertex indices whose piecewise-linear approximation
  stays within perpendicular tolerance $\varepsilon$ pixels of every intermediate point.

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

let img = Image::<u8>::zeros(128, 128);
let mut det = Edge2DDetector::new();
let edgels = det.detect(&img, &Edge2DConfig::default())?;
let graph = build_graph_from_edgels(128, 128, &edgels, &ContourBuildConfig::default());

for edge in &graph.edges {
    let key_idx = simplify_polyline_rdp(&edge.points, 0.5)?;
    println!("edge with {} pts simplified to {} vertices", edge.points.len(), key_idx.len());
}
# Ok(())
# }
```

## Line & Arc Primitive Segmentation

Requires both the `contour` and `fit` Cargo features (both enabled by default). `segment_polyline`
cuts an ordered point sequence into lines and arcs, and `segment_contour_edge` does so for one edge of
a graph. For a whole outline, give the points of a chain to `segment_polyline`:

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

// 40 px straight on, then a quarter of a circle of radius 20 px.
let mut points: Vec<Point2f> = (0..40).map(|i| Point2f::new(i as f32, 50.0)).collect();
points.extend((0..=31).map(|i| {
    let (sin, cos) = (i as f32 / 20.0).sin_cos();
    Point2f::new(40.0 + 20.0 * sin, 70.0 - 20.0 * cos)
}));

let found = segment_polyline(&points, false, &ContourSegmentConfig::default())?;
let [ContourPrimitive::Line(line), ContourPrimitive::Arc(arc)] = &found.primitives[..] else {
    panic!("{found:?}");
};
assert!((arc.circle.radius - 20.0).abs() < 0.1);
assert_eq!(line.end, arc.start);
assert!(found.unexplained.is_empty());
# Ok(())
# }
```

The result has **the fewest pieces that each stay within your limits**, `max_line_dev` and `max_arc_dev`. Of
equally many, it has the ones that fit best. So the limits decide how finely a contour is cut. A part that is
a little out of round stays one arc, and a lower limit shows where it is not round. Where a line and an arc
both stay within the limits, the piece is a line unless its points show a curve.

- **The limits allow for noise.** A limit $L$ holds as $\sqrt{L^2 + (3\sigma)^2}$, with the noise $\sigma$ of a point,
  which is measured on the contour, and as $1.41 L$ at most. Read `max_dev` to see how far the points of a piece are off.
- **Every point is in one place:** in the `range` of a piece, or in one of the `unexplained`
  stretches. Each of these says why: points that are not finite, too few points, or no line and no arc within
  the limits. A repeated closing point counts once.
- **Neighbours share their end point.** It is where the two shapes meet, or halfway between them
  where they only come close. When that is far from the data, the end is at the data. Across a gap before a corner no such
  place is within the limits of both pieces, and each keeps its own end. A smooth join of a line and an arc is found, but
  the two need not be exactly tangent.
- **A closed contour has no first point.** Beginning elsewhere on it gives the same pieces, and so does going round the other way, but for rare
  cases in strong noise.

Five results can surprise:

- **What fits one piece within the limits is one piece.** A 60 px line and an arc of radius 367 px over 10.5° are one arc at the default
  limits of 1 px. Squares with sides under 12 px and hexagons with sides under 20 px are not reliable
  there, and a square of 8 px is one circle. With limits of 0.5 px, sides of 10 and 14 px are enough
  ([evidence](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/evidence/pcb.md#small-shapes)). Set the limits well below the smallest detail that matters.
- **A rounded corner needs about 8 points to be an arc.** That is a radius of 5 px at 90° and
  of 12 px at 60°. A shorter rounding belongs to the two lines beside it when they stay within the limits, takes points from them when they do
  not, and is otherwise an unexplained stretch. The
  [evidence](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/evidence/pcb.md#rounded-corners)
  has the counts over radii, angles and noise.
- **A shallow rounding is two lines at the default limits,** because it stays within 1 px of them: a radius of 5 px at 60°, and mostly 8 px at 45°. Set
  `max_line_dev` to 0.4 to get an arc there. The edge detector rounds sharp corners too, and with this limit those become arcs as well.
- **With `min_segment_points` at 5, small arcs are right, and there are arcs that should not be.** A radius of 3 px at 90° is found.
  But the edge detector rounds a sharp corner over about 5 points too, and most sharp squares get an arc.
- **An arc that sweeps less than `min_arc_sweep_rad`, 10° by default, comes back as lines.**

In Python, call `vm.segment_polyline(chain.points, chain.closed)` for one ordered polyline or
`graph.segment_primitives()` for every edge of a `vm.ContourGraph`. Both give `primitives` and
`unexplained`.
