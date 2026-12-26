# Contour Graphs & Primitive Segmentation

Isolated subpixel edgels know *where* an edge passes and which direction it faces, but metrology and
inspection need connected curves, closed boundaries, corners, straight segments, and circular arcs.
`vision_metrology::contour` turns unordered edgels into a clean topological graph and decomposes its
polylines into geometric primitives.

<figure>
  <img src="../assets/showcase-contours.png" alt="Traces of a circuit board outlined by fitted lines and arcs" width="640" />
  <figcaption>Part of a circuit board without solder joints, at four times the photo's size. Fitted lines (green) and arcs (amber) follow 99% of the outlines within 2 px. An AI model, not a person, read the outlines and the widths from the photo. The 3 false pieces (rose) are two reflections and a bit of rim that the reading left out, and the rose dots are gaps. At the 16 cyan stations the width of the trace has an rms error of 0.38 px, where its two readings differ by 0.37 px. Outlines moved by 1 px fail the check. Short straight runs are often fitted as shallow arcs, and corners are left open.</figcaption>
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
and `segment_contour_edge` split an ordered point sequence into geometric `ContourPrimitive::Line`
and `ContourPrimitive::Arc` spans.

Corner detection uses a stride derived from `smooth_sigma` to compare
turning angles. Use `smooth_polyline` separately for Gaussian smoothing.
The segmentation step fits raw points, considers line and arc candidates,
and greedily merges adjacent spans. Where both a line and an arc fit within
tolerance, the arc is taken when the line's RMS is more than 1.35 times the
arc's. This depends only on the points of the span. Each result meets the
configured minimum support and its line or arc deviation limit. Unsupported
spans leave gaps. Inspect inclusive point ranges to locate them. A repeated
closing point counts once.

Two results can surprise:

- **A short stretch of a straight edge can come back as a shallow arc,** because
  noise alone bends it. Of five-point stretches, 15 % do when the points are
  0.08 px off the edge (RMS) and 37 % at 0.16 px; from about 12 points on it is
  rare. Where only lines make sense, raise `min_segment_points` or refit the
  stretch with `fit_line`.
- **A gentle arc and its tangent line can come back as one arc,** when one circle
  fits both within `max_arc_dev`. With the default of 1 px, a 60 px line and an
  arc of radius 367 px over 10.5° give one arc of radius 666 px. With
  0.5 px for `max_line_dev` and `max_arc_dev` and 5° for `min_arc_sweep_rad` they
  come back as a line and an arc of 367 px.

In Python, call `vm.segment_polyline` for one ordered polyline or
`graph.segment_primitives()` for a `vm.ContourGraph`.
