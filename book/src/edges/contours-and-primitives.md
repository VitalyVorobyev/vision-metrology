# Contour Graphs & Primitive Segmentation

Isolated subpixel edgels know *where* an edge passes and which direction it faces, but metrology and
inspection need connected curves, closed boundaries, corners, straight segments, and circular arcs.
`vision_metrology::contour` turns unordered edgels into a clean topological graph and decomposes its
polylines into geometric primitives.

<figure>
  <img src="../assets/contour-graph.png" alt="Contour graph showing connected edges and junctions" width="520" />
  <figcaption>Subpixel contour graph with junction nodes, endpoints, and smooth connected chains.</figcaption>
</figure>

## Building `ContourGraph`

`build_graph(&img, &edge_cfg, &contour_cfg)` runs `Edge2DDetector` and constructs a `ContourGraph`;
`build_graph_from_edgels(w, h, &edgels, &contour_cfg)` accepts pre-computed or externally filtered
edgels directly.

Inside construction:

1. **Occupancy thinning (optional, default `true`):** because `Edge2DDetector` performs axis-aligned
   NMS rather than strict topological thinning, corners and noisy diagonal runs can leave pixels 1–2 px
   thick. With `ContourBuildConfig::thin = true`, Zhang–Suen morphological thinning reduces occupancy to
   an 8-connected 1-pixel skeleton while keeping the original subpixel `Point2f` coordinates anchored to
   every surviving grid cell.
2. **Crossing-number node classification:** each foreground pixel counts transitions around its 8
   neighbors (`Connectivity::C8` default, or `C4`):
   - **Degree `1`** → `NodeKind::Endpoint`
   - **Degree `>= 3`** → `NodeKind::Junction`
   - **Degree `2`** → interior chain vertex traced into a `GraphEdge`
3. **Component filtering & optional attributes:** components smaller than `min_component_size` are
   pruned. Setting `record_strengths = true` keeps per-vertex gradient magnitude; `record_geometry = true`
   computes smoothed tangents, curvature $\kappa$, and arc-length parameterizations along every `GraphEdge`.

## Polyline Smoothing & Simplification

- **`smooth_polyline(&points, sigma)`** attenuates high-frequency staircasing and discretization jitter
  along a polyline using a 1-D Gaussian over arc-neighboring vertices.
- **`simplify_polyline_rdp(points, epsilon)`** implements **Ramer–Douglas–Peucker** recursive
  chord-distance decimation, returning the sorted vertex indices whose piecewise-linear approximation
  stays within perpendicular tolerance $\varepsilon$ pixels of every intermediate point.

```rust
use vision_metrology::contour::{ContourBuildConfig, build_graph_from_edgels, simplify_polyline_rdp};
use vision_metrology::{Edge2DConfig, Edge2DDetector, Image};

let img = Image::<u8>::new_fill(128, 128, 0);
let mut det = Edge2DDetector::new();
let edgels = det.detect(&img.as_view(), &Edge2DConfig::default());
let graph = build_graph_from_edgels(128, 128, &edgels, &ContourBuildConfig::default());

for edge in &graph.edges {
    let key_idx = simplify_polyline_rdp(&edge.points, 0.5);
    println!("edge with {} pts simplified to {} vertices", edge.points.len(), key_idx.len());
}
```

## Line & Arc Primitive Segmentation

Requires both the `contour` and `fit` Cargo features (both enabled by default). `segment_polyline`
and `segment_contour_edge` split an ordered point sequence into geometric `ContourPrimitive::Line`
and `ContourPrimitive::Arc` spans:

1. **Corner detection:** estimates smoothed local turning angles (Gaussian window `smooth_sigma`)
   and inserts hard breakpoints wherever a turn exceeds `corner_angle_rad`.
2. **Candidate span classification & greedy merging:** spans with at least `min_segment_points` points
   test orthogonal-distance line fit against `max_line_dev` and geometric circle fit against
   `max_arc_dev` (requiring radius $\le \text{max\_arc\_radius}$ and angular sweep
   $\ge \text{min\_arc\_sweep\_rad}$ so near-straight segments stay lines). Adjacent compatible
   primitives merge greedily when their combined fit remains within tolerance, selecting the primitive
   with lower RMS residual.

In Python, `vm.build_contour_graph`, `vm.build_graph_from_edgels`, `vm.smooth_polyline`,
`vm.simplify_polyline_rdp`, `vm.segment_polyline`, and `vm.segment_contour_edge` expose identical
topology and primitive types.
