# Contour Graphs & Primitive Segmentation

Isolated subpixel edgels know *where* an edge passes and which direction it faces, but metrology and
inspection need connected curves, closed boundaries, corners, straight segments, and circular arcs.
`vision_metrology::contour` turns unordered edgels into a clean topological graph and decomposes its
polylines into geometric primitives.

<figure>
  <img src="../assets/showcase-contours.png" alt="Circuit board traces outlined by fitted straight lines and circular arcs" width="640" />
  <figcaption>Copper traces as fitted lines (green) and arcs (amber), at twice the photo's size. Rose dots are graph junctions. Reflections on the solder joints give edges too, and most junctions sit there.</figcaption>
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

## Polyline Smoothing & Simplification

- **`smooth_polyline(&points, sigma)`** attenuates high-frequency staircasing and discretization jitter
  along a polyline using a 1-D Gaussian over arc-neighboring vertices. The end vertices keep their
  place, and a straight line stays as long as it was.
- **`simplify_polyline_rdp(points, epsilon)`** implements **Ramer–Douglas–Peucker** recursive
  chord-distance decimation, returning the sorted vertex indices whose piecewise-linear approximation
  stays within perpendicular tolerance $\varepsilon$ pixels of every intermediate point.

```rust
use vision_metrology::prelude::*;

let img = Image::<u8>::zeros(128, 128);
let mut det = Edge2DDetector::new();
let edgels = det.detect(&img, &Edge2DConfig::default());
let graph = build_graph_from_edgels(128, 128, &edgels, &ContourBuildConfig::default());

for edge in &graph.edges {
    let key_idx = simplify_polyline_rdp(&edge.points, 0.5);
    println!("edge with {} pts simplified to {} vertices", edge.points.len(), key_idx.len());
}
```

## Line & Arc Primitive Segmentation

Requires both the `contour` and `fit` Cargo features (both enabled by default). `segment_polyline`
and `segment_contour_edge` split an ordered point sequence into geometric `ContourPrimitive::Line`
and `ContourPrimitive::Arc` spans.

Corner detection uses a stride derived from `smooth_sigma` to compare
turning angles. Use `smooth_polyline` separately for Gaussian smoothing.
The segmentation step fits raw points, considers line and arc candidates,
and greedily merges adjacent spans. Where both a line and an arc fit within
tolerance, the arc is taken when its RMS is clearly smaller, on few points by
a wider margin. This depends only on the points of the span. Each result meets the configured
minimum support and its line or arc deviation limit. Unsupported spans leave
gaps. Inspect inclusive point ranges to locate them. A repeated closing point
counts once.

In Python, call `vm.segment_polyline` for one ordered polyline or
`graph.segment_primitives()` for a `vm.ContourGraph`.
