use vm_primitives::edge::{Edge2DConfig, Edge2DDetector, Edgel};
use vm_primitives::{AsImageView, Connectivity, Error, Image, Pixel, Point2f, Vec2f, thin_binary};

use super::chain::EdgeEnd;
use super::graph::{ContourGraph, EdgeId, GraphEdge, Node, NodeKind};
use super::grid::{
    GridCtx, arc_length, build_active_mask, connected_neighbor, dirs_for, end_pixel_from_points,
    ensure_terminal_node, is_link_used, kind_from_degree, linear_idx, topology_degree, trace_chain,
};

/// Configuration for contour graph construction.
///
/// All fields are public. Construct with `ContourBuildConfig::default()` and
/// override individual fields as needed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContourBuildConfig {
    /// Grid adjacency model used to link edgels. Default: [`Connectivity::C8`].
    pub connectivity: Connectivity,
    /// Discard connected components with fewer than this many edgels.
    /// Default: `2`.
    pub min_component_size: usize,
    /// When `true`, store per-vertex gradient strength in [`GraphEdge::strengths`].
    /// Default: `false`.
    pub record_strengths: bool,
    /// When `true`, compute every edge's geometry after building the graph,
    /// populating [`GraphEdge::tangents`], `curvatures`, and `arc_params`.
    /// Default: `false`.
    pub record_geometry: bool,
    /// Thin the edgel occupancy mask (Zhang-Suen) before tracing. Default: `true`.
    ///
    /// Graph construction classifies a pixel by its crossing number, which is
    /// only a meaningful degree on a set that is already one pixel wide.
    /// [`Edge2DDetector`] suppresses along the image axis closest to the
    /// gradient, which keeps one pixel per row or column of a clean edge, but
    /// does not guarantee a one-pixel-wide set: where both axes tie, at corners
    /// and in noise it can keep a band 1-2 px thick, and so can other edgel
    /// sources. Fed such a band, nearly every pixel looks like a junction and
    /// contours shatter into fragments a few points long.
    ///
    /// Thinning reduces the mask to a true skeleton first. Only the occupancy
    /// mask is thinned -- surviving edgels keep their original subpixel
    /// positions and normals, so precision is unaffected.
    ///
    /// Set to `false` only when the input is already one pixel wide (for
    /// example an edgel set derived from a skeleton or from vector geometry),
    /// in which case thinning is wasted work.
    pub thin: bool,
}

impl Default for ContourBuildConfig {
    fn default() -> Self {
        Self {
            connectivity: Connectivity::C8,
            min_component_size: 2,
            record_strengths: false,
            record_geometry: false,
            thin: true,
        }
    }
}

/// Run edge detection on `img` and build a contour graph in one step.
///
/// Equivalent to calling [`Edge2DDetector::detect`] followed by
/// [`build_graph_from_edgels`]. An image without edges gives an empty graph.
///
/// # Errors
/// [`Error::InvalidConfig`] when `edge_cfg` fails [`Edge2DConfig::validate`].
pub fn build_graph_from_detector_output<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    detector: &mut Edge2DDetector,
    edge_cfg: &Edge2DConfig,
    contour_cfg: &ContourBuildConfig,
) -> Result<ContourGraph, Error> {
    let img = img.as_view();
    let edgels = detector.detect(img, edge_cfg)?;
    Ok(build_graph_from_edgels(
        img.width(),
        img.height(),
        &edgels,
        contour_cfg,
    ))
}

/// Build a contour graph from a pre-detected edgel slice.
///
/// `width` and `height` are the dimensions of the source image (used to
/// allocate the grid map). Returns an empty graph when `edgels` is empty.
pub fn build_graph_from_edgels(
    width: usize,
    height: usize,
    edgels: &[Edgel],
    cfg: &ContourBuildConfig,
) -> ContourGraph {
    let n = match width.checked_mul(height) {
        Some(v) => v,
        None => {
            return ContourGraph {
                width,
                height,
                nodes: Vec::new(),
                edges: Vec::new(),
            };
        }
    };

    if width == 0 || height == 0 || edgels.is_empty() {
        return ContourGraph {
            width,
            height,
            nodes: Vec::new(),
            edges: Vec::new(),
        };
    }

    let dirs = dirs_for(cfg.connectivity);

    let mut edgel_at = vec![-1_i32; n];
    for (i, e) in edgels.iter().enumerate() {
        let Some(i32_idx) = i32::try_from(i).ok() else {
            break;
        };

        let (x, y) = e.idx;
        if x >= width || y >= height {
            continue;
        }

        let p = y * width + x;
        let prev = edgel_at[p];
        if prev < 0 {
            edgel_at[p] = i32_idx;
            continue;
        }

        let prev_idx = prev as usize;
        if e.strength > edgels[prev_idx].strength {
            edgel_at[p] = i32_idx;
        }
    }

    let mut raw_edge = vec![0_u8; n];
    for i in 0..n {
        if edgel_at[i] >= 0 {
            raw_edge[i] = 1;
        }
    }

    if cfg.thin {
        // `thin_binary` treats any non-zero value as foreground, so the 0/1
        // occupancy mask can go in directly; it comes back as 0/255.
        let mask = Image::from_vec(width, height, raw_edge).expect("dimensions ok");
        let skeleton = thin_binary(mask.as_view());
        raw_edge = skeleton.data().iter().map(|&v| u8::from(v > 0)).collect();

        // Keep `edgel_at` consistent with the thinned mask. Helpers such as
        // `end_pixel_from_points` consult it directly rather than going through
        // the active mask, so an edgel whose pixel did not survive must be
        // cleared here as well.
        for (p, &keep) in raw_edge.iter().enumerate() {
            if keep == 0 {
                edgel_at[p] = -1;
            }
        }
    }

    let active = build_active_mask(
        &raw_edge,
        width,
        height,
        cfg.connectivity,
        cfg.min_component_size,
    );

    let mut deg = vec![0_u8; n];
    for p in 0..n {
        if active[p] == 0 {
            continue;
        }
        deg[p] = topology_degree(p, &active, width, height, cfg.connectivity, dirs);
    }

    let grid = GridCtx {
        active: &active,
        edgel_at: &edgel_at,
        edgels,
        width,
        height,
        connectivity: cfg.connectivity,
        record_strengths: cfg.record_strengths,
    };

    let mut nodes = Vec::new();
    let mut node_at = vec![-1_i32; n];
    for p in 0..n {
        if active[p] == 0 || deg[p] == 2 {
            continue;
        }

        let eidx = edgel_at[p] as usize;
        let (x, y) = (p % width, p / width);
        let node_id = nodes.len();
        node_at[p] = node_id as i32;

        nodes.push(Node {
            id: node_id,
            kind: kind_from_degree(deg[p]),
            p: edgels[eidx].p,
            idx: (x, y),
            incident_edges: Vec::new(),
        });
    }

    let mut edges = Vec::new();
    let mut used_link = vec![0_u8; n];
    let mut normals = Vec::new();

    let mut start_node = 0_usize;
    while start_node < nodes.len() {
        let start_idx = linear_idx(nodes[start_node].idx, width);

        for &dir in dirs {
            let Some(first) =
                connected_neighbor(start_idx, dir, &active, width, height, cfg.connectivity)
            else {
                continue;
            };
            if is_link_used(&used_link, start_idx, dir) {
                continue;
            }

            let (points, strengths, end_idx, closed, score) = trace_chain(
                start_idx,
                first,
                dir,
                &grid,
                &node_at,
                &mut used_link,
                &mut normals,
            );

            let end_node = if let Some(id) = end_idx {
                id
            } else {
                ensure_terminal_node(
                    end_pixel_from_points(&points, &grid),
                    &mut node_at,
                    &mut nodes,
                    &deg,
                    &grid,
                    NodeKind::End,
                )
            };

            let edge_id = edges.len();
            let is_loop = closed && start_node == end_node;
            let length = arc_length(&points, closed);
            edges.push(GraphEdge {
                id: edge_id,
                a: start_node,
                b: end_node,
                length,
                score,
                is_loop,
                ends: ends_of(&points, &normals, length, is_loop),
                points,
                strengths,
                tangents: None,
                curvatures: None,
                arc_params: None,
            });
        }

        start_node += 1;
    }

    // Handle loop components with no degree!=2 nodes.
    for p in 0..n {
        if active[p] == 0 {
            continue;
        }

        for &dir in dirs {
            let Some(next) = connected_neighbor(p, dir, &active, width, height, cfg.connectivity)
            else {
                continue;
            };
            if is_link_used(&used_link, p, dir) {
                continue;
            }

            let anchor = ensure_terminal_node(
                p,
                &mut node_at,
                &mut nodes,
                &deg,
                &grid,
                NodeKind::LoopAnchor,
            );

            let (points, strengths, _end_idx, closed, score) =
                trace_chain(p, next, dir, &grid, &node_at, &mut used_link, &mut normals);

            let (a, b, is_loop) = if closed {
                (anchor, anchor, true)
            } else {
                let end_node = ensure_terminal_node(
                    end_pixel_from_points(&points, &grid),
                    &mut node_at,
                    &mut nodes,
                    &deg,
                    &grid,
                    NodeKind::End,
                );
                (anchor, end_node, anchor == end_node)
            };

            let edge_id = edges.len();
            let length = arc_length(&points, is_loop);
            edges.push(GraphEdge {
                id: edge_id,
                a,
                b,
                length,
                score,
                is_loop,
                ends: ends_of(&points, &normals, length, is_loop),
                points,
                strengths,
                tangents: None,
                curvatures: None,
                arc_params: None,
            });
        }
    }

    for edge in &edges {
        let a = edge.a;
        let b = edge.b;
        let id: EdgeId = edge.id;
        nodes[a].incident_edges.push(id);
        if a != b {
            nodes[b].incident_edges.push(id);
        }
    }

    let mut graph = ContourGraph {
        width,
        height,
        nodes,
        edges,
    };

    if cfg.record_geometry {
        for edge in &mut graph.edges {
            edge.compute_geometry();
        }
    }

    graph
}

fn ends_of(
    points: &[Point2f],
    normals: &[Vec2f],
    length: f32,
    is_loop: bool,
) -> [Option<EdgeEnd>; 2] {
    if is_loop {
        [None; 2]
    } else {
        EdgeEnd::of_edge(points, normals, length)
    }
}

#[cfg(test)]
mod tests {
    use vm_primitives::edge::{Edge2DConfig, Edge2DDetector, Edgel};
    use vm_primitives::{Connectivity, Image, Point2f, Vec2f};

    use crate::contour::{
        ContourBuildConfig, NodeKind, build_graph_from_detector_output, build_graph_from_edgels,
    };

    fn e(x: usize, y: usize) -> Edgel {
        Edgel::new(
            Point2f::new(x as f32, y as f32),
            Vec2f::new(1.0, 0.0),
            1.0,
            (x, y),
        )
    }

    #[test]
    fn t_junction_graph() {
        let mut edgels = Vec::new();
        for y in 1..=7 {
            edgels.push(e(4, y));
        }
        for x in 5..=7 {
            edgels.push(e(x, 4));
        }

        let cfg = ContourBuildConfig {
            connectivity: Connectivity::C8,
            min_component_size: 2,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };
        let g = build_graph_from_edgels(9, 9, &edgels, &cfg);

        assert_eq!(g.num_junctions(), 1);
        assert_eq!(g.num_ends(), 3);
        assert_eq!(g.edges.len(), 3);

        let j = g
            .iter_junctions()
            .next()
            .expect("junction should be present");
        assert_eq!(j.idx, (4, 4));
        assert_eq!(j.incident_edges.len(), 3);

        for edge in g.iter_edges() {
            assert!(edge.points.len() >= 2);
        }
    }

    #[test]
    fn y_junction_graph() {
        let mut edgels = Vec::new();
        for y in 1..=4 {
            edgels.push(e(4, y));
        }
        edgels.push(e(3, 5));
        edgels.push(e(2, 6));
        edgels.push(e(5, 5));
        edgels.push(e(6, 6));

        let cfg = ContourBuildConfig {
            connectivity: Connectivity::C8,
            min_component_size: 2,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };
        let g = build_graph_from_edgels(9, 9, &edgels, &cfg);

        assert_eq!(g.num_junctions(), 1);
        assert_eq!(g.num_ends(), 3);
        assert_eq!(g.edges.len(), 3);
        for edge in g.iter_edges() {
            assert!(edge.points.len() >= 2);
        }
    }

    #[test]
    fn loop_component_creates_loop_edge() {
        let mut edgels = Vec::new();
        for x in 2..=5 {
            edgels.push(e(x, 2));
            edgels.push(e(x, 5));
        }
        for y in 3..=4 {
            edgels.push(e(2, y));
            edgels.push(e(5, y));
        }

        let cfg = ContourBuildConfig {
            connectivity: Connectivity::C4,
            min_component_size: 2,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };
        let g = build_graph_from_edgels(9, 9, &edgels, &cfg);

        assert_eq!(g.num_junctions(), 0);
        assert_eq!(g.num_ends(), 0);
        assert_eq!(g.edges.len(), 1);
        assert!(g.edges[0].is_loop);
        assert_eq!(g.edges[0].a, g.edges[0].b);

        assert_eq!(g.nodes.len(), 1);
        assert_eq!(g.nodes[0].kind, NodeKind::LoopAnchor);
    }

    #[test]
    fn detector_output_builder_smoke() {
        let w = 64;
        let h = 48;
        let mut data = vec![0_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                data[y * w + x] = if x >= 32 { 255 } else { 0 };
            }
        }

        let img = Image::from_vec(w, h, data).expect("valid image");
        let mut detector = Edge2DDetector::new();
        let edge_cfg = Edge2DConfig::default();
        let contour_cfg = ContourBuildConfig::default();

        let g =
            build_graph_from_detector_output(img.as_view(), &mut detector, &edge_cfg, &contour_cfg)
                .unwrap();

        assert!(!g.edges.is_empty());
    }

    #[test]
    fn c8_staircase_chain_stays_single_edge() {
        let edgels = vec![e(1, 1), e(2, 1), e(3, 2), e(4, 2), e(5, 3), e(6, 3)];
        let cfg = ContourBuildConfig {
            connectivity: Connectivity::C8,
            min_component_size: 2,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };
        let g = build_graph_from_edgels(10, 8, &edgels, &cfg);

        assert_eq!(g.num_junctions(), 0);
        assert_eq!(g.num_ends(), 2);
        assert_eq!(g.edges.len(), 1);
        assert!(g.edges[0].points.len() >= 2);
    }

    /// Renders a filled ring, the canonical two-boundary shape.
    fn ring_image(size: usize, radius: f32, half_width: f32) -> Image<u8> {
        let c = size as f32 / 2.0;
        let data: Vec<u8> = (0..size * size)
            .map(|i| {
                let dx = (i % size) as f32 - c;
                let dy = (i / size) as f32 - c;
                let r = (dx * dx + dy * dy).sqrt();
                if (r - radius).abs() <= half_width {
                    255
                } else {
                    0
                }
            })
            .collect();
        Image::from_vec(size, size, data).expect("valid image")
    }

    #[test]
    fn ring_traces_as_two_closed_contours() {
        // A ring has an inner and an outer boundary and nothing else, so the
        // only correct graph is two loops with no junctions.
        //
        // An 8-connected outline of the two boundaries is about 450 px.
        let img = ring_image(128, 40.0, 2.0);
        let mut det = Edge2DDetector::new();
        let edgels = det.detect(img.as_view(), &Edge2DConfig::default()).unwrap();
        assert!(
            edgels.len() > 400,
            "fixture should produce a rich edgel set"
        );

        let g = build_graph_from_edgels(
            128,
            128,
            &edgels,
            &ContourBuildConfig {
                min_component_size: 5,
                ..Default::default()
            },
        );

        assert_eq!(g.edges.len(), 2, "a ring must trace as two contours");
        assert_eq!(g.nodes.len(), 2, "two closed loops need one anchor each");
        assert!(
            g.nodes.iter().all(|n| n.kind == NodeKind::LoopAnchor),
            "a ring has no junctions or endpoints"
        );

        let longest = g.edges.iter().map(|e| e.points.len()).max().unwrap_or(0);
        assert!(
            longest >= 200,
            "the outer boundary is ~264 px around; got a longest run of {longest}"
        );
    }

    /// The edgels of a ring's two boundaries as bands `2 · half_band` px thick, the
    /// shape a detector that suppresses along the 8-neighbourhood grid gives.
    fn thick_ring_edgels(size: usize, radii: [f32; 2], half_band: f32) -> Vec<Edgel> {
        let c = size as f32 / 2.0;
        (0..size * size)
            .map(|i| (i % size, i / size))
            .filter(|&(x, y)| {
                let r = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
                radii.iter().any(|&rr| (r - rr).abs() <= half_band)
            })
            .map(|(x, y)| e(x, y))
            .collect()
    }

    #[test]
    fn thinning_is_what_prevents_fragmentation() {
        // Pins the meaning of the flag: same edgels, same everything else, and
        // the only difference is whether the occupancy mask is skeletonised
        // first. Without it a thick band is read as a mesh of junctions.
        let edgels = thick_ring_edgels(128, [38.0, 42.0], 0.75);

        let thinned = build_graph_from_edgels(
            128,
            128,
            &edgels,
            &ContourBuildConfig {
                min_component_size: 5,
                thin: true,
                ..Default::default()
            },
        );
        let raw = build_graph_from_edgels(
            128,
            128,
            &edgels,
            &ContourBuildConfig {
                min_component_size: 5,
                thin: false,
                ..Default::default()
            },
        );

        assert_eq!(thinned.edges.len(), 2);
        assert!(
            raw.edges.len() > 100,
            "an unthinned 1.5-px-thick band should over-fragment; got {} edges",
            raw.edges.len()
        );
        assert!(
            raw.nodes.iter().all(|n| n.kind == NodeKind::Junction),
            "every node of the unthinned graph is a spurious junction"
        );
    }

    #[test]
    fn thinning_preserves_subpixel_positions() {
        // Only the occupancy mask is thinned. Every point that survives must be
        // an unmodified edgel position, not a snapped or averaged one.
        let img = ring_image(128, 40.0, 2.0);
        let mut det = Edge2DDetector::new();
        let edgels = det.detect(img.as_view(), &Edge2DConfig::default()).unwrap();
        let g = build_graph_from_edgels(
            128,
            128,
            &edgels,
            &ContourBuildConfig {
                min_component_size: 5,
                ..Default::default()
            },
        );

        for edge in &g.edges {
            for p in &edge.points {
                assert!(
                    edgels
                        .iter()
                        .any(|e| (e.p.x - p.x).abs() < 1e-6 && (e.p.y - p.y).abs() < 1e-6),
                    "contour point ({}, {}) is not an original edgel position",
                    p.x,
                    p.y
                );
            }
        }
    }

    /// C4 must refuse the diagonal step that C8 accepts: a staircase chain is
    /// one connected path under C8 but falls apart into isolated pixels under
    /// C4, where each diagonal neighbor is not a neighbor at all.
    #[test]
    fn c4_disconnects_a_diagonal_staircase_that_c8_connects() {
        let mut edgels = Vec::new();
        for i in 1..=6 {
            edgels.push(e(i, i)); // pure diagonal
        }

        let base = ContourBuildConfig {
            min_component_size: 1,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };

        let g8 = build_graph_from_edgels(
            9,
            9,
            &edgels,
            &ContourBuildConfig {
                connectivity: Connectivity::C8,
                ..base.clone()
            },
        );
        assert_eq!(g8.edges.len(), 1, "C8 sees one chain");
        assert_eq!(g8.num_ends(), 2);

        let g4 = build_graph_from_edgels(
            9,
            9,
            &edgels,
            &ContourBuildConfig {
                connectivity: Connectivity::C4,
                ..base
            },
        );
        // Under C4 every diagonal pixel is isolated: no chains at all, and
        // each pixel becomes its own isolated node.
        assert_eq!(g4.edges.len(), 0, "C4 must not traverse diagonals");
        assert_eq!(
            g4.nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Isolated)
                .count(),
            edgels.len()
        );
    }

    /// `min_component_size` drops small connected components before tracing:
    /// a 3-pixel fleck disappears while the long chain survives untouched.
    #[test]
    fn min_component_size_filters_small_flecks() {
        let mut edgels = Vec::new();
        for x in 1..=10 {
            edgels.push(e(x, 2)); // 10-pixel line
        }
        edgels.push(e(1, 8)); // 3-pixel fleck, far from the line
        edgels.push(e(2, 8));
        edgels.push(e(3, 8));

        let cfg = |min_size: usize| ContourBuildConfig {
            connectivity: Connectivity::C8,
            min_component_size: min_size,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };

        let g_all = build_graph_from_edgels(13, 13, &edgels, &cfg(1));
        assert_eq!(g_all.edges.len(), 2, "both components traced at size 1");

        let g_filtered = build_graph_from_edgels(13, 13, &edgels, &cfg(5));
        assert_eq!(g_filtered.edges.len(), 1, "the fleck must be dropped");
        let edge = &g_filtered.edges[0];
        // The surviving chain is the long line, not the fleck.
        assert!(edge.points.iter().all(|p| (p.y - 2.0).abs() < 0.5));
        assert_eq!(edge.points.len(), 10);
    }
}
