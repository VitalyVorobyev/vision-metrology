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
    /// gradient, and near a diagonal keeps a peak along the other axis where it
    /// closes a gap. That is one pixel per row or column of a clean edge, but
    /// not always a one-pixel-wide set: at a diagonal, at corners and in noise
    /// it can keep a band 1-2 px thick, and so can other edgel sources. Fed such a band, nearly every pixel looks like a junction and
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

    use crate::contour::{ContourBuildConfig, ContourGraph, NodeKind, build_graph_from_edgels};

    /// The graph of edgels at whole pixels of a 13 x 13 image.
    fn graph(at: &[(usize, usize)], connectivity: Connectivity, smallest: usize) -> ContourGraph {
        let edgel = |&(x, y): &(usize, usize)| {
            let p = Point2f::new(x as f32, y as f32);
            Edgel::new(p, Vec2f::new(1.0, 0.0), 1.0, (x, y))
        };
        let edgels: Vec<_> = at.iter().map(edgel).collect();
        let cfg = ContourBuildConfig {
            connectivity,
            min_component_size: smallest,
            record_strengths: false,
            record_geometry: false,
            ..Default::default()
        };
        build_graph_from_edgels(13, 13, &edgels, &cfg)
    }

    #[test]
    fn a_t_junction_joins_three_edges() {
        let mut at: Vec<_> = (1..=7).map(|y| (4, y)).collect();
        at.extend((5..=7).map(|x| (x, 4)));
        let g = graph(&at, Connectivity::C8, 2);
        assert_eq!((g.num_junctions(), g.num_ends(), g.edges.len()), (1, 3, 3));
        let j = g.iter_junctions().next().expect("a junction");
        assert_eq!((j.idx, j.incident_edges.len()), ((4, 4), 3));
        assert!(g.iter_edges().all(|e| e.points.len() >= 2));
    }

    #[test]
    fn a_square_is_one_loop_at_one_anchor() {
        let mut at: Vec<_> = (2..=5).flat_map(|x| [(x, 2), (x, 5)]).collect();
        at.extend((3..=4).flat_map(|y| [(2, y), (5, y)]));
        let g = graph(&at, Connectivity::C4, 2);
        assert_eq!((g.nodes.len(), g.edges.len()), (1, 1));
        assert_eq!(g.nodes[0].kind, NodeKind::LoopAnchor);
        assert!(g.edges[0].is_loop && g.edges[0].a == g.edges[0].b);
    }

    /// A ring has an inner and an outer boundary, of about 240 and 264 px, and nothing else.
    #[test]
    fn a_ring_is_two_closed_contours() {
        let img = Image::from_fn(128, 128, |x, y| {
            let r = (x as f32 - 64.0).hypot(y as f32 - 64.0);
            if (r - 40.0).abs() <= 2.0 { 255u8 } else { 0 }
        });
        let edgels = Edge2DDetector::new()
            .detect(&img, &Edge2DConfig::default())
            .unwrap();
        let cfg = ContourBuildConfig {
            min_component_size: 5,
            ..Default::default()
        };
        let g = build_graph_from_edgels(128, 128, &edgels, &cfg);
        assert_eq!((g.nodes.len(), g.edges.len()), (2, 2));
        assert!(g.edges.iter().all(|e| e.curvatures.is_none()));
        let cfg = ContourBuildConfig {
            record_geometry: true,
            ..cfg
        };
        let measured = build_graph_from_edgels(128, 128, &edgels, &cfg);
        for e in &measured.edges {
            assert_eq!(e.curvatures.as_ref().map(Vec::len), Some(e.points.len()));
        }
        assert!(g.nodes.iter().all(|n| n.kind == NodeKind::LoopAnchor));
        assert!(g.edges.iter().all(|e| e.points.len() >= 200));
    }

    /// Steps along a diagonal are steps of C8 and not of C4.
    #[test]
    fn a_diagonal_is_connected_in_c8_only() {
        let at: Vec<_> = (1..=6).map(|i| (i, i)).collect();
        let g = graph(&at, Connectivity::C8, 1);
        assert_eq!((g.edges.len(), g.num_ends()), (1, 2));
        let g = graph(&at, Connectivity::C4, 1);
        assert_eq!((g.edges.len(), g.nodes.len()), (0, 6));
        assert!(g.nodes.iter().all(|n| n.kind == NodeKind::Isolated));
    }

    #[test]
    fn min_component_size_drops_small_flecks() {
        let mut at: Vec<_> = (1..=10).map(|x| (x, 2)).collect();
        at.extend([(1, 8), (2, 8), (3, 8)]);
        for (smallest, expected) in [(1, 2), (3, 2), (4, 1), (10, 1), (11, 0)] {
            let g = graph(&at, Connectivity::C8, smallest);
            assert_eq!(g.edges.len(), expected, "{smallest}");
            assert!(expected != 1 || g.edges[0].points.len() == 10);
        }
    }
}
