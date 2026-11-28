use vm_primitives::edge::{Edge2DConfig, Edge2DDetector, Edgel};
use vm_primitives::{Image, ImageView, Pixel, Point2f, thin_binary};

use super::graph::{ContourGraph, EdgeId, GraphEdge, Node, NodeId, NodeKind};

const DX: [isize; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
const DY: [isize; 8] = [0, -1, -1, -1, 0, 1, 1, 1];
const DIRS_C4: [u8; 4] = [0, 2, 4, 6];
const DIRS_C8: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Grid connectivity mode for contour tracing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Connectivity {
    /// 4-connectivity: only axis-aligned neighbours (horizontal + vertical).
    C4,
    /// 8-connectivity: axis-aligned + diagonal neighbours.
    ///
    /// Recommended for diagonal edges to avoid spurious chain breaks.
    C8,
}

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
/// [`build_graph_from_edgels`].
pub fn build_graph_from_detector_output<P: Pixel>(
    img: &ImageView<'_, P>,
    detector: &mut Edge2DDetector,
    edge_cfg: &Edge2DConfig,
    contour_cfg: &ContourBuildConfig,
) -> ContourGraph {
    let edgels = detector.detect(img, edge_cfg);
    build_graph_from_edgels(img.width(), img.height(), &edgels, contour_cfg)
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
        let skeleton = thin_binary(&mask.as_view());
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
                cfg.record_strengths,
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
            edges.push(GraphEdge {
                id: edge_id,
                a: start_node,
                b: end_node,
                length: arc_length(&points, closed),
                score,
                is_loop: closed && start_node == end_node,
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

            let (points, strengths, _end_idx, closed, score) = trace_chain(
                p,
                next,
                dir,
                &grid,
                &node_at,
                &mut used_link,
                cfg.record_strengths,
            );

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
            edges.push(GraphEdge {
                id: edge_id,
                a,
                b,
                length: arc_length(&points, is_loop),
                score,
                is_loop,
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

/// Read-only grid state shared by the chain-tracing helpers.
///
/// `trace_chain`, `find_next_neighbor`, `ensure_terminal_node` and
/// `end_pixel_from_points` all consult the same masks, edgel tables and
/// dimensions; bundling them keeps each signature down to the values that
/// actually vary per call.
struct GridCtx<'a> {
    active: &'a [u8],
    edgel_at: &'a [i32],
    edgels: &'a [Edgel],
    width: usize,
    height: usize,
    connectivity: Connectivity,
}

fn trace_chain(
    start: usize,
    first: usize,
    start_dir: u8,
    grid: &GridCtx<'_>,
    node_at: &[i32],
    used_link: &mut [u8],
    record_strengths: bool,
) -> (Vec<Point2f>, Option<Vec<f32>>, Option<NodeId>, bool, f32) {
    let mut points = Vec::new();
    let mut strengths = record_strengths.then(Vec::new);

    let start_edgel = grid.edgel_at[start] as usize;
    points.push(grid.edgels[start_edgel].p);

    let mut sum_strength = grid.edgels[start_edgel].strength;
    let mut num_strength = 1_usize;
    if let Some(s) = &mut strengths {
        s.push(grid.edgels[start_edgel].strength);
    }

    let mut prev = start;
    let mut cur = first;
    let mut dir = start_dir;
    let mut end_node = None;
    let mut is_closed = false;

    let max_steps = grid.active.len().max(1);
    for _ in 0..max_steps {
        mark_link_both(used_link, prev, dir, cur);

        let cur_edgel = grid.edgel_at[cur] as usize;
        points.push(grid.edgels[cur_edgel].p);
        sum_strength += grid.edgels[cur_edgel].strength;
        num_strength += 1;
        if let Some(s) = &mut strengths {
            s.push(grid.edgels[cur_edgel].strength);
        }

        if cur == start {
            is_closed = true;
            end_node = node_at[cur].try_into().ok();
            break;
        }

        if node_at[cur] >= 0 {
            end_node = node_at[cur].try_into().ok();
            break;
        }

        let Some((next_dir, next)) = find_next_neighbor(cur, prev, grid, used_link) else {
            break;
        };

        if next == start {
            mark_link_both(used_link, cur, next_dir, start);
            is_closed = true;
            end_node = node_at[start].try_into().ok();
            break;
        }

        prev = cur;
        cur = next;
        dir = next_dir;
    }

    let score = if num_strength == 0 {
        0.0
    } else {
        sum_strength / num_strength as f32
    };

    (points, strengths, end_node, is_closed, score)
}

fn find_next_neighbor(
    cur: usize,
    prev: usize,
    grid: &GridCtx<'_>,
    used_link: &[u8],
) -> Option<(u8, usize)> {
    let mut fallback = None;
    for &dir in dirs_for(grid.connectivity) {
        let Some(nb) = connected_neighbor(
            cur,
            dir,
            grid.active,
            grid.width,
            grid.height,
            grid.connectivity,
        ) else {
            continue;
        };
        if nb == prev {
            continue;
        }

        if !is_link_used(used_link, cur, dir) {
            return Some((dir, nb));
        }

        if fallback.is_none() {
            fallback = Some((dir, nb));
        }
    }

    fallback
}

fn build_active_mask(
    raw_edge: &[u8],
    width: usize,
    height: usize,
    connectivity: Connectivity,
    min_component_size: usize,
) -> Vec<u8> {
    let n = raw_edge.len();
    let mut active = vec![0_u8; n];

    let min_size = min_component_size.max(1);
    if min_size <= 1 {
        for i in 0..n {
            if raw_edge[i] != 0 {
                active[i] = 1;
            }
        }
        return active;
    }

    let dirs = dirs_for(connectivity);
    let mut seen = vec![0_u8; n];
    let mut stack = Vec::new();
    let mut component = Vec::new();

    for i in 0..n {
        if raw_edge[i] == 0 || seen[i] != 0 {
            continue;
        }

        stack.clear();
        component.clear();
        seen[i] = 1;
        stack.push(i);

        while let Some(p) = stack.pop() {
            component.push(p);
            for &dir in dirs {
                let Some(nb) = connected_neighbor(p, dir, raw_edge, width, height, connectivity)
                else {
                    continue;
                };
                if seen[nb] == 0 {
                    seen[nb] = 1;
                    stack.push(nb);
                }
            }
        }

        if component.len() >= min_size {
            for &p in &component {
                active[p] = 1;
            }
        }
    }

    active
}

fn ensure_terminal_node(
    pixel: usize,
    node_at: &mut [i32],
    nodes: &mut Vec<Node>,
    deg: &[u8],
    grid: &GridCtx<'_>,
    fallback_kind: NodeKind,
) -> NodeId {
    if node_at[pixel] >= 0 {
        return node_at[pixel] as usize;
    }

    let eidx = grid.edgel_at[pixel] as usize;
    let (x, y) = (pixel % grid.width, pixel / grid.width);

    let kind = match deg[pixel] {
        0 => NodeKind::Isolated,
        1 => NodeKind::End,
        2 => fallback_kind,
        _ => NodeKind::Junction,
    };

    let node_id = nodes.len();
    node_at[pixel] = node_id as i32;

    nodes.push(Node {
        id: node_id,
        kind,
        p: grid.edgels[eidx].p,
        idx: (x, y),
        incident_edges: Vec::new(),
    });

    node_id
}

fn end_pixel_from_points(points: &[Point2f], grid: &GridCtx<'_>) -> usize {
    let GridCtx {
        edgel_at,
        edgels,
        width,
        height,
        ..
    } = *grid;
    // Fallback for malformed chains: map last point back to integer idx if exact,
    // otherwise scan for the nearest available edgel pixel.
    let last = points[points.len().saturating_sub(1)];
    let xr = last.x.round();
    let yr = last.y.round();
    if xr >= 0.0 && yr >= 0.0 {
        let x = xr as usize;
        let y = yr as usize;
        if x < width && y < height {
            let idx = y * width + x;
            if edgel_at[idx] >= 0 {
                return idx;
            }
        }
    }

    let mut best = 0usize;
    let mut best_d2 = f32::INFINITY;
    for (i, e) in edgels.iter().enumerate() {
        let (x, y) = e.idx;
        if x >= width || y >= height {
            continue;
        }
        let dx = e.p.x - last.x;
        let dy = e.p.y - last.y;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = i;
        }
    }

    let (bx, by) = edgels[best].idx;
    by * width + bx
}

fn kind_from_degree(d: u8) -> NodeKind {
    match d {
        0 => NodeKind::Isolated,
        1 => NodeKind::End,
        _ => NodeKind::Junction,
    }
}

fn arc_length(points: &[Point2f], closed: bool) -> f32 {
    if points.len() < 2 {
        return 0.0;
    }

    let mut len = 0.0_f32;
    for i in 1..points.len() {
        let dx = points[i].x - points[i - 1].x;
        let dy = points[i].y - points[i - 1].y;
        len += (dx * dx + dy * dy).sqrt();
    }

    if closed {
        let first = points[0];
        let last = points[points.len() - 1];
        let dx = first.x - last.x;
        let dy = first.y - last.y;
        len += (dx * dx + dy * dy).sqrt();
    }

    len
}

#[inline]
fn linear_idx(idx: (usize, usize), width: usize) -> usize {
    idx.1 * width + idx.0
}

#[inline]
fn dirs_for(connectivity: Connectivity) -> &'static [u8] {
    match connectivity {
        Connectivity::C4 => &DIRS_C4,
        Connectivity::C8 => &DIRS_C8,
    }
}

#[inline]
fn opposite_dir(dir: u8) -> u8 {
    (dir + 4) & 7
}

#[inline]
fn is_link_used(used_link: &[u8], p: usize, dir: u8) -> bool {
    let bit = 1_u8 << dir;
    (used_link[p] & bit) != 0
}

#[inline]
fn mark_link_both(used_link: &mut [u8], a: usize, dir_ab: u8, b: usize) {
    used_link[a] |= 1_u8 << dir_ab;
    used_link[b] |= 1_u8 << opposite_dir(dir_ab);
}

#[inline]
fn neighbor_index(p: usize, dir: u8, width: usize, height: usize) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }

    let x = p % width;
    let y = p / width;
    let nx = x as isize + DX[dir as usize];
    let ny = y as isize + DY[dir as usize];
    if nx < 0 || ny < 0 {
        return None;
    }

    let (nxu, nyu) = (nx as usize, ny as usize);
    if nxu >= width || nyu >= height {
        return None;
    }

    Some(nyu * width + nxu)
}

#[inline]
fn connected_neighbor(
    p: usize,
    dir: u8,
    occupancy: &[u8],
    width: usize,
    height: usize,
    connectivity: Connectivity,
) -> Option<usize> {
    let nb = neighbor_index(p, dir, width, height)?;
    if occupancy[nb] == 0 {
        return None;
    }

    if connectivity == Connectivity::C8 && is_diagonal_dir(dir) {
        let x = p % width;
        let y = p / width;
        let dx = DX[dir as usize];
        let dy = DY[dir as usize];

        let side_a = index_if_in_bounds(x as isize + dx, y as isize, width, height);
        let side_b = index_if_in_bounds(x as isize, y as isize + dy, width, height);
        // Suppress corner-cut diagonal hops when either orthogonal side is
        // occupied. This keeps junction topology stable on rasterized edges.
        if side_a.is_some_and(|i| occupancy[i] != 0) || side_b.is_some_and(|i| occupancy[i] != 0) {
            return None;
        }
    }

    Some(nb)
}

#[inline]
fn topology_degree(
    p: usize,
    occupancy: &[u8],
    width: usize,
    height: usize,
    connectivity: Connectivity,
    dirs: &[u8],
) -> u8 {
    match connectivity {
        Connectivity::C4 => {
            let mut d = 0_u8;
            for &dir in dirs {
                if connected_neighbor(p, dir, occupancy, width, height, connectivity).is_some() {
                    d = d.saturating_add(1);
                }
            }
            d
        }
        Connectivity::C8 => {
            let mut bits = [0_u8; 8];
            for &dir in dirs {
                if connected_neighbor(p, dir, occupancy, width, height, connectivity).is_some() {
                    bits[dir as usize] = 1;
                }
            }

            // Digital topology degree for 8-connectivity: number of circular
            // 0->1 neighbor transitions. This keeps staircase/corner chains as
            // degree-2 instead of over-classifying them as junctions.
            let mut transitions = 0_u8;
            let mut prev = bits[7];
            for &b in &bits {
                if prev == 0 && b != 0 {
                    transitions = transitions.saturating_add(1);
                }
                prev = b;
            }
            transitions
        }
    }
}

#[inline]
fn is_diagonal_dir(dir: u8) -> bool {
    DX[dir as usize] != 0 && DY[dir as usize] != 0
}

#[inline]
fn index_if_in_bounds(x: isize, y: isize, width: usize, height: usize) -> Option<usize> {
    if x < 0 || y < 0 {
        return None;
    }

    let (xu, yu) = (x as usize, y as usize);
    if xu >= width || yu >= height {
        return None;
    }

    Some(yu * width + xu)
}

#[cfg(test)]
mod tests {
    use vm_primitives::edge::{Edge2DConfig, Edge2DDetector, Edgel};
    use vm_primitives::{Image, Point2f, Vec2f};

    use crate::contour::{
        Connectivity, ContourBuildConfig, NodeKind, build_graph_from_detector_output,
        build_graph_from_edgels,
    };

    fn e(x: usize, y: usize) -> Edgel {
        Edgel {
            p: Point2f::new(x as f32, y as f32),
            n: Vec2f::new(1.0, 0.0),
            strength: 1.0,
            idx: (x, y),
        }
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

        let g = build_graph_from_detector_output(
            &img.as_view(),
            &mut detector,
            &edge_cfg,
            &contour_cfg,
        );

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
        let edgels = det.detect(&img.as_view(), &Edge2DConfig::default());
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
        let edgels = det.detect(&img.as_view(), &Edge2DConfig::default());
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
