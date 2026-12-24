use vm_primitives::edge::Edgel;
use vm_primitives::{Connectivity, Point2f, Vec2f};

use super::graph::{Node, NodeId, NodeKind};

const DX: [isize; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
const DY: [isize; 8] = [0, -1, -1, -1, 0, 1, 1, 1];
pub(super) const DIRS_C4: [u8; 4] = [0, 2, 4, 6];
pub(super) const DIRS_C8: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Read-only grid state shared by the chain-tracing helpers.
///
/// `trace_chain`, `find_next_neighbor`, `ensure_terminal_node` and
/// `end_pixel_from_points` all consult the same masks, edgel tables and
/// dimensions; bundling them keeps each signature down to the values that
/// actually vary per call.
pub(super) struct GridCtx<'a> {
    pub(super) active: &'a [u8],
    pub(super) edgel_at: &'a [i32],
    pub(super) edgels: &'a [Edgel],
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) connectivity: Connectivity,
    pub(super) record_strengths: bool,
}

/// Follow the pixels from `start` to the next node. `normals` is overwritten with one per point.
pub(super) fn trace_chain(
    start: usize,
    first: usize,
    start_dir: u8,
    grid: &GridCtx<'_>,
    node_at: &[i32],
    used_link: &mut [u8],
    normals: &mut Vec<Vec2f>,
) -> (Vec<Point2f>, Option<Vec<f32>>, Option<NodeId>, bool, f32) {
    let mut points = Vec::new();
    let mut strengths = grid.record_strengths.then(Vec::new);

    let start_edgel = grid.edgel_at[start] as usize;
    points.push(grid.edgels[start_edgel].p);
    normals.clear();
    normals.push(grid.edgels[start_edgel].n);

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
        normals.push(grid.edgels[cur_edgel].n);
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

pub(super) fn build_active_mask(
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

pub(super) fn ensure_terminal_node(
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

pub(super) fn end_pixel_from_points(points: &[Point2f], grid: &GridCtx<'_>) -> usize {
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

pub(super) fn kind_from_degree(d: u8) -> NodeKind {
    match d {
        0 => NodeKind::Isolated,
        1 => NodeKind::End,
        _ => NodeKind::Junction,
    }
}

pub(super) fn arc_length(points: &[Point2f], closed: bool) -> f32 {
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
pub(super) fn linear_idx(idx: (usize, usize), width: usize) -> usize {
    idx.1 * width + idx.0
}

#[inline]
pub(super) fn dirs_for(connectivity: Connectivity) -> &'static [u8] {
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
pub(super) fn is_link_used(used_link: &[u8], p: usize, dir: u8) -> bool {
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
pub(super) fn connected_neighbor(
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
pub(super) fn topology_degree(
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
