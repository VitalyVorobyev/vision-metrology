use vm_primitives::{Point2f, Vec2f};

use super::chain::EdgeEnd;

/// Index of a node in [`ContourGraph::nodes`].
pub type NodeId = usize;
/// Index of an edge in [`ContourGraph::edges`].
pub type EdgeId = usize;

/// Topological role of a contour graph node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NodeKind {
    /// Degree-1 node: free endpoint of an open contour chain.
    End,
    /// Degree ≥ 3 node: branching point where multiple chains meet (T/Y/X junction).
    Junction,
    /// Degree-0 node: isolated pixel not connected to any chain.
    Isolated,
    /// Anchor node for a loop component (closed curve with no end-points).
    LoopAnchor,
}

/// A topological node (endpoint or junction) in a [`ContourGraph`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Node {
    /// Unique identifier; equals the index of this node in [`ContourGraph::nodes`].
    pub id: NodeId,
    /// Topological role.
    pub kind: NodeKind,
    /// Subpixel position (from the originating edgel).
    pub p: Point2f,
    /// Integer pixel grid cell containing this node.
    pub(crate) idx: (usize, usize),
    /// Indices of all arcs incident to this node in [`ContourGraph::edges`].
    pub incident_edges: Vec<EdgeId>,
}

/// A polyline arc connecting two [`Node`]s in a [`ContourGraph`].
///
/// Geometry fields (`tangents`, `curvatures`, `arc_params`) are populated
/// when [`ContourBuildConfig::record_geometry`] is `true` at build time, and
/// are `None` otherwise.
///
/// [`ContourBuildConfig::record_geometry`]: crate::contour::ContourBuildConfig::record_geometry
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GraphEdge {
    /// Unique identifier; equals the index of this edge in [`ContourGraph::edges`].
    pub id: EdgeId,
    /// [`NodeId`] of the first endpoint.
    pub a: NodeId,
    /// [`NodeId`] of the second endpoint (equals `a` for loop edges).
    pub b: NodeId,
    /// Ordered subpixel points along the arc from `a` to `b`.
    pub points: Vec<Point2f>,
    /// Edgel gradient magnitudes at each point, if recorded.
    pub strengths: Option<Vec<f32>>,
    /// Euclidean arc length of the polyline in pixels.
    pub length: f32,
    /// Mean edgel strength along the arc.
    pub score: f32,
    /// `true` when this edge forms a closed loop (its two endpoints are the same node).
    pub is_loop: bool,
    /// Unit tangent direction at each point, when geometry was recorded.
    /// `tangents[i]` is the symmetric finite-difference tangent at `points[i]`.
    pub tangents: Option<Vec<Vec2f>>,
    /// Signed curvature at each point, in radians per pixel: the turn of the unit tangent
    /// `t` per unit of arc length, κ = t × dt/ds with `a × b = a.x·b.y − a.y·b.x`.
    ///
    /// Positive where the arc turns from +x towards +y, which is clockwise on screen because
    /// y points down. The centre of curvature is then on the side of `(−t.y, t.x)`.
    /// Reversing the arc flips the sign. The first and last points use one-sided differences.
    pub curvatures: Option<Vec<f32>>,
    /// Cumulative arc-length parameter in `[0, 1]` at each point.
    /// `arc_params[0] == 0.0`, `arc_params[last] == 1.0`.
    pub arc_params: Option<Vec<f32>>,
    /// Where the edge is going at `a` and at `b`. `None` on a loop and on a very short edge.
    pub(crate) ends: [Option<EdgeEnd>; 2],
}

impl GraphEdge {
    /// Compute and store tangents, curvatures, and arc-length parameters.
    ///
    /// Safe to call multiple times; re-computes on every call.
    /// Clears all three if `points.len() < 2`.
    pub(crate) fn compute_geometry(&mut self) {
        let n = self.points.len();
        if n < 2 {
            self.tangents = None;
            self.curvatures = None;
            self.arc_params = None;
            return;
        }

        // --- cumulative arc lengths ---
        let mut cum = vec![0.0_f32; n];
        for i in 1..n {
            let dx = self.points[i].x - self.points[i - 1].x;
            let dy = self.points[i].y - self.points[i - 1].y;
            cum[i] = cum[i - 1] + (dx * dx + dy * dy).sqrt();
        }
        let total = cum[n - 1];
        let arc_params: Vec<f32> = if total > 0.0 {
            cum.iter().map(|&s| s / total).collect()
        } else {
            vec![0.0; n]
        };

        // --- tangents via symmetric finite differences ---
        let mut tangents = Vec::with_capacity(n);
        for i in 0..n {
            let prev = if i == 0 { 0 } else { i - 1 };
            let next = if i + 1 < n { i + 1 } else { n - 1 };
            let dx = self.points[next].x - self.points[prev].x;
            let dy = self.points[next].y - self.points[prev].y;
            let len = (dx * dx + dy * dy).sqrt();
            tangents.push(if len > 0.0 {
                Vec2f::new(dx / len, dy / len)
            } else {
                Vec2f::new(0.0, 0.0)
            });
        }

        // --- signed curvature: κ = (t × dt/ds) where × is the 2-D cross product ---
        // The tangent at i is the direction of the chord between its neighbours, which is
        // the arc's own halfway along that chord. The turn from tangent[i-1] to
        // tangent[i+1] is over the distance between those two stations: at the end of an
        // open arc it is half a step, not a whole one.
        let station = |i: usize| 0.5 * (cum[i.saturating_sub(1)] + cum[(i + 1).min(n - 1)]);
        let curvatures: Vec<f32> = (0..n)
            .map(|i| {
                let prev = if i == 0 { 0 } else { i - 1 };
                let next = if i + 1 < n { i + 1 } else { n - 1 };
                if prev == next {
                    return 0.0;
                }
                let t0 = tangents[prev];
                let t1 = tangents[next];
                // 2-D cross product t0 × t1 = t0.x*t1.y - t0.y*t1.x
                let cross = t0.x * t1.y - t0.y * t1.x;
                // `ds` must be a distance in pixels. Using `arc_params` here
                // instead would divide by a fraction of the total length, which
                // makes the result depend on how long the contour happens to be
                // -- the same circle sampled as a longer arc would report a
                // different curvature, and the documented radians/pixel unit
                // would not hold.
                let ds = station(next) - station(prev);
                if ds > 0.0 { cross / ds } else { 0.0 }
            })
            .collect();

        self.tangents = Some(tangents);
        self.curvatures = Some(curvatures);
        self.arc_params = Some(arc_params);
    }
}

/// Topological graph of contour chains extracted from 2-D edgels.
///
/// Nodes represent endpoints and junctions; edges are polyline arcs
/// connecting them. Build via [`build_graph_from_edgels`].
///
/// [`build_graph_from_edgels`]: crate::contour::build_graph_from_edgels
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ContourGraph {
    /// Width of the source image (used as grid map extent).
    pub width: usize,
    /// Height of the source image.
    pub height: usize,
    /// All nodes (endpoints, junctions, isolated points, loop anchors).
    pub nodes: Vec<Node>,
    /// All arc edges.
    pub edges: Vec<GraphEdge>,
}

impl ContourGraph {
    /// Number of junction nodes (degree ≥ 3).
    pub fn num_junctions(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Junction)
            .count()
    }

    /// Number of end nodes (degree 1).
    pub fn num_ends(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.kind == NodeKind::End)
            .count()
    }

    /// Iterate over all junction nodes.
    pub fn iter_junctions(&self) -> impl Iterator<Item = &Node> {
        self.nodes.iter().filter(|n| n.kind == NodeKind::Junction)
    }

    /// Iterate over all arc edges.
    pub fn iter_edges(&self) -> impl Iterator<Item = &GraphEdge> {
        self.edges.iter()
    }

    /// Return the polyline points for the arc with the given `id`.
    ///
    /// # Panics
    /// Panics if `id >= self.edges.len()`.
    pub fn edge_polyline(&self, id: EdgeId) -> &[Point2f] {
        &self.edges[id].points
    }

    /// Iterate edges sorted by arc length, longest first.
    pub fn iter_edges_by_length(&self) -> impl Iterator<Item = &GraphEdge> {
        let mut indices: Vec<usize> = (0..self.edges.len()).collect();
        indices.sort_unstable_by(|&a, &b| {
            self.edges[b]
                .length
                .partial_cmp(&self.edges[a].length)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        // Return owned iterator over cloned indices.
        // SAFETY: indices are all valid edge ids.
        indices.into_iter().map(|i| &self.edges[i])
    }

    /// Return edges whose arc length is ≥ `min_length` pixels.
    pub fn filter_edges_min_length(&self, min_length: f32) -> impl Iterator<Item = &GraphEdge> {
        self.edges.iter().filter(move |e| e.length >= min_length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(id: EdgeId, points: Vec<Point2f>) -> GraphEdge {
        GraphEdge {
            id,
            a: 0,
            b: 1,
            length: points.windows(2).map(|w| (w[1] - w[0]).norm()).sum(),
            points,
            strengths: None,
            score: 0.0,
            is_loop: false,
            tangents: None,
            curvatures: None,
            arc_params: None,
            ends: [None; 2],
        }
    }

    fn line(id: EdgeId, n: usize) -> GraphEdge {
        edge(id, (0..n).map(|i| Point2f::new(i as f32, 0.0)).collect())
    }

    #[test]
    fn nodes_are_selected_by_kind_and_edges_by_length() {
        use NodeKind::{End, Isolated, Junction, LoopAnchor};
        let kinds = [End, Junction, Junction, Isolated, LoopAnchor, End, End];
        let node = |(id, kind)| Node {
            id,
            kind,
            p: Point2f::new(id as f32, 0.0),
            idx: (id, 0),
            incident_edges: Vec::new(),
        };
        let g = ContourGraph {
            width: 64,
            height: 64,
            nodes: kinds.into_iter().enumerate().map(node).collect(),
            // Lengths 2, 8 and 4.
            edges: vec![line(0, 3), line(1, 9), line(2, 5)],
        };
        assert_eq!((g.num_junctions(), g.num_ends()), (2, 3));
        let junctions: Vec<NodeId> = g.iter_junctions().map(|n| n.id).collect();
        assert_eq!(junctions, [1, 2]);
        let longest_first: Vec<EdgeId> = g.iter_edges_by_length().map(|e| e.id).collect();
        assert_eq!(longest_first, [1, 2, 0]);
        // The threshold itself is kept.
        for (min, kept) in [(0.0, &[0, 1, 2][..]), (4.0, &[1, 2]), (100.0, &[])] {
            let ids: Vec<EdgeId> = g.filter_edges_min_length(min).map(|e| e.id).collect();
            assert_eq!(ids, kept, "{min}");
        }
        assert_eq!(g.edge_polyline(2), g.edges[2].points);
        assert!(std::panic::catch_unwind(|| g.edge_polyline(3).len()).is_err());
    }

    #[test]
    fn geometry_of_a_straight_line() {
        let mut e = line(0, 6);
        e.compute_geometry();
        let tangents = e.tangents.expect("computed");
        assert_eq!(tangents.len(), 6);
        assert!(tangents.iter().all(|t| (t - Vec2f::x()).norm() < 1e-5));
        assert!(
            e.curvatures
                .expect("computed")
                .iter()
                .all(|k| k.abs() < 1e-4)
        );
        // From 0 to 1, in step with the length.
        for (i, s) in e.arc_params.expect("computed").iter().enumerate() {
            assert!((s - 0.2 * i as f32).abs() < 1e-5, "{i}: {s}");
        }
    }

    /// The curvature is that of the shape at every point, the ends with their one-sided tangents
    /// included: however much of the circle there is, and however evenly it is sampled. It is
    /// positive from +x towards +y, clockwise on screen.
    #[test]
    fn a_circle_has_the_curvature_of_its_radius() {
        let r = 20.0;
        let circle = |points: usize, uneven: f32, turn: f32| {
            let on = |i: usize| {
                let at = i as f32 + uneven * [0.0, 0.3, -0.2, 0.1, -0.3][i % 5];
                let (sin, cos) = (turn * at / 64.0 * core::f32::consts::TAU).sin_cos();
                Point2f::new(r * cos, r * sin)
            };
            let mut e = edge(0, (0..points).map(on).collect());
            e.compute_geometry();
            e
        };
        for (points, uneven, turn) in [
            (64, 0.0, 1.0),
            (64, 0.0, -1.0),
            (32, 0.0, 1.0),
            (64, 1.0, 1.0),
        ] {
            let e = circle(points, uneven, turn);
            for (i, k) in e.curvatures.iter().flatten().enumerate() {
                // The sine in place of the angle takes 3e-4.
                let off = (k - turn / r).abs();
                assert!(off < 1e-3, "{points}, {uneven}, {turn}: {k} at {i}");
            }
            let tangents = e.tangents.expect("computed");
            assert!(tangents.iter().all(|t| (t.norm() - 1.0).abs() < 1e-4));
        }
    }
}
