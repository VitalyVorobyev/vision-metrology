use vision_metrology::prelude::*;

pub fn trace_graph(image: &Image<u8>, edgels: &[Edgel]) -> ContourGraph {
    let cfg = ContourBuildConfig {
        min_component_size: 16,
        ..Default::default()
    };
    build_graph_from_edgels(image.width(), image.height(), edgels, &cfg)
}

/// The outlines of an image, joined across junctions and small gaps, as lines and arcs.
#[derive(Default)]
pub struct Pieces {
    pub fitted: Vec<ContourPrimitive>,
    /// The points of each stretch that no line and no arc describes.
    pub unexplained: Vec<Vec<Point2f>>,
}

pub fn trace_segments(graph: &ContourGraph) -> Pieces {
    let cfg = ContourSegmentConfig {
        max_line_dev: 0.75,
        max_arc_dev: 0.75,
        min_segment_points: 8,
        ..Default::default()
    };
    let chains = graph
        .chains(&ChainConfig::default())
        .expect("a valid config");
    let mut out = Pieces::default();
    for c in &chains {
        let found = segment_polyline(&c.points, c.closed, &cfg).expect("a valid config");
        out.fitted.extend(found.primitives);
        out.unexplained.extend(found.unexplained.iter().map(|u| {
            let (first, last) = u.range;
            // On a closed chain a stretch may pass the first point.
            let n = c.points.len();
            let count = (last + n - first) % n + 1;
            let points = c.points.iter().cycle().skip(first).take(count);
            points.copied().collect()
        }));
    }
    out
}
