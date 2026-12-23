use vision_metrology::prelude::*;

pub fn trace_graph(image: &Image<u8>, edgels: &[Edgel]) -> ContourGraph {
    let cfg = ContourBuildConfig {
        min_component_size: 16,
        ..Default::default()
    };
    build_graph_from_edgels(image.width(), image.height(), edgels, &cfg)
}

pub fn trace_segments(graph: &ContourGraph) -> Vec<ContourPrimitive> {
    let cfg = ContourSegmentConfig {
        max_line_dev: 0.75,
        max_arc_dev: 0.75,
        min_segment_points: 8,
        ..Default::default()
    };
    graph
        .edges
        .iter()
        .flat_map(|edge| segment_contour_edge(edge, &cfg).expect("a valid config"))
        .collect()
}
