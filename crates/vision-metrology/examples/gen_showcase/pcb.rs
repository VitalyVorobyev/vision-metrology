//! Inputs and operators shared by the gallery, offline regressions and Criterion.
use anyhow::Result;
use vision_metrology::prelude::*;

pub fn pad_model(image: &Image<u8>) -> Result<(Rect2f, ShapeModel)> {
    // Teach ONE top castellated pad (x=363..388, y=225..256).
    let roi = Rect2f {
        x: 363.0,
        y: 225.0,
        width: 25.0,
        height: 31.0,
    };
    Ok((roi, recipe::teach(image, roi)?))
}

#[path = "../inspection/recipe.rs"]
mod recipe;
pub use recipe::search as pad_search;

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
        .flat_map(|edge| segment_contour_edge(edge, &cfg))
        .collect()
}

pub fn pads() -> Vec<(Point2f, f32)> {
    recipe::targets(include_bytes!("../../../../tools/inspection/pads.json")).expect("pad labels")
}

#[derive(Debug, Default)]
pub struct PadReport {
    pub hits: usize,
    pub missed: Vec<Point2f>,
    pub extra: usize,
    pub worst_px: f32,
    pub worst_deg: f32,
}

pub fn evaluate(matches: &[ShapeMatch], targets: &[(Point2f, f32)]) -> PadReport {
    let owners = recipe::owners(matches, targets, 5.);
    let mut result = PadReport::default();
    for (target, &(p, _)) in targets.iter().enumerate() {
        if !owners.contains(&Some(target)) {
            result.missed.push(p);
        }
    }
    for (m, owner) in matches.iter().zip(owners) {
        let Some(target) = owner else {
            result.extra += 1;
            continue;
        };
        let (p, deg) = targets[target];
        result.hits += 1;
        result.worst_px = result.worst_px.max((m.position - p).norm());
        let err = (m.angle().to_degrees() - deg + 180.).rem_euclid(360.) - 180.;
        assert!(err.is_finite());
        result.worst_deg = result.worst_deg.max(err.abs());
    }
    result
}
