//! Shared shape recipe and deterministic one-to-one assignment for inspection photos.
use anyhow::{Context, Result};
use vision_metrology::prelude::*;

pub fn teach(image: &Image<u8>, roi: Rect2f) -> Result<ShapeModel> {
    let model_cfg = ShapeModelConfig {
        polarity: Polarity::Match,
        tuning: ShapeModelTuning {
            max_levels: std::num::NonZeroUsize::new(3),
            ..Default::default()
        },
        ..Default::default()
    };
    let model = ShapeModelBuilder::new()
        .build(image, roi, &model_cfg)
        .context("teaching inspection model")?;

    Ok(model)
}

pub fn search() -> ShapeSearchConfig {
    ShapeSearchConfig {
        min_score: Some(0.65),
        max_matches: None,
        max_overlap: 0.25,
        min_contrast: Contrast::Raw(18.0),
        refinement: Refinement::LeastSquares,
        ..Default::default()
    }
}

pub fn targets(bytes: &[u8]) -> Result<Vec<(Point2f, f32)>> {
    Ok(serde_json::from_slice::<Vec<[f32; 3]>>(bytes)?
        .into_iter()
        .map(|[x, y, angle]| (Point2f::new(x, y), angle))
        .collect())
}

// Maximum-cardinality assignment for small labelled scenes. If a candidate
// is taken, try to move its owner before declaring a miss. Never reuse a hit.
fn assign(
    target: usize,
    neighbours: &[Vec<usize>],
    owners: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for &i in &neighbours[target] {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        if owners[i].is_none_or(|old| assign(old, neighbours, owners, seen)) {
            owners[i] = Some(target);
            return true;
        }
    }
    false
}

/// One target index or None per detection, in detector order.
pub fn owners(
    matches: &[ShapeMatch],
    targets: &[(Point2f, f32)],
    radius: f32,
) -> Vec<Option<usize>> {
    // Prefer nearer detections, breaking distance ties in detector order.
    let neighbours: Vec<Vec<usize>> = targets
        .iter()
        .map(|&(p, _)| {
            let distance = |i: usize| (matches[i].position - p).norm();
            let mut candidates: Vec<_> = (0..matches.len())
                .filter(|&i| distance(i) <= radius)
                .collect();
            candidates.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
            candidates
        })
        .collect();
    let mut owners = vec![None; matches.len()];
    let mut seen = vec![false; matches.len()];
    for target in 0..targets.len() {
        seen.fill(false);
        assign(target, &neighbours, &mut owners, &mut seen);
    }
    owners
}
