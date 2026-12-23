//! Edgel-driven region growing using a chamfer distance map.
//!
//! Pixels farther than `max_gap` from any contour edgel form the seeds of
//! flood-filled regions. Pixels within `max_gap` are treated as potential
//! boundaries and are not initially seeded. The result is a [`LabelMap`] whose
//! background is the edges and what is next to them.

use super::LabelMap;
use crate::contour::ContourGraph;
use vm_primitives::{Error, Image, chamfer_distance};

/// Configuration for edgel-based region growing.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionGrowConfig {
    /// Maximum chamfer distance (pixels) from any edgel for a pixel to be
    /// considered an interior (non-boundary) seed. Pixels closer than or equal
    /// to this distance are marked as edge-adjacent boundaries.
    /// Must be at least 0. Default: 2.0 px.
    pub max_gap: f32,
    /// Minimum region area in pixels. Regions with fewer pixels than this
    /// threshold become background after growing.
    /// Default: 50.
    pub min_area: u32,
}

impl Default for RegionGrowConfig {
    fn default() -> Self {
        Self {
            max_gap: 2.0,
            min_area: 50,
        }
    }
}

/// Grow regions from interior pixels using the contour graph as the boundary.
///
/// The algorithm:
/// 1. Rasterise `graph` edgels into a binary mask.
/// 2. Compute the chamfer distance map from those edgels.
/// 3. Pixels with `distance > max_gap` are potential region interiors.
/// 4. Flood-fill (BFS) those pixels, assigning a unique label to each
///    connected component in 4-connectivity.
/// 5. Drop components with fewer than `min_area` pixels, and number the rest from 1 in raster
///    order of their first pixel.
///
/// Returns a map of `graph.width` × `graph.height` pixels. Its background, 0, is the edges, the
/// pixels next to them and the regions that were too small.
///
/// # Errors
/// [`Error::InvalidConfig`] when `max_gap` is NaN or negative.
pub fn grow_regions(graph: &ContourGraph, cfg: &RegionGrowConfig) -> Result<LabelMap, Error> {
    if cfg.max_gap.is_nan() || cfg.max_gap < 0.0 {
        return Err(Error::InvalidConfig(
            "region growing max_gap must not be NaN or negative",
        ));
    }
    let w = graph.width;
    let h = graph.height;
    let n = w * h;

    if n == 0 {
        return Ok(LabelMap::new(Image::new_fill(w, h, 0)));
    }

    // --- Step 1: rasterise edgels into a binary mask ---
    let mut edgel_mask = vec![0u8; n];
    for edge in graph.iter_edges() {
        for pt in &edge.points {
            let x = pt.x.round() as isize;
            let y = pt.y.round() as isize;
            if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                edgel_mask[y as usize * w + x as usize] = 255;
            }
        }
    }
    // Also rasterise node positions.
    for node in &graph.nodes {
        let x = node.idx.0;
        let y = node.idx.1;
        if x < w && y < h {
            edgel_mask[y * w + x] = 255;
        }
    }

    // --- Step 2: chamfer distance map ---
    let mask_img = Image::from_vec(w, h, edgel_mask).expect("valid dims");
    let dist = chamfer_distance(mask_img.as_view());
    let dist_data = dist.data();

    // --- Step 3: mark interior pixels ---
    const UNVISITED: u32 = u32::MAX;
    const BOUNDARY: u32 = 0;
    let mut labels = vec![BOUNDARY; n];
    for i in 0..n {
        if dist_data[i] > cfg.max_gap {
            labels[i] = UNVISITED;
        }
    }

    // --- Step 4: BFS flood fill ---
    let mut queue = Vec::new(); // reused scratch
    // By label; the entry of the background stays 0.
    let mut region_sizes: Vec<u32> = vec![0];

    for start in 0..n {
        if labels[start] != UNVISITED {
            continue;
        }
        // New region.
        let lbl = region_sizes.len() as u32;
        region_sizes.push(0);

        labels[start] = lbl;
        region_sizes[lbl as usize] += 1;
        queue.clear();
        queue.push(start);

        let mut qi = 0;
        while qi < queue.len() {
            let idx = queue[qi];
            qi += 1;

            let x = (idx % w) as isize;
            let y = (idx / w) as isize;

            // 4-connected neighbours.
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let nidx = ny as usize * w + nx as usize;
                if labels[nidx] == UNVISITED {
                    labels[nidx] = lbl;
                    region_sizes[lbl as usize] += 1;
                    queue.push(nidx);
                }
            }
        }
    }

    // --- Step 5: discard small regions and close the gaps in the numbering ---
    let mut kept = 0;
    let mut renumbered = vec![BOUNDARY; region_sizes.len()];
    for (new, &size) in renumbered.iter_mut().zip(&region_sizes).skip(1) {
        if size >= cfg.min_area {
            kept += 1;
            *new = kept;
        }
    }
    for v in &mut labels {
        *v = renumbered[*v as usize];
    }

    Ok(LabelMap::new(
        Image::from_vec(w, h, labels).expect("dimensions unchanged"),
    ))
}

#[cfg(test)]
mod tests {
    use crate::contour::{ContourBuildConfig, build_graph_from_edgels};
    use vm_primitives::edge::Edgel;
    use vm_primitives::{Connectivity, Error, Point2f, Vec2f};

    use super::{RegionGrowConfig, grow_regions};

    fn make_edgel(x: usize, y: usize) -> Edgel {
        Edgel::new(
            Point2f::new(x as f32, y as f32),
            Vec2f::new(1.0, 0.0),
            1.0,
            (x, y),
        )
    }

    #[test]
    fn vertical_edge_creates_two_regions() {
        // 21×11 image with a vertical line of edgels at x=10.
        // Interior pixels at x=0..5 and x=15..20 are far from the edge.
        let w = 21usize;
        let h = 11usize;
        let edgels: Vec<Edgel> = (0..h).map(|y| make_edgel(10, y)).collect();
        let cfg_build = ContourBuildConfig {
            connectivity: Connectivity::C4,
            min_component_size: 2,
            record_geometry: false,
            record_strengths: false,
            ..Default::default()
        };
        let graph = build_graph_from_edgels(w, h, &edgels, &cfg_build);

        let cfg = RegionGrowConfig {
            max_gap: 2.0,
            min_area: 1,
        };
        let result = grow_regions(&graph, &cfg).unwrap();

        // The vertical edge separates the two sides.
        let row = result.labels().as_view().row(5);
        assert_eq!((row[2], row[10], row[18]), (1, 0, 2));
        assert_eq!(result.count(), 2);
    }

    #[test]
    fn no_edgels_entire_image_is_one_region() {
        // Empty graph: chamfer distance = INF everywhere, so all pixels are interior.
        let w = 10usize;
        let h = 10usize;
        let graph = build_graph_from_edgels(w, h, &[], &ContourBuildConfig::default());
        let cfg = RegionGrowConfig {
            max_gap: 2.0,
            min_area: 1,
        };
        let result = grow_regions(&graph, &cfg).unwrap();
        assert!(
            result.labels().data().iter().all(|&v| v == 1),
            "no edgels: all pixels in one region"
        );
    }

    #[test]
    fn empty_image_no_panic() {
        let graph = build_graph_from_edgels(0, 0, &[], &ContourBuildConfig::default());
        let result = grow_regions(&graph, &RegionGrowConfig::default()).unwrap();
        assert_eq!((result.width(), result.height(), result.count()), (0, 0, 0));
    }

    #[test]
    fn numbers_have_no_gaps_after_small_regions_go() {
        // Edges at columns 6 and 10 leave three regions; the middle one is a single column.
        let edgels: Vec<Edgel> = (0..9)
            .flat_map(|y| [make_edgel(6, y), make_edgel(10, y)])
            .collect();
        let graph = build_graph_from_edgels(20, 9, &edgels, &ContourBuildConfig::default());
        let labels = |min_area| {
            let cfg = RegionGrowConfig {
                max_gap: 1.0,
                min_area,
            };
            let map = grow_regions(&graph, &cfg).unwrap();
            let row = map.labels().as_view().row(4).to_vec();
            (map.count(), row[2], row[8], row[15])
        };
        assert_eq!(labels(1), (3, 1, 2, 3));
        assert_eq!(labels(20), (2, 1, 0, 2));
        assert_eq!(labels(10_000), (0, 0, 0, 0));
    }

    #[test]
    fn a_gap_without_a_meaning_is_an_error() {
        let graph = build_graph_from_edgels(9, 9, &[], &ContourBuildConfig::default());
        for max_gap in [f32::NAN, -1.0, f32::NEG_INFINITY] {
            let cfg = RegionGrowConfig {
                max_gap,
                ..RegionGrowConfig::default()
            };
            let got = grow_regions(&graph, &cfg);
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{max_gap}");
        }
    }
}
