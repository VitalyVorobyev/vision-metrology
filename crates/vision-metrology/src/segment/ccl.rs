//! Connected-component labeling (CCL) using two-pass union-find.
//!
//! Implements Rosenfeld-Pfaltz two-pass algorithm with union-find (path compression
//! + union-by-rank) for O(N α(N)) total complexity.
//!
//! Label 0 is always background. Labels 1..=count are foreground components.

use vm_primitives::{AsImageView, Connectivity, Image, Point2f, Rect2f};

use super::LabelMap;

// ---------------------------------------------------------------------------
// Union-Find
// ---------------------------------------------------------------------------

struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        let parent = (0..n as u32).collect();
        let rank = vec![0u8; n];
        Self { parent, rank }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        // Path compression (iterative).
        while self.parent[x as usize] != x {
            // Path halving: point each node to its grandparent.
            let gp = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        // Union by rank.
        match self.rank[ra as usize].cmp(&self.rank[rb as usize]) {
            std::cmp::Ordering::Less => self.parent[ra as usize] = rb,
            std::cmp::Ordering::Greater => self.parent[rb as usize] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb as usize] = ra;
                self.rank[ra as usize] += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Two-pass CCL
// ---------------------------------------------------------------------------

/// Label connected foreground components in a binary `u8` image.
///
/// Foreground pixels satisfy `pixel > 0`. Each gets the label of its component, from 1 to
/// [`LabelMap::count`] in raster order of the first pixel; background pixels get 0.
///
/// `connectivity` controls which neighbors are considered connected:
/// - [`Connectivity::C4`]: only axis-aligned (N, S, E, W).
/// - [`Connectivity::C8`]: includes diagonals.
///
/// The algorithm is the classic two-pass Rosenfeld-Pfaltz method with
/// union-find (path compression + union-by-rank) for near-linear performance.
///
/// # Example
/// ```
/// use vision_metrology::{Connectivity, Image};
/// use vision_metrology::segment::label_connected_components;
///
/// // 5×5 image: single 3×3 white rectangle in the center.
/// let mut data = vec![0u8; 5 * 5];
/// for dy in 0..3 { for dx in 0..3 { data[(1 + dy) * 5 + (1 + dx)] = 255; } }
/// let img = Image::from_vec(5, 5, data).unwrap();
/// let ccl = label_connected_components(&img.as_view(), Connectivity::C4);
/// assert_eq!(ccl.count(), 1, "single rectangle → one component");
/// ```
pub fn label_connected_components(
    binary: impl AsImageView<Pixel = u8>,
    connectivity: Connectivity,
) -> LabelMap {
    let binary = binary.as_view();
    let w = binary.width();
    let h = binary.height();
    let n = w * h;

    if n == 0 {
        return LabelMap::new(Image::new_fill(w, h, 0));
    }

    // Provisional label map (0 = background, label = provisional root).
    let mut prov = vec![0u32; n];
    // Union-find with at most n/2 + 1 labels possible.
    let max_labels = n / 2 + 2;
    let mut uf = UnionFind::new(max_labels);
    let mut next_label = 1u32;

    // --- Pass 1: assign provisional labels and record equivalences ---
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if *binary.get(x, y).expect("in-bounds") == 0 {
                continue;
            }

            // Collect neighbor labels already assigned (above / left in raster order).
            let mut neighbors = [0u32; 4];
            let mut nn = 0usize;

            // West (C4 + C8)
            if x > 0 && prov[idx - 1] != 0 {
                neighbors[nn] = prov[idx - 1];
                nn += 1;
            }
            // North (C4 + C8)
            if y > 0 && prov[idx - w] != 0 {
                neighbors[nn] = prov[idx - w];
                nn += 1;
            }
            if connectivity == Connectivity::C8 {
                // NW
                if x > 0 && y > 0 && prov[idx - w - 1] != 0 {
                    neighbors[nn] = prov[idx - w - 1];
                    nn += 1;
                }
                // NE
                if x + 1 < w && y > 0 && prov[idx - w + 1] != 0 {
                    neighbors[nn] = prov[idx - w + 1];
                    nn += 1;
                }
            }

            if nn == 0 {
                // New label.
                debug_assert!(next_label < max_labels as u32);
                prov[idx] = next_label;
                next_label += 1;
            } else {
                // Minimum root among neighbors.
                let mut root = uf.find(neighbors[0]);
                for &nb in &neighbors[1..nn] {
                    let r = uf.find(nb);
                    if r != root {
                        uf.union(root, r);
                        root = uf.find(root);
                    }
                }
                prov[idx] = root;
            }
        }
    }

    // --- Relabeling: compress roots to 1..=count ---
    let mut relabel = vec![0u32; max_labels];
    let mut count = 0u32;

    for label in prov.iter_mut().take(n) {
        if *label == 0 {
            continue;
        }
        let root = uf.find(*label);
        if relabel[root as usize] == 0 {
            count += 1;
            relabel[root as usize] = count;
        }
        *label = relabel[root as usize];
    }

    LabelMap::new(Image::from_vec(w, h, prov).expect("dimensions unchanged"))
}

// ---------------------------------------------------------------------------
// Component statistics
// ---------------------------------------------------------------------------

/// The size and place of one region of a [`LabelMap`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ComponentStats {
    /// The region's label in the [`LabelMap`], from 1.
    pub label: u32,
    /// Number of foreground pixels in this component.
    pub pixel_count: u32,
    /// The smallest box of whole pixels that holds the component, ready to use as a region of
    /// interest: `x` and `y` are its first column and row, `width` and `height` count its
    /// columns and rows.
    ///
    /// In pixel-centre coordinates those pixels cover `x − 0.5` to `x + width − 0.5`, so the
    /// middle of the box is half a pixel up and left of [`Rect2f::center`].
    /// [`MinAreaRect`](super::MinAreaRect) has the same extent for an upright rectangle, but
    /// is placed in pixel-centre coordinates.
    pub bbox: Rect2f,
    /// Centroid of the component (average pixel-center position).
    pub centroid: Point2f,
}

/// The size, bounding box and centroid of every region of a label map.
///
/// Regions with fewer than `min_area` pixels are left out, and so are labels that no pixel
/// has. The result is sorted by label.
///
/// The centroid is in pixel-centre coordinates: pixel `(x, y)` is at
/// `(x as f32, y as f32)`. [`ComponentStats::bbox`] is a box of whole pixels.
pub fn component_stats(labels: &LabelMap, min_area: u32) -> Vec<ComponentStats> {
    let w = labels.width();
    let h = labels.height();
    let n = labels.count() as usize;
    if n == 0 {
        return Vec::new();
    }

    // Accumulators per label (index 0 unused; labels are 1-based).
    let mut counts = vec![0u32; n + 1];
    let mut sum_x = vec![0.0f64; n + 1];
    let mut sum_y = vec![0.0f64; n + 1];
    let mut min_x = vec![u32::MAX; n + 1];
    let mut min_y = vec![u32::MAX; n + 1];
    let mut max_x = vec![0u32; n + 1];
    let mut max_y = vec![0u32; n + 1];

    let data = labels.labels().data();
    for y in 0..h {
        for x in 0..w {
            let lbl = data[y * w + x];
            if lbl == 0 {
                continue;
            }
            let lbl = lbl as usize;
            counts[lbl] += 1;
            sum_x[lbl] += x as f64;
            sum_y[lbl] += y as f64;
            if (x as u32) < min_x[lbl] {
                min_x[lbl] = x as u32;
            }
            if (x as u32) > max_x[lbl] {
                max_x[lbl] = x as u32;
            }
            if (y as u32) < min_y[lbl] {
                min_y[lbl] = y as u32;
            }
            if (y as u32) > max_y[lbl] {
                max_y[lbl] = y as u32;
            }
        }
    }

    let mut result = Vec::new();
    for lbl in 1..=n {
        let cnt = counts[lbl];
        if cnt == 0 || cnt < min_area {
            continue;
        }
        let centroid = Point2f::new(
            (sum_x[lbl] / cnt as f64) as f32,
            (sum_y[lbl] / cnt as f64) as f32,
        );
        let bbox = pixel_box([min_x[lbl], max_x[lbl]], [min_y[lbl], max_y[lbl]]);
        result.push(ComponentStats {
            label: lbl as u32,
            pixel_count: cnt,
            bbox,
            centroid,
        });
    }

    result
}

/// The box of whole pixels from the first to the last column and row, both included.
pub(super) fn pixel_box(columns: [u32; 2], rows: [u32; 2]) -> Rect2f {
    Rect2f {
        x: columns[0] as f32,
        y: rows[0] as f32,
        width: (columns[1] - columns[0] + 1) as f32,
        height: (rows[1] - rows[0] + 1) as f32,
    }
}

#[cfg(test)]
mod tests {
    use vm_primitives::{Connectivity, Image};

    use super::{component_stats, label_connected_components};
    use crate::segment::LabelMap;

    fn rect_image(w: usize, h: usize, rx: usize, ry: usize, rw: usize, rh: usize) -> Image<u8> {
        let mut data = vec![0u8; w * h];
        for dy in 0..rh {
            for dx in 0..rw {
                data[(ry + dy) * w + (rx + dx)] = 255;
            }
        }
        Image::from_vec(w, h, data).unwrap()
    }

    #[test]
    fn single_rectangle_one_component() {
        // 10×10 image with a 4×4 white rectangle at (3, 3).
        // Expected: exactly 1 foreground component.
        let img = rect_image(10, 10, 3, 3, 4, 4);
        let ccl = label_connected_components(img.as_view(), Connectivity::C4);
        assert_eq!(ccl.count(), 1, "single rectangle → 1 component");
        let positives = ccl.labels().data().iter().filter(|&&v| v == 1).count();
        assert_eq!(positives, 16, "4×4 rectangle has 16 foreground pixels");
    }

    #[test]
    fn two_separated_squares_two_components() {
        // 12×6 image: two 2×2 white squares far apart.
        // Square A at (1, 1), Square B at (9, 1).
        let mut data = vec![0u8; 12 * 6];
        for dy in 0..2 {
            for dx in 0..2 {
                data[(1 + dy) * 12 + (1 + dx)] = 255; // A
                data[(1 + dy) * 12 + (9 + dx)] = 255; // B
            }
        }
        let img = Image::from_vec(12, 6, data).unwrap();
        let ccl = label_connected_components(img.as_view(), Connectivity::C4);
        assert_eq!(ccl.count(), 2, "two separated squares → 2 components");
    }

    #[test]
    fn diagonal_touch_c4_vs_c8() {
        // Two pixels touching diagonally: (0,0) and (1,1).
        // Under C4: no shared axis-aligned neighbor → 2 components.
        // Under C8: diagonal is a connection → 1 component.
        let mut data = vec![0u8; 3 * 3];
        data[0] = 255; // (0,0)
        data[4] = 255; // (1,1)
        let img = Image::from_vec(3, 3, data).unwrap();

        let ccl_c4 = label_connected_components(img.as_view(), Connectivity::C4);
        let ccl_c8 = label_connected_components(img.as_view(), Connectivity::C8);

        assert_eq!(
            ccl_c4.count(),
            2,
            "C4: diagonal touch → 2 separate components"
        );
        assert_eq!(
            ccl_c8.count(),
            1,
            "C8: diagonal touch → 1 connected component"
        );
    }

    #[test]
    fn all_background_zero_components() {
        // All-zero image: no foreground → no components.
        let img = Image::from_vec(5, 5, vec![0u8; 25]).unwrap();
        let ccl = label_connected_components(img.as_view(), Connectivity::C4);
        assert_eq!(ccl.count(), 0);
    }

    #[test]
    fn empty_image_no_panic() {
        let img = Image::from_vec(0, 0, vec![]).unwrap();
        let ccl = label_connected_components(img.as_view(), Connectivity::C4);
        assert_eq!(ccl.count(), 0);
    }

    // ---------------------------------------------------------------------------
    // ComponentStats tests
    // ---------------------------------------------------------------------------

    #[test]
    fn component_stats_rectangle_correct() {
        // 10×8 image: 4×4 rectangle at (2, 2).
        // Expected: pixel_count = 16, centroid ≈ (3.5, 3.5), bbox width = height = 4.
        let img = rect_image(10, 8, 2, 2, 4, 4);
        let ccl = label_connected_components(img.as_view(), Connectivity::C4);
        assert_eq!(ccl.count(), 1);

        let stats = component_stats(&ccl, 1);
        assert_eq!(stats.len(), 1);
        let s = &stats[0];
        assert_eq!(s.pixel_count, 16);
        // Centroid of pixels at x=2,3,4,5 and y=2,3,4,5 is (3.5, 3.5).
        assert!(
            (s.centroid.x - 3.5).abs() < 1e-4,
            "centroid.x expected 3.5, got {}",
            s.centroid.x
        );
        assert!(
            (s.centroid.y - 3.5).abs() < 1e-4,
            "centroid.y expected 3.5, got {}",
            s.centroid.y
        );
        // bbox: columns and rows 2 to 5, so 4 of each.
        assert!((s.bbox.x - 2.0).abs() < 1e-4);
        assert!((s.bbox.y - 2.0).abs() < 1e-4);
        assert!((s.bbox.width - 4.0).abs() < 1e-4);
        assert!((s.bbox.height - 4.0).abs() < 1e-4);
    }

    #[test]
    fn component_stats_min_area_filter() {
        // Two components: a 4×4 block (16 px) and a single pixel.
        // min_area = 10 → only the block survives.
        let mut data = vec![0u8; 12 * 6];
        // 4×4 block at (1, 1)
        for dy in 0..4 {
            for dx in 0..4 {
                data[(1 + dy) * 12 + (1 + dx)] = 255;
            }
        }
        // Single pixel at (10, 1)
        data[12 + 10] = 255;
        let img = Image::from_vec(12, 6, data).unwrap();
        let ccl = label_connected_components(img.as_view(), Connectivity::C4);
        assert_eq!(ccl.count(), 2);

        let stats_all = component_stats(&ccl, 1);
        let stats_filtered = component_stats(&ccl, 10);
        assert_eq!(stats_all.len(), 2);
        assert_eq!(
            stats_filtered.len(),
            1,
            "only the 16-px block passes min_area=10"
        );
        assert_eq!(stats_filtered[0].pixel_count, 16);
    }

    #[test]
    fn a_box_selects_the_pixels_of_its_component() {
        // One pixel wide, one pixel, at the border, and far from the origin.
        for (rx, ry, rw, rh) in [(3, 2, 1, 7), (0, 0, 1, 1), (57, 38, 3, 2), (40, 5, 12, 4)] {
            let img = rect_image(60, 40, rx, ry, rw, rh);
            let map = label_connected_components(&img, Connectivity::C8);
            let b = component_stats(&map, 1)[0].bbox;
            let [x, y, w, h] = [b.x, b.y, b.width, b.height].map(|v| v as usize);
            let view = img.as_view();
            let part = view.subview(x, y, w, h).unwrap();
            assert!((0..h).all(|y| part.row(y).iter().all(|&v| v > 0)));
            assert_eq!(w * h, rw * rh, "the box holds nothing else");
        }
    }

    #[test]
    fn component_stats_of_own_labels() {
        let data: Vec<u32> = vec![0, 1, 1, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let map = LabelMap::new(Image::from_vec(4, 4, data).unwrap());
        let stats = component_stats(&map, 1);
        assert_eq!(stats.len(), 2);
        // Label 1 occupies (1,0) and (2,0).
        let s1 = stats.iter().find(|s| s.label == 1).unwrap();
        assert_eq!(s1.pixel_count, 2);
        assert!((s1.centroid.x - 1.5).abs() < 1e-4);
        assert!((s1.centroid.y - 0.0).abs() < 1e-4);
    }
}
