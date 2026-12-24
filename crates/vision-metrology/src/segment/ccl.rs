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
/// use vision_metrology::segment::label_components;
///
/// // 5×5 image: single 3×3 white rectangle in the center.
/// let mut data = vec![0u8; 5 * 5];
/// for dy in 0..3 { for dx in 0..3 { data[(1 + dy) * 5 + (1 + dx)] = 255; } }
/// let img = Image::from_vec(5, 5, data).unwrap();
/// let ccl = label_components(&img.as_view(), Connectivity::C4);
/// assert_eq!(ccl.count(), 1, "single rectangle → one component");
/// ```
pub fn label_components(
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

    use super::{component_stats, label_components};

    #[test]
    fn pixels_that_touch_at_a_corner_are_joined_in_c8_only() {
        let img = Image::from_fn(3, 3, |x, y| u8::from(x == y && x < 2));
        assert_eq!(label_components(&img, Connectivity::C4).count(), 2);
        assert_eq!(label_components(&img, Connectivity::C8).count(), 1);
    }

    #[test]
    fn a_box_selects_the_pixels_of_its_component() {
        // One pixel wide, one pixel, at the border, and far from the origin.
        for (rx, ry, rw, rh) in [(3, 2, 1, 7), (0, 0, 1, 1), (57, 38, 3, 2), (40, 5, 12, 4)] {
            let img = Image::from_fn(60, 40, |x, y| {
                u8::from((rx..rx + rw).contains(&x) && (ry..ry + rh).contains(&y))
            });
            let map = label_components(&img, Connectivity::C8);
            let b = component_stats(&map, 1)[0].bbox;
            let [x, y, w, h] = [b.x, b.y, b.width, b.height].map(|v| v as usize);
            assert_eq!((x, y, w, h), (rx, ry, rw, rh));
        }
    }
}
