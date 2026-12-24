//! Ordered region boundaries of a label map, traced along pixel-cell boundaries.
//!
//! A pixel at integer `(x, y)` covers the cell `[x − 0.5, x + 0.5] × [y − 0.5, y + 0.5]`.
//! A boundary runs along the cell edges that separate a label from everything else, so
//! every vertex lies at an exact half-pixel coordinate and the area a loop encloses is the
//! pixel count it bounds, exactly.

use vm_primitives::{AsImageView, Connectivity, Point2f};

use super::LabelMap;
use super::ccl::label_components;

/// Whether a [`BoundaryLoop`] bounds a region from outside or from inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LoopKind {
    /// The loop encloses the region's pixels. Clockwise on screen (x right, y down).
    Outer,
    /// The loop encloses pixels that are not the region's. Counter-clockwise on screen.
    Hole,
}

/// One closed boundary loop of a labelled region.
///
/// The loop is closed implicitly: the last point connects back to the first, and the first
/// point is not repeated. Only corners are stored, so consecutive points differ in exactly
/// one coordinate and every segment is axis-aligned.
///
/// The region always lies on the right of the direction of travel, as seen on screen
/// (x right, y down). An outer loop therefore runs clockwise on screen and a hole
/// counter-clockwise, and [`signed_area`](Self::signed_area) is positive for an outer loop
/// and negative for a hole.
///
/// A boundary of a mask is a prior for placing a measurement, not a measurement: its
/// vertices sit on the pixel grid by construction.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BoundaryLoop {
    /// The label of the region this loop bounds.
    pub label: u32,
    /// Outer loop or hole.
    pub kind: LoopKind,
    /// For a hole, the index of its enclosing outer loop in the returned list. `None` for
    /// an outer loop.
    pub parent: Option<usize>,
    /// Corner vertices at half-pixel coordinates, in travel order. The first is the
    /// loop's top-most vertex, the left-most of those.
    pub points: Vec<Point2f>,
    /// `on_border[i]` is true when the segment from `points[i]` to the next point (the
    /// first, after the last) lies on the image border. Such a segment is where the image
    /// ended, not where the region did. Same length as `points`.
    pub on_border: Vec<bool>,
}

impl BoundaryLoop {
    /// True when the image border cut this region: at least one segment is on the border.
    pub fn is_clipped(&self) -> bool {
        self.on_border.iter().any(|&b| b)
    }

    /// The shoelace area `½ Σ (xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)` in image axes (x right, y down).
    ///
    /// For an outer loop it is the number of pixels the loop encloses, holes included. For
    /// a hole it is minus the number of pixels inside the hole. Both are exact.
    pub fn signed_area(&self) -> f64 {
        let n = self.points.len();
        let mut twice = 0.0f64;
        for i in 0..n {
            let a = self.points[i];
            let b = self.points[(i + 1) % n];
            twice += f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y);
        }
        0.5 * twice
    }
}

// Lattice vertex (vx, vy) is the image point (vx − 0.5, vy − 0.5): the top-left corner of
// pixel (vx, vy). Directions are E, S, W, N, so +1 turns right on screen.
const STEP: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
// The pixel ahead on the right / on the left of a walker standing on a vertex, as an
// offset from the vertex to the pixel index.
const AHEAD_RIGHT: [(i32, i32); 4] = [(0, 0), (-1, 0), (-1, -1), (0, -1)];
const AHEAD_LEFT: [(i32, i32); 4] = [(0, -1), (0, 0), (-1, 0), (-1, -1)];

struct LabelGrid<'a> {
    data: &'a [u32],
    w: i32,
    h: i32,
}

impl LabelGrid<'_> {
    /// Where the pixel `(x, y)` of the image is in its data. An image can have more pixels than
    /// an `i32` can count.
    #[inline]
    fn index(&self, x: i32, y: i32) -> usize {
        y as usize * self.w as usize + x as usize
    }

    /// The label at a pixel, `0` outside the image.
    #[inline]
    fn at(&self, x: i32, y: i32) -> u32 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            0
        } else {
            self.data[self.index(x, y)]
        }
    }
}

/// A traced loop in lattice coordinates.
struct RawLoop {
    label: u32,
    /// Twice the shoelace area. Positive for an outer loop.
    area2: i64,
    /// Corners, starting at the lexicographically smallest `(y, x)`.
    corners: Vec<(i32, i32)>,
    on_border: Vec<bool>,
}

impl RawLoop {
    /// `(y, x)` of the first corner.
    fn start_key(&self) -> (i32, i32) {
        let (x, y) = self.corners[0];
        (y, x)
    }

    /// Even-odd test of the centre of pixel `(px, py)`.
    fn contains_pixel(&self, px: i32, py: i32) -> bool {
        let n = self.corners.len();
        let mut inside = false;
        for i in 0..n {
            let (xa, ya) = self.corners[i];
            let (xb, yb) = self.corners[(i + 1) % n];
            // A vertical segment at lattice x crosses the ray from the centre
            // (px + 0.5, py + 0.5) towards +x when x > px and it spans the centre's row.
            if xa == xb && xa > px && ya.min(yb) <= py && py < ya.max(yb) {
                inside = !inside;
            }
        }
        inside
    }
}

/// Follow the loop whose first edge runs east from vertex `(x0, y0)`, along the top of
/// pixel `(x0, y0)`.
fn trace(grid: &LabelGrid<'_>, x0: i32, y0: i32, c8: bool, visited: &mut [bool]) -> RawLoop {
    let label = grid.at(x0, y0);
    let border = |vx: i32, vy: i32, d: usize| {
        if d.is_multiple_of(2) {
            vy == 0 || vy == grid.h
        } else {
            vx == 0 || vx == grid.w
        }
    };

    let mut corners = vec![(x0, y0)];
    let mut on_border = vec![border(x0, y0, 0)];
    let mut area2 = 0i64;
    let (mut vx, mut vy, mut d) = (x0, y0, 0usize);
    loop {
        if d == 0 {
            // Every loop has an east edge, and each belongs to one loop: marking them is
            // enough to find each loop once.
            visited[grid.index(vx, vy)] = true;
        }
        let (nx, ny) = (vx + STEP[d].0, vy + STEP[d].1);
        area2 += i64::from(vx) * i64::from(ny) - i64::from(nx) * i64::from(vy);
        (vx, vy) = (nx, ny);

        let (rx, ry) = AHEAD_RIGHT[d];
        let (lx, ly) = AHEAD_LEFT[d];
        let right = grid.at(vx + rx, vy + ry) == label;
        let left = grid.at(vx + lx, vy + ly) == label;
        let nd = match (right, left) {
            (true, false) => d,
            (true, true) => (d + 3) % 4,
            (false, false) => (d + 1) % 4,
            // A diagonal contact: C8 walks through it, C4 turns away from it.
            (false, true) => (d + if c8 { 3 } else { 1 }) % 4,
        };
        if (vx, vy) == (x0, y0) && nd == 0 {
            break;
        }
        if nd != d {
            corners.push((vx, vy));
            on_border.push(border(vx, vy, nd));
        }
        d = nd;
    }

    // Start at the top-most, then left-most corner. That vertex has only two loop edges,
    // so it is visited once and the choice is unique.
    let first = (0..corners.len())
        .min_by_key(|&i| (corners[i].1, corners[i].0))
        .unwrap_or(0);
    corners.rotate_left(first);
    on_border.rotate_left(first);
    RawLoop {
        label,
        area2,
        corners,
        on_border,
    }
}

/// Trace the ordered boundaries of every labelled region: each outer loop and every hole.
///
/// `connectivity` is the foreground connectivity, and should be the one the label map was
/// made with. It decides the one ambiguous configuration, two pixels of a region that
/// touch only at a corner:
///
/// - [`Connectivity::C8`]: the pixels are joined there. Their boundary is one loop that
///   passes through the shared vertex twice.
/// - [`Connectivity::C4`]: the pixels are separate there, and the boundary turns away from
///   the vertex. Two components that touch at a corner give two loops.
///
/// Holes take the complementary connectivity (C4 holes for a C8 foreground, C8 holes for a
/// C4 foreground), so two hole pixels touching at a corner are two holes under C8 and one
/// hole, whose loop passes the vertex twice, under C4.
///
/// # Output
///
/// Loops are ordered by label; within a label, each outer loop is followed by its holes;
/// outer loops, and the holes of one outer loop, are ordered by their first vertex in
/// raster order (y, then x). Every loop starts at its top-most, left-most vertex. See
/// [`BoundaryLoop`] for winding and area.
///
/// A region that reaches the image border is closed along the border, and those segments
/// are flagged in [`BoundaryLoop::on_border`]. A hole never touches the border.
///
/// The label map need not come from [`label_components`]: a label whose pixels form several components, or that
/// was labelled with the other connectivity, yields several outer loops. A hole's parent
/// is then the smallest outer loop of its label that contains it. A region nested in
/// another region's hole has its own outer loop and no parent link.
///
/// # Example
/// ```
/// use vision_metrology::{Connectivity, Image};
/// use vision_metrology::segment::{LoopKind, boundaries_of_mask};
///
/// // A 3×3 ring: eight foreground pixels around one background pixel.
/// let ring = Image::from_fn(5, 5, |x, y| {
///     let inside = (1..=3).contains(&x) && (1..=3).contains(&y);
///     if inside && (x, y) != (2, 2) { 255u8 } else { 0 }
/// });
/// let loops = boundaries_of_mask(&ring, Connectivity::C8);
/// assert_eq!(loops.len(), 2);
/// assert_eq!(loops[0].kind, LoopKind::Outer);
/// assert_eq!(loops[0].signed_area(), 9.0);
/// assert_eq!(loops[1].kind, LoopKind::Hole);
/// assert_eq!(loops[1].parent, Some(0));
/// assert_eq!(loops[1].signed_area(), -1.0);
/// assert_eq!((loops[0].points[0].x, loops[0].points[0].y), (0.5, 0.5));
/// ```
pub fn boundaries(labels: &LabelMap, connectivity: Connectivity) -> Vec<BoundaryLoop> {
    let w = labels.width();
    let h = labels.height();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    assert!(
        w < i32::MAX as usize && h < i32::MAX as usize,
        "label map dimensions exceed the lattice range"
    );
    let grid = LabelGrid {
        data: labels.labels().data(),
        w: w as i32,
        h: h as i32,
    };
    let c8 = connectivity == Connectivity::C8;

    let mut visited = vec![false; w * h];
    let mut raw = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let label = grid.data[i];
            // A loop starts on a top edge of the region that no earlier loop walked.
            if label != 0 && (y == 0 || grid.data[i - w] != label) && !visited[i] {
                raw.push(trace(&grid, x as i32, y as i32, c8, &mut visited));
            }
        }
    }
    assemble(raw)
}

/// Label a binary image and trace the boundaries of its components.
///
/// Foreground is `pixel > 0`, as in [`label_components`]; `connectivity` is used
/// for both the labelling and the tracing. See [`boundaries`] for the conventions.
pub fn boundaries_of_mask(
    binary: impl AsImageView<Pixel = u8>,
    connectivity: Connectivity,
) -> Vec<BoundaryLoop> {
    boundaries(&label_components(binary, connectivity), connectivity)
}

/// Order the loops and link each hole to its outer loop.
fn assemble(mut raw: Vec<RawLoop>) -> Vec<BoundaryLoop> {
    // Invariant 12: a total order. Outer loops (positive area) come before the holes of
    // their label, each group in raster order of the first corner.
    raw.sort_by_key(|l| (l.label, l.area2 < 0, l.start_key()));

    let mut out: Vec<BoundaryLoop> = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let label = raw[i].label;
        let end = i + raw[i..].iter().take_while(|l| l.label == label).count();
        let n_outer = raw[i..end].iter().take_while(|l| l.area2 > 0).count();
        let (outers, holes) = raw[i..end].split_at(n_outer);

        // Which outer loop each hole belongs to. The pixel above-right of a hole's first
        // corner belongs to the region the hole is cut from.
        let owner: Vec<usize> = holes
            .iter()
            .map(|hole| {
                if outers.len() == 1 {
                    return 0;
                }
                let (hx, hy) = hole.corners[0];
                outers
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| o.contains_pixel(hx, hy - 1))
                    .min_by_key(|(_, o)| o.area2)
                    .map_or(0, |(k, _)| k)
            })
            .collect();

        for (k, outer) in outers.iter().enumerate() {
            let parent = out.len();
            out.push(finish(outer, LoopKind::Outer, None));
            for (hole, _) in holes.iter().zip(&owner).filter(|(_, o)| **o == k) {
                out.push(finish(hole, LoopKind::Hole, Some(parent)));
            }
        }
        i = end;
    }
    out
}

fn finish(raw: &RawLoop, kind: LoopKind, parent: Option<usize>) -> BoundaryLoop {
    BoundaryLoop {
        label: raw.label,
        kind,
        parent,
        points: raw
            .corners
            .iter()
            .map(|&(x, y)| Point2f::new(x as f32 - 0.5, y as f32 - 0.5))
            .collect(),
        on_border: raw.on_border.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::LabelGrid;

    /// An image of 100 000 × 50 000 pixels, without its 20 GB of labels.
    #[test]
    fn a_pixel_beyond_the_range_of_i32_has_its_own_index() {
        let grid = LabelGrid {
            data: &[],
            w: 100_000,
            h: 50_000,
        };
        assert_eq!(grid.index(0, 0), 0);
        assert_eq!(grid.index(99_999, 21_474), 2_147_499_999);
        assert_eq!(grid.index(99_999, 49_999), 4_999_999_999);
        assert_eq!(grid.at(100_000, 49_999), 0);
    }
}
