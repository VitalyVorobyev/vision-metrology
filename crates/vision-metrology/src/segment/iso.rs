//! Iso-contours of a scalar image by marching squares.
//!
//! The samples are the pixel centres. A cell is the square between four neighbouring
//! centres, and a contour crosses a cell edge where linear interpolation between the two
//! centres reaches the level.

use vm_primitives::{AsImageView, Error, ImageView, Pixel, Point2f};

/// One iso-contour: a closed loop, or an open chain that ends on the image border.
///
/// The region at or above the level lies on the right of the direction of travel, as seen
/// on screen (x right, y down): a loop around a bright region runs clockwise on screen and
/// has a positive shoelace area in image axes, the winding of
/// [`BoundaryLoop`](super::BoundaryLoop).
///
/// An iso-contour of a mask or a probability map is a prior for placing a measurement,
/// not a measurement: it interpolates the mask, not the image the mask was made from.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct IsoContour {
    /// Vertices in pixel-centre coordinates, in travel order. Each lies on a cell edge:
    /// one coordinate is an integer.
    pub points: Vec<Point2f>,
    /// True for a loop: the last point connects back to the first, which is not repeated.
    /// False for a chain whose two ends lie on the outermost pixel centres, where the
    /// image ended.
    pub closed: bool,
}

const NONE: u32 = u32::MAX;

// Cell edges: top, right, bottom, left.
const T: usize = 0;
const R: usize = 1;
const B: usize = 2;
const L: usize = 3;

/// The directed segments of a cell, `(from edge, to edge)`, with the inside on the right.
///
/// `case` has bit 0 for the top-left corner, then top-right, bottom-right, bottom-left.
/// `centre_inside` settles the two saddles.
fn cell_segments(case: u8, centre_inside: bool) -> ([(usize, usize); 2], usize) {
    let one = |s| ([s, (0, 0)], 1);
    match case {
        1 => one((T, L)),
        2 => one((R, T)),
        3 => one((R, L)),
        4 => one((B, R)),
        6 => one((B, T)),
        7 => one((B, L)),
        8 => one((L, B)),
        9 => one((T, B)),
        11 => one((R, B)),
        12 => one((L, R)),
        13 => one((T, R)),
        14 => one((L, T)),
        // Saddles. A centre inside joins the two inside corners and cuts off each outside
        // corner; a centre outside cuts off each inside corner.
        5 if centre_inside => ([(T, R), (B, L)], 2),
        5 => ([(T, L), (B, R)], 2),
        10 if centre_inside => ([(L, T), (R, B)], 2),
        10 => ([(R, T), (L, B)], 2),
        _ => ([(0, 0); 2], 0),
    }
}

struct Grid<'a, P> {
    img: ImageView<'a, P>,
    w: usize,
    /// Number of horizontal cell edges; vertical edge ids start here.
    nh: usize,
    level: f32,
}

impl<P: Pixel> Grid<'_, P> {
    #[inline]
    fn horizontal(&self, x: usize, y: usize) -> usize {
        y * (self.w - 1) + x
    }

    #[inline]
    fn vertical(&self, x: usize, y: usize) -> usize {
        self.nh + y * self.w + x
    }

    /// Where the contour crosses an edge, by linear interpolation between its two pixel
    /// centres. Computed from the edge alone, so both cells that share it agree.
    fn crossing(&self, edge: usize) -> Point2f {
        let (x, y, dx, dy) = if edge < self.nh {
            (edge % (self.w - 1), edge / (self.w - 1), 1, 0)
        } else {
            let e = edge - self.nh;
            (e % self.w, e / self.w, 0, 1)
        };
        let a = f64::from(self.img.row(y)[x].to_f32());
        let b = f64::from(self.img.row(y + dy)[x + dx].to_f32());
        // One end is at or above the level and the other below it, so `a != b`.
        let t = ((f64::from(self.level) - a) / (b - a)).clamp(0.0, 1.0) as f32;
        Point2f::new(x as f32 + t * dx as f32, y as f32 + t * dy as f32)
    }
}

/// Extract the iso-contours of a scalar image at `level` by marching squares.
///
/// - **Samples.** Values sit at pixel centres, so a contour stays inside
///   `[0, width − 1] × [0, height − 1]`. A pixel is inside when `value >= level`.
/// - **Interpolation.** Linear along each cell edge between the two pixel centres.
/// - **Saddles.** A cell whose inside corners are diagonal is decided by the mean of its
///   four corners: at or above the level joins the inside corners, below separates them.
/// - **Winding.** The inside is on the right of travel on screen; see [`IsoContour`].
/// - **Open chains.** A contour that reaches the outermost pixel centres stops there and
///   is returned with `closed == false`. It is never closed along the border.
/// - **Order.** Contours are sorted by their first point in raster order (y, then x). A
///   loop starts at its top-most, then left-most vertex; a chain starts at the end that
///   keeps the inside on the right.
/// - **Degenerate level sets.** Consecutive coincident vertices, which arise where a pixel
///   equals the level, are merged; a contour left with fewer than two points, or a loop
///   left with fewer than three, is dropped.
///
/// An image narrower or shorter than two pixels has no cells and yields no contours.
///
/// # Errors
///
/// [`Error::InvalidConfig`] when `level` or any pixel is not finite, or when the image has
/// too many cell edges to index (about 2³¹ pixels).
///
/// # Example
/// ```
/// use vision_metrology::Image;
/// use vision_metrology::segment::iso_contours;
///
/// // A soft blob: one bright pixel in a dark 3×3 image.
/// let img = Image::from_fn(3, 3, |x, y| if (x, y) == (1, 1) { 1.0f32 } else { 0.0 });
/// let contours = iso_contours(&img, 0.25).unwrap();
/// assert_eq!(contours.len(), 1);
/// assert!(contours[0].closed);
/// // A diamond at 0.75 px from the centre, starting at its top vertex.
/// let p = contours[0].points[0];
/// assert_eq!((p.x, p.y), (1.0, 0.25));
/// ```
pub fn iso_contours<P: Pixel>(
    image: impl AsImageView<Pixel = P>,
    level: f32,
) -> Result<Vec<IsoContour>, Error> {
    let img = image.as_view();
    let (w, h) = (img.width(), img.height());
    if !level.is_finite() {
        return Err(Error::InvalidConfig("iso level must be finite"));
    }
    for y in 0..h {
        if img.row(y).iter().any(|v| !v.to_f32().is_finite()) {
            return Err(Error::InvalidConfig("iso_contours needs finite pixels"));
        }
    }
    if w < 2 || h < 2 {
        return Ok(Vec::new());
    }
    let nh = (w - 1) * h;
    let n_edges = nh + w * (h - 1);
    if n_edges >= NONE as usize {
        return Err(Error::InvalidConfig("image too large for iso_contours"));
    }
    let grid = Grid { img, w, nh, level };

    // `next[e]` is the edge the contour reaches after crossing edge `e`. Each crossed
    // edge has one segment leaving it and one arriving, from its two cells; an edge on
    // the outermost row or column has only one of the two.
    let mut next = vec![NONE; n_edges];
    let mut has_prev = vec![false; n_edges];
    for y in 0..h - 1 {
        let (r0, r1) = (img.row(y), img.row(y + 1));
        for x in 0..w - 1 {
            let v = [
                r0[x].to_f32(),
                r0[x + 1].to_f32(),
                r1[x + 1].to_f32(),
                r1[x].to_f32(),
            ];
            let case = (0..4).fold(0u8, |c, k| c | (u8::from(v[k] >= level) << k));
            if case == 0 || case == 15 {
                continue;
            }
            let centre_inside = (case == 5 || case == 10)
                && v.iter().map(|&s| f64::from(s)).sum::<f64>() >= 4.0 * f64::from(level);
            let edges = [
                grid.horizontal(x, y),
                grid.vertical(x + 1, y),
                grid.horizontal(x, y + 1),
                grid.vertical(x, y),
            ];
            let (segments, n) = cell_segments(case, centre_inside);
            for &(from, to) in &segments[..n] {
                next[edges[from]] = edges[to] as u32;
                has_prev[edges[to]] = true;
            }
        }
    }

    let mut out = Vec::new();
    // Chains first: they start on an edge nothing arrives at. What is left are loops.
    for closed in [false, true] {
        for start in 0..n_edges {
            if next[start] == NONE || (!closed && has_prev[start]) {
                continue;
            }
            let mut points: Vec<Point2f> = Vec::new();
            let mut e = start;
            loop {
                let p = grid.crossing(e);
                if points.last() != Some(&p) {
                    points.push(p);
                }
                let n = std::mem::replace(&mut next[e], NONE);
                if n == NONE {
                    break;
                }
                e = n as usize;
            }
            if let Some(contour) = finish(points, closed) {
                out.push(contour);
            }
        }
    }

    // Invariant 12: a stable sort over a deterministic discovery order.
    out.sort_by(|a, b| {
        let (p, q) = (a.points[0], b.points[0]);
        p.y.total_cmp(&q.y).then(p.x.total_cmp(&q.x))
    });
    Ok(out)
}

/// Drop what a degenerate level set leaves, and start a loop at its top-left vertex.
fn finish(mut points: Vec<Point2f>, closed: bool) -> Option<IsoContour> {
    if closed {
        // The walk ends by revisiting its first edge.
        while points.len() > 1 && points.first() == points.last() {
            points.pop();
        }
        if points.len() < 3 {
            return None;
        }
        let first = (0..points.len())
            .min_by(|&i, &j| {
                let (p, q) = (points[i], points[j]);
                p.y.total_cmp(&q.y).then(p.x.total_cmp(&q.x))
            })
            .unwrap_or(0);
        points.rotate_left(first);
    } else if points.len() < 2 {
        return None;
    }
    Some(IsoContour { points, closed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_primitives::Image;

    /// Deterministic values in `[0, 1)` (invariant 12).
    fn hash01(x: usize, y: usize) -> f32 {
        let mut s = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        s ^= s >> 29;
        s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s ^= s >> 32;
        (s % 10_007) as f32 / 10_007.0
    }

    #[test]
    fn every_case_links_and_open_chains_end_on_the_border() {
        // A noise field exercises all 16 cases and both saddle outcomes. If any table
        // entry had the wrong direction, a chain would end inside the image.
        let (w, h) = (41usize, 37usize);
        let img = Image::from_fn(w, h, hash01);
        let contours = iso_contours(&img, 0.5).unwrap();
        assert!(contours.len() > 50, "noise gives many contours");
        let on_border =
            |p: Point2f| p.x == 0.0 || p.y == 0.0 || p.x == (w - 1) as f32 || p.y == (h - 1) as f32;
        let mut crossings = 0usize;
        for c in &contours {
            crossings += c.points.len();
            if !c.closed {
                assert!(
                    on_border(c.points[0]),
                    "chain starts inside: {:?}",
                    c.points[0]
                );
                let last = *c.points.last().unwrap();
                assert!(on_border(last), "chain ends inside: {last:?}");
            }
        }
        // Each crossed edge is visited exactly once.
        let mut expected = 0usize;
        for y in 0..h {
            for x in 0..w {
                let a = hash01(x, y) >= 0.5;
                expected += usize::from(x + 1 < w && a != (hash01(x + 1, y) >= 0.5));
                expected += usize::from(y + 1 < h && a != (hash01(x, y + 1) >= 0.5));
            }
        }
        assert_eq!(crossings, expected, "every crossed edge is used once");
    }
}
