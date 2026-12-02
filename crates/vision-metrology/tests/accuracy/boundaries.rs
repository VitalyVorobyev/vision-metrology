//! `segment::boundaries` and `segment::iso_contours` against analytic shapes, over a
//! phase sweep of the shape against the pixel grid.
//!
//! A mask is rasterised by the pixel-centre rule, so a crack boundary cannot be closer to
//! the true outline than the grid allows: any point of it is within half a pixel diagonal
//! (0.7071 px) of the outline, whatever the shape. The distance rows report the signed
//! distance (positive outside the shape) of the traced loop, sampled every quarter pixel
//! along its length; each sweep cell gives a mean and a standard deviation, and a row is
//! the worst of each. The two exact rows count failures, and their envelope is zero.
use super::{Measured, gaussian_cdf, mean_std};
use vision_metrology::contour::Connectivity;
use vision_metrology::segment::{
    BoundaryLoop, LoopKind, boundaries, component_stats, iso_contours, label_connected_components,
};
use vision_metrology::{Image, Point2f};

/// Sub-pixel offsets of the shape against the grid: a 7 × 7 lattice of phases.
fn phases() -> impl Iterator<Item = (f32, f32)> {
    (0..7).flat_map(|i| (0..7).map(move |j| (i as f32 / 7.0 + 0.03, j as f32 / 7.0 + 0.05)))
}

/// Points every quarter pixel or less along a polyline.
fn densify(points: &[Point2f], closed: bool) -> Vec<Point2f> {
    let n = points.len();
    let segments = if closed { n } else { n - 1 };
    let mut out = Vec::new();
    for i in 0..segments {
        let (a, b) = (points[i], points[(i + 1) % n]);
        let steps = ((b - a).norm() / 0.25).ceil().max(1.0) as usize;
        out.extend((0..steps).map(|k| a + (b - a) * (k as f32 / steps as f32)));
    }
    if !closed {
        out.push(points[n - 1]);
    }
    out
}

fn disc_mask(size: usize, cx: f32, cy: f32, r: f32) -> Image<u8> {
    Image::from_fn(size, size, |x, y| {
        u8::from((x as f32 - cx).hypot(y as f32 - cy) <= r)
    })
}

fn trace(mask: &Image<u8>) -> Vec<BoundaryLoop> {
    let labels = label_connected_components(mask, Connectivity::C8);
    boundaries(&labels, Connectivity::C8)
}

/// Signed distances of one traced disc, per phase and radius.
fn circle_cells() -> Vec<Vec<f32>> {
    let mut cells = Vec::new();
    for r in [5.3f32, 14.0, 37.6] {
        for (px, py) in phases() {
            let (cx, cy) = (48.0 + px, 48.0 + py);
            let loops = trace(&disc_mask(96, cx, cy, r));
            assert_eq!(loops.len(), 1, "a disc is one loop");
            cells.push(
                densify(&loops[0].points, true)
                    .iter()
                    .map(|p| (p.x - cx).hypot(p.y - cy) - r)
                    .collect(),
            );
        }
    }
    cells
}

/// A concave hexagon (an L), rotated by `angle` about its bounding-box centre and moved
/// to `(cx, cy)`.
fn l_polygon(cx: f32, cy: f32, angle: f32) -> Vec<Point2f> {
    let (s, c) = angle.sin_cos();
    [
        (-20.0f32, -18.0f32),
        (20.0, -18.0),
        (20.0, -4.0),
        (-6.0, -4.0),
        (-6.0, 18.0),
        (-20.0, 18.0),
    ]
    .iter()
    .map(|&(x, y)| Point2f::new(cx + c * x - s * y, cy + s * x + c * y))
    .collect()
}

/// Signed distance to a simple polygon: positive outside.
fn polygon_sdf(poly: &[Point2f], p: Point2f) -> f32 {
    let n = poly.len();
    let mut best = f32::INFINITY;
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let ab = b - a;
        let t = ((p - a).dot(&ab) / ab.norm_squared()).clamp(0.0, 1.0);
        best = best.min((p - (a + ab * t)).norm());
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) {
            inside = !inside;
        }
    }
    if inside { -best } else { best }
}

/// Signed distances of one traced L, per phase and rotation.
fn polygon_cells() -> Vec<Vec<f32>> {
    let mut cells = Vec::new();
    for angle_deg in [0.0f32, 9.0, 30.0, 45.0, 71.0] {
        for (px, py) in phases() {
            let poly = l_polygon(40.0 + px, 40.0 + py, angle_deg.to_radians());
            let mask = Image::from_fn(80, 80, |x, y| {
                u8::from(polygon_sdf(&poly, Point2f::new(x as f32, y as f32)) <= 0.0)
            });
            let loops = trace(&mask);
            assert_eq!(loops.len(), 1, "the L is one loop at {angle_deg} deg");
            cells.push(
                densify(&loops[0].points, true)
                    .iter()
                    .map(|&p| polygon_sdf(&poly, p))
                    .collect(),
            );
        }
    }
    cells
}

fn worst(cells: &[Vec<f32>]) -> Measured {
    Measured::worst_of(cells.iter().map(|c| mean_std(c)))
}

/// Crack boundary of a rasterised disc: distance to the circle (px).
pub(super) fn circle_distance() -> Measured {
    worst(&circle_cells())
}

/// Crack boundary of a rasterised concave polygon: distance to the outline (px).
pub(super) fn polygon_distance() -> Measured {
    worst(&polygon_cells())
}

/// No point of a crack boundary is further from the outline than half a pixel diagonal.
#[test]
fn crack_boundary_stays_within_half_a_pixel_diagonal() {
    let bound = std::f32::consts::FRAC_1_SQRT_2 + 1e-3;
    for (name, cells) in [("circle", circle_cells()), ("polygon", polygon_cells())] {
        let max = cells.iter().flatten().fold(0.0f32, |m, d| m.max(d.abs()));
        eprintln!("{name}: max |distance| {max:.4} px");
        assert!(max <= bound, "{name}: {max} px exceeds {bound}");
    }
}

/// A washer with a disc in its bore, and a second washer cut by the image border.
fn topology_mask(px: f32, py: f32) -> Image<u8> {
    let (cx, cy) = (40.0 + px, 40.0 + py);
    Image::from_fn(100, 80, |x, y| {
        let d = (x as f32 - cx).hypot(y as f32 - cy);
        let washer = (20.0..=30.0).contains(&d);
        let island = d <= 9.0;
        let e = (x as f32 - (96.0 + px)).hypot(y as f32 - cy);
        let cut = (8.0..=16.0).contains(&e);
        u8::from(washer || island || cut)
    })
}

/// Per phase and connectivity: `(topology failures, worst |loop area − pixel count|)`.
fn topology_and_area() -> (f32, f32) {
    let mut failures = 0u32;
    let mut area_error = 0.0f64;
    for (px, py) in phases() {
        let mask = topology_mask(px, py);
        for c in [Connectivity::C4, Connectivity::C8] {
            let labels = label_connected_components(&mask, c);
            let loops = boundaries(&labels, c);
            // Raster order of first pixels: washer, cut washer, island. The cut washer's
            // bore reaches the border, so it is not a hole.
            let got: Vec<_> = loops
                .iter()
                .map(|l| (l.label, l.kind, l.parent, l.is_clipped()))
                .collect();
            let expected = [
                (1, LoopKind::Outer, None, false),
                (1, LoopKind::Hole, Some(0), false),
                (2, LoopKind::Outer, None, true),
                (3, LoopKind::Outer, None, false),
            ];
            failures += u32::from(got != expected);
            for s in component_stats(&labels, 1) {
                let area: f64 = loops
                    .iter()
                    .filter(|l| l.label == s.label)
                    .map(BoundaryLoop::signed_area)
                    .sum();
                area_error = area_error.max((area - f64::from(s.pixel_count)).abs());
            }
        }
    }
    (failures as f32, area_error as f32)
}

/// Loop and hole counts, labels, parents and clipped flags: the number of sweep cells
/// that differ from the expected topology. Exact.
pub(super) fn topology() -> Measured {
    Measured {
        bias: topology_and_area().0,
        sigma: 0.0,
    }
}

/// Outer area plus hole areas against the component's pixel count (px²). Exact.
pub(super) fn area() -> Measured {
    Measured {
        bias: topology_and_area().1,
        sigma: 0.0,
    }
}

/// Iso-contour at half height of a disc with a Gaussian edge profile of `sigma` pixels:
/// distance to the circle (px), per phase, radius and blur.
pub(super) fn iso_disc_distance() -> Measured {
    let mut cells = Vec::new();
    for r in [5.3f32, 14.0, 37.6] {
        for sigma in [0.6f32, 1.0, 2.0] {
            for (px, py) in phases() {
                let (cx, cy) = (48.0 + px, 48.0 + py);
                let img = Image::from_fn(96, 96, |x, y| {
                    gaussian_cdf((r - (x as f32 - cx).hypot(y as f32 - cy)) / sigma)
                });
                let contours = iso_contours(&img, 0.5).unwrap();
                assert_eq!(contours.len(), 1, "one contour at r={r} sigma={sigma}");
                assert!(contours[0].closed);
                let d: Vec<f32> = densify(&contours[0].points, true)
                    .iter()
                    .map(|p| (p.x - cx).hypot(p.y - cy) - r)
                    .collect();
                cells.push(mean_std(&d));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}
