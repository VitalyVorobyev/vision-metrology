//! Connected-component shape descriptors (C2): second-order central moments, equivalent ellipse
//! axes and orientation, Cauchy–Crofton perimeter, circularity, convex hull, solidity,
//! minimum-area enclosing rectangle, and rectangularity.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use vm_primitives::{Point2f, Rect2f, Vec2f};

use super::LabelMap;
use super::ccl::pixel_box;

/// Minimum-area enclosing rectangle of a connected component in pixel-center coordinates.
///
/// The extents `width` and `height` include pixel footprint (`span + 1.0`) with `width >= height`,
/// `angle` in `(-π/2, π/2]` from the `+x` axis toward `+y`, and `corners` ordered
/// counter-clockwise in `(x, y)`.
///
/// It is geometry to measure and draw with, so an upright one around columns 4 to 9 runs from
/// x = 3.5 to 9.5. [`BlobFeatures::bbox`] has the same size, but names pixels: `x = 4`,
/// `width = 6`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinAreaRect {
    /// Center of the enclosing rectangle in pixel-center coordinates.
    pub center: Point2f,
    /// Extent along the major axis (`width >= height`).
    pub width: f32,
    /// Extent along the minor axis.
    pub height: f32,
    /// Angle (radians) of the major axis in `(-π/2, π/2]` (`+x` toward `+y`).
    pub angle: f32,
    /// Four rectangle corners in counter-clockwise `(x, y)` order.
    pub corners: [Point2f; 4],
}

/// Shape and moment descriptors of one region of a [`LabelMap`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlobFeatures {
    /// The region's label in the [`LabelMap`], from 1.
    pub label: u32,
    /// Number of foreground pixels in this component.
    pub pixel_count: u32,
    /// The smallest box of whole pixels that holds the component, ready to use as a region of
    /// interest: `x` and `y` are its first column and row, `width` and `height` count its
    /// columns and rows. See [`MinAreaRect`] for how the two relate.
    pub bbox: Rect2f,
    /// Centroid `(cx, cy)` in pixel-center coordinates.
    pub centroid: Point2f,
    /// Unit-square-corrected central second moment `E[(x - cx)²] + 1/12`.
    pub mu20: f64,
    /// Central cross moment `E[(x - cx)(y - cy)]`.
    pub mu11: f64,
    /// Unit-square-corrected central second moment `E[(y - cy)²] + 1/12`.
    pub mu02: f64,
    /// Principal axis angle (radians) in `[-π/2, π/2]` (`+x` toward `+y`).
    pub orientation: f32,
    /// Equivalent ellipse semi-major axis (`2 * sqrt(λ_1)`), in pixels.
    pub semi_major: f32,
    /// Equivalent ellipse semi-minor axis (`2 * sqrt(λ_2)`), in pixels.
    pub semi_minor: f32,
    /// Elongation ratio `semi_major / semi_minor` (`≥ 1.0`).
    pub elongation: f32,
    /// 4-direction Cauchy–Crofton boundary perimeter estimate, in pixels.
    pub perimeter: f32,
    /// Isoperimetric quotient `(4π · pixel_count / perimeter²)` clamped to `[0, 1]`.
    pub circularity: f32,
    /// Counter-clockwise convex hull vertices in pixel-center coordinates.
    pub convex_hull: Vec<Point2f>,
    /// Pixel-footprint area of the convex hull (`shoelace + 0.5 · hull_perimeter + 1`).
    pub convex_area: f32,
    /// Solidity ratio `pixel_count / convex_area` clamped to `[0, 1]`.
    pub solidity: f32,
    /// Minimum-area enclosing rectangle (rotating calipers over `convex_hull`).
    pub min_area_rect: MinAreaRect,
    /// Rectangularity ratio `pixel_count / (width · height)` clamped to `[0, 1]`.
    pub rectangularity: f32,
}

#[derive(Clone, Default)]
struct Accum {
    count: u32,
    sum_x: f64,
    sum_y: f64,
    sum_xx: f64,
    sum_xy: f64,
    sum_yy: f64,
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
    c_h: u32,
    c_v: u32,
    c_d1: u32,
    c_d2: u32,
    last_row: u32,
    row_min_x: u32,
    row_max_x: u32,
    extremes: Vec<[i32; 2]>,
}

impl Accum {
    fn new() -> Self {
        Self {
            min_x: u32::MAX,
            min_y: u32::MAX,
            last_row: u32::MAX,
            ..Self::default()
        }
    }

    fn flush_row(&mut self) {
        if self.last_row != u32::MAX {
            let y = self.last_row as i32;
            self.extremes.push([self.row_min_x as i32, y]);
            if self.row_max_x != self.row_min_x {
                self.extremes.push([self.row_max_x as i32, y]);
            }
            self.last_row = u32::MAX;
        }
    }

    fn push_pixel(&mut self, x: u32, y: u32) {
        self.count += 1;
        let xf = x as f64;
        let yf = y as f64;
        self.sum_x += xf;
        self.sum_y += yf;
        self.sum_xx += xf * xf;
        self.sum_xy += xf * yf;
        self.sum_yy += yf * yf;
        self.min_x = self.min_x.min(x);
        self.max_x = self.max_x.max(x);
        self.min_y = self.min_y.min(y);
        self.max_y = self.max_y.max(y);

        if self.last_row != y {
            self.flush_row();
            self.last_row = y;
            self.row_min_x = x;
            self.row_max_x = x;
        } else {
            self.row_max_x = x;
        }
    }
}

/// The shape and moments of every region of a label map.
///
/// Regions with fewer than `min_area` pixels are left out, and so are labels that no pixel has.
/// Results are sorted by label. Geometry follows the pixel-center convention (`pixel (x, y)`
/// sits at `(x as f32, y as f32)`), except [`BlobFeatures::bbox`], which is a box of whole pixels.
pub fn blob_features(labels: &LabelMap, min_area: u32) -> Vec<BlobFeatures> {
    let w = labels.width();
    let h = labels.height();
    let n = labels.count() as usize;
    if n == 0 || w == 0 || h == 0 {
        return Vec::new();
    }

    let mut accs = vec![Accum::new(); n + 1];
    let data = labels.labels().data();

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let lbl = data[row_off + x];
            if lbl == 0 {
                continue;
            }
            let acc = &mut accs[lbl as usize];
            acc.push_pixel(x as u32, y as u32);

            if x + 1 >= w || data[row_off + x + 1] != lbl {
                acc.c_h += 1;
            }
            if y + 1 >= h || data[(y + 1) * w + x] != lbl {
                acc.c_v += 1;
            }
            if x + 1 >= w || y + 1 >= h || data[(y + 1) * w + (x + 1)] != lbl {
                acc.c_d1 += 1;
            }
            if x + 1 >= w || y == 0 || data[(y - 1) * w + (x + 1)] != lbl {
                acc.c_d2 += 1;
            }
        }
    }

    let mut result = Vec::new();
    for (lbl, acc) in accs.iter_mut().enumerate().skip(1) {
        if acc.count < min_area || acc.count == 0 {
            continue;
        }
        acc.flush_row();
        result.push(finalize_blob(lbl as u32, acc));
    }
    result
}

fn finalize_blob(label: u32, acc: &mut Accum) -> BlobFeatures {
    let n = acc.count as f64;
    let cx = acc.sum_x / n;
    let cy = acc.sum_y / n;
    let centroid = Point2f::new(cx as f32, cy as f32);

    let bbox = pixel_box([acc.min_x, acc.max_x], [acc.min_y, acc.max_y]);

    let mu20 = acc.sum_xx / n - cx * cx + 1.0 / 12.0;
    let mu02 = acc.sum_yy / n - cy * cy + 1.0 / 12.0;
    let mu11 = acc.sum_xy / n - cx * cy;

    let half_trace = 0.5 * (mu20 + mu02);
    let half_diff = 0.5 * (mu20 - mu02);
    let radius = half_diff.hypot(mu11);
    let lambda1 = (half_trace + radius).max(1e-12);
    let lambda2 = (half_trace - radius).max(1e-12);

    let semi_major = (2.0 * lambda1.sqrt()) as f32;
    let semi_minor = (2.0 * lambda2.sqrt()) as f32;
    let elongation = semi_major / semi_minor;
    let orientation = if 2.0 * radius < 1e-12 {
        0.0
    } else {
        let mut a = 0.5 * (2.0 * mu11).atan2(mu20 - mu02);
        if a <= -FRAC_PI_2 {
            a += PI;
        }
        a as f32
    };

    let weighted = (acc.c_h + acc.c_v) as f64 + (acc.c_d1 + acc.c_d2) as f64 * FRAC_1_SQRT_2;
    let perimeter = ((PI / 4.0) * weighted) as f32;
    let circularity = if perimeter > 0.0 {
        ((4.0 * PI * n) / (f64::from(perimeter) * f64::from(perimeter))).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    let hull_i = convex_hull_andrew(&mut acc.extremes);
    let convex_hull: Vec<Point2f> = hull_i
        .iter()
        .map(|p| Point2f::new(p[0] as f32, p[1] as f32))
        .collect();
    let convex_area = polygon_footprint_area(&hull_i) as f32;
    let solidity = (acc.count as f32 / convex_area).clamp(0.0, 1.0);

    let min_area_rect = fit_min_area_rect(&hull_i);
    let rect_area = min_area_rect.width * min_area_rect.height;
    let rectangularity = if rect_area > 0.0 {
        (acc.count as f32 / rect_area).clamp(0.0, 1.0)
    } else {
        0.0
    };

    BlobFeatures {
        label,
        pixel_count: acc.count,
        bbox,
        centroid,
        mu20,
        mu11,
        mu02,
        orientation,
        semi_major,
        semi_minor,
        elongation,
        perimeter,
        circularity,
        convex_hull,
        convex_area,
        solidity,
        min_area_rect,
        rectangularity,
    }
}

fn cross_i64(o: [i32; 2], a: [i32; 2], b: [i32; 2]) -> i64 {
    i64::from(a[0] - o[0]) * i64::from(b[1] - o[1])
        - i64::from(a[1] - o[1]) * i64::from(b[0] - o[0])
}

/// Andrew's monotone chain returning counter-clockwise vertices with no duplicates or collinear
/// interior points.
fn convex_hull_andrew(pts: &mut Vec<[i32; 2]>) -> Vec<[i32; 2]> {
    pts.sort_unstable();
    pts.dedup();
    if pts.len() <= 2 {
        return pts.clone();
    }

    let mut hull: Vec<[i32; 2]> = Vec::with_capacity(pts.len() + 1);
    for &p in pts.iter() {
        while hull.len() >= 2 && cross_i64(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0 {
            hull.pop();
        }
        hull.push(p);
    }
    let lower_len = hull.len();
    for &p in pts.iter().rev().skip(1) {
        while hull.len() > lower_len
            && cross_i64(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0
        {
            hull.pop();
        }
        hull.push(p);
    }
    hull.pop();
    hull
}

/// Shoelace area plus half boundary length plus 1, matching discrete unit-square pixel area.
fn polygon_footprint_area(hull: &[[i32; 2]]) -> f64 {
    let m = hull.len();
    if m == 0 {
        return 0.0;
    }
    if m == 1 {
        return 1.0;
    }
    if m == 2 {
        let dx = f64::from(hull[1][0] - hull[0][0]);
        let dy = f64::from(hull[1][1] - hull[0][1]);
        return dx.hypot(dy) + 1.0;
    }
    let mut area2 = 0i64;
    let mut perim = 0.0f64;
    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        area2 += i64::from(a[0]) * i64::from(b[1]) - i64::from(b[0]) * i64::from(a[1]);
        perim += f64::from(b[0] - a[0]).hypot(f64::from(b[1] - a[1]));
    }
    0.5 * (area2.abs() as f64) + 0.5 * perim + 1.0
}

fn normalize_half_turn(mut angle: f64) -> f64 {
    while angle <= -FRAC_PI_2 {
        angle += PI;
    }
    while angle > FRAC_PI_2 {
        angle -= PI;
    }
    angle
}

fn fit_min_area_rect(hull: &[[i32; 2]]) -> MinAreaRect {
    if hull.len() == 1 {
        let cx = hull[0][0] as f32;
        let cy = hull[0][1] as f32;
        return build_rect(cx as f64, cy as f64, 1.0, 1.0, 0.0);
    }

    let m = hull.len();
    let mut best_area = f64::INFINITY;
    let mut best = (0.0f64, 0.0f64, 1.0f64, 1.0f64, 0.0f64);

    let edge_count = if m == 2 { 1 } else { m };
    for i in 0..edge_count {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let ex = f64::from(b[0] - a[0]);
        let ey = f64::from(b[1] - a[1]);
        let len = ex.hypot(ey);
        if len == 0.0 {
            continue;
        }
        let ux = ex / len;
        let uy = ey / len;
        let vx = -uy;
        let vy = ux;

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for &[px, py] in hull {
            let pxf = f64::from(px);
            let pyf = f64::from(py);
            let u = pxf * ux + pyf * uy;
            let v = pxf * vx + pyf * vy;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }

        let mut w = (u_max - u_min) + 1.0;
        let mut h = (v_max - v_min) + 1.0;
        let area = w * h;
        if area < best_area {
            best_area = area;
            let uc = 0.5 * (u_min + u_max);
            let vc = 0.5 * (v_min + v_max);
            let cx = uc * ux + vc * vx;
            let cy = uc * uy + vc * vy;
            let mut angle = uy.atan2(ux);
            if w < h {
                core::mem::swap(&mut w, &mut h);
                angle += FRAC_PI_2;
            }
            best = (cx, cy, w, h, normalize_half_turn(angle));
        }
    }

    build_rect(best.0, best.1, best.2, best.3, best.4)
}

fn build_rect(cx: f64, cy: f64, width: f64, height: f64, angle: f64) -> MinAreaRect {
    let c = Point2f::new(cx as f32, cy as f32);
    let (s, cs) = angle.sin_cos();
    let u = Vec2f::new(cs as f32, s as f32);
    let v = Vec2f::new(-s as f32, cs as f32);
    let hw = (0.5 * width) as f32;
    let hh = (0.5 * height) as f32;
    let corners = [
        c - u * hw - v * hh,
        c + u * hw - v * hh,
        c + u * hw + v * hh,
        c - u * hw + v * hh,
    ];
    MinAreaRect {
        center: c,
        width: width as f32,
        height: height as f32,
        angle: angle as f32,
        corners,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::label_components;
    use vm_primitives::{Connectivity, Image};

    /// The features of the one blob that covers the pixel centres which are `inside`.
    fn blob(inside: impl Fn(f64, f64) -> bool) -> BlobFeatures {
        let img = Image::from_fn(160, 130, |x, y| u8::from(inside(x as f64, y as f64)));
        let blobs = blob_features(&label_components(&img, Connectivity::C8), 1);
        assert_eq!(blobs.len(), 1);
        blobs[0].clone()
    }

    /// `(x, y)` in a frame at `(80, 60)` that is turned by `angle`.
    fn turned(x: f64, y: f64, angle: f64) -> (f64, f64) {
        let ((s, c), dx, dy) = (angle.sin_cos(), x - 80.0, y - 60.0);
        (dx * c + dy * s, dy * c - dx * s)
    }

    #[test]
    fn a_disc_and_an_ellipse_have_their_axes() {
        let b = blob(|x, y| (x - 60.0).hypot(y - 58.0) <= 35.0);
        assert!((b.centroid - Point2f::new(60.0, 58.0)).norm() < 0.05);
        assert!((b.semi_major - 35.0).abs() < 0.5 && (b.semi_minor - 35.0).abs() < 0.5);
        assert!((b.elongation - 1.0).abs() < 0.02 && (b.circularity - 1.0).abs() < 0.02);
        assert!(b.solidity > 0.98);

        let angle = (-28.0f64).to_radians();
        let b = blob(|x, y| {
            let (u, v) = turned(x, y, angle);
            (u / 45.0).hypot(v / 18.0) <= 1.0
        });
        assert!((b.semi_major - 45.0).abs() < 0.6 && (b.semi_minor - 18.0).abs() < 0.6);
        assert!((b.elongation - 2.5).abs() < 0.06);
        // The orientation is in (-90, 90] degrees.
        assert!((b.orientation - angle as f32).abs() < 0.02);
    }

    #[test]
    fn a_rectangle_is_its_min_area_rect() {
        // Columns 20 to 59 and rows 30 to 49.
        let b = blob(|x, y| (20.0..60.0).contains(&x) && (30.0..50.0).contains(&y));
        let (r, m) = (b.bbox, &b.min_area_rect);
        assert_eq!((r.x, r.y, r.width, r.height), (20.0, 30.0, 40.0, 20.0));
        assert_eq!(m.center, r.center() - Vec2f::new(0.5, 0.5));
        assert!((m.width - 40.0).abs() < 1e-4 && (m.height - 20.0).abs() < 1e-4);
        assert!((b.rectangularity - 1.0).abs() < 1e-4 && (b.solidity - 1.0).abs() < 1e-4);

        let angle = 33.0f64.to_radians();
        let b = blob(|x, y| {
            let (u, v) = turned(x, y, angle);
            u.abs() <= 30.0 && v.abs() <= 10.0
        });
        let m = &b.min_area_rect;
        assert!((m.width - 60.0).abs() < 1.0 && (m.height - 20.0).abs() < 1.0);
        assert!((m.angle - angle as f32).abs() < 0.025 && b.rectangularity > 0.94);
        // Each corner of the part is one of the rectangle's, to the pixel.
        for (u, v) in [(-30.0, -10.0), (30.0, -10.0), (30.0, 10.0), (-30.0, 10.0)] {
            let ((s, c), centre) = (angle.sin_cos(), (80.0, 60.0));
            let at = Point2f::new(
                (centre.0 + u * c - v * s) as f32,
                (centre.1 + u * s + v * c) as f32,
            );
            let off = m.corners.iter().map(|q| (q - at).norm());
            assert!(off.fold(f32::MAX, f32::min) < 1.0, "{at}: {m:?}");
        }
    }

    #[test]
    fn a_pixel_a_bar_and_a_concave_part() {
        let img = Image::from_fn(32, 32, |x, y| {
            let bar = y == 5 && (10..20).contains(&x);
            let long = (12..24).contains(&y) && (4..8).contains(&x);
            let short = (20..24).contains(&y) && (4..18).contains(&x);
            u8::from((x, y) == (3, 2) || bar || long || short)
        });
        let map = label_components(&img, Connectivity::C4);
        let all = blob_features(&map, 1);
        let counts: Vec<_> = all.iter().map(|b| b.pixel_count).collect();
        assert_eq!(counts, [1, 10, 88]);
        assert!((all[0].solidity - 1.0).abs() < 1e-4);
        assert!((all[1].min_area_rect.width - 10.0).abs() < 1e-4);
        assert!(all[2].solidity < 0.8);
        for (min_area, left) in [(10, 2), (11, 1), (89, 0)] {
            assert_eq!(blob_features(&map, min_area).len(), left, "{min_area}");
        }
    }
}
