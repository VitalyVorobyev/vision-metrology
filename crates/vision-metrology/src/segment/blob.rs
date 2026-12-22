//! Connected-component shape descriptors (C2): second-order central moments, equivalent ellipse
//! axes and orientation, Cauchy–Crofton perimeter, circularity, convex hull, solidity,
//! minimum-area enclosing rectangle, and rectangularity.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use vm_primitives::{Point2f, Rect2f, Vec2f};

use super::ccl::{CcLabel, label_out_of_range};

/// Minimum-area enclosing rectangle of a connected component in pixel-center coordinates.
///
/// The extents `width` and `height` include pixel footprint (`span + 1.0`) with `width >= height`,
/// `angle` in `(-π/2, π/2]` from the `+x` axis toward `+y`, and `corners` ordered
/// counter-clockwise in `(x, y)`.
#[derive(Debug, Clone, PartialEq)]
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

/// Shape and moment descriptors derived from a [`CcLabel`] result.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlobFeatures {
    /// Component label (1-based index into `CcLabel.label_map`).
    pub label: u32,
    /// Number of foreground pixels in this component.
    pub pixel_count: u32,
    /// Axis-aligned bounding box `[min_x..=max_x] × [min_y..=max_y]` in pixel-center coordinates.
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

/// Compute per-component shape and moment descriptors from a [`CcLabel`] result.
///
/// Components with fewer than `min_area` pixels are excluded. Results are sorted by `label` in
/// ascending order, and geometry follows the pixel-center convention (`pixel (x, y)` sits at
/// `(x as f32, y as f32)`).
///
/// # Panics
/// Panics, naming the label and its position, if `label_map` holds a value above
/// `num_labels`. With `num_labels == 0` the map is not read and the result is empty.
pub fn blob_features(cl: &CcLabel, min_area: u32) -> Vec<BlobFeatures> {
    let w = cl.label_map.width();
    let h = cl.label_map.height();
    let n = cl.num_labels as usize;
    if n == 0 || w == 0 || h == 0 {
        return Vec::new();
    }

    let mut accs = vec![Accum::new(); n + 1];
    let data = cl.label_map.data();

    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let lbl = data[row_off + x];
            if lbl == 0 {
                continue;
            }
            // `accs` holds `0..=num_labels`, so this lookup is the range check.
            let Some(acc) = accs.get_mut(lbl as usize) else {
                label_out_of_range(lbl, x, y, cl.num_labels);
            };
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

    let x0 = acc.min_x as f32;
    let y0 = acc.min_y as f32;
    let bbox = Rect2f {
        x: x0,
        y: y0,
        width: acc.max_x as f32 - x0,
        height: acc.max_y as f32 - y0,
    };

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
    use crate::contour::Connectivity;
    use crate::segment::label_connected_components;
    use vm_primitives::Image;

    fn angle_diff_half_turn(a: f32, b: f32) -> f32 {
        let mut d = (a - b) as f64;
        while d > FRAC_PI_2 {
            d -= PI;
        }
        while d <= -FRAC_PI_2 {
            d += PI;
        }
        d.abs() as f32
    }

    #[test]
    fn analytic_circle_recovers_axes_circularity_and_solidity() {
        let (w, h) = (120usize, 120usize);
        let (cx, cy, r) = (60.0f64, 58.0f64, 35.0f64);
        let mut data = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if (x as f64 - cx).hypot(y as f64 - cy) <= r {
                    data[y * w + x] = 255;
                }
            }
        }
        let img = Image::from_vec(w, h, data).unwrap();
        let cl = label_connected_components(img.as_view(), Connectivity::C8);
        let blobs = blob_features(&cl, 1);
        assert_eq!(blobs.len(), 1);
        let b = &blobs[0];
        assert!((b.centroid.x - cx as f32).abs() < 0.05);
        assert!((b.centroid.y - cy as f32).abs() < 0.05);
        assert!((b.semi_major - r as f32).abs() < 0.5);
        assert!((b.semi_minor - r as f32).abs() < 0.5);
        assert!((b.elongation - 1.0).abs() < 0.02);
        assert!((b.circularity - 1.0).abs() < 0.02);
        assert!(b.solidity > 0.98);
    }

    #[test]
    fn analytic_rotated_ellipse_recovers_axes_and_orientation() {
        let (w, h) = (160usize, 160usize);
        let (cx, cy) = (80.0f64, 78.0f64);
        let (a, b_ax) = (45.0f64, 18.0f64);
        let theta = (-28.0f64).to_radians();
        let (st, ct) = theta.sin_cos();

        let mut data = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let xr = dx * ct + dy * st;
                let yr = -dx * st + dy * ct;
                if (xr / a).powi(2) + (yr / b_ax).powi(2) <= 1.0 {
                    data[y * w + x] = 255;
                }
            }
        }
        let img = Image::from_vec(w, h, data).unwrap();
        let cl = label_connected_components(img.as_view(), Connectivity::C8);
        let blobs = blob_features(&cl, 1);
        assert_eq!(blobs.len(), 1);
        let blob = &blobs[0];
        assert!((blob.semi_major - a as f32).abs() < 0.6);
        assert!((blob.semi_minor - b_ax as f32).abs() < 0.6);
        assert!((blob.elongation - (a / b_ax) as f32).abs() < 0.06);
        assert!(angle_diff_half_turn(blob.orientation, theta as f32) < 0.02);
    }

    #[test]
    fn axis_aligned_and_rotated_rectangles_recover_min_area_rect() {
        let (w, h) = (160usize, 160usize);
        let mut aligned = vec![0u8; w * h];
        for y in 30..50 {
            for x in 20..60 {
                aligned[y * w + x] = 255;
            }
        }
        let cl = label_connected_components(
            Image::from_vec(w, h, aligned).unwrap().as_view(),
            Connectivity::C8,
        );
        let b = &blob_features(&cl, 1)[0];
        assert!((b.min_area_rect.width - 40.0).abs() < 1e-4);
        assert!((b.min_area_rect.height - 20.0).abs() < 1e-4);
        assert!((b.rectangularity - 1.0).abs() < 1e-4);
        assert!((b.solidity - 1.0).abs() < 1e-4);

        let (cx, cy, rw, rh) = (80.0f64, 80.0f64, 60.0f64, 20.0f64);
        let theta = 33.0f64.to_radians();
        let (st, ct) = theta.sin_cos();
        let mut rotated = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let xr = dx * ct + dy * st;
                let yr = -dx * st + dy * ct;
                if xr.abs() <= 0.5 * rw && yr.abs() <= 0.5 * rh {
                    rotated[y * w + x] = 255;
                }
            }
        }
        let cl_rot = label_connected_components(
            Image::from_vec(w, h, rotated).unwrap().as_view(),
            Connectivity::C8,
        );
        let br = &blob_features(&cl_rot, 1)[0];
        assert!((br.min_area_rect.width - rw as f32).abs() < 1.0);
        assert!((br.min_area_rect.height - rh as f32).abs() < 1.0);
        assert!(angle_diff_half_turn(br.min_area_rect.angle, theta as f32) < 0.025);
        assert!(br.rectangularity > 0.94);
    }

    #[test]
    fn degenerate_concave_and_filtering_cases() {
        let (w, h) = (32usize, 32usize);
        let mut data = vec![0u8; w * h];
        // Single isolated pixel.
        data[2 * w + 3] = 255;
        // 1x10 horizontal bar.
        for x in 10..20 {
            data[5 * w + x] = 255;
        }
        // Concave L-shape.
        for y in 12..24 {
            for x in 4..8 {
                data[y * w + x] = 255;
            }
        }
        for y in 20..24 {
            for x in 4..18 {
                data[y * w + x] = 255;
            }
        }
        let cl = label_connected_components(
            Image::from_vec(w, h, data).unwrap().as_view(),
            Connectivity::C4,
        );
        let all = blob_features(&cl, 1);
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].pixel_count, 1);
        assert!((all[0].solidity - 1.0).abs() < 1e-4);
        assert_eq!(all[1].pixel_count, 10);
        assert!((all[1].min_area_rect.width - 10.0).abs() < 1e-4);
        assert!(all[2].solidity < 0.8);

        let filtered = blob_features(&cl, 5);
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].pixel_count, 10);

        let empty =
            label_connected_components(Image::new_fill(8, 8, 0u8).as_view(), Connectivity::C8);
        assert!(blob_features(&empty, 1).is_empty());
    }

    #[test]
    #[should_panic(expected = "label 3 at (x=2, y=1) is outside 0..=num_labels (num_labels = 2)")]
    fn blob_features_names_an_out_of_range_label() {
        let cl = CcLabel {
            label_map: Image::from_vec(3, 2, vec![1u32, 2, 0, 0, 0, 3]).unwrap(),
            num_labels: 2,
        };
        blob_features(&cl, 1);
    }
}
