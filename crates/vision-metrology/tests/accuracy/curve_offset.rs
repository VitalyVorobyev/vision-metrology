//! `Curve::offset` against offsets known in closed form.
//!
//! - **Circle:** a circle of radius 100 px offset by +10, −10 and +40 px (`+` is inwards)
//!   with a round and a miter join, at spacings `h` = 0.5, 1, 2 and 4 px. Each offset is
//!   sampled at its points and three points inside every span, and the error is the
//!   sample's distance from the centre minus the true radius `r − d`.
//! - **Spiral:** the logarithmic spiral of `accuracy/curve.rs` offset by ±10 px with round
//!   joins; the error is each sample's distance from the true spiral minus 10.
//! - **On a plane:** the same two in millimetres, the circle of radius 30 mm offset by
//!   ±5 mm and the spiral by ±3 mm, after projecting to pixels and mapping back with
//!   `Curve::to_plane`. Errors in µm.
//! - **Fold extent:** an ellipse with semi-axes 120 and 60 px, offset inwards by 40 and
//!   50 px: past its smallest radius of curvature (30 px) but not its semi-minor axis. The
//!   offset folds about both ends of the major axis, and the swallowtail closes on the
//!   axis, where `√(a² sin² t + b² cos² t) = d a / b`. The error is each detected end of a
//!   fold's stretch minus the true one, in true arc length along the ellipse, positive
//!   when the stretch is reported longer than it is.

use super::Measured;
use super::curve::{Spiral, camera, cell, pixel_cells, pose};
use std::f64::consts::{PI, TAU};
use vision_metrology::Point2f;
use vision_metrology::curve::{Curve, Join, OffsetConfig, OffsetCurve, OffsetDefectKind};
use vision_metrology::metric::{ImageToPlane, Plane3, plane_to_pixel};

const ROUND: OffsetConfig = OffsetConfig {
    join: Join::Round {
        max_angle: 0.087_266_46, // 5°
    },
};
const MITER: OffsetConfig = OffsetConfig {
    join: Join::Miter { limit: 2.0 },
};

/// Each point, and three points inside every span: `(point, source arc length)`.
fn samples(o: &OffsetCurve) -> Vec<((f64, f64), f64)> {
    let n = o.points.len();
    let mut out = Vec::new();
    for j in 0..o.valid.len() {
        let (p, q) = (o.points[j], o.points[(j + 1) % n]);
        let (sp, sq) = (f64::from(o.source_s[j]), f64::from(o.source_s[(j + 1) % n]));
        let sq = if sq < sp { sp } else { sq };
        for f in [0.0, 0.25, 0.5, 0.75] {
            let x = f64::from(p.x) + f * f64::from(q.x - p.x);
            let y = f64::from(p.y) + f * f64::from(q.y - p.y);
            out.push(((x, y), sp + f * (sq - sp)));
        }
    }
    out
}

fn circle_points(centre: (f64, f64), r: f64, n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            (centre.0 + r * a.cos(), centre.1 + r * a.sin())
        })
        .collect()
}

fn radial_errors(o: &OffsetCurve, centre: (f64, f64), want: f64, unit: f64) -> Vec<f32> {
    assert!(o.is_valid(), "the circle's offset is valid");
    samples(o)
        .iter()
        .map(|&((x, y), _)| (unit * ((x - centre.0).hypot(y - centre.1) - want)) as f32)
        .collect()
}

/// Radial error of the offset of a circle of radius 100 px, in px.
pub(super) fn circle() -> Measured {
    let mut cells = Vec::new();
    for h in [0.5, 1.0, 2.0, 4.0] {
        let (centre, r) = ((300.31, 200.77), 100.0);
        let n = (TAU * r / h).round() as usize;
        let c = Curve::closed(
            circle_points(centre, r, n)
                .into_iter()
                .map(|(x, y)| Point2f::new(x as f32, y as f32))
                .collect(),
        )
        .expect("a circle is a curve");
        for d in [10.0f32, -10.0, 40.0] {
            for cfg in [ROUND, MITER] {
                let o = c.offset(d, &cfg).expect("a valid offset");
                let err = radial_errors(&o, centre, r - f64::from(d), 1.0);
                cells.push(cell("offset_circle", h, &err));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// The distance from `(x, y)` to the spiral, searched within `reach` of arc length `s0`.
fn spiral_distance(spiral: &Spiral, (x, y): (f64, f64), s0: f64, reach: f64) -> f64 {
    let dist = |s: f64| {
        let p = spiral.point(s);
        (p.0 - x).hypot(p.1 - y)
    };
    let (mut lo, mut hi) = ((s0 - reach).max(0.0), (s0 + reach).min(spiral.length()));
    // Golden section: the distance is unimodal this close to the nearest point.
    let g = 0.5 * (5f64.sqrt() - 1.0);
    for _ in 0..80 {
        let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        if dist(a) < dist(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    dist(0.5 * (lo + hi))
}

fn spiral_errors(o: &OffsetCurve, spiral: &Spiral, d: f64, reach: f64, unit: f64) -> Vec<f32> {
    assert!(o.is_valid(), "the spiral's offset is valid");
    samples(o)
        .iter()
        .map(|&(p, s)| (unit * (spiral_distance(spiral, p, s, reach) - d.abs())) as f32)
        .collect()
}

/// Distance of the offset of the spiral from the true spiral, minus 10, in px.
pub(super) fn spiral() -> Measured {
    Measured::worst_of(pixel_cells().into_iter().flat_map(|(h, spiral)| {
        let (_, c) = spiral.sampled(h);
        [10.0f32, -10.0].map(|d| {
            let o = c.offset(d, &ROUND).expect("a valid offset");
            let err = spiral_errors(&o, &spiral, f64::from(d), 4.0 * h + 2.0, 1.0);
            cell("offset_spiral", h, &err)
        })
    }))
}

/// `points` in mm on the plane, through the camera and back with `to_plane`.
fn through_camera(points: &[(f64, f64)], closed: bool) -> Curve {
    let pixels = points
        .iter()
        .map(|&(x, y)| {
            plane_to_pixel(&camera(), &pose(), Point2f::new(x as f32, y as f32))
                .expect("the plane is in front of the camera")
        })
        .collect();
    let image = if closed {
        Curve::closed(pixels)
    } else {
        Curve::open(pixels)
    }
    .expect("the image is a curve");
    image
        .to_plane(&ImageToPlane::calibrated(&camera(), &pose(), &Plane3::xy()))
        .expect("every vertex maps")
}

/// Radial error of the offset of a 30 mm circle mapped onto the plane, in µm.
pub(super) fn plane_circle() -> Measured {
    let mut cells = Vec::new();
    for h in [0.25, 0.5, 1.0] {
        let (centre, r) = ((3.0, -2.0), 30.0);
        let n = (TAU * r / h).round() as usize;
        let c = through_camera(&circle_points(centre, r, n), true);
        for d in [5.0f32, -5.0] {
            let o = c.offset(d, &ROUND).expect("a valid offset");
            let err = radial_errors(&o, centre, r - f64::from(d), 1000.0);
            cells.push(cell("offset_plane_circle", h, &err));
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// Distance of the offset of the spiral mapped onto the plane from the true spiral,
/// minus 3 mm, in µm.
pub(super) fn plane_spiral() -> Measured {
    let spiral = Spiral {
        a: 20.0,
        centre: (3.0, -2.0),
    };
    let mut cells = Vec::new();
    for h in [0.25, 0.5, 1.0] {
        let points: Vec<(f64, f64)> = spiral
            .stations(h)
            .iter()
            .map(|&s| spiral.point(s))
            .collect();
        let c = through_camera(&points, false);
        for d in [3.0f32, -3.0] {
            let o = c.offset(d, &ROUND).expect("a valid offset");
            let err = spiral_errors(&o, &spiral, f64::from(d), 4.0 * h + 1.0, 1000.0);
            cells.push(cell("offset_plane_spiral", h, &err));
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// An ellipse `centre + (a cos t, b sin t)`: its true arc length as a function of `t`, by
/// Simpson's rule on a fine table.
struct Ellipse {
    a: f64,
    b: f64,
    centre: (f64, f64),
    table: Vec<f64>,
}

const TABLE: usize = 1 << 16;

impl Ellipse {
    fn new(a: f64, b: f64, centre: (f64, f64)) -> Self {
        let speed = |t: f64| (a * t.sin()).hypot(b * t.cos());
        let dt = TAU / TABLE as f64;
        let mut table = vec![0.0];
        for i in 0..TABLE {
            let t = i as f64 * dt;
            let step = dt / 6.0 * (speed(t) + 4.0 * speed(t + 0.5 * dt) + speed(t + dt));
            table.push(table[i] + step);
        }
        Self {
            a,
            b,
            centre,
            table,
        }
    }

    /// The true arc length at `t ∈ [0, 2π]`.
    fn s(&self, t: f64) -> f64 {
        let u = t.rem_euclid(TAU) / TAU * TABLE as f64;
        let k = (u.floor() as usize).min(TABLE - 1);
        self.table[k] + (u - k as f64) * (self.table[k + 1] - self.table[k])
    }

    fn length(&self) -> f64 {
        self.table[TABLE]
    }
}

/// Each detected end of a fold's stretch minus the true one, in px of true arc length.
pub(super) fn fold_extent() -> Measured {
    let mut cells = Vec::new();
    for h in [0.5, 1.0, 2.0, 4.0] {
        for offset in [(0.0, 0.0), (0.31, 0.77), (0.5, 0.13)] {
            let e = Ellipse::new(120.0, 60.0, (300.0 + offset.0, 200.0 + offset.1));
            let n = (e.length() / h).round() as usize;
            let ts: Vec<f64> = (0..n).map(|i| TAU * i as f64 / n as f64).collect();
            let c = Curve::closed(
                ts.iter()
                    .map(|&t| {
                        let (x, y) = (e.centre.0 + e.a * t.cos(), e.centre.1 + e.b * t.sin());
                        Point2f::new(x as f32, y as f32)
                    })
                    .collect(),
            )
            .expect("an ellipse is a curve");
            // Polyline arc length to t, by the vertices.
            let mut cum = c.arc_lengths();
            cum.push(c.length());
            let to_t = |s: f32| {
                let k = cum.partition_point(|&v| v <= s).clamp(1, n) - 1;
                let f = f64::from((s - cum[k]) / (cum[k + 1] - cum[k]));
                TAU * (k as f64 + f) / n as f64
            };
            for d in [40.0f64, 50.0] {
                let o = c.offset(d as f32, &ROUND).expect("a valid offset");
                let kinds: Vec<_> = o.defects.iter().map(|x| x.kind).collect();
                assert_eq!(kinds, vec![OffsetDefectKind::Fold; 2], "h {h} d {d}");
                let w = d * e.a / e.b;
                let t_star = ((w * w - e.b * e.b) / (e.a * e.a - e.b * e.b))
                    .sqrt()
                    .asin();
                // Signed along the curve, wrapped to (−L/2, L/2].
                let gap = |got: f32, want: f64| {
                    let g = e.s(to_t(got)) - e.s(want);
                    (g + 0.5 * e.length()).rem_euclid(e.length()) - 0.5 * e.length()
                };
                // The stretch about t = π comes first, then the one across the seam.
                let (far, seam) = (o.defects[0], o.defects[1]);
                let err: Vec<f32> = [
                    -gap(far.s_start, PI - t_star),
                    gap(far.s_end, PI + t_star),
                    -gap(seam.s_start, TAU - t_star),
                    gap(seam.s_end, t_star),
                ]
                .map(|g| g as f32)
                .to_vec();
                cells.push(cell("offset_fold_extent", h, &err));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}
