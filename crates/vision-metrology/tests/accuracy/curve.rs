//! `curve::Curve` against an analytic curve, at several sampling densities.
//!
//! The fixture is a logarithmic spiral, `r = a·e^{bθ}` with `b = 0.15` over one turn: its
//! arc length, tangent angle and curvature are closed forms, and its curvature falls by a
//! factor of 2.6 along it, so nothing is exact by symmetry. Its vertices are placed on
//! the true curve at a uniform true arc-length spacing `h` and stored in `f32`, noise
//! free: what a row reports is the polyline's own discretisation and the `f32` storage.
//!
//! In pixels the spiral runs from r = 80 to 205 px (844 px long, curvature 0.0124 down to
//! 0.0048 1/px) at `h` = 0.5, 1, 2 and 4 px. Each spacing is one cell per sub-pixel
//! offset of the spiral's centre. Frames use the window `2h`; the normal and curvature
//! rows leave out the vertices within `3h` of an end, where the chord is one-sided.
//!
//! On the plane the same spiral in millimetres (r = 20 to 51 mm) lies on a plane tilted
//! about 30° to a camera with lens distortion, 450 mm away at about 5 px/mm. Its
//! vertices are projected to `f32` pixels at `h` = 0.25, 0.5 and 1 mm and mapped back
//! with `Curve::to_plane`.

use super::{Measured, mean_std};
use nalgebra::{Translation3, UnitQuaternion};
use vision_metrology::curve::Curve;
use vision_metrology::metric::{
    BrownConrady5, CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3, plane_to_pixel,
};
use vision_metrology::{Point2f, Vec2f};

const B: f64 = 0.15;
const TURN: f64 = std::f64::consts::TAU;

/// A logarithmic spiral about `centre`, starting at radius `a`.
#[derive(Clone, Copy)]
pub(super) struct Spiral {
    pub(super) a: f64,
    pub(super) centre: (f64, f64),
}

impl Spiral {
    /// Arc length per unit of `r − a`.
    fn stretch() -> f64 {
        (1.0 + B * B).sqrt() / B
    }

    pub(super) fn length(&self) -> f64 {
        self.a * Self::stretch() * ((B * TURN).exp() - 1.0)
    }

    /// The angle and radius at arc length `s`.
    fn polar(&self, s: f64) -> (f64, f64) {
        let r = self.a + s / Self::stretch();
        ((r / self.a).ln() / B, r)
    }

    pub(super) fn point(&self, s: f64) -> (f64, f64) {
        let (theta, r) = self.polar(s);
        (
            self.centre.0 + r * theta.cos(),
            self.centre.1 + r * theta.sin(),
        )
    }

    /// The unit normal `(−t_y, t_x)` at arc length `s`.
    fn normal(&self, s: f64) -> (f64, f64) {
        let angle = self.polar(s).0 + 1.0f64.atan2(B);
        (-angle.sin(), angle.cos())
    }

    fn curvature(&self, s: f64) -> f64 {
        1.0 / (self.polar(s).1 * (1.0 + B * B).sqrt())
    }

    /// True arc lengths `h` apart, from the start.
    pub(super) fn stations(&self, h: f64) -> Vec<f64> {
        let n = (self.length() / h).floor() as usize;
        (0..=n).map(|i| i as f64 * h).collect()
    }

    pub(super) fn sampled(&self, h: f64) -> (Vec<f64>, Curve) {
        let s = self.stations(h);
        let points = s
            .iter()
            .map(|&s| {
                let (x, y) = self.point(s);
                Point2f::new(x as f32, y as f32)
            })
            .collect();
        (s, Curve::open(points).expect("the spiral is a curve"))
    }
}

/// The pixel cells: every spacing at three sub-pixel offsets of the centre.
pub(super) fn pixel_cells() -> Vec<(f64, Spiral)> {
    let mut cells = Vec::new();
    for h in [0.5, 1.0, 2.0, 4.0] {
        for offset in [(0.0, 0.0), (0.31, 0.77), (0.5, 0.13)] {
            let spiral = Spiral {
                a: 80.0,
                centre: (300.0 + offset.0, 300.0 + offset.1),
            };
            cells.push((h, spiral));
        }
    }
    cells
}

/// One cell's mean and standard deviation, printed under `--nocapture`.
pub(super) fn cell(row: &str, h: f64, err: &[f32]) -> (f32, f32) {
    let (mean, std) = mean_std(err);
    eprintln!(
        "curve {row} h {h}: {mean:+.3e} ± {std:.3e} ({} samples)",
        err.len()
    );
    (mean, std)
}

fn angle_deg(n: Vec2f, truth: (f64, f64)) -> f32 {
    let (x, y) = (f64::from(n.x), f64::from(n.y));
    (truth.0 * y - truth.1 * x)
        .atan2(truth.0 * x + truth.1 * y)
        .to_degrees() as f32
}

/// Vertex arc length minus the true arc length, in px: the chords' shortfall, which
/// accumulates along the curve.
pub(super) fn arc_length() -> Measured {
    Measured::worst_of(pixel_cells().into_iter().map(|(h, spiral)| {
        let (s, curve) = spiral.sampled(h);
        let err: Vec<f32> = curve
            .arc_lengths()
            .iter()
            .zip(&s)
            .map(|(&got, &want)| (f64::from(got) - want) as f32)
            .collect();
        cell("arc_length", h, &err)
    }))
}

/// `at(s)` against the true point at arc length `s`, as a distance in px, every 0.37 px
/// of arc length: the chord's sagitta across the curve and the arc-length shortfall
/// along it.
pub(super) fn position() -> Measured {
    Measured::worst_of(pixel_cells().into_iter().map(|(h, spiral)| {
        let (_, curve) = spiral.sampled(h);
        let steps = (f64::from(curve.length()) / 0.37).floor() as usize;
        let err: Vec<f32> = (0..steps)
            .map(|i| {
                let s = i as f32 * 0.37;
                let got = curve.at(s).expect("s is on the curve").point;
                let want = spiral.point(f64::from(s));
                (f64::from(got.x) - want.0).hypot(f64::from(got.y) - want.1) as f32
            })
            .collect();
        cell("position", h, &err)
    }))
}

/// The interior vertices of one cell: (true arc length, vertex index).
fn interior(s: &[f64]) -> impl Iterator<Item = (f64, usize)> + '_ {
    (3..s.len() - 3).map(|i| (s[i], i))
}

/// The frame normal against the true normal, in degrees, at the window `2h`.
pub(super) fn normal_angle() -> Measured {
    Measured::worst_of(pixel_cells().into_iter().map(|(h, spiral)| {
        let (s, curve) = spiral.sampled(h);
        let frames = curve.frames(2.0 * h as f32).expect("a valid window");
        let err: Vec<f32> = interior(&s)
            .map(|(s, i)| angle_deg(frames.normals[i], spiral.normal(s)))
            .collect();
        cell("normal_angle", h, &err)
    }))
}

/// The frame curvature over the true curvature, minus one, at the window `2h`.
pub(super) fn curvature() -> Measured {
    Measured::worst_of(pixel_cells().into_iter().map(|(h, spiral)| {
        let (s, curve) = spiral.sampled(h);
        let frames = curve.frames(2.0 * h as f32).expect("a valid window");
        let err: Vec<f32> = interior(&s)
            .map(|(s, i)| (f64::from(frames.curvature[i]) / spiral.curvature(s) - 1.0) as f32)
            .collect();
        cell("curvature", h, &err)
    }))
}

// ── on a calibrated plane ────────────────────────────────────────────────

pub(super) fn camera() -> CameraModel {
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 2400.0,
            fy: 2410.0,
            cx: 640.0,
            cy: 512.0,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.15,
            k2: 0.08,
            k3: 0.0,
            p1: 0.001,
            p2: -0.0005,
        },
    }
}

pub(super) fn pose() -> Pose3 {
    Pose3::from_parts(
        Translation3::new(4.0, -6.0, 450.0),
        UnitQuaternion::from_euler_angles(0.45, 0.25, 0.3),
    )
}

/// Per spacing in mm: the true arc lengths, the spiral, and its image mapped back onto
/// the plane.
fn plane_cells() -> Vec<(f64, Vec<f64>, Spiral, Curve)> {
    let spiral = Spiral {
        a: 20.0,
        centre: (3.0, -2.0),
    };
    [0.25, 0.5, 1.0]
        .into_iter()
        .map(|h| {
            let s = spiral.stations(h);
            let pixels = s
                .iter()
                .map(|&s| {
                    let (x, y) = spiral.point(s);
                    plane_to_pixel(&camera(), &pose(), Point2f::new(x as f32, y as f32))
                        .expect("the plane is in front of the camera")
                })
                .collect();
            let image = Curve::open(pixels).expect("the image of the spiral is a curve");
            let mapped = image
                .to_plane(&ImageToPlane::calibrated(&camera(), &pose(), &Plane3::xy()))
                .expect("every vertex maps");
            (h, s, spiral, mapped)
        })
        .collect()
}

/// Mapped vertices against the true plane points, as a distance in µm.
pub(super) fn plane_position() -> Measured {
    Measured::worst_of(plane_cells().into_iter().map(|(h, s, spiral, mapped)| {
        let err: Vec<f32> = mapped
            .points()
            .iter()
            .zip(&s)
            .map(|(p, &s)| {
                let want = spiral.point(s);
                (1000.0 * (f64::from(p.x) - want.0).hypot(f64::from(p.y) - want.1)) as f32
            })
            .collect();
        cell("plane_position", h, &err)
    }))
}

/// The mapped curve's frame normal against the true normal in the plane, in degrees, at
/// the window `2h`.
pub(super) fn plane_normal_angle() -> Measured {
    Measured::worst_of(plane_cells().into_iter().map(|(h, s, spiral, mapped)| {
        let frames = mapped.frames(2.0 * h as f32).expect("a valid window");
        let err: Vec<f32> = interior(&s)
            .map(|(s, i)| angle_deg(frames.normals[i], spiral.normal(s)))
            .collect();
        cell("plane_normal_angle", h, &err)
    }))
}

/// The mapped curve's frame curvature over the true curvature, minus one, at the window
/// `2h`.
pub(super) fn plane_curvature() -> Measured {
    Measured::worst_of(plane_cells().into_iter().map(|(h, s, spiral, mapped)| {
        let frames = mapped.frames(2.0 * h as f32).expect("a valid window");
        let err: Vec<f32> = interior(&s)
            .map(|(s, i)| (f64::from(frames.curvature[i]) / spiral.curvature(s) - 1.0) as f32)
            .collect();
        cell("plane_curvature", h, &err)
    }))
}
