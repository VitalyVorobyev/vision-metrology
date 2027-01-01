//! A drawn plate of known size under a tilted camera.

use vision_metrology::Vec3f;
use vision_metrology::metric::plane_to_pixel;
use vision_metrology::prelude::*;

const W: usize = 640;
const H: usize = 480;

/// A plate, in millimetres from its centre.
pub struct Plate {
    pub half_size: (f32, f32),
    pub hole: (f32, f32),
    pub hole_radius: f32,
}

pub const DRAWING: Plate = Plate {
    half_size: (35.0, 22.0),
    hole: (-15.0, 5.0),
    hole_radius: 6.0,
};
/// What is on the table.
pub const MADE: Plate = Plate {
    half_size: (35.01, 21.99),
    hole: (-15.01, 5.0),
    hole_radius: 6.05,
};

/// The camera, and the pose of the table in front of it.
pub struct Station {
    camera: CameraModel,
    pose: Pose3,
}

impl Station {
    /// 0.2 mm per pixel, with lens distortion.
    pub fn new() -> Self {
        Self {
            camera: CameraModel {
                intrinsics: PinholeIntrinsics {
                    fx: 2000.0,
                    fy: 2000.0,
                    cx: 320.0,
                    cy: 240.0,
                    skew: 0.0,
                },
                distortion: BrownConrady5 {
                    k1: -0.2,
                    ..Default::default()
                },
            },
            // 400 mm above the table, tilted by 6°.
            pose: Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::new(0.105, 0.0, 0.0)),
        }
    }

    pub fn to_mm(&self, pixel: Point2f) -> Option<Point2f> {
        ImageToPlane::calibrated(&self.camera, &self.pose, &Plane3::xy()).map(pixel)
    }

    pub fn to_pixel(&self, mm: (f32, f32)) -> Point2f {
        plane_to_pixel(&self.camera, &self.pose, Point2f::new(mm.0, mm.1)).expect("in view")
    }

    /// The image of a dark `plate` at `at` (mm) and `angle` on the bright table, with noise.
    pub fn photograph(&self, plate: &Plate, at: (f32, f32), angle: f32, seed: u32) -> Image<u8> {
        const SUB: usize = 4;
        let (sin, cos) = angle.sin_cos();
        let mut random = seed;
        let mut noise = || {
            // Twelve uniform numbers make a nearly normal one, with a deviation of 1.
            let sum: f32 = (0..12)
                .map(|_| {
                    random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (random >> 8) as f32 / (1 << 24) as f32
                })
                .sum();
            sum - 6.0
        };
        let mut data = Vec::with_capacity(W * H);
        for i in 0..W * H {
            let covered = (0..SUB * SUB)
                .filter(|s| {
                    let offset = |k: usize| (k as f32 + 0.5) / SUB as f32 - 0.5;
                    let x = (i % W) as f32 + offset(s % SUB);
                    let y = (i / W) as f32 + offset(s / SUB);
                    let Some(q) = self.to_mm(Point2f::new(x, y)) else {
                        return false;
                    };
                    let (dx, dy) = (q.x - at.0, q.y - at.1);
                    let (u, v) = (cos * dx + sin * dy, cos * dy - sin * dx);
                    u.abs() < plate.half_size.0
                        && v.abs() < plate.half_size.1
                        && (u - plate.hole.0).hypot(v - plate.hole.1) > plate.hole_radius
                })
                .count();
            let level = 190.0 - 150.0 * covered as f32 / (SUB * SUB) as f32;
            data.push((level + 2.0 * noise()).round().clamp(0.0, 255.0) as u8);
        }
        Image::from_vec(W, H, data).expect("the size of the image")
    }
}

/// The four sides of the drawing and its hole, as calipers see them in the reference image.
pub fn nominal_features(station: &Station) -> MetrologyModel {
    let (hx, hy) = DRAWING.half_size;
    // Around the plate from +x to +y, 4 mm clear of the corners: the order `fit_rect` wants.
    let sides = [
        ((hx, 4.0 - hy), (hx, hy - 4.0)),
        ((hx - 4.0, hy), (4.0 - hx, hy)),
        ((-hx, hy - 4.0), (-hx, 4.0 - hy)),
        ((4.0 - hx, -hy), (hx - 4.0, -hy)),
    ];
    let mut model = MetrologyModel::new();
    for (a, b) in sides {
        model
            .add(MetrologyObject {
                // 13 px or more apart, and 10 px wide: the calipers share no pixels.
                n_calipers: 12,
                ..MetrologyObject::new(MetrologyShape::Line {
                    a: station.to_pixel(a),
                    b: station.to_pixel(b),
                })
            })
            .expect("an object that can be measured");
    }
    let (hole, r) = (DRAWING.hole, DRAWING.hole_radius);
    let center = station.to_pixel(hole);
    model
        .add(MetrologyObject {
            n_calipers: 16,
            caliper_half_width: 3.0,
            ..MetrologyObject::new(MetrologyShape::Circle {
                center,
                radius: (station.to_pixel((hole.0 + r, hole.1)) - center).norm(),
                arc: None,
            })
        })
        .expect("an object that can be measured");
    model
}
