//! From an image to a pass or fail in millimetres, on a plate of known size.
//!
//! 1. Teach a shape model and the nominal features on an image of a good plate.
//! 2. Locate the plate in a new image.
//! 3. Place the nominal features at the pose found, and measure edge points with calipers.
//! 4. Convert the points to millimetres on the table plane, and fit there.
//! 5. Relate the fits, and check each dimension against its tolerance.
//!
//! The images are drawn from the plate's size through a tilted camera with lens distortion, so
//! the example checks its own numbers. The hole is drilled 0.1 mm too large, and has to fail.
//!
//! ```text
//! cargo run --release -p vision-metrology --example part_dimensions
//! ```

use std::f64::consts::SQRT_2;

use vision_metrology::fit::fit_rect;
use vision_metrology::metric::plane_to_pixel;
use vision_metrology::prelude::*;
use vision_metrology::relate::{
    GapReference, Measured, Tolerance, Verdict, diameter, gap, perpendicularity,
};
use vision_metrology::{Error, Vec3f};

const W: usize = 640;
const H: usize = 480;

/// What the standard deviation of a fit does not cover, for each edge in mm. A caliper
/// reads an edge up to 0.07 px off, 0.014 mm at 0.2 mm per pixel, and any error up to that is as
/// likely as another: 0.014 / √3. The random error of the points is about 0.001 mm.
const ALLOWANCE: f64 = 0.008;

/// A plate, in millimetres from its centre.
struct Plate {
    half_size: (f32, f32),
    hole: (f32, f32),
    hole_radius: f32,
}

const DRAWING: Plate = Plate {
    half_size: (35.0, 22.0),
    hole: (-15.0, 5.0),
    hole_radius: 6.0,
};
/// What is on the table.
const MADE: Plate = Plate {
    half_size: (35.01, 21.99),
    hole: (-15.01, 5.0),
    hole_radius: 6.05,
};

/// The camera, and the pose of the table in front of it.
struct Station {
    camera: CameraModel,
    pose: Pose3,
}

impl Station {
    fn to_mm(&self, pixel: Point2f) -> Option<Point2f> {
        pixel_to_plane(&self.camera, &self.pose, &Plane3::xy(), pixel)
    }

    fn to_pixel(&self, mm: (f32, f32)) -> Point2f {
        plane_to_pixel(&self.camera, &self.pose, Point2f::new(mm.0, mm.1)).expect("in view")
    }

    /// The image of a dark `plate` at `at` (mm) and `angle` on the bright table, with noise.
    fn photograph(&self, plate: &Plate, at: (f32, f32), angle: f32, seed: u32) -> Image<u8> {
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
fn nominal_features(station: &Station) -> MetrologyModel {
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
        model.add(MetrologyObject {
            // 13 px or more apart, and 10 px wide: the calipers share no pixels.
            n_calipers: 12,
            ..MetrologyObject::new(MetrologyShape::Line {
                a: station.to_pixel(a),
                b: station.to_pixel(b),
            })
        });
    }
    let (hole, r) = (DRAWING.hole, DRAWING.hole_radius);
    let center = station.to_pixel(hole);
    model.add(MetrologyObject {
        n_calipers: 16,
        caliper_half_width: 3.0,
        ..MetrologyObject::new(MetrologyShape::Circle {
            center,
            radius: (station.to_pixel((hole.0 + r, hole.1)) - center).norm(),
            arc: None,
        })
    });
    model
}

fn main() -> Result<(), Error> {
    let station = Station {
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
    };

    // 1. Teach, once per part type.
    let reference = station.photograph(&DRAWING, (0.0, 0.0), 0.0, 1);
    let (a, b) = (
        station.to_pixel((-40.0, -27.0)),
        station.to_pixel((40.0, 27.0)),
    );
    let roi = Rect2f {
        x: a.x,
        y: a.y,
        width: b.x - a.x,
        height: b.y - a.y,
    };
    let shape = ShapeModelBuilder::new().build(&reference, roi, &ShapeModelConfig::default())?;
    let mut features = nominal_features(&station);

    // 2. Locate the part that is on the table now.
    let image = station.photograph(&MADE, (3.0, -2.0), 8f32.to_radians(), 2);
    let found = ShapeMatcher::new().find(&image, &shape, &ShapeSearchConfig::default())?;
    let part = found.first().expect("the plate is on the table");
    println!(
        "found at ({:.1}, {:.1}) px, turned by {:.2}°, score {:.2}",
        part.position.x,
        part.position.y,
        part.angle().to_degrees(),
        part.score
    );

    // 3. Measure edge points in the image.
    let measured = features.apply(&image, &part.pose);

    // 4. Convert them to millimetres, and fit there. The radius of the loss and `tol` are lengths too.
    let mut points = Vec::new();
    for object in measured {
        let hits = object?.hits;
        points.push(
            hits.iter()
                .filter_map(|e| station.to_mm(e.p))
                .collect::<Vec<_>>(),
        );
    }
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.06 },
        tol: 2e-5,
        ..FitConfig::default()
    };
    let [right, top, left, bottom, rim] = points.try_into().expect("five features");
    let hole = fit_circle(&rim, &cfg)?;
    let plate = fit_rect([&right, &top, &left, &bottom], &cfg)?;
    let [right, top, left, bottom] = plate.sides;
    let (right, top, left, bottom) = (right?, top?, left?, bottom?);

    // 5. Relate, and check. The number says how far the dimension moves with its edges, where a gap
    // has two independent ones. `true` where the plate that was made is within the tolerance.
    let width = |a: &Fit<Line2f>, b: &Fit<Line2f>| {
        gap(a, b, GapReference::Mean, 0.05).map(|g| g.width.expect("opposite sides").middle)
    };
    let within = |nominal: f64, by: f64| Tolerance {
        lower: Some(nominal - by),
        upper: Some(nominal + by),
    };
    let at_most = |upper: f64| Tolerance {
        lower: None,
        upper: Some(upper),
    };
    // The zone belongs to the whole side, and the calipers stop short of its corners.
    let side = f64::from(2.0 * DRAWING.half_size.1);
    let report = [
        (
            "length",
            width(&right, &left)?,
            70.02,
            within(70.0, 0.05),
            SQRT_2,
            true,
        ),
        (
            "height",
            width(&top, &bottom)?,
            43.98,
            within(44.0, 0.05),
            SQRT_2,
            true,
        ),
        (
            "hole diameter",
            diameter(&hole),
            12.1,
            within(12.0, 0.05),
            2.0,
            false,
        ),
        (
            "hole to left side",
            point_line_distance(&hole, &left),
            20.0,
            within(20.0, 0.05),
            1.0,
            true,
        ),
        (
            "hole to top side",
            point_line_distance(&hole, &top),
            16.99,
            within(17.0, 0.05),
            1.0,
            true,
        ),
        (
            "squareness",
            perpendicularity(&right, &bottom, side)?.zone,
            0.0,
            at_most(0.05),
            SQRT_2,
            true,
        ),
    ];
    println!(
        "\n{:<18} {:>9} {:>8}  {:<9} error, all in mm",
        "", "measured", "sigma", "verdict"
    );
    for (name, value, truth, tolerance, edges, good) in report {
        let sigma = value.sigma.expect("enough points").hypot(edges * ALLOWANCE);
        let value = Measured {
            sigma: Some(sigma),
            ..value
        };
        let verdict = tolerance.check(value, 2.0)?;
        let error = value.value - truth;
        println!(
            "{name:<18} {:>9.4} {sigma:>8.4}  {:<9} {error:+.4}",
            value.value,
            verdict.as_str(),
        );
        assert!(error.abs() < 0.01, "{name} is off by {error:.4} mm");
        assert_eq!(
            verdict,
            if good { Verdict::Pass } else { Verdict::Fail },
            "{name}"
        );
    }
    Ok(())
}
