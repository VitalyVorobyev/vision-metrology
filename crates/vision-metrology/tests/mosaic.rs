//! A bird's-eye mosaic of three cameras, composed from `plane_grid_map` and
//! `Map::apply_with_mask` by the rule of ADR 0012, puts every mark where it is on the plane.
//! `examples/birdseye_mosaic.rs` does the same with a real calibration.
#![cfg(feature = "metric")]

use vision_metrology::metric::{
    BrownConrady5, CameraModel, PinholeIntrinsics, Plane3, PlaneGrid, Pose3, pixel_to_plane,
    plane_grid_map, plane_to_pixel,
};
use vision_metrology::warp::Interp;
use vision_metrology::{BorderMode, Image, Point2f};

#[path = "support/shapes.rs"]
mod shapes;
use shapes::smoothstep;

const DARK: f32 = 40.0;
const BRIGHT: f32 = 220.0;
const RADIUS_MM: f32 = 10.0;
/// Dark discs on the plane, mm, seen by the first camera alone, by all three, by the last two
/// and by the last alone.
const DISCS: [(f32, f32); 7] = [
    (-220.0, -60.0),
    (-220.0, 60.0),
    (-30.0, -60.0),
    (30.0, 60.0),
    (140.0, -60.0),
    (220.0, -60.0),
    (220.0, 60.0),
];

fn pattern(p: Point2f) -> f32 {
    let outside = |&(x, y): &(f32, f32)| (p.x - x).hypot(p.y - y) - RADIUS_MM;
    let d = DISCS.iter().map(outside).fold(f32::INFINITY, f32::min);
    BRIGHT + (DARK - BRIGHT) * smoothstep(-1.0, 1.0, -d)
}

/// One pixel per millimetre over the footprint of all three cameras.
const GRID: PlaneGrid = PlaneGrid {
    origin_mm: Point2f::new(-260.0, -140.0),
    mm_per_px: 1.0,
    w: 520,
    h: 280,
};

fn mm(x: usize, y: usize) -> Point2f {
    GRID.origin_mm + vision_metrology::Vec2f::new(x as f32, y as f32) * GRID.mm_per_px
}

#[test]
fn three_camera_mosaic_covers_and_locates_every_fiducial() {
    let camera = CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 900.0,
            fy: 900.0,
            cx: 320.0,
            cy: 240.0,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.06,
            k2: 0.008,
            k3: 0.0,
            p1: 0.0004,
            p2: -0.0002,
        },
    };
    let centre = Point2f::new(320.0, 240.0);
    // The mosaic with the distance of each of its pixels from the centre of its camera's image.
    let mut mosaic = Image::new_fill(GRID.w, GRID.h, (BRIGHT, f32::INFINITY));
    for x_mm in [-80.0, 0.0, 80.0] {
        let pose = Pose3::translation(-x_mm, 0.0, 500.0);
        let raw = Image::from_fn(640, 480, |x, y| {
            let pixel = Point2f::new(x as f32, y as f32);
            let seen = pixel_to_plane(&camera, &pose, &Plane3::xy(), pixel).expect("the plane");
            pattern(seen).round() as u8
        });
        let (mut dst, mut mask) = (vec![0u8; GRID.w * GRID.h], vec![0u8; GRID.w * GRID.h]);
        plane_grid_map(&camera, &pose, &GRID)
            .apply_with_mask(
                &raw,
                &mut dst,
                &mut mask,
                Interp::Bilinear,
                BorderMode::Constant(0),
            )
            .expect("its size");
        for (i, out) in mosaic.data_mut().iter_mut().enumerate() {
            if mask[i] == 255 {
                let at = plane_to_pixel(&camera, &pose, mm(i % GRID.w, i / GRID.w));
                let away = (at.expect("in view") - centre).norm();
                if away < out.1 {
                    *out = (f32::from(dst[i]), away);
                }
            }
        }
    }
    // 25 mm inside the true footprints nothing is missing.
    for (i, out) in mosaic.data().iter().enumerate() {
        let p = mm(i % GRID.w, i / GRID.w);
        assert!(p.x.abs() > 232.0 || p.y.abs() > 108.0 || out.1.is_finite());
    }
    for (x, y) in DISCS {
        let (mut sum, mut at) = (0.0, [0.0, 0.0]);
        for (i, out) in mosaic.data().iter().enumerate() {
            let p = mm(i % GRID.w, i / GRID.w);
            if (p.x - x).abs() < 16.0 && (p.y - y).abs() < 16.0 {
                let w = f64::from(BRIGHT - out.0);
                sum += w;
                at[0] += w * f64::from(p.x - x);
                at[1] += w * f64::from(p.y - y);
            }
        }
        let off = (at[0] / sum).hypot(at[1] / sum);
        assert!(off < 0.02, "({x}, {y}): {off} mm");
    }
}
