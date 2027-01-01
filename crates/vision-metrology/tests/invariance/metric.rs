//! The camera, the plane it looks at, the light sheet and the rig.

use vision_metrology::curve::Curve;
use vision_metrology::laser::{LaserLine, LaserSample, LaserStripe, ScanAxis};
use vision_metrology::metric::*;
use vision_metrology::warp::{Interp, Map};
use vision_metrology::{BorderMode, Isometry3f, Pixel, Point2f, Point3f, Vec3f};

use vision_metrology::metric::rig::{RigPoseConfig, RigPoseEstimator, RigView, ViewShift};

use crate::relations::*;
use crate::scenes::TEXTURE;

#[path = "../rig/fixture.rs"]
mod rig;

/// The camera's distance from the plane, in millimetres.
const FAR: f32 = 512.0;

/// The input of every row: the principal point, the focal lengths as a corner beside it, and
/// four pixels. So a move of the points is a move of the sensor's pixels, camera included.
fn view() -> Vec<Point2f> {
    [
        [320.0, 240.0],
        [1120.0, 1050.0],
        [320.0, 240.0],
        [30.5, 20.25],
        [600.0, 60.0],
        [200.0, 470.0],
    ]
    .map(|p| Point2f::new(p[0], p[1]))
    .to_vec()
}

fn camera(p: &[Point2f]) -> CameraModel {
    let f = p[1] - p[0];
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: f.x.abs(),
            fy: f.y.abs(),
            cx: p[0].x,
            cy: p[0].y,
            skew: 0.0,
        },
        // Tangential terms have an axis of their own: see `tests/lens_model.rs`.
        distortion: BrownConrady5 {
            k1: -0.12,
            k2: 0.02,
            ..Default::default()
        },
    }
}

fn normalized(c: &CameraModel, p: Point2f) -> Point2f {
    let k = &c.intrinsics;
    Point2f::new((p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy)
}
/// Where the camera without its lens sees a normalized point.
fn ideal(c: &CameraModel, x: f64, y: f64) -> Feature {
    let k = &c.intrinsics;
    let at = [
        f64::from(k.cx) + f64::from(k.fx) * x,
        f64::from(k.cy) + f64::from(k.fy) * y,
    ];
    Feature {
        points: vec![at],
        numbers: vec![],
    }
}

fn per_pixel(p: &[Point2f], f: impl Fn(&CameraModel, Point2f) -> Option<Feature>) -> Reading {
    let c = camera(p);
    let Some(all) = p[2..]
        .iter()
        .map(|&q| f(&c, q))
        .collect::<Option<Vec<Feature>>>()
    else {
        return Reading::refused("a pixel without a result");
    };
    if all
        .iter()
        .any(|f| f.points.iter().flatten().any(|v| !v.is_finite()))
    {
        return Reading::refused("not finite");
    }
    Reading::of(all)
}

fn facing() -> Isometry3f {
    Isometry3f::translation(0.0, 0.0, FAR)
}

fn distort(p: &[Point2f], _: f32) -> Reading {
    per_pixel(p, |c, q| {
        Some(Feature::at(distort_pixel(c, normalized(c, q))))
    })
}
fn undistort(p: &[Point2f], _: f32) -> Reading {
    per_pixel(p, |c, q| {
        let n = undistort_pixel(c, q);
        Some(ideal(c, n.x.into(), n.y.into()))
    })
}
fn ray(p: &[Point2f], _: f32) -> Reading {
    per_pixel(p, |c, q| {
        let r = pixel_to_ray(c, q).cast::<f64>();
        Some(ideal(c, r.x / r.z, r.y / r.z))
    })
}
fn on_plane(p: &[Point2f], _: f32) -> Reading {
    per_pixel(p, |c, q| {
        let mm = ImageToPlane::calibrated(c, &facing(), &Plane3::xy()).map(q)?;
        plane_to_pixel(c, &facing(), mm).map(Feature::at)
    })
}
/// The pixels as a curve on the plane, seen again by the camera.
fn curve_on_plane(p: &[Point2f], _: f32) -> Reading {
    let c = camera(p);
    let to_mm = ImageToPlane::calibrated(&c, &facing(), &Plane3::xy());
    let curve = Curve::open(p[2..].to_vec()).and_then(|curve| curve.to_plane(&to_mm));
    curve.map_or_else(Reading::refused, |curve| {
        let seen = |&mm: &Point2f| plane_to_pixel(&c, &facing(), mm).expect("in front");
        Reading::of(curve.points().iter().map(|mm| Feature::at(seen(mm))))
    })
}
fn from_plane(p: &[Point2f], _: f32) -> Reading {
    per_pixel(p, |c, q| {
        let n = normalized(c, q);
        plane_to_pixel(c, &facing(), Point2f::new(n.x * FAR, n.y * FAR)).map(Feature::at)
    })
}
fn homography(p: &[Point2f], _: f32) -> Reading {
    per_pixel(p, |c, q| {
        let n = normalized(c, q);
        let grid = PlaneGrid {
            origin_mm: Point2f::new(-64.0, -64.0),
            mm_per_px: 0.5,
            w: 256,
            h: 256,
        };
        let cell = Point2f::new((n.x * FAR + 64.0) * 2.0, (n.y * FAR + 64.0) * 2.0);
        Some(Feature::at(
            homography_plane_to_image(c, &facing(), &grid) * cell,
        ))
    })
}
fn profile(p: &[Point2f], _: f32) -> Reading {
    let sheet =
        LaserPlane::new(Vec3f::new(0.0, 0.0, -1.0), FAR).expect("a plane before the camera");
    per_pixel(p, |c, q| {
        // The scan index is a whole row, so only `center` can carry a fraction.
        let stripe = LaserStripe::new(q.x, q.x - 2.0, q.x + 2.0, 1.0);
        let sample = LaserSample::new(q.y.max(0.0) as usize, Some(stripe));
        let line = LaserLine::new(ScanAxis::Rows, vec![sample]);
        let lifted =
            laser_line_to_profile(c, &sheet, &line, None, &LaserProfileConfig::default()).ok()?;
        let at = lifted.points().first()?.cast::<f64>();
        Some(ideal(c, at.x / at.z, at.y / at.z))
    })
}

/// The camera subtracts the principal point and adds it back, dividing by the focal length
/// between: up to six roundings of the pixel, and as many for the lens, whose terms are
/// below 1/8 of it.
#[rustfmt::skip]
pub const TABLE: &[OnPoints] = &[
    //        operator                                points run          shift    unit   size     turn     reverse poison
    OnPoints("metric::distort_pixel",                 view, distort,      [Ulps(4), Exact, Exact,  Ulps(4), ROLES,  Exact]),
    OnPoints("metric::undistort_pixel",               view, undistort,    [Ulps(4), Exact, Exact,  Ulps(4), ROLES,  Exact]),
    OnPoints("metric::pixel_to_ray",                  view, ray,          [Ulps(4), Exact, Exact,  Ulps(4), ROLES,  Exact]),
    OnPoints("metric::ImageToPlane::map",             view, on_plane,     [Ulps(8), Exact, Exact,  Ulps(8), ROLES,  Exact]),
    OnPoints("curve::Curve::to_plane",                view, curve_on_plane, [Ulps(8), Exact, Exact, Ulps(8), ROLES,  Exact]),
    OnPoints("metric::plane_to_pixel",                view, from_plane,   [Ulps(4), Exact, Exact,  Ulps(4), ROLES,  Exact]),
    OnPoints("metric::homography_plane_to_image",     view, homography,   [Ulps(8), Exact, Exact,  Ulps(8), ROLES,  Exact]),
    OnPoints("metric::laser_line_to_profile",         view, profile,      [ROWS,    ROWS,  ROWS,   ROWS,    ROLES,  ROWS]),
];
const ROLES: Claim = No("the first two points are the camera");
const ROWS: Claim =
    No("its scan index is a whole row from 0: see `a_stripe_lifts_to_its_own_pixels`");

/// The camera over the texture, 640 px focal length, at the scene's turning centre.
fn over(f: &Frame) -> CameraModel {
    let c = f.at(48.0, 44.0);
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 64.0,
            fy: 64.0,
            cx: c.x,
            cy: c.y,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.12,
            k2: 0.02,
            ..Default::default()
        },
    }
}

const W: usize = 40;
fn read(i: &Raster, f: &Frame, map: &Map, at: impl Fn(f32, f32) -> (f32, f32)) -> Reading {
    let values: Vec<f32> = on_any_depth!(i, |v| {
        let mut dst = vec![Default::default(); map.width() * map.height()];
        let mut mask = vec![0u8; dst.len()];
        map.apply_with_mask(
            v,
            &mut dst,
            &mut mask,
            Interp::Bilinear,
            BorderMode::Constant(Default::default()),
        )
        .expect("its size");
        dst.iter()
            .zip(&mask)
            .map(|(v, &m)| if m > 0 { v.to_f32() } else { f32::NAN })
            .collect()
    });
    Reading::of(
        values
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, &v)| {
                let (x, y) = at((k % map.width()) as f32, (k / map.width()) as f32);
                Feature::at(f.at(x, y)).with(Unit::Level, v)
            }),
    )
}
/// The middle of the undistorted image.
fn flat(i: &Raster, f: &Frame) -> Reading {
    let map = undistort_map(&over(f), i.w, i.h);
    let image = on_any_depth!(i, |v| vision_metrology::Image::from_fn(
        v.width(),
        v.height(),
        |x, y| v.get(x, y).expect("inside").to_f32()
    ));
    let out = map.apply_image(&image, Interp::Bilinear, BorderMode::Constant(0.0));
    let c = f.at(48.0, 44.0);
    Reading::of((0..out.width() * out.height()).filter_map(|k| {
        let p = Point2f::new((k % out.width()) as f32, (k / out.width()) as f32);
        let near = (p - c).amax() <= 20.0;
        near.then(|| Feature::at(p).with(Unit::Level, out.data()[k]))
    }))
}
/// A grid of half pixels on the plane, `W` by `W`, about the camera's axis.
const GRID: PlaneGrid = PlaneGrid {
    origin_mm: Point2f::new(-80.0, -80.0),
    mm_per_px: 4.0,
    w: W,
    h: W,
};
fn birds_eye(i: &Raster, f: &Frame) -> Reading {
    read(i, f, &plane_grid_map(&over(f), &facing(), &GRID), |x, y| {
        (38.0 + 0.5 * x, 34.0 + 0.5 * y)
    })
}

/// The same grid from [`mosaic`], with one camera.
fn one_view(i: &Raster, f: &Frame) -> Reading {
    let cameras = [(over(f), facing())];
    let (values, seen) = on_any_depth!(i, |v| {
        let out = mosaic(&cameras, &[v], &GRID, Default::default()).expect("a mosaic");
        let values: Vec<f32> = out.image.data().iter().map(|v| v.to_f32()).collect();
        (values, out.source)
    });
    Reading::of(
        (values.iter().zip(seen.data()).enumerate())
            .filter(|(_, (_, source))| **source == 0)
            .map(|(k, (&v, _))| {
                let at = f.at(38.0 + 0.5 * (k % W) as f32, 34.0 + 0.5 * (k / W) as f32);
                Feature::at(at).with(Unit::Level, v)
            }),
    )
}

/// A source position is rounded about four times, and the levels read there move with it.
#[rustfmt::skip]
pub const IMAGES: &[OnImage] = &[
    //       operator                     scene     reach run        shift     scale  turn      gain   offset   depth  stride tiny   poison
    OnImage("metric::undistort_map",      &TEXTURE, 18, flat,        [Ulps(4), DRAWN, Ulps(4), Exact, Ulps(2), Exact, Exact, Exact, BLENDED]),
    OnImage("metric::plane_grid_map",     &TEXTURE, 18, birds_eye,   [Ulps(4), DRAWN, AXES,     Exact, Ulps(2), WHOLE, Exact, Exact, BLENDED]),
    OnImage("metric::mosaic",             &TEXTURE, 18, one_view,    [Ulps(4), DRAWN, AXES,     Exact, Ulps(2), WHOLE, Exact, Exact, BLENDED]),
];
const DRAWN: Claim = No("it reads pixels, and the scene is drawn anew at each size");
const AXES: Claim = No("the grid has the plane's axes, which a turned image does not turn");
const WHOLE: Claim = No("the result has the type of the source: a blend is rounded in u8 and u16");
const BLENDED: Claim = No("a pixel that is not finite is blended like any other");

/// Public functions that the tables do not cover, and the tests that do.
pub const NOT_IN_A_TABLE: &[(&str, &str)] = &[
    (
        "metric::ray_plane_intersect",
        "a formula in millimetres: `a_ray_meets_the_plane_at_any_unit`",
    ),
    (
        "metric::fit_line_on_plane",
        "a fit to the points of `metric::ImageToPlane::map`: `accuracy/on_plane.rs`",
    ),
    (
        "metric::fit_circle_on_plane",
        "a fit to the points of `metric::ImageToPlane::map`: `accuracy/on_plane.rs`",
    ),
    (
        "metric::pose_from_matrix",
        "reads a matrix: the unit tests of `metric::pose` and `metric::io::table`",
    ),
    (
        "metric::io::import_rig_extrinsics",
        "reads a document: the unit tests of `metric::io`",
    ),
    (
        "metric::io::import_laser_plane",
        "reads a document: the unit tests of `metric::io`",
    ),
    (
        "metric::io::import_table_calibration",
        "reads a document: the unit tests of `metric::io`",
    ),
    (
        "metric::rig::RigPoseEstimator",
        "works on a sequence: the `rig_*` tests",
    ),
];

#[test]
fn the_table_holds() {
    point_table(TABLE);
    image_table(IMAGES);
}

/// The camera without a lens, so that only the depth decides what is seen.
fn pinhole() -> CameraModel {
    CameraModel {
        distortion: BrownConrady5::default(),
        ..camera(&view())
    }
}

/// From any direction a point of the plane is seen where a pinhole sees it, and only in front
/// of the camera. An oblique view has the plane's horizon in the image, and a grid past it.
#[test]
fn a_plane_is_seen_only_in_front_of_the_camera() {
    let c = pinhole();
    let k = [
        c.intrinsics.fx,
        c.intrinsics.fy,
        c.intrinsics.cx,
        c.intrinsics.cy,
    ]
    .map(f64::from);
    let grid = PlaneGrid {
        origin_mm: Point2f::new(-2000.0, -2000.0),
        mm_per_px: 100.0,
        w: 41,
        h: 41,
    };
    let bright = vision_metrology::Image::new_fill(640, 480, 9u8);
    let (mut seen, mut behind) = (0, 0);
    let mut report = Report::default();
    for tilt in (0..=180).step_by(15) {
        for yaw in (0..360).step_by(40) {
            let turn = |axis, degrees: i32| {
                let radians = (degrees as f32).to_radians();
                nalgebra::UnitQuaternion::from_axis_angle(&axis, radians)
            };
            let rotation = turn(Vec3f::x_axis(), tilt) * turn(Vec3f::z_axis(), yaw);
            let pose = Pose3::from_parts(Vec3f::new(20.0, -10.0, FAR).into(), rotation);
            let pose64 = pose.to_homogeneous().cast::<f64>();
            let map = plane_grid_map(&c, &pose, &grid);
            let (mut dst, mut mask) = (vec![0u8; 41 * 41], vec![0u8; 41 * 41]);
            let border = BorderMode::Constant(0);
            map.apply_with_mask(&bright, &mut dst, &mut mask, Interp::Nearest, border)
                .expect("its size");
            let h = *homography_plane_to_image(&c, &pose, &grid).matrix();
            for (cell, &mask) in mask.iter().enumerate() {
                let (col, row) = ((cell % 41) as f32, (cell / 41) as f32);
                let mm = Point2f::new(col * 100.0 - 2000.0, row * 100.0 - 2000.0);
                let p = pose64 * nalgebra::Vector4::new(f64::from(mm.x), f64::from(mm.y), 0.0, 1.0);
                if p.z.abs() < 1.0 {
                    continue; // The horizon itself: `nothing_is_seen_at_the_camera_centre`.
                }
                let ahead = p.z > 0.0;
                seen += usize::from(ahead);
                behind += usize::from(!ahead);
                let at = [k[0] * p.x / p.z + k[2], k[1] * p.y / p.z + k[3]];
                let in_image =
                    ahead && (0.0..=639.0).contains(&at[0]) && (0.0..=479.0).contains(&at[1]);
                let near_edge = |v: f64, n: f64| (v + 0.5).abs() < 1.0 || (v - n + 0.5).abs() < 1.0;
                let case = format!("tilt {tilt}, yaw {yaw}, {mm:?}");
                let check = |ok: bool, what: String| if ok { Ok(()) } else { Err(what) };
                let pixel = plane_to_pixel(&c, &pose, mm);
                // Four roundings at 2900 mm, magnified by the focal length over the depth,
                // and by the slope of the ray.
                let slope = 1.0 + (p.x / p.z).hypot(p.y / p.z);
                let tol =
                    8.0 * ulp(2900.0) * 810.0 / p.z.abs() * slope + 8.0 * ulp(at[0].hypot(at[1]));
                let right = match pixel {
                    None => !ahead,
                    Some(q) => {
                        ahead && (f64::from(q.x) - at[0]).hypot(f64::from(q.y) - at[1]) <= tol
                    }
                };
                let want = format!("{pixel:?} for {at:?}, ahead: {ahead}, allowed {tol:.1e}");
                report.note("metric::plane_to_pixel", &case, check(right, want));
                if !near_edge(at[0], 640.0) && !near_edge(at[1], 480.0) {
                    let ok = (mask == 255) == in_image;
                    let want = format!("mask {mask} at {at:?}, ahead: {ahead}");
                    report.note("metric::plane_grid_map", &case, check(ok, want));
                }
                let depth = f64::from((h * Vec3f::new(col, row, 1.0)).z);
                let ok = (depth - p.z).abs() < 1e-2;
                let want = format!("depth {depth} instead of {}", p.z);
                report.note("metric::homography_plane_to_image", &case, check(ok, want));
            }
        }
    }
    assert!(
        seen > 10_000 && behind > 10_000,
        "{seen} ahead, {behind} behind"
    );
    report.finish();
}

/// The camera's own centre has no pixel, whichever way the camera looks: its depth is zero up
/// to rounding of either sign.
#[test]
fn nothing_is_seen_at_the_camera_centre() {
    let c = pinhole();
    let bright = vision_metrology::Image::new_fill(640, 480, 9u8);
    let mut report = Report::default();
    for k in 0..200 {
        let k = k as f32;
        let rotation = nalgebra::UnitQuaternion::from_euler_angles(0.7 * k, 1.3 * k, 2.9 * k);
        let centre = Point2f::new(300.0 * (0.31 * k).sin(), 200.0 * (0.17 * k).cos());
        // Rounded once, as a calibration gives it, so the depth does not cancel exactly.
        let at = nalgebra::Vector3::new(centre.x, centre.y, 0.0).cast::<f64>();
        let shift = -(rotation.to_rotation_matrix().matrix().cast::<f64>() * at);
        let shift = Vec3f::new(shift.x as f32, shift.y as f32, shift.z as f32);
        let pose = Pose3::from_parts(shift.into(), rotation);
        let result = match plane_to_pixel(&c, &pose, centre) {
            None => Ok(()),
            Some(p) => Err(format!("seen at {p:?}")),
        };
        report.note("metric::plane_to_pixel", &format!("pose {k}"), result);
        let grid = PlaneGrid {
            origin_mm: centre,
            mm_per_px: 1.0,
            w: 1,
            h: 1,
        };
        let (mut dst, mut mask) = ([0u8], [0u8]);
        plane_grid_map(&c, &pose, &grid)
            .apply_with_mask(
                &bright,
                &mut dst,
                &mut mask,
                Interp::Nearest,
                BorderMode::Constant(0),
            )
            .expect("its size");
        let result = if mask == [0] {
            Ok(())
        } else {
            Err("seen".into())
        };
        report.note("metric::plane_grid_map", &format!("pose {k}"), result);
    }
    report.finish();
}

#[test]
fn a_ray_meets_the_plane_at_any_unit() {
    let dir = Vec3f::new(0.25, -0.5, 1.0);
    for exponent in -10..=10 {
        let u = 2f32.powi(exponent);
        let plane = Plane3 {
            n: Vec3f::new(0.0, 0.0, 1.0),
            d: -8.0 * u,
        };
        let hit = ray_plane_intersect(Point3f::new(u, 0.0, 0.0), dir, &plane);
        assert_eq!(
            hit,
            Some(Point3f::new(3.0 * u, -4.0 * u, 8.0 * u)),
            "in units of 2^{exponent}"
        );
        assert_eq!(
            ray_plane_intersect(Point3f::new(u, 0.0, 9.0 * u), dir, &plane),
            None,
            "a plane behind"
        );
    }
    for bad in [f32::NAN, f32::INFINITY] {
        let plane = Plane3 {
            n: Vec3f::new(0.0, 0.0, 1.0),
            d: bad,
        };
        let hit = ray_plane_intersect(Point3f::origin(), dir, &plane);
        assert!(
            hit.is_none_or(|p| !p.x.is_finite() || !p.z.is_finite()),
            "d = {bad}: {hit:?}"
        );
    }
}

#[test]
fn a_stripe_lifts_to_its_own_pixels() {
    let c = camera(&view());
    let sheet = LaserPlane::new(Vec3f::new(0.3, 0.1, -1.0), FAR).expect("before the camera");
    for (axis, swap) in [
        (ScanAxis::Rows, false),
        (
            ScanAxis::Cols {
                access: vision_metrology::laser::ColAccess::Gather,
            },
            true,
        ),
    ] {
        let stripe = LaserStripe::new(300.25, 298.0, 302.0, 1.0);
        let sample = |scan_i: usize| LaserSample::new(scan_i, Some(stripe));
        let line = LaserLine::new(axis, (0..480).step_by(40).map(sample).collect());
        let lifted = laser_line_to_profile(&c, &sheet, &line, None, &LaserProfileConfig::default())
            .expect("valid");
        for (s, p) in line.samples.iter().zip(lifted.points()) {
            let back = distort_pixel(&c, Point2f::new(p.x / p.z, p.y / p.z));
            let want = if swap {
                Point2f::new(s.scan_i as f32, 300.25)
            } else {
                Point2f::new(300.25, s.scan_i as f32)
            };
            // Lens and sheet are solved in f32 or better: eight steps at 480 px.
            assert!(
                f64::from((back - want).norm()) <= 8.0 * ulp(480.0),
                "{want:?} came back as {back:?}"
            );
        }
    }
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                                   run                                              NaN    +inf   −1
    Setting("LaserProfileConfig::min_incidence",       grazing,                                         [Exact, Exact, Exact]),
    Setting("LaserSample::center",                     lifted,                                          [Exact, Exact, No("a stripe may lie left of the image")]),
    Setting("LaserPlane::new offset",                  |v| sheet(LaserPlane::new(Vec3f::z(), v)),       [Exact, Exact, No("the sign is the normal's to choose")]),
    Setting("LaserPlane::new normal",                  |v| sheet(LaserPlane::new(Vec3f::new(0.0, v, 1.0), 5.0)), [Exact, Exact, No("a direction has a sign")]),
];
fn grazing(v: f32) -> Reading {
    let sheet = LaserPlane::new(Vec3f::new(0.0, 0.0, -1.0), FAR).expect("valid");
    let line = LaserLine::new(ScanAxis::Rows, vec![]);
    laser_line_to_profile(
        &camera(&view()),
        &sheet,
        &line,
        None,
        &LaserProfileConfig { min_incidence: v },
    )
    .map_or_else(Reading::refused, |_| Reading::of([Feature::default()]))
}
fn lifted(center: f32) -> Reading {
    let sheet = LaserPlane::new(Vec3f::new(0.0, 0.0, -1.0), FAR).expect("valid");
    let sample = LaserSample::new(100, Some(LaserStripe::new(center, 0.0, 0.0, 1.0)));
    let line = LaserLine::new(ScanAxis::Rows, vec![sample]);
    laser_line_to_profile(
        &camera(&view()),
        &sheet,
        &line,
        None,
        &LaserProfileConfig::default(),
    )
    .map_or_else(Reading::refused, |l| {
        Reading::of(
            l.points()
                .iter()
                .map(|p| Feature::at(Point2f::new(p.x, p.y))),
        )
    })
}
fn sheet(p: Result<LaserPlane, vision_metrology::Error>) -> Reading {
    p.map_or_else(Reading::refused, |p| {
        Reading::of([Feature::default().with(Unit::Plain, p.offset())])
    })
}

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

/// The increments `(tx, ty, θ)` that three views see.
fn increments(views: &[RigView], shifts: &[Option<ViewShift>]) -> Vec<[f32; 3]> {
    let found = RigPoseEstimator::new()
        .estimate(views, shifts, &RigPoseConfig::default())
        .expect("three good views");
    found
        .frames
        .iter()
        .map(|f| {
            [
                f.increment.translation.x,
                f.increment.translation.y,
                f.increment.rotation.angle(),
            ]
        })
        .collect()
}

/// The same views in another order see the same motion.
#[test]
fn rig_views_come_in_any_order() {
    let (views, shifts) = (rig::views(3), rig::shifts(3, &rig::increments(20), 0.05, 7));
    let order = [2usize, 0, 1];
    let turned_views: Vec<RigView> = order.iter().map(|&v| views[v]).collect();
    let turned: Vec<_> = shifts
        .chunks(3)
        .flat_map(|step| order.map(|v| step[v]))
        .collect();
    for (a, b) in increments(&views, &shifts)
        .iter()
        .zip(increments(&turned_views, &turned))
    {
        for (a, b) in a.iter().zip(b) {
            // The solve stops at an update of 1e-7 mm, and the result is stored in f32.
            assert!((a - b).abs() <= 1e-6, "{a} and {b}");
        }
    }
}

/// A shift that is not finite is one view less, not a wrong pose.
#[test]
fn rig_with_a_shift_that_is_not_finite() {
    let truth = rig::increments(20);
    for bad in [f32::NAN, f32::INFINITY, f32::MAX] {
        let mut shifts = rig::shifts(3, &truth, 0.0, 7);
        shifts[31].as_mut().expect("a shift").d_px.x = bad;
        let found = increments(&rig::views(3), &shifts);
        for (k, (inc, truth)) in found.iter().skip(1).zip(&truth).enumerate() {
            let off = (f64::from(inc[0]) - truth.tx).hypot(f64::from(inc[1]) - truth.ty);
            // The shifts are rounded to f32 at 8 px and 20 px per mm.
            assert!(off < 1e-4, "{bad}: step {k} is off by {off} mm");
        }
    }
}
