//! The lens model where a distorted view stops being one-to-one, against an independent
//! `f64` Brown–Conrady model.
//!
//! The radial-only truths are bisections of the scalar radius equation. With tangential
//! terms, an answer is checked by its residual and by walking the straight segment from the
//! centre to it: the smallest eigenvalue of the model's Jacobian must stay positive.

use vision_metrology::curve::Curve;
use vision_metrology::laser::{LaserLine, LaserSample, LaserStripe, ScanAxis};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, LaserPlane, LaserProfileConfig, LaserProfileReject,
    PinholeIntrinsics, Plane3, PlaneGrid, Pose3, distort_pixel, io::import_table_calibration,
    laser_line_to_profile, pixel_to_plane, pixel_to_ray, plane_grid_map, plane_to_pixel,
    undistort_map, undistort_pixel,
};
use vision_metrology::warp::{Interp, Map};
use vision_metrology::{BorderMode, Image, Point2f, Vec3f};

const W: usize = 1280;
const H: usize = 1024;

fn camera(f: f32, k: [f32; 3], p: [f32; 2]) -> CameraModel {
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: f,
            fy: f,
            cx: 639.5,
            cy: 511.5,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: k[0],
            k2: k[1],
            k3: k[2],
            p1: p[0],
            p2: p[1],
        },
    }
}

/// The distorted point and the smallest eigenvalue of the Jacobian there.
fn model(cam: &CameraModel, x: f64, y: f64) -> ((f64, f64), f64) {
    let d = &cam.distortion;
    let [k1, k2, k3, p1, p2] = [d.k1, d.k2, d.k3, d.p1, d.p2].map(f64::from);
    let s = x * x + y * y;
    let radial = 1.0 + k1 * s + k2 * s * s + k3 * s * s * s;
    let slope = 2.0 * (k1 + 2.0 * k2 * s + 3.0 * k3 * s * s);
    let at = (
        x * radial + 2.0 * p1 * x * y + p2 * (s + 2.0 * x * x),
        y * radial + p1 * (s + 2.0 * y * y) + 2.0 * p2 * x * y,
    );
    let a = radial + slope * x * x + 2.0 * p1 * y + 6.0 * p2 * x;
    let b = slope * x * y + 2.0 * p1 * x + 2.0 * p2 * y;
    let c = radial + slope * y * y + 6.0 * p1 * y + 2.0 * p2 * x;
    (
        at,
        0.5 * (a + c) - (0.25 * (a - c) * (a - c) + b * b).sqrt(),
    )
}

fn to_pixel(cam: &CameraModel, (x, y): (f64, f64)) -> (f64, f64) {
    let i = &cam.intrinsics;
    (
        i.fx as f64 * x + i.skew as f64 * y + i.cx as f64,
        i.fy as f64 * y + i.cy as f64,
    )
}

/// No fold on the straight way from the centre to `(x, y)`.
fn connected(cam: &CameraModel, x: f64, y: f64) -> bool {
    (0..=400).all(|i| {
        let t = i as f64 / 400.0;
        model(cam, t * x, t * y).1 > 0.0
    })
}

/// The radius that a radial lens images at `rd`, by bisection below `fold`.
fn radius(cam: &CameraModel, rd: f64, fold: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, fold);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if model(cam, m, 0.0).0.0 < rd {
            lo = m;
        } else {
            hi = m;
        }
    }
    0.5 * (lo + hi)
}

/// A strong barrel lens whose distortion is monotonic: every pixel has an answer.
#[test]
fn every_pixel_of_a_strong_barrel_lens_lands_where_the_model_says() {
    let pose = Pose3::translation(0.0, 0.0, 500.0);
    for f in [600.0f32, 650.0, 700.0, 800.0] {
        let cam = camera(f, [-0.35, 0.12, 0.0], [0.0; 2]);
        let (mut off, mut worst) = (0, (0.0f64, Point2f::origin()));
        for y in (0..H).step_by(8) {
            for x in (0..W).step_by(8) {
                let (u, v) = ((x as f64 - 639.5) / f as f64, (y as f64 - 511.5) / f as f64);
                let rd = u.hypot(v);
                let scale = 500.0 * radius(&cam, rd, 10.0) / rd;
                let px = Point2f::new(x as f32, y as f32);
                let p = pixel_to_plane(&cam, &pose, &Plane3::xy(), px).expect("an answer");
                let err = (p.x as f64 - scale * u).hypot(p.y as f64 - scale * v);
                off += (err > 1e-3) as usize;
                if err.is_nan() || err > worst.0 {
                    worst = (err, px);
                }
            }
        }
        assert_eq!(off, 0, "f = {f}: worst {} mm at {}", worst.0, worst.1);
    }
}

/// Lenses that fold inside the image: a pixel within the rim has the answer on the
/// centre's branch, a pixel outside has none.
#[test]
fn a_pixel_beyond_the_rim_of_the_view_has_no_answer() {
    // The third one unfolds again: far directions reach the pixels a second time.
    for k in [[-0.35, 0.0, 0.0], [-0.2, 0.0, -0.3], [-0.9, 0.35, 0.0]] {
        let cam = camera(600.0, k, [0.0; 2]);
        let fold = (1..)
            .map(|i| i as f64 * 1e-6)
            .find(|&r| model(&cam, r, 0.0).1 <= 0.0)
            .unwrap();
        let rim = model(&cam, fold, 0.0).0.0;
        let (mut inside, mut outside) = (0, 0);
        for y in (0..H).step_by(8) {
            for x in (0..W).step_by(8) {
                let px = Point2f::new(x as f32, y as f32);
                let rd = (x as f64 - 639.5).hypot(y as f64 - 511.5) / 600.0;
                let got = undistort_pixel(&cam, px);
                if rd < rim * 0.9999 {
                    inside += 1;
                    let err = (got.x as f64).hypot(got.y as f64) - radius(&cam, rd, fold);
                    assert!(err.abs() < 1e-6, "k {k:?} at {px}: {err}");
                } else if rd > rim * 1.0001 {
                    outside += 1;
                    assert!(got.x.is_nan() && got.y.is_nan(), "k {k:?} at {px}: {got}");
                    let pose = Pose3::translation(0.0, 0.0, 500.0);
                    assert_eq!(pixel_to_plane(&cam, &pose, &Plane3::xy(), px), None);
                    assert!(pixel_to_ray(&cam, px).x.is_nan());
                }
            }
        }
        assert!(inside > 1000 && outside > 1000, "{inside} / {outside}");
    }
}

/// Tangential terms, mild to far beyond any real lens, with and without a radial fold.
#[test]
fn decentred_lenses_are_inverted_on_the_branch_of_the_centre() {
    let ks = [
        [0.0, 0.0, 0.0],
        [-0.35, 0.12, 0.0],
        [-0.35, 0.0, 0.0],
        [0.2, -0.3, 0.0],
        [-0.3, 0.2, -0.1],
        [0.3, 0.1, 0.05],
    ];
    let ps = [[0.001, -0.0005], [0.01, 0.01], [-0.05, 0.03], [0.0, 0.12]];
    for k in ks {
        for p in ps {
            let cam = camera(600.0, k, p);
            // Forward from directions that are visible for certain: each comes back.
            for i in 0..24 {
                let (sn, cs) = (i as f64 / 24.0 * std::f64::consts::TAU).sin_cos();
                for r in (1..=12).map(|r| r as f64 * 0.1) {
                    if (0..=200).any(|j| {
                        let t = (r + 0.05) * j as f64 / 200.0;
                        (0..90).any(|a| {
                            let (s, c) = (a as f64 / 90.0 * std::f64::consts::TAU).sin_cos();
                            model(&cam, t * c, t * s).1 <= 0.15
                        })
                    }) {
                        break;
                    }
                    let (u, v) = to_pixel(&cam, model(&cam, r * cs, r * sn).0);
                    let got = undistort_pixel(&cam, Point2f::new(u as f32, v as f32));
                    let err = (got.x as f64 - r * cs).hypot(got.y as f64 - r * sn);
                    assert!(err < 2e-6, "k {k:?} p {p:?} r {r}: off by {err}");
                }
            }
            // Backward from every pixel: an answer solves the model and is connected.
            for y in (0..H).step_by(32) {
                for x in (0..W).step_by(32) {
                    let px = Point2f::new(x as f32, y as f32);
                    let got = undistort_pixel(&cam, px);
                    if got.x.is_nan() {
                        continue;
                    }
                    let (gx, gy) = (got.x as f64, got.y as f64);
                    let back = to_pixel(&cam, model(&cam, gx, gy).0);
                    let err = (back.0 - x as f64).hypot(back.1 - y as f64);
                    assert!(err < 1e-3, "k {k:?} p {p:?} at {px}: {err} px");
                    assert!(
                        connected(&cam, gx * 0.9999, gy * 0.9999),
                        "k {k:?} p {p:?} {px}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_degenerate_pixel_or_lens_has_no_answer_and_returns() {
    let cam = camera(600.0, [-0.35, 0.12, 0.0], [0.001, 0.0]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for px in [Point2f::new(bad, 3.0), Point2f::new(3.0, bad)] {
            let got = undistort_pixel(&cam, px);
            assert!(got.x.is_nan() && got.y.is_nan(), "{px}: {got}");
        }
    }
    let px = Point2f::new(3.0, 5.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            undistort_pixel(&camera(600.0, [bad, 0.0, 0.0], [0.0; 2]), px)
                .x
                .is_nan()
        );
        assert!(
            undistort_pixel(&camera(600.0, [0.0; 3], [bad, 0.0]), px)
                .x
                .is_nan()
        );
    }
    assert!(
        undistort_pixel(&camera(f32::NAN, [0.0; 3], [0.0; 2]), px)
            .x
            .is_nan()
    );
    assert!(
        undistort_pixel(&camera(0.0, [0.0; 3], [0.0; 2]), px)
            .x
            .is_nan()
    );
    // Also at the principal point, where a finite lens needs no step.
    let centre = Point2f::new(639.5, 511.5);
    for bad in [f32::NAN, f32::INFINITY] {
        for i in 0..5 {
            let mut c = [0.0; 5];
            c[i] = bad;
            let cam = camera(600.0, [c[0], c[1], c[2]], [c[3], c[4]]);
            assert!(undistort_pixel(&cam, centre).x.is_nan(), "{bad} in {i}");
        }
        let cam = camera(bad, [0.0; 3], [0.0; 2]);
        assert!(
            undistort_pixel(&cam, centre).x.is_nan(),
            "focal length {bad}"
        );
    }
    // Absurd but finite numbers end too.
    for k in [1e30f32, -1e30, f32::MAX, f32::MIN] {
        for p in [0.0, k] {
            let _ = undistort_pixel(&camera(600.0, [k, k, k], [p, p]), px);
            let _ = undistort_pixel(&camera(1e-30, [k, -k, k], [p, p]), px);
        }
    }
}

/// The principal point and a camera without distortion are exact.
#[test]
fn a_lens_without_distortion_is_the_pinhole() {
    let mut cam = camera(700.0, [0.0; 3], [0.0; 2]);
    cam.intrinsics.skew = 5.0;
    cam.intrinsics.fy = 690.0;
    for (x, y) in [
        (0.0f32, 0.0f32),
        (1279.0, 3.0),
        (639.5, 511.5),
        (-4000.0, 9000.0),
    ] {
        let v = (y as f64 - 511.5) / 690.0;
        let u = (x as f64 - 639.5 - 5.0 * v) / 700.0;
        let got = undistort_pixel(&cam, Point2f::new(x, y));
        assert_eq!((got.x, got.y), (u as f32, v as f32));
    }
    let cam = camera(700.0, [-0.3, 0.1, 0.0], [0.001, 0.002]);
    let centre = Point2f::new(639.5, 511.5);
    assert_eq!(undistort_pixel(&cam, centre), Point2f::origin());
    assert_eq!(distort_pixel(&cam, Point2f::origin()), centre);
}

/// The callers report a pixel without an answer in their own way of saying "none".
#[test]
fn curves_and_laser_profiles_refuse_a_pixel_beyond_the_rim() {
    let cam = camera(600.0, [-0.35, 0.0, 0.0], [0.0; 2]);
    let pose = Pose3::translation(0.0, 0.0, 500.0);
    let seen = [Point2f::new(600.0, 500.0), Point2f::new(700.0, 500.0)];
    let beyond = Point2f::new(1279.0, 1000.0);
    let curve = |pts: &[Point2f]| {
        Curve::open(pts.to_vec())
            .unwrap()
            .to_plane(&cam, &pose, &Plane3::xy())
    };
    assert!(curve(&seen).is_ok());
    assert!(curve(&[seen[0], seen[1], beyond]).is_err());

    let sheet = LaserPlane::new(Vec3f::new(1.0, 0.0, 1.0), -500.0).unwrap();
    let sample = |scan_i, center| LaserSample {
        scan_i,
        stripe: Some(LaserStripe {
            center,
            width: 3.0,
            score: 1.0,
            left: center - 1.5,
            right: center + 1.5,
        }),
    };
    let line = LaserLine {
        axis: ScanAxis::Rows,
        samples: vec![sample(500, 600.0), sample(1000, 1279.0)],
        points: Vec::new(),
    };
    let cfg = LaserProfileConfig::default();
    let profile = laser_line_to_profile(&cam, &sheet, &line, None, &cfg).unwrap();
    assert!(profile.samples()[0].outcome.is_ok());
    assert_eq!(profile.points().len(), 1);
    let why = profile.samples()[1].outcome;
    assert_eq!(format!("{why:?}"), "Err(OutsideLensView)");
    assert_ne!(why, Err(LaserProfileReject::GrazingRay));
}

/// Lenses that fold at a direction the tests below reach, some with tangential terms and
/// some unfolding again further out.
/// A lens with tangential terms whose first fold is at r = 4.88.
fn far_fold() -> CameraModel {
    camera(
        600.0,
        [-0.4999103, 0.12847516, -0.003479971],
        [0.009747626, -0.006921391],
    )
}

fn folding() -> Vec<CameraModel> {
    let table = include_bytes!("fixtures/table_calibration.json");
    let mut cams = vec![import_table_calibration(table).unwrap()[0].0];
    for k in [[-0.35, 0.0, 0.0], [-0.2, 0.0, -0.3], [-0.9, 0.35, 0.0]] {
        for p in [[0.0, 0.0], [0.002, -0.001], [-0.01, 0.01]] {
            cams.push(camera(600.0, k, p));
        }
    }
    // Tangential terms with a fold far from r = 1.
    cams.push(far_fold());
    cams.push(camera(600.0, [0.0; 3], [0.35, 0.0]));
    cams
}

/// The nearest fold in any direction, by walking outwards.
fn first_fold(cam: &CameraModel) -> f64 {
    let folds = |r: f64| {
        (0..72).any(|a| {
            let (s, c) = (a as f64 / 72.0 * std::f64::consts::TAU).sin_cos();
            model(cam, r * c, r * s).1 <= 0.0
        })
    };
    (1..100_000)
        .map(|i| i as f64 * 1e-4)
        .find(|&r| folds(r))
        .unwrap()
}

#[test]
fn a_direction_past_the_fold_is_not_visible() {
    let pose = Pose3::translation(0.0, 0.0, 276.0);
    for cam in folding() {
        let fold = first_fold(&cam);
        for i in 0..36 {
            let (sn, cs) = (i as f64 / 36.0 * std::f64::consts::TAU).sin_cos();
            for step in 1..=400 {
                let r = step as f64 * 0.02 * fold;
                let at = Point2f::new((276.0 * r * cs) as f32, (276.0 * r * sn) as f32);
                let got = plane_to_pixel(&cam, &pose, at);
                if r < 0.9998 * fold {
                    let want = to_pixel(&cam, model(&cam, r * cs, r * sn).0);
                    let px = got.expect("visible");
                    let err = (px.x as f64 - want.0).hypot(px.y as f64 - want.1);
                    assert!(err < 2e-2, "{:?} at r = {r}: {err} px", cam.distortion);
                } else if r > 1.0001 * fold {
                    // A single direction may fold a little later than the first one.
                    let lone = connected(&cam, r * cs, r * sn);
                    assert!(
                        lone || got.is_none(),
                        "{:?} at r = {r}: {got:?}",
                        cam.distortion
                    );
                    let n = Point2f::new((r * cs) as f32, (r * sn) as f32);
                    assert!(lone || distort_pixel(&cam, n).x.is_nan());
                }
            }
        }
    }
}

/// The value and validity of a map over a source whose every pixel is valid.
fn mask_of(map: &Map, w: usize, h: usize) -> Vec<u8> {
    let src = Image::<u8>::new_fill(w, h, 200);
    let n = map.width() * map.height();
    let (mut dst, mut mask) = (vec![0u8; n], vec![0u8; n]);
    map.apply_with_mask(
        &src,
        &mut dst,
        &mut mask,
        Interp::Bilinear,
        BorderMode::Constant(0),
    )
    .unwrap();
    for (d, m) in dst.iter().zip(&mask) {
        assert_eq!(*d == 200, *m == 255);
    }
    mask
}

#[test]
fn whole_image_maps_leave_directions_past_the_fold_empty() {
    let pose = Pose3::translation(0.0, 0.0, 276.0);
    for cam in folding() {
        let fold = first_fold(&cam);
        let inside = |(u, v): (f64, f64)| {
            u > 0.01 && v > 0.01 && u < (W - 1) as f64 - 0.01 && v < (H - 1) as f64 - 0.01
        };
        let n = 161usize;
        let check = |mask: &[u8], direction: &dyn Fn(usize, usize) -> (f64, f64)| {
            let (mut seen, mut hidden) = (0, 0);
            for (i, &m) in mask.iter().enumerate() {
                let (x, y) = direction(i % n, i / n);
                let r = x.hypot(y);
                let lands = inside(to_pixel(&cam, model(&cam, x, y).0));
                if r < 0.999 * fold && lands {
                    seen += 1;
                    assert_eq!(m, 255, "{:?} at r = {r}", cam.distortion);
                } else if r > 1.001 * fold && lands {
                    hidden += 1;
                    assert_eq!(m, 0, "{:?} at r = {r}", cam.distortion);
                }
            }
            assert!(
                seen > 20 && hidden > 10,
                "{:?}: {seen}, {hidden}",
                cam.distortion
            );
        };

        // Out to three times the fold, where each of these lenses is back in the image.
        let reach = 3.0 * fold;
        let mm_per_px = (2.0 * reach * 276.0 / (n - 1) as f64) as f32;
        let start = -((n - 1) as f32) / 2.0 * mm_per_px;
        let grid = PlaneGrid {
            origin_mm: Point2f::new(start, start),
            mm_per_px,
            w: n,
            h: n,
        };
        let map = plane_grid_map(&cam, &pose, &grid);
        check(&mask_of(&map, W, H), &|c, r| {
            let mm = |i: usize| (start as f64 + i as f64 * mm_per_px as f64) / 276.0;
            (mm(c), mm(r))
        });

        // `undistort_map` shares one set of intrinsics between both images, so a short focal
        // length brings the fold into a small destination.
        let mut small = cam;
        small.intrinsics.fx = ((n - 1) as f64 / 2.0 / reach) as f32;
        small.intrinsics.fy = small.intrinsics.fx;
        small.intrinsics.cx = (n - 1) as f32 / 2.0;
        small.intrinsics.cy = small.intrinsics.cx;
        let mask = mask_of(&undistort_map(&small, n, n), n, n);
        for (i, &m) in mask.iter().enumerate() {
            let at = |v: usize| (v as f64 - (n - 1) as f64 / 2.0) / small.intrinsics.fx as f64;
            if at(i % n).hypot(at(i / n)) > 1.001 * fold {
                assert_eq!(m, 0, "{:?} at {i}", cam.distortion);
            }
        }
        assert_eq!(mask[n * n / 2], 255);
    }
}

/// Tangential terms do not cost any of the image: a lens that folds far outside answers at
/// every pixel, and a purely tangential one at its centre.
#[test]
fn tangential_terms_leave_the_image_before_the_fold_whole() {
    let cam = far_fold();
    let refused = (0..H)
        .step_by(8)
        .flat_map(|y| (0..W).step_by(8).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let px = Point2f::new(x as f32, y as f32);
            let n = undistort_pixel(&cam, px);
            let back = distort_pixel(&cam, n);
            let off = (back - px).norm();
            off.is_nan() || off > 1e-2
        })
        .count();
    assert_eq!(refused, 0);

    let cam = camera(100_000.0, [0.0; 3], [0.35, 0.0]);
    let centre = undistort_pixel(&cam, Point2f::new(639.5, 511.5));
    assert_eq!((centre.x, centre.y), (0.0, 0.0));
    assert!(undistort_pixel(&cam, Point2f::new(0.0, 0.0)).x.is_finite());
}

/// Without a fold nothing moves: the forward model gives the bits of its `f32` formula.
#[test]
fn a_monotonic_lens_projects_bit_for_bit_as_the_formula() {
    for (k, p) in [
        ([0.0; 3], [0.0; 2]),
        ([-0.35, 0.12, 0.0], [0.0; 2]),
        ([0.2, 0.1, 0.05], [0.0; 2]),
        ([-0.15, 0.05, 0.0], [5e-4, -4e-4]),
        ([-0.3, 0.2, 0.01], [0.0; 2]),
        // Its margin touches zero nowhere, but only just: 9 k1² < 20 k2.
        ([-0.4, 0.0721, 0.0], [0.0; 2]),
    ] {
        let cam = camera(600.0, k, p);
        let d = &cam.distortion;
        for iy in -40..=40 {
            for ix in -40..=40 {
                let (x, y) = (ix as f32 * 0.05, iy as f32 * 0.05);
                let r2 = x * x + y * y;
                let radial = 1.0 + r2 * (d.k1 + r2 * (d.k2 + r2 * d.k3));
                let xd = x * radial + 2.0 * d.p1 * x * y + d.p2 * (r2 + 2.0 * x * x);
                let yd = y * radial + d.p1 * (r2 + 2.0 * y * y) + 2.0 * d.p2 * x * y;
                let i = &cam.intrinsics;
                let want = (i.fx * xd + i.skew * yd + i.cx, i.fy * yd + i.cy);
                let got = distort_pixel(&cam, Point2f::new(x, y));
                assert_eq!((got.x, got.y), want, "k {k:?} p {p:?} at ({x}, {y})");
            }
        }
    }
}
