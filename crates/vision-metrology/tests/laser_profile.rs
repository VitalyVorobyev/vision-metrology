//! `metric::laser_line_to_profile` and `metric::LaserPlane` on hand-placed samples, with
//! no image: exact lifting against the fixture's independent `f64` lens model
//! (`examples/common/laser_scene.rs`) on both scan axes, the frame mapping through a
//! pose, every rejection, order and scan indices, and the normal's sign. The rendered,
//! extracted end-to-end accuracy is in `tests/accuracy/laser_profile.rs`.

#[path = "../examples/common/laser_scene.rs"]
mod laser_scene;

use laser_scene::Layout;
use vision_metrology::laser::{ColAccess, LaserLine, LaserSample, LaserStripe, ScanAxis};
use vision_metrology::metric::{
    LaserPlane, LaserProfileConfig, LaserProfileReject, Pose3, laser_line_to_profile,
};
use vision_metrology::{Error, Point2f, Point3f, Vec3f};

fn sample(scan_i: usize, center: f32, valid: bool) -> LaserSample {
    LaserSample {
        scan_i,
        stripe: valid.then_some(LaserStripe {
            center,
            width: 3.5,
            score: 0.75 + scan_i as f32 * 1e-3,
            left: center - 1.75,
            right: center + 1.75,
        }),
    }
}

fn line(axis: ScanAxis, samples: Vec<LaserSample>) -> LaserLine {
    LaserLine {
        axis,
        samples,
        points: Vec::new(),
    }
}

fn sheet(layout: Layout) -> LaserPlane {
    let (n, d) = laser_scene::sheet(layout);
    LaserPlane::new(Vec3f::new(n[0] as f32, n[1] as f32, n[2] as f32), d as f32).unwrap()
}

/// Samples near the scene's stripe, `(scan_i, center)`: across the image, so the lens
/// distortion matters.
fn placed(layout: Layout) -> Vec<(usize, f32)> {
    match layout {
        Layout::Rows => vec![
            (5, 452.3),
            (120, 440.75),
            (239, 437.1),
            (400, 441.6),
            (474, 455.9),
        ],
        Layout::Cols => vec![
            (3, 372.4),
            (160, 361.25),
            (319, 357.6),
            (500, 361.0),
            (636, 371.8),
        ],
    }
}

fn axis(layout: Layout) -> ScanAxis {
    match layout {
        Layout::Rows => ScanAxis::Rows,
        Layout::Cols => ScanAxis::Cols {
            access: ColAccess::Gather,
        },
    }
}

fn pixel(layout: Layout, scan_i: usize, center: f32) -> [f64; 2] {
    match layout {
        Layout::Rows => [center as f64, scan_i as f64],
        Layout::Cols => [scan_i as f64, center as f64],
    }
}

#[test]
fn hand_placed_samples_lift_exactly_on_both_axes() {
    let cam = laser_scene::camera();
    for layout in [Layout::Rows, Layout::Cols] {
        let plane = sheet(layout);
        let pts = placed(layout);
        let l = line(
            axis(layout),
            pts.iter().map(|&(i, c)| sample(i, c, true)).collect(),
        );
        let profile =
            laser_line_to_profile(&cam, &plane, &l, None, &LaserProfileConfig::default()).unwrap();
        assert_eq!(profile.points().len(), pts.len());
        for (&(i, c), ps) in pts.iter().zip(profile.samples()) {
            let hit = ps.outcome.expect("every placed sample sees the sheet");
            let px = pixel(layout, i, c);
            assert_eq!(hit.pixel, Point2f::new(px[0] as f32, px[1] as f32));
            let truth = laser_scene::lift(&cam, layout, px);
            let p = hit.point;
            let err = ((p.x as f64 - truth[0]).powi(2)
                + (p.y as f64 - truth[1]).powi(2)
                + (p.z as f64 - truth[2]).powi(2))
            .sqrt();
            assert!(
                err < 2e-3,
                "{layout:?} ({i}, {c}): {err} mm from the f64 truth"
            );
            // On the sheet, and it projects back to the sample's pixel.
            let n = plane.normal();
            let on = n.x * p.x + n.y * p.y + n.z * p.z + plane.offset();
            assert!(on.abs() < 1e-3, "{layout:?}: {on} mm off the sheet");
            let back = laser_scene::project(&cam, truth);
            assert!((back[0] - px[0]).abs() < 1e-6 && (back[1] - px[1]).abs() < 1e-6);
            assert_eq!(hit.score, sample(i, c, true).stripe.expect("valid").score);
            assert_eq!(hit.width, 3.5);
            assert!(
                hit.mm_per_px > 0.3 && hit.mm_per_px < 1.5,
                "{}",
                hit.mm_per_px
            );
        }
    }
}

#[test]
fn transposed_column_access_lifts_like_gather() {
    let cam = laser_scene::camera();
    let plane = sheet(Layout::Cols);
    let samples: Vec<_> = placed(Layout::Cols)
        .iter()
        .map(|&(i, c)| sample(i, c, true))
        .collect();
    let cfg = LaserProfileConfig::default();
    let a = laser_line_to_profile(
        &cam,
        &plane,
        &line(axis(Layout::Cols), samples.clone()),
        None,
        &cfg,
    )
    .unwrap();
    let t = ScanAxis::Cols {
        access: ColAccess::Transposed,
    };
    let b = laser_line_to_profile(&cam, &plane, &line(t, samples), None, &cfg).unwrap();
    assert_eq!(a, b);
}

#[test]
fn a_pose_maps_points_into_the_reference_frame() {
    let cam = laser_scene::camera();
    let plane = sheet(Layout::Rows);
    let l = line(
        ScanAxis::Rows,
        placed(Layout::Rows)
            .iter()
            .map(|&(i, c)| sample(i, c, true))
            .collect(),
    );
    let cfg = LaserProfileConfig::default();
    let cam_pts = laser_line_to_profile(&cam, &plane, &l, None, &cfg).unwrap();
    // Camera-from-reference: the camera sits 400 mm above a table, turned about two axes.
    let cam_from_ref = Pose3::new(Vec3f::new(12.0, -30.0, 400.0), Vec3f::new(0.2, -0.1, 0.6));
    let ref_pts = laser_line_to_profile(&cam, &plane, &l, Some(&cam_from_ref), &cfg).unwrap();
    for (pc, pr) in cam_pts.samples().iter().zip(ref_pts.samples()) {
        let (hc, hr) = (pc.outcome.unwrap(), pr.outcome.unwrap());
        // `pose * p_ref` is the camera-frame point.
        let back = cam_from_ref * hr.point;
        assert!(
            (back - hc.point).norm() < 1e-3,
            "{back:?} vs {:?}",
            hc.point
        );
        assert!((cam_from_ref.inverse() * hc.point - hr.point).norm() < 1e-3);
        // The conditioning figure does not depend on the frame.
        assert_eq!(hc.mm_per_px, hr.mm_per_px);
    }
    assert_eq!(ref_pts.points().len(), cam_pts.points().len());
}

#[test]
fn order_scan_indices_and_invalid_samples_are_kept() {
    let cam = laser_scene::camera();
    let plane = sheet(Layout::Rows);
    let samples = vec![
        sample(40, 444.0, true),
        sample(41, f32::NAN, false),
        sample(42, 443.5, false), // the extractor's prediction on a lost line
        sample(43, f32::NAN, true),
        sample(44, 443.0, true),
    ];
    let p = laser_line_to_profile(
        &cam,
        &plane,
        &line(ScanAxis::Rows, samples),
        None,
        &LaserProfileConfig::default(),
    )
    .unwrap();
    let idx: Vec<_> = p.samples().iter().map(|s| s.scan_i).collect();
    assert_eq!(idx, [40, 41, 42, 43, 44]);
    for k in 1..=3 {
        assert_eq!(
            p.samples()[k].outcome,
            Err(LaserProfileReject::InvalidSample),
            "sample {k}"
        );
    }
    let hits: Vec<Point3f> = p
        .samples()
        .iter()
        .filter_map(|s| s.outcome.ok().map(|h| h.point))
        .collect();
    assert_eq!(hits.len(), 2);
    assert_eq!(p.points(), hits.as_slice());
}

/// The sheet `x = 50 mm`. A ray from the principal point runs parallel to it; one 0.05
/// normalised units to the right meets it at about 2.9°; one 0.2 units to the left points
/// away from it.
#[test]
fn grazing_and_behind_rays_are_rejected() {
    let cam = laser_scene::camera();
    let k = cam.intrinsics;
    let plane = LaserPlane::new(Vec3f::new(1.0, 0.0, 0.0), -50.0).unwrap();
    let v = k.cy.round() as usize;
    // No distortion bends the principal row's ray out of the x-z plane by more than a
    // hair, and the centres are far enough from the thresholds for it not to matter.
    let samples = vec![
        sample(v, k.cx, true),
        sample(v, k.cx + 0.05 * k.fx, true),
        sample(v, k.cx - 0.2 * k.fx, true),
        sample(v, k.cx + 0.3 * k.fx, true),
    ];
    let l = line(ScanAxis::Rows, samples);
    let p = laser_line_to_profile(&cam, &plane, &l, None, &LaserProfileConfig::default()).unwrap();
    let o: Vec<_> = p.samples().iter().map(|s| s.outcome.map(|_| ())).collect();
    assert_eq!(
        o,
        [
            Err(LaserProfileReject::GrazingRay),
            Err(LaserProfileReject::GrazingRay),
            Err(LaserProfileReject::BehindCamera),
            Ok(()),
        ]
    );
    // A looser limit accepts the 2.9° ray; zero still rejects the parallel one.
    let zero = LaserProfileConfig {
        min_incidence_deg: 0.0,
    };
    let p = laser_line_to_profile(&cam, &plane, &l, None, &zero).unwrap();
    assert_eq!(p.samples()[0].outcome, Err(LaserProfileReject::GrazingRay));
    let hit = p.samples()[1]
        .outcome
        .expect("2.9 degrees passes a zero limit");
    assert!((hit.point.x - 50.0).abs() < 1e-3);
    // Large `mm_per_px` is the grazing ray's signature.
    assert!(hit.mm_per_px > 5.0, "{}", hit.mm_per_px);
}

#[test]
fn the_normal_sign_does_not_change_results() {
    let cam = laser_scene::camera();
    let a = LaserPlane::new(Vec3f::new(2.0, 0.0, 1.0), -520.0).unwrap();
    let b = LaserPlane::new(Vec3f::new(-2.0, 0.0, -1.0), 520.0).unwrap();
    let c = LaserPlane::new(Vec3f::new(0.2, 0.0, 0.1), -52.0).unwrap();
    assert_eq!(a, b);
    assert!((a.normal() - c.normal()).norm() < 1e-6 && (a.offset() - c.offset()).abs() < 1e-3);
    // The stored normal points at the camera, and `d` is the camera's distance in mm.
    assert!(a.offset() > 0.0 && (a.normal().norm() - 1.0).abs() < 1e-6);
    assert!((a.offset() - 520.0 / 5f32.sqrt()).abs() < 1e-3);
    let from_point =
        LaserPlane::from_point_normal(Point3f::new(60.0, 0.0, 400.0), Vec3f::new(-2.0, 0.0, -1.0))
            .unwrap();
    assert!((from_point.offset() - a.offset()).abs() < 1e-3);

    let l = line(
        ScanAxis::Rows,
        placed(Layout::Rows)
            .iter()
            .map(|&(i, c)| sample(i, c, true))
            .collect(),
    );
    let cfg = LaserProfileConfig::default();
    let pa = laser_line_to_profile(&cam, &a, &l, None, &cfg).unwrap();
    let pb = laser_line_to_profile(&cam, &b, &l, None, &cfg).unwrap();
    assert_eq!(pa, pb);
}

#[test]
fn invalid_planes_and_configs_are_errors() {
    let bad = [
        (Vec3f::zeros(), -1.0),
        (Vec3f::new(f32::NAN, 0.0, 1.0), -1.0),
        (Vec3f::new(0.0, 0.0, 1.0), f32::INFINITY),
        (Vec3f::new(0.0, 0.0, 1.0), 0.0),
    ];
    for (n, d) in bad {
        assert!(
            matches!(LaserPlane::new(n, d), Err(Error::Degenerate(_))),
            "n={n:?} d={d}"
        );
    }
    let cam = laser_scene::camera();
    let l = line(ScanAxis::Rows, vec![sample(10, 440.0, true)]);
    for deg in [-1.0, 90.0, f32::NAN] {
        let cfg = LaserProfileConfig {
            min_incidence_deg: deg,
        };
        assert!(matches!(
            laser_line_to_profile(&cam, &sheet(Layout::Rows), &l, None, &cfg),
            Err(Error::InvalidConfig(_))
        ));
    }
}
