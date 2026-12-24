//! `fit::fit_rigid` and `fit::fit_similarity`: exact recovery, weights, outliers, the typed
//! degeneracies, mirrored and repeated geometry, and determinism. The fixture
//! (`fit_pose/fixture.rs`) builds pairs from a known transform. Accuracy under noise is
//! pinned in `accuracy/pose.rs`.

#[path = "fit_pose/fixture.rs"]
mod fixture;

use fixture::Truth;
use vision_metrology::fit::{
    FitConfig, FitStatus, RansacConfig, RobustLoss, fit_rigid, fit_similarity,
};
use vision_metrology::{Error, Point2f};
use vm_primitives::wrap_angle;

fn plain() -> FitConfig {
    FitConfig::default()
}

fn robust(min_inliers: usize) -> FitConfig {
    FitConfig {
        loss: RobustLoss::Tukey { c: 0.5 },
        ransac: Some(RansacConfig {
            iters: 300,
            inlier_tol: 0.3,
            min_inliers,
            seed: 7,
        }),
        ..FitConfig::default()
    }
}

#[test]
fn recovers_an_exact_rigid_transform_at_any_angle() {
    let src = fixture::grid(5, 4, 10.0, (-12.0, 3.0));
    for deg in [-179.0f64, -90.0, -30.0, 0.0, 0.5, 45.0, 90.0, 135.0, 180.0] {
        let truth = Truth::rigid(deg.to_radians(), 17.5, -42.25);
        let dst = truth.map(&src);
        let pose = fit_rigid(&src, &dst, None, &plain()).expect("fits");
        let m = pose.fit.model;
        let dth = wrap_angle(m.rotation.angle() - truth.theta as f32);
        assert!(dth.abs() < 1e-5, "deg={deg}: angle off by {dth} rad");
        assert!(
            (m.translation.x - 17.5).abs() < 1e-3 && (m.translation.y + 42.25).abs() < 1e-3,
            "deg={deg}: translation {:?}",
            m.translation
        );
        assert!(pose.fit.rms < 1e-4, "deg={deg}: rms {}", pose.fit.rms);
        assert_eq!(pose.fit.n_used, src.len());
        assert_eq!(pose.fit.inliers, (0..src.len() as u32).collect::<Vec<_>>());
    }
}

#[test]
fn recovers_an_exact_similarity() {
    let src = fixture::grid(5, 4, 10.0, (-12.0, 3.0));
    for scale in [0.05f64, 0.5, 1.0, 3.0, 20.0] {
        let truth = Truth {
            theta: -0.6,
            scale,
            tx: 5.0,
            ty: 8.0,
        };
        let dst = truth.map(&src);
        let pose = fit_similarity(&src, &dst, None, &plain()).expect("fits");
        let m = pose.fit.model;
        assert!(
            (m.scaling() as f64 / scale - 1.0).abs() < 1e-5,
            "scale {} for {scale}",
            m.scaling()
        );
        assert!((m.isometry.rotation.angle() + 0.6).abs() < 1e-5);
        assert!(
            (m.isometry.translation.x - 5.0).abs() < 1e-3
                && (m.isometry.translation.y - 8.0).abs() < 1e-3
        );
        assert!(pose.fit.rms as f64 <= 1e-5 * scale.max(1.0));
    }
}

/// The direction is `dst = T · src`: applying the model to a source point gives its
/// destination, and fitting the pairs the other way round gives the inverse.
#[test]
fn the_model_maps_source_to_destination() {
    let src = fixture::grid(4, 3, 8.0, (2.0, 1.0));
    let dst = Truth::rigid(0.4, 30.0, -7.0).map(&src);
    let fwd = fit_rigid(&src, &dst, None, &plain()).unwrap().fit.model;
    let back = fit_rigid(&dst, &src, None, &plain()).unwrap().fit.model;
    for (p, q) in src.iter().zip(&dst) {
        assert!(
            (fwd * p - q).norm() < 1e-4,
            "forward misses by {}",
            (fwd * p - q).norm()
        );
        assert!((back * q - p).norm() < 1e-4);
    }
}

/// Collinear points fix a rigid and a similarity transform alike, and so do two pairs.
#[test]
fn collinear_support_and_two_pairs_are_valid() {
    let src: Vec<Point2f> = (0..6).map(|i| Point2f::new(i as f32 * 4.0, 2.0)).collect();
    let truth = Truth {
        theta: 1.1,
        scale: 1.25,
        tx: -3.0,
        ty: 9.0,
    };
    let dst = truth.map(&src);
    let sim = fit_similarity(&src, &dst, None, &plain()).expect("collinear fits");
    assert!((sim.fit.model.scaling() - 1.25).abs() < 1e-5);
    assert!((sim.fit.model.isometry.rotation.angle() - 1.1).abs() < 1e-5);
    assert!(sim.covariance.is_some());

    let rigid_dst = Truth::rigid(1.1, -3.0, 9.0).map(&src);
    let rigid = fit_rigid(&src[..2], &rigid_dst[..2], None, &plain()).expect("two pairs fit");
    assert!((rigid.fit.model.rotation.angle() - 1.1).abs() < 1e-5);
    assert_eq!(rigid.fit.n_used, 2);

    // Two pairs fit a similarity exactly: no residual, hence no variance to report.
    let two = fit_similarity(&src[..2], &dst[..2], None, &plain()).expect("two pairs fit");
    assert!(two.covariance.is_none());
    assert!(two.point_covariance(src[0]).is_none());
}

#[test]
fn weights_decide_which_pairs_count() {
    let src = fixture::grid(4, 4, 10.0, (0.0, 0.0));
    let truth = Truth::rigid(0.25, 6.0, 2.0);
    let mut dst = truth.map(&src);
    dst[5].x += 4.0;

    let biased = fit_rigid(&src, &dst, None, &plain()).unwrap();
    assert!(
        biased.fit.rms > 0.5,
        "the bad pair shows: {}",
        biased.fit.rms
    );

    // Weight zero removes the pair from the fit and from its statistics.
    let mut w = vec![1.0f32; src.len()];
    w[5] = 0.0;
    let clean = fit_rigid(&src, &dst, Some(&w), &plain()).unwrap();
    assert!(clean.fit.rms < 1e-4, "rms {}", clean.fit.rms);
    assert_eq!(clean.fit.n_used, src.len() - 1);
    assert!(!clean.fit.inliers.contains(&5));

    // A small weight leaves a small pull.
    w[5] = 0.01;
    let light = fit_rigid(&src, &dst, Some(&w), &plain()).unwrap();
    let pull = |m: &vision_metrology::Isometry2f| (m.translation.x - 6.0).abs();
    assert!(pull(&light.fit.model) < 0.02 * pull(&biased.fit.model).max(1e-6) + 1e-3);
    assert!(pull(&light.fit.model) > pull(&clean.fit.model));

    // Only the ratios of the weights matter, for the fit and for its covariance.
    let w10: Vec<f32> = w.iter().map(|v| v * 10.0).collect();
    let scaled = fit_rigid(&src, &dst, Some(&w10), &plain()).unwrap();
    assert!(
        (scaled.fit.model.translation.vector - light.fit.model.translation.vector).norm() < 1e-5
    );
    for (a, b) in scaled
        .covariance
        .unwrap()
        .iter()
        .zip(light.covariance.unwrap().iter())
    {
        assert!((a - b).abs() <= 1e-4 * b.abs() + 1e-12, "{a} vs {b}");
    }
}

#[test]
fn ransac_and_a_robust_loss_survive_wrong_matches() {
    let src = fixture::scatter(60, 100.0, 80.0, (10.0, 5.0), 3);
    let truth = Truth {
        theta: 0.8,
        scale: 1.1,
        tx: -20.0,
        ty: 35.0,
    };
    let (dst, is_inlier) = fixture::scene(&truth, &src, 0.03, 0.4, 11);
    let expected: Vec<u32> = (0..60u32).filter(|&i| is_inlier[i as usize]).collect();

    // Least squares over everything is far off.
    let naive = fit_similarity(&src, &dst, None, &plain()).unwrap();
    assert!(naive.fit.rms > 5.0, "rms {}", naive.fit.rms);

    let sim = fit_similarity(&src, &dst, None, &robust(20)).expect("consensus");
    assert_eq!(sim.fit.inliers, expected, "exactly the true matches");
    assert!((sim.fit.model.scaling() - 1.1).abs() < 1e-3);
    assert!((sim.fit.model.isometry.rotation.angle() - 0.8).abs() < 1e-3);
    assert!(sim.fit.rms < 0.1 && sim.fit.max_dev < 0.3);

    let rigid_truth = Truth::rigid(0.8, -20.0, 35.0);
    let (dst, is_inlier) = fixture::scene(&rigid_truth, &src, 0.03, 0.4, 12);
    let expected: Vec<u32> = (0..60u32).filter(|&i| is_inlier[i as usize]).collect();
    let rigid = fit_rigid(&src, &dst, None, &robust(20)).expect("consensus");
    assert_eq!(rigid.fit.inliers, expected);
    assert!((rigid.fit.model.rotation.angle() - 0.8).abs() < 1e-3);
}

/// Many model points matched to one scene point, as a texture gives them, agree with a similarity
/// that shrinks the model onto that point.
#[test]
fn a_consensus_on_one_scene_point_is_no_pose() {
    let src = fixture::scatter(30, 100.0, 80.0, (20.0, 10.0), 3);
    let truth = Truth::rigid(0.4, 30.0, -5.0);
    for shift in [0.0f32, 5000.0] {
        for spread in [0.0f32, 0.2] {
            let mut dst = truth.map(&src);
            for (i, q) in dst.iter_mut().enumerate() {
                if i < 18 {
                    let k = i as f32;
                    *q = Point2f::new(70.0 + spread * k.sin(), 60.0 + spread * k.cos());
                }
                q.x += shift;
            }
            let found = fit_similarity(&src, &dst, None, &robust(5)).expect("twelve true pairs");
            let scale = found.fit.model.scaling();
            assert!((scale - 1.0).abs() < 1e-3, "{shift}, {spread}: {scale}");
            let all: Vec<u32> = (18..30).collect();
            assert!(all.iter().all(|i| found.fit.inliers.contains(i)));
            let rigid = fit_rigid(&src, &dst, None, &robust(5)).expect("twelve true pairs");
            assert!((rigid.fit.model.rotation.angle() - 0.4).abs() < 1e-3);
            // Nothing else to agree on.
            let lost = fit_similarity(&src[..18], &dst[..18], None, &robust(5));
            assert!(matches!(lost, Err(Error::Degenerate(_))), "{lost:?}");
        }
    }
    // A small part, a few tolerances wide, is still a part.
    let small = fixture::grid(4, 3, 0.5, (0.0, 0.0));
    let found = fit_similarity(&small, &truth.map(&small), None, &robust(8)).expect("a part");
    assert!((found.fit.model.scaling() - 1.0).abs() < 1e-4);
}

/// Without a covariance rather than with one that means nothing.
#[test]
fn a_pose_states_no_covariance_it_cannot_support() {
    let src = fixture::scatter(12, 100.0, 80.0, (0.0, 0.0), 3);
    let (dst, _) = fixture::scene(&Truth::rigid(0.4, 30.0, -5.0), &src, 0.1, 0.0, 4);
    let cfg = FitConfig {
        loss: RobustLoss::Huber { k: 0.05 },
        max_iters: 1,
        ..FitConfig::default()
    };
    let cut = fit_rigid(&src, &dst, None, &cfg).expect("a pose");
    assert_eq!(cut.fit.status, FitStatus::NotConverged);
    assert_eq!((cut.covariance, cut.point_covariance(src[0])), (None, None));
    let cut = fit_similarity(&src, &dst, None, &cfg).expect("a pose");
    assert_eq!((cut.covariance, cut.point_covariance(src[0])), (None, None));
}

/// A robust loss without RANSAC handles a few strays from a start that is still close.
#[test]
fn tukey_alone_drops_a_few_strays() {
    let src = fixture::grid(6, 5, 10.0, (0.0, 0.0));
    let mut dst = Truth::rigid(-0.3, 4.0, 4.0).map(&src);
    dst[7].y += 3.0;
    dst[20].x -= 5.0;
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.5 },
        ..FitConfig::default()
    };
    let pose = fit_rigid(&src, &dst, None, &cfg).unwrap();
    assert_eq!(pose.fit.n_used, 28);
    assert!(!pose.fit.inliers.contains(&7) && !pose.fit.inliers.contains(&20));
    assert!(pose.fit.rms < 1e-3, "rms {}", pose.fit.rms);
}

#[test]
fn bad_input_is_a_typed_error() {
    let src = fixture::grid(3, 3, 5.0, (0.0, 0.0));
    let dst = Truth::rigid(0.1, 1.0, 2.0).map(&src);
    let cfg = plain();

    assert_eq!(
        fit_rigid(&src, &dst[..8], None, &cfg).unwrap_err(),
        Error::SizeMismatch {
            expected: 9,
            actual: 8
        }
    );
    assert_eq!(
        fit_similarity(&src, &dst, Some(&[1.0; 4]), &cfg).unwrap_err(),
        Error::SizeMismatch {
            expected: 9,
            actual: 4
        }
    );
    assert_eq!(
        fit_rigid(&src[..1], &dst[..1], None, &cfg).unwrap_err(),
        Error::InsufficientData { need: 2, got: 1 }
    );
    assert_eq!(
        fit_rigid(&[], &[], None, &cfg).unwrap_err(),
        Error::InsufficientData { need: 2, got: 0 }
    );
    // Pairs of weight zero do not count.
    let mut w = [0.0f32; 9];
    w[3] = 1.0;
    assert_eq!(
        fit_rigid(&src, &dst, Some(&w), &cfg).unwrap_err(),
        Error::InsufficientData { need: 2, got: 1 }
    );
    for bad in [-1.0f32, f32::NAN, f32::INFINITY] {
        let mut w = [1.0f32; 9];
        w[0] = bad;
        assert!(matches!(
            fit_rigid(&src, &dst, Some(&w), &cfg),
            Err(Error::InvalidConfig(_))
        ));
    }
    let mut nan = dst.clone();
    nan[4].y = f32::NAN;
    assert!(matches!(
        fit_rigid(&src, &nan, None, &cfg),
        Err(Error::Degenerate(_))
    ));
    assert!(matches!(
        fit_similarity(&nan, &dst, None, &cfg),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn coincident_support_is_degenerate() {
    let src = fixture::grid(3, 3, 5.0, (0.0, 0.0));
    let dst = Truth::rigid(0.1, 1.0, 2.0).map(&src);
    let one = vec![Point2f::new(250.0, -40.0); 9];
    for (a, b) in [(&one, &dst), (&src, &one), (&one, &one)] {
        assert!(matches!(
            fit_rigid(a, b, None, &plain()),
            Err(Error::Degenerate(_))
        ));
        assert!(matches!(
            fit_similarity(a, b, None, &plain()),
            Err(Error::Degenerate(_))
        ));
    }

    // Nine points one `f32` step apart at 1000 units are coincident for the fit: their
    // spread is rounding. The same shape a thousand steps wide is a support.
    let cluster = |step: f32| -> Vec<Point2f> {
        (0..9)
            .map(|i| {
                Point2f::new(
                    1000.0 + (i % 3) as f32 * step,
                    1000.0 + (i / 3) as f32 * step,
                )
            })
            .collect()
    };
    let ulp = 1000.0 * f32::EPSILON;
    let tight = cluster(ulp);
    assert!(matches!(
        fit_rigid(&tight, &tight, None, &plain()),
        Err(Error::Degenerate(_))
    ));
    let small = cluster(1000.0 * ulp);
    let pose = fit_rigid(&small, &small, None, &plain()).expect("a small support still fits");
    assert!(pose.fit.model.rotation.angle().abs() < 1e-3);
}

/// A tight cluster far from the origin fixes its own position well and its rotation
/// badly. The covariance says so: the translation, which is where the far-away origin
/// lands, is uncertain, and a point inside the cluster is not.
#[test]
fn a_clustered_support_reports_what_it_cannot_fix() {
    let truth = Truth::rigid(0.2, 3.0, -1.0);
    let wide = fixture::scatter(30, 100.0, 100.0, (450.0, 450.0), 5);
    let tight = fixture::scatter(30, 4.0, 4.0, (498.0, 498.0), 5);
    let fit_of = |src: &[Point2f]| {
        let (dst, _) = fixture::scene(&truth, src, 0.02, 0.0, 9);
        fit_rigid(src, &dst, None, &plain()).unwrap()
    };
    let (w, t) = (fit_of(&wide), fit_of(&tight));

    let sd = |v: f64| v.sqrt();
    let (w, t_cov) = (
        w.covariance.expect("redundant"),
        t.covariance.expect("redundant"),
    );
    assert!(
        sd(t_cov[(0, 0)]) > 15.0 * sd(w[(0, 0)]),
        "rotation: tight {} vs wide {}",
        sd(t_cov[(0, 0)]),
        sd(w[(0, 0)])
    );
    let centre = Point2f::new(500.0, 500.0);
    let at_centre = sd(t.point_covariance(centre).expect("redundant").trace());
    let at_origin = sd(t_cov[(1, 1)] + t_cov[(2, 2)]);
    assert!(at_centre < 0.02, "the cluster's own position: {at_centre}");
    assert!(
        at_origin > 50.0 * at_centre,
        "origin {at_origin} vs centre {at_centre}"
    );
    // The pose is still right where the points are.
    let q = truth.apply((500.0, 500.0));
    let err = (t.fit.model * centre - Point2f::new(q.0 as f32, q.1 as f32)).norm();
    assert!(err < 0.03, "mapped centre off by {err}");
}

/// Mirrored pairs have no rotation that explains them, and a reflection is never the
/// answer. What comes back is an error or a rotation whose residual gives it away.
#[test]
fn a_mirrored_part_is_never_returned_as_a_reflection() {
    let mirror = |src: &[Point2f]| -> Vec<Point2f> {
        Truth::rigid(0.3, 5.0, 5.0).map(
            &src.iter()
                .map(|p| Point2f::new(p.x, -p.y))
                .collect::<Vec<_>>(),
        )
    };

    // An elongated part: least squares returns a rotation, with residuals as large as
    // the part is wide, and a similarity that has shrunk.
    let long = fixture::grid(8, 3, 10.0, (0.0, 0.0));
    let dst = mirror(&long);
    let rigid = fit_rigid(&long, &dst, None, &plain()).expect("a rotation");
    assert!(rigid.fit.rms > 5.0, "rms {}", rigid.fit.rms);
    let sim = fit_similarity(&long, &dst, None, &plain()).expect("a rotation");
    assert!(sim.fit.model.scaling() > 0.0 && sim.fit.model.scaling() < 0.95);
    assert!(sim.fit.rms > 5.0);
    // With RANSAC no rotation gathers a consensus.
    assert!(matches!(
        fit_rigid(&long, &dst, None, &robust(12)),
        Err(Error::Degenerate(_))
    ));
    assert!(matches!(
        fit_similarity(&long, &dst, None, &robust(12)),
        Err(Error::Degenerate(_))
    ));

    // A square part: the rotation is undetermined outright.
    let square = fixture::grid(4, 4, 10.0, (0.0, 0.0));
    let dst = mirror(&square);
    assert!(matches!(
        fit_rigid(&square, &dst, None, &plain()),
        Err(Error::Degenerate(_))
    ));
    assert!(matches!(
        fit_similarity(&square, &dst, None, &plain()),
        Err(Error::Degenerate(_))
    ));
}

/// The documented limit. A repeated pattern matched one period off, every feature alike,
/// is a perfectly consistent set of pairs: the fit returns the shifted pose with no
/// residual, and nothing in it can tell. When only part of the pattern is mismatched, the
/// larger consistent group wins.
#[test]
fn repeated_geometry_matched_one_period_off() {
    const PITCH: f32 = 10.0;
    let src = fixture::grid(6, 4, PITCH, (0.0, 0.0));
    let truth = Truth::rigid(0.0, 2.0, 3.0);
    let right = truth.map(&src);
    let shifted: Vec<Point2f> = right
        .iter()
        .map(|q| Point2f::new(q.x + PITCH, q.y))
        .collect();

    let wrong = fit_rigid(&src, &shifted, None, &robust(12)).expect("consistent pairs fit");
    assert_eq!(wrong.fit.n_used, src.len());
    assert!(
        wrong.fit.rms < 1e-4,
        "no residual betrays it: {}",
        wrong.fit.rms
    );
    assert!((wrong.fit.model.translation.x - (2.0 + PITCH)).abs() < 1e-3);

    // A third of the pairs one period off: two consistent groups, the larger is returned.
    let mixed: Vec<Point2f> = (0..src.len())
        .map(|i| if i % 3 == 0 { shifted[i] } else { right[i] })
        .collect();
    let pose = fit_rigid(&src, &mixed, None, &robust(12)).expect("the majority fits");
    assert_eq!(pose.fit.n_used, 16);
    assert!(pose.fit.inliers.iter().all(|i| i % 3 != 0));
    assert!((pose.fit.model.translation.x - 2.0).abs() < 1e-3);
}

/// Invariant 12: the same input and seed give the same bits, and the seed is the only
/// source of variation.
#[test]
fn the_fit_is_deterministic() {
    let src = fixture::scatter(50, 120.0, 90.0, (0.0, 0.0), 21);
    let truth = Truth {
        theta: -1.3,
        scale: 0.9,
        tx: 40.0,
        ty: 10.0,
    };
    let (dst, _) = fixture::scene(&truth, &src, 0.05, 0.3, 4);
    let cfg = robust(15);
    let a = fit_similarity(&src, &dst, None, &cfg).unwrap();
    let b = fit_similarity(&src, &dst, None, &cfg).unwrap();
    assert_eq!(a, b);
    let ra = fit_rigid(&src, &dst, None, &plain()).unwrap();
    let rb = fit_rigid(&src, &dst, None, &plain()).unwrap();
    assert_eq!(ra, rb);

    // Another seed draws other hypotheses and reaches the same consensus.
    let mut other = cfg;
    other.ransac.as_mut().unwrap().seed = 99;
    let c = fit_similarity(&src, &dst, None, &other).unwrap();
    assert_eq!(a.fit.inliers, c.fit.inliers);
}

/// Pairs with nothing in common do not pass for a pose.
#[test]
fn unrelated_points_find_no_consensus() {
    let src = fixture::scatter(40, 100.0, 100.0, (0.0, 0.0), 1);
    let dst = fixture::scatter(40, 100.0, 100.0, (0.0, 0.0), 2);
    assert!(matches!(
        fit_rigid(&src, &dst, None, &robust(10)),
        Err(Error::Degenerate(_))
    ));
    assert!(matches!(
        fit_similarity(&src, &dst, None, &robust(10)),
        Err(Error::Degenerate(_))
    ));
}

/// The covariance describes the pairs, not where the frame's origin is. The points sit on a
/// grid that `f32` holds exactly at every distance, so the residuals are the same.
#[test]
fn the_covariance_does_not_depend_on_the_distance_from_the_origin() {
    let at = |i: i32, j: i32| (f64::from(i) / 64.0, f64::from(j) / 64.0);
    let rel = [
        (-320, -320),
        (320, -320),
        (320, 320),
        (-320, 320),
        (0, 448),
        (192, -128),
    ];
    let noise = [(3, -1), (-2, 3), (1, 3), (-3, -1), (1, 0), (0, -3)];
    // Small and turned by a quarter, so the pairs stay on the grid.
    let place = |o: (f64, f64), k: usize| {
        let (p, e) = (at(rel[k].0, rel[k].1), at(noise[k].0, noise[k].1));
        (
            Point2f::new((o.0 + p.0) as f32, (o.1 + p.1) as f32),
            Point2f::new((o.1 - p.1 + e.0) as f32, (p.0 - o.0 + e.1) as f32),
        )
    };
    let cfg = FitConfig::default();
    let fits = |o: (f64, f64)| {
        let (src, dst): (Vec<_>, Vec<_>) = (0..6).map(|k| place(o, k)).unzip();
        let rigid = fit_rigid(&src, &dst, None, &cfg).expect("rigid");
        let similar = fit_similarity(&src, &dst, None, &cfg).expect("similarity");
        let c = Point2f::new(o.0 as f32, o.1 as f32);
        let mapped = [
            rigid.point_covariance(c).expect("redundant"),
            similar.point_covariance(c).expect("redundant"),
        ];
        (
            rigid.covariance.expect("redundant"),
            similar.covariance.expect("redundant"),
            mapped,
        )
    };
    let (rigid0, similar0, mapped0) = fits((0.0, 0.0));
    let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= 1e-5 * scale;
    for o in [
        (100.0, -40.0),
        (4000.0, 3000.0),
        (50_000.0, 50_000.0),
        (-1e5, 7e4),
    ] {
        let (rigid, similar, mapped) = fits(o);
        // The angle's and the scale's own variances do not see the origin.
        assert!(
            close(rigid[(0, 0)], rigid0[(0, 0)], rigid0[(0, 0)]),
            "{o:?}"
        );
        for k in [0, 3] {
            let (a, b) = (similar[(k, k)], similar0[(k, k)]);
            assert!(close(a, b, b), "{o:?}: variance {k} is {a:e}, not {b:e}");
        }
        // Nor does the variance of a point of the part, up to the `f32` rounding of the
        // model that maps it: 0.01 at 70,000, on a part 10 wide.
        for (m, m0) in mapped.iter().zip(&mapped0) {
            for (a, b) in m.iter().zip(m0.iter()) {
                assert!((a - b).abs() < 0.02 * m0.trace(), "{o:?}: {m} is not {m0}");
            }
        }
        // The translation's is that of the angle and the scale over the distance.
        let far = o.0.hypot(o.1);
        for (what, a, b) in [
            (
                "rigid",
                rigid[(1, 1)] + rigid[(2, 2)],
                rigid0[(0, 0)] * far * far,
            ),
            (
                "similarity",
                similar[(1, 1)] + similar[(2, 2)],
                (similar0[(0, 0)] + similar0[(3, 3)]) * far * far,
            ),
        ] {
            assert!(
                (a / b - 1.0).abs() < 0.02,
                "{what} at {o:?}: {a:e} vs {b:e}"
            );
        }
        assert!(similar.cholesky().is_some() && rigid.cholesky().is_some());
    }
}
