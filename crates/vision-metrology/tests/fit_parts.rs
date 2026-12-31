//! Rectangles and slots from the points of their sides, and the metrology objects that find
//! those points: numbering, missing parts, and what is refused.
#![cfg(all(feature = "fit", feature = "measure"))]

use std::f32::consts::{FRAC_PI_2, TAU};

use vision_metrology::fit::{
    FitConfig, FitStatus, RansacConfig, RectFit, RobustLoss, SlotFit, fit_rect, fit_slot,
};
use vision_metrology::measure::diagnostics::{CaliperShape, explain_model, layout};
use vision_metrology::measure::{
    MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape, RejectReason,
};
use vision_metrology::{Error, Image, OrientedRect2f, Point2f, Similarity2f, Slot2f, Vec2f};

fn rect(angle: f32) -> OrientedRect2f {
    OrientedRect2f {
        center: Point2f::new(900.0, 700.0),
        half_size: Vec2f::new(60.0, 25.0),
        angle,
    }
}

/// `n` points along each side.
fn on_rect(r: &OrientedRect2f, n: usize) -> Vec<Vec<Point2f>> {
    let c = r.corners();
    (0..4)
        .map(|k| {
            let (a, b) = (c[(k + 3) % 4], c[k]);
            (0..n)
                .map(|i| a + (b - a) * (0.1 + 0.8 * i as f32 / (n - 1) as f32))
                .collect()
        })
        .collect()
}

fn fit(sides: &[Vec<Point2f>], cfg: &FitConfig) -> RectFit {
    fit_rect([&sides[0], &sides[1], &sides[2], &sides[3]], cfg).expect("a valid config")
}

/// Every quarter: which side is 0 decides the angle, not the shape.
#[test]
fn a_rectangle_keeps_the_numbering_of_its_sides() {
    for k in 0..24 {
        let truth = rect(k as f32 * TAU / 24.0 - 3.0);
        let got = fit(&on_rect(&truth, 6), &FitConfig::default());
        let r = got.rect.expect("a rectangle");
        assert_eq!(r.status, FitStatus::Converged);
        assert_eq!(r.n_used, 24);
        assert!((r.model.center - truth.center).norm() < 1e-3);
        assert!((r.model.half_size - truth.half_size).norm() < 1e-3);
        let turn = (r.model.angle - truth.angle).sin();
        assert!(turn.abs() < 1e-5 && (r.model.angle - truth.angle).cos() > 0.0);
    }
}

/// The right angles are a constraint; a side that breaks them shows in its own fit.
#[test]
fn a_bent_side_shows_in_its_own_fit() {
    let mut sides = on_rect(&rect(0.0), 9);
    for p in &mut sides[1] {
        p.y += 0.05 * (p.x - 900.0);
    }
    let got = fit(&sides, &FitConfig::default());
    let r = got.rect.expect("a rectangle");
    assert!(r.max_dev > 1.0, "{}", r.max_dev);
    let dir = got.sides[1].as_ref().expect("a side").model.dir;
    assert!((dir.y / dir.x - 0.05).abs() < 1e-3);
    assert!(got.sides[0].as_ref().expect("a side").max_dev < 1e-3);
}

#[test]
fn a_missing_side_leaves_the_others() {
    let mut sides = on_rect(&rect(0.4), 6);
    sides[2].truncate(1);
    let got = fit(&sides, &FitConfig::default());
    let missing = Error::InsufficientData { need: 2, got: 1 };
    assert_eq!(got.rect, Err(missing.clone()));
    assert_eq!(got.sides[2], Err(missing));
    assert!([0, 1, 3].iter().all(|&k| got.sides[k].is_ok()));
}

#[test]
fn sides_in_the_wrong_order_are_refused() {
    let mut sides = on_rect(&rect(0.4), 6);
    sides.swap(1, 3);
    let got = fit(&sides, &FitConfig::default());
    assert!(matches!(got.rect, Err(Error::Degenerate(_))));
    let nan = {
        let mut s = on_rect(&rect(0.4), 6);
        s[0][3].x = f32::NAN;
        fit(&s, &FitConfig::default())
    };
    assert!(nan.rect.is_err() && nan.sides[0].is_err() && nan.sides[1].is_ok());
    let bad = FitConfig {
        loss: RobustLoss::Tukey { c: 0.0 },
        ..FitConfig::default()
    };
    let e: [&[Point2f]; 4] = [&[]; 4];
    assert!(matches!(fit_rect(e, &bad), Err(Error::InvalidConfig(_))));
}

/// One outlier per side. The indices count through all sides.
#[test]
fn outliers_are_left_out_of_every_side() {
    let truth = rect(-0.7);
    let mut sides = on_rect(&truth, 12);
    for s in &mut sides {
        s[5] += Vec2f::new(6.0, 5.0);
    }
    let tukey = FitConfig {
        loss: RobustLoss::Tukey { c: 1.0 },
        max_iters: 100,
        ..FitConfig::default()
    };
    let ransac = FitConfig {
        ransac: Some(RansacConfig::default()),
        ..FitConfig::default()
    };
    for cfg in [tukey, ransac] {
        let r = fit(&sides, &cfg).rect.expect("a rectangle");
        assert!((r.model.half_size - truth.half_size).norm() < 1e-2);
        let expected: Vec<u32> = (0..48).filter(|i| i % 12 != 5).collect();
        assert_eq!(r.inliers, expected, "{cfg:?}");
    }
}

fn slot(angle: f32) -> Slot2f {
    Slot2f {
        center: Point2f::new(900.0, 700.0),
        half_length: 45.0,
        radius: 20.0,
        angle,
    }
}

fn on_slot(t: &Slot2f, n: usize) -> [Vec<Point2f>; 4] {
    let (s, c) = t.angle.sin_cos();
    let (u, v) = (Vec2f::new(c, s), Vec2f::new(-s, c));
    std::array::from_fn(|k| {
        let sign = [1.0, -1.0][k % 2];
        (0..n)
            .map(|i| 1.8 * i as f32 / (n - 1) as f32 - 0.9)
            .map(|f| {
                let (x, y) = if k < 2 {
                    (f * t.half_length, sign * t.radius)
                } else {
                    let (s, c) = (f * FRAC_PI_2).sin_cos();
                    (sign * (t.half_length + t.radius * c), t.radius * s)
                };
                t.center + u * x + v * y
            })
            .collect()
    })
}

fn fit_parts(p: &[Vec<Point2f>; 4]) -> SlotFit {
    let cfg = FitConfig::default();
    fit_slot([&p[0], &p[1]], [&p[2], &p[3]], &cfg).expect("a valid config")
}

#[test]
fn a_slot_is_found_at_any_angle() {
    for k in 0..24 {
        let truth = slot(k as f32 * TAU / 24.0 - 3.0);
        let s = fit_parts(&on_slot(&truth, 5)).slot.expect("a slot");
        assert_eq!(s.status, FitStatus::Converged);
        assert!((s.model.center - truth.center).norm() < 1e-3);
        assert!((s.model.half_length - 45.0).abs() < 1e-3);
        assert!((s.model.radius - 20.0).abs() < 1e-3);
        assert!((s.model.angle - truth.angle).cos() > 1.0 - 1e-6);
    }
}

#[test]
fn a_slot_without_an_end_keeps_its_sides() {
    let mut p = on_slot(&slot(0.3), 5);
    p[3].truncate(2);
    let got = fit_parts(&p);
    let missing = Error::InsufficientData { need: 3, got: 2 };
    assert_eq!(got.slot, Err(missing));
    assert!(got.sides.iter().all(Result::is_ok) && got.ends[0].is_ok());
    let mut p = on_slot(&slot(0.3), 5);
    p.swap(0, 1);
    assert!(matches!(fit_parts(&p).slot, Err(Error::Degenerate(_))));
}

/// A point near a side says little about where its end begins, so its noise must not decide where
/// the refinement starts: a small loss radius would keep it there.
#[test]
fn noise_beside_the_sides_does_not_throw_an_end_off() {
    let truth = slot(0.3);
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.3 },
        max_iters: 100,
        ..FitConfig::default()
    };
    for seed in 0..200u32 {
        let mut p = on_slot(&truth, 4);
        let mut state = seed.wrapping_mul(2_654_435_761) | 1;
        for q in p.iter_mut().flatten() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let off = ((state >> 8) as f32 / 16_777_216.0 - 0.5) * 0.24;
            let n = *q - truth.center;
            *q += n / n.norm() * off;
        }
        let got = fit_slot([&p[0], &p[1]], [&p[2], &p[3]], &cfg).expect("a valid config");
        let s = got.slot.expect("a slot");
        assert_eq!(s.n_used, 16, "{seed}: {:?}", s.inliers);
        assert!((s.model.half_length - 45.0).abs() < 0.15, "{seed}");
    }
}

// ---------------------------------------------------------------------------
// Metrology objects
// ---------------------------------------------------------------------------

fn painted(outline: impl Fn(Point2f) -> f32) -> Image<u8> {
    let data = (0..160 * 120)
        .map(|i| Point2f::new((i % 160) as f32, (i / 160) as f32))
        .map(|p| (20.0 + 180.0 * (0.5 - outline(p)).clamp(0.0, 1.0)).round() as u8)
        .collect();
    Image::from_vec(160, 120, data).expect("an image")
}

fn plate(angle: f32) -> OrientedRect2f {
    OrientedRect2f {
        center: Point2f::new(80.0, 60.0),
        half_size: Vec2f::new(45.0, 28.0),
        angle,
    }
}

fn rectangle(r: &OrientedRect2f) -> MetrologyObject {
    MetrologyObject {
        caliper_half_width: 2.0,
        ..MetrologyObject::new(MetrologyShape::Rectangle {
            center: r.center,
            half_size: r.half_size,
            angle: r.angle,
        })
    }
}

fn apply(img: &Image<u8>, o: MetrologyObject) -> Result<MetrologyFit, Error> {
    let mut m = MetrologyModel::new();
    m.add(o)?;
    let mut found = m.apply(img.as_view(), &Similarity2f::identity());
    found.remove(0).map(|r| r.fit)
}

#[test]
fn a_model_measures_a_rectangle_and_says_which_side_is_covered() {
    let truth = plate(0.2);
    let whole = painted(|p| truth.signed_distance(p));
    let mut m = MetrologyModel::new();
    m.add(rectangle(&truth)).unwrap();
    let r = m
        .apply(whole.as_view(), &Similarity2f::identity())
        .remove(0);
    let r = r.expect("a rectangle");
    assert_eq!((r.status(), r.hits.len()), (FitStatus::Converged, 32));
    let MetrologyFit::Rectangle(fit) = &r.fit else {
        panic!("a rectangle")
    };
    let got = fit.rect.as_ref().expect("a rectangle").model;
    assert!((got.half_size - truth.half_size).norm() < 0.03, "{got:?}");

    // Side 1, in the direction angle + 90°, under a cover.
    let v = Vec2f::new(-truth.angle.sin(), truth.angle.cos());
    let covered = painted(|p| {
        let side = (p - truth.center).dot(&v) - 14.0;
        truth.signed_distance(p).max(side)
    });
    let r = m
        .apply(covered.as_view(), &Similarity2f::identity())
        .remove(0);
    let r = r.expect("three sides");
    // Side 1 and, on the sides next to it, the two calipers each that the cover reaches.
    assert_eq!((r.status(), r.hits.len()), (FitStatus::Incomplete, 20));
    assert_eq!(r.n_used(), 20);
    assert!(r.rms() < 0.05 && r.max_dev() < 0.2);
    let MetrologyFit::Rectangle(fit) = &r.fit else {
        panic!("a rectangle")
    };
    assert_eq!(
        fit.sides[1],
        Err(Error::InsufficientData { need: 2, got: 0 })
    );
    assert!(fit.rect.is_err() && fit.sides[3].is_ok());

    let trace = explain_model(&m, covered.as_view(), &Similarity2f::identity()).remove(0);
    assert_eq!(trace.result.expect("three sides"), r);
    let why: Vec<_> = trace.calipers.iter().map(|c| c.trace.reject).collect();
    for (i, reject) in why.iter().enumerate() {
        let expected = (6..18).contains(&i).then_some(RejectReason::NoEdge);
        assert_eq!(*reject, expected, "caliper {i}");
    }

    let nothing = painted(|_| 1.0);
    assert!(matches!(
        apply(&nothing, rectangle(&truth)),
        Err(Error::InsufficientData { .. })
    ));
}

#[test]
fn a_model_measures_a_slot_and_an_ellipse() {
    let truth = Slot2f {
        center: Point2f::new(81.0, 60.0),
        half_length: 30.0,
        radius: 20.0,
        angle: -0.4,
    };
    let object = MetrologyObject {
        caliper_half_width: 2.0,
        ..MetrologyObject::new(MetrologyShape::Slot {
            center: truth.center,
            half_length: truth.half_length,
            radius: truth.radius,
            angle: truth.angle,
        })
    };
    let img = painted(|p| truth.signed_distance(p));
    let Ok(MetrologyFit::Slot(fit)) = apply(&img, object) else {
        panic!("a slot")
    };
    let got = fit.slot.expect("a slot").model;
    assert!((got.radius - 20.0).abs() < 0.03 && (got.half_length - 30.0).abs() < 0.05);

    // The semi-axes in either order.
    for (semi_axes, angle) in [
        (Vec2f::new(40.0, 25.0), 0.3),
        (Vec2f::new(25.0, 40.0), 0.3 + FRAC_PI_2),
    ] {
        let (s, c) = 0.3f32.sin_cos();
        let img = painted(|p| {
            let d = p - Point2f::new(80.0, 60.0);
            let (u, v) = ((d.x * c + d.y * s) / 40.0, (d.y * c - d.x * s) / 25.0);
            let q = u.hypot(v);
            (q - 1.0) * q / (u / 40.0).hypot(v / 25.0).max(1e-3)
        });
        let object = MetrologyObject::new(MetrologyShape::Ellipse {
            center: Point2f::new(80.0, 60.0),
            semi_axes,
            angle,
        });
        let Ok(MetrologyFit::Ellipse(fit)) = apply(&img, object) else {
            panic!("an ellipse")
        };
        assert!((fit.model.semi_axes - Vec2f::new(40.0, 25.0)).norm() < 0.05);
    }
}

/// Every caliper keeps its averaging width and the margin clear of the corners.
#[test]
fn calipers_keep_clear_of_corners() {
    let truth = plate(0.0);
    let mut m = MetrologyModel::new();
    m.add(MetrologyObject {
        n_calipers: 13,
        ..rectangle(&truth)
    })
    .unwrap();
    let fixture = Similarity2f::new(Vec2f::new(5.0, 7.0), 0.0, 2.0);
    let placed = layout(&m, &fixture).remove(0).expect("room for all");
    assert_eq!(placed.len(), 13);
    let mut per_side = [0; 4];
    for p in &placed {
        let CaliperShape::Rect(r) = p.shape else {
            panic!("a rectangle")
        };
        let d = r.center - (fixture * truth.center);
        let k = (r.angle / FRAC_PI_2).round() as usize;
        per_side[k] += 1;
        let along = if k.is_multiple_of(2) { d.y } else { d.x };
        let half = [28.0, 45.0][k % 2];
        assert!(along.abs() <= 2.0 * (half - 3.0 - 2.0) + 1e-3, "{r:?}");
    }
    assert_eq!(per_side, [4, 3, 3, 3]);
}

#[test]
fn objects_without_room_or_calipers_are_config_errors() {
    let img = painted(|_| 1.0);
    let base = rectangle(&plate(0.0));
    let slot = |half_length, radius| MetrologyShape::Slot {
        center: Point2f::new(80.0, 60.0),
        half_length,
        radius,
        angle: 0.0,
    };
    let ellipse = |x, y| MetrologyShape::Ellipse {
        center: Point2f::new(80.0, 60.0),
        semi_axes: Vec2f::new(x, y),
        angle: 0.0,
    };
    let flat = MetrologyShape::Rectangle {
        center: Point2f::new(80.0, 60.0),
        half_size: Vec2f::new(40.0, 5.0),
        angle: 0.0,
    };
    let with = |shape| MetrologyObject { shape, ..base };
    for bad in [
        MetrologyObject {
            n_calipers: 7,
            ..base
        },
        MetrologyObject {
            n_calipers: 11,
            ..with(slot(30.0, 20.0))
        },
        MetrologyObject {
            corner_margin: -1.0,
            ..base
        },
        MetrologyObject {
            corner_margin: f32::NAN,
            ..base
        },
        MetrologyObject {
            corner_margin: 40.0,
            ..base
        },
        with(flat),
        with(slot(4.0, 20.0)),
        with(slot(30.0, 0.0)),
        with(slot(30.0, 3.0)),
        with(slot(f32::NAN, 20.0)),
        with(ellipse(30.0, 0.0)),
        with(ellipse(f32::NAN, 20.0)),
        with(ellipse(f32::INFINITY, 20.0)),
    ] {
        let got = apply(&img, bad);
        assert!(
            matches!(got, Err(Error::InvalidConfig(_))),
            "{bad:?}: {got:?}"
        );
    }
}

/// A side of four points with one outlier: the other three lie on a line, and the fit finds it
/// whichever point is off and however far.
#[test]
fn an_outlier_among_four_points_does_not_cost_the_rectangle() {
    let truth = rect(0.3);
    let good = on_rect(&truth, 4);
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.25 },
        ..FitConfig::default()
    };
    for (side, i) in (0..4).flat_map(|s| (0..4).map(move |i| (s, i))) {
        for far in [-8.0f32, -2.0, -0.6, 0.6, 2.0, 8.0] {
            let mut sides = good.clone();
            let turn = truth.angle + side as f32 * FRAC_PI_2;
            sides[side][i] += Vec2f::new(turn.cos(), turn.sin()) * far;
            let what = format!("side {side}, point {i}, {far} px");
            let got = fit(&sides, &cfg)
                .rect
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(!got.inliers.contains(&((4 * side + i) as u32)), "{what}");
            let off = (got.model.half_size - truth.half_size).norm();
            assert!(off < 1e-2, "{what}: {off}");
        }
    }
}
