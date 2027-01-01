//! `profile` on points with exact truth: definitions, frames, invariance and every reason for no
//! result. What it does on rendered images is in `tests/accuracy/laser_features.rs`.

use vision_metrology::fit::{Fit, FitConfig, FitStatus, RobustLoss};
use vision_metrology::metric::LaserPlane;
use vision_metrology::profile::*;
use vision_metrology::relate::{Measured, MeasuredPoint, point_line_distance};
use vision_metrology::{Error, Line2f, Point2f, Point3f, Vec2f, Vec3f};

const PITCH: f64 = 0.05;

/// Points every `PITCH` mm over -10 to 10 mm, off by independent noise of `noise` mm.
fn sample(z: impl Fn(f64) -> Option<f64>, noise: f64, seed: u64) -> Vec<Option<Point2f>> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut normal = || {
        (0..12)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .sum::<f64>()
    };
    (0..=400)
        .map(|i| {
            let x = -10.0 + PITCH * f64::from(i);
            let e = noise * normal();
            z(x).map(|z| Point2f::new(x as f32, (z + e) as f32))
        })
        .collect()
}

fn two_levels(rise: f64, tilt: f64) -> impl Fn(f64) -> Option<f64> {
    move |x| Some(tilt * x + if x > 0.0 { rise } else { 0.0 })
}

fn pieces(p: &Profile, a: std::ops::Range<f32>, b: std::ops::Range<f32>) -> [Fit<Line2f>; 2] {
    let cfg = PieceConfig::default();
    [a, b].map(|r| p.line(r, &cfg).unwrap().fit.unwrap())
}

fn close(m: Measured, want: f64, tol: f64) {
    assert!((m.value - want).abs() < tol, "{} for {want}", m.value);
}

/// A part turned in the frame of its profile. The step is square to the datum, and signed by up.
#[test]
fn a_step_turns_with_the_part() {
    let points = sample(two_levels(1.0, 0.0), 0.0, 3);
    for deg in [-30.0f32, -5.0, 0.0, 10.0, 40.0] {
        let (s, c) = deg.to_radians().sin_cos();
        let turn = |p: Point2f| Point2f::new(c * p.x - s * p.y, s * p.x + c * p.y);
        let p = Profile::new(points.iter().map(|p| p.map(turn)).collect());
        // Ranges on the turned faces.
        let [a, b] = pieces(
            &p,
            -8.0 * c..-c,
            turn(Point2f::new(1.0, 1.0)).x..turn(Point2f::new(8.0, 1.0)).x,
        );
        close(step(&a, &b, 0.01).unwrap().height.unwrap(), 1.0, 1e-4);
        close(step(&b, &a, 0.01).unwrap().height.unwrap(), -1.0, 1e-4);
    }
}

/// The pieces are not parallel: the step is taken midway between their facing ends.
#[test]
fn a_step_between_tilted_pieces_is_taken_at_the_step() {
    let p = Profile::new(sample(
        |x| Some(if x > 0.0 { 1.0 + 0.05 * x } else { 0.0 }),
        0.0,
        1,
    ));
    let [a, b] = pieces(&p, -9.0..-1.0, 1.0..9.0);
    let s = step(&a, &b, 0.1).unwrap();
    // The ends are at -1.05 or -1.0 and 1.0, so the middle is within half a sample of 0.
    close(s.height.unwrap(), 1.0, 0.002);
    close(s.angle, 0.05f64.atan(), 1e-5);
    assert_eq!(
        step(&a, &b, 0.01).unwrap().height,
        Err(StepReject::TooOblique)
    );
    assert_eq!(step(&a, &a, 0.1).unwrap().height, Err(StepReject::Overlap));
    for bad in [-0.1, f64::NAN, 1.6] {
        assert!(matches!(step(&a, &b, bad), Err(Error::InvalidConfig(_))));
    }
}

/// All the features of one profile, in the units of the profile.
fn all(points: Vec<Option<Point2f>>, scale: f32, mirrored: bool) -> Vec<Measured> {
    let p = Profile::new(points);
    let r = |a: f32, b: f32| {
        // Between two samples, so that turning the range over takes the same ones.
        let (a, b) = (a + 0.02, b + 0.02);
        let (a, b) = if mirrored { (-b, -a) } else { (a, b) };
        a * scale..b * scale
    };
    let cfg = PieceConfig::default();
    let line = |a, b| p.line(r(a, b), &cfg).unwrap().fit.unwrap();
    let (left, flank, sheet) = (line(-9.5, -6.5), line(-5.5, -3.5), line(-2.5, 0.8));
    let c = corner(&left, &flank).unwrap();
    let ribbon = p.circle(r(1.5, 4.5), &cfg).unwrap().fit.unwrap();
    let area = p.area(r(0.9, 5.1), &sheet, 0.3 * scale).unwrap();
    let top = p
        .extremum(r(0.9, 5.1), Extreme::Highest, Some(&sheet), scale)
        .unwrap()
        .unwrap();
    let right = line(6.5, 9.5);
    vec![
        c.angle,
        vision_metrology::relate::diameter(&ribbon),
        area.net,
        area.above,
        top.height,
        step(&sheet, &right, 0.2).unwrap().height.unwrap(),
    ]
}

/// A flat, a flank down to a sheet with a round ribbon on it, and a level 0.7 higher.
fn part(x: f64) -> Option<f64> {
    Some(if x < -6.0 {
        2.0
    } else if x < -3.0 {
        2.0 - (x + 6.0) * 2.0 / 3.0
    } else if x < 5.0 {
        let d: f64 = 4.0 - (x - 3.0) * (x - 3.0);
        (d.max(0.0).sqrt() - 1.0).max(0.0)
    } else if x > 6.0 {
        0.7
    } else {
        0.0
    })
}

#[test]
fn features_do_not_depend_on_order_side_place_or_unit() {
    let points = sample(part, 0.004, 5);
    let base = all(points.clone(), 1.0, false);
    // The ribbon: a circle of radius 2 that rises 1 over the sheet.
    let half = 60f64.to_radians();
    for (m, want) in base.iter().zip([
        std::f64::consts::PI - (2.0f64 / 3.0).atan(),
        4.0,
        4.0 * (half - half.sin() * half.cos()),
        4.0 * (half - half.sin() * half.cos()),
        1.0,
        0.7,
    ]) {
        close(*m, want, 0.01);
        assert!(m.sigma.unwrap() < 0.02, "{m:?}");
    }
    let compare = |name: &str, other: Vec<Measured>, scale: f64| {
        for (i, (a, b)) in base.iter().zip(&other).enumerate() {
            let k = [1.0, scale, scale * scale, scale * scale, scale, scale][i];
            assert!(
                (b.value / k - a.value).abs() < 2e-4,
                "{name} {i}: {a:?} {b:?}"
            );
            let ratio = b.sigma.unwrap() / k / a.sigma.unwrap();
            assert!((ratio - 1.0).abs() < 0.02, "{name} {i}: {a:?} {b:?}");
        }
    };
    let mut reversed = points.clone();
    reversed.reverse();
    compare("reversed", all(reversed, 1.0, false), 1.0);
    let map = |f: &dyn Fn(Point2f) -> Point2f| points.iter().map(|p| p.map(f)).collect::<Vec<_>>();
    compare(
        "mirrored",
        all(map(&|p| Point2f::new(-p.x, p.y)), 1.0, true),
        1.0,
    );
    compare(
        "up",
        all(map(&|p| Point2f::new(p.x, p.y - 300.0)), 1.0, false),
        1.0,
    );
    compare("metres", all(map(&|p| p * 1e-3), 1e-3, false), 1e-3);
    compare("micrometres", all(map(&|p| p * 1e3), 1e3, false), 1e3);
}

/// The stated standard deviation of each dimension against its spread over 600 profiles, for noise
/// that is independent from sample to sample. A piece this short is taken to be correlated four
/// times, so each states twice its spread.
#[test]
fn every_dimension_states_its_spread() {
    const NAMES: [&str; 13] = [
        "corner",
        "diameter",
        "net",
        "above",
        "crown",
        "step",
        "oblique step",
        "its angle",
        "gap",
        "corner x",
        "corner y",
        "end",
        "below",
    ];
    let exact = |x: f32, y: f32| {
        let line = Line2f {
            p: Point2f::new(-20.0, -20.0),
            dir: Vec2f::new(x, y),
        };
        Fit::<Line2f>::known(line, (-1.0, 1.0), Some(nalgebra::Matrix2::zeros())).unwrap()
    };
    let cfg = PieceConfig::default();
    let once = |seed: u64| -> Vec<Measured> {
        let points = sample(part, 0.01, seed);
        let mut all = all(points.clone(), 1.0, false);
        let p = Profile::new(points);
        let line = |a: f32, b: f32| p.line(a..b, &cfg).unwrap().fit.unwrap();
        let (left, flank) = (line(-9.5, -6.5), line(-5.5, -3.5));
        let oblique = step(&left, &flank, 1.0).unwrap();
        all.extend([oblique.height.unwrap(), oblique.angle]);
        // A turn of the first face moves a point far below it along the seam.
        let round = Sheet {
            face: left.clone(),
            edge: SheetEdge::Round(p.circle(1.5..4.5, &cfg).unwrap().fit.unwrap()),
        };
        let far = Sheet {
            face: line(6.5, 9.5),
            edge: SheetEdge::Point(MeasuredPoint {
                x: 9.0,
                y: -20.0,
                covariance: Some(nalgebra::Matrix2::zeros()),
                status: FitStatus::Converged,
            }),
        };
        all.push(seam(&round, &far, 0.2).unwrap().gap.unwrap());
        let at = corner(&left, &flank).unwrap().point;
        let end = p.end_of_face(&left, FaceEnd::Right, 0.1).unwrap().unwrap();
        all.push(point_line_distance(at, &exact(0.0, 1.0)));
        all.push(point_line_distance(at, &exact(1.0, 0.0)));
        all.push(point_line_distance(end, &exact(1.0, 0.0)));
        // Below a level at the height of the first face.
        all.push(p.area(0.9..5.1, &left, 0.3).unwrap().below);
        all
    };
    let trials: Vec<Vec<Measured>> = (1..=600).map(once).collect();
    let n = trials.len() as f64;
    for (i, name) in NAMES.iter().enumerate() {
        let mean = trials.iter().map(|t| t[i].value).sum::<f64>() / n;
        let seen = trials
            .iter()
            .map(|t| (t[i].value - mean).powi(2))
            .sum::<f64>()
            / n;
        let stated = trials
            .iter()
            .map(|t| t[i].sigma.unwrap().powi(2))
            .sum::<f64>()
            / n;
        let ratio = (stated / seen).sqrt();
        assert!((1.85..2.35).contains(&ratio), "{name}: {ratio}");
    }
}

#[test]
fn a_piece_that_is_not_there_says_why() {
    let cfg = PieceConfig::default();
    let robust = PieceConfig {
        fit: FitConfig {
            loss: RobustLoss::Tukey { c: 0.05 },
            ..FitConfig::default()
        },
        ..cfg.clone()
    };
    let p = Profile::new(sample(
        |x| (!(2.0..4.0).contains(&x)).then_some(if x > 7.0 { 1.0 } else { 0.0 }),
        0.002,
        1,
    ));
    let why = |r: std::ops::Range<f32>, cfg: &PieceConfig| p.line(r, cfg).unwrap().fit.unwrap_err();
    assert_eq!(why(-9.0..-8.8, &cfg), PieceReject::TooFewPoints);
    assert_eq!(why(20.0..30.0, &cfg), PieceReject::TooFewPoints);
    assert_eq!(why(0.0..6.0, &cfg), PieceReject::Hole);
    // The range reaches past the end of the profile.
    assert_eq!(why(6.0..14.0, &cfg), PieceReject::Hole);
    assert_eq!(why(5.0..9.0, &robust), PieceReject::OtherShape);
    let hole = p.line(0.0..6.0, &cfg).unwrap();
    assert!(
        (hole.longest_hole - 2.05).abs() < 0.06,
        "{}",
        hole.longest_hole
    );
    // Exact points on a line are no circle.
    let line = Profile::new(sample(|_| Some(0.0), 0.0, 1));
    assert_eq!(
        line.circle(0.0..5.0, &cfg).unwrap().fit.unwrap_err(),
        PieceReject::Undetermined
    );
    assert_eq!(PieceReject::Hole.to_string(), "a hole in the range");
}

#[test]
fn a_setting_that_means_nothing_is_an_error() {
    let p = Profile::new(sample(|_| Some(0.0), 0.0, 1));
    let cfg = PieceConfig::default();
    let bad = |r: Result<Piece<Line2f>, Error>| assert!(matches!(r, Err(Error::InvalidConfig(_))));
    #[allow(clippy::reversed_empty_ranges)]
    for r in [1.0..1.0, 2.0..1.0, f32::NAN..1.0, 0.0..f32::INFINITY] {
        bad(p.line(r, &cfg));
    }
    for cfg in [
        PieceConfig {
            max_hole: 0.0,
            ..cfg.clone()
        },
        PieceConfig {
            max_hole: f32::NAN,
            ..cfg.clone()
        },
        PieceConfig {
            min_used: 1.5,
            ..cfg.clone()
        },
        PieceConfig {
            correlation: Some(0.5),
            ..cfg.clone()
        },
        PieceConfig {
            fit: FitConfig {
                loss: RobustLoss::Tukey { c: 0.0 },
                ..FitConfig::default()
            },
            ..cfg.clone()
        },
    ] {
        bad(p.line(0.0..1.0, &cfg));
        // Also where there is nothing to fit.
        bad(p.line(50.0..51.0, &cfg));
    }
    let [a, _] = pieces(&p, -5.0..0.0, 1.0..5.0);
    for v in [0.0, -1.0, f32::NAN] {
        assert!(p.area(0.0..1.0, &a, v).is_err());
        assert!(p.extremum(0.0..1.0, Extreme::Highest, None, v).is_err());
        assert!(p.end_of_face(&a, FaceEnd::Left, v).is_err());
    }
}

#[test]
fn tiny_and_damaged_profiles() {
    let cfg = PieceConfig::default();
    let nan = Some(Point2f::new(f32::NAN, 0.0));
    let inf = Some(Point2f::new(0.0, f32::INFINITY));
    let one = Some(Point2f::new(0.0, 0.0));
    let datum = Fit::<Line2f>::known(
        Line2f {
            p: Point2f::new(0.0, 0.0),
            dir: Vec2f::new(1.0, 0.0),
        },
        (-1.0, 1.0),
        None,
    )
    .unwrap();
    for points in [
        vec![],
        vec![None],
        vec![one],
        vec![nan, inf, None],
        vec![one; 20],
    ] {
        let p = Profile::new(points);
        assert!(p.line(-1.0..1.0, &cfg).unwrap().fit.is_err());
        assert!(p.circle(-1.0..1.0, &cfg).unwrap().fit.is_err());
        let a = p.area(-1.0..1.0, &datum, 0.5).unwrap();
        assert_eq!((a.net.value, a.length, a.missing), (0.0, 0.0, 2.0));
        let e = p.extremum(-1.0..1.0, Extreme::Highest, None, 0.5).unwrap();
        assert_eq!(e.unwrap_err(), ExtremumReject::TooFewPoints);
        assert_eq!(p.end_of_face(&datum, FaceEnd::Right, 0.1).unwrap(), None);
    }
    assert_eq!(Profile::new(vec![nan, one]).points(), [None, one]);
    // Lost samples do not move a piece, and its points are listed by their place in the profile.
    let mut points = sample(two_levels(0.0, 0.2), 0.0, 1);
    for i in (0..400).step_by(3) {
        points[i] = if i % 2 == 0 { None } else { nan };
    }
    let fit = Profile::new(points)
        .line(-5.0..5.0, &cfg)
        .unwrap()
        .fit
        .unwrap();
    assert!((fit.model.dir.y / fit.model.dir.x - 0.2).abs() < 1e-5);
    assert!(
        fit.inliers
            .iter()
            .all(|i| i % 3 != 0 && (100..300).contains(i))
    );
}

#[test]
fn an_area_reports_what_is_missing_and_cuts_at_the_range() {
    // A tent of height 1 over -1 to 1, on a tilted sheet.
    let tilt = 0.2f64;
    let tent = move |x: f64| Some(tilt * x + (1.0 - x.abs()).max(0.0));
    let sheet = |p: &Profile| pieces(p, -9.0..-2.0, 2.0..9.0)[0].clone();
    let p = Profile::new(sample(tent, 0.0, 1));
    let a = p.area(-3.0..3.0, &sheet(&p), 0.2).unwrap();
    // The area does not depend on the direction in which it is taken.
    close(a.net, 1.0, 1e-3);
    close(a.below, 0.0, 1e-4);
    assert!(a.missing < 1e-6 && (a.length - 6.0).abs() < 1e-6);
    // Cut through the tent.
    let level = Profile::new(sample(|x| Some((1.0 - x.abs()).max(0.0)), 0.0, 1));
    let half = level.area(0.012..3.0, &sheet(&level), 0.2).unwrap();
    close(half.net, 0.5 * 0.988 * 0.988, 1e-4);
    // Without the points of the right half of the tent, its area is missing and not made up.
    let tent = |x: f64| Some((1.0 - x.abs()).max(0.0));
    let holed = sample(|x| tent(x).filter(|_| !(0.01..0.99).contains(&x)), 0.0, 1);
    let a = Profile::new(holed)
        .area(-3.0..3.0, &sheet(&level), 0.2)
        .unwrap();
    close(a.net, 0.5, 1e-3);
    assert!((a.missing - 1.0).abs() < 1e-3, "{}", a.missing);
    // A groove is below.
    let groove = Profile::new(sample(|x| Some(-(1.0 - x.abs()).max(0.0)), 0.0, 1));
    let a = groove.area(-3.0..3.0, &sheet(&groove), 0.2).unwrap();
    close(a.below, 1.0, 1e-3);
    close(a.net, -1.0, 1e-3);
    // Past the end of the profile.
    let a = p.area(9.0..12.0, &sheet(&p), 0.2).unwrap();
    assert!((a.missing - 2.0).abs() < 1e-3 && (a.length - 1.0).abs() < 1e-3);
}

#[test]
fn a_gap_between_round_and_sharp_edges() {
    let cfg = PieceConfig::default();
    // Radius 1 on both sides, the outermost points at -0.4 and 0.6; the right sheet is 0.2 higher.
    let sheets = |x: f64| {
        let (inside, level) = if x < 0.1 {
            (-0.4 - x, 0.0)
        } else {
            (x - 0.6, 0.2)
        };
        (inside >= 0.0).then(|| {
            let d = (1.0 - inside).max(0.0);
            level - 1.0 + (1.0 - d * d).sqrt()
        })
    };
    let p = Profile::new(sample(sheets, 0.0, 1));
    let sheet = |face: std::ops::Range<f32>, edge: std::ops::Range<f32>| Sheet {
        face: p.line(face, &cfg).unwrap().fit.unwrap(),
        edge: SheetEdge::Round(p.circle(edge, &cfg).unwrap().fit.unwrap()),
    };
    let (a, b) = (sheet(-9.0..-1.5, -1.4..-0.41), sheet(1.7..9.0, 0.61..1.6));
    let s = seam(&a, &b, 0.1).unwrap();
    close(s.gap.unwrap(), 1.0, 1e-3);
    close(s.flush.height.unwrap(), 0.2, 1e-4);
    let back = seam(&b, &a, 0.1).unwrap();
    close(back.gap.unwrap(), 1.0, 1e-3);
    close(back.flush.height.unwrap(), -0.2, 1e-4);

    let point = |x, y| {
        SheetEdge::Point(MeasuredPoint {
            x,
            y,
            covariance: None,
            status: FitStatus::Converged,
        })
    };
    let sharp = |a: f64, b: f64| {
        let s = seam(
            &Sheet {
                edge: point(a, 0.0),
                ..sheet_of(&p)
            },
            &Sheet {
                edge: point(b, 0.0),
                ..b_of(&p)
            },
            0.1,
        );
        s.unwrap().gap
    };
    close(sharp(-0.3, 0.1).unwrap(), 0.4, 1e-6);
    assert_eq!(sharp(0.1, 0.0), Err(SeamReject::Closed));
}

fn sheet_of(p: &Profile) -> Sheet {
    let face = p
        .line(-9.0..-1.5, &PieceConfig::default())
        .unwrap()
        .fit
        .unwrap();
    Sheet {
        face,
        edge: SheetEdge::Point(Point2f::new(0.0, 0.0).into()),
    }
}

fn b_of(p: &Profile) -> Sheet {
    let face = p
        .line(1.7..9.0, &PieceConfig::default())
        .unwrap()
        .fit
        .unwrap();
    Sheet {
        face,
        edge: SheetEdge::Point(Point2f::new(0.0, 0.0).into()),
    }
}

/// Without a brightness: half a sample past the last one, or where the profile crosses the drop.
#[test]
fn the_end_of_a_face() {
    let p = Profile::new(sample(
        |x| (x.abs() < 3.0).then_some(0.0).or((x > 5.0).then_some(-1.0)),
        0.0,
        1,
    ));
    let face = p
        .line(-2.0..2.0, &PieceConfig::default())
        .unwrap()
        .fit
        .unwrap();
    for (end, want) in [(FaceEnd::Left, -2.975), (FaceEnd::Right, 2.975)] {
        let e = p.end_of_face(&face, end, 0.1).unwrap().unwrap();
        assert!((e.x - want).abs() < 0.03, "{end:?}: {}", e.x);
        let sd = e.covariance.unwrap()[(0, 0)].sqrt();
        assert!((sd / (PITCH / 12f64.sqrt()) - 1.0).abs() < 0.02, "{sd}");
    }
    // A bevel of 45 degrees from x = 3 leaves the face by 0.1 at 3.1.
    let p = Profile::new(sample(|x| Some((3.0 - x).min(0.0)), 0.0, 1));
    let e = p.end_of_face(&face, FaceEnd::Right, 0.1).unwrap().unwrap();
    assert!((e.x - 3.1).abs() < 1e-3, "{}", e.x);
    // To the left the face goes on to the edge of the image.
    assert_eq!(p.end_of_face(&face, FaceEnd::Left, 0.1).unwrap(), None);
}

#[test]
fn a_frame_keeps_up_and_drops_the_feed() {
    let f = ProfileFrame::new(
        Point3f::new(1.0, 2.0, 3.0),
        Vec3f::new(5.0, 0.0, 1.0),
        Vec3f::new(0.0, 0.0, 2.0),
    )
    .unwrap();
    assert_eq!(
        f.project(Point3f::new(4.0, 50.0, 7.0)),
        Point2f::new(3.0, 4.0)
    );
    let xz = ProfileFrame::xz().project(Point3f::new(4.0, 50.0, 7.0));
    assert_eq!(xz, Point2f::new(4.0, 7.0));
    let o = Point3f::origin();
    for (a, u) in [
        (Vec3f::z(), Vec3f::z()),
        (Vec3f::zeros(), Vec3f::z()),
        (Vec3f::new(f32::NAN, 0.0, 0.0), Vec3f::z()),
    ] {
        assert!(matches!(
            ProfileFrame::new(o, a, u),
            Err(Error::Degenerate(_))
        ));
    }
}

/// The axes of a sheet's frame lie in the sheet and do not jump over the range of calibrations a
/// head can have.
#[test]
fn the_frame_of_a_sheet_is_steady() {
    let mut last: Option<ProfileFrame> = None;
    for deg in (-85..=80).step_by(1) {
        for sign in [1.0, -1.0] {
            // The normal turns about the x axis; the sheet passes 400 mm in front of the camera or
            // closer.
            let (s, c) = f64::from(deg).to_radians().sin_cos();
            let n = Vec3f::new(0.02, c as f32, s as f32) * sign;
            let d = -(300.0 * s + 150.0 * c) as f32 * sign;
            let Ok(sheet) = LaserPlane::new(n, d) else {
                continue;
            };
            let Ok(f) = ProfileFrame::of_sheet(&sheet) else {
                continue;
            };
            assert!(
                f.up().dot(&sheet.normal()).abs() < 1e-5
                    && f.across().dot(&sheet.normal()).abs() < 1e-5
            );
            assert!(f.up().z < 0.0, "towards the camera");
            let on = f.origin().coords.dot(&sheet.normal()) + sheet.offset();
            assert!(on.abs() < 1e-3);
            let side = (sheet.offset(), d);
            if let Some(l) = last.filter(|_| deg > -20) {
                assert!(
                    l.up().dot(&f.up()) > 0.99 && l.across().dot(&f.across()) > 0.99,
                    "{deg} {side:?}"
                );
            }
            last = Some(f);
        }
    }
    assert!(ProfileFrame::of_sheet(&LaserPlane::new(Vec3f::z(), -300.0).unwrap()).is_err());
}

/// Two samples in a row that are off by less than 5 times the scatter are noise, whatever drop the
/// caller gave.
#[test]
fn a_drop_within_the_noise_does_not_end_a_face() {
    // From -10 to 4 mm, and nothing after that.
    let mut points = sample(|x| (x < 4.01).then_some(0.0), 0.05, 5);
    for i in [260, 261] {
        points[i].as_mut().unwrap().y = 0.12;
    }
    let p = Profile::new(points);
    let face = p.line(-9.0..2.0, &PieceConfig::default()).unwrap();
    let end = p.end_of_face(&face.fit.unwrap(), FaceEnd::Right, 0.1);
    // Half a sample past the last one.
    assert!((end.unwrap().unwrap().x - 4.025).abs() < 1e-3);
}

/// A ribbon 6 mm wide and 1 mm high, a segment of a circle.
fn ribbon(x: f64) -> f64 {
    if x.abs() < 3.0 {
        (25.0 - x * x).sqrt() - 4.0
    } else {
        0.0
    }
}

#[test]
fn the_top_of_a_parabola_is_between_the_samples() {
    let hill = |x: f64| -0.1 * x * x + 0.3 * x;
    for (sign, extreme) in [(1.0, Extreme::Highest), (-1.0, Extreme::Lowest)] {
        let p = Profile::new(sample(|x| Some(sign * hill(x)), 0.0, 1));
        let top = |r| p.extremum(r, extreme, None, 1.0).unwrap();
        let found = top(-3.0..5.0).unwrap();
        close(found.height, sign * 0.225, 1e-5);
        assert!((found.point.x - 1.5).abs() < 1e-3, "{found:?}");
        assert_eq!(top(2.0..5.0).unwrap_err(), ExtremumReject::AtEnd);
    }
}

/// What is no crown, under noise: the parabola of a window over an edge stands above the surface, the
/// highest sample of a slope lies inside the range now and then, and the highest sample beside a hole
/// is not the crown that is missing.
#[test]
fn a_crown_that_is_not_there_says_why() {
    type Shape = fn(f64) -> Option<f64>;
    let cases: [(&str, Shape, Option<ExtremumReject>); 8] = [
        ("a ribbon", |x| Some(ribbon(x)), None),
        (
            "without one sample, and a hole elsewhere",
            |x| ((x - 0.1).abs() > 0.01 && (x - 2.4).abs() > 0.4).then(|| ribbon(x)),
            None,
        ),
        (
            "a rib",
            |x| Some(if x.abs() < 2.0 { 1.0 } else { 0.0 }),
            Some(ExtremumReject::OtherShape),
        ),
        (
            "a ridge",
            |x| Some((3.0 - x.abs()).max(0.0)),
            Some(ExtremumReject::OtherShape),
        ),
        ("a ramp", |x| Some(0.02 * x), Some(ExtremumReject::AtEnd)),
        (
            "a small hole",
            |x| (x.abs() > 0.3).then(|| ribbon(x)),
            Some(ExtremumReject::Hole),
        ),
        (
            "a hole",
            |x| (x.abs() > 0.8).then(|| ribbon(x)),
            Some(ExtremumReject::Hole),
        ),
        (
            "a wide hole",
            |x| (x.abs() > 2.0).then(|| ribbon(x)),
            Some(ExtremumReject::Hole),
        ),
    ];
    for (name, shape, reject) in cases {
        for seed in 1..=50 {
            let p = Profile::new(sample(shape, 0.01, seed));
            let top = p.extremum(-4.0..4.0, Extreme::Highest, None, 1.0).unwrap();
            assert_eq!(top.err(), reject, "{name}, {seed}");
            if let Ok(top) = top {
                assert!(
                    (top.height.value - 1.0).abs() < 0.02,
                    "{name}, {seed}: {top:?}"
                );
            }
        }
    }
}

/// Five samples on each side of the point: 0.5 mm hold 11 of 0.05 mm, wherever the range begins.
#[test]
fn a_crown_needs_five_samples_on_each_side() {
    let p = Profile::new(sample(|x| Some(ribbon(x)), 0.0, 1));
    let top = |from: f32, width| {
        p.extremum(from..4.0, Extreme::Highest, None, width)
            .unwrap()
    };
    assert_eq!(top(-4.0, 0.42).unwrap_err(), ExtremumReject::TooFewPoints);
    for from in [-1.8, -1.6, -0.7] {
        assert!(top(from, 0.5).is_ok(), "{from}");
    }
}

/// The edge lies anywhere between the last sample of the face and the first one of the floor.
#[test]
fn a_face_ends_halfway_to_the_floor_beside_it() {
    for floor in [-0.3, -0.5, -3.0, 0.4] {
        let mut sum = 0.0;
        for i in 0..50 {
            let edge = 2.0 + 0.001 * f64::from(i);
            let p = Profile::new(sample(|x| Some(if x < edge { 0.0 } else { floor }), 0.0, 1));
            let face = p.line(-9.0..1.5, &PieceConfig::default()).unwrap();
            let end = p.end_of_face(&face.fit.unwrap(), FaceEnd::Right, 0.1);
            let e = end.unwrap().unwrap();
            sum += e.x - edge;
            assert!((e.x - edge).abs() < 0.0251, "{floor}: {} for {edge}", e.x);
        }
        assert!((sum / 50.0).abs() < 1e-3, "{floor}: {}", sum / 50.0);
    }
    // A chamfer still ends where it leaves the face by the drop.
    let p = Profile::new(sample(|x| Some((2.0 - x).min(0.0)), 0.0, 1));
    let face = p.line(-9.0..1.5, &PieceConfig::default()).unwrap();
    let e = p.end_of_face(&face.fit.unwrap(), FaceEnd::Right, 0.12);
    assert!((e.unwrap().unwrap().x - 2.12).abs() < 1e-3);
    // The last sample of the face lies off its line: the middle is that between it and the floor.
    let low = |x: f64| Some([0.0, -0.08, -0.3][usize::from(x > 1.98) + usize::from(x > 2.02)]);
    let p = Profile::new(sample(low, 0.0, 1));
    let face = p.line(-9.0..1.5, &PieceConfig::default()).unwrap();
    let e = p.end_of_face(&face.fit.unwrap(), FaceEnd::Right, 0.1);
    assert!((e.unwrap().unwrap().x - 2.025).abs() < 1e-3);
}

/// What a piece takes for its correlation does not jump with its length.
#[test]
fn the_sigma_of_a_piece_has_no_jump() {
    let p = Profile::new(sample(|_| Some(0.0), 0.01, 3));
    let factor = |n: usize| {
        let end = -10.0 + 0.05 * n as f32 - 0.02;
        let piece = p.line(-10.01..end, &PieceConfig::default()).unwrap();
        assert_eq!(piece.n_points, n);
        piece.correlation.unwrap()
    };
    assert_eq!([factor(30), factor(61), factor(250)], [4.0; 3]);
    let factors: Vec<f64> = (240..=400).map(factor).collect();
    assert!(factors.windows(2).all(|w| (w[1] - w[0]).abs() < 0.05));
    assert!((factors[160] - 2.5).abs() < 1e-9, "{}", factors[160]);
}
