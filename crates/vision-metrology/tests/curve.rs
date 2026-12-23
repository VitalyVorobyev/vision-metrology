//! `curve::Curve` on shapes with known geometry: lines, circles, a concave polygon and a
//! sine, with the edge cases a measured contour brings: reversed orientation, the seam of
//! a closed curve, duplicate and zero-length samples, and ambiguous nearest points.
//! Accuracy against sampling density is pinned in `tests/accuracy.rs`.

use std::f64::consts::TAU;

use vision_metrology::curve::{Curve, Side};
use vision_metrology::{Error, Point2f, Vec2f};

fn pts(xy: &[(f32, f32)]) -> Vec<Point2f> {
    xy.iter().map(|&(x, y)| Point2f::new(x, y)).collect()
}

/// `n` points of a circle about `(cx, cy)`, counter-clockwise with `y` up (positive
/// area), without the closing repeat.
fn circle(cx: f64, cy: f64, r: f64, n: usize) -> Vec<Point2f> {
    (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            Point2f::new((cx + r * a.cos()) as f32, (cy + r * a.sin()) as f32)
        })
        .collect()
}

/// An L: a 40 × 40 square with its upper-right 20 × 20 quarter removed, positive area.
/// Vertex 3, at (20, 20), is the reflex corner.
fn ell() -> Curve {
    Curve::closed(pts(&[
        (0.0, 0.0),
        (40.0, 0.0),
        (40.0, 20.0),
        (20.0, 20.0),
        (20.0, 40.0),
        (0.0, 40.0),
    ]))
    .unwrap()
}

fn close(a: Point2f, b: Point2f, tol: f32) -> bool {
    (a - b).norm() <= tol
}

fn angle_between(a: Vec2f, b: Vec2f) -> f32 {
    (a.x * b.y - a.y * b.x).atan2(a.dot(&b)).abs()
}

// ── construction ─────────────────────────────────────────────────────────

#[test]
fn construction_rejects_what_is_not_a_curve() {
    assert_eq!(
        Curve::open(pts(&[(1.0, 2.0)])).unwrap_err(),
        Error::InsufficientData { need: 2, got: 1 }
    );
    assert_eq!(
        Curve::closed(pts(&[(0.0, 0.0), (1.0, 0.0)])).unwrap_err(),
        Error::InsufficientData { need: 3, got: 2 }
    );
    assert_eq!(
        Curve::open(pts(&[(0.0, 0.0), (f32::NAN, 0.0)])).unwrap_err(),
        Error::Degenerate("curve has a non-finite point")
    );
    assert_eq!(
        Curve::open(pts(&[(3.0, 3.0), (3.0, 3.0), (3.0, 3.0)])).unwrap_err(),
        Error::Degenerate("curve has zero length")
    );
    assert_eq!(
        Curve::closed(pts(&[(3.0, 3.0); 4])).unwrap_err(),
        Error::Degenerate("curve has zero length")
    );
}

#[test]
fn a_closed_curve_drops_its_closing_repeat() {
    let square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
    let bare = Curve::closed(pts(&square)).unwrap();
    let mut repeated = pts(&square);
    repeated.push(repeated[0]);
    let repeat = Curve::closed(repeated).unwrap();
    assert_eq!(bare, repeat);
    assert_eq!(repeat.points().len(), 4);
    assert!(repeat.is_closed());
    assert_eq!(repeat.length(), 40.0);
    // The same points open: the repeat is a real fifth vertex, and nothing is dropped.
    let mut open = pts(&square);
    open.push(open[0]);
    let open = Curve::open(open).unwrap();
    assert_eq!(open.points().len(), 5);
    assert_eq!(open.signed_area(), None);
    // A repeat that leaves two points is not a closed curve.
    assert_eq!(
        Curve::closed(pts(&[(0.0, 0.0), (5.0, 0.0), (0.0, 0.0)])).unwrap_err(),
        Error::InsufficientData { need: 3, got: 2 }
    );
}

// ── lines ────────────────────────────────────────────────────────────────

#[test]
fn a_line_has_exact_length_frames_and_queries() {
    // A 3-4-5 line, 50 long, with uneven vertices.
    let line = Curve::open(pts(&[
        (10.0, 20.0),
        (16.0, 28.0),
        (31.0, 48.0),
        (40.0, 60.0),
    ]))
    .unwrap();
    assert_eq!(line.length(), 50.0);
    assert_eq!(line.arc_lengths(), vec![0.0, 10.0, 35.0, 50.0]);
    let t = Vec2f::new(0.6, 0.8);
    let n = Vec2f::new(-0.8, 0.6);
    let frames = line.frames(7.0).unwrap();
    for i in 0..4 {
        assert!((frames.tangents[i] - t).norm() < 1e-6, "tangent {i}");
        assert!((frames.normals[i] - n).norm() < 1e-6, "normal {i}");
        assert!(frames.curvature[i].abs() < 1e-7, "curvature {i}");
    }
    let mid = line.at(25.0).unwrap();
    assert!(close(mid.point, Point2f::new(25.0, 40.0), 1e-5));
    assert!((mid.tangent - t).norm() < 1e-6 && (mid.normal - n).norm() < 1e-6);
    assert_eq!(line.at(0.0).unwrap().point, Point2f::new(10.0, 20.0));
    assert_eq!(line.at(50.0).unwrap().point, Point2f::new(40.0, 60.0));
    // An open curve has no arc length outside its ends.
    assert_eq!(line.at(-0.001), None);
    assert_eq!(line.at(50.001), None);
    assert_eq!(line.at(f32::NAN), None);
}

#[test]
fn resampling_an_open_curve_keeps_its_ends_and_spaces_evenly() {
    let line = Curve::open(pts(&[
        (10.0, 20.0),
        (16.0, 28.0),
        (31.0, 48.0),
        (40.0, 60.0),
    ]))
    .unwrap();
    let even = line.resample(5.0).unwrap();
    assert_eq!(even.points().len(), 11);
    assert_eq!(even.points()[0], Point2f::new(10.0, 20.0));
    assert_eq!(even.points()[10], Point2f::new(40.0, 60.0));
    for (i, p) in even.points().iter().enumerate() {
        let want = Point2f::new(10.0 + 3.0 * i as f32, 20.0 + 4.0 * i as f32);
        assert!(close(*p, want, 1e-5), "station {i}: {p:?}");
    }
    // A spacing longer than the curve still gives its two ends.
    assert_eq!(line.resample(1000.0).unwrap().points().len(), 2);
    assert_eq!(line.resample_count(26).unwrap().points().len(), 26);
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(line.resample(bad), Err(Error::InvalidConfig(_))));
    }
    assert!(matches!(
        line.resample_count(1),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(line.resample(1e-6), Err(Error::InvalidConfig(_))));
}

// ── circles: frames, orientation, the seam ───────────────────────────────

#[test]
fn a_circle_has_radial_normals_and_constant_curvature() {
    let (r, n) = (50.0f64, 360);
    let c = Curve::closed(circle(100.0, 80.0, r, n)).unwrap();
    // The inscribed polygon's perimeter and area.
    let side = 2.0 * r * (TAU / 2.0 / n as f64).sin();
    assert!((f64::from(c.length()) - side * n as f64).abs() < 1e-3);
    let area = 0.5 * r * r * n as f64 * (TAU / n as f64).sin();
    assert!((f64::from(c.signed_area().unwrap()) - area).abs() < 0.05);

    let frames = c.frames(4.0).unwrap();
    for (i, p) in c.points().iter().enumerate() {
        // Positive area: +n points at the centre and curvature is +1/R, the seam included.
        let inward = (Point2f::new(100.0, 80.0) - p).normalize();
        assert!(
            angle_between(frames.normals[i], inward) < 2e-5,
            "normal {i}: {:?} vs {inward:?}",
            frames.normals[i]
        );
        assert!(
            (frames.curvature[i] - 0.02).abs() < 2e-5,
            "curvature {i}: {}",
            frames.curvature[i]
        );
        assert!(frames.tangents[i].dot(&frames.normals[i]).abs() < 1e-6);
    }
}

#[test]
fn a_circular_arc_has_one_curvature_up_to_its_ends() {
    let mut rng = 3;
    let mut worst = (0.0f64, String::new());
    // Radius, the largest turn between vertices, and how uneven the spacing is.
    for r in [0.5f64, 50.0, 2000.0] {
        for step in [0.02f64, 0.1, 0.5] {
            for uneven in [0.0, 0.3, 0.7] {
                for n in [3usize, 4, 5, 9, 41] {
                    for ends_twice in [false, true] {
                        let mut angle = 0.4f64;
                        let mut arc: Vec<Point2f> = (0..n)
                            .map(|_| {
                                let p = Point2f::new(
                                    (r * (2.0 + angle.cos())) as f32,
                                    (r * (angle.sin() - 3.0)) as f32,
                                );
                                angle += step * (1.0 - uneven * uniform(&mut rng));
                                p
                            })
                            .collect();
                        if ends_twice {
                            arc.insert(0, arc[0]);
                            arc.push(arc[arc.len() - 1]);
                        }
                        let curve = Curve::open(arc).unwrap();
                        for window in [0.4, 1.0, 2.0, 7.0f64] {
                            // A chord past a half-turn no longer follows the tangent.
                            let window = window.min(1.0 / step);
                            let window = (window * step * r) as f32;
                            for (sign, curve) in [(1.0, curve.clone()), (-1.0, curve.reversed())] {
                                let k = curve.frames(window).unwrap().curvature;
                                for (i, &k) in k.iter().enumerate() {
                                    let err = (f64::from(k) * r * sign - 1.0).abs();
                                    // The chords are shorter than the arc, and the points
                                    // are rounded to f32 at about 4r from the origin.
                                    let allowed = 0.25 * step * step + 2e-6 / (step * step);
                                    if err / allowed > worst.0 {
                                        worst = (
                                            err / allowed,
                                            format!(
                                                "r {r} step {step} uneven {uneven} n {n} window \
                                                 {window} twice {ends_twice} vertex {i}: κ·R = {}",
                                                f64::from(k) * r
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        worst.0 < 1.0,
        "{:.1} times the tolerance: {}",
        worst.0,
        worst.1
    );
}

#[test]
fn reversing_flips_normals_curvature_area_and_side() {
    let c = Curve::closed(circle(100.0, 80.0, 50.0, 360)).unwrap();
    let r = c.reversed();
    assert_eq!(r.points()[0], c.points()[0], "the seam stays put");
    assert_eq!(r.points()[1], c.points()[359]);
    assert_eq!(r.length(), c.length());
    assert_eq!(r.signed_area().unwrap(), -c.signed_area().unwrap());
    assert_eq!(r.reversed(), c);

    let (fc, fr) = (c.frames(4.0).unwrap(), r.frames(4.0).unwrap());
    for i in 0..360 {
        let j = (360 - i) % 360; // the same vertex in the reversed curve
        assert!((fc.tangents[i] + fr.tangents[j]).norm() < 1e-5);
        assert!((fc.normals[i] + fr.normals[j]).norm() < 1e-5);
        assert!((fc.curvature[i] + fr.curvature[j]).abs() < 1e-6);
    }
    let inside = Point2f::new(110.0, 85.0);
    let (a, b) = (
        c.nearest(inside, 0.1).unwrap(),
        r.nearest(inside, 0.1).unwrap(),
    );
    assert_eq!((a.side, b.side), (Side::Positive, Side::Negative));
    assert!((a.distance - b.distance).abs() < 1e-5);
    assert!(
        (a.s + b.s - c.length()).abs() < 1e-3,
        "s runs the other way"
    );
    assert_eq!(a.signed_distance(), -b.signed_distance());

    // An open curve reverses end for end.
    let open = Curve::open(pts(&[(0.0, 0.0), (10.0, 0.0), (10.0, 5.0)])).unwrap();
    assert_eq!(
        open.reversed().points(),
        pts(&[(10.0, 5.0), (10.0, 0.0), (0.0, 0.0)])
    );
}

#[test]
fn a_closed_curve_is_continuous_across_its_seam() {
    let c = Curve::closed(circle(0.0, 0.0, 30.0, 90)).unwrap();
    let total = c.length();
    // Arc length wraps: one turn on, one turn back, and the seam itself.
    for s in [0.0f32, 0.7, 12.5, total - 0.3] {
        let here = c.at(s).unwrap();
        for turns in [-2.0f32, -1.0, 1.0, 3.0] {
            let there = c.at(s + turns * total).unwrap();
            assert!(close(here.point, there.point, 2e-3), "s={s} turns={turns}");
            assert!((here.s - there.s).abs() < 2e-3 || (here.s - there.s).abs() > total - 2e-3);
        }
    }
    assert!(close(c.at(total).unwrap().point, c.points()[0], 1e-4));
    // The last segment is the closing one: just before the seam the point lies between
    // the last vertex and the first.
    let before = c.at(total - 0.5).unwrap().point;
    let (last, first) = (c.points()[89], c.points()[0]);
    assert!(
        ((before - last).norm() + (first - before).norm() - (first - last).norm()).abs() < 1e-4
    );

    // Rotating which vertex is first changes no vertex's frame.
    let mut rolled = c.points().to_vec();
    rolled.rotate_left(37);
    let rolled = Curve::closed(rolled).unwrap();
    let (f, g) = (c.frames(5.0).unwrap(), rolled.frames(5.0).unwrap());
    for i in 0..90 {
        let j = (i + 90 - 37) % 90;
        assert!((f.tangents[i] - g.tangents[j]).norm() < 1e-5, "tangent {i}");
        assert!(
            (f.curvature[i] - g.curvature[j]).abs() < 1e-6,
            "curvature {i}"
        );
    }

    // Resampling goes once round: first vertex kept, every chord equal, the closing one too.
    let even = c.resample_count(40).unwrap();
    assert!(even.is_closed());
    assert_eq!(even.points().len(), 40);
    assert_eq!(even.points()[0], c.points()[0]);
    let chords: Vec<f32> = (0..40)
        .map(|i| (even.points()[(i + 1) % 40] - even.points()[i]).norm())
        .collect();
    let (lo, hi) = chords
        .iter()
        .fold((f32::MAX, 0.0f32), |(lo, hi), &c| (lo.min(c), hi.max(c)));
    assert!(hi - lo < 0.01, "chords from {lo} to {hi}");
    // By spacing: round(L / spacing) points.
    assert_eq!(c.resample(total / 25.2).unwrap().points().len(), 25);
    assert_eq!(c.resample(1e6).unwrap().points().len(), 3);
    assert!(matches!(c.resample_count(2), Err(Error::InvalidConfig(_))));
}

// ── a concave polygon: corners ───────────────────────────────────────────

#[test]
fn a_concave_polygon_has_signed_area_and_corner_frames() {
    let l = ell();
    assert_eq!(l.length(), 160.0);
    assert_eq!(l.signed_area(), Some(1200.0));
    assert_eq!(l.reversed().signed_area(), Some(-1200.0));

    // The window tangent at a corner is the bisector of its two sides.
    let frames = l.frames(5.0).unwrap();
    let h = std::f32::consts::FRAC_1_SQRT_2;
    assert!((frames.tangents[1] - Vec2f::new(h, h)).norm() < 1e-6); // +x then +y
    assert!((frames.tangents[3] - Vec2f::new(-h, h)).norm() < 1e-6); // −x then +y
    // Resampled finely, a vertex further than the window from every corner is straight,
    // and the turn over the whole loop is one full turn.
    let fine = l.resample(1.0).unwrap();
    let f = fine.frames(3.0).unwrap();
    assert_eq!(fine.points().len(), 160);
    assert!((f.tangents[10] - Vec2f::new(1.0, 0.0)).norm() < 1e-6);
    assert_eq!(f.curvature[10], 0.0);
    let turn: f64 = f.curvature.iter().map(|&k| f64::from(k)).sum();
    assert!((turn - TAU).abs() < 1e-4, "total turn {turn}");
    // Convex corners turn towards +n; the reflex corner, at s = 80, turns away. Each
    // corner's quarter turn is spread over the window and a spacing to either side.
    for (corner, sign) in [
        (0, 1.0),
        (40, 1.0),
        (60, 1.0),
        (80, -1.0),
        (100, 1.0),
        (120, 1.0),
    ] {
        let quarter: f64 = (0..11)
            .map(|d| f64::from(f.curvature[(corner + 160 + d - 5) % 160]))
            .sum();
        assert!(
            (quarter - sign * TAU / 4.0).abs() < 1e-4,
            "corner at s={corner} turns {quarter}"
        );
    }

    // `at` reports the polyline's own tangent: it jumps at the corner, to the side that
    // starts there.
    let before = l.at(39.999).unwrap().tangent;
    let on = l.at(40.0).unwrap();
    assert_eq!(before, Vec2f::new(1.0, 0.0));
    assert_eq!(on.point, Point2f::new(40.0, 0.0));
    assert_eq!(on.tangent, Vec2f::new(0.0, 1.0));
    assert_eq!(on.normal, Vec2f::new(-1.0, 0.0));
}

#[test]
fn nearest_point_on_a_concave_polygon() {
    let l = ell();
    // Inside, near the bottom side.
    let hit = l.nearest(Point2f::new(12.0, 4.0), 0.5).unwrap();
    assert_eq!((hit.s, hit.point), (12.0, Point2f::new(12.0, 0.0)));
    assert_eq!(
        (hit.distance, hit.side, hit.ambiguous),
        (4.0, Side::Positive, false)
    );
    // Outside, in the removed quarter: nearest to the side beside it, on the −n side.
    let hit = l.nearest(Point2f::new(23.0, 24.0), 0.5).unwrap();
    assert_eq!((hit.s, hit.point), (84.0, Point2f::new(20.0, 24.0)));
    assert_eq!(
        (hit.distance, hit.side, hit.ambiguous),
        (3.0, Side::Negative, false)
    );
    // Inside, facing the reflex corner: the corner itself is nearest, on the +n side.
    let hit = l.nearest(Point2f::new(17.0, 16.0), 0.5).unwrap();
    assert_eq!((hit.s, hit.point), (80.0, Point2f::new(20.0, 20.0)));
    assert_eq!(
        (hit.distance, hit.side, hit.ambiguous),
        (5.0, Side::Positive, false)
    );
    // On the diagonal of the removed quarter the two sides of the notch are equally near.
    let hit = l.nearest(Point2f::new(26.0, 26.0), 0.01).unwrap();
    assert_eq!(
        (hit.distance, hit.side, hit.ambiguous),
        (6.0, Side::Negative, true)
    );
    assert_eq!(hit.s, 74.0, "the smaller arc length of the two");
    // A tolerance that reaches round the corner between them joins the two into one
    // stretch.
    assert!(!l.nearest(Point2f::new(26.0, 26.0), 3.0).unwrap().ambiguous);
    // Outside a convex corner the corner is nearest, once.
    let hit = l.nearest(Point2f::new(43.0, -4.0), 0.5).unwrap();
    assert_eq!(
        (hit.s, hit.distance, hit.side, hit.ambiguous),
        (40.0, 5.0, Side::Negative, false)
    );
    // On the curve.
    let hit = l.nearest(Point2f::new(40.0, 7.0), 0.5).unwrap();
    assert_eq!((hit.s, hit.distance, hit.side), (47.0, 0.0, Side::On));
    assert_eq!(hit.signed_distance(), 0.0);
}

// ── an analytic smooth curve ─────────────────────────────────────────────

#[test]
fn a_sine_matches_its_analytic_tangent_and_curvature() {
    // y = A sin(kx): tangent (1, A k cos kx)/‖·‖, curvature −A k² sin kx / (1 + (A k cos kx)²)^1.5.
    let (a, k) = (20.0f64, 0.02f64);
    let xs: Vec<f64> = (0..=600).map(|i| 0.5 * i as f64).collect();
    let c = Curve::open(
        xs.iter()
            .map(|&x| Point2f::new(x as f32, (a * (k * x).sin()) as f32))
            .collect(),
    )
    .unwrap();
    let frames = c.frames(3.0).unwrap();
    let mut worst = (0.0f64, 0.0f64);
    for (i, &x) in xs.iter().enumerate().skip(8).take(xs.len() - 16) {
        let slope = a * k * (k * x).cos();
        let t = Vec2f::new(1.0, slope as f32).normalize();
        let kappa = -a * k * k * (k * x).sin() / (1.0 + slope * slope).powf(1.5);
        worst.0 = worst.0.max(f64::from(angle_between(frames.tangents[i], t)));
        worst.1 = worst.1.max((f64::from(frames.curvature[i]) - kappa).abs());
    }
    assert!(worst.0 < 2e-4, "tangent angle off by {} rad", worst.0);
    assert!(
        worst.1 < 2e-4,
        "curvature off by {} 1/px (peak 0.008)",
        worst.1
    );
    // Curvature changes sign with the sine: towards +n where the curve turns left.
    assert!(frames.curvature[150] < -0.005 && frames.curvature[450] > 0.005);
}

// ── duplicate and zero-length samples ────────────────────────────────────

#[test]
fn duplicate_samples_change_nothing() {
    let clean = pts(&[(0.0, 0.0), (30.0, 0.0), (30.0, 40.0), (60.0, 40.0)]);
    let messy = pts(&[
        (0.0, 0.0),
        (0.0, 0.0),
        (30.0, 0.0),
        (30.0, 0.0),
        (30.0, 0.0),
        (30.0, 40.0),
        (60.0, 40.0),
        (60.0, 40.0),
    ]);
    let (clean, messy) = (Curve::open(clean).unwrap(), Curve::open(messy).unwrap());
    assert_eq!(messy.points().len(), 8, "duplicates are kept as given");
    assert_eq!(messy.length(), 100.0);
    assert_eq!(
        messy.arc_lengths(),
        vec![0.0, 0.0, 30.0, 30.0, 30.0, 70.0, 100.0, 100.0]
    );
    assert_eq!(
        messy.resample(2.5).unwrap().points(),
        clean.resample(2.5).unwrap().points()
    );
    // Every frame is finite and unit, the duplicated ends included.
    let f = messy.frames(4.0).unwrap();
    for i in 0..8 {
        assert!((f.tangents[i].norm() - 1.0).abs() < 1e-6, "tangent {i}");
        assert!(f.curvature[i].is_finite(), "curvature {i}");
    }
    assert_eq!(f.tangents[0], Vec2f::new(1.0, 0.0));
    assert_eq!(f.tangents[7], Vec2f::new(1.0, 0.0));
    // Queries agree with the clean curve everywhere, the vertices included.
    for s in [0.0f32, 12.0, 30.0, 55.5, 70.0, 100.0] {
        assert_eq!(messy.at(s), clean.at(s), "s={s}");
    }
    assert_eq!(messy.at(100.0).unwrap().tangent, Vec2f::new(1.0, 0.0));
    for p in [
        (10.0, 3.0),
        (33.0, 20.0),
        (29.0, -2.0),
        (70.0, 41.0),
        (30.0, 0.0),
    ] {
        let p = Point2f::new(p.0, p.1);
        assert_eq!(
            messy.nearest(p, 0.25).unwrap(),
            clean.nearest(p, 0.25).unwrap(),
            "{p:?}"
        );
    }
    // A closed curve with duplicates: same area, same length.
    let square = pts(&[
        (0.0, 0.0),
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 10.0),
        (10.0, 10.0),
        (0.0, 10.0),
    ]);
    let square = Curve::closed(square).unwrap();
    assert_eq!((square.length(), square.signed_area()), (40.0, Some(100.0)));
    assert_eq!(square.reversed().points().len(), 6);
    assert_eq!(square.reversed().signed_area(), Some(-100.0));
}

// ── nearest point: ambiguity ─────────────────────────────────────────────

#[test]
fn the_centre_of_a_circle_is_ambiguous() {
    let c = Curve::closed(circle(64.0, 64.0, 40.0, 180)).unwrap();
    let hit = c.nearest(Point2f::new(64.0, 64.0), 0.01).unwrap();
    assert!(hit.ambiguous);
    assert_eq!(hit.side, Side::Positive);
    assert!((hit.distance - 40.0).abs() < 0.01);
    // Halfway out the nearest point is alone unless the tolerance spans the circle.
    let p = Point2f::new(84.0, 64.0);
    let hit = c.nearest(p, 1.0).unwrap();
    assert!(!hit.ambiguous && (hit.distance - 20.0).abs() < 0.01 && hit.s < 0.5);
    assert!(
        c.nearest(p, 41.0).unwrap().ambiguous,
        "the far side is 60 away"
    );
    // Just outside, the −n side.
    let hit = c.nearest(Point2f::new(64.0, 109.0), 1.0).unwrap();
    assert_eq!((hit.side, hit.ambiguous), (Side::Negative, false));
    assert!((hit.signed_distance() + 5.0).abs() < 0.01);
}

#[test]
fn equidistant_branches_are_ambiguous_within_the_tolerance() {
    // A hairpin: out along y = 0, back along y = 10.
    let u = Curve::open(pts(&[(0.0, 0.0), (100.0, 0.0), (100.0, 10.0), (0.0, 10.0)])).unwrap();
    let mid = u.nearest(Point2f::new(40.0, 5.0), 0.0).unwrap();
    assert_eq!((mid.s, mid.distance, mid.ambiguous), (40.0, 5.0, true));
    // Nearer one branch by 1: ambiguous only when the tolerance covers the difference.
    let p = Point2f::new(40.0, 4.5);
    assert!(!u.nearest(p, 0.5).unwrap().ambiguous);
    assert!(u.nearest(p, 1.0).unwrap().ambiguous);
    assert_eq!(u.nearest(p, 0.5).unwrap().side, Side::Positive);
    // A vertex in a straight run is one minimum, not two: a query on its normal.
    let run = Curve::open(pts(&[(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)])).unwrap();
    for x in [10.0f32, 20.0, 9.999_999, 20.000_002] {
        let hit = run.nearest(Point2f::new(x, 7.0), 5.0).unwrap();
        assert!(!hit.ambiguous, "x={x}");
        assert_eq!(hit.distance, 7.0);
    }
    // Past an open end the end is nearest.
    let hit = run.nearest(Point2f::new(34.0, 3.0), 0.5).unwrap();
    assert_eq!(
        (hit.s, hit.distance, hit.side, hit.ambiguous),
        (30.0, 5.0, Side::Positive, false)
    );

    assert!(matches!(
        run.nearest(Point2f::new(f32::NAN, 0.0), 0.5),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(
        run.nearest(Point2f::new(1.0, 0.0), -0.5),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(run.frames(0.0), Err(Error::InvalidConfig(_))));
}

// ── nearest point: the side ──────────────────────────────────────────────

/// A splitmix64 step mapped to `[0, 1)`.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Whether `q` is inside the polygon, by the crossings of a ray to `+x`, in `f64`.
fn inside(poly: &[Point2f], q: Point2f) -> bool {
    let at = |p: Point2f| (f64::from(p.x), f64::from(p.y));
    let (x, y) = at(q);
    let mut odd = false;
    for (i, &a) in poly.iter().enumerate() {
        let ((ax, ay), (bx, by)) = (at(a), at(poly[(i + 1) % poly.len()]));
        if (ay > y) != (by > y) {
            // The crossing is right of `q` when `q` is left of the edge taken upwards.
            let left = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
            odd ^= if by > ay { left > 0.0 } else { left < 0.0 };
        }
    }
    odd
}

/// `n` points at random without a crossing of the closed polygon through them: crossings
/// are undone by reversing the run between them, which shortens the loop until none is
/// left. The result has corners of every angle, convex and reflex.
fn random_simple_polygon(rng: &mut u64, n: usize, span: f64, at: f64) -> Vec<Point2f> {
    let mut p: Vec<Point2f> = (0..n)
        .map(|_| {
            Point2f::new(
                (at + span * uniform(rng)) as f32,
                (at + span * uniform(rng)) as f32,
            )
        })
        .collect();
    let turn = |a: Point2f, b: Point2f, c: Point2f| {
        (f64::from(b.x) - f64::from(a.x)) * (f64::from(c.y) - f64::from(a.y))
            - (f64::from(b.y) - f64::from(a.y)) * (f64::from(c.x) - f64::from(a.x))
    };
    'untangle: loop {
        for i in 0..n {
            for j in i + 2..n {
                if (j + 1) % n == i {
                    continue;
                }
                let (a, b, c, d) = (p[i], p[i + 1], p[j], p[(j + 1) % n]);
                if turn(a, b, c) * turn(a, b, d) < 0.0 && turn(c, d, a) * turn(c, d, b) < 0.0 {
                    p[i + 1..=j].reverse();
                    continue 'untangle;
                }
            }
        }
        return p;
    }
}

#[test]
fn a_corner_puts_a_query_on_the_side_of_both_its_segments() {
    let square = Curve::closed(pts(&[(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)])).unwrap();
    // In line with a side, beyond its end: outside, 10 from the corner.
    for q in [
        (50.0, 0.0),
        (0.0, -10.0),
        (40.0, 50.0),
        (-10.0, 40.0),
        (-10.0, 0.0),
    ] {
        let q = Point2f::new(q.0, q.1);
        assert_eq!(square.nearest(q, 0.0).unwrap().signed_distance(), -10.0);
        let back = square.reversed().nearest(q, 0.0).unwrap();
        assert_eq!(back.signed_distance(), 10.0);
    }
    // An acute corner: the query is on the +n side of the line of the side that ends
    // there, and still outside.
    let wedge = Curve::closed(pts(&[(0.0, 0.0), (40.0, 0.0), (20.0, 34.64)])).unwrap();
    for (q, sign) in [
        ((50.0, 2.0), -1.0),
        ((50.0, -2.0), -1.0),
        ((36.0, 2.0), 1.0),
    ] {
        let q = Point2f::new(q.0, q.1);
        let hit = wedge.nearest(q, 0.0).unwrap();
        assert_eq!(hit.signed_distance(), sign * hit.distance, "{q:?}");
        let hit = wedge.reversed().nearest(q, 0.0).unwrap();
        assert_eq!(hit.signed_distance(), -sign * hit.distance, "{q:?}");
    }
    // The same corner in an open curve, its vertex given twice.
    let open = Curve::open(pts(&[(0.0, 0.0), (40.0, 0.0), (40.0, 0.0), (20.0, 34.64)])).unwrap();
    assert_eq!(
        open.nearest(Point2f::new(50.0, 2.0), 0.0).unwrap().side,
        Side::Negative
    );
}

#[test]
fn the_side_agrees_with_a_point_in_polygon_test() {
    let mut rng = 20;
    let (mut at_vertex, mut wrong) = (0, Vec::new());
    for trial in 0..600 {
        let n = 3 + trial % 10;
        // From a millimetre-sized part to one of kilometres, at the origin and far off it.
        let span = [0.05, 1.0, 60.0, 4000.0][trial % 4];
        let origin = [0.0, 0.0, 100.0, -30.0][trial / 4 % 4] * span;
        let mut poly = random_simple_polygon(&mut rng, n, span, origin);
        if trial % 3 == 0 {
            // A duplicate vertex, the seam's included.
            let k = trial % n;
            poly.insert(k, poly[k]);
            poly.push(poly[0]);
            poly.push(poly[0]);
        }
        let curve = Curve::closed(poly.clone()).unwrap();
        let positive_inside = curve.signed_area().unwrap() > 0.0;
        let back = curve.reversed();
        for k in 0..60 {
            let mut at = |a: f32| (f64::from(a) + 0.4 * span * (uniform(&mut rng) - 0.5)) as f32;
            let v = poly[k % poly.len()];
            // Half the queries beside a vertex, and some in line with an axis through it.
            let q = match k % 4 {
                0 => Point2f::new(at(v.x), v.y),
                1 => Point2f::new(at(v.x), at(v.y)),
                _ => Point2f::new(
                    (origin + span * (1.6 * uniform(&mut rng) - 0.3)) as f32,
                    (origin + span * (1.6 * uniform(&mut rng) - 0.3)) as f32,
                ),
            };
            let hit = curve.nearest(q, 0.0).unwrap();
            if hit.distance == 0.0 {
                assert_eq!(hit.side, Side::On);
                continue;
            }
            at_vertex += usize::from(poly.contains(&hit.point));
            let want = if inside(&poly, q) == positive_inside {
                (Side::Positive, Side::Negative)
            } else {
                (Side::Negative, Side::Positive)
            };
            let got = (hit.side, back.nearest(q, 0.0).unwrap().side);
            if got != want {
                wrong.push((trial, q, hit));
            }
        }
    }
    assert!(at_vertex > 5000, "only {at_vertex} queries met a vertex");
    assert!(
        wrong.is_empty(),
        "{} of 36000 queries on the wrong side, the first {:?}",
        wrong.len(),
        wrong[0]
    );
}

#[test]
fn only_a_point_of_the_curve_is_on_it() {
    // A slanted line, whose points in between are exact in f32.
    let line = Curve::open(pts(&[(1.0, 2.0), (13.0, 11.0), (25.0, 20.0)])).unwrap();
    for q in [
        (1.0, 2.0),
        (5.0, 5.0),
        (13.0, 11.0),
        (17.0, 14.0),
        (25.0, 20.0),
    ] {
        let hit = line.nearest(Point2f::new(q.0, q.1), 0.0).unwrap();
        assert_eq!((hit.distance, hit.side), (0.0, Side::On), "{q:?}");
    }
    // In line with an open end the query is off the curve, by its distance to the end.
    // Reversing the curve swaps the sides here too.
    let (before, past) = (Point2f::new(-7.0, -4.0), Point2f::new(29.0, 23.0));
    for (q, d) in [(before, -10.0), (past, 5.0)] {
        assert_eq!(line.nearest(q, 0.0).unwrap().signed_distance(), d);
        let back = line.reversed().nearest(q, 0.0).unwrap();
        assert_eq!(back.signed_distance(), -d);
    }
}

// ── metric: a pixel curve on a calibrated plane ──────────────────────────

#[cfg(feature = "metric")]
mod plane {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};
    use vision_metrology::metric::{
        BrownConrady5, CameraModel, PinholeIntrinsics, Plane3, Pose3, plane_to_pixel,
    };

    fn camera() -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 1400.0,
                fy: 1410.0,
                cx: 640.0,
                cy: 512.0,
                skew: 0.0,
            },
            distortion: BrownConrady5 {
                k1: -0.12,
                k2: 0.05,
                k3: 0.0,
                p1: 0.001,
                p2: -0.0005,
            },
        }
    }

    /// The plane 400 mm ahead, tilted 25° about x and 10° about y.
    fn pose() -> Pose3 {
        Pose3::from_parts(
            Translation3::new(5.0, -8.0, 400.0),
            UnitQuaternion::from_euler_angles(0.44, 0.17, 0.3),
        )
    }

    #[test]
    fn a_tilted_circle_is_a_circle_again_on_the_plane() {
        // A 60 mm circle on the plane, seen as a distorted ellipse.
        let (r, n) = (60.0f64, 240);
        let px: Vec<Point2f> = circle(10.0, -5.0, r, n)
            .into_iter()
            .map(|p| plane_to_pixel(&camera(), &pose(), p).unwrap())
            .collect();
        let image = Curve::closed(px).unwrap();
        let plane = image.to_plane(&camera(), &pose(), &Plane3::xy()).unwrap();
        assert!(plane.is_closed());
        assert_eq!(plane.points().len(), n);
        let side = 2.0 * r * (TAU / 2.0 / n as f64).sin();
        assert!((f64::from(plane.length()) - side * n as f64).abs() < 0.01);

        // In the plane: radial normals and curvature 1/R. In the image: neither.
        let (fp, fi) = (plane.frames(8.0).unwrap(), image.frames(8.0).unwrap());
        let mut image_spread = (f32::MAX, 0.0f32);
        for i in 0..n {
            let inward = (Point2f::new(10.0, -5.0) - plane.points()[i]).normalize();
            assert!(angle_between(fp.normals[i], inward) < 1e-3, "normal {i}");
            assert!((fp.curvature[i] - 1.0 / 60.0).abs() < 2e-4, "curvature {i}");
            image_spread = (
                image_spread.0.min(fi.curvature[i].abs()),
                image_spread.1.max(fi.curvature[i].abs()),
            );
        }
        assert!(
            image_spread.1 > 1.2 * image_spread.0,
            "the image curve's curvature varies: {image_spread:?}"
        );
    }

    #[test]
    fn a_point_that_does_not_map_is_an_error() {
        // A plane through the camera centre, edge on: no pixel's ray meets it ahead.
        let edge_on = Plane3 {
            n: nalgebra::Vector3::new(0.0, 0.0, 1.0),
            d: 500.0,
        };
        let c = Curve::open(pts(&[(100.0, 100.0), (200.0, 150.0), (300.0, 100.0)])).unwrap();
        assert_eq!(
            c.to_plane(&camera(), &Pose3::identity(), &edge_on)
                .unwrap_err(),
            Error::Degenerate("curve point does not map onto the plane")
        );
    }
}
