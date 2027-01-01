//! What holds for every contour cut into lines and arcs: no point is lost, neighbours meet, and
//! neither the place, the angle, the direction nor the first point matters.

use std::f32::consts::{FRAC_PI_2, SQRT_2, TAU};

use vision_metrology::contour::{
    ContourPrimitive, ContourSegmentConfig, ContourSegments, UnexplainedReason, segment_polyline,
};
use vision_metrology::{Point2f, Vec2f};

struct Noise(u64);

impl Noise {
    fn signed(&mut self, amp: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((self.0 >> 40) as f32) / (1u32 << 23) as f32 - 1.0) * amp
    }

    fn vector(&mut self, amp: f32) -> Vec2f {
        Vec2f::new(self.signed(amp), self.signed(amp))
    }
}

/// Points about 1 px apart along lines `(length, 0)` and arcs `(radius, sweep)`, a corner of
/// `turn` before each. Returns where the path ends too.
fn path(parts: &[(f32, f32, f32)], amp: f32, noise: &mut Noise) -> Vec<Point2f> {
    let (mut at, mut heading) = (Point2f::new(300.0, 200.0), 0.2f32);
    let mut out = Vec::new();
    for &(size, sweep, turn) in parts {
        heading += turn;
        let length = if sweep == 0.0 {
            size
        } else {
            size * sweep.abs()
        };
        let n = length.round();
        let on = |s: f32| {
            let half = 0.5 * sweep * s / length;
            let chord = if half == 0.0 {
                s
            } else {
                s * half.sin() / half
            };
            at + Vec2f::new((heading + half).cos(), (heading + half).sin()) * chord
        };
        let steps = 0..n as usize;
        out.extend(steps.map(|i| on(length * i as f32 / n) + noise.vector(amp)));
        (at, heading) = (on(length), heading + sweep);
    }
    out
}

/// A part with two sharp corners, two tangent joins and an arc that meets lines at an angle.
fn open(noise: &mut Noise) -> Vec<Point2f> {
    let parts = [
        (60.0, 0.0, 0.0),
        (25.0, FRAC_PI_2, 0.0),
        (40.0, 0.0, 0.0),
        (50.0, 0.0, -1.0),
        (30.0, -2.0, 0.8),
        (45.0, 0.0, 0.0),
    ];
    path(&parts, 0.06, noise)
}

/// A rectangle of 60 × 35 px between corners that are round but for one.
fn closed(noise: &mut Noise) -> Vec<Point2f> {
    let r = 12.0;
    let round = (r, FRAC_PI_2, 0.0);
    let parts = [
        (60.0, 0.0, 0.0),
        round,
        (35.0, 0.0, 0.0),
        round,
        (60.0, 0.0, 0.0),
        round,
        (35.0 + r, 0.0, 0.0),
        (r, 0.0, FRAC_PI_2),
    ];
    path(&parts, 0.06, noise)
}

/// Contours that no recipe fits: spikes, a scribble, few points, repeated and broken ones.
fn contours() -> Vec<(Vec<Point2f>, bool)> {
    let mut noise = Noise(11);
    let mut out = Vec::new();
    for is_closed in [false, true] {
        let whole = if is_closed {
            closed(&mut noise)
        } else {
            open(&mut noise)
        };
        for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 40, whole.len()] {
            out.push((whole[..n].to_vec(), is_closed));
        }
        for bad in [
            vec![0],
            vec![30],
            vec![30, 31, 33],
            vec![70, whole.len() - 1],
        ] {
            let mut broken = whole.clone();
            for i in bad {
                broken[i].x = f32::NAN;
            }
            out.push((broken, is_closed));
        }
        let mut spikes = whole.clone();
        for i in (20..spikes.len()).step_by(25) {
            spikes[i] += Vec2f::new(4.0, 3.0);
        }
        out.push((spikes, is_closed));
        for n in (10..60).cycle().take(1000).chain([150]) {
            let mut at = whole[0];
            let scribble = (0..n).map(|_| {
                at += noise.vector(3.0);
                at
            });
            out.push((scribble.collect(), is_closed));
        }
        out.push((vec![whole[0]; 20], is_closed));
        out.push((vec![Point2f::new(f32::INFINITY, 0.0); 6], is_closed));
    }
    out
}

fn range(p: &ContourPrimitive) -> (usize, usize) {
    match p {
        ContourPrimitive::Line(l) => l.range,
        ContourPrimitive::Arc(a) => a.range,
        _ => unreachable!("lines and arcs"),
    }
}

fn ends(p: &ContourPrimitive) -> (Point2f, Point2f) {
    match p {
        ContourPrimitive::Line(l) => (l.start, l.end),
        ContourPrimitive::Arc(a) => (a.start, a.end),
        _ => unreachable!("lines and arcs"),
    }
}

/// How often each of the `n` points is in a piece or an unexplained stretch.
fn times(found: &ContourSegments, n: usize) -> Vec<usize> {
    let mut times = vec![0; n];
    let left = found.unexplained.iter().map(|u| u.range);
    for (first, last) in found.primitives.iter().map(range).chain(left) {
        let count = if first <= last {
            last - first + 1
        } else {
            n - first + last + 1
        };
        for i in 0..count {
            times[(first + i) % n] += 1;
        }
    }
    times
}

#[test]
fn every_point_is_in_one_place() {
    let cfg = ContourSegmentConfig::default();
    let covers = |found: &ContourSegments, n| times(found, n).iter().all(|&t| t == 1);
    let mut reasons = Vec::new();
    for (pts, is_closed) in contours() {
        let found = segment_polyline(&pts, is_closed, &cfg).unwrap();
        // A repeated closing point is point 0 again.
        let last = pts
            .last()
            .filter(|p| is_closed && pts.len() > 2 && p.x.is_finite());
        let repeated = last.is_some_and(|&last| last == pts[0]);
        let n = pts.len() - usize::from(repeated);
        assert!(covers(&found, n), "{:?}: {found:?}", times(&found, n));
        // However ragged the points are, a limit widens by its own size at most.
        let far = |p: &ContourPrimitive| match p {
            ContourPrimitive::Line(l) => l.max_dev > 1.001 * SQRT_2 * cfg.max_line_dev,
            ContourPrimitive::Arc(a) => a.max_dev > 1.001 * SQRT_2 * cfg.max_arc_dev,
            _ => true,
        };
        assert!(!found.primitives.iter().any(far), "{found:?}");
        reasons.extend(found.unexplained.iter().map(|u| u.reason));

        // The check itself: a stretch that is dropped or one point too long shows.
        let mut dropped = found.clone();
        if dropped.primitives.pop().is_some() || dropped.unexplained.pop().is_some() {
            assert!(!covers(&dropped, n));
        }
        let mut long = found.clone();
        if let Some(ContourPrimitive::Line(l)) = long.primitives.first_mut() {
            l.range.1 = (l.range.1 + 1) % n;
            assert!(!covers(&long, n));
        }
    }
    for reason in [
        UnexplainedReason::NotFinite,
        UnexplainedReason::TooFewPoints,
        UnexplainedReason::NoFit,
    ] {
        assert!(reasons.contains(&reason), "{reason:?}");
    }
}

/// Pairs of neighbours, and how many of them end in the same point.
fn joints(found: &ContourSegments, n: usize, is_closed: bool) -> (usize, usize) {
    let (mut pairs, mut shared) = (0, 0);
    let next = |i: usize| if is_closed { (i + 1) % n } else { i + 1 };
    for a in &found.primitives {
        for b in &found.primitives {
            if a != b && next(range(a).1) == range(b).0 {
                pairs += 1;
                shared += usize::from(ends(a).1 == ends(b).0);
            }
        }
    }
    (pairs, shared)
}

/// How far an end lies off its line or circle.
fn off(p: &ContourPrimitive, at: Point2f) -> f32 {
    match p {
        ContourPrimitive::Line(l) => {
            let d = at - l.line.p;
            (l.line.dir.x * d.y - l.line.dir.y * d.x).abs()
        }
        ContourPrimitive::Arc(a) => ((at - a.circle.center).norm() - a.circle.radius).abs(),
        _ => unreachable!("lines and arcs"),
    }
}

#[test]
fn neighbours_share_their_end() {
    let cfg = ContourSegmentConfig::default();
    for seed in 0..20 {
        for (pts, is_closed, pieces) in [
            (open(&mut Noise(seed)), false, 6),
            (closed(&mut Noise(seed)), true, 7),
        ] {
            let n = pts.len();
            let found = segment_polyline(&pts, is_closed, &cfg).unwrap();
            assert_eq!(found.primitives.len(), pieces, "{seed}: {found:?}");
            let all = if is_closed { pieces } else { pieces - 1 };
            assert_eq!(joints(&found, n, is_closed), (all, all), "{seed}");
            for p in &found.primitives {
                let (a, b) = ends(p);
                assert!(off(p, a).max(off(p, b)) < 0.15, "{seed}: {p:?}");
                if let ContourPrimitive::Arc(a) = p {
                    // The angles lead to the same ends.
                    let to = a.circle.point_at(a.start_angle + a.sweep_angle);
                    assert!((to - a.end).norm() < 0.15, "{a:?}");
                }
            }

            // The check itself: ends that lie on the points of each piece do not meet.
            let mut apart = found.clone();
            for p in &mut apart.primitives {
                match p {
                    ContourPrimitive::Line(l) => l.end = pts[l.range.1],
                    ContourPrimitive::Arc(a) => a.end = pts[a.range.1],
                    _ => unreachable!("lines and arcs"),
                }
            }
            assert_eq!(joints(&apart, n, is_closed), (all, 0));
        }
    }
}

type Move = fn(Point2f) -> Point2f;

/// The largest distance between the ends and radii of two results, `back` leading from `b` to
/// `a`. `None` when their pieces differ in number or kind. The order and the direction of the
/// pieces are free.
fn apart(
    a: &ContourSegments,
    b: &ContourSegments,
    back: impl Fn(Point2f) -> Point2f,
) -> Option<f32> {
    if a.primitives.len() != b.primitives.len() || a.unexplained.len() != b.unexplained.len() {
        return None;
    }
    let distance = |p: &ContourPrimitive, q: &ContourPrimitive| {
        let ((a, b), (c, d)) = (ends(p), ends(q));
        let (c, d) = (back(c), back(d));
        let along = (a - c).norm().max((b - d).norm());
        let against = (a - d).norm().max((b - c).norm());
        let radius = match (p, q) {
            (ContourPrimitive::Line(_), ContourPrimitive::Line(_)) => 0.0,
            (ContourPrimitive::Arc(a), ContourPrimitive::Arc(b)) => {
                (a.circle.radius - b.circle.radius).abs()
            }
            _ => f32::INFINITY,
        };
        along.min(against).max(radius)
    };
    let nearest = |p| {
        b.primitives
            .iter()
            .map(|q| distance(p, q))
            .fold(f32::INFINITY, f32::min)
    };
    let worst = a.primitives.iter().map(nearest).fold(0.0, f32::max);
    worst.is_finite().then_some(worst)
}

#[test]
fn neither_place_angle_direction_nor_first_point_matters() {
    const ANGLE: f32 = 0.7;
    let moves: [(&str, Move, Move); 3] = [
        (
            "shift",
            |p| p + Vec2f::new(2000.0, -1000.0),
            |p| p - Vec2f::new(2000.0, -1000.0),
        ),
        ("turn", |p| turned(p, ANGLE), |p| turned(p, -ANGLE)),
        (
            "mirror",
            |p| Point2f::new(p.y, p.x),
            |p| Point2f::new(p.y, p.x),
        ),
    ];
    let cfg = ContourSegmentConfig::default();
    for seed in 0..20 {
        for is_closed in [false, true] {
            let mut noise = Noise(100 + seed);
            let pts = if is_closed {
                closed(&mut noise)
            } else {
                open(&mut noise)
            };
            let cut = |p: &[Point2f]| segment_polyline(p, is_closed, &cfg).unwrap();
            let base = cut(&pts);
            for (name, forth, back) in moves {
                let there: Vec<_> = pts.iter().map(|&p| forth(p)).collect();
                let d = apart(&base, &cut(&there), back);
                // Coordinates of 2000 px are rounded to 0.0001 px.
                assert!(d.is_some_and(|d| d < 0.01), "{name}, seed {seed}: {d:?}");
            }
            let reversed: Vec<_> = pts.iter().rev().copied().collect();
            let d = apart(&base, &cut(&reversed), |p| p);
            assert!(d.is_some_and(|d| d < 0.001), "reversed, seed {seed}: {d:?}");
            for first in (1..pts.len()).step_by(7).filter(|_| is_closed) {
                let mut other = pts.clone();
                other.rotate_left(first);
                let d = apart(&base, &cut(&other), |p| p);
                assert!(
                    d.is_some_and(|d| d < 0.001),
                    "from {first}, seed {seed}: {d:?}"
                );
            }

            // The check itself: a tenth of a pixel, or an open contour in place of a closed one.
            let d = apart(&base, &base, |p| p + Vec2f::new(0.1, 0.0));
            assert!(d.is_some_and(|d| d > 0.09), "{d:?}");
            if is_closed {
                let mut other = pts.clone();
                other.rotate_left(20);
                assert!(
                    apart(
                        &base,
                        &segment_polyline(&other, false, &cfg).unwrap(),
                        |p| p
                    )
                    .is_none()
                );
            }
        }
    }
}

fn turned(p: Point2f, by: f32) -> Point2f {
    let (s, c) = by.sin_cos();
    Point2f::new(c * p.x - s * p.y, s * p.x + c * p.y)
}

/// A whole circle has no corner to begin at.
#[test]
fn a_circle_is_one_arc_from_any_point() {
    let mut noise = Noise(5);
    let circle: Vec<_> = (0..120)
        .map(|i| {
            let (s, c) = (TAU * i as f32 / 120.0).sin_cos();
            Point2f::new(80.0 + 19.0 * c, 70.0 + 19.0 * s) + noise.vector(0.15)
        })
        .collect();
    for first in 0..120 {
        let mut pts = circle.clone();
        pts.rotate_left(first);
        let found = segment_polyline(&pts, true, &ContourSegmentConfig::default()).unwrap();
        let [ContourPrimitive::Arc(a)] = &found.primitives[..] else {
            panic!("from {first}: {found:?}");
        };
        assert!(
            a.sweep_angle == TAU && (a.circle.radius - 19.0).abs() < 0.05,
            "{a:?}"
        );
    }
}

/// A part that is not quite round stays one arc while it is within the limits: neither the slow
/// error nor the fine noise beside it buys a break.
#[test]
fn a_form_error_within_the_limits_cuts_no_arc() {
    let cfg = ContourSegmentConfig::default();
    let mut noise = Noise(3);
    for phase in 0..12 {
        let pts: Vec<_> = (0..94)
            .map(|i| {
                let along = i as f32 / 93.0;
                let r = 60.0 + 0.5 * (2.0 * TAU * along + phase as f32 * TAU / 12.0).sin();
                let (s, c) = (0.1 + FRAC_PI_2 * along).sin_cos();
                Point2f::new(300.0 + r * c, 300.0 + r * s) + noise.vector(0.08)
            })
            .collect();
        let found = segment_polyline(&pts, false, &cfg).unwrap();
        let [ContourPrimitive::Arc(a)] = &found.primitives[..] else {
            panic!("phase {phase}: {found:?}");
        };
        assert!((a.circle.radius - 60.0).abs() < 1.5, "{phase}: {a:?}");
    }
}

/// Two sides with a gap before their corner share an end only where both reach it.
#[test]
fn no_end_leaves_its_piece_across_a_gap() {
    let cfg = ContourSegmentConfig::default();
    let mut together = 0;
    for turn in [45.0f32, 90.0, 120.0] {
        for gap in 1..=12 {
            let corner = Point2f::new(300.0, 300.0);
            let (s, c) = turn.to_radians().sin_cos();
            // The straight distance between the two sides is the gap.
            let before = 0.5 * gap as f32 / (0.5 * turn.to_radians()).cos();
            let side = |dir: Vec2f, i: usize| corner + dir * (before + i as f32);
            let mut pts: Vec<_> = (0..40).rev().map(|i| side(-Vec2f::x(), i)).collect();
            pts.extend((0..40).map(|i| side(Vec2f::new(c, s), i)));
            let found = segment_polyline(&pts, false, &cfg).unwrap();
            assert_eq!(found.primitives.len(), 2, "{turn}, {gap}: {found:?}");
            for p in &found.primitives {
                let off = off(p, ends(p).0).max(off(p, ends(p).1));
                assert!(off <= cfg.max_line_dev, "{turn}, {gap} px: {off} {p:?}");
            }
            together += joints(&found, pts.len(), false).1;
        }
    }
    assert!((10..36).contains(&together), "{together}");
}

/// Neither the first point nor the direction, a quarter turn or a mirror matters where noise of
/// σ 0.1 px leaves the place of a break open.
#[test]
fn a_noisy_outline_is_the_same_from_any_point_and_side() {
    const OUTLINES: usize = 200;
    let cfg = ContourSegmentConfig::default();
    let cut = |p: &[Point2f]| segment_polyline(p, true, &cfg).unwrap();
    let quarter = |p: Point2f| Point2f::new(700.0 - p.y, p.x);
    let back = |p: Point2f| Point2f::new(p.y, 700.0 - p.x);
    let mirror = |p: Point2f| Point2f::new(p.y, p.x);
    let mut noise = Noise(9);
    let mut other = [0; 3];
    for k in 0..OUTLINES {
        let round = (5.0 + 0.28 * k as f32, FRAC_PI_2, 0.0);
        let parts = [(80.0, 0.0, 0.0), round, (50.0, 0.0, 0.0), round].repeat(2);
        let pts = path(&parts, 0.17, &mut noise);
        let base = cut(&pts);
        for first in (1..pts.len()).step_by(9).filter(|_| k % 5 == 0) {
            let mut later = pts.clone();
            later.rotate_left(first);
            let d = apart(&base, &cut(&later), |p| p);
            assert!(d.is_some_and(|d| d < 0.05), "{k}, from {first}: {d:?}");
        }
        let reversed: Vec<_> = pts.iter().rev().copied().collect();
        let turned: Vec<_> = pts.iter().map(|&p| quarter(p)).collect();
        let mirrored: Vec<_> = pts.iter().map(|&p| mirror(p)).collect();
        let distances = [
            apart(&base, &cut(&reversed), |p| p),
            apart(&base, &cut(&turned), back),
            apart(&base, &cut(&mirrored), mirror),
        ];
        for (other, d) in other.iter_mut().zip(distances) {
            *other += usize::from(d.is_none_or(|d| d > 0.05));
        }
    }
    let most = OUTLINES / 100;
    assert!(
        other.iter().all(|&n| n <= most),
        "reversed, turned, mirrored: {other:?}"
    );
}
