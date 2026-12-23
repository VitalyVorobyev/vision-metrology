//! `Curve::offset` on shapes whose offsets are known exactly: a line, circles, concave
//! polygons with both joins, an ellipse (a smooth curve with a known evolute), a slot that
//! folds, a neck the offset crosses, and the end of an open curve. Then the edge cases:
//! reversed orientation, the seam of a closed curve, duplicate vertices, zero distance and
//! bad settings. Accuracy against sampling density is pinned in `tests/accuracy.rs`.

use std::f64::consts::{PI, TAU};

use vision_metrology::curve::{
    Curve, Join, OffsetConfig, OffsetCurve, OffsetDefect, OffsetDefectKind,
};
use vision_metrology::{Error, Point2f};

fn pts(xy: &[(f32, f32)]) -> Vec<Point2f> {
    xy.iter().map(|&(x, y)| Point2f::new(x, y)).collect()
}

/// `n` points of a circle, counter-clockwise with `y` up: `+n` points inwards.
fn circle(cx: f64, cy: f64, r: f64, n: usize) -> Vec<Point2f> {
    (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            Point2f::new((cx + r * a.cos()) as f32, (cy + r * a.sin()) as f32)
        })
        .collect()
}

fn round(deg: f32) -> OffsetConfig {
    OffsetConfig {
        join: Join::Round {
            max_angle: deg.to_radians(),
        },
    }
}

fn miter(limit: f32) -> OffsetConfig {
    OffsetConfig {
        join: Join::Miter { limit },
    }
}

/// The L of `tests/curve.rs`: a 40 × 40 square without its upper-right 20 × 20 quarter,
/// positive area. Vertex 3, at (20, 20), is the reflex corner.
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

/// Each span sampled at its ends and three inner points: `(point, valid)`.
fn along(o: &OffsetCurve) -> Vec<(Point2f, bool)> {
    let n = o.points.len();
    let mut out = Vec::new();
    for (j, &valid) in o.valid.iter().enumerate() {
        let (p, q) = (o.points[j], o.points[(j + 1) % n]);
        for f in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            out.push((p + (q - p) * f, valid));
        }
    }
    out
}

fn kinds(o: &OffsetCurve) -> Vec<OffsetDefectKind> {
    o.defects.iter().map(|d| d.kind).collect()
}

// ── a line ───────────────────────────────────────────────────────────────

#[test]
fn a_line_offsets_exactly() {
    let line = Curve::open(pts(&[
        (10.0, 20.0),
        (16.0, 28.0),
        (31.0, 48.0),
        (40.0, 60.0),
    ]))
    .unwrap();
    // n = (−0.8, 0.6): +5 moves every vertex by (−4, 3), one point each.
    for cfg in [round(5.0), miter(2.0)] {
        let o = line.offset(5.0, &cfg).unwrap();
        assert_eq!(
            o.points,
            pts(&[(6.0, 23.0), (12.0, 31.0), (27.0, 51.0), (36.0, 63.0)])
        );
        assert_eq!(o.source_s, vec![0.0, 10.0, 35.0, 50.0]);
        assert_eq!(o.valid, vec![true; 3]);
        assert!(o.is_valid() && !o.closed);
        let back = line.offset(-5.0, &cfg).unwrap();
        assert_eq!(back.points[0], Point2f::new(14.0, 17.0));
        assert_eq!(back.points[3], Point2f::new(44.0, 57.0));
    }
}

// ── circles ──────────────────────────────────────────────────────────────

/// The largest distance of the offset, sampled along its spans, from the circle of radius
/// `want` about the origin.
fn radial_error(o: &OffsetCurve, want: f64) -> f64 {
    along(o)
        .iter()
        .map(|(p, _)| (f64::from(p.x).hypot(f64::from(p.y)) - want).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_circle_offsets_to_a_circle_within_its_sagitta() {
    let r = 50.0;
    let mut previous = f64::MAX;
    for n in [90usize, 360, 1440] {
        let c = Curve::closed(circle(0.0, 0.0, r, n)).unwrap();
        // The polygon's own distance from the circle: its sagitta.
        let sagitta = r * (1.0 - (PI / n as f64).cos());
        let mut worst = 0.0f64;
        for (d, cfg) in [
            (10.0, round(5.0)),
            (-10.0, round(5.0)),
            (10.0, miter(2.0)),
            (-10.0, miter(2.0)),
            (-30.0, round(1.0)),
        ] {
            let o = c.offset(d as f32, &cfg).unwrap();
            assert!(o.is_valid() && o.closed, "n={n} d={d}");
            // Inwards (+n) the radius shrinks.
            let err = radial_error(&o, r - d);
            assert!(
                err <= 1.3 * sagitta * (r - d) / r + 2e-5,
                "n={n} d={d}: off by {err}, sagitta {sagitta}"
            );
            worst = worst.max(err);
            // Each point comes from where it is opposite on the source.
            for (p, &s) in o.points.iter().zip(&o.source_s) {
                let a = f64::from(s) / f64::from(c.length()) * TAU;
                let angle = f64::from(p.y).atan2(f64::from(p.x)).rem_euclid(TAU);
                let gap = (angle - a + PI).rem_euclid(TAU) - PI;
                assert!(gap.abs() < 1.5 * TAU / n as f64, "n={n} d={d}");
            }
        }
        assert!(worst < previous / 10.0, "n={n}: {worst} after {previous}");
        previous = worst;
    }
}

#[test]
fn inwards_past_the_radius_a_circle_collapses() {
    let c = Curve::closed(circle(0.0, 0.0, 50.0, 360)).unwrap();
    let length = c.length();
    let inside = c.offset(49.9, &round(5.0)).unwrap();
    assert!(inside.is_valid(), "the polygon's inradius is 49.998");
    assert!(radial_error(&inside, 0.1) < 2e-3);
    for d in [50.0f32, 60.0, 500.0] {
        let o = c.offset(d, &round(5.0)).unwrap();
        assert!(o.valid.iter().all(|&v| !v), "d={d}");
        let [defect] = o.defects[..] else {
            panic!("d={d}: {:?}", o.defects)
        };
        assert_eq!(defect.kind, OffsetDefectKind::Collapse);
        assert_eq!((defect.start, defect.end), (0, 0));
        assert_eq!((defect.s_start, defect.s_end), (0.0, length));
        assert!(o.valid_pieces().is_empty());
    }
    // Outwards there is no limit.
    assert!(c.offset(-500.0, &round(5.0)).unwrap().is_valid());
}

// ── a concave polygon: exact vertices with both joins ────────────────────

#[test]
fn a_concave_polygon_has_exact_corners_with_a_miter() {
    let l = ell();
    // Inwards, the reflex corner is an outer one: mitred to (18, 18).
    let o = l.offset(2.0, &miter(2.0)).unwrap();
    assert_eq!(
        o.points,
        pts(&[
            (2.0, 2.0),
            (38.0, 2.0),
            (38.0, 18.0),
            (18.0, 18.0),
            (18.0, 38.0),
            (2.0, 38.0)
        ])
    );
    assert_eq!(o.source_s, vec![0.0, 40.0, 60.0, 80.0, 100.0, 120.0]);
    assert!(o.is_valid());
    // Outwards, the convex corners are mitred and the reflex one is cut.
    let o = l.offset(-2.0, &miter(2.0)).unwrap();
    assert_eq!(
        o.points,
        pts(&[
            (-2.0, -2.0),
            (42.0, -2.0),
            (42.0, 22.0),
            (22.0, 22.0),
            (22.0, 42.0),
            (-2.0, 42.0)
        ])
    );
    // A limit under √2 bevels every right angle: two points a convex corner.
    let o = l.offset(-2.0, &miter(1.4)).unwrap();
    assert_eq!(o.points.len(), 11);
    assert_eq!(&o.points[..2], &pts(&[(-2.0, 0.0), (0.0, -2.0)])[..]);
    assert!(
        o.is_valid(),
        "a bevel cuts inside the corner's disc, as chosen"
    );
}

#[test]
fn a_concave_polygon_has_exact_arcs_with_a_round_join() {
    let l = ell();
    let o = l.offset(2.0, &round(10.0)).unwrap();
    assert!(o.is_valid());
    // The reflex corner's arc: 9 chords of 10°, every point 2 from (20, 20).
    let arc: Vec<Point2f> = o
        .points
        .iter()
        .zip(&o.source_s)
        .filter(|&(_, &s)| s == 80.0)
        .map(|(p, _)| *p)
        .collect();
    assert_eq!(arc.len(), 10);
    assert_eq!(arc[0], Point2f::new(20.0, 18.0));
    assert!((arc[9] - Point2f::new(18.0, 20.0)).norm() < 1e-6);
    for p in &arc {
        assert!(((*p - Point2f::new(20.0, 20.0)).norm() - 2.0).abs() < 1e-6);
    }
    // The inner corners are cut exactly, as with a miter.
    for corner in pts(&[
        (2.0, 2.0),
        (38.0, 2.0),
        (38.0, 18.0),
        (18.0, 38.0),
        (2.0, 38.0),
    ]) {
        assert!(o.points.contains(&corner), "{corner:?}");
    }
}

// ── a smooth curve with a known evolute: an ellipse ──────────────────────

/// An ellipse `(a cos t, b sin t)` at `n` points uniform in `t`, and the parameter at
/// each vertex's arc length, for mapping arc lengths back to `t`.
fn ellipse(a: f64, b: f64, n: usize) -> (Curve, impl Fn(f32) -> f64) {
    let ts: Vec<f64> = (0..n).map(|i| TAU * i as f64 / n as f64).collect();
    let c = Curve::closed(
        ts.iter()
            .map(|&t| Point2f::new((a * t.cos()) as f32, (b * t.sin()) as f32))
            .collect(),
    )
    .unwrap();
    let mut s = c.arc_lengths();
    s.push(c.length());
    let to_t = move |at: f32| {
        let k = s.partition_point(|&v| v <= at).clamp(1, n) - 1;
        let f = f64::from((at - s[k]) / (s[k + 1] - s[k]));
        TAU * (k as f64 + f) / n as f64
    };
    (c, to_t)
}

#[test]
fn an_ellipse_folds_where_the_offset_passes_its_evolute() {
    let (a, b) = (60.0, 30.0);
    let (c, to_t) = ellipse(a, b, 2000);
    // Inwards by d, the offset point at t is `(cos t (a − d b / w), sin t (b − d a / w))`
    // with `w = √(a² sin² t + b² cos² t)`. It folds where d·κ ≥ 1, |t| < 0.268 about
    // each end of the major axis, and the swallowtail closes on the axis, where
    // `w = d a / b`.
    let d = 20.0;
    let t_star = (((d * a / b) * (d * a / b) - b * b) / (a * a - b * b))
        .sqrt()
        .asin();
    let o = c.offset(d as f32, &round(5.0)).unwrap();
    assert_eq!(kinds(&o), vec![OffsetDefectKind::Fold; 2]);
    // One stretch across the seam, at t = 0, and one about t = π.
    let (seam, far) = (o.defects[1], o.defects[0]);
    assert!(seam.s_start > seam.s_end && seam.start > seam.end);
    let err = |got: f32, want: f64| (to_t(got) - want.rem_euclid(TAU)).abs();
    for (got, want) in [
        (seam.s_start, -t_star),
        (seam.s_end, t_star),
        (far.s_start, PI - t_star),
        (far.s_end, PI + t_star),
    ] {
        assert!(err(got, want) < 2e-3, "{got} → t {} vs {want}", to_t(got));
    }
    // What is left is exactly what is at least d from the ellipse.
    let pieces = o.valid_pieces();
    assert_eq!(pieces.len(), 2);
    for piece in &pieces {
        assert!(!piece.closed && piece.is_valid());
        for p in &piece.points {
            let near = c.nearest(*p, 0.0).unwrap();
            assert!((near.distance - d as f32).abs() < 2e-3, "{p:?}");
        }
    }
    // Past the semi-minor axis nothing is left.
    let gone = c.offset(31.0, &round(5.0)).unwrap();
    assert_eq!(kinds(&gone), vec![OffsetDefectKind::Collapse]);
    // Outwards an ellipse never folds.
    assert!(c.offset(-40.0, &round(5.0)).unwrap().is_valid());
}

// ── concave notches: a fold and a self-intersection ──────────────────────

/// A 60 × 60 square, positive area, with a slot 4 wide and 20 deep cut down from its top.
fn slot() -> Curve {
    Curve::closed(pts(&[
        (0.0, 0.0),
        (60.0, 0.0),
        (60.0, 60.0),
        (32.0, 60.0),
        (32.0, 40.0),
        (28.0, 40.0),
        (28.0, 60.0),
        (0.0, 60.0),
    ]))
    .unwrap()
}

#[test]
fn an_offset_wider_than_a_slot_folds_inside_it() {
    // Outwards by 3, the slot's walls are 2 apart, under 2·3: the bottom's offset turns
    // round. The whole slot, s from 148 to 192, is one fold.
    for cfg in [round(5.0), miter(2.0)] {
        let o = slot().offset(-3.0, &cfg).unwrap();
        assert_eq!(kinds(&o), vec![OffsetDefectKind::Fold], "{cfg:?}");
        let fold = o.defects[0];
        assert_eq!((fold.s_start, fold.s_end), (148.0, 192.0), "{cfg:?}");
        // The walls' offsets are cut at the bottom where they meet, 3 above it.
        assert!(o.points.contains(&Point2f::new(29.0, 43.0)));
        assert!(o.points.contains(&Point2f::new(31.0, 43.0)));
        // Every valid point is 3 from the outline, every invalid one nearer. A round
        // join's chords cut inside its arc by their sagitta.
        let c = slot();
        let sagitta = 3.0 * (1.0 - 2.5f32.to_radians().cos());
        for (p, valid) in along(&o) {
            let near = c.nearest(p, 0.0).unwrap().distance;
            if valid {
                assert!(near >= 3.0 - sagitta - 1e-4, "{p:?} at {near}");
            } else if matches!(cfg.join, Join::Round { .. }) {
                // With a miter, a point inside the other wall's miter is invalid too.

                assert!(near <= 3.0 + 1e-4, "{p:?} at {near}");
            }
        }
    }
    // A slot wider than 2·3 does not fold.
    let wide = Curve::closed(pts(&[
        (0.0, 0.0),
        (60.0, 0.0),
        (60.0, 60.0),
        (34.0, 60.0),
        (34.0, 40.0),
        (26.0, 40.0),
        (26.0, 60.0),
        (0.0, 60.0),
    ]))
    .unwrap();
    assert!(wide.offset(-3.0, &round(5.0)).unwrap().is_valid());
}

#[test]
fn an_offset_across_a_neck_intersects_itself() {
    // A keyhole cut from the top of a 60 × 60 square: a neck 4 wide and 10 deep opens
    // into a chamber 24 × 20. Outwards by 3, the neck's walls are nearer than 3 to each
    // other's offsets, and the chamber is clear: the offset crosses itself at the neck's
    // mouth and comes back round the chamber.
    let key = Curve::closed(pts(&[
        (0.0, 0.0),
        (60.0, 0.0),
        (60.0, 60.0),
        (32.0, 60.0),
        (32.0, 50.0),
        (42.0, 50.0),
        (42.0, 30.0),
        (18.0, 30.0),
        (18.0, 50.0),
        (28.0, 50.0),
        (28.0, 60.0),
        (0.0, 60.0),
    ]))
    .unwrap();
    let o = key.offset(-3.0, &round(2.0)).unwrap();
    assert_eq!(kinds(&o), vec![OffsetDefectKind::SelfIntersection; 2]);
    // Each wall of the neck, corner to corner: the stretches start and end on the
    // corners' arcs.
    let at = |d: &OffsetDefect| (d.s_start, d.s_end);
    assert_eq!(at(&o.defects[0]), (148.0, 158.0));
    assert_eq!(at(&o.defects[1]), (242.0, 252.0));
    // The right wall's stretch starts where the two arcs at the mouth cross, at
    // x = 30, y = 60 + √5.
    let mouth = o.points[o.defects[0].start];
    assert!((mouth - Point2f::new(30.0, 60.0 + 5f32.sqrt())).norm() < 0.02);
    // The chamber's offset is valid, between the two stretches.
    let pieces = o.valid_pieces();
    assert_eq!(pieces.len(), 2);
    assert!(pieces[0].source_s[0] == 158.0 && *pieces[0].source_s.last().unwrap() == 242.0);
    for p in &pieces[0].points {
        assert!((key.nearest(*p, 0.0).unwrap().distance - 3.0).abs() < 2e-3);
    }
}

#[test]
fn the_end_of_an_open_curve_is_a_self_intersection() {
    // A hook whose end comes back to within 1 of its start: +3 runs inside the hook.
    let hook = Curve::open(pts(&[
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 1.0),
    ]))
    .unwrap();
    let o = hook.offset(3.0, &round(5.0)).unwrap();
    assert_eq!(kinds(&o), vec![OffsetDefectKind::SelfIntersection; 2]);
    // The first side is within 3 of the end's last segment for 7 < x < 13; the last
    // segment's offset is within 3 of the first side below y = 3.
    let at = |d: &OffsetDefect| (d.s_start, d.s_end);
    assert_eq!(at(&o.defects[0]), (7.0, 13.0));
    assert_eq!(at(&o.defects[1]), (47.0, 49.0));
    assert_eq!(o.points[o.defects[0].start], Point2f::new(7.0, 3.0));
    assert_eq!(*o.points.last().unwrap(), Point2f::new(13.0, 1.0));
    let pieces = o.valid_pieces();
    assert_eq!(pieces.len(), 2);
    assert_eq!(pieces[0].points, pts(&[(0.0, 3.0), (7.0, 3.0)]));
}

// ── orientation, the seam, duplicates, zero ──────────────────────────────

fn same_geometry(a: &OffsetCurve, b: &OffsetCurve, tol: f32) -> bool {
    a.points.len() == b.points.len()
        && a.points
            .iter()
            .all(|p| b.points.iter().any(|q| (*p - *q).norm() <= tol))
}

#[test]
fn reversing_the_curve_and_the_distance_gives_the_same_offset() {
    // Open: the same points in reverse, the same defects with arc lengths from the end.
    let hook = Curve::open(pts(&[
        (0.0, 0.0),
        (20.0, 0.0),
        (20.0, 10.0),
        (10.0, 10.0),
        (10.0, 1.0),
    ]))
    .unwrap();
    for cfg in [round(5.0), miter(2.0)] {
        let (o, r) = (
            hook.offset(3.0, &cfg).unwrap(),
            hook.reversed().offset(-3.0, &cfg).unwrap(),
        );
        let mut back = r.points.clone();
        back.reverse();
        assert_eq!(o.points.len(), back.len());
        for (p, q) in o.points.iter().zip(&back) {
            assert!((*p - *q).norm() < 1e-5, "{p:?} vs {q:?}");
        }
        let mut valid = r.valid.clone();
        valid.reverse();
        assert_eq!(o.valid, valid);
        for (d, e) in o.defects.iter().zip(r.defects.iter().rev()) {
            assert_eq!(d.kind, e.kind);
            assert!((d.s_start - (49.0 - e.s_end)).abs() < 1e-4);
            assert!((d.s_end - (49.0 - e.s_start)).abs() < 1e-4);
        }
    }
    // Closed: the same points, the same kinds and stretches.
    for c in [
        slot(),
        ell(),
        Curve::closed(circle(3.0, 4.0, 20.0, 200)).unwrap(),
    ] {
        for d in [-3.0f32, 2.0] {
            let (o, r) = (
                c.offset(d, &round(5.0)).unwrap(),
                c.reversed().offset(-d, &round(5.0)).unwrap(),
            );
            assert!(same_geometry(&o, &r, 1e-4), "d={d}");
            assert_eq!(kinds(&o).len(), kinds(&r).len());
            let total = c.length();
            for d in &o.defects {
                assert!(r.defects.iter().any(|e| e.kind == d.kind
                    && ((total - e.s_end) - d.s_start).abs() < 1e-3
                    && ((total - e.s_start) - d.s_end).abs() < 1e-3));
            }
        }
    }
}

#[test]
fn a_closed_offset_is_continuous_across_its_seam() {
    // Rolling which vertex is first moves no point of the offset.
    let base = circle(0.0, 0.0, 30.0, 120);
    let c = Curve::closed(base.clone()).unwrap();
    let mut rolled = base;
    rolled.rotate_left(37);
    let rolled = Curve::closed(rolled).unwrap();
    for d in [-4.0f32, 4.0] {
        let (o, p) = (
            c.offset(d, &round(1.0)).unwrap(),
            rolled.offset(d, &round(1.0)).unwrap(),
        );
        assert!(same_geometry(&o, &p, 1e-4), "d={d}");
        // The closing span is the closing segment's offset, like any other: valid, and
        // as long as the segment when it is not cut (outwards) or shorter (inwards).
        let n = o.points.len();
        let closing = (o.points[0] - o.points[n - 1]).norm();
        let chord = (c.points()[0] - c.points()[119]).norm();
        assert!(o.valid[n - 1], "d={d}");
        if d < 0.0 {
            assert!((closing - chord).abs() < 1e-4, "d={d}");
        } else {
            assert!(
                (closing - chord * 26.0 / 30.0).abs() < 1e-3,
                "d={d}: {closing}"
            );
        }
        assert_eq!(o.valid.len(), n);
    }
    // A fold across the seam is one stretch, not two.
    let (ellipse, _) = ellipse(60.0, 30.0, 400);
    let o = ellipse.offset(20.0, &miter(2.0)).unwrap();
    assert_eq!(o.defects.len(), 2);
}

#[test]
fn duplicate_vertices_change_nothing() {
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
    for cfg in [round(5.0), miter(2.0)] {
        for d in [-4.0f32, 4.0, 0.0] {
            assert_eq!(
                messy.offset(d, &cfg).unwrap(),
                clean.offset(d, &cfg).unwrap(),
                "d={d}"
            );
        }
    }
    // Closed, with the closing repeat given twice.
    let square = pts(&[
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 0.0),
        (10.0, 10.0),
        (0.0, 10.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ]);
    let o = Curve::closed(square)
        .unwrap()
        .offset(1.0, &miter(2.0))
        .unwrap();
    assert_eq!(
        o.points,
        pts(&[(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0)])
    );
}

#[test]
fn zero_distance_returns_the_vertices() {
    let l = ell();
    let o = l.offset(0.0, &OffsetConfig::default()).unwrap();
    assert_eq!(o.points, l.points());
    assert_eq!(o.source_s, l.arc_lengths());
    assert_eq!(o.valid, vec![true; 6]);
    assert!(o.is_valid() && o.closed);
    assert_eq!(o.valid_pieces(), vec![o.clone()]);
}

#[test]
fn a_square_offset_to_its_centre_collapses_to_a_point() {
    // Every side is cut to nothing: a cusp at the centre, which is a fold.
    let square = Curve::closed(pts(&[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])).unwrap();
    let o = square.offset(1.0, &miter(2.0)).unwrap();
    assert!(o.points.iter().all(|&p| p == Point2f::new(1.0, 1.0)));
    assert_eq!(kinds(&o), vec![OffsetDefectKind::Collapse]);
    // An open run of two sides with the same cut: its middle side shrinks to a point.
    let u = Curve::open(pts(&[(0.0, 5.0), (0.0, 0.0), (2.0, 0.0), (2.0, 5.0)])).unwrap();
    let o = u.offset(1.0, &round(5.0)).unwrap();
    assert_eq!(kinds(&o), vec![OffsetDefectKind::Fold]);
}

#[test]
fn bad_settings_are_rejected() {
    let l = ell();
    for d in [f32::NAN, f32::INFINITY] {
        assert!(matches!(
            l.offset(d, &OffsetConfig::default()),
            Err(Error::InvalidConfig(_))
        ));
    }
    for limit in [0.99f32, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            l.offset(1.0, &miter(limit)),
            Err(Error::InvalidConfig(_))
        ));
    }
    for max_angle in [0.0f32, -0.1, 3.2, f32::NAN] {
        let cfg = OffsetConfig {
            join: Join::Round { max_angle },
        };
        assert!(matches!(l.offset(1.0, &cfg), Err(Error::InvalidConfig(_))));
    }
    // A step so small the arcs would pass 2^22 points.
    let cfg = OffsetConfig {
        join: Join::Round { max_angle: 1e-7 },
    };
    assert_eq!(
        l.offset(-1.0, &cfg).unwrap_err(),
        Error::InvalidConfig("curve offset is limited to 2^22 points")
    );
}
