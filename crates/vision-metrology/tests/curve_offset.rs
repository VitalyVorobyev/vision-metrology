//! `Curve::offset` on shapes whose offsets are known exactly. Accuracy against the sampling, and
//! where the folds of an ellipse end, are in `tests/accuracy.rs`.

use std::f64::consts::TAU;

use vision_metrology::curve::{
    Curve, Join, OffsetConfig, OffsetCurve, OffsetDefect, OffsetDefectKind,
};
use vision_metrology::{Error, Point2f};

fn pts(xy: &[(f32, f32)]) -> Vec<Point2f> {
    xy.iter().map(|&(x, y)| Point2f::new(x, y)).collect()
}

/// `n` points of a circle about the origin, counter-clockwise with `y` up: `+n` points inwards.
fn circle(r: f64, n: usize) -> Vec<Point2f> {
    (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            Point2f::new((r * a.cos()) as f32, (r * a.sin()) as f32)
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

/// The largest distance of the offset, sampled along its spans, from the circle of radius
/// `want` about the origin.
fn radial_error(o: &OffsetCurve, want: f64) -> f64 {
    along(o)
        .iter()
        .map(|(p, _)| (f64::from(p.x).hypot(f64::from(p.y)) - want).abs())
        .fold(0.0, f64::max)
}

#[test]
fn inwards_past_the_radius_a_circle_collapses() {
    let c = Curve::closed(circle(50.0, 360)).unwrap();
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
    // A turn that is no right angle: along (0.6, 0.8).
    let bend = Curve::open(pts(&[(0.0, 0.0), (10.0, 0.0), (16.0, 8.0)])).unwrap();
    let o = bend.offset(-2.0, &miter(2.0)).unwrap();
    assert!((o.points[1] - Point2f::new(11.0, -2.0)).norm() < 1e-6);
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

#[test]
fn an_ellipse_folds_at_the_ends_of_its_major_axis() {
    let ellipse = (0..2000).map(|i| {
        let t = TAU * f64::from(i) / 2000.0;
        Point2f::new((60.0 * t.cos()) as f32, (30.0 * t.sin()) as f32)
    });
    let c = Curve::closed(ellipse.collect()).unwrap();
    let o = c.offset(20.0, &round(5.0)).unwrap();
    assert_eq!(kinds(&o), vec![OffsetDefectKind::Fold; 2]);
    // The one across the seam is one stretch.
    let seam = o.defects[1];
    assert!(seam.s_start > seam.s_end && seam.start > seam.end);
    // What is left is what is 20 from the ellipse.
    let pieces = o.valid_pieces();
    assert_eq!(pieces.len(), 2);
    for piece in &pieces {
        assert!(!piece.closed && piece.is_valid());
        for p in &piece.points {
            let near = c.nearest(*p, 0.0).unwrap();
            assert!((near.distance - 20.0).abs() < 2e-3, "{p:?}");
        }
    }
    // Past the semi-minor axis nothing is left. Outwards an ellipse never folds.
    let gone = c.offset(31.0, &round(5.0)).unwrap();
    assert_eq!(kinds(&gone), vec![OffsetDefectKind::Collapse]);
    assert!(c.offset(-40.0, &round(5.0)).unwrap().is_valid());
}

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
