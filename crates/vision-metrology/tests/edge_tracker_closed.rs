//! `measure::EdgeTracker` on closed priors.
//!
//! Every scene comes from `examples/common/closed_shape.rs`: a part at 180 DN on a 40 DN
//! background, blurred by σ = 1.2 px, whose outline is exact. The disc has a radius of
//! 70 px. The kidney is every point within 26 px of an arc of radius 62 px spanning
//! ±1.9 rad: an outer arc, a concave inner arc of radius 36 px, and two round ends of
//! radius 26 px. Priors run counter-clockwise in `(x, y)` as numbers, so the normal points
//! into the part and the edge rises along each scan.
//!
//! - **Accuracy.** A prior 1 to 4 px outside the outline lands on it, and the result is
//!   a closed curve with one station per interval.
//! - **The seam.** With noise, the step and the bend of the error across the seam are
//!   those of any other pair of neighbours.
//! - **The start vertex.** The same prior begun at another vertex gives the same curve:
//!   to rounding when the stations coincide, and to the noise's reach when they do not.
//! - **Gaps.** A gap is bridged and reported alike wherever the prior starts, across the
//!   seam included; so is a masked occluder.
//! - **Conventions.** A reversed prior with the opposite polarity gives the same curve.
//! - **Determinism.** Repeated, reused, fresh and explained runs agree to the bit.
//! - **Small loops.** A loop shorter than three spacings still gets three stations.

#[path = "../examples/common/closed_shape.rs"]
mod closed_shape;
#[path = "../examples/common/ribbon.rs"]
mod ribbon;

use std::f64::consts::TAU;

use closed_shape::{Part, Shape};
use ribbon::P2;
use vision_metrology::curve::Curve;
use vision_metrology::measure::diagnostics::explain_edge;
use vision_metrology::measure::{
    EdgeReject, EdgeSelection, EdgeTrackConfig, EdgeTrackReject, EdgeTrackTuning, EdgeTracker,
    PolaritySelect, TrackedEdge,
};
use vision_metrology::{Image, Point2f};

const SIZE: (usize, usize) = (320, 320);
const BG: f64 = 40.0;
const FG: f64 = 180.0;
const SIGMA: f64 = 1.2;
const NOISE_DN: f64 = 2.0;

/// The refined curve's worst distance from the outline, px, on a noise-free `u8` render
/// with the default config. Measured: 0.016 (disc), 0.032 (kidney, at the joins between
/// its arcs and its ends, where the curvature jumps).
const EDGE_TOL: f64 = 0.06;
/// The same across a bridged gap of 40 px. Measured: 0.30 (disc), 0.18 (kidney), the
/// bridge being a smooth offset from a prior that wanders by ±1.5 px.
const BRIDGE_TOL: f64 = 0.5;

fn disc() -> Shape {
    Shape::Disc {
        center: P2::new(160.3, 158.6),
        radius: 70.0,
    }
}

fn kidney() -> Shape {
    Shape::Kidney {
        center: P2::new(172.4, 160.7),
        radius: 62.0,
        half_width: 26.0,
        half_angle: 1.9,
        heading: 2.8,
    }
}

fn shapes() -> [(&'static str, Shape); 2] {
    [("disc", disc()), ("kidney", kidney())]
}

fn part(shape: Shape) -> Part {
    Part::new(SIZE.0, SIZE.1, shape, BG, FG, SIGMA)
}

/// A closed prior round `shape` from arc length `s0`, 2.5 px outside the outline and
/// wandering by a further ±1.5 px, three times round the loop. A vertex about every
/// 1.25 px keeps its chords within 0.01 px of that curve: the refined curve is the prior
/// moved by a smooth offset, so it keeps the prior's own corners.
fn prior(shape: &Shape, s0: f64) -> Curve {
    let len = shape.length();
    let count = (len / 1.25).round() as usize;
    let pts = shape.outline(count, s0, |s| 2.5 + 1.5 * (3.0 * TAU * s / len).sin());
    Curve::closed(pts.into_iter().map(P2::point).collect()).expect("a closed prior")
}

/// The default config for a bright part and a counter-clockwise prior.
fn rising() -> EdgeTrackConfig {
    EdgeTrackConfig::new(PolaritySelect::Rising)
}

fn track(cfg: EdgeTrackConfig, img: &Image<u8>, prior: &Curve) -> TrackedEdge {
    let mut tracker = EdgeTracker::new(cfg).expect("a valid config");
    tracker
        .track(img.as_view(), prior, None)
        .expect("a trackable prior")
}

/// Each refined vertex's signed distance from the outline, px, and its arc length.
fn errors(edge: &TrackedEdge, shape: &Shape) -> Vec<(f64, f64)> {
    edge.curve
        .points()
        .iter()
        .map(|p| shape.nearest(P2::new(f64::from(p.x), f64::from(p.y))))
        .collect()
}

fn worst(errors: &[(f64, f64)]) -> f64 {
    errors.iter().fold(0.0f64, |m, e| m.max(e.1.abs()))
}

/// The largest difference between two refined curves of `shape`, px, along its normal:
/// each vertex of `a` against `b`'s distance from the outline at the same arc length,
/// linear between `b`'s vertices. Comparing through the outline leaves out the sagitta of
/// the curves' own chords.
fn apart(a: &TrackedEdge, b: &TrackedEdge, shape: &Shape) -> f64 {
    let len = shape.length();
    let mut eb = errors(b, shape);
    eb.sort_by(|x, y| x.0.total_cmp(&y.0));
    let n = eb.len();
    errors(a, shape)
        .iter()
        .map(|&(s, d)| {
            // The first of `b`'s vertices past `s`, and the one before it, round the loop.
            let k = eb.partition_point(|e| e.0 <= s);
            let (s0, d0) = eb[(k + n - 1) % n];
            let (s1, d1) = eb[k % n];
            let span = (s1 - s0).rem_euclid(len);
            let f = if span > 0.0 {
                (s - s0).rem_euclid(len) / span
            } else {
                0.0
            };
            (d - (d0 + f * (d1 - d0))).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn a_closed_prior_lands_on_the_outline() {
    for (name, shape) in shapes() {
        let img = part(shape).render().to_u8();
        let prior = prior(&shape, 0.0);
        let edge = track(rising(), &img, &prior);

        // One station per interval, none repeated at the seam.
        let n = edge.stations.len();
        assert_eq!(n, (prior.length() / 4.0).round() as usize, "{name}");
        assert_eq!(edge.curve.points().len(), n, "{name}");
        assert!(edge.curve.is_closed(), "{name}");
        assert!((edge.spacing - prior.length() / n as f32).abs() < 1e-4);
        let first = edge.stations[0].point;
        let last = edge.stations[n - 1].point;
        let seam = f64::from((first - last).norm());
        assert!((seam - 4.0).abs() < 0.2, "{name}: seam interval {seam}");

        let errs = errors(&edge, &shape);
        eprintln!("{name}: worst {:.4} px over {n} stations", worst(&errs));
        assert!(worst(&errs) < EDGE_TOL, "{name}: {} px", worst(&errs));

        let sum = &edge.summary;
        assert_eq!((sum.n_observed, sum.support), (n, 1.0), "{name}");
        assert_eq!((sum.longest_gap, sum.reject), (0.0, None), "{name}");
        assert!(sum.rejects.is_empty(), "{name}");
        assert!(sum.residual_max < 0.1, "{name}: {}", sum.residual_max);
        // The outline is alone in every window, the seam's included: the other answer is
        // absence, at the same cost all round.
        let margins: Vec<f32> = edge
            .stations
            .iter()
            .map(|st| st.margin.expect("observed"))
            .collect();
        let (lo, hi) = margins
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &m| (a.min(m), b.max(m)));
        eprintln!("{name}: margins {lo:.3} to {hi:.3}");
        assert!(lo > 1.0 && hi < 1.5 * lo, "{name}: margins {lo} to {hi}");
        // Normals point into the part.
        for st in &edge.stations {
            let p = P2::new(f64::from(st.point.x), f64::from(st.point.y));
            let q = p + P2::new(f64::from(st.normal.x), f64::from(st.normal.y));
            assert!(shape.nearest(q).1 < shape.nearest(p).1, "{name}");
        }
    }
}

/// RMS of the values.
fn rms(v: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut n) = (0.0, 0usize);
    for x in v {
        sum += x * x;
        n += 1;
    }
    (sum / n.max(1) as f64).sqrt()
}

#[test]
fn the_seam_is_like_any_other_station() {
    for (name, shape) in shapes() {
        let clean = part(shape).render();
        let len = shape.length();
        let (mut seam_step, mut seam_bend) = (Vec::new(), Vec::new());
        let (mut step, mut bend) = (Vec::new(), Vec::new());
        for seed in 0..8u64 {
            let img = clean.noisy(NOISE_DN, 0x5EA0 + seed).to_u8();
            for start in 0..4 {
                let s0 = len * (f64::from(start) / 4.0 + 0.037 * seed as f64);
                let edge = track(rising(), &img, &prior(&shape, s0));
                let e: Vec<f64> = errors(&edge, &shape).iter().map(|x| x.1).collect();
                let n = e.len();
                for i in 0..n {
                    // The step from station i to the next, and the bend at station i.
                    let d1 = e[(i + 1) % n] - e[i];
                    let d2 = e[(i + n - 1) % n] - 2.0 * e[i] + e[(i + 1) % n];
                    step.push(d1);
                    bend.push(d2);
                    if i == n - 1 {
                        seam_step.push(d1);
                    }
                    if i == 0 || i == n - 1 {
                        seam_bend.push(d2);
                    }
                }
            }
        }
        let (ss, sb) = (rms(seam_step.clone()), rms(seam_bend.clone()));
        let (s, b) = (rms(step), rms(bend));
        let most = seam_step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        eprintln!(
            "{name}: seam step {ss:.4} px (all {s:.4}, worst seam {most:.4}), seam bend \
             {sb:.4} px (all {b:.4}) over {} seams",
            seam_step.len()
        );
        assert!(ss < 1.5 * s, "{name}: seam step {ss} against {s}");
        assert!(sb < 1.5 * b, "{name}: seam bend {sb} against {b}");
    }
}

#[test]
fn the_start_vertex_does_not_matter_when_the_stations_coincide() {
    // A prior of 110 equal chords on a circle, tracked at that chord: every start vertex
    // gives the same stations.
    let shape = disc();
    let img = part(shape).render().noisy(NOISE_DN, 77).to_u8();
    let count = 110;
    let pts: Vec<Point2f> = shape
        .outline(count, 0.0, |_| 3.0)
        .into_iter()
        .map(P2::point)
        .collect();
    let chord = (pts[1] - pts[0]).norm();
    let cfg = EdgeTrackConfig {
        spacing: chord,
        ..rising()
    };
    let base = track(cfg, &img, &Curve::closed(pts.clone()).expect("closed"));
    assert_eq!(base.stations.len(), count);
    let mut worst = 0.0f32;
    for k in [1, 17, 55, 109] {
        let mut turned = pts.clone();
        turned.rotate_left(k);
        let got = track(cfg, &img, &Curve::closed(turned).expect("closed"));
        assert_eq!(got.stations.len(), count);
        for i in 0..count {
            let (a, b) = (got.curve.points()[i], base.curve.points()[(i + k) % count]);
            worst = worst.max((a - b).norm());
            assert_eq!(
                got.stations[i].hit.is_ok(),
                base.stations[(i + k) % count].hit.is_ok()
            );
        }
        assert_eq!(got.summary.n_observed, base.summary.n_observed);
    }
    eprintln!("coincident stations: the curves differ by at most {worst:e} px");
    assert!(worst < 2e-3, "{worst} px");
}

#[test]
fn the_start_vertex_does_not_matter_within_the_noise() {
    for (name, shape) in shapes() {
        let img = part(shape).render().noisy(NOISE_DN, 31).to_u8();
        let len = shape.length();
        let base = track(rising(), &img, &prior(&shape, 0.0));
        let mut most = 0.0f64;
        for k in 1..8 {
            // Starts that are no multiple of the spacing, so the stations differ.
            let got = track(
                rising(),
                &img,
                &prior(&shape, len * f64::from(k) / 8.0 + 1.3),
            );
            assert_eq!(got.stations.len(), base.stations.len(), "{name}");
            assert_eq!(got.summary.n_observed, base.summary.n_observed, "{name}");
            most = most.max(apart(&got, &base, &shape));
        }
        eprintln!("{name}: start vertices move the curve by at most {most:.4} px");
        assert!(most < 0.12, "{name}: {most} px");
    }
}

/// `shape` grown by `by` px: its outline is the original's, offset outwards.
fn grown(shape: &Shape, by: f64) -> Shape {
    match *shape {
        Shape::Disc { center, radius } => Shape::Disc {
            center,
            radius: radius + by,
        },
        Shape::Kidney {
            center,
            radius,
            half_width,
            half_angle,
            heading,
        } => Shape::Kidney {
            center,
            radius,
            half_width: half_width + by,
            half_angle,
            heading,
        },
    }
}

/// A prior whose stations do not depend on its start vertex: 3 px outside `shape`, three
/// vertices per station, uniform along the prior itself, with the spacing that puts a
/// station on every third. Returns the vertices, the spacing, the station count and the
/// prior's length.
fn phased_prior(shape: &Shape) -> (Vec<Point2f>, f32, usize, f64) {
    let outer = grown(shape, 3.0);
    let stations = (outer.length() / 4.0).round() as usize;
    let pts: Vec<Point2f> = outer
        .outline(3 * stations, 0.0, |_| 0.0)
        .into_iter()
        .map(P2::point)
        .collect();
    let length = Curve::closed(pts.clone()).expect("closed").length();
    (pts, length / stations as f32, stations, outer.length())
}

#[test]
fn a_gap_across_the_seam_is_the_same_gap() {
    for (name, shape) in shapes() {
        // 40 px of the outline without contrast, on the disc and on the kidney's outer arc.
        let (a, b) = (60.0, 100.0);
        let scene = part(shape).gap(a, b);
        let img = scene.render().to_u8();
        let (pts, spacing, n, len) = phased_prior(&shape);
        let cfg = EdgeTrackConfig {
            spacing,
            tuning: EdgeTrackTuning {
                max_gap: Some(30.0),
                ..EdgeTrackTuning::default()
            },
            ..rising()
        };
        // The prior from station `k`.
        let from = |k: usize| {
            let mut turned = pts.clone();
            turned.rotate_left(3 * k);
            track(cfg, &img, &Curve::closed(turned).expect("closed"))
        };
        let station_at = |s: f64| ((s / len * n as f64).round() as usize) % n;

        // Far from the gap: it is bridged, reported, and never observed.
        let k0 = station_at(0.5 * len);
        let base = from(k0);
        assert_eq!(base.stations.len(), n, "{name}");
        let errs = errors(&base, &shape);
        for (st, &(s, _)) in base.stations.iter().zip(&errs) {
            let depth = scene.gap_depth(s);
            assert!(
                depth < 6.0 || st.hit.is_err(),
                "{name}: observed in the gap"
            );
            assert!(depth > -6.0 || st.hit.is_ok(), "{name}: lost at {s}");
        }
        let sum = &base.summary;
        // The stations beside each end still see the outline's cut corner.
        assert!(
            (30.0..=44.0).contains(&sum.longest_gap),
            "{name}: {}",
            sum.longest_gap
        );
        assert_eq!(sum.reject, Some(EdgeTrackReject::GapTooLong), "{name}");
        eprintln!(
            "{name}: gap {} px, {} observed of {n}, bridged within {:.4} px",
            sum.longest_gap,
            sum.n_observed,
            worst(&errs)
        );
        assert!(worst(&errs) < BRIDGE_TOL, "{name}: {} px", worst(&errs));

        // From the gap's ends, its middle and just past it: the same stations, so the
        // same result, wherever the seam falls.
        let mut most = 0.0f32;
        for s0 in [a, a + 4.0, 0.5 * (a + b), b - 4.0, b, b + 8.0] {
            let k = station_at(s0);
            let got = from(k);
            assert_eq!(got.stations.len(), n, "{name}");
            for i in 0..n {
                let j = (i + k + n - k0) % n;
                let (g, w) = (&got.stations[i], &base.stations[j]);
                assert_eq!(g.hit.err(), w.hit.err(), "{name} from {s0}: station {i}");
                most = most.max((got.curve.points()[i] - base.curve.points()[j]).norm());
            }
            let (g, w) = (&got.summary, &base.summary);
            assert_eq!(
                (g.n_observed, g.reject, &g.rejects),
                (w.n_observed, w.reject, &w.rejects),
                "{name} from {s0}"
            );
            assert!(
                (g.longest_gap - w.longest_gap).abs() < 1e-3,
                "{name} from {s0}"
            );
            assert!(
                (g.residual_rms - w.residual_rms).abs() < 1e-3,
                "{name} from {s0}"
            );
        }
        eprintln!("{name}: the seam in the gap moves the curve by at most {most:e} px");
        // Measured: 2e-5 px on the disc, whose chords are equal. On the kidney the chords
        // are shorter round its ends, so the stations themselves move by 0.01 px.
        assert!(most < 2e-2, "{name}: {most} px");
    }
}

/// Paint a disc of `value` on `img` and return the mask that excludes it.
fn occlude(img: &mut Image<u8>, c: P2, radius: f64, value: u8) -> Image<u8> {
    let (w, h) = (img.width(), img.height());
    let mut mask = Image::new_fill(w, h, 255u8);
    for y in 0..h {
        for x in 0..w {
            if (P2::new(x as f64, y as f64) - c).norm() <= radius {
                img.as_view_mut().row_mut(y)[x] = value;
                mask.as_view_mut().row_mut(y)[x] = 0;
            }
        }
    }
    mask
}

#[test]
fn a_masked_occluder_on_the_seam_is_bridged() {
    for (name, shape) in shapes() {
        let mut img = part(shape).render().to_u8();
        // A bright disc on the outline at arc length 0, where the prior starts.
        let (c, _) = shape.at(0.0);
        let mask = occlude(&mut img, c, 14.0, 230);
        let prior = prior(&shape, 0.0);
        let mut tracker = EdgeTracker::new(rising()).expect("valid");
        let edge = tracker
            .track(img.as_view(), &prior, Some(&mask.as_view()))
            .expect("tracked");
        let n = edge.stations.len();
        let hidden = |i: usize| edge.stations[i].hit == Err(EdgeReject::Masked);
        // The masked run passes through the seam: its first and last stations are in it.
        assert!(hidden(0) && hidden(n - 1), "{name}");
        let run = (0..n).filter(|&i| hidden(i)).count();
        assert_eq!(edge.summary.n_observed, n - run, "{name}");
        let gap = run as f32 * edge.spacing;
        assert!((edge.summary.longest_gap - gap).abs() < 1e-3, "{name}");
        assert!((6..=12).contains(&run), "{name}: {run} masked stations");
        let errs = errors(&edge, &shape);
        eprintln!("{name}: {run} masked, worst {:.4} px", worst(&errs));
        assert!(worst(&errs) < BRIDGE_TOL, "{name}: {}", worst(&errs));

        // Without the mask nothing is hidden: the occluder's rim is evidence there.
        let bare = tracker.track(img.as_view(), &prior, None).expect("tracked");
        assert!(
            bare.stations
                .iter()
                .all(|st| st.hit != Err(EdgeReject::Masked))
        );
        assert!(bare.summary.n_observed > edge.summary.n_observed, "{name}");
    }
}

#[test]
fn a_reversed_prior_gives_the_same_curve() {
    for (name, shape) in shapes() {
        let img = part(shape).render().noisy(NOISE_DN, 5).to_u8();
        let prior = prior(&shape, 0.0);
        let forward = track(rising(), &img, &prior);
        let cfg = EdgeTrackConfig::new(PolaritySelect::Falling);
        let back = track(cfg, &img, &prior.reversed());
        let n = forward.stations.len();
        assert_eq!(back.stations.len(), n);
        assert!(back.curve.is_closed());
        let mut worst = 0.0f32;
        for i in 0..n {
            // The reversed prior keeps its first vertex and runs the other way.
            let j = (n - i) % n;
            let (f, b) = (&forward.stations[i], &back.stations[j]);
            assert!((f.normal + b.normal).norm() < 1e-3, "{name}");
            assert!((f.smoothed + b.smoothed).abs() < 5e-3, "{name}");
            worst = worst.max((forward.curve.points()[i] - back.curve.points()[j]).norm());
        }
        eprintln!("{name}: reversed, the curves differ by at most {worst:e} px");
        assert!(worst < 5e-3, "{name}: {worst} px");
        assert_eq!(forward.summary.n_observed, back.summary.n_observed);
    }
}

#[test]
fn closed_runs_repeat_to_the_bit() {
    let shape = kidney();
    let scene = part(shape).gap(200.0, 240.0);
    let img = scene.render().noisy(NOISE_DN, 9).to_u8();
    let prior = prior(&shape, 11.0);
    for selection in [EdgeSelection::Independent, rising().selection] {
        let cfg = EdgeTrackConfig {
            selection,
            ..rising()
        };
        let mut reused = EdgeTracker::new(cfg).expect("valid");
        let first = reused.track(img.as_view(), &prior, None).expect("tracked");
        assert!(first.curve.is_closed());
        assert_eq!(
            reused.track(img.as_view(), &prior, None).expect("tracked"),
            first
        );
        // An open run of another size in between.
        let open = Curve::open(prior.points()[..40].to_vec()).expect("open");
        let part_way = reused.track(img.as_view(), &open, None).expect("tracked");
        assert!(!part_way.curve.is_closed());
        assert_eq!(
            part_way.stations.len(),
            (open.length() / 4.0).round() as usize + 1
        );
        assert_eq!(
            reused.track(img.as_view(), &prior, None).expect("tracked"),
            first
        );
        assert_eq!(track(cfg, &img, &prior), first);

        let trace = explain_edge(&mut reused, img.as_view(), &prior, None).expect("explained");
        assert_eq!(trace.result, first);
        assert_eq!(trace.stations.len(), first.stations.len());
        // Independent selection observes wherever a strip has an edge; both bridge.
        assert!(first.summary.n_observed < first.stations.len());
        assert!(first.summary.longest_gap >= 24.0);
    }
}

#[test]
fn a_loop_shorter_than_three_spacings_gets_three_stations() {
    let img = Image::new_fill(64, 64, 90u8);
    let tri = [(30.0, 30.0), (33.0, 30.0), (31.5, 32.5)];
    let prior =
        Curve::closed(tri.iter().map(|&(x, y)| Point2f::new(x, y)).collect()).expect("closed");
    let edge = track(rising(), &img, &prior);
    assert_eq!(edge.stations.len(), 3);
    assert!(edge.curve.is_closed());
    assert!((edge.spacing - prior.length() / 3.0).abs() < 1e-5);
    // A flat image: nothing observed, the run rejected, the gap the whole loop.
    assert_eq!(edge.summary.n_observed, 0);
    assert_eq!(edge.summary.reject, Some(EdgeTrackReject::TooFewObserved));
    assert!((edge.summary.longest_gap - prior.length()).abs() < 1e-4);
    for (p, st) in edge.curve.points().iter().zip(&edge.stations) {
        assert_eq!(*p, st.point);
    }
}
