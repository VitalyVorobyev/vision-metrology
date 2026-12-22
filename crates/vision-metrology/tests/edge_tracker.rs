//! `measure::EdgeTracker` end to end, on the ribbon fixture restricted to one wall.
//!
//! Every scene comes from `examples/common/ribbon.rs`: a light ribbon 60 px wide, blurred
//! by σ = 1.2 px, at 180 DN on a 40 DN background, along a line at 17°, a clockwise arc of
//! radius 150 px, or a sine of amplitude 12 px and period 160 px. The tracker follows the
//! ribbon's `+n` wall, 30 px from the centreline: along a scan from `−n` to `+n` it falls
//! from the ribbon to the background. The truth is the fixture's: `nearest(p)` gives a
//! point's arc length and its signed distance from the centreline.
//!
//! - **Accuracy.** A prior 4 px off and bent by a further ±2 px lands on the wall.
//! - **Determinism.** Repeated calls, a reused tracker and a fresh one agree to the bit;
//!   `u8`, `u16` and `f32` renders agree to quantisation.
//! - **Conventions.** A reversed prior asks for the opposite polarity and gives the same
//!   curve reversed, with its normals and offsets flipped.
//! - **Absence.** A flat image or the wrong polarity is an `Ok` result with every station
//!   rejected and the run rejected; an edge leaving the image is rejected there; a gap is
//!   bridged, reported, and never observed.
//! - **The mask.** An occluder under the mask is not evidence; without the mask it is.
//! - **Selection.** In a gap beside a parallel edge, independent selection locks onto
//!   that edge and the coupled path does not; an expected offset chooses between two
//!   parallel edges; a parallel edge lowers the margin.
//! - **Sequences.** A prior predicted from the previous frame's refined curve follows a
//!   moving edge without drift.
//! - **Arguments.** A mask of another size and an absurd spacing are errors.
//! - **Explaining.** `diagnostics::explain_edge` returns `track`'s result to the bit, with
//!   every station traced, and leaves the tracker as it was.
//!
//! Stations within `END_MARGIN` px of a ribbon end or of a gap's end carry no truth (the
//! fixture cuts the ribbon square there) and are left out of accuracy checks.

#[path = "../examples/common/ribbon.rs"]
mod ribbon;

use std::f64::consts::TAU;

use ribbon::{Curve, P2, Raster, Ribbon, Scene, Stripe, Width};
use vision_metrology::curve::Curve as Prior;
use vision_metrology::measure::diagnostics::explain_edge;
use vision_metrology::measure::{
    EdgeCaliper, EdgeExpectation, EdgeReject, EdgeSelection, EdgeTrackConfig, EdgeTrackReject,
    EdgeTrackTuning, EdgeTracker, PolaritySelect, RejectReason, TrackedEdge,
};
use vision_metrology::{Error, Image, Point2f};

const SIZE: (usize, usize) = (340, 280);
const BG: f64 = 40.0;
const FG: f64 = 180.0;
const SIGMA: f64 = 1.2;
const WIDTH: f64 = 60.0;
/// The tracked wall's distance from the centreline along `+n`, px.
const WALL: f64 = 0.5 * WIDTH;
/// Arc length, px, from a ribbon end or a gap end within which a station carries no truth.
const END_MARGIN: f64 = 10.0;

/// The refined curve's worst distance from the wall, px, on a noise-free `u8` render with
/// the default config. Measured: 0.008 (line), 0.019 (arc), 0.058 (sine, whose wall bends
/// at a radius of 24 px on the inside of each turn).
const EDGE_TOL: f64 = 0.09;
/// The same across a bridged gap of 40 px, where the curve rests on no observation.
/// Measured: 0.12.
const BRIDGE_TOL: f64 = 0.2;

fn line() -> Curve {
    let a = P2::new(60.0, 60.0);
    Curve::line(a, a + P2::polar(17f64.to_radians()) * 220.0)
}

fn arc() -> Curve {
    Curve::arc(P2::new(170.0, 250.0), 150.0, -2.4, 1.4)
}

fn sine() -> Curve {
    Curve::sine(P2::new(60.0, 130.0), P2::polar(0.1), 240.0, 12.0, 160.0)
}

fn ribbon_on(curve: Curve) -> Ribbon {
    Ribbon::new(curve, Width::Const(WIDTH))
}

fn render(ribbon: &Ribbon) -> Raster {
    Scene::new(SIZE.0, SIZE.1, ribbon.clone(), BG, FG, SIGMA).render()
}

/// A prior along `ribbon`'s wall from arc length `s0` to `s1`, a vertex every 4 px, moved
/// by `bend(s)` px along the true normal.
fn prior(ribbon: &Ribbon, s0: f64, s1: f64, bend: impl Fn(f64) -> f64) -> Prior {
    let n = ((s1 - s0) / 4.0).ceil() as usize;
    let pts = (0..=n)
        .map(|k| {
            let s = s0 + (s1 - s0) * k as f64 / n as f64;
            (ribbon.curve.center(s) + ribbon.curve.normal(s) * (WALL + bend(s))).point()
        })
        .collect();
    Prior::open(pts).expect("a prior")
}

/// The standard perturbed prior: 15 px in from each end, 4 px off the wall and bent by a
/// further ±2 px over the ribbon's length.
fn perturbed(ribbon: &Ribbon) -> Prior {
    let len = ribbon.length();
    prior(ribbon, 15.0, len - 15.0, |s| {
        4.0 + 2.0 * (TAU * s / len).sin()
    })
}

/// The default config for the wall's polarity along the fixture's direction.
fn falling() -> EdgeTrackConfig {
    EdgeTrackConfig::new(PolaritySelect::Falling)
}

/// Whether arc length `s` carries truth: away from the ends and from every gap's ends.
fn has_truth(ribbon: &Ribbon, s: f64) -> bool {
    let away = |a: f64| (s - a).abs() > END_MARGIN;
    away(0.0) && away(ribbon.length()) && ribbon.gaps.iter().all(|&(a, b)| away(a) && away(b))
}

/// The refined curve's worst distance from the wall over the stations with truth, and how
/// many were checked.
fn worst_error(edge: &TrackedEdge, ribbon: &Ribbon) -> (f64, usize) {
    let (mut worst, mut n) = (0.0f64, 0);
    for p in edge.curve.points() {
        let (s, d) = ribbon.nearest(*p);
        if has_truth(ribbon, s) {
            worst = worst.max((d - WALL).abs());
            n += 1;
        }
    }
    (worst, n)
}

fn track(cfg: EdgeTrackConfig, img: &Image<u8>, prior: &Prior) -> TrackedEdge {
    let mut tracker = EdgeTracker::new(cfg).expect("a valid config");
    tracker
        .track(img.as_view(), prior, None)
        .expect("a trackable prior")
}

#[test]
fn a_perturbed_prior_lands_on_the_edge() {
    for (name, curve) in [("line", line()), ("arc", arc()), ("sine", sine())] {
        let ribbon = ribbon_on(curve);
        let img = render(&ribbon).to_u8();
        let prior = perturbed(&ribbon);
        let edge = track(falling(), &img, &prior);

        let n = edge.stations.len();
        assert_eq!(edge.curve.points().len(), n);
        assert!(!edge.curve.is_closed());
        assert_eq!(n, (prior.length() / 4.0).round() as usize + 1);
        let (worst, checked) = worst_error(&edge, &ribbon);
        eprintln!("{name}: worst {worst:.4} px over {checked} of {n} stations");
        assert!(checked > 30, "{name}: {checked} stations checked");
        assert!(worst < EDGE_TOL, "{name}: worst error {worst} px");

        let sum = &edge.summary;
        assert_eq!((sum.n_observed, sum.support), (n, 1.0), "{name}");
        assert_eq!((sum.longest_gap, sum.reject), (0.0, None), "{name}");
        assert!(sum.rejects.is_empty(), "{name}");
        // The residual is the observation less the refined curve, at every station.
        assert!(sum.residual_max < 0.1, "{name}: {}", sum.residual_max);
        assert!(sum.residual_rms <= sum.residual_max, "{name}");
        // The wall is alone in its window: the other answer is absence.
        assert!(
            sum.margin.expect("observed") > 1.0,
            "{name}: {:?}",
            sum.margin
        );
        for (st, p) in edge.stations.iter().zip(edge.curve.points()) {
            let hit = st.hit.expect("every station observes the wall");
            assert!((hit.residual - (hit.offset - st.smoothed)).abs() < 1e-6);
            assert!((0.0..=1.0).contains(&hit.weight) && hit.strength > 20.0);
            // The observation is native: the caliper's own edge, along the station's normal.
            let on_normal = st.point + st.normal * hit.offset;
            assert!((on_normal - hit.edge.p).norm() < 1e-3, "{name}");
            // The refined vertex is the station moved by its smoothed offset.
            assert!((st.point + st.normal * st.smoothed - *p).norm() < 1e-4);
            assert!((st.normal.x + st.tangent.y).abs() < 1e-6);
            assert!((st.normal.y - st.tangent.x).abs() < 1e-6);
            assert!(st.margin.is_some());
        }
    }
}

/// A prior off by a constant is corrected in full however stiff the smoothing, on a line
/// and round a closed circle, across a masked stretch.
#[test]
fn a_constant_offset_passes_at_any_stiffness() {
    let c = Point2f::new(130.0, 120.0);
    let blur = |d: f32| 40.0 + 140.0 / (1.0 + (-d / 0.6).exp());
    let image = |inside: &dyn Fn(f32, f32) -> f32| {
        let at = |i: usize| blur(inside((i % 260) as f32, (i / 260) as f32));
        Image::from_vec(260, 240, (0..260 * 240).map(at).collect()).expect("an image")
    };
    let half = image(&|x, _| 80.0 - x);
    let disc = image(&|x, y| 80.0 - (Point2f::new(x, y) - c).norm());
    let straight =
        |x: f32| Prior::open(vec![Point2f::new(x, 20.0), Point2f::new(x, 220.0)]).expect("a line");
    let circle = |r: f32| {
        let at = |k: usize| {
            let (sin, cos) = (k as f32 / 180.0 * std::f32::consts::TAU).sin_cos();
            Point2f::new(c.x + r * cos, c.y + r * sin)
        };
        Prior::closed((0..180).map(at).collect()).expect("a circle")
    };
    let mut mask = Image::new_fill(260, 240, 255u8);
    for i in (0..260 * 240).filter(|i| (90..140).contains(&(i / 260)) && i % 260 < 120) {
        mask.data_mut()[i] = 0;
    }
    for spacing in [1.0f32, 4.0] {
        for bending_px in [4.0f32, 30.0, 50.0, 100.0, 1e4, f32::MAX] {
            let run = |img: &Image<f32>, prior: &Prior| {
                // Both normals point into the bright side.
                let mut cfg = EdgeTrackConfig::new(PolaritySelect::Rising);
                cfg.spacing = spacing;
                cfg.tuning.bending_px = bending_px;
                let mut tracker = EdgeTracker::new(cfg).expect("a valid config");
                tracker
                    .track(img.as_view(), prior, Some(&mask.as_view()))
                    .expect("a trackable prior")
            };
            let open = run(&half, &straight(75.0));
            let closed = run(&disc, &circle(75.0));
            for (name, edge) in [("line", open), ("circle", closed)] {
                let sum = &edge.summary;
                assert!(
                    sum.support < 0.95 && sum.reject.is_none(),
                    "{name}: {sum:?}"
                );
                for (st, p) in edge.stations.iter().zip(edge.curve.points()) {
                    let off = match name {
                        "line" => p.x - 80.0,
                        _ => (p - c).norm() - 80.0,
                    };
                    // The circle's own offsets vary by the prior's chords, 0.01 px.
                    assert!(
                        off.abs() < 0.03 && (st.smoothed.abs() - 5.0).abs() < 0.03,
                        "{name}, h {spacing}, bending {bending_px}: off by {off} at {p:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn tracking_is_deterministic() {
    let ribbon = ribbon_on(sine());
    let img = render(&ribbon).noisy(3.0, 11).to_u8();
    let prior = perturbed(&ribbon);
    let mut tracker = EdgeTracker::new(falling()).expect("valid");
    let first = tracker.track(img.as_view(), &prior, None).expect("tracked");
    // Another prior in between, so the buffers hold something else.
    let other = ribbon_on(line());
    let _ = tracker.track(img.as_view(), &perturbed(&other), None);
    let again = tracker.track(img.as_view(), &prior, None).expect("tracked");
    assert_eq!(first, again);
    assert_eq!(first, track(falling(), &img, &prior));
}

#[test]
fn pixel_types_agree() {
    let ribbon = ribbon_on(sine());
    let raster = render(&ribbon);
    let prior = perturbed(&ribbon);
    let base = track(falling(), &raster.to_u8(), &prior);
    // `u16` is DN × 256: the threshold and the evidence scale go with it.
    let d = falling();
    let cfg16 = EdgeTrackConfig {
        caliper: EdgeCaliper {
            threshold: 256.0 * d.caliper.threshold,
            ..d.caliper
        },
        saturation: 256.0 * d.saturation,
        selection: match d.selection {
            EdgeSelection::Coupled(c) => {
                EdgeSelection::Coupled(vision_metrology::measure::EdgeCoupling {
                    absent_level: 256.0 * c.absent_level,
                    ..c
                })
            }
            other => other,
        },
        ..d
    };
    let wide = EdgeTracker::new(cfg16)
        .expect("valid")
        .track(raster.to_u16().as_view(), &prior, None)
        .expect("tracked");
    let float = EdgeTracker::new(d)
        .expect("valid")
        .track(raster.to_f32().as_view(), &prior, None)
        .expect("tracked");
    for (name, other) in [("u16", &wide), ("f32", &float)] {
        assert_eq!(other.stations.len(), base.stations.len());
        let mut worst = 0.0f32;
        for (a, b) in base.curve.points().iter().zip(other.curve.points()) {
            worst = worst.max((*a - *b).norm());
        }
        eprintln!("u8 vs {name}: {worst:.4} px");
        // Measured: 0.004 px against either, u8's rounding.
        assert!(worst < 0.02, "u8 vs {name}: {worst}");
        assert_eq!(other.summary.n_observed, base.summary.n_observed);
    }
}

#[test]
fn a_reversed_prior_gives_the_same_curve_reversed() {
    let ribbon = ribbon_on(sine());
    let img = render(&ribbon).to_u8();
    let prior = perturbed(&ribbon);
    let forward = track(falling(), &img, &prior);
    // Run the other way, the normal flips: the wall now rises along each scan.
    let rising = EdgeTrackConfig::new(PolaritySelect::Rising);
    let backward = track(rising, &img, &prior.reversed());
    let n = forward.stations.len();
    assert_eq!(backward.stations.len(), n);
    for (i, (f, p)) in forward
        .stations
        .iter()
        .zip(forward.curve.points())
        .enumerate()
    {
        let (b, q) = (
            &backward.stations[n - 1 - i],
            backward.curve.points()[n - 1 - i],
        );
        assert!((*p - q).norm() < 2e-3, "station {i}: {p:?} vs {q:?}");
        assert!((f.normal + b.normal).norm() < 1e-4, "station {i}");
        let (hf, hb) = (f.hit.expect("observed"), b.hit.expect("observed"));
        assert!((hf.offset + hb.offset).abs() < 2e-3, "station {i}");
        assert!((hf.edge.p - hb.edge.p).norm() < 2e-3, "station {i}");
    }
    // The polarity is along the scan: asking the reversed prior for a falling edge finds
    // none.
    let none = track(falling(), &img, &prior.reversed());
    assert_eq!(none.summary.n_observed, 0);
    // Either polarity finds the wall both ways.
    let any = track(
        EdgeTrackConfig::new(PolaritySelect::Any),
        &img,
        &prior.reversed(),
    );
    assert_eq!(any.summary.n_observed, n);
}

#[test]
fn a_missing_edge_is_a_result_not_an_error() {
    let ribbon = ribbon_on(line());
    let prior = perturbed(&ribbon);
    let flat = Image::new_fill(SIZE.0, SIZE.1, 90u8);
    let wrong = EdgeTrackConfig::new(PolaritySelect::Rising);
    let img = render(&ribbon).to_u8();
    for (name, edge, reason) in [
        (
            "flat",
            track(falling(), &flat, &prior),
            RejectReason::NoEdge,
        ),
        (
            "wrong polarity",
            track(wrong, &img, &prior),
            RejectReason::WrongPolarity,
        ),
    ] {
        let n = edge.stations.len();
        let sum = &edge.summary;
        assert_eq!((sum.n_observed, sum.support), (0, 0.0), "{name}");
        assert_eq!(sum.reject, Some(EdgeTrackReject::TooFewObserved), "{name}");
        assert_eq!(
            sum.rejects,
            vec![(EdgeReject::Caliper(reason), n)],
            "{name}"
        );
        assert_eq!(sum.margin, None, "{name}");
        assert_eq!((sum.residual_rms, sum.residual_max), (0.0, 0.0), "{name}");
        assert!((sum.longest_gap - edge.spacing * n as f32).abs() < 1e-3);
        // The refined curve is the prior's stations, unmoved.
        for (st, p) in edge.stations.iter().zip(edge.curve.points()) {
            assert_eq!(st.hit, Err(EdgeReject::Caliper(reason)), "{name}");
            assert_eq!((st.smoothed, st.margin), (0.0, None), "{name}");
            assert_eq!(st.point, *p, "{name}");
        }
    }
}

#[test]
fn an_edge_leaving_the_image_is_rejected_where_it_leaves() {
    // The line's wall runs off the right edge of a narrower image.
    let ribbon = ribbon_on(line());
    let full = render(&ribbon).to_u8();
    let w = 180usize;
    let mut data = Vec::with_capacity(w * SIZE.1);
    for y in 0..SIZE.1 {
        data.extend_from_slice(&full.as_view().row(y)[..w]);
    }
    let img = Image::from_vec(w, SIZE.1, data).expect("sized");
    let prior = perturbed(&ribbon);
    let edge = track(falling(), &img, &prior);
    let mut outside = 0;
    for st in &edge.stations {
        let hit_x = st.hit.map(|h| h.edge.p.x);
        // Past the image by more than a strip's half-length, every sample is off it.
        if st.point.x > w as f32 + 20.0 {
            outside += 1;
            assert_eq!(
                st.hit.map(|h| h.offset),
                Err(EdgeReject::Caliper(RejectReason::OffImage)),
                "a station beyond the image at x = {}",
                st.point.x
            );
        }
        if let Ok(x) = hit_x {
            assert!(x <= (w - 1) as f32, "an edge in border fill at x = {x}");
        }
    }
    assert!(outside > 5, "{outside} stations beyond the image");
    assert!(edge.summary.n_observed > 20);
    assert!(edge.summary.longest_gap > 60.0);
}

/// The line's ribbon with no ribbon over `[s0, s1]`.
fn gapped(s0: f64, s1: f64) -> Ribbon {
    ribbon_on(line()).gap(s0, s1)
}

#[test]
fn a_gap_is_bridged_and_reported_and_never_observed() {
    let ribbon = gapped(90.0, 130.0);
    let img = render(&ribbon).to_u8();
    let prior = perturbed(&ribbon);
    for selection in [EdgeSelection::Independent, EdgeSelection::default()] {
        let cfg = EdgeTrackConfig {
            selection,
            ..falling()
        };
        let edge = track(cfg, &img, &prior);
        let mut inside = 0;
        for (st, p) in edge.stations.iter().zip(edge.curve.points()) {
            let (s, d) = ribbon.nearest(*p);
            if s > 94.0 && s < 126.0 {
                inside += 1;
                // Nothing to observe: the square ends of the gap are across the scan.
                assert!(st.hit.is_err(), "observed inside the gap at s = {s:.1}");
                assert_eq!(st.margin, None);
                // The curve goes on across it, on the wall's line.
                assert!(
                    (d - WALL).abs() < BRIDGE_TOL,
                    "bridged {:.3} px off at s = {s:.1}",
                    d - WALL
                );
            }
        }
        assert!(inside >= 7, "{inside} stations inside the gap");
        let sum = &edge.summary;
        assert!(
            (f64::from(sum.longest_gap) - 40.0).abs() <= 8.0,
            "longest gap {}",
            sum.longest_gap
        );
        assert_eq!(sum.reject, None);
        assert_eq!(
            sum.n_observed + sum.rejects.iter().map(|r| r.1).sum::<usize>(),
            edge.stations.len()
        );
        let (worst, _) = worst_error(&edge, &ribbon);
        assert!(worst < BRIDGE_TOL, "worst {worst}");

        // The same run with a limit on the gap is rejected, and still returned.
        let limited = EdgeTrackConfig {
            tuning: EdgeTrackTuning {
                max_gap: Some(20.0),
                ..cfg.tuning
            },
            ..cfg
        };
        let again = track(limited, &img, &prior);
        assert_eq!(again.summary.reject, Some(EdgeTrackReject::GapTooLong));
        assert_eq!(again.curve, edge.curve);
    }
}

/// Paint a disc of `value` on `img` and return the mask that excludes it.
fn occlude(img: &mut Image<u8>, c: Point2f, radius: f32, value: u8) -> Image<u8> {
    let (w, h) = (img.width(), img.height());
    let mut mask = Image::new_fill(w, h, 255u8);
    for y in 0..h {
        for x in 0..w {
            if (Point2f::new(x as f32, y as f32) - c).norm() <= radius {
                img.as_view_mut().row_mut(y)[x] = value;
                mask.as_view_mut().row_mut(y)[x] = 0;
            }
        }
    }
    mask
}

#[test]
fn a_masked_occluder_is_not_evidence() {
    let ribbon = ribbon_on(line());
    let len = ribbon.length();
    let mut img = render(&ribbon).to_u8();
    // A bright disc over the wall, its rim 5 px outside the wall at its middle: along the
    // scan the rim falls to the background, as the wall does.
    let c =
        (ribbon.curve.center(0.5 * len) + ribbon.curve.normal(0.5 * len) * (WALL - 13.0)).point();
    let mask = occlude(&mut img, c, 18.0, 230);
    let prior = perturbed(&ribbon);
    let mut tracker = EdgeTracker::new(falling()).expect("valid");

    let masked = tracker
        .track(img.as_view(), &prior, Some(&mask.as_view()))
        .expect("tracked");
    let mut hidden = 0;
    for st in &masked.stations {
        match st.hit {
            Ok(hit) => {
                // Every observation is the wall, clear of the disc.
                let (_, d) = ribbon.nearest(hit.edge.p);
                assert!(
                    (d - WALL).abs() < 0.1,
                    "an observation {:.2} px off the wall",
                    d - WALL
                );
                assert!((hit.edge.p - c).norm() > 18.0 + 2.0);
            }
            Err(r) => {
                assert_eq!(r, EdgeReject::Masked);
                hidden += 1;
            }
        }
    }
    assert!(hidden >= 6, "{hidden} masked stations");
    assert_eq!(masked.summary.rejects, vec![(EdgeReject::Masked, hidden)]);
    let (worst, _) = worst_error(&masked, &ribbon);
    assert!(worst < 0.1, "worst {worst} px with the mask");

    // Without the mask the disc's rim is an edge like any other.
    let bare = tracker.track(img.as_view(), &prior, None).expect("tracked");
    let on_rim = bare
        .stations
        .iter()
        .filter_map(|st| st.hit.ok())
        .filter(|h| ((h.edge.p - c).norm() - 18.0).abs() < 1.0)
        .count();
    assert!(on_rim >= 3, "{on_rim} observations on the rim");
    assert!(worst_error(&bare, &ribbon).0 > 1.0);

    // A mask of another size is an error.
    let small = Image::new_fill(SIZE.0 - 1, SIZE.1, 255u8);
    assert!(matches!(
        tracker.track(img.as_view(), &prior, Some(&small.as_view())),
        Err(Error::SizeMismatch { .. })
    ));
}

/// The gapped line beside a stripe whose far edge falls 9 px outside the wall.
fn gap_beside_a_stripe() -> (Ribbon, Image<u8>) {
    let ribbon = gapped(90.0, 130.0);
    let scene = Scene::new(SIZE.0, SIZE.1, ribbon.clone(), BG, FG, SIGMA).parallel(Stripe {
        offset: WALL + 7.5,
        width: 3.0,
        contrast: 40.0,
    });
    (ribbon, scene.render().to_u8())
}

/// Observations further than 1.5 px from the wall, or more than 3 px inside the gap.
fn wrong_locks(edge: &TrackedEdge, ribbon: &Ribbon) -> usize {
    edge.stations
        .iter()
        .filter_map(|st| st.hit.ok())
        .filter(|h| {
            let (s, d) = ribbon.nearest(h.edge.p);
            let in_gap = ribbon.gaps.iter().any(|&(a, b)| s > a + 3.0 && s < b - 3.0);
            (d - WALL).abs() > 1.5 || in_gap
        })
        .count()
}

#[test]
fn the_coupled_path_does_not_lock_onto_a_parallel_edge_in_a_gap() {
    let (ribbon, img) = gap_beside_a_stripe();
    let prior = perturbed(&ribbon);
    let independent = track(
        EdgeTrackConfig {
            selection: EdgeSelection::Independent,
            ..falling()
        },
        &img,
        &prior,
    );
    let coupled = track(falling(), &img, &prior);
    let (wi, wc) = (
        wrong_locks(&independent, &ribbon),
        wrong_locks(&coupled, &ribbon),
    );
    eprintln!("wrong locks: independent {wi}, coupled {wc}");
    // Measured: 10 stations of the gap lock onto the stripe.
    assert!(wi >= 8, "independent selection locks in the gap: {wi}");
    assert_eq!(wc, 0, "the coupled path does not");
    // The path saw those edges and called the stations absent.
    let absent = coupled
        .summary
        .rejects
        .iter()
        .find(|r| r.0 == EdgeReject::Absent)
        .map_or(0, |r| r.1);
    assert!(absent >= 8, "{absent} absent stations");
    assert!(worst_error(&coupled, &ribbon).0 < BRIDGE_TOL);
    // The wrong locks drag the independent curve off the wall beside the gap.
    assert!(coupled.summary.longest_gap > independent.summary.longest_gap + 20.0);
}

#[test]
fn an_expected_offset_chooses_between_parallel_edges() {
    // No gap: the wall, and the stripe's far edge 9 px outside it, both falling. The
    // prior lies between them, 4.5 px from each.
    let ribbon = ribbon_on(line());
    let scene = Scene::new(SIZE.0, SIZE.1, ribbon.clone(), BG, FG, SIGMA).parallel(Stripe {
        offset: WALL + 7.5,
        width: 3.0,
        contrast: 70.0,
    });
    let img = scene.render().to_u8();
    let len = ribbon.length();
    let prior = prior(&ribbon, 15.0, len - 15.0, |_| 4.5);
    for selection in [EdgeSelection::Independent, EdgeSelection::default()] {
        for (offset, want) in [(-4.5f32, WALL), (4.5, WALL + 9.0)] {
            let cfg = EdgeTrackConfig {
                selection,
                expected: Some(EdgeExpectation {
                    offset,
                    ..EdgeExpectation::default()
                }),
                ..falling()
            };
            let edge = track(cfg, &img, &prior);
            assert_eq!(edge.summary.support, 1.0);
            for p in edge.curve.points() {
                let (s, d) = ribbon.nearest(*p);
                if has_truth(&ribbon, s) {
                    assert!(
                        (d - want).abs() < 0.5,
                        "expected {offset}: the curve is {d:.2} px out, not {want}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_parallel_edge_lowers_the_margin() {
    let ribbon = ribbon_on(line());
    let alone = render(&ribbon).to_u8();
    // A stripe as bright as the ribbon, 8 px wide: its far edge, 13 px outside the wall,
    // falls as the wall does and is as strong.
    let beside = Scene::new(SIZE.0, SIZE.1, ribbon.clone(), BG, FG, SIGMA)
        .parallel(Stripe {
            offset: WALL + 9.0,
            width: 8.0,
            contrast: FG - BG,
        })
        .render()
        .to_u8();
    // The prior runs between the two edges, 6.5 px from each.
    let len = ribbon.length();
    let prior = prior(&ribbon, 15.0, len - 15.0, |_| 6.5);
    for selection in [EdgeSelection::Independent, EdgeSelection::default()] {
        let cfg = EdgeTrackConfig {
            selection,
            ..falling()
        };
        let (clear, rival) = (track(cfg, &alone, &prior), track(cfg, &beside, &prior));
        // A margin is never infinite, whichever the selection.
        for edge in [&clear, &rival] {
            assert_eq!(edge.summary.support, 1.0);
            assert!(
                edge.stations
                    .iter()
                    .all(|s| s.margin.is_none_or(f32::is_finite))
            );
        }
        let beside_margin = rival.summary.margin.expect("every station has a rival");
        assert!(rival.stations.iter().all(|s| s.margin.is_some()));
        eprintln!(
            "{selection:?}: margin {:?} alone, {beside_margin:.3} beside a parallel edge",
            clear.summary.margin
        );
        // Two edges as strong and as far from the prior: next to nothing between them.
        assert!((0.0..0.5).contains(&beside_margin), "{beside_margin}");
        match selection {
            // Alone, an independent station has no rival and so no margin.
            EdgeSelection::Independent => {
                assert_eq!(clear.summary.margin, None);
                assert!(clear.stations.iter().all(|s| s.margin.is_none()));
            }
            // The path's rival is absence: a finite margin, and a far larger one.
            _ => {
                let alone_margin = clear.summary.margin.expect("absence is a rival");
                assert!(
                    alone_margin > 4.0 * beside_margin.max(0.1),
                    "{alone_margin}"
                );
            }
        }
    }
}

#[test]
fn the_curve_does_not_depend_on_the_spacing() {
    let ribbon = ribbon_on(sine());
    let img = render(&ribbon).to_u8();
    let prior = perturbed(&ribbon);
    for spacing in [2.0f32, 4.0, 8.0] {
        let edge = track(
            EdgeTrackConfig {
                spacing,
                ..falling()
            },
            &img,
            &prior,
        );
        assert!((edge.spacing - spacing).abs() < 0.1 * spacing);
        let (worst, n) = worst_error(&edge, &ribbon);
        eprintln!("spacing {spacing}: worst {worst:.4} px over {n} stations");
        // Measured: 0.027, 0.029 and 0.050 px.
        assert!(worst < 0.075, "spacing {spacing}: {worst}");
        assert_eq!(edge.summary.support, 1.0);
    }
}

#[test]
fn predicted_priors_follow_a_moving_edge() {
    // The arc's ribbon moves by (2.5, −1.5) px a frame. The caller predicts each frame's
    // prior from the previous refined curve and a motion estimate that is 1.5 px short.
    let (step, guess) = (P2::new(2.5, -1.5), P2::new(1.3, -0.6));
    let frames = 6;
    let ribbons: Vec<Ribbon> = (0..frames)
        .map(|k| {
            let c = P2::new(150.0, 250.0) + step * f64::from(k);
            ribbon_on(Curve::arc(c, 150.0, -2.4, 1.4))
        })
        .collect();
    let mut tracker = EdgeTracker::new(falling()).expect("valid");
    let mut prior = perturbed(&ribbons[0]);
    let mut lengths = Vec::new();
    for (k, ribbon) in ribbons.iter().enumerate() {
        let img = render(ribbon).noisy(2.0, 40 + k as u64).to_u8();
        let edge = tracker.track(img.as_view(), &prior, None).expect("tracked");
        let (worst, n) = worst_error(&edge, ribbon);
        eprintln!(
            "frame {k}: worst {worst:.4} px over {n} stations, support {}",
            edge.summary.support
        );
        // Measured: at most 0.12 px in any frame, under 2 DN of noise.
        assert!(worst < 0.2, "frame {k}: worst {worst} px");
        assert_eq!(edge.summary.support, 1.0, "frame {k}");
        assert_eq!(edge.summary.reject, None, "frame {k}");
        lengths.push(edge.curve.length());
        // The next prior: this frame's refined curve, moved by the predicted motion.
        let moved = edge
            .curve
            .points()
            .iter()
            .map(|p| Point2f::new(p.x + guess.x as f32, p.y + guess.y as f32))
            .collect();
        prior = Prior::open(moved).expect("a prior");
    }
    // The tracker corrects along the normals only: where the curve starts and stops
    // along the edge is the prediction's. It changes by the motion's error, not more.
    let (first, last) = (lengths[0], lengths[frames as usize - 1]);
    assert!((first - last).abs() < 6.0, "length {first} to {last}");
}

#[test]
fn untrackable_arguments_are_errors() {
    let ribbon = ribbon_on(line());
    let img = render(&ribbon).to_u8();
    let mut tracker = EdgeTracker::new(falling()).expect("valid");
    // More than 2^22 stations.
    let fine = EdgeTrackConfig {
        spacing: 1e-5,
        ..falling()
    };
    assert!(matches!(
        EdgeTracker::new(fine)
            .expect("valid")
            .track(img.as_view(), &perturbed(&ribbon), None),
        Err(Error::InvalidConfig(_))
    ));
    // A bad config is refused, and the tracker keeps its old one.
    let bad = EdgeTrackConfig {
        max_offset: 0.0,
        ..falling()
    };
    assert!(matches!(
        EdgeTracker::new(bad),
        Err(Error::InvalidConfig(_))
    ));
    assert!(tracker.set_config(bad).is_err());
    assert_eq!(*tracker.config(), falling());
    // A prior shorter than the spacing still has two stations.
    let short =
        Prior::open(vec![Point2f::new(100.0, 100.0), Point2f::new(101.0, 100.0)]).expect("a prior");
    let edge = tracker.track(img.as_view(), &short, None).expect("tracked");
    assert_eq!(edge.stations.len(), 2);
}

/// A scene with observed, absent, masked and edgeless stations: the gap beside the
/// stripe, a masked disc over the wall and the stripe, and a prior that runs 30 px past
/// the ribbon's end.
fn troubled() -> (Image<u8>, Image<u8>, Prior) {
    let (ribbon, mut img) = gap_beside_a_stripe();
    let c = (ribbon.curve.center(40.0) + ribbon.curve.normal(40.0) * WALL).point();
    let mask = occlude(&mut img, c, 18.0, 230);
    let len = ribbon.length();
    let along = prior(&ribbon, 15.0, len - 4.0, |s| {
        4.0 + 2.0 * (TAU * s / len).sin()
    });
    let mut pts = along.points().to_vec();
    let (end, t) = (pts[pts.len() - 1], ribbon.tangent(len));
    pts.extend((1..=6).map(|k| end + t * (5.0 * k as f32)));
    (img, mask, Prior::open(pts).expect("a prior"))
}

#[test]
fn explaining_returns_what_track_returns() {
    let (img, mask, prior) = troubled();
    for selection in [EdgeSelection::Independent, EdgeSelection::default()] {
        let cfg = EdgeTrackConfig {
            selection,
            ..falling()
        };
        let mut tracker = EdgeTracker::new(cfg).expect("valid");
        let mask = Some(mask.as_view());
        let before = tracker
            .track(img.as_view(), &prior, mask.as_ref())
            .expect("tracked");
        let trace =
            explain_edge(&mut tracker, img.as_view(), &prior, mask.as_ref()).expect("tracked");
        assert_eq!(trace.result, before);
        // Explaining leaves the tracker as it was.
        let after = tracker
            .track(img.as_view(), &prior, mask.as_ref())
            .expect("tracked");
        assert_eq!(after, before);

        assert_eq!(trace.stations.len(), before.stations.len());
        let mut kinds = [0usize; 4];
        for (tr, st) in trace.stations.iter().zip(&before.stations) {
            assert_eq!(tr.window, (-10.0, 10.0));
            // The strip runs through the station, along its normal.
            let mid = tr.strip.start + (tr.strip.end - tr.strip.start) * 0.5;
            assert!((mid - st.point).norm() < 1e-3);
            match st.hit {
                Ok(hit) => {
                    kinds[0] += 1;
                    assert!(tr.caliper.edges.contains(&hit.edge));
                    let t = hit.edge.t - 0.5 * tr.strip.length();
                    assert!((t - hit.offset).abs() < 1e-4);
                }
                Err(EdgeReject::Caliper(r)) => {
                    kinds[1] += 1;
                    assert_eq!(tr.caliper.reject, Some(r));
                }
                Err(EdgeReject::Masked) => kinds[2] += 1,
                // The caliper found edges; the tracker passed over them.
                Err(_) => {
                    kinds[3] += 1;
                    assert!(!tr.caliper.edges.is_empty());
                }
            }
        }
        eprintln!("{selection:?}: observed, edgeless, masked, other = {kinds:?}");
        assert!(kinds[0] > 20 && kinds[1] >= 3 && kinds[2] >= 3);
        if selection != EdgeSelection::Independent {
            assert!(kinds[3] >= 1, "the path's absent stations: {}", kinds[3]);
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn an_edge_trace_serializes() {
    let (img, mask, prior) = troubled();
    let mut tracker = EdgeTracker::new(falling()).expect("valid");
    let trace =
        explain_edge(&mut tracker, img.as_view(), &prior, Some(&mask.as_view())).expect("tracked");
    let v = serde_json::to_value(&trace).expect("serializable");
    let n = trace.result.stations.len();
    assert_eq!(v["stations"].as_array().map(Vec::len), Some(n));
    assert_eq!(v["result"]["curve"].as_array().map(Vec::len), Some(n));
    assert_eq!(v["result"]["stations"].as_array().map(Vec::len), Some(n));
    let st = &v["result"]["stations"][0];
    assert!(st["hit"].get("Ok").is_some() || st["hit"].get("Err").is_some());
    assert!(v["stations"][0]["caliper"]["profile"].is_array());
}
