//! A setting in pixels means the same distance on every placement and at every station.
//!
//! A caliper spreads its samples evenly over its extent, so they sit more than `step` apart
//! when the extent is not a whole number of steps. σ, the smoothing radius and the
//! half-contrast distances are converted to samples with that real spacing.

#[path = "../examples/common/ribbon_scene.rs"]
mod ribbon_scene;

use std::num::NonZeroUsize;

use ribbon_scene::{Curve, P2, RibbonShape, Scene, Width};
use vision_metrology::Contrast;
use vision_metrology::measure::diagnostics::{explain, explain_edge, explain_ribbon};
use vision_metrology::measure::{
    Caliper, Derivative, EdgeTrackConfig, EdgeTracker, Locate, MeasureArc, MeasureConfig,
    MeasureRadial, MeasureRect, MeasureStrip, PolaritySelect, ProfileConfig, RibbonConfig,
    RibbonTracker,
};
use vision_metrology::{Image, Point2f};

/// A ramp in `x` with a soft step at `x = 40.3`, constant in `y`.
fn soft_step() -> Image<f32> {
    let data = (0..96 * 48)
        .map(|i| {
            let x = (i % 96) as f32 - 40.3;
            100.0 + 80.0 * (x / 1.5).tanh() + 0.4 * x
        })
        .collect();
    Image::from_vec(96, 48, data).expect("valid image")
}

/// A rect and a radial caliper read what the strip over the same span reads: at 19.9 px the
/// 20 samples are 1.047 px apart. Smoothing over 1.047 px instead of 1 px moved the
/// half-contrast crossing and lowered the response by several per cent.
#[test]
fn every_placement_smooths_over_the_same_distance() {
    let img = soft_step();
    let half_len = 9.95f32;
    let (x, y) = (41.0f32, 24.0f32);
    for (derivative, locate) in [
        (Derivative::DerivativeOfGaussian, Locate::default()),
        (
            Derivative::SmoothThenCentral { radius_px: 4.0 },
            Locate::HalfContrast {
                flank_near_px: 1.0,
                flank_far_px: 4.0,
                tol_px: 1e-4,
                max_iter: NonZeroUsize::new(10).expect("nonzero"),
                min_contrast: 5.0,
            },
        ),
    ] {
        let cfg = MeasureConfig {
            threshold: Contrast::Raw(2.0),
            locate,
            profile: ProfileConfig {
                sigma: 1.6,
                derivative,
                ..ProfileConfig::default()
            },
            ..MeasureConfig::default()
        };
        let strip = MeasureStrip {
            start: Point2f::new(x - half_len, y),
            end: Point2f::new(x + half_len, y),
            half_width: 0.0,
            samples: None,
            across: None,
        };
        let rect = MeasureRect {
            center: Point2f::new(x, y),
            angle: 0.0,
            half_len,
            half_width: 0.0,
        };
        let radial = MeasureRadial {
            center: Point2f::new(x - 20.0, y),
            radius: 20.0,
            angle: 0.0,
            half_len,
            half_width: 0.0,
        };
        // An arc so large that it is the same straight line, to 0.005 px.
        let arc = MeasureArc {
            center: Point2f::new(x, y + 10_000.0),
            radius: 10_000.0,
            angle_start: -std::f32::consts::FRAC_PI_2 - half_len / 10_000.0,
            angle_extent: 2.0 * half_len / 10_000.0,
            half_width: 0.0,
        };
        let want = explain(
            &mut Caliper::strip(strip, cfg).expect("a valid caliper"),
            &img,
        );
        assert_eq!((want.samples, want.edges.len()), (20, 1), "{derivative:?}");
        for (name, tol, mut cal) in [
            (
                "rect",
                1e-3,
                Caliper::rect(rect, cfg).expect("a valid caliper"),
            ),
            (
                "radial",
                1e-3,
                Caliper::radial(radial, cfg).expect("a valid caliper"),
            ),
            (
                "arc",
                1e-2,
                Caliper::arc(arc, cfg).expect("a valid caliper"),
            ),
        ] {
            let got = explain(&mut cal, &img);
            assert_eq!(got.edges.len(), 1, "{name}, {derivative:?}");
            let (g, w) = (got.edges[0], want.edges[0]);
            assert!(
                (g.p.x - w.p.x).abs() < tol && (g.amplitude / w.amplitude - 1.0).abs() < tol,
                "{name}, {derivative:?}: {g:?}, the strip reads {w:?}"
            );
        }
    }
}

/// Every station of a tracker has the same strip, so the same spacing and the same kernel.
/// Read from endpoints rounded to `f32`, the spacing differed by a few ulps between
/// stations, and the kernel's radius between 3 and 4 samples.
#[test]
fn every_station_of_a_tracker_has_the_same_spacing() {
    let a = P2::new(60.0, 70.0);
    let curve = Curve::line(a, a + P2::polar(17f64.to_radians()) * 220.0);
    let shape = RibbonShape::new(curve, Width::Const(50.0));
    let img = Scene::new(340, 280, shape.clone(), 40.0, 180.0, 1.2)
        .render()
        .to_u8();
    let along = |off: f64| -> Vec<Point2f> {
        (0..=40)
            .map(|k| {
                let s = 15.0 + 4.7 * f64::from(k);
                (shape.curve.center(s) + shape.curve.normal(s) * off).point()
            })
            .collect()
    };

    let cfg = RibbonConfig::default();
    let mut tracker = RibbonTracker::new(cfg).expect("a valid config");
    let prior = vision_metrology::curve::Curve::open(along(2.0)).expect("a prior");
    let trace = explain_ribbon(&mut tracker, &img, &prior, None).expect("a trace");
    let (track, measure) = (cfg.track.profile.step, cfg.measure.profile.step);
    let mut stations = 0;
    for (st, step) in trace
        .passes
        .iter()
        .flat_map(|p| p.stations.iter().map(|s| (s, track)))
        .chain(trace.measure.iter().map(|s| (s, measure)))
    {
        assert_eq!(st.caliper.spacing, step, "ribbon station at {:?}", st.point);
        stations += 1;
    }
    assert!(stations > 100, "{stations} stations");

    let cfg = EdgeTrackConfig::new(PolaritySelect::Falling);
    let mut tracker = EdgeTracker::new(cfg).expect("a valid config");
    let prior = vision_metrology::curve::Curve::open(along(23.0)).expect("a prior");
    let trace = explain_edge(&mut tracker, &img, &prior, None).expect("a trace");
    for st in &trace.stations {
        assert_eq!(
            st.caliper.spacing, cfg.caliper.profile.step,
            "edge station at {:?}",
            st.strip.start
        );
    }
}
