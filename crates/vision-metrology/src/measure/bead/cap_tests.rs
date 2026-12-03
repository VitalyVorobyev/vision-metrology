//! The end rim on small rendered ends with exact geometry.

use vm_primitives::{Error, Image, Point2f, Vec2f};

use super::{BeadCap, BeadCapReject, BeadCapper};
use crate::measure::bead::{BeadCapConfig, BeadCapTuning, BeadPolarity};

/// `Φ(z)`, the standard normal CDF, to about 1e-7.
fn phi(z: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 on erf.
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    if z >= 0.0 {
        0.5 * (1.0 + y)
    } else {
        0.5 * (1.0 - y)
    }
}

/// A `w × h` image of the shape whose signed distance is `sdf` (negative inside): the
/// shape at `fg`, the background at `bg`, blurred by `Φ(−d/σ)` and averaged over 4 × 4
/// points per pixel.
fn render(
    w: usize,
    h: usize,
    bg: f64,
    fg: f64,
    sigma: f64,
    sdf: impl Fn(f64, f64) -> f64,
) -> Image<u8> {
    let mut data = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for i in 0..4 {
                for j in 0..4 {
                    let (sx, sy) = (
                        x as f64 - 0.375 + 0.25 * f64::from(i),
                        y as f64 - 0.375 + 0.25 * f64::from(j),
                    );
                    acc += phi(-sdf(sx, sy) / sigma);
                }
            }
            data.push((bg + (fg - bg) * acc / 16.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    Image::from_vec(w, h, data).expect("sized")
}

/// A vertical bead `2r` wide, centred on `x = 40`, running down from the chord `y = 30`
/// and closed upwards by a half disc of radius `r`.
fn half_disc(r: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, y| {
        let (u, v) = (x - 40.0, 30.0 - y);
        if v <= 0.0 {
            u.abs() - r
        } else {
            u.hypot(v) - r
        }
    }
}

/// The same bead closed by a square end `depth` px past the chord.
fn square(r: f64, depth: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, y| {
        let (qx, qy) = ((x - 40.0).abs() - r, (30.0 - y) - depth);
        if qx <= 0.0 && qy <= 0.0 {
            qx.max(qy)
        } else {
            qx.max(0.0).hypot(qy.max(0.0))
        }
    }
}

const UP: Vec2f = Vec2f::new(0.0, -1.0);

fn walls(r: f32) -> [Point2f; 2] {
    [Point2f::new(40.0 - r, 30.0), Point2f::new(40.0 + r, 30.0)]
}

fn measure(img: &Image<u8>, w: [Point2f; 2], heading: Vec2f) -> Result<BeadCap, BeadCapReject> {
    BeadCapper::new(BeadCapConfig::default()).unwrap().measure(
        img,
        None,
        w,
        heading,
        BeadPolarity::Light,
    )
}

/// The largest `|sdf|` over the rim.
fn worst(cap: &BeadCap, sdf: impl Fn(f64, f64) -> f64) -> f64 {
    cap.rim
        .iter()
        .map(|p| sdf(f64::from(p.x), f64::from(p.y)).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_half_disc_end_is_followed() {
    let img = render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0));
    let cap = measure(&img, walls(10.0), UP).expect("measured");
    let err = worst(&cap, half_disc(10.0));
    assert!(
        err < 0.3,
        "rim within 0.3 px of the half disc, worst {err:.3} px"
    );
    assert_eq!(cap.rim.len(), 61);
    assert!(cap.rim_evidence.iter().all(|e| e.is_some_and(|e| e > 0.5)));
    assert_eq!(cap.coverage, 1.0);
    assert!(cap.evidence > 0.7, "evidence {}", cap.evidence);
    assert!((cap.extent - 10.0).abs() < 0.3, "extent {}", cap.extent);
    assert_eq!(cap.center, Point2f::new(40.0, 30.0));
    assert_eq!(cap.outward, UP);
    assert_eq!(cap.half_chord, 10.0);
    // The rim starts at the first wall and ends at the second.
    let [l, r] = walls(10.0);
    assert!((cap.rim[0] - l).norm() < 0.4 && (cap.rim[60] - r).norm() < 0.4);
}

#[test]
fn a_square_end_is_followed() {
    for depth in [2.0, 6.0] {
        let img = render(80, 80, 40.0, 200.0, 0.8, square(10.0, depth));
        let cap = measure(&img, walls(10.0), UP).expect("measured");
        let err = worst(&cap, square(10.0, depth));
        eprintln!("square end {depth} px past the chord: worst {err:.3} px");
        assert!(
            err < 1.0,
            "rim within 1 px of the square end, worst {err:.3} px"
        );
        // The blurred corners read a little proud of the square.
        assert!(
            (f64::from(cap.extent) - depth).abs() < 0.6,
            "extent {}",
            cap.extent
        );
    }
}

#[test]
fn the_heading_picks_the_side() {
    // Walls listed the other way round and the heading reversed: the rim still closes
    // the bead upwards, from the first wall listed.
    let img = render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0));
    let [l, r] = walls(10.0);
    let cap = measure(&img, [r, l], Vec2f::new(0.3, -2.0)).expect("measured");
    assert_eq!(cap.outward, UP);
    assert!((cap.rim[0] - r).norm() < 0.4);
    assert!(worst(&cap, half_disc(10.0)) < 0.3);
}

#[test]
fn a_dark_bead_reads_the_other_polarity() {
    let img = render(80, 80, 200.0, 40.0, 0.8, half_disc(10.0));
    let mut capper = BeadCapper::new(BeadCapConfig::default()).unwrap();
    let cap = capper
        .measure(&img, None, walls(10.0), UP, BeadPolarity::Dark)
        .expect("measured");
    assert!(worst(&cap, half_disc(10.0)) < 0.3);
    // Read as a light bead, the edges count against: the end is not measured.
    let light = capper.measure(&img, None, walls(10.0), UP, BeadPolarity::Light);
    assert_eq!(light, Err(BeadCapReject::Weak));
}

#[test]
fn an_end_without_edges_is_weak() {
    let img = render(80, 80, 40.0, 40.0, 0.8, half_disc(10.0));
    assert_eq!(measure(&img, walls(10.0), UP), Err(BeadCapReject::Weak));
}

#[test]
fn an_end_off_the_image_is_unobserved() {
    let img = render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0));
    let off = [Point2f::new(130.0, 30.0), Point2f::new(150.0, 30.0)];
    assert_eq!(measure(&img, off, UP), Err(BeadCapReject::Unobserved));
    // So is every ray when the mask is the wrong size.
    let mask = Image::<u8>::zeros(10, 10);
    let mut capper = BeadCapper::new(BeadCapConfig::default()).unwrap();
    let got = capper.measure(
        &img,
        Some(&mask.as_view()),
        walls(10.0),
        UP,
        BeadPolarity::Light,
    );
    assert_eq!(got, Err(BeadCapReject::Unobserved));
}

#[test]
fn a_masked_ray_is_not_evidence() {
    let img = render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0));
    // Mask the left quarter of the cap.
    let mask = Image::<u8>::from_fn(80, 80, |x, y| u8::from(x >= 34 || y >= 34));
    let mut capper = BeadCapper::new(BeadCapConfig::default()).unwrap();
    let cap = capper
        .measure(
            &img,
            Some(&mask.as_view()),
            walls(10.0),
            UP,
            BeadPolarity::Light,
        )
        .expect("measured");
    assert!(
        cap.coverage < 0.8 && cap.coverage > 0.5,
        "coverage {}",
        cap.coverage
    );
    assert!(cap.rim_evidence[..10].iter().all(Option::is_none));
    // The masked rays carry no evidence; the rays that see the edge follow it.
    let seen = cap.rim.iter().zip(&cap.rim_evidence);
    for (p, _) in seen.filter(|(_, e)| e.is_some_and(|e| e > 0.5)) {
        let d = half_disc(10.0)(f64::from(p.x), f64::from(p.y));
        assert!(d.abs() < 0.3, "observed rim point {d:.3} px off");
    }
}

#[test]
fn degenerate_geometry_is_a_rejection() {
    let img = render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0));
    let p = Point2f::new(40.0, 30.0);
    assert_eq!(measure(&img, [p, p], UP), Err(BeadCapReject::Geometry));
    // A heading along the chord has no outward side.
    let along = Vec2f::new(1.0, 0.0);
    assert_eq!(
        measure(&img, walls(10.0), along),
        Err(BeadCapReject::Geometry)
    );
    assert_eq!(
        measure(&img, walls(10.0), Vec2f::zeros()),
        Err(BeadCapReject::Geometry)
    );
    let nan = [Point2f::new(f32::NAN, 30.0), p];
    assert_eq!(measure(&img, nan, UP), Err(BeadCapReject::Geometry));
}

#[test]
fn a_measurement_repeats_to_the_bit() {
    let img = render(80, 80, 40.0, 200.0, 0.8, square(10.0, 3.0));
    let mut capper = BeadCapper::new(BeadCapConfig::default()).unwrap();
    let a = capper.measure(&img, None, walls(10.0), UP, BeadPolarity::Light);
    let _ = capper.measure(&img, None, walls(7.0), UP, BeadPolarity::Light);
    let b = capper.measure(&img, None, walls(10.0), UP, BeadPolarity::Light);
    assert_eq!(a, b);
}

#[test]
fn configs_out_of_range_are_rejected() {
    let ok = BeadCapConfig::default();
    let bad = [
        BeadCapConfig { sigma: 0.0, ..ok },
        BeadCapConfig {
            saturation: f32::NAN,
            ..ok
        },
        BeadCapConfig { reach: 0.9, ..ok },
        BeadCapConfig {
            min_evidence: 1.0,
            ..ok
        },
        BeadCapConfig {
            min_coverage: 0.0,
            ..ok
        },
        BeadCapConfig {
            tuning: BeadCapTuning {
                rays: 2,
                ..ok.tuning
            },
            ..ok
        },
        BeadCapConfig {
            tuning: BeadCapTuning {
                step_px: 0.0,
                ..ok.tuning
            },
            ..ok
        },
        BeadCapConfig {
            tuning: BeadCapTuning {
                stiffness: -1.0,
                ..ok.tuning
            },
            ..ok
        },
        BeadCapConfig {
            tuning: BeadCapTuning {
                max_slope: 0.0,
                ..ok.tuning
            },
            ..ok
        },
    ];
    for cfg in bad {
        assert!(
            matches!(BeadCapper::new(cfg), Err(Error::InvalidConfig(_))),
            "{cfg:?} must be rejected"
        );
    }
    let mut capper = BeadCapper::new(ok).unwrap();
    assert!(
        capper
            .set_config(BeadCapConfig { sigma: -1.0, ..ok })
            .is_err()
    );
    assert_eq!(capper.config(), &ok);
}

/// A vertical bead `2r` wide, centred on `x = 40`, with no end anywhere.
fn straight(r: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, _| (x - 40.0).abs() - r
}

#[test]
fn a_bead_with_no_end_within_reach_is_open() {
    // The walls alone give the rim strong mean evidence; only the front tells.
    for r in [10.0f32, 30.0] {
        let img = render(120, 120, 40.0, 180.0, 1.0, straight(f64::from(r)));
        let c = |x: f32| Point2f::new(x, 70.0);
        let got = measure(&img, [c(40.0 - r), c(40.0 + r)], UP);
        assert_eq!(got, Err(BeadCapReject::Open), "r {r}");
    }
    // An end just past the search is open too.
    let img = render(80, 80, 40.0, 180.0, 1.0, square(10.0, 21.0));
    assert_eq!(measure(&img, walls(10.0), UP), Err(BeadCapReject::Open));
}

#[test]
fn a_bead_running_off_the_image_is_not_measured() {
    // The bead runs up off the top edge, its walls' last points 16, 20 and 30 px below.
    for gap in [16.0f32, 20.0, 30.0] {
        let img = render(80, 80, 40.0, 180.0, 1.0, straight(10.0));
        let w = [Point2f::new(30.0, gap), Point2f::new(50.0, gap)];
        let got = measure(&img, w, UP);
        assert!(
            matches!(got, Err(BeadCapReject::Unobserved | BeadCapReject::Open)),
            "{gap} px from the edge: {got:?}"
        );
    }
}

#[test]
fn the_rim_joins_the_walls_exactly() {
    let img = render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0));
    let w = walls(10.0);
    let cap = measure(&img, w, UP).expect("measured");
    assert_eq!(cap.rim[0], w[0]);
    assert_eq!(*cap.rim.last().unwrap(), w[1]);
    assert!((cap.extent - 10.0).abs() < 0.3, "{}", cap.extent);
}

#[test]
fn a_flat_stretch_is_background_not_evidence() {
    // Every response on a flat image is rounding, inside the dead zone: each sample is
    // valid background, and the rim has no evidence.
    let img = Image::from_fn(80, 80, |_, _| 40u8);
    let mut capper = BeadCapper::new(BeadCapConfig::default()).unwrap();
    let got = capper.measure(&img, None, walls(10.0), UP, BeadPolarity::Light);
    assert_eq!(got, Err(BeadCapReject::Weak));
    assert!(capper.core.valid.iter().all(|&v| v));
}
