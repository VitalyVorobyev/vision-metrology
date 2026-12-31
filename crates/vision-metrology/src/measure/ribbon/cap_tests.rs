//! The end rim on small rendered ends with exact geometry.

use crate::Contrast;
use vm_primitives::{Error, Image, Point2f, Vec2f};

use super::{RibbonCap, RibbonCapReject, RibbonCapper};
use crate::measure::ribbon::{RibbonCapConfig, RibbonPolarity};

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

/// A vertical ribbon `2r` wide, centred on `x = 40`, running down from the chord `y = 30`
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

/// The same ribbon closed by a square end `depth` px past the chord.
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

type Measured = Result<RibbonCap, RibbonCapReject>;

fn capper() -> RibbonCapper {
    RibbonCapper::new(RibbonCapConfig::default()).expect("the default config")
}

fn measure(img: &Image<u8>, w: [Point2f; 2], heading: Vec2f) -> Measured {
    capper().measure(img, None, w, heading, RibbonPolarity::Light)
}

/// The light ribbon closed by a half disc.
fn round_end() -> Image<u8> {
    render(80, 80, 40.0, 200.0, 0.8, half_disc(10.0))
}

/// The largest `|sdf|` over the rim.
fn worst(cap: &RibbonCap, sdf: impl Fn(f64, f64) -> f64) -> f64 {
    cap.rim
        .iter()
        .map(|p| sdf(f64::from(p.x), f64::from(p.y)).abs())
        .fold(0.0, f64::max)
}

/// A light and a dark ribbon, the walls listed either way round and a heading of any length. The
/// rim runs from the first wall's point to the second's.
#[test]
fn a_half_disc_end_is_followed() {
    let [l, r] = walls(10.0);
    let light = round_end();
    let dark = render(80, 80, 200.0, 40.0, 0.8, half_disc(10.0));
    let (is_light, is_dark) = (RibbonPolarity::Light, RibbonPolarity::Dark);
    for (img, polarity, w, heading) in [
        (&light, is_light, [l, r], UP),
        (&light, is_light, [r, l], Vec2f::new(0.3, -2.0)),
        (&dark, is_dark, [l, r], UP),
    ] {
        let cap = capper()
            .measure(img, None, w, heading, polarity)
            .expect("measured");
        let err = worst(&cap, half_disc(10.0));
        assert!(
            err < 0.3,
            "rim within 0.3 px of the half disc, worst {err:.3} px"
        );
        assert_eq!((cap.rim.len(), cap.rim[0], cap.rim[60]), (61, w[0], w[1]));
        assert!(cap.rim_evidence.iter().all(|e| e.is_some_and(|e| e > 0.5)));
        assert_eq!(cap.coverage, 1.0);
        assert!(cap.evidence > 0.7, "evidence {}", cap.evidence);
        assert!((cap.extent - 10.0).abs() < 0.3, "extent {}", cap.extent);
        assert_eq!((cap.center, cap.outward), (Point2f::new(40.0, 30.0), UP));
        assert_eq!(cap.half_chord, 10.0);
    }
    // Read with the other polarity, the edges count against: the end is not measured.
    let got = capper().measure(&dark, None, [l, r], UP, is_light);
    assert_eq!(got, Err(RibbonCapReject::Weak));
}

#[test]
fn a_square_end_is_followed() {
    for depth in [2.0, 6.0] {
        let img = render(80, 80, 40.0, 200.0, 0.8, square(10.0, depth));
        let cap = measure(&img, walls(10.0), UP).expect("measured");
        let err = worst(&cap, square(10.0, depth));
        assert!(
            err < 1.0,
            "rim within 1 px of the square end, worst {err:.3} px"
        );
        // The blurred corners read a little proud of the square.
        let extent = f64::from(cap.extent);
        assert!((extent - depth).abs() < 0.6, "extent {extent} of {depth}");
    }
}

/// Every response on a flat image is rounding: each sample is valid background, and the rim has
/// no evidence.
#[test]
fn a_flat_stretch_is_background_not_evidence() {
    let img = Image::from_fn(80, 80, |_, _| 40u8);
    let mut capper = capper();
    let got = capper.measure(&img, None, walls(10.0), UP, RibbonPolarity::Light);
    assert_eq!(got, Err(RibbonCapReject::Weak));
    assert!(capper.core.valid.iter().all(|&v| v));
}

/// Walls off the image, and a mask of another size, leave every ray without a sample.
#[test]
fn an_end_out_of_sight_is_unobserved() {
    let img = round_end();
    let off = [Point2f::new(130.0, 30.0), Point2f::new(150.0, 30.0)];
    assert_eq!(measure(&img, off, UP), Err(RibbonCapReject::Unobserved));
    let mask = Image::<u8>::zeros(10, 10);
    let mask = Some(mask.as_view());
    let got = capper().measure(&img, mask, walls(10.0), UP, RibbonPolarity::Light);
    assert_eq!(got, Err(RibbonCapReject::Unobserved));
}

#[test]
fn a_masked_ray_is_not_evidence() {
    let img = round_end();
    // Mask the left quarter of the cap.
    let mask = Image::<u8>::from_fn(80, 80, |x, y| u8::from(x >= 34 || y >= 34));
    let cap = capper()
        .measure(
            &img,
            Some(mask.as_view()),
            walls(10.0),
            UP,
            RibbonPolarity::Light,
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
    let img = round_end();
    let p = Point2f::new(40.0, 30.0);
    assert_eq!(measure(&img, [p, p], UP), Err(RibbonCapReject::Geometry));
    // A heading along the chord has no outward side.
    let along = Vec2f::new(1.0, 0.0);
    assert_eq!(
        measure(&img, walls(10.0), along),
        Err(RibbonCapReject::Geometry)
    );
    assert_eq!(
        measure(&img, walls(10.0), Vec2f::zeros()),
        Err(RibbonCapReject::Geometry)
    );
    let nan = [Point2f::new(f32::NAN, 30.0), p];
    assert_eq!(measure(&img, nan, UP), Err(RibbonCapReject::Geometry));
}

#[test]
fn configs_out_of_range_are_rejected() {
    let ok = RibbonCapConfig::default();
    let bad: [fn(&mut RibbonCapConfig); 9] = [
        |c| c.sigma = 0.0,
        |c| c.saturation = Contrast::Raw(f32::NAN),
        |c| c.reach = 0.9,
        |c| c.min_evidence = 1.0,
        |c| c.min_coverage = 0.0,
        |c| c.tuning.rays = 2,
        |c| c.tuning.step_px = 0.0,
        |c| c.tuning.stiffness = -1.0,
        |c| c.tuning.max_slope = 0.0,
    ];
    let mut capper = capper();
    for change in bad {
        let mut cfg = ok;
        change(&mut cfg);
        let made = RibbonCapper::new(cfg).map(|_| ());
        assert!(matches!(made, Err(Error::InvalidConfig(_))), "{cfg:?}");
        assert!(capper.set_config(cfg).is_err());
        assert_eq!(capper.config(), &ok);
    }
}

/// A vertical ribbon `2r` wide, centred on `x = 40`, with no end anywhere.
fn straight(r: f64) -> impl Fn(f64, f64) -> f64 {
    move |x, _| (x - 40.0).abs() - r
}

#[test]
fn a_ribbon_with_no_end_within_reach_is_open() {
    // The walls alone give the rim strong mean evidence; only the front tells.
    for r in [10.0f32, 30.0] {
        let img = render(120, 120, 40.0, 180.0, 1.0, straight(f64::from(r)));
        let c = |x: f32| Point2f::new(x, 70.0);
        let got = measure(&img, [c(40.0 - r), c(40.0 + r)], UP);
        assert_eq!(got, Err(RibbonCapReject::Open), "r {r}");
    }
    // An end just past the search is open too.
    let img = render(80, 80, 40.0, 180.0, 1.0, square(10.0, 21.0));
    assert_eq!(measure(&img, walls(10.0), UP), Err(RibbonCapReject::Open));
}

#[test]
fn a_ribbon_running_off_the_image_is_not_measured() {
    // Its walls' last points are 16, 20 and 30 px below the top edge.
    for gap in [16.0f32, 20.0, 30.0] {
        let img = render(80, 80, 40.0, 180.0, 1.0, straight(10.0));
        let w = [Point2f::new(30.0, gap), Point2f::new(50.0, gap)];
        let got = measure(&img, w, UP);
        assert!(
            matches!(
                got,
                Err(RibbonCapReject::Unobserved | RibbonCapReject::Open)
            ),
            "{gap} px from the edge: {got:?}"
        );
    }
}
