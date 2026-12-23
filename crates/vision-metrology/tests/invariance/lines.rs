//! Laser stripes and line segments.

use vision_metrology::laser::*;
use vision_metrology::lsd::{LineSegment2f, LsdConfig, LsdDetector};
use vision_metrology::{Image, Pixel, Point2f};

use crate::relations::*;
use crate::scenes::{PART, STRIPE, STRIPE_ROWS};

const KERNEL: Claim = No("its kernel is a number of pixels, whatever the scene's size");

/// The bounds of the scan lines that cross the stripe, and the axis they run along.
fn scan(f: &Frame, access: ColAccess) -> (std::ops::Range<usize>, ScanAxis) {
    let ends = [STRIPE_ROWS.0, STRIPE_ROWS.1].map(|y| f.at(0.0, y as f32));
    let turned = f.turn != Turn::None;
    let ends = ends.map(|p| if turned { p.x } else { p.y } as usize);
    let axis = if turned {
        ScanAxis::Cols { access }
    } else {
        ScanAxis::Rows
    };
    (ends[0].min(ends[1])..ends[0].max(ends[1]) + 1, axis)
}

fn config(f: &Frame, axis: ScanAxis) -> LaserExtractConfig {
    let d = LaserExtractConfig::default();
    // The penalty is in intensity units, as documented.
    let tuning = LaserExtractTuning {
        prior_weight: f.contrast(d.tuning.prior_weight),
        ..d.tuning
    };
    LaserExtractConfig { axis, tuning, ..d }
}

fn line(out: Result<LaserLine, vision_metrology::Error>) -> Reading {
    out.map_or_else(Reading::refused, |l| {
        let widths = l.samples.iter().filter(|s| s.valid).map(|s| s.width);
        Reading::of(
            l.points
                .iter()
                .zip(widths)
                .map(|(&p, w)| Feature::at(p).with(Unit::Length, w)),
        )
    })
}

fn stripe(i: &Raster, f: &Frame) -> Reading {
    let (range, axis) = scan(f, ColAccess::Gather);
    line(on_any_depth!(i, |v| LaserExtractor::new().extract_line(
        v,
        range,
        &config(f, axis),
        None
    )))
}

fn stripe_transposed(i: &Raster, f: &Frame) -> Reading {
    let (range, axis) = scan(f, ColAccess::Transposed);
    fn transposed<P: Pixel>(v: &vision_metrology::ImageView<'_, P>) -> Image<P> {
        Image::from_fn(v.height(), v.width(), |x, y| *v.get(y, x).expect("inside"))
    }
    line(on_any_depth!(i, |v| {
        let other = transposed(&v);
        LaserExtractor::new().extract_line(
            v,
            range,
            &config(f, axis),
            Some(&vision_metrology::AsImageView::as_view(&other)),
        )
    }))
}

/// Both ends of every segment, each with the length: which end comes first is the frame's.
fn segments(i: &Raster, levels: u32) -> Reading {
    let cfg = LsdConfig {
        downscale_levels: levels,
        ..Default::default()
    };
    let found = on_any_depth!(i, |v| LsdDetector::new()
        .detect(v, &cfg)
        .expect("a valid config"));
    Reading::of(
        found.iter().flat_map(|s| {
            [s.p1, s.p2].map(|p: Point2f| Feature::at(p).with(Unit::Length, s.length))
        }),
    )
}

/// A stripe's centre is a pixel plus a fraction, like a 1-D edge: a shift rounds it once, and
/// an offset leaves 13 rounding steps of the values over the edges' slope, 8 steps at 80 px.
/// A segment's ends come from a centroid, a direction and a length: a few roundings.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                                 scene    reach run                         shift    scale   turn     gain   offset   depth  stride tiny   poison
    OnImage("laser::LaserExtractor::extract_line",    &STRIPE, 12, stripe,                       [Ulps(1), KERNEL, Ulps(1), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("laser::LaserExtractor (transposed)",     &STRIPE, 12, stripe_transposed,            [Ulps(1), KERNEL, Ulps(1), Exact, Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("lsd::LsdDetector::detect",               &PART,   4,  |i, _| segments(i, 1),        [BLOCK,   KERNEL, SEEDS,   Exact, Exact,   Exact, Exact, Exact, Exact]),
    OnImage("lsd::LsdDetector (full size)",           &PART,   4,  |i, _| segments(i, 0),        [RANGE,   KERNEL, SEEDS,   Exact, Exact,   Exact, Exact, Exact, CUT]),
];
const BLOCK: Claim =
    No("it detects on the image reduced twice, so only even shifts hold: see below");
const RANGE: Claim =
    No("its gradient floor follows the intensity range, sampled in a large image: see below");
const CUT: Claim = No("a bad pixel on an edge cuts its segment in two: see below");
const SEEDS: Claim = No("regions grow from seeds taken in scan order");

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// Segments move with the image: by an even number of pixels when it is reduced twice.
/// The angle, the ends and the normal of a segment say the same, and the angle is in
/// (-π/2, π/2], whichever way the edge runs and whichever side is bright.
#[test]
fn a_segment_points_where_its_angle_says() {
    use std::f32::consts::{FRAC_PI_2, PI};
    for degrees in (0..180).step_by(15) {
        let a = (degrees as f32).to_radians();
        let (s, c) = a.sin_cos();
        for (inside, outside) in [(200.0, 40.0), (40.0, 200.0)] {
            let bar = Image::from_fn(120, 120, |x, y| {
                let (x, y) = (x as f32 - 60.0, y as f32 - 60.0);
                let across = ((y * c - x * s).abs() - 10.0).max((x * c + y * s).abs() - 45.0);
                outside + (inside - outside) * (0.5 - across).clamp(0.0, 1.0)
            });
            for levels in [0, 1] {
                let cfg = LsdConfig {
                    downscale_levels: levels,
                    ..Default::default()
                };
                let found = LsdDetector::new()
                    .detect(&bar, &cfg)
                    .expect("a valid config");
                // The two long sides, both along the bar.
                let long: Vec<_> = found.iter().filter(|l| l.length > 60.0).collect();
                let case = format!("{degrees} degrees, {inside} on {outside}, level {levels}");
                assert_eq!(long.len(), 2, "{case}: {found:?}");
                for l in long {
                    let off = (l.angle - a + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
                    // Half a pixel over a side of 90 px.
                    assert!(off.abs() < 0.006, "{case}: {l:?}");
                }
                for l in &found {
                    assert!(
                        l.angle > -FRAC_PI_2 && l.angle <= FRAC_PI_2,
                        "{case}: {l:?}"
                    );
                    let (s, c) = l.angle.sin_cos();
                    let ends = l.p2 - l.p1;
                    let tol = 8.0 * ulp(120.0) as f32;
                    assert!(
                        (ends.x - l.length * c).hypot(ends.y - l.length * s) < tol,
                        "{case}: {l:?}"
                    );
                    assert!(
                        (l.normal.x + s).hypot(l.normal.y - c) < 1e-6,
                        "{case}: {l:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn segments_move_with_the_image() {
    for (levels, dx) in [(1, 8.0), (0, 37.0)] {
        let at = |dx: f64| {
            let f = Frame {
                shift: [dx, 0.0],
                ..STILL
            };
            segments(
                &Raster::new(&PART.render(&f, PART.w + 37, PART.h), Depth::F32, 0),
                levels,
            )
            .features
        };
        let (still, moved) = (at(0.0), at(dx));
        assert!(
            !still.is_empty() && still.len() == moved.len(),
            "{} and {}",
            still.len(),
            moved.len()
        );
        for (a, b) in still.iter().zip(&moved) {
            assert!(
                (a.points[0][0] + dx - b.points[0][0]).abs() < 4.0 * ulp(140.0),
                "{a:?} became {b:?}"
            );
        }
    }
}

/// A bad pixel far from the edges changes nothing. On an edge it cuts the segment, and the
/// pieces lie on the segment that was there.
#[test]
fn segments_with_a_bad_pixel() {
    let clean = PART.render(&STILL, PART.w, PART.h);
    for levels in [0, 1] {
        let cfg = LsdConfig {
            downscale_levels: levels,
            ..Default::default()
        };
        let detect = |image: &Image<f32>| {
            LsdDetector::new()
                .detect(image, &cfg)
                .expect("a valid config")
        };
        let want = detect(&clean);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
            let with_bad = |(x, y): (usize, usize)| {
                let mut image = clean.clone();
                image.data_mut()[y * PART.w + x] = bad;
                detect(&image)
            };
            assert_eq!(
                format!("{:?}", with_bad((5, 5))),
                format!("{want:?}"),
                "{bad} at (5, 5), reduced {levels} times"
            );
            for piece in with_bad(PART.on) {
                assert!(
                    want.iter().any(|s| [piece.p1, piece.p2]
                        .iter()
                        .all(|&p| distance_to(p, s) < 0.5)),
                    "{bad} on an edge, reduced {levels} times: {piece:?} is on no segment"
                );
            }
        }
    }
}

fn distance_to(p: Point2f, s: &LineSegment2f) -> f32 {
    let along = s.p2 - s.p1;
    let t = ((p - s.p1).dot(&along) / along.norm_squared()).clamp(0.0, 1.0);
    (p - s.p1 - along * t).norm()
}

fn stripe_with(cfg: LaserExtractConfig) -> Reading {
    line(LaserExtractor::new().extract_line(
        STRIPE.render(&STILL, STRIPE.w, STRIPE.h),
        24..56,
        &cfg,
        None,
    ))
}
fn tuned(tuning: LaserExtractTuning) -> Reading {
    stripe_with(LaserExtractConfig {
        tuning,
        ..Default::default()
    })
}
fn segments_with(cfg: LsdConfig) -> Reading {
    LsdDetector::new()
        .detect(PART.render(&STILL, PART.w, PART.h), &cfg)
        .map_or_else(Reading::refused, |found| {
            Reading::of(found.iter().map(|s| Feature::at(s.p1).and(s.p2)))
        })
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                              run                                                                        NaN    +inf   −1
    Setting("LaserExtractConfig::min_score",      |v| stripe_with(LaserExtractConfig { min_score: v, ..Default::default() }), [GATE, Exact, FLOOR]),
    Setting("LaserExtractConfig::min_width",      |v| stripe_with(LaserExtractConfig { min_width: v, ..Default::default() }), [GATE, Exact, FLOOR]),
    Setting("LaserExtractConfig::max_width",      |v| stripe_with(LaserExtractConfig { max_width: v, ..Default::default() }), [GATE, FLOOR, Exact]),
    Setting("LaserExtractTuning::max_jump_px",    |v| tuned(LaserExtractTuning { max_jump_px: v, ..Default::default() }),     [GATE, FLOOR, ALONE]),
    Setting("LaserExtractTuning::prior_weight",   |v| tuned(LaserExtractTuning { prior_weight: v, ..Default::default() }),    [Exact, Exact, UNSAID]),
    Setting("LsdConfig::ang_th",                  |v| segments_with(LsdConfig { ang_th: v, ..Default::default() }),           [Exact, CLAMPED, CLAMPED]),
    Setting("LsdConfig::log_eps",                 |v| segments_with(LsdConfig { log_eps: v, ..Default::default() }),          [Exact, FLOOR, FLOOR]),
    Setting("LsdConfig::density_th",              |v| segments_with(LsdConfig { density_th: v, ..Default::default() }),       [Exact, Exact, FLOOR]),
    Setting("LsdConfig::min_length",              |v| segments_with(LsdConfig { min_length: v, ..Default::default() }),       [Exact, Exact, FLOOR]),
];
const FLOOR: Claim = No("a gate that everything passes");
const GATE: Claim = Defect("a NaN gate lets everything pass");
const ALONE: Claim = No("every step is a jump, so each scan line stands alone");
const UNSAID: Claim = Defect("an answer that the documentation does not mention");
const CLAMPED: Claim = No("clamped to 0.1 to 89 degrees, as documented");

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

#[test]
#[ignore = "defect: a NaN gate lets everything pass, without an error"]
fn a_nan_gate() {
    setting_defects(SETTINGS);
}
