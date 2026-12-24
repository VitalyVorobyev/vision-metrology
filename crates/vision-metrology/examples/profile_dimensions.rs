//! From the images of a laser scan to a gap, a step and a volume in millimetres, with a verdict.
//!
//! The part is drawn: two sheets with a gap between them, one 0.3 mm higher than the other, and a
//! weld spot on the lower one. Its true sizes are known, so the example checks its own numbers.
//!
//! Run with `cargo run --release -p vision-metrology --example profile_dimensions`.

use vision_metrology::fit::{Fit, FitConfig};
use vision_metrology::laser::LaserExtractor;
use vision_metrology::metric::{LaserProfileConfig, laser_line_to_profile};
use vision_metrology::profile::{
    FaceEnd, HeightGrid, HeightMap, PieceConfig, Profile, ProfileFrame, Sheet, SheetEdge, seam,
};
use vision_metrology::relate::{Measured, Tolerance, Verdict};
use vision_metrology::{Image, Line2f, Point2f, Vec2f, Vec3f};

#[path = "common/scanner.rs"]
#[allow(dead_code)]
mod scanner;

/// True sizes of the part, mm.
const GAP: f64 = 1.0;
const FLUSH: f64 = 0.3;
const SPOT_RADIUS: f64 = 2.0;
const SPOT_HEIGHT: f64 = 0.8;
/// Place of the spot on the lower sheet.
const SPOT: (f64, f64) = (-8.5, 5.0);
/// Feed between two images, mm, and their number.
const FEED: f64 = 0.2;
const IMAGES: usize = 50;

/// Height of the part over the table, or `None` in the gap.
fn part(x: f64, y: f64) -> Option<f64> {
    let d = (x - SPOT.0).hypot(y - SPOT.1) / SPOT_RADIUS;
    let spot = SPOT_HEIGHT * (1.0 - d * d).max(0.0);
    match x {
        _ if x < -0.5 * GAP => Some(spot),
        _ if x > 0.5 * GAP => Some(FLUSH),
        _ => None,
    }
}

/// The standard deviation with what it does not hold added to it.
fn with_allowance(m: Measured, allowance: f64) -> Measured {
    Measured {
        sigma: m.sigma.map(|s| s.hypot(allowance)),
        ..m
    }
}

/// Gap and flush of the two sheets on one profile. An error says what was not found.
fn measure_seam(p: &Profile) -> Result<(Measured, Measured), Box<dyn std::error::Error>> {
    let cfg = PieceConfig::default();
    // The ranges end 0.5 mm before the edges, and the lower one leaves out the spot.
    let lower = p.line(-6.0..-1.0, &cfg)?.fit?;
    let upper = p.line(1.0..13.0, &cfg)?.fit?;
    let edge = |face: &Fit<Line2f>, end| -> Result<SheetEdge, Box<dyn std::error::Error>> {
        let point = p.end_of_face(face, end, 0.1)?;
        Ok(SheetEdge::Point(point.ok_or("a face without an end")?))
    };
    let datum = Sheet {
        edge: edge(&lower, FaceEnd::Right)?,
        face: lower,
    };
    let other = Sheet {
        edge: edge(&upper, FaceEnd::Left)?,
        face: upper,
    };
    let s = seam(&datum, &other, 0.05)?;
    let gap = s.gap.map_err(|why| why.as_str())?;
    let flush = s.flush.height.map_err(|why| why.as_str())?;
    Ok((gap, flush))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let head = scanner::Scanner {
        shadows: true,
        ..scanner::Scanner::default()
    };
    // The calibration: camera, light sheet, and the pose of the table. The points come out with z
    // up and x along the profile.
    let (camera, sheet, pose) = (head.camera(), head.plane(), head.pose());
    let mut extractor = LaserExtractor::new();

    let mut map = HeightMap::new(HeightGrid {
        origin: Point2f::new(-14.0, 0.0),
        step: Vec2f::new(0.1, FEED as f32),
        width: 281,
        height: IMAGES,
    })?;
    let mut seams = Vec::new();
    for k in 0..IMAGES {
        let y = FEED * k as f64;
        let image = head.render(&|x, dy| part(x, y + dy), k as u64 + 1);
        let line = extractor.extract_line(image.as_view(), 0..head.w, &head.extraction(), None)?;
        let points = laser_line_to_profile(
            &camera,
            &sheet,
            &line,
            Some(&pose),
            &LaserProfileConfig::default(),
        )?;
        map.add_at(points.points(), Vec3f::new(0.0, FEED as f32, 0.0), k as f64);
        seams.push(measure_seam(&Profile::from_laser(
            &points,
            &ProfileFrame::xz(),
        ))?);
    }

    // What the standard deviation does not hold: 0.04 px in height and 0.02 mm along the profile,
    // and the calibration, which is exact here.
    let height_allowance = 0.04 * head.height_per_px();
    let worst = |of: &dyn Fn(&(Measured, Measured)) -> Measured, truth: f64| {
        let off = |m: &Measured| (m.value - truth).abs();
        seams
            .iter()
            .map(of)
            .max_by(|a, b| off(a).total_cmp(&off(b)))
            .expect("profiles")
    };
    let gap = with_allowance(worst(&|s| s.0, GAP), 0.02);
    let flush = with_allowance(worst(&|s| s.1, FLUSH), height_allowance);

    // The spot, over the plane of the sheet around it.
    let from_spot = |c, r| {
        let p = map.center(c, r);
        (f64::from(p.x) - SPOT.0).hypot(f64::from(p.y) - SPOT.1)
    };
    let region = |inside: &dyn Fn(f64) -> bool| {
        let grid = map.grid();
        let on_sheet = |c| map.center(c, 0).x < -1.0;
        Image::from_fn(grid.width, grid.height, |c, r| {
            u8::from(on_sheet(c) && inside(from_spot(c, r)))
        })
    };
    let around = region(&|d| d > SPOT_RADIUS + 0.4);
    let spot = region(&|d| d < SPOT_RADIUS + 0.3);
    let plate = map.plane(Some(around.as_view()), &FitConfig::default())?;
    let volume = map.volume(&plate, Some(spot.as_view()))?;
    // A height error common to all cells counts over the whole area.
    let net = with_allowance(volume.net, height_allowance * volume.area);

    let truth = std::f64::consts::FRAC_PI_2 * SPOT_RADIUS * SPOT_RADIUS * SPOT_HEIGHT;
    println!("worst of {IMAGES} profiles, and the map:");
    for (name, unit, m, nominal, off) in [
        ("gap", "mm", gap, GAP, 0.15),
        ("flush", "mm", flush, FLUSH, 0.1),
        ("spot", "mm3", net, truth, 0.4),
    ] {
        let limits = Tolerance {
            lower: Some(nominal - off),
            upper: Some(nominal + off),
        };
        let verdict = limits.check(m, 2.0)?;
        let sigma = m.sigma.expect("enough points");
        println!(
            "{name:6} {:.3} ± {sigma:.3} {unit}  ({nominal:.3} ± {off})  {}",
            m.value,
            verdict.as_str()
        );
        assert_eq!(verdict, Verdict::Pass, "{name}");
        assert!((m.value - nominal).abs() < 4.0 * sigma, "{name}");
    }
    println!(
        "{:.2} mm2 of the spot without a height; the sheet is flat to {:.3} mm",
        volume.missing_area,
        map.flatness(&plate, Some(around.as_view()), 0.999)?.zone
    );
    Ok(())
}
