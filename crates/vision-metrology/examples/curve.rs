//! Example: the geometry of a measured contour, in millimetres.
//!
//! A stadium-shaped slot, 80 mm × 40 mm with 20 mm end radii, lies on a plane that a
//! calibrated camera sees at a tilt and through lens distortion. Its outline arrives the
//! way an edge tracer delivers one: a closed run of pixel points, unevenly spaced. The
//! example:
//! 1. maps the pixel curve onto the plane with `Curve::to_plane`;
//! 2. resamples it at 0.5 mm and takes tangent frames over a 2 mm window;
//! 3. reads the perimeter, the enclosed area and the curvature of the ends and the sides;
//! 4. asks for the nearest point of the outline to three tool positions;
//! 5. offsets the outline 5 mm inwards and 3 mm outwards in the plane, and shows that an
//!    offset past its half-width collapses and that an offset taken in pixels is not a
//!    metric one.
//!
//! It checks every number against the slot's closed form and prints them. It also shows
//! why the frames are taken in the plane: the same quantities taken from the pixel curve
//! are not the slot's.
//!
//! ```text
//! cargo run --release -p vision-metrology --example curve
//! ```

use std::f64::consts::{PI, TAU};

use anyhow::{Context, Result, ensure};
use nalgebra::{Translation3, UnitQuaternion};
use vision_metrology::curve::{Curve, OffsetConfig, OffsetDefectKind, Side};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, PinholeIntrinsics, Plane3, Pose3, pixel_to_plane, plane_to_pixel,
};
use vision_metrology::{Point2f, Vec2f};

/// Half the distance between the end centres, and the end radius, in mm.
const HALF: f64 = 20.0;
const RADIUS: f64 = 20.0;

/// The slot's outline on the plane, in mm, counter-clockwise with `y` up, from the start
/// of the lower side. The spacing varies between 0.2 and 0.6 mm along it.
fn slot_outline() -> Vec<Point2f> {
    let perimeter = 4.0 * HALF + TAU * RADIUS;
    let mut points = Vec::new();
    let mut s = 0.0;
    while s < perimeter {
        let (x, y) = if s < 2.0 * HALF {
            (-HALF + s, -RADIUS)
        } else if s < 2.0 * HALF + PI * RADIUS {
            let a = (s - 2.0 * HALF) / RADIUS - PI / 2.0;
            (HALF + RADIUS * a.cos(), RADIUS * a.sin())
        } else if s < 4.0 * HALF + PI * RADIUS {
            (HALF - (s - 2.0 * HALF - PI * RADIUS), RADIUS)
        } else {
            let a = (s - 4.0 * HALF - PI * RADIUS) / RADIUS + PI / 2.0;
            (-HALF + RADIUS * a.cos(), RADIUS * a.sin())
        };
        points.push(Point2f::new(x as f32, y as f32));
        s += 0.4 + 0.2 * (0.9 * s).sin();
    }
    points
}

fn main() -> Result<()> {
    let camera = CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 2400.0,
            fy: 2410.0,
            cx: 640.0,
            cy: 512.0,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.15,
            k2: 0.08,
            k3: 0.0,
            p1: 0.001,
            p2: -0.0005,
        },
    };
    // The plane 450 mm ahead of the camera, tilted about 30°.
    let pose = Pose3::from_parts(
        Translation3::new(4.0, -6.0, 450.0),
        UnitQuaternion::from_euler_angles(0.45, 0.25, 0.3),
    );

    // The outline as the camera sees it: a closed pixel curve.
    let pixels = slot_outline()
        .into_iter()
        .map(|p| plane_to_pixel(&camera, &pose, p).context("outline point behind the camera"))
        .collect::<Result<Vec<_>>>()?;
    let image = Curve::closed(pixels)?;

    // 1–2. Onto the plane, then uniform spacing and frames, all in millimetres.
    let slot = image
        .to_plane(&camera, &pose, &Plane3::xy())?
        .resample(0.5)?;
    let frames = slot.frames(2.0)?;

    // 3. Perimeter, area, curvature.
    let perimeter = f64::from(slot.length());
    let area = f64::from(slot.signed_area().context("the slot is closed")?);
    let want = (
        4.0 * HALF + TAU * RADIUS,
        4.0 * HALF * RADIUS + PI * RADIUS * RADIUS,
    );
    println!(
        "vertices            {} px-curve, {} resampled",
        image.points().len(),
        slot.points().len()
    );
    println!(
        "perimeter           {perimeter:9.3} mm   (closed form {:.3})",
        want.0
    );
    println!(
        "area                {area:9.2} mm²  (closed form {:.2})",
        want.1
    );
    ensure!((perimeter - want.0).abs() < 0.05, "perimeter {perimeter}");
    ensure!((area - want.1).abs() < 1.0, "area {area}");

    // Vertices well inside an end arc or a straight side, by their plane position.
    let (mut arc, mut side) = (Vec::new(), Vec::new());
    for (p, &k) in slot.points().iter().zip(&frames.curvature) {
        if f64::from(p.x).abs() > HALF + 4.0 {
            arc.push(k);
        } else if f64::from(p.x).abs() < HALF - 4.0 {
            side.push(k);
        }
    }
    let span = |v: &[f32]| {
        v.iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &k| (lo.min(k), hi.max(k)))
    };
    let (arc, side) = (span(&arc), span(&side));
    println!(
        "curvature, ends     {:.5} … {:.5} 1/mm  (1/R = {:.5})",
        arc.0,
        arc.1,
        1.0 / RADIUS
    );
    println!("curvature, sides    {:.5} … {:.5} 1/mm", side.0, side.1);
    ensure!(
        (arc.0 - 0.05).abs() < 1e-3 && (arc.1 - 0.05).abs() < 1e-3,
        "end curvature {arc:?}"
    );
    ensure!(
        side.0.abs() < 1e-3 && side.1.abs() < 1e-3,
        "side curvature {side:?}"
    );

    // The pixel curve's own frames are not the slot's: its end curvature is in 1/px and
    // differs from one end to the other, where the plane's is one number.
    let pixel_frames = image.resample(2.0)?.frames(8.0)?;
    let pixel_range = span(&pixel_frames.curvature);
    println!(
        "curvature, pixels   {:.5} … {:.5} 1/px  (not a property of the part)",
        pixel_range.0, pixel_range.1
    );

    // 4. Nearest points, for three tool positions on the plane.
    println!("\n   tool (mm)        s (mm)  distance  side      normal          ambiguous");
    let cases = [
        // Inside, 5 mm above the lower side.
        (Point2f::new(3.0, -15.0), 5.0, Side::Positive, false),
        // Outside the right end, on its axis.
        (Point2f::new(46.0, 0.0), 6.0, Side::Negative, false),
        // On the centreline: the two sides are equally near.
        (Point2f::new(0.0, 0.0), 20.0, Side::Positive, true),
    ];
    for (tool, distance, which, ambiguous) in cases {
        let hit = slot.nearest(tool, 0.05)?;
        let n: Vec2f = slot.at(hit.s).context("s is on the curve")?.normal;
        println!(
            "  ({:5.1}, {:5.1})   {:8.3}  {:8.3}  {:<8}  ({:+.3}, {:+.3})  {}",
            tool.x,
            tool.y,
            hit.s,
            hit.distance,
            format!("{:?}", hit.side),
            n.x,
            n.y,
            hit.ambiguous
        );
        ensure!(
            (f64::from(hit.distance) - distance).abs() < 0.02,
            "distance {}",
            hit.distance
        );
        ensure!(hit.side == which, "side {:?}", hit.side);
        ensure!(hit.ambiguous == ambiguous, "ambiguity at {tool:?}");
        // The offset from the curve to the tool is the signed distance along the normal.
        let back = hit.point + n * hit.signed_distance();
        ensure!(
            (back - tool).norm() < 0.05,
            "normal offset misses the tool by {}",
            (back - tool).norm()
        );
    }
    // 5. Offsets, in millimetres on the plane: a tool path 5 mm inside the outline and one
    //    3 mm outside, both at a constant metric distance. An offset past the slot's
    //    half-width has no valid point, and says so.
    println!();
    let cfg = OffsetConfig::default();
    for (d, radius) in [(5.0f32, RADIUS - 5.0), (-3.0, RADIUS + 3.0)] {
        let path = slot.offset(d, &cfg)?;
        ensure!(path.is_valid(), "the {d} mm offset is valid");
        let length = f64::from(Curve::closed(path.points.clone())?.length());
        let want = 4.0 * HALF + TAU * radius;
        let (lo, hi) = distance_range(&slot, &path.points)?;
        println!(
            "offset {d:+.0} mm        {length:9.3} mm long (closed form {want:.3}), {lo:.4} … {hi:.4} mm from the outline"
        );
        ensure!((length - want).abs() < 0.05, "offset length {length}");
        ensure!(
            (lo - f64::from(d.abs())).abs() < 0.01 && (hi - f64::from(d.abs())).abs() < 0.01,
            "offset distance {lo} … {hi}"
        );
    }
    let gone = slot.offset(25.0, &cfg)?;
    let kinds: Vec<OffsetDefectKind> = gone.defects.iter().map(|d| d.kind).collect();
    println!("offset +25 mm        {kinds:?}: past the 20 mm half-width");
    ensure!(kinds == [OffsetDefectKind::Collapse], "defects {kinds:?}");

    // The same 5 mm taken in pixels at the mean scale and mapped afterwards is not 5 mm
    // anywhere in particular: the scale varies across a tilted plane.
    let px_per_mm = image.length() / slot.length();
    let pixel_path = image.resample(2.0)?.offset(5.0 * px_per_mm, &cfg)?;
    let mapped = pixel_path
        .points
        .iter()
        .map(|&p| pixel_to_plane(&camera, &pose, &Plane3::xy(), p).context("maps"))
        .collect::<Result<Vec<_>>>()?;
    let (lo, hi) = distance_range(&slot, &mapped)?;
    println!("offset in pixels     {lo:.3} … {hi:.3} mm from the outline (not a metric offset)");
    ensure!(hi - lo > 0.3, "the pixel offset varies in mm: {lo} … {hi}");

    println!("\nall checks passed");
    Ok(())
}

/// The nearest and furthest distance of `points` from `curve`.
fn distance_range(curve: &Curve, points: &[Point2f]) -> Result<(f64, f64)> {
    let mut range = (f64::MAX, 0.0f64);
    for &p in points {
        let d = f64::from(curve.nearest(p, 0.0)?.distance);
        range = (range.0.min(d), range.1.max(d));
    }
    Ok(range)
}
