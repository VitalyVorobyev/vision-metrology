//! Example: a part's outline in millimetres, from a mask to a tracked closed edge.
//!
//! A kidney-shaped part, 62 mm long, lies on a plane that a calibrated camera sees at a
//! tilt and through lens distortion. Its outline is known in closed form, so every step
//! can be scored against it.
//!
//! ## Pipeline
//! 1. Threshold the image and trace the mask's boundary (`boundaries_of_mask`): a closed
//!    staircase along pixel edges, within a pixel of the outline.
//! 2. Thin it (`simplify_polyline_rdp`) into a closed prior, `Curve::closed`.
//! 3. Track the edge round it on the image itself (`EdgeTracker`), twice. The tracker
//!    moves its prior by a smooth offset, so a rough prior shows in the result: the first
//!    pass runs with a bending length of 1 px, which lets the curve follow each station's
//!    edge and leaves the polygon behind; the second, from that curve, runs with the
//!    defaults.
//! 4. Map the refined curve onto the plane (`Curve::to_plane`).
//! 5. Offset it there, in millimetres (`Curve::offset`): a path 3 mm inside the edge,
//!    and one 15 mm outside, which folds in the part's concave side and says so.
//!
//! The example prints each step's distance from the true outline and checks it.
//!
//! ```text
//! cargo run --release -p vision-metrology --example part_outline
//! ```

#[path = "common/closed_shape.rs"]
mod closed_shape;
#[path = "common/ribbon_scene.rs"]
mod ribbon_scene;

use anyhow::{Context, Result, ensure};
use closed_shape::Shape;
use nalgebra::{Translation3, UnitQuaternion};
use ribbon_scene::{P2, Raster, phi};
use vision_metrology::Connectivity;
use vision_metrology::contour::simplify_polyline_rdp;
use vision_metrology::curve::{Curve, OffsetConfig, OffsetCurve, OffsetDefectKind};
use vision_metrology::measure::{
    EdgeTrackConfig, EdgeTrackTuning, EdgeTracker, PolaritySelect, TrackedEdge,
};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3,
};
use vision_metrology::segment::{LoopKind, boundaries_of_mask, threshold_binary};
use vision_metrology::{Image, Point2f};

const SIZE: (usize, usize) = (640, 560);
const BG: f64 = 40.0;
const FG: f64 = 180.0;
/// The blur, in mm on the plane: about 1.2 px at this camera's 5 px per mm.
const SIGMA_MM: f64 = 0.24;

/// The part on the plane, in mm: every point within 9 mm of an arc of radius 22 mm.
fn part() -> Shape {
    Shape::Kidney {
        center: P2::new(3.0, -2.0),
        radius: 22.0,
        half_width: 9.0,
        half_angle: 1.9,
        heading: 0.6,
    }
}

fn camera() -> (CameraModel, Pose3) {
    let camera = CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 2400.0,
            fy: 2410.0,
            cx: 320.0,
            cy: 280.0,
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
    // The plane 470 mm ahead of the camera, tilted about 20°.
    let pose = Pose3::from_parts(
        Translation3::new(2.0, -3.0, 470.0),
        UnitQuaternion::from_euler_angles(0.3, 0.18, 0.2),
    );
    (camera, pose)
}

/// The part as the camera sees it: each pixel takes the brightness of its point on the
/// plane, a step across the outline blurred by `SIGMA_MM`, under 2 DN of seeded noise.
fn render(shape: &Shape, camera: &CameraModel, pose: &Pose3) -> Result<Image<u8>> {
    let to_mm = ImageToPlane::calibrated(camera, pose, &Plane3::xy());
    let mut data = Vec::with_capacity(SIZE.0 * SIZE.1);
    for y in 0..SIZE.1 {
        for x in 0..SIZE.0 {
            let p = to_mm
                .map(Point2f::new(x as f32, y as f32))
                .context("a pixel that does not see the plane")?;
            let (_, d) = shape.nearest(P2::new(f64::from(p.x), f64::from(p.y)));
            data.push(BG + (FG - BG) * phi(-d / SIGMA_MM));
        }
    }
    let raster = Raster {
        width: SIZE.0,
        height: SIZE.1,
        data,
    };
    Ok(raster.noisy(2.0, 3).to_u8())
}

/// `shape` with its half-width changed by `by` mm: its outline is the original's, offset
/// outwards by `by`.
fn resized(shape: &Shape, by: f64) -> Shape {
    match *shape {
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
        Shape::Disc { center, radius } => Shape::Disc {
            center,
            radius: radius + by,
        },
    }
}

/// RMS and worst distance, in mm, of a plane curve's vertices from the outline of `shape`.
fn error_mm(curve: &Curve, shape: &Shape) -> (f64, f64) {
    let (mut sum, mut worst) = (0.0f64, 0.0f64);
    for p in curve.points() {
        let d = shape.nearest(P2::new(f64::from(p.x), f64::from(p.y))).1;
        sum += d * d;
        worst = worst.max(d.abs());
    }
    ((sum / curve.points().len() as f64).sqrt(), worst)
}

fn main() -> Result<()> {
    let shape = part();
    let (camera, pose) = camera();
    let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
    let img = render(&shape, &camera, &pose)?;
    let on_plane = |c: &Curve| c.to_plane(&to_mm);

    // 1. The mask's boundary: one outer loop, on pixel edges.
    let mask = threshold_binary(&img, ((BG + FG) / 2.0) as u8);
    let loops = boundaries_of_mask(&mask, Connectivity::C8);
    let outer = loops
        .iter()
        .filter(|l| l.kind == LoopKind::Outer)
        .max_by(|a, b| a.signed_area().total_cmp(&b.signed_area()))
        .context("the mask has no region")?;
    ensure!(!outer.is_clipped(), "the part is inside the image");
    let staircase = Curve::closed(outer.points.clone())?;
    let (rms, worst) = error_mm(&on_plane(&staircase)?, &shape);
    println!(
        "mask boundary     {:4} vertices   rms {rms:.4} mm   worst {worst:.4} mm",
        outer.points.len()
    );
    let boundary_worst = worst;

    // 2. A short closed polygon as the prior.
    let kept = simplify_polyline_rdp(&outer.points, 0.75)?;
    let prior = Curve::closed(kept.iter().map(|&i| outer.points[i]).collect())?;
    println!("prior (RDP 0.75)  {:4} vertices", prior.points().len());

    // 3. The edge, tracked round the prior on the native image. A boundary loop runs
    //    clockwise on screen, so the normal points into the part and the edge rises.
    ensure!(prior.signed_area().context("closed")? > 0.0);
    let cfg = EdgeTrackConfig::new(PolaritySelect::Rising);
    // The polygon's corners are a pixel-scale roughness the default smoothing would keep
    // in the curve: the first pass bends freely, so its curve follows its observations.
    let rough = EdgeTrackConfig {
        tuning: EdgeTrackTuning {
            bending_px: 1.0,
            ..cfg.tuning
        },
        ..cfg
    };
    let mut tracker = EdgeTracker::new(rough)?;
    let report = |name: &str, edge: &TrackedEdge| -> Result<(f64, f64)> {
        ensure!(
            edge.curve.is_closed(),
            "{name}: a closed prior gives a closed curve"
        );
        ensure!(
            edge.summary.support == 1.0 && edge.summary.reject.is_none(),
            "{name}: every station observes the outline: {:?}",
            edge.summary
        );
        let (rms, worst) = error_mm(&on_plane(&edge.curve)?, &shape);
        println!(
            "{name}  {:4} stations   rms {rms:.4} mm   worst {worst:.4} mm   residual rms \
             {:.3} px",
            edge.stations.len(),
            edge.summary.residual_rms
        );
        Ok((rms, worst))
    };
    let first = tracker.track(&img, &prior, None)?;
    let (first_rms, _) = report("tracked once     ", &first)?;
    tracker.set_config(cfg)?;
    let second = tracker.track(&img, &first.curve, None)?;
    let (rms, worst) = report("tracked twice    ", &second)?;

    // 4. The outline in millimetres.
    let outline = on_plane(&second.curve)?;
    println!(
        "outline           perimeter {:.3} mm (true {:.3}), area {:.2} mm²",
        outline.length(),
        shape.length(),
        outline.signed_area().context("closed")?.abs()
    );

    // 5. Offset paths, in millimetres on the plane. An offset of the part is the same
    //    kidney with another half-width, so the truth is again closed-form.
    let inward = if outline.signed_area().context("closed")? > 0.0 {
        1.0
    } else {
        -1.0
    };
    let offset_error = |path: &OffsetCurve, by: f64| {
        let truth = resized(&shape, by);
        let (mut sum, mut worst, mut n) = (0.0f64, 0.0f64, 0usize);
        for piece in path.valid_pieces() {
            for p in &piece.points {
                let d = truth.nearest(P2::new(f64::from(p.x), f64::from(p.y))).1;
                sum += d * d;
                worst = worst.max(d.abs());
                n += 1;
            }
        }
        ((sum / n.max(1) as f64).sqrt(), worst)
    };
    // 3 mm inside: a tool path clear of the edge. Nothing folds.
    let inside = outline.offset(inward * 3.0, &OffsetConfig::default())?;
    let (in_rms, in_worst) = offset_error(&inside, -3.0);
    println!(
        "offset 3 mm in    {:4} points   rms {in_rms:.4} mm   worst {in_worst:.4} mm   {} \
         defects",
        inside.points.len(),
        inside.defects.len()
    );
    // 15 mm outside: past the 13 mm radius of the concave side, where the offset folds.
    let outside = outline.offset(-inward * 15.0, &OffsetConfig::default())?;
    let (out_rms, out_worst) = offset_error(&outside, 15.0);
    let kinds: Vec<_> = outside.defects.iter().map(|d| d.kind).collect();
    println!(
        "offset 15 mm out  {:4} points   rms {out_rms:.4} mm   worst {out_worst:.4} mm   \
         defects {kinds:?}, {} valid piece(s)",
        outside.points.len(),
        outside.valid_pieces().len()
    );

    ensure!(boundary_worst < 0.25, "the mask boundary is within a pixel");
    ensure!(
        rms <= first_rms,
        "the second pass is no worse than the first"
    );
    // 5 px per mm: 0.01 mm is a twentieth of a pixel.
    ensure!(
        rms < 0.01 && worst < 0.03,
        "the outline to 0.01 mm rms: {rms}, {worst}"
    );
    let perimeter = f64::from(outline.length());
    ensure!(
        (perimeter - shape.length()).abs() < 0.05,
        "perimeter {perimeter}"
    );
    ensure!(
        inside.is_valid() && inside.closed,
        "the inner path is whole"
    );
    ensure!(
        in_rms < 0.015 && in_worst < 0.05,
        "inner path: {in_rms}, {in_worst}"
    );
    ensure!(
        kinds.contains(&OffsetDefectKind::Fold),
        "the outer path folds in the concave side: {kinds:?}"
    );
    ensure!(
        out_rms < 0.015 && out_worst < 0.05,
        "outer path: {out_rms}, {out_worst}"
    );
    println!("ok");
    Ok(())
}
