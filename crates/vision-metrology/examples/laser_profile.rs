//! Example: a laser stripe as a calibrated 3-D profile.
//!
//! ## Pipeline
//! 1. Build a synthetic triangulation scene (`common/laser_scene.rs`): a distorted camera,
//!    a light sheet in the camera frame, and a 30 mm step under it.
//! 2. Render the stripe and extract it with `LaserExtractor`, one sample per row.
//! 3. Lift every sample onto the sheet with `metric::laser_line_to_profile`, in the
//!    frame of a table 400 mm below the camera.
//! 4. Measure the step height from the two levels and assert it is 30 mm within 0.05 mm,
//!    and that the rows with no stripe come back as typed rejections.
//!
//! ## Run
//! ```text
//! cargo run -p vision-metrology --example laser_profile
//! ```

#[path = "common/laser_scene.rs"]
mod laser_scene;

use laser_scene::{Layout, Scene, Surface};
use vision_metrology::Vec3f;
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};
use vision_metrology::metric::{
    LaserProfileConfig, LaserProfileReject, Pose3, laser_line_to_profile,
};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

fn main() {
    // --- Steps 1–2: render and extract ---
    let scene = Scene::new(Surface::Step, Layout::Rows);
    let img = scene.render(2.0, 7);
    let line = LaserExtractor::new()
        .extract_line(
            img.as_view(),
            0..scene.h,
            &LaserExtractConfig::default(),
            None,
        )
        .expect("row scans never fail");

    // --- Step 3: lift into a table frame ---
    // Camera-from-reference: the table's z = 0 plane is 400 mm in front of the camera,
    // with the table's z axis pointing at the camera (a 180° turn about x).
    let cam_from_table = Pose3::new(
        Vec3f::new(0.0, 0.0, 400.0),
        Vec3f::new(std::f32::consts::PI, 0.0, 0.0),
    );
    let profile = laser_line_to_profile(
        &scene.camera,
        &scene.plane,
        &line,
        Some(&cam_from_table),
        &LaserProfileConfig::default(),
    )
    .expect("the default config is valid");

    let (mut lower, mut upper, mut invalid) = (Vec::new(), Vec::new(), 0usize);
    for s in profile.samples() {
        match s.outcome {
            Ok(hit) => {
                // Table y runs opposite to camera y; the riser is at camera y = 20 mm.
                if -hit.point.y < 15.0 {
                    lower.push(hit.point.z);
                } else if -hit.point.y > 25.0 {
                    upper.push(hit.point.z);
                }
            }
            Err(LaserProfileReject::InvalidSample) => invalid += 1,
            Err(other) => panic!("row {}: unexpected rejection {other:?}", s.scan_i),
        }
    }
    let (z_lower, z_upper) = (median(lower), median(upper));
    let height = z_upper - z_lower;
    let mm_per_px = median(
        profile
            .samples()
            .iter()
            .filter_map(|s| s.outcome.ok().map(|h| h.mm_per_px))
            .collect(),
    );
    println!(
        "{} rows: {} lifted, {invalid} without a stripe; median conditioning {mm_per_px:.3} mm/px",
        profile.samples().len(),
        profile.points().len()
    );
    println!("table heights: lower {z_lower:.3} mm, upper {z_upper:.3} mm, step {height:.3} mm");

    // --- Step 4: assert ---
    assert!(
        z_lower.abs() < 0.05,
        "the lower level is the table plane, got {z_lower}"
    );
    assert!(
        (height - 30.0).abs() < 0.05,
        "step height 30 mm, got {height}"
    );
    assert!(profile.points().len() > 400, "most rows lift");
    assert!(
        invalid < 40,
        "only the rows at the riser lose the stripe, got {invalid}"
    );
    println!("OK");
}
