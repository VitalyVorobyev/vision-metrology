//! Deterministically run all core `vision-metrology` algorithms on curated real
//! images, render visual showcase PNGs to `docs/assets/`, and record measured
//! single-thread `--release` timings into `docs/assets/showcase-benchmarks.json`.
//!
//! Run from workspace root:
//! ```text
//! cargo run --release -p vision-metrology --example gen_showcase --all-features
//! ```

mod bench;
mod charts;
mod draw;
mod pcb;
mod photo;
mod scenes_a;
mod scenes_b;
mod scenes_c;

use anyhow::Result;

fn main() -> Result<()> {
    if std::env::var("DEG").is_ok() { return scenes_c::profiles(); }
    std::fs::create_dir_all("docs/assets")?;
    println!("Running vision-metrology real-image showcase & benchmark suite (--release)...");

    let tasks = vec![
        scenes_a::run_shape_matching()?,
        scenes_a::run_calipers_and_fit()?,
        scenes_a::run_contours_and_primitives()?,
        scenes_a::run_lsd()?,
        scenes_a::run_morphology()?,
        scenes_b::run_blobs()?,
        scenes_b::run_bead_tracking()?,
        scenes_b::run_registration()?,
        scenes_b::run_laser()?,
    ];

    scenes_a::pyramid_levels()?;
    scenes_c::dimensions()?;
    scenes_c::regions()?;
    scenes_c::surface()?;
    scenes_c::profiles()?;
    charts::phase_bias()?;
    charts::stated_sigma()?;
    charts::defects_found()?;

    let sample_photo = photo::load_source("arduino_uno.png")?;
    let scaling = bench::run_scaling_sweep(&sample_photo.luma)?;

    let report = bench::BenchmarkReport {
        host: bench::detect_host_label(),
        profile: "release (single thread)".into(),
        generated_by:
            "cargo run --release -p vision-metrology --example gen_showcase --all-features".into(),
        tasks,
        scaling,
    };

    bench::save_benchmarks_json(&report)?;
    println!("Done.");
    Ok(())
}
