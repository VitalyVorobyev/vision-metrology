//! Deterministically run all core `vision-metrology` algorithms on curated real
//! images, render visual showcase PNGs to `docs/assets/`, and record measured
//! single-thread `--release` timings into `docs/assets/showcase-benchmarks.json`.
//!
//! Run from workspace root:
//! ```text
//! cargo run --release -p vision-metrology --example gen_showcase --all-features
//! ```
//!
//! This keeps the committed timings. On an idle machine, add `-- --time` to take new ones.

mod bench;
mod board;
mod charts;
mod claim;
mod draw;
mod lines;
mod pcb;
mod photo;
mod scenes_a;
mod scenes_b;
mod scenes_c;
mod traces;

use anyhow::Result;

fn main() -> Result<()> {
    std::fs::create_dir_all("docs/assets")?;
    println!("Running vision-metrology real-image showcase & benchmark suite (--release)...");

    let clock = bench::Clock::new(std::env::args().any(|a| a == "--time"))?;
    let tasks = vec![
        scenes_a::run_shape_matching(&clock)?,
        scenes_a::run_length(&clock)?,
        scenes_a::run_outliers(&clock)?,
        scenes_a::run_contours_and_primitives(&clock)?,
        scenes_a::run_lsd(&clock)?,
        scenes_a::run_morphology(&clock)?,
        scenes_b::run_blobs(&clock)?,
        scenes_b::run_ribbon_tracking(&clock)?,
        scenes_b::run_registration(&clock)?,
        scenes_b::run_laser(&clock)?,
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
    let scaling = clock.scaling(&sample_photo.luma)?;

    let report = bench::BenchmarkReport {
        host: clock.host(),
        profile: "release (single thread)".into(),
        generated_by:
            "cargo run --release -p vision-metrology --example gen_showcase --all-features -- --time".into(),
        tasks,
        scaling_measured: clock.scaling_measured(),
        scaling,
    };

    bench::save_benchmarks_json(&report)?;
    println!("Done.");
    Ok(())
}
