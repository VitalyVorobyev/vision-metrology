//! Single-thread `--release` benchmarking and `showcase-benchmarks.json` serialization.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use vision_metrology::prelude::*;

const REPORT: &str = "docs/assets/showcase-benchmarks.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskBenchmark {
    pub id: String,
    pub title: String,
    pub module: String,
    pub image: String,
    pub width: usize,
    pub height: usize,
    pub pixel_format: String,
    pub task: String,
    pub output_summary: String,
    /// `None` when this pipeline has not been timed.
    #[serde(flatten)]
    pub time: Option<Timing>,
    pub source_credit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timing {
    pub median_ms: f64,
    pub fps: f64,
    /// Date and commit.
    pub measured: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalingRow {
    pub op: String,
    pub vga_ms: f64,
    pub sxga_ms: f64,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub host: String,
    pub profile: String,
    pub generated_by: String,
    pub tasks: Vec<TaskBenchmark>,
    /// Date and commit of the rows below.
    pub scaling_measured: String,
    pub scaling: Vec<ScalingRow>,
}

/// The timings of the report. A figure changes more often than an idle machine is at hand, so the
/// committed timings stay unless `--time` asks for new ones.
pub struct Clock(Option<BenchmarkReport>);

impl Clock {
    pub fn new(measure: bool) -> Result<Self> {
        let path = Path::new(REPORT);
        if measure || !path.exists() {
            return Ok(Self(None));
        }
        let text = fs::read_to_string(path)?;
        let kept = serde_json::from_str(&text).with_context(|| format!("reading {REPORT}"))?;
        Ok(Self(Some(kept)))
    }

    /// `None` when the timings are kept and the task has none.
    pub fn time<T>(
        &self,
        id: &str,
        warmups: usize,
        iters: usize,
        f: impl FnMut() -> T,
    ) -> Option<Timing> {
        if let Some(kept) = &self.0 {
            return kept.tasks.iter().find(|t| t.id == id)?.time.clone();
        }
        let (median_ms, fps) = bench_median_ms(warmups, iters, f);
        Some(Timing {
            median_ms,
            fps,
            measured: today_and_commit(),
        })
    }

    pub fn scaling(&self, real_sample: &Image<u8>) -> Result<Vec<ScalingRow>> {
        match &self.0 {
            Some(kept) => Ok(kept.scaling.clone()),
            None => run_scaling_sweep(real_sample),
        }
    }

    pub fn scaling_measured(&self) -> String {
        match &self.0 {
            Some(kept) => kept.scaling_measured.clone(),
            None => today_and_commit(),
        }
    }

    pub fn host(&self) -> String {
        match &self.0 {
            Some(kept) => kept.host.clone(),
            None => detect_host_label(),
        }
    }
}

/// Measure median runtime in milliseconds and equivalent frame rate (FPS).
fn bench_median_ms<T, F: FnMut() -> T>(warmups: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmups {
        std::hint::black_box(f());
    }
    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        std::hint::black_box(f());
        samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let median = (samples_ms[(iters - 1) / 2] + samples_ms[iters / 2]) * 0.5;
    let fps = if median > 0.0 { 1_000.0 / median } else { 0.0 };
    (
        (median * 1000.0).round() / 1000.0,
        (fps * 10.0).round() / 10.0,
    )
}

/// Tile `src` deterministically into a `w x h` real-texture frame for scaling tests.
fn tile_real_frame(src: &Image<u8>, w: usize, h: usize) -> Image<u8> {
    let (sw, sh) = (src.width(), src.height());
    let sv = src.as_view();
    Image::from_fn(w, h, |x, y| sv.row(y % sh)[x % sw])
}

/// Run core full-frame operators at 640x480 (VGA) and 1280x1024 (SXGA).
fn run_scaling_sweep(real_sample: &Image<u8>) -> Result<Vec<ScalingRow>> {
    let vga = tile_real_frame(real_sample, 640, 480);
    let sxga = tile_real_frame(real_sample, 1280, 1024);

    let mut ws = FilterWorkspace::new();
    let mut u8_dst = Image::empty();
    let mut f32_dst = Image::empty();

    let (box_vga, _) = bench_median_ms(3, 15, || ws.box_mean_into(&vga, 4, &mut u8_dst).unwrap());
    let (box_sxga, _) = bench_median_ms(3, 15, || ws.box_mean_into(&sxga, 4, &mut u8_dst).unwrap());

    let (gauss_vga, _) =
        bench_median_ms(3, 15, || ws.gaussian_into(&vga, 2.0, &mut f32_dst).unwrap());
    let (gauss_sxga, _) = bench_median_ms(3, 15, || {
        ws.gaussian_into(&sxga, 2.0, &mut f32_dst).unwrap()
    });

    let (med_vga, _) = bench_median_ms(3, 15, || ws.median_into(&vga, 1, &mut u8_dst).unwrap());
    let (med_sxga, _) = bench_median_ms(3, 15, || ws.median_into(&sxga, 1, &mut u8_dst).unwrap());

    let (morph_vga, _) = bench_median_ms(3, 15, || ws.top_hat_into(&vga, 7, &mut u8_dst).unwrap());
    let (morph_sxga, _) =
        bench_median_ms(3, 15, || ws.top_hat_into(&sxga, 7, &mut u8_dst).unwrap());

    let mut ed2 = Edge2DDetector::new();
    let e2_cfg = Edge2DConfig::default();
    let (e2_vga, _) = bench_median_ms(2, 10, || {
        ed2.detect(&vga, &e2_cfg).expect("a valid config").len()
    });
    let (e2_sxga, _) = bench_median_ms(2, 10, || {
        ed2.detect(&sxga, &e2_cfg).expect("a valid config").len()
    });

    let mut lsd = LsdDetector::new();
    let lsd_cfg = LsdConfig::default();
    let (lsd_vga, _) = bench_median_ms(2, 10, || {
        lsd.detect(&vga, &lsd_cfg).expect("a valid config").len()
    });
    let (lsd_sxga, _) = bench_median_ms(2, 10, || {
        lsd.detect(&sxga, &lsd_cfg).expect("a valid config").len()
    });

    Ok(vec![
        ScalingRow {
            op: "`filter::box_mean` (`u8`, r = 4)".into(),
            vga_ms: box_vga,
            sxga_ms: box_sxga,
            notes: "O(1)-per-pixel separable running sum, exact rounding".into(),
        },
        ScalingRow {
            op: "`filter::gaussian` (`u8` in, `f32` out, σ = 2.0)".into(),
            vga_ms: gauss_vga,
            sxga_ms: gauss_sxga,
            notes: "SIMD separable convolution into reusable workspace".into(),
        },
        ScalingRow {
            op: "`filter::median` (`u8`, 3×3, r = 1)".into(),
            vga_ms: med_vga,
            sxga_ms: med_sxga,
            notes: "Vectorized 3×3 sorting network, bit-exact".into(),
        },
        ScalingRow {
            op: "`filter::top_hat` (`u8`, r = 7)".into(),
            vga_ms: morph_vga,
            sxga_ms: morph_sxga,
            notes: "Separable van Herk–Gil-Werman open + subtract".into(),
        },
        ScalingRow {
            op: "`Edge2DDetector::detect` (`u8`, full frame)".into(),
            vga_ms: e2_vga,
            sxga_ms: e2_sxga,
            notes: "Steger/Devernay directional subpixel edgels".into(),
        },
        ScalingRow {
            op: "`LsdDetector::detect` (`u8`, full frame)".into(),
            vga_ms: lsd_vga,
            sxga_ms: lsd_sxga,
            notes: "Pyramid level 1, region growing with NFA validation".into(),
        },
    ])
}

/// `dirty` marks a commit with changes on top.
fn today_and_commit() -> String {
    let run = |program: &str, args: &[&str]| {
        let out = Command::new(program).args(args).output().ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        (out.status.success()).then(|| text.trim().to_string())
    };
    let at = ["-C", env!("CARGO_MANIFEST_DIR"), "describe"];
    let commit = run(
        "git",
        &[&at[..], &["--always", "--dirty", "--exclude=*"]].concat(),
    );
    let unknown = || "unknown".to_string();
    let date = run("date", &["+%F"]).unwrap_or_else(unknown);
    format!("{date}, commit {}", commit.unwrap_or_else(unknown))
}

fn detect_host_label() -> String {
    if let Ok(out) = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        && out.status.success()
    {
        let brand = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !brand.is_empty() {
            return format!("{brand} · 1 thread · --release");
        }
    }
    format!(
        "{} ({}) · 1 thread · --release",
        std::env::consts::ARCH,
        std::env::consts::OS
    )
}

pub fn save_benchmarks_json(report: &BenchmarkReport) -> Result<()> {
    let path = Path::new(REPORT);
    let json = serde_json::to_string_pretty(report)?;
    fs::write(path, json).with_context(|| format!("writing {}", path.display()))?;
    println!(
        "  wrote {} ({} tasks, {} scaling rows)",
        path.display(),
        report.tasks.len(),
        report.scaling.len()
    );
    Ok(())
}
