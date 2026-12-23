//! Pose accuracy on real frames, judged by truths that favour no matcher.
//!
//! - **Known motion.** Every frame is turned and shifted by known amounts, resampled once with a
//!   Lanczos kernel. Each pose found is carried back into the frame it came from, where all of
//!   them should coincide. Their scatter is the error that depends on where the part lies.
//! - **Another light.** The same parts are photographed under several lights without being turned.
//!   Each light has its own model, taught on the first part. The turn from the first part to
//!   another one is then the same under every light, if both models lie on the same rigid body.
//!
//! Two lights can show two bodies, such as a tab that turns on its rivet and the panel under it.
//! `--outline dome` names the light whose model holds the outline of one of them alone. Its
//! points, and the points at least 12 px outside their hull, are then fitted separately, by a fit
//! that shares no code with the matcher and starts at corrmatch's pose.
//!
//! The program prints one tab-separated row per pose; `tools/pose_truth/analyse.py` turns the
//! rows of one or several versions into tables:
//!
//! ```text
//! cargo run --release -p vision-metrology --example pose_truth -- \
//!   --light dark=600=frames/a --light dome=400=frames/b --light bright=400=frames/c \
//!   --roi 420,350,420,320 --warp dark,dome --corr --outline dome > new.tsv
//! python3 tools/pose_truth/analyse.py new=new.tsv --bodies new.tsv \
//!   --truth dark:rest@bright --truth dome:outline@bright
//! ```

#[path = "../common/corr.rs"]
mod corr;
#[path = "../common/files.rs"]
mod files;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use corrmatch::{
    CompileConfig, MatchConfig as CorrMatchConfig, Matcher as CorrMatcher, RotationSearch,
    Template as CorrTemplate,
};
use files::{frames_in, load_gray};
use vision_metrology::fit::{FitConfig, RansacConfig, fit_ellipse};
use vision_metrology::matching::{
    Contrast, Refinement, ShapeMatcher, ShapeModel, ShapeModelBuilder, ShapeModelConfig,
    ShapeSearchConfig,
};
use vision_metrology::{Edge2DConfig, Edge2DDetector, Image, Point2f, Rect2f, Vec2f};

#[derive(Parser)]
struct Cli {
    /// `label=floor=folder`: the frames under one light, and the model's gradient floor in raw
    /// units. The files of one part have the same name under every light, and the model is
    /// taught on the first one.
    #[arg(long, required = true)]
    light: Vec<String>,
    /// Model ROI as `x,y,width,height`, the same under every light.
    #[arg(long)]
    roi: String,
    /// Turn and shift the frames of these lights too (comma-separated labels).
    #[arg(long, default_value = "")]
    warp: String,
    /// Also run corrmatch's own rotation search.
    #[arg(long)]
    corr: bool,
    /// Also locate the rim, a circle of about this radius: did the part move between lights?
    #[arg(long)]
    rim_radius: Option<f32>,
    /// The light whose model holds one body alone: fit that body and the rest separately.
    /// Needs `--corr`.
    #[arg(long, requires = "corr")]
    outline: Option<String>,
    #[arg(long, default_value_t = 4)]
    threads: usize,
}

/// Turn in degrees about the image centre, then shift in pixels. Fixed before any result.
const WARPS: [(f64, f64, f64); 8] = [
    (0.0, 0.31, -0.27),
    (7.3, -3.5, 2.5),
    (48.1, 5.12, 1.77),
    (90.0, 0.5, -0.5),
    (137.6, -2.83, -4.36),
    (181.7, 3.65, 0.08),
    (229.4, -0.19, 6.41),
    (293.9, 1.94, -5.73),
];

/// A rigid motion `p -> R(angle) (p - c) + c + t` about the image centre.
#[derive(Clone, Copy)]
struct Motion {
    sn: f64,
    cs: f64,
    c: (f64, f64),
    t: (f64, f64),
}

impl Motion {
    fn new((deg, tx, ty): (f64, f64, f64), w: usize, h: usize) -> Self {
        let (sn, cs) = deg.to_radians().sin_cos();
        let c = (0.5 * (w as f64 - 1.0), 0.5 * (h as f64 - 1.0));
        Self {
            sn,
            cs,
            c,
            t: (tx, ty),
        }
    }

    fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.c.0 - self.t.0, y - self.c.1 - self.t.1);
        (
            self.cs * dx + self.sn * dy + self.c.0,
            -self.sn * dx + self.cs * dy + self.c.1,
        )
    }

    /// The moved image, by a Lanczos kernel of eight by eight pixels.
    fn resample(&self, src: &Image<u8>) -> Image<u8> {
        const A: i64 = 4;
        let kernel = |f: f64| -> [f64; 8] {
            let mut k = [0.0; 8];
            for (i, k) in k.iter_mut().enumerate() {
                let x = (i as f64 - 3.0 - f) * std::f64::consts::PI;
                let a = A as f64;
                *k = if x.abs() < 1e-9 {
                    1.0
                } else {
                    a * x.sin() * (x / a).sin() / (x * x)
                };
            }
            let sum: f64 = k.iter().sum();
            k.map(|v| v / sum)
        };
        let (w, h) = (src.width() as i64, src.height() as i64);
        let data = src.data();
        let mut out = Vec::with_capacity(data.len());
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = self.inverse(x as f64, y as f64);
                let (fx, fy) = (sx.floor(), sy.floor());
                let (kx, ky) = (kernel(sx - fx), kernel(sy - fy));
                let mut v = 0.0;
                for (j, wy) in ky.iter().enumerate() {
                    let yy = (fy as i64 + j as i64 - 3).clamp(0, h - 1);
                    let row = &data[(yy * w) as usize..((yy + 1) * w) as usize];
                    let mut r = 0.0;
                    for (i, wx) in kx.iter().enumerate() {
                        let xx = (fx as i64 + i as i64 - 3).clamp(0, w - 1);
                        r += wx * f64::from(row[xx as usize]);
                    }
                    v += wy * r;
                }
                out.push(v.round().clamp(0.0, 255.0) as u8);
            }
        }
        Image::from_vec(w as usize, h as usize, out).expect("same size")
    }
}

struct Light {
    label: String,
    model: ShapeModel,
    corr: Option<CorrMatcher>,
    frames: Vec<PathBuf>,
    warp: bool,
    bodies: Vec<(&'static str, Body)>,
}

/// Model points and their unit gradient directions, in the first frame.
type Body = Vec<(Point2f, Vec2f)>;

fn main() -> Result<()> {
    let cli = Cli::parse();
    let v: Vec<f32> = cli
        .roi
        .split(',')
        .map(|t| t.trim().parse::<f32>().context("roi"))
        .collect::<Result<_>>()?;
    let &[x, y, width, height] = v.as_slice() else {
        bail!("expected x,y,width,height");
    };
    let roi = Rect2f {
        x,
        y,
        width,
        height,
    };
    let mut lights = lights(&cli, roi)?;
    if let Some(label) = &cli.outline {
        let outline = lights
            .iter()
            .find(|l| l.label == *label)
            .context("no light of that label")?
            .model
            .reference_geometry(0);
        for light in &mut lights {
            light.bodies = split(&light.model.reference_geometry(0), &outline);
        }
    }
    let parts = lights[0].frames.len();
    let jobs: Vec<(usize, usize)> = (0..parts)
        .flat_map(|p| (0..lights.len()).map(move |l| (p, l)))
        .collect();

    println!("light\tpart\twarp\tmethod\tx\ty\tdeg\tscale\tscore");
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..cli.threads.max(1))
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    let mut matcher = ShapeMatcher::new();
                    while let Some(&(p, l)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let rows = measure(&mut matcher, &lights[l], p, roi, cli.rim_radius)?;
                        std::io::stdout().lock().write_all(rows.as_bytes())?;
                    }
                    Ok(())
                })
            })
            .collect();
        for w in workers {
            w.join().map_err(|_| anyhow!("a worker panicked"))??;
        }
        Ok(())
    })
}

fn lights(cli: &Cli, roi: Rect2f) -> Result<Vec<Light>> {
    let specs: Vec<(&str, f32, &Path)> = cli
        .light
        .iter()
        .map(|s| {
            let mut it = s.splitn(3, '=');
            match (it.next(), it.next(), it.next()) {
                (Some(l), Some(f), Some(d)) => Ok((l, f.parse()?, Path::new(d))),
                _ => bail!("expected label=floor=folder"),
            }
        })
        .collect::<Result<_>>()?;
    // Only parts that were photographed under every light.
    let names: Vec<_> = frames_in(specs[0].2)?
        .iter()
        .filter_map(|p| p.file_name().map(ToOwned::to_owned))
        .filter(|n| specs.iter().all(|(_, _, d)| d.join(n).is_file()))
        .collect();
    if names.is_empty() {
        bail!("no part was photographed under every light");
    }
    let warped: Vec<&str> = cli.warp.split(',').collect();
    specs
        .into_iter()
        .map(|(label, floor, dir)| {
            let frames: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
            let reference = load_gray(&frames[0])?;
            let config = ShapeModelConfig {
                min_contrast: Contrast::Raw(floor),
                ..Default::default()
            };
            let model = ShapeModelBuilder::new()
                .build(reference.as_view(), roi, &config)
                .map_err(|e| anyhow!("model: {e}"))?;
            let corr = if cli.corr {
                let (patch, w, h) = corr::roi_patch(&reference, roi);
                let poses = CompileConfig::default().with_rotation(RotationSearch::default());
                let corr = CorrTemplate::new(patch, w, h)
                    .and_then(|t| t.compile(&poses))
                    .and_then(|compiled| CorrMatcher::new(compiled, CorrMatchConfig::default()))
                    .map_err(|e| anyhow!("{e}"))?;
                Some(corr)
            } else {
                None
            };
            Ok(Light {
                warp: warped.contains(&label),
                label: label.to_owned(),
                bodies: Vec::new(),
                model,
                corr,
                frames,
            })
        })
        .collect()
}

/// All poses of one frame, each as the place of the ROI's centre pixel and the angle, in the
/// coordinates of the frame before it was moved.
fn measure(
    matcher: &mut ShapeMatcher,
    light: &Light,
    part: usize,
    roi: Rect2f,
    rim_radius: Option<f32>,
) -> Result<String> {
    use std::fmt::Write as _;

    let frame = load_gray(&light.frames[part])?;
    let (tw, th) = (roi.width as usize, roi.height as usize);
    let centre = corr::corr_to_center(roi.x, roi.y, tw, th);
    let mut rows = String::new();
    let label = &light.label;
    if let Some(c) = rim_radius.and_then(|r| rim_centre(&frame, r)) {
        writeln!(rows, "{label}\t{part}\t-1\trim\t{}\t{}\t0\t1\t1", c.x, c.y)?;
    }

    let still = (0.0, 0.0, 0.0);
    let warps = WARPS.iter().take(if light.warp { WARPS.len() } else { 0 });
    for (k, &w) in std::iter::once(&still).chain(warps).enumerate() {
        let motion = Motion::new(w, frame.width(), frame.height());
        let moved = (k > 0).then(|| motion.resample(&frame));
        let scene = moved.as_ref().unwrap_or(&frame);
        let mut row = |method: &str, x: f32, y: f32, deg: f32, scale: f32, score: f32| {
            let (bx, by) = motion.inverse(f64::from(x), f64::from(y));
            let deg = (f64::from(deg) - w.0 + 540.0).rem_euclid(360.0) - 180.0;
            let warp = k as i32 - 1;
            writeln!(
                rows,
                "{label}\t{part}\t{warp}\t{method}\t{bx:.4}\t{by:.4}\t{deg:.4}\t{scale:.5}\t{score:.4}"
            )
        };
        for (name, refinement) in [
            ("single-fit", Refinement::SingleFit),
            ("least-squares", Refinement::LeastSquares),
        ] {
            let search = ShapeSearchConfig {
                refinement,
                ..Default::default()
            };
            if let Some(m) = matcher
                .find(scene.as_view(), &light.model, &search)?
                .first()
            {
                let p = m.pose * nalgebra::Point2::new(centre.x, centre.y);
                let deg = m.angle().to_degrees();
                row(name, p.x, p.y, deg, m.scale(), m.score)?;
            }
        }
        if let Some(corr) = &light.corr {
            let view =
                corrmatch::ImageView::from_slice(scene.data(), scene.width(), scene.height())
                    .map_err(|e| anyhow!("{e}"))?;
            if let Some(m) = corr.best_match(view).map_err(|e| anyhow!("{e}"))? {
                let p = corr::corr_to_center(m.x, m.y, tw, th);
                row("corrmatch", p.x, p.y, m.angle_deg, 1.0, m.score)?;
                for (name, body) in &light.bodies {
                    if let Some((p, deg, share)) = fit_body(scene, body, centre, p, m.angle_deg) {
                        row(name, p.x, p.y, deg, 1.0, share)?;
                    }
                }
            }
        }
    }
    Ok(rows)
}

/// The centre of the ellipse fitted to the edges near a circle about the image centre.
fn rim_centre(frame: &Image<u8>, radius: f32) -> Option<Point2f> {
    let edges = Edge2DDetector::new()
        .detect(frame.as_view(), &Edge2DConfig::default())
        .expect("a valid config");
    let c = (0.5 * frame.width() as f32, 0.5 * frame.height() as f32);
    let band: Vec<Point2f> = edges
        .iter()
        .map(|e| e.p)
        .filter(|p| ((p.x - c.0).hypot(p.y - c.1) - radius).abs() < 0.08 * radius)
        .collect();
    let config = FitConfig {
        ransac: Some(RansacConfig::default()),
        ..FitConfig::default()
    };
    Some(fit_ellipse(&band, &config).ok()?.model.center)
}

/// The points on the `outline`, and those at least 12 px outside its hull.
fn split(points: &Body, outline: &Body) -> Vec<(&'static str, Body)> {
    let on = |(p, t): &(Point2f, Vec2f)| {
        outline
            .iter()
            .any(|(q, u)| (p - q).norm() < 2.0 && t.dot(u).abs() > 0.94)
    };
    // The outline's extent in 72 directions: together, a polygon about its hull.
    let extents: Vec<(Vec2f, f32)> = (0..72)
        .map(|i| {
            let (sn, cs) = (i as f32 * 5f32.to_radians()).sin_cos();
            let d = Vec2f::new(cs, sn);
            let most = outline.iter().map(|(q, _)| d.dot(&q.coords));
            (d, most.fold(f32::MIN, f32::max))
        })
        .collect();
    let outside = |(p, _): &(Point2f, Vec2f)| {
        extents
            .iter()
            .any(|(d, most)| d.dot(&p.coords) > most + 12.0)
    };
    let pick = |f: &dyn Fn(&(Point2f, Vec2f)) -> bool| points.iter().copied().filter(f).collect();
    vec![("outline", pick(&on)), ("rest", pick(&outside))]
}

/// A rigid fit of the points to the crests of the grey-level gradient along their normals.
///
/// Returns the place of `centre`, the angle in degrees and the share of points within half a
/// pixel of a crest, or `None` below 0.3 or with fewer than 40 points.
fn fit_body(
    scene: &Image<u8>,
    body: &Body,
    centre: Point2f,
    start: Point2f,
    deg: f32,
) -> Option<(Point2f, f32, f32)> {
    if body.len() < 40 {
        return None;
    }
    let (mut at, mut angle) = (start, deg.to_radians());
    let mut share = 0.0;
    for i in 0..20 {
        // Coarse to fine: a body may lie 10 px from the pose of the whole.
        let reach = [12.0, 12.0, 10.0, 8.0, 6.0, 5.0, 4.0, 3.0][i.min(7)];
        let turn = nalgebra::Rotation2::new(angle);
        let mut ata = nalgebra::Matrix3::<f64>::zeros();
        let mut atb = nalgebra::Vector3::<f64>::zeros();
        let mut near = 0usize;
        for (p, t) in body {
            let (v, n) = (turn * (p - centre), turn * t);
            let Some(d) = crest(scene, at + v, n, reach) else {
                continue;
            };
            near += usize::from(d.abs() < 0.5);
            // Tukey's weight: the crests of other features are far from a body's own.
            let w = f64::from((1.0 - (d / reach).powi(2)).max(0.0).powi(2));
            let a = nalgebra::Vector3::new(n.x, n.y, v.x * n.y - v.y * n.x).cast::<f64>();
            ata += w * a * a.transpose();
            atb += w * f64::from(d) * a;
        }
        share = near as f32 / body.len() as f32;
        let x = ata.cholesky()?.solve(&atb);
        at += Vec2f::new(x[0] as f32, x[1] as f32);
        angle += x[2] as f32;
    }
    (share >= 0.3).then_some((at, angle.to_degrees(), share))
}

/// Distance along `n` from `p` to the nearest crest of the gradient in that direction.
fn crest(scene: &Image<u8>, p: Point2f, n: Vec2f, reach: f32) -> Option<f32> {
    const STEP: f32 = 0.5;
    let grey = |t: f32, u: f32| {
        let (x, y) = (p.x + t * n.x - u * n.y, p.y + t * n.y + u * n.x);
        let (x0, y0) = (x.floor(), y.floor());
        let at = |x: f32, y: f32| {
            let x = x.clamp(0.0, (scene.width() - 1) as f32) as usize;
            let y = y.clamp(0.0, (scene.height() - 1) as f32) as usize;
            f32::from(scene.data()[y * scene.width() + x])
        };
        let (a, b) = (x - x0, y - y0);
        (1.0 - b) * ((1.0 - a) * at(x0, y0) + a * at(x0 + 1.0, y0))
            + b * ((1.0 - a) * at(x0, y0 + 1.0) + a * at(x0 + 1.0, y0 + 1.0))
    };
    // The slope across 2 px, averaged over 3 px along the edge.
    let slope = |t: f32| -> f32 {
        [-1.0, 0.0, 1.0]
            .iter()
            .map(|&u| grey(t + 1.0, u) - grey(t - 1.0, u))
            .sum()
    };
    let k = (reach / STEP) as i32 + 1;
    let v: Vec<f32> = (-k..=k).map(|i| slope(i as f32 * STEP)).collect();
    v.windows(3)
        .enumerate()
        .filter(|(_, w)| w[1] > 30.0 && w[1] >= w[0] && w[1] > w[2])
        .map(|(i, w)| {
            let peak = 0.5 * (w[0] - w[2]) / (w[0] - 2.0 * w[1] + w[2]);
            ((i as i32 + 1 - k) as f32 + peak) * STEP
        })
        .filter(|d| d.abs() < reach)
        .min_by(|a, b| a.abs().total_cmp(&b.abs()))
}
