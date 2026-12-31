//! Pose accuracy on real frames, judged by truths that favour no matcher.
//!
//! - **Known motion.** Every frame is turned and shifted by known amounts, resampled once with a
//!   Lanczos kernel. Each pose found is carried back into the frame it came from, where all of
//!   them should coincide. Their scatter is the error that depends on where the part lies.
//! - **Another light.** The same parts are photographed under several lights without being turned.
//!   Each light has its own model, taught on the same part. The turn from that part to another one
//!   is then the same under every light, if both models lie on the same rigid body.
//!
//! What holds for one taught part may not hold for the next, so `--teach-every 5` repeats all of it
//! with models of the parts 0, 5, 10 and so on, in the order of their file names.
//!
//! Two lights can show two bodies, such as a tab that turns on its rivet and the panel under it.
//! `--outline dome` names the light whose model holds the outline of one of them alone. Its
//! points, and the points at least 12 px outside their hull, are then fitted separately, by a fit
//! that shares no code with the matcher and starts at corrmatch's pose. Each light also gets one
//! model of either body alone, taught with a mask along that hull.
//!
//! The program prints one tab-separated row per pose, and one per taught body that starts with
//! `#`; `tools/pose_truth/analyse.py` turns the rows into tables:
//!
//! ```text
//! cargo run --release -p vision-metrology --example pose_truth -- \
//!   --light dark=600=frames/a --light dome=400=frames/b --light bright=400=frames/c \
//!   --roi 420,350,420,320 --teach-every 5 --warp dark,dome --outline dome > poses.tsv
//! python3 tools/pose_truth/analyse.py group=poses.tsv --truth dark:rest@bright \
//!   --truth dome:outline@bright
//! ```

#[path = "../common/corr.rs"]
mod corr;
#[path = "../common/files.rs"]
mod files;

use std::io::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use clap::Parser;
use corrmatch::{
    CompileConfig, MatchConfig as CorrMatchConfig, Matcher as CorrMatcher, RotationSearch,
    Template as CorrTemplate,
};
use files::{frames_in, load_gray};
use vision_metrology::Contrast;
use vision_metrology::matching::{
    Refinement, ShapeMatcher, ShapeModel, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::{Image, Point2f, Rect2f, Vec2f};

#[derive(Parser)]
struct Cli {
    /// `label=floor=folder`: the frames under one light, and the model's gradient floor in raw
    /// units. The files of one part have the same name under every light.
    #[arg(long, required = true)]
    light: Vec<String>,
    /// Model ROI as `x,y,width,height`, the same under every light.
    #[arg(long)]
    roi: String,
    /// Turn and shift the frames of these lights too (comma-separated labels).
    #[arg(long, default_value = "")]
    warp: String,
    /// Teach on every n-th part in turn. By default, on the first part only.
    #[arg(long)]
    teach_every: Option<NonZeroUsize>,
    /// The light whose model holds one body alone: fit and teach that body and the rest separately.
    #[arg(long)]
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
    frames: Vec<PathBuf>,
    warp: bool,
    taught: Vec<Taught>,
}

/// What one part teaches under one light.
struct Taught {
    part: usize,
    /// The centre of the ROI's pixels.
    centre: Point2f,
    /// The model of the whole ROI, `all`, and with `--outline` those of either body.
    models: Vec<(&'static str, ShapeModel)>,
    corr: CorrMatcher,
    /// The size of corrmatch's template.
    size: (usize, usize),
    bodies: Vec<(&'static str, Body)>,
    description: String,
}

/// Model points and their unit gradient directions, in the taught frame.
type Body = Vec<(Point2f, Vec2f)>;

/// The engine's plain peak of the score over the whole region, without its fit to the grey values.
fn whole_region_score() -> CorrMatchConfig {
    let mut cfg = CorrMatchConfig::default();
    cfg.least_squares = false;
    cfg
}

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
    let lights = lights(&cli, roi)?;
    let parts = lights[0].frames.len();
    let jobs: Vec<(usize, usize)> = (0..parts)
        .flat_map(|p| (0..lights.len()).map(move |l| (p, l)))
        .collect();

    println!("taught\tlight\tpart\twarp\tmodel\tmethod\tx\ty\tdeg\tscale\tscore");
    for light in &lights {
        for taught in &light.taught {
            for body in taught.description.lines() {
                println!("#{}\t{}\t{body}", taught.part, light.label);
            }
        }
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..cli.threads.max(1))
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    let mut matcher = ShapeMatcher::new();
                    while let Some(&(p, l)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let rows = measure(&mut matcher, &lights[l], p)?;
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
    let parts = (0..names.len()).step_by(cli.teach_every.map_or(names.len(), NonZeroUsize::get));
    let outlines: Option<Vec<Body>> = match &cli.outline {
        Some(label) => {
            let (_, floor, dir) = specs
                .iter()
                .find(|(l, _, _)| l == label)
                .context("no light of that label")?;
            let outline = |p: usize| -> Result<Body> {
                let reference = load_gray(&dir.join(&names[p]))?;
                Ok(teach(&reference, roi, *floor, None)?.reference_geometry(0))
            };
            Some(parts.clone().map(outline).collect::<Result<_>>()?)
        }
        None => None,
    };
    let warped: Vec<&str> = cli.warp.split(',').collect();
    specs
        .into_iter()
        .map(|(label, floor, dir)| {
            let frames: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
            let taught = parts.clone().enumerate().map(|(i, part)| {
                let outline = outlines.as_ref().map(|o| &o[i]);
                Taught::new(part, &load_gray(&frames[part])?, roi, floor, outline)
            });
            Ok(Light {
                warp: warped.contains(&label),
                label: label.to_owned(),
                taught: taught.collect::<Result<_>>()?,
                frames,
            })
        })
        .collect()
}

fn teach(
    reference: &Image<u8>,
    roi: Rect2f,
    floor: f32,
    mask: Option<&Image<u8>>,
) -> Result<ShapeModel> {
    let config = ShapeModelConfig {
        min_contrast: Contrast::Raw(floor),
        ..Default::default()
    };
    let mask = mask.map(Image::as_view);
    ShapeModelBuilder::new()
        .build_with_mask(reference.as_view(), roi, mask, &config)
        .map_err(|e| anyhow!("model: {e}"))
}

impl Taught {
    fn new(
        part: usize,
        reference: &Image<u8>,
        roi: Rect2f,
        floor: f32,
        outline: Option<&Body>,
    ) -> Result<Self> {
        let whole = teach(reference, roi, floor, None)?;
        let centre = corr::roi_center(reference, roi);
        let mut bodies = Vec::new();
        let mut description = String::new();
        let mut models = Vec::new();
        if let Some(outline) = outline {
            let hull = Hull::new(outline);
            let points = whole.reference_geometry(0);
            description = describe(reference, &points, &hull, centre);
            bodies = split(&points, outline, &hull);
            for (name, inside) in [("outline", true), ("rest", false)] {
                let mask = hull.mask(reference, inside);
                match teach(reference, roi, floor, Some(&mask)) {
                    Ok(model) => models.push((name, model)),
                    Err(e) => eprintln!("part {part}, {name}: {e}"),
                }
            }
        }
        models.insert(0, ("all", whole));
        let (patch, w, h) = corr::roi_patch(reference, roi);
        let poses = CompileConfig::default().with_rotation(RotationSearch::default());
        let corr = CorrTemplate::new(patch, w, h)
            .and_then(|t| t.compile(&poses))
            .and_then(|compiled| CorrMatcher::new(compiled, whole_region_score()))
            .map_err(|e| anyhow!("{e}"))?;
        Ok(Self {
            part,
            centre,
            description,
            models,
            corr,
            size: (w, h),
            bodies,
        })
    }
}

/// What the model holds of either body, as rows that start with `#`: its points inside and outside
/// the hull, their median contrast in grey levels across 2 px, and the sum of their squared lever
/// arms about the ROI's centre, which is their weight in a least-squares angle.
fn describe(reference: &Image<u8>, points: &Body, hull: &Hull, centre: Point2f) -> String {
    let row = |name: &str, inside: bool| {
        let body = points.iter().filter(|(p, _)| hull.holds(*p, inside));
        let (mut contrast, mut levers) = (Vec::new(), 0.0);
        for &(p, n) in body {
            contrast.push((grey(reference, p + n) - grey(reference, p - n)).abs());
            levers += (p - centre).perp(&n).powi(2);
        }
        contrast.sort_by(f32::total_cmp);
        let median = contrast.get(contrast.len() / 2).copied().unwrap_or(0.0);
        let (n, all) = (contrast.len(), points.len());
        format!("{name}\t{n}\t{all}\t{median:.1}\t{levers:.0}")
    };
    format!("{}\n{}", row("outline", true), row("rest", false))
}

/// All poses of one frame, each as the place of the ROI's centre pixel and the angle, in the
/// coordinates of the frame before it was moved.
fn measure(matcher: &mut ShapeMatcher, light: &Light, part: usize) -> Result<String> {
    let frame = load_gray(&light.frames[part])?;
    let mut rows = String::new();
    let still = (0.0, 0.0, 0.0);
    let warps = WARPS.iter().take(if light.warp { WARPS.len() } else { 0 });
    for (k, &w) in std::iter::once(&still).chain(warps).enumerate() {
        let motion = Motion::new(w, frame.width(), frame.height());
        let moved = (k > 0).then(|| motion.resample(&frame));
        let scene = moved.as_ref().unwrap_or(&frame);
        for taught in &light.taught {
            for pose in poses(matcher, taught, scene)? {
                use std::fmt::Write as _;
                let (bx, by) = motion.inverse(f64::from(pose.at.x), f64::from(pose.at.y));
                let deg = (f64::from(pose.deg) - w.0 + 540.0).rem_euclid(360.0) - 180.0;
                writeln!(
                    rows,
                    "{}\t{}\t{part}\t{}\t{}\t{}\t{bx:.4}\t{by:.4}\t{deg:.4}\t{:.5}\t{:.4}",
                    taught.part,
                    light.label,
                    k as i32 - 1,
                    pose.model,
                    pose.method,
                    pose.scale,
                    pose.score
                )?;
            }
        }
    }
    Ok(rows)
}

struct Pose {
    model: &'static str,
    method: &'static str,
    at: Point2f,
    deg: f32,
    scale: f32,
    score: f32,
}

fn poses(matcher: &mut ShapeMatcher, taught: &Taught, scene: &Image<u8>) -> Result<Vec<Pose>> {
    let mut out = Vec::new();
    for &(name, ref model) in &taught.models {
        for (method, refinement) in [
            ("single-fit", Refinement::SingleFit),
            ("least-squares", Refinement::LeastSquares),
        ] {
            let search = ShapeSearchConfig {
                refinement,
                ..Default::default()
            };
            if let Some(m) = matcher.find(scene.as_view(), model, &search)?.first() {
                out.push(Pose {
                    model: name,
                    method,
                    at: m.pose * taught.centre,
                    deg: m.angle().to_degrees(),
                    scale: m.scale(),
                    score: m.score,
                });
            }
        }
    }
    let view = corrmatch::ImageView::from_slice(scene.data(), scene.width(), scene.height())
        .map_err(|e| anyhow!("{e}"))?;
    if let Some(m) = taught.corr.best_match(view).map_err(|e| anyhow!("{e}"))? {
        // corrmatch reports the top left of the template, and the ROI's centre is its centre.
        let at = corr::corr_to_center(m.x, m.y, taught.size.0, taught.size.1);
        out.push(Pose {
            model: "all",
            method: "corrmatch",
            at,
            deg: m.angle_deg,
            scale: 1.0,
            score: m.score,
        });
        for &(name, ref body) in &taught.bodies {
            if let Some((at, deg, share)) = fit_body(scene, body, taught.centre, at, m.angle_deg) {
                out.push(Pose {
                    model: name,
                    method: "edge-fit",
                    at,
                    deg,
                    scale: 1.0,
                    score: share,
                });
            }
        }
    }
    Ok(out)
}

/// A polygon about the hull of some points: their extent in 72 directions.
struct Hull(Vec<(Vec2f, f32)>);

impl Hull {
    fn new(points: &Body) -> Self {
        let extent = |i: usize| {
            let (sn, cs) = (i as f32 * 5f32.to_radians()).sin_cos();
            let d = Vec2f::new(cs, sn);
            let most = points.iter().map(|(q, _)| d.dot(&q.coords));
            (d, most.fold(f32::MIN, f32::max))
        };
        Self((0..72).map(extent).collect())
    }

    /// Whether `p` lies more than `margin` outside.
    fn excludes(&self, p: Point2f, margin: f32) -> bool {
        self.0
            .iter()
            .any(|(d, most)| d.dot(&p.coords) > most + margin)
    }

    /// Whether `p` is on the body inside, up to 4 px outside the hull, or on the rest, at least
    /// 12 px outside.
    fn holds(&self, p: Point2f, inside: bool) -> bool {
        if inside {
            !self.excludes(p, 4.0)
        } else {
            self.excludes(p, 12.0)
        }
    }

    fn mask(&self, like: &Image<u8>, inside: bool) -> Image<u8> {
        let (w, h) = (like.width(), like.height());
        let keep = |i: usize| self.holds(Point2f::new((i % w) as f32, (i / w) as f32), inside);
        let data = (0..w * h).map(|i| 255 * u8::from(keep(i))).collect();
        Image::from_vec(w, h, data).expect("same size")
    }
}

/// The points on the `outline`, and those at least 12 px outside its hull.
fn split(points: &Body, outline: &Body, hull: &Hull) -> Vec<(&'static str, Body)> {
    let on = |(p, t): &(Point2f, Vec2f)| {
        outline
            .iter()
            .any(|(q, u)| (p - q).norm() < 2.0 && t.dot(u).abs() > 0.94)
    };
    let outside = |(p, _): &(Point2f, Vec2f)| hull.holds(*p, false);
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
    let across = Vec2f::new(-n.y, n.x);
    let grey = |t: f32, u: f32| grey(scene, p + t * n + u * across);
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

/// The grey level at `p`, interpolated between the four pixels about it.
fn grey(image: &Image<u8>, p: Point2f) -> f32 {
    let (x0, y0) = (p.x.floor(), p.y.floor());
    let at = |x: f32, y: f32| {
        let x = x.clamp(0.0, (image.width() - 1) as f32) as usize;
        let y = y.clamp(0.0, (image.height() - 1) as f32) as usize;
        f32::from(image.data()[y * image.width() + x])
    };
    let (a, b) = (p.x - x0, p.y - y0);
    (1.0 - b) * ((1.0 - a) * at(x0, y0) + a * at(x0 + 1.0, y0))
        + b * ((1.0 - a) * at(x0, y0 + 1.0) + a * at(x0 + 1.0, y0 + 1.0))
}
