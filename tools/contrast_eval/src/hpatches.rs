//! HPatches: do the points a threshold keeps in image 1 repeat in images 2 to 6?

use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use vision_metrology::{Image, Point2f, Vec2f};
use vm_primitives::{Edge2DConfig, Edge2DDetector, Edgel, Hysteresis};

use crate::{Variant, load, units};

/// A point repeats when an edge lies within this many px of where the homography puts it...
const REACH: f32 = 2.0;
/// ... and its direction agrees within 22.5 degrees.
const MIN_COS: f32 = 0.923_88;
/// The same test at places this far off gives the rate at which edges match by chance.
const OFF: [(f32, f32); 4] = [(15.0, 0.0), (-15.0, 0.0), (0.0, 15.0), (0.0, -15.0)];
pub const STEPS: usize = 90;
const RATIO: f32 = 1.1;

#[derive(Serialize)]
pub struct Row {
    sequence: String,
    kind: String,
    unit: &'static str,
    /// Lowest value of the grid; each next one is 1.1 times larger.
    first: f32,
    /// Level-0 points of image 1 kept, and their chance-corrected repeatability.
    points: Vec<usize>,
    repeat: Vec<f32>,
}

/// First value of each unit's grid, in the order of `units::NAMES`.
const FIRST: [f32; 9] = [3.0, 0.0007, 0.0007, 0.0007, 0.01, 0.01, 0.01, 0.1, 0.1];

fn homography(path: &Path) -> Result<[f64; 9]> {
    let v: Vec<f64> = std::fs::read_to_string(path)?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    v.try_into().ok().context("a homography has nine numbers")
}

fn map(h: &[f64; 9], p: Point2f) -> Point2f {
    let (x, y) = (f64::from(p.x), f64::from(p.y));
    let w = h[6] * x + h[7] * y + h[8];
    Point2f::new(
        ((h[0] * x + h[1] * y + h[2]) / w) as f32,
        ((h[3] * x + h[4] * y + h[5]) / w) as f32,
    )
}

/// Edgels by pixel, for the search around a projected point.
struct Index<'a> {
    w: usize,
    h: usize,
    cells: Vec<u32>,
    edgels: &'a [Edgel],
}

impl<'a> Index<'a> {
    fn new(w: usize, h: usize, edgels: &'a [Edgel]) -> Self {
        let mut cells = vec![u32::MAX; w * h];
        for (i, e) in edgels.iter().enumerate() {
            cells[e.idx.1 * w + e.idx.0] = i as u32;
        }
        Self {
            w,
            h,
            cells,
            edgels,
        }
    }

    /// Strongest edge near `p` pointing along `n`; 0 when there is none.
    fn strongest(&self, p: Point2f, n: Vec2f) -> f32 {
        let (cx, cy) = (p.x.round() as i64, p.y.round() as i64);
        let mut best = 0.0f32;
        for y in (cy - 3).max(0)..=(cy + 3).min(self.h as i64 - 1) {
            for x in (cx - 3).max(0)..=(cx + 3).min(self.w as i64 - 1) {
                let Some(e) = self
                    .edgels
                    .get(self.cells[y as usize * self.w + x as usize] as usize)
                else {
                    continue;
                };
                if (e.p - p).norm() <= REACH && e.n.dot(&n) >= MIN_COS {
                    best = best.max(e.strength);
                }
            }
        }
        best
    }
}

/// For one point: its strength in image 1, and in image k at the place it maps to and at
/// the four offset places.
type Pair = (f32, f32, [f32; 4]);

/// Repeatability for every unit and value. `scene_floor` fixes the threshold in images 2 to
/// 6, in Scharr units; without it they take the same value of the same unit.
pub fn sequence(
    dir: &Path,
    name: &str,
    variant: Variant,
    scene_floor: Option<f32>,
) -> Result<Vec<Row>> {
    let first = variant.apply(&load(&dir.join("1.ppm"))?);
    let (w, h) = (first.width(), first.height());
    // Teach on the central half of the frame, with the builder's own detector settings.
    let (x0, y0) = (w / 4, h / 4);
    let crop = first
        .as_view()
        .subview(x0, y0, w / 2, h / 2)
        .context("crop")?;
    let mut det = Edge2DDetector::new();
    let cfg = Edge2DConfig {
        smooth_kind: variant.smooth(),
        ..Default::default()
    };
    let taught: Vec<Edgel> = det
        .detect(crop, &cfg)?
        .into_iter()
        .filter(|e| {
            e.p.x > 2.0
                && e.p.y > 2.0
                && e.p.x < (w / 2) as f32 - 3.0
                && e.p.y < (h / 2) as f32 - 3.0
        })
        .collect();
    let u1 = units::measure(crop, variant.smooth());
    let all = Edge2DConfig {
        hysteresis: Hysteresis::Manual {
            low: 3.0,
            high: 3.0,
        },
        ..cfg
    };

    let mut views: Vec<([f32; 9], Vec<Pair>)> = Vec::new();
    for k in 2..=6 {
        let img: Image<u8> = variant.apply(&load(&dir.join(format!("{k}.ppm")))?);
        let hom = homography(&dir.join(format!("H_1_{k}")))?;
        let edgels = det.detect(&img, &all).unwrap();
        let index = Index::new(img.width(), img.height(), &edgels);
        let inside = |p: Point2f| {
            p.x > 20.0
                && p.y > 20.0
                && p.x < img.width() as f32 - 21.0
                && p.y < img.height() as f32 - 21.0
        };
        let pairs: Vec<Pair> = taught
            .iter()
            .filter_map(|e| {
                let p = Point2f::new(e.p.x + x0 as f32, e.p.y + y0 as f32);
                let q = map(&hom, p);
                if !inside(q) {
                    return None;
                }
                // The edge's tangent maps through H; the normal is perpendicular to it.
                let t = Vec2f::new(-e.n.y, e.n.x);
                let d = map(&hom, p + t) - map(&hom, p - t);
                let n = Vec2f::new(d.y, -d.x).normalize();
                let off = OFF.map(|(dx, dy)| index.strongest(Point2f::new(q.x + dx, q.y + dy), n));
                Some((e.strength, index.strongest(q, n), off))
            })
            .collect();
        // A view that shows less than half of the taught region is not compared.
        if 2 * pairs.len() >= taught.len() && !pairs.is_empty() {
            views.push((units::measure(&img, variant.smooth()), pairs));
        }
    }
    if views.len() < 3 {
        eprintln!("{name}: only {} views show the taught region", views.len());
        return Ok(vec![]);
    }

    Ok(units::NAMES
        .iter()
        .enumerate()
        .map(|(u, &unit)| {
            let (mut points, mut repeat) = (Vec::new(), Vec::new());
            for s in 0..STEPS {
                let f = FIRST[u] * RATIO.powi(s as i32);
                let t1 = f * u1[u];
                points.push(taught.iter().filter(|e| e.strength >= t1).count());
                let mut sum = 0.0;
                for (uk, pairs) in &views {
                    let tk = scene_floor.unwrap_or(f * uk[u]);
                    let (mut n, mut hit, mut chance) = (0.0f32, 0.0f32, 0.0f32);
                    for (_, sk, off) in pairs.iter().filter(|p| p.0 >= t1) {
                        // Strictly positive: a zero threshold still needs an edge.
                        n += 1.0;
                        hit += f32::from(*sk > 0.0 && *sk >= tk);
                        chance += off.iter().filter(|&&o| o > 0.0 && o >= tk).count() as f32 / 4.0;
                    }
                    if n > 0.0 && chance < n {
                        sum += (hit - chance) / (n - chance);
                    }
                }
                repeat.push(sum / views.len() as f32);
            }
            Row {
                sequence: name.into(),
                kind: name[..1].into(),
                unit,
                first: FIRST[u],
                points,
                repeat,
            }
        })
        .collect())
}
