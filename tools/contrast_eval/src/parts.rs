//! Parts: teach on one image, find in others, with an independent check of the pose.

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use vision_metrology::matching::{
    Contrast, Refinement, ShapeMatch, ShapeMatcher, ShapeModel, ShapeModelBuilder,
    ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::{Image, Pixel, Point2f, PreSmooth, Rect2f, Similarity2f, SmoothKind};

use crate::{Variant, load, side, units};

/// The neutral manifest. `set` and `light` are opaque labels; `part` keys the split.
#[derive(Deserialize)]
pub struct Manifest {
    pub conditions: Vec<Condition>,
}

#[derive(Deserialize)]
pub struct Condition {
    pub set: String,
    pub light: String,
    /// `x, y, width, height` of the taught region in the first frame.
    pub roi: [f32; 4],
    pub frames: Vec<Frame>,
}

#[derive(Deserialize)]
pub struct Frame {
    pub part: String,
    pub path: PathBuf,
}

/// Images used per condition, and the images each model is searched in.
const CAP: [(&str, usize); 2] = [("dev", 8), ("test", 16)];
const PROBES: usize = 5;
/// A pose is accepted as truth, and an extra match as a real part, from this ZNCC.
const MIN_ZNCC: f64 = 0.8;
/// Right pose: within these of the truth.
const MAX_SHIFT: f32 = 3.0;
const MAX_TURN: f32 = 1.0;
/// A threshold works from this median score and this many level-0 points.
pub const MIN_SCORE: f32 = 0.9;
pub const MIN_POINTS: usize = 64;

/// One taught image: its units, and what every threshold of the grid gives.
#[derive(Serialize)]
pub struct Row {
    set: String,
    light: String,
    part: usize,
    split: &'static str,
    probes: usize,
    grid: Vec<f32>,
    unit_teach: Vec<f32>,
    unit_scene: Vec<f32>,
    /// Per teaching threshold: level-0 points, probes found right, median score.
    points: Vec<usize>,
    teach_right: Vec<usize>,
    teach_score: Vec<f32>,
    /// Per scene threshold, for this image as the scene of a model taught elsewhere.
    find_right: Vec<bool>,
    find_score: Vec<f32>,
}

/// An image whose pose against the condition's first frame is known.
struct Known {
    img: Image<u8>,
    pose: Similarity2f,
}

/// ZNCC of the reference ROI against `scene` through `pose`, by bilinear sampling.
fn zncc(reference: &Image<u8>, roi: Rect2f, scene: &Image<u8>, pose: &Similarity2f) -> f64 {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let v = scene.as_view();
    for y in (roi.y as usize..(roi.y + roi.height) as usize).step_by(2) {
        for x in (roi.x as usize..(roi.x + roi.width) as usize).step_by(2) {
            let q = pose * Point2f::new(x as f32, y as f32);
            let (fx, fy) = (q.x.floor(), q.y.floor());
            if fx < 0.0 || fy < 0.0 {
                continue;
            }
            let (ix, iy) = (fx as usize, fy as usize);
            if ix + 1 >= scene.width() || iy + 1 >= scene.height() {
                continue;
            }
            let (u, w) = (f64::from(q.x - fx), f64::from(q.y - fy));
            let (r0, r1) = (v.row(iy), v.row(iy + 1));
            let mix = |r: &[u8]| (1.0 - u) * f64::from(r[ix]) + u * f64::from(r[ix + 1]);
            let b = (1.0 - w) * mix(r0) + w * mix(r1);
            let a = f64::from(reference.as_view().row(y)[x]);
            n += 1.0;
            sa += a;
            sb += b;
            saa += a * a;
            sbb += b * b;
            sab += a * b;
        }
    }
    let area = f64::from(roi.width * roi.height) / 4.0;
    let (va, vb) = (saa - sa * sa / n, sbb - sb * sb / n);
    if n < 0.8 * area || va <= 0.0 || vb <= 0.0 {
        return -1.0;
    }
    (sab - sa * sb / n) / (va * vb).sqrt()
}

/// Truth: the pose with the best ZNCC among those of several reference models, so no
/// single contrast setting decides it. `None` when none reaches `MIN_ZNCC`.
fn locate(
    reference: &Image<u8>,
    roi: Rect2f,
    models: &[ShapeModel],
    img: Image<u8>,
) -> Option<Known> {
    let cfg = ShapeSearchConfig {
        min_score: Some(0.3),
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let mut matcher = ShapeMatcher::new();
    models
        .iter()
        .filter_map(|m| {
            let found = matcher.find(&img, m, &cfg).expect("a valid search");
            found.first().map(|f| f.pose)
        })
        .map(|pose| (zncc(reference, roi, &img, &pose), pose))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|(z, _)| *z >= MIN_ZNCC)
        .map(|(_, pose)| Known { img, pose })
}

/// The reference ROI carried by `pose`: its bounding rectangle and its mask.
fn region(roi: Rect2f, pose: &Similarity2f, w: usize, h: usize) -> (Rect2f, Image<u8>) {
    let corner =
        |u: f32, v: f32| pose * Point2f::new(roi.x + u * roi.width, roi.y + v * roi.height);
    let c = [
        corner(0.0, 0.0),
        corner(1.0, 0.0),
        corner(1.0, 1.0),
        corner(0.0, 1.0),
    ];
    let fold = |f: fn(f32, f32) -> f32, g: fn(&Point2f) -> f32| c.iter().map(g).reduce(f).unwrap();
    let x0 = fold(f32::min, |p| p.x).max(0.0);
    let y0 = fold(f32::min, |p| p.y).max(0.0);
    let x1 = fold(f32::max, |p| p.x).min(w as f32);
    let y1 = fold(f32::max, |p| p.y).min(h as f32);
    let back = pose.inverse();
    let mask = Image::from_fn(w, h, |x, y| {
        let p = back * Point2f::new(x as f32, y as f32);
        u8::from(
            p.x >= roi.x && p.y >= roi.y && p.x <= roi.x + roi.width && p.y <= roi.y + roi.height,
        )
    });
    (
        Rect2f {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        },
        mask,
    )
}

struct Group<'a, P: Pixel + Sync> {
    reference: &'a Image<u8>,
    roi: Rect2f,
    known: &'a [Known],
    /// The variant's images, and what one grey level of the original is worth in them.
    imgs: Vec<Image<P>>,
    level: f32,
    variant: Variant,
}

impl<P: Pixel + Sync> Group<'_, P> {
    fn teach(&self, i: usize, floor: f32) -> Option<ShapeModel> {
        let k = &self.known[i];
        let (rect, mask) = region(self.roi, &k.pose, k.img.width(), k.img.height());
        let mut cfg = ShapeModelConfig {
            min_contrast: Contrast::Raw(floor),
            ..Default::default()
        };
        cfg.tuning.edge.smooth_kind = self.variant.smooth();
        if matches!(self.variant, Variant::PyramidSmooth) {
            cfg.tuning.pre_smooth = PreSmooth::Binomial121;
        }
        ShapeModelBuilder::new()
            .build_with_mask(&self.imgs[i], rect, Some(&mask.as_view()), &cfg)
            .ok()
    }

    /// Search image `j` with the model of image `i`: right pose and count, and the score.
    fn find(
        &self,
        m: &mut ShapeMatcher,
        model: &ShapeModel,
        i: usize,
        j: usize,
        floor: f32,
    ) -> (bool, f32) {
        let cfg = ShapeSearchConfig {
            max_matches: std::num::NonZeroUsize::new(5),
            min_contrast: Contrast::Raw(floor),
            ..Default::default()
        };
        let found = m.find(&self.imgs[j], model, &cfg).expect("a valid search");
        let (from, to) = (&self.known[i].pose, &self.known[j].pose);
        let c = Point2f::new(
            self.roi.x + 0.5 * self.roi.width,
            self.roi.y + 0.5 * self.roi.height,
        );
        let hit = |f: &ShapeMatch| {
            let p = f.pose * from;
            let turn = p
                .isometry
                .rotation
                .angle_to(&to.isometry.rotation)
                .abs()
                .to_degrees();
            (p * c - to * c).norm() <= MAX_SHIFT && turn <= MAX_TURN
        };
        let Some(right) = found.iter().find(|f| hit(f)) else {
            return (false, 0.0);
        };
        // Another real part in the frame is not a false match.
        let extra = found.iter().any(|f| {
            !std::ptr::eq(f, right)
                && zncc(
                    self.reference,
                    self.roi,
                    &self.known[j].img,
                    &(f.pose * from),
                ) < MIN_ZNCC
        });
        (!extra, right.score)
    }

    /// The teaching side of image `i`, and the threshold in the middle of its range.
    fn teach_sweep(&self, i: usize, grid: &[f32], row: &mut Row) {
        let n = self.known.len();
        let mut m = ShapeMatcher::new();
        for &t in grid {
            let Some(model) = self.teach(i, t) else {
                row.points.push(0);
                row.teach_right.push(0);
                row.teach_score.push(0.0);
                continue;
            };
            let found: Vec<(bool, f32)> = (1..=row.probes)
                .map(|d| self.find(&mut m, &model, i, (i + d) % n, 10.0 * self.level))
                .collect();
            let mut s: Vec<f32> = found.iter().map(|f| f.1).collect();
            s.sort_by(f32::total_cmp);
            row.points.push(model.point_count(0));
            row.teach_right.push(found.iter().filter(|f| f.0).count());
            row.teach_score.push(s[s.len() / 2]);
        }
    }

    fn find_sweep(&self, i: usize, j: usize, floor: f32, grid: &[f32], row: &mut Row) {
        let Some(model) = self.teach(i, floor) else {
            return;
        };
        let mut m = ShapeMatcher::new();
        for &t in grid {
            let (right, score) = self.find(&mut m, &model, i, j, t);
            row.find_right.push(right);
            row.find_score.push(score);
        }
    }

    fn run(&self, c: &Condition, split: &'static str, workers: usize) -> Vec<Row> {
        let grid: Vec<f32> = std::iter::once(0.0)
            .chain((0..34).map(|k| 10.0 * 1.2f32.powi(k)))
            .map(|t| t * self.level)
            .collect();
        let n = self.known.len();
        let idx: Vec<usize> = (0..n).collect();
        let mut rows = crate::parallel(&idx, workers, |&i| {
            let k = &self.known[i];
            let (rect, _) = region(self.roi, &k.pose, k.img.width(), k.img.height());
            // The library measures the ROI with its 8 px margin, aligned down to 16.
            let img = self.imgs[i].as_view();
            let (x0, y0) = (
                (rect.x as usize).saturating_sub(8) / 16 * 16,
                (rect.y as usize).saturating_sub(8) / 16 * 16,
            );
            let x1 = ((rect.x + rect.width).ceil() as usize + 8).min(img.width());
            let y1 = ((rect.y + rect.height).ceil() as usize + 8).min(img.height());
            let crop = img
                .subview(x0, y0, x1 - x0, y1 - y0)
                .expect("crop inside the image");
            let mut row = Row {
                set: c.set.clone(),
                light: c.light.clone(),
                part: i,
                split,
                probes: PROBES.min(n - 1),
                unit_teach: units::measure(crop, self.variant.smooth()).to_vec(),
                unit_scene: units::measure(img, self.variant.smooth()).to_vec(),
                grid: grid.clone(),
                points: vec![],
                teach_right: vec![],
                teach_score: vec![],
                find_right: vec![],
                find_score: vec![],
            };
            self.teach_sweep(i, &grid, &mut row);
            row
        });
        // The middle of the teaching range of each image, where it has one.
        let middle: Vec<Option<f32>> = rows
            .iter()
            .map(|r| {
                let ok: Vec<f32> = (0..grid.len())
                    .filter(|&g| {
                        r.teach_right[g] == r.probes
                            && r.teach_score[g] >= MIN_SCORE
                            && r.points[g] >= MIN_POINTS
                    })
                    .map(|g| grid[g])
                    .collect();
                ok.get(ok.len() / 2).copied()
            })
            .collect();
        let found = crate::parallel(&idx, workers, |&j| {
            let mut out = Row {
                find_right: vec![],
                find_score: vec![],
                ..empty()
            };
            if let Some((i, t)) = (1..n)
                .map(|d| (j + d) % n)
                .find_map(|i| middle[i].map(|t| (i, t)))
            {
                self.find_sweep(i, j, t, &grid, &mut out);
            }
            out
        });
        for (r, f) in rows.iter_mut().zip(found) {
            r.find_right = f.find_right;
            r.find_score = f.find_score;
        }
        rows
    }
}

fn empty() -> Row {
    Row {
        set: String::new(),
        light: String::new(),
        part: 0,
        split: "",
        probes: 0,
        grid: vec![],
        unit_teach: vec![],
        unit_scene: vec![],
        points: vec![],
        teach_right: vec![],
        teach_score: vec![],
        find_right: vec![],
        find_score: vec![],
    }
}

pub fn run(
    manifest: &Manifest,
    split: &'static str,
    variant: Variant,
    cap: Option<usize>,
    workers: usize,
) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    for c in &manifest.conditions {
        let roi = Rect2f {
            x: c.roi[0],
            y: c.roi[1],
            width: c.roi[2],
            height: c.roi[3],
        };
        let reference = load(&c.frames.first().context("condition without frames")?.path)?;
        let models: Vec<ShapeModel> = [0.0, 100.0, 200.0, 400.0, 800.0, 1200.0]
            .iter()
            .filter_map(|&t| {
                let cfg = ShapeModelConfig {
                    min_contrast: Contrast::Raw(t),
                    ..Default::default()
                };
                ShapeModelBuilder::new().build(&reference, roi, &cfg).ok()
            })
            .collect();
        let mut frames: Vec<&Frame> = c.frames.iter().filter(|f| side(&f.part) == split).collect();
        frames.sort_by_key(|f| crate::hash(&f.part));
        let cap = cap.unwrap_or(CAP.iter().find(|x| x.0 == split).expect("split").1);
        let offered = frames.len();
        let located: Vec<Option<Known>> = crate::parallel(&frames, workers, |f| {
            load(&f.path)
                .ok()
                .and_then(|img| locate(&reference, roi, &models, img))
        });
        let with_pose = located.iter().flatten().count();
        let known: Vec<Known> = located.into_iter().flatten().take(cap).collect();
        eprintln!(
            "{}{} {split}: {offered} images, {with_pose} with a verified pose, {} used",
            c.set,
            c.light,
            known.len()
        );
        if known.len() < 4 {
            continue;
        }
        let src: Vec<Image<u8>> = known.iter().map(|k| variant.apply(&k.img)).collect();
        let g = |level| (level, &reference, roi, &known);
        macro_rules! go {
            ($imgs:expr, $level:expr) => {{
                let (level, reference, roi, known) = g($level);
                Group {
                    reference,
                    roi,
                    known,
                    imgs: $imgs,
                    level,
                    variant,
                }
                .run(c, split, workers)
            }};
        }
        rows.extend(match variant {
            Variant::U16 => {
                let f = |i: &Image<u8>| {
                    Image::from_vec(
                        i.width(),
                        i.height(),
                        i.data().iter().map(|&v| u16::from(v) * 257).collect(),
                    )
                    .unwrap()
                };
                go!(src.iter().map(f).collect::<Vec<Image<u16>>>(), 257.0)
            }
            Variant::F32 => {
                let f = |i: &Image<u8>| {
                    Image::from_vec(
                        i.width(),
                        i.height(),
                        i.data().iter().map(|&v| f32::from(v) / 255.0).collect(),
                    )
                    .unwrap()
                };
                go!(src.iter().map(f).collect::<Vec<Image<f32>>>(), 1.0 / 255.0)
            }
            _ => go!(src, 1.0),
        });
    }
    Ok(rows)
}

/// The smoothing the matcher must use with a variant is the model's own.
impl Variant {
    pub fn smooth(self) -> SmoothKind {
        if matches!(self, Variant::NoSmooth) {
            SmoothKind::None
        } else {
            SmoothKind::Binomial3
        }
    }
}
