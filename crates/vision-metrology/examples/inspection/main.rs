//! Offline instance benchmark. See tools/inspection/README.md.
#[allow(dead_code)]
#[path = "../gen_showcase/photo.rs"]
mod photo;
mod recipe;

use anyhow::{Result, ensure};
use clap::Parser;
use image::{Rgb, RgbImage};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashSet, fs, path::PathBuf, time::Instant};
use vision_metrology::prelude::*;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "tools/inspection/scenes.json")]
    manifest: PathBuf,
    #[arg(long, default_value = "docs/assets/sources")]
    images: PathBuf,
    #[arg(long, default_value = "target/inspection")]
    out: PathBuf,
    #[arg(long, default_value_t = 0.65)]
    score: f32,
    #[arg(long)]
    proposal: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Suite {
    version: u32,
    teaching: String,
    roi: [f32; 4],
    radius_px: f32,
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scene {
    image: String,
    size: [u32; 2],
    labels: String,
    taught: Option<usize>,
}

fn validate(scene: &Scene, labels: &[(Point2f, f32)], suite: &Suite) -> Result<()> {
    let [w, h] = scene.size;
    for &(p, deg) in labels {
        ensure!(
            (0.0..w as f32).contains(&p.x) && (0.0..h as f32).contains(&p.y) && deg.is_finite(),
            "invalid target in {}",
            scene.image
        );
    }
    ensure!(
        (scene.image == suite.teaching) == scene.taught.is_some(),
        "mark the taught target only on the teaching image"
    );
    if let Some(i) = scene.taught {
        let [x, y, w, h] = suite.roi;
        ensure!(
            labels
                .get(i)
                .is_some_and(|(p, _)| (x..x + w).contains(&p.x) && (y..y + h).contains(&p.y)),
            "taught label must be inside ROI"
        );
    }
    Ok(())
}

fn mark(rgb: &mut RgbImage, p: Point2f, color: [u8; 3], radius: i32) {
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if ((dx * dx + dy * dy) as f32).sqrt() < (radius - 2) as f32
                || dx * dx + dy * dy > radius * radius
            {
                continue;
            }
            if let Some(pixel) = rgb.get_pixel_mut_checked(
                (p.x.round() as i32 + dx) as u32,
                (p.y.round() as i32 + dy) as u32,
            ) {
                *pixel = Rgb(color);
            }
        }
    }
}

fn score(
    rgb: &mut RgbImage,
    found: &[ShapeMatch],
    labels: &[(Point2f, f32)],
    taught: Option<usize>,
    radius: f32,
) -> Value {
    let mut matched = vec![false; labels.len()];
    let mut detections = Vec::new();
    let mut extras = 0;
    for (m, owner) in found.iter().zip(recipe::owners(found, labels, radius)) {
        let mut row = json!({"xy":[m.position.x,m.position.y],"score":m.score,"scale":m.scale(),"angle_deg":m.angle().to_degrees(),"target":owner});
        if let Some(i) = owner {
            matched[i] = true;
            let (p, a) = labels[i];
            row["error_px"] = json!((p - m.position).norm());
            row["error_deg"] = json!((m.angle().to_degrees() - a + 180.).rem_euclid(360.) - 180.);
            if Some(i) != taught {
                mark(rgb, m.position, [0, 255, 90], 7);
            }
        } else {
            extras += 1;
            mark(rgb, m.position, [255, 150, 0], 11);
        }
        detections.push(row);
    }
    let mut missed = Vec::new();
    for (i, &(p, _)) in labels.iter().enumerate() {
        if Some(i) == taught {
            mark(rgb, p, [0, 190, 255], 9);
        } else if !matched[i] {
            missed.push(i);
            mark(rgb, p, [255, 0, 85], 9);
        }
    }
    let total = labels.len() - usize::from(taught.is_some());
    json!({"targets":total,"hits":total-missed.len(),"missed":missed,"extras":extras,
        "negative":labels.is_empty(),"taught":taught,"detections":detections})
}

fn main() -> Result<()> {
    let args = Args::parse();
    let suite: Suite = serde_json::from_slice(&fs::read(&args.manifest)?)?;
    ensure!(
        suite.version == 1
            && !suite.scenes.is_empty()
            && suite.radius_px > 0.
            && (0.0..=1.).contains(&args.score)
            && args
                .proposal
                .is_none_or(|v| (0.0..=args.score).contains(&v)),
        "invalid suite or score"
    );
    let source = photo::load(&args.images.join(&suite.teaching))?;
    let [x, y, width, height] = suite.roi;
    ensure!(
        x >= 0.
            && y >= 0.
            && width > 0.
            && height > 0.
            && x + width <= source.rgb.width() as f32
            && y + height <= source.rgb.height() as f32,
        "invalid teaching ROI"
    );
    let model = recipe::teach(
        &source.luma,
        Rect2f {
            x,
            y,
            width,
            height,
        },
    )?;
    let mut matcher = ShapeMatcher::new();
    let mut cfg = recipe::search();
    cfg.min_score = args.score;
    cfg.tuning.proposal_min_score = args.proposal;
    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    fs::create_dir_all(&args.out)?;
    for (index, scene) in suite.scenes.iter().enumerate() {
        ensure!(seen.insert(&scene.image), "duplicate scene {}", scene.image);
        let mut image = photo::load(&args.images.join(&scene.image))?;
        ensure!(
            image.rgb.dimensions() == scene.size.into(),
            "wrong dimensions for {}",
            scene.image
        );
        let labels = recipe::targets(&fs::read(
            args.manifest.parent().unwrap().join(&scene.labels),
        )?)?;
        validate(scene, &labels, &suite)?;
        let start = Instant::now();
        let found = matcher.find(&image.luma, &model, &cfg);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let mut row = score(
            &mut image.rgb,
            &found,
            &labels,
            scene.taught,
            suite.radius_px,
        );
        let overlay = format!("scene-{index}.png");
        image.rgb.save(args.out.join(&overlay))?;
        row["image"] = json!(scene.image);
        row["overlay"] = json!(overlay);
        row["search_ms"] = json!(elapsed);
        row["truncated"] = json!(matcher.truncated());
        rows.push(row);
    }
    let report = json!({"version":1,"teaching":suite.teaching,"roi":suite.roi,"radius_px":suite.radius_px,"min_score":args.score,"proposal_min_score":args.proposal,"scenes":rows});
    fs::write(
        args.out.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taught_instances_do_not_inflate_recall_or_hide_duplicates() {
        let mut rgb = RgbImage::new(40, 40);
        let hit = ShapeMatch {
            pose: Similarity2f::identity(),
            position: Point2f::new(10., 10.),
            score: 0.9,
            support: 12,
            level: 0,
        };
        let labels = [(hit.position, 0.), (Point2f::new(30., 10.), 0.)];
        let r = score(&mut rgb, &[hit.clone(), hit.clone()], &labels, Some(0), 5.);
        assert_eq!(r["targets"], 1);
        assert_eq!(r["hits"], 0);
        assert_eq!(r["missed"], json!([1]));
        assert_eq!(r["extras"], 1);
        let r = score(&mut rgb, &[hit], &[], None, 5.);
        assert_eq!(r["negative"], true);
        assert_eq!(r["extras"], 1);
    }

    #[test]
    fn wrong_teaching_index_is_rejected() {
        let mut suite: Suite =
            serde_json::from_str(include_str!("../../../../tools/inspection/scenes.json")).unwrap();
        let labels =
            recipe::targets(include_bytes!("../../../../tools/inspection/pads.json")).unwrap();
        validate(&suite.scenes[0], &labels, &suite).unwrap();
        for bad in [None, Some(0), Some(labels.len())] {
            suite.scenes[0].taught = bad;
            assert!(validate(&suite.scenes[0], &labels, &suite).is_err());
        }
    }
}
