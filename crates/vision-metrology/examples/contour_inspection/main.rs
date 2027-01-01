//! Ordered boundary probes on photographs. See tools/inspection/README.md.
#[allow(dead_code)]
#[path = "../gen_showcase/photo.rs"]
mod photo;
mod recipe;
mod support;

use anyhow::{Result, ensure};
use clap::Parser;
use image::Rgb;
use serde_json::json;
use std::{fs, path::PathBuf, time::Instant};
use vision_metrology::prelude::*;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "tools/inspection/contours.json")]
    manifest: PathBuf,
    #[arg(long, default_value = "docs/assets/sources")]
    images: PathBuf,
    #[arg(long, default_value = "target/contours")]
    out: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let scenes: Vec<support::Scene> = serde_json::from_slice(&fs::read(args.manifest)?)?;
    ensure!(!scenes.is_empty(), "no scenes");
    let mut detector = Edge2DDetector::new();
    let mut rows = Vec::new();
    fs::create_dir_all(&args.out)?;
    for (i, scene) in scenes.iter().enumerate() {
        let photo = photo::load(&args.images.join(&scene.image))?;
        ensure!(
            photo.rgb.dimensions() == scene.size.into() && !scene.probes.is_empty(),
            "check {}",
            scene.image
        );
        let start = Instant::now();
        let edges = detector.detect(&photo.luma, &Edge2DConfig::default())?;
        let graph = recipe::trace_graph(&photo.luma, &edges);
        let chains = graph.chains(&ChainConfig::default())?;
        let fits = recipe::trace_segments(&graph).fitted;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let stages = support::Stages::new(photo.luma.height(), &edges, &graph, &chains, &fits);
        let mut overlays = [(); 4].map(|()| photo.rgb.clone());
        let mut probes = Vec::new();
        for probe in &scene.probes {
            let (points, closed) = probe.points(scene.size)?;
            let scores = stages.score(&points, closed, probe.empty);
            for (canvas, score) in overlays.iter_mut().zip(&scores) {
                for (i, (p, &hit)) in points.iter().zip(&score.hits).enumerate() {
                    let color = if hit == probe.empty {
                        [255, 0, 85]
                    } else if probe.empty {
                        [0, 180, 255]
                    } else if !score.best_chain.is_empty()
                        && score.best_chain.binary_search(&i).is_err()
                    {
                        [255, 170, 0]
                    } else {
                        [0, 255, 90]
                    };
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(pixel) = canvas.get_pixel_mut_checked(
                                (p.x.round() as i32 + dx) as u32,
                                (p.y.round() as i32 + dy) as u32,
                            ) {
                                *pixel = Rgb(color);
                            }
                        }
                    }
                }
            }
            let [raw, graph, chains, fitted] = scores;
            probes.push(
                json!({"name":probe.name,"samples":points.len(),"empty":probe.empty,
                "edgels":raw,"graph":graph,"chains":chains,"fitted":fitted}),
            );
        }
        for (name, canvas) in ["edgels", "graph", "chains", "fitted"]
            .into_iter()
            .zip(overlays)
        {
            canvas.save(args.out.join(format!("{i}-{name}.png")))?;
        }
        rows.push(json!({"image":scene.image,"pipeline_ms":ms,"probes":probes}));
    }
    fs::write(
        args.out.join("report.json"),
        serde_json::to_vec_pretty(&json!({"version":1,"radius_px":2.5,"scenes":rows}))?,
    )?;
    Ok(())
}
