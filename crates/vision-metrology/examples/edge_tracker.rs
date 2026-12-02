//! Example: follow one edge along a perturbed prior, past a gap beside a parallel edge.
//!
//! Renders a light S-shaped ribbon 60 px wide and follows one of its walls. The wall is
//! missing over a gap, and a thin stripe runs parallel to it 6 px outside, through the
//! gap. The prior is the true wall moved 4 px sideways with a 3 px bump in it.
//!
//! The tracker runs twice on the same image: with independent selection, where each
//! station takes its strongest edge, and with the coupled path, the default. In the gap
//! the first locks onto the stripe; the second calls those stations absent and bridges
//! the curve across them.
//!
//! The example checks its own result (the refined curve against the truth, the wrong
//! locks of each selection, the absent stations), prints the quality summary, and writes
//! an overlay:
//! - the prior, thin grey;
//! - the refined curve of the coupled path, green;
//! - its observed edges, yellow;
//! - its stations without an observation, red;
//! - the independent selection's wrong locks, orange.
//!
//! ```text
//! cargo run --release -p vision-metrology --example edge_tracker -- --out edge.png
//! ```

#[path = "common/overlay.rs"]
mod overlay;
#[path = "common/ribbon.rs"]
mod ribbon;

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use overlay::{GREEN, ORANGE, RED, YELLOW, blit, dot, line};
use ribbon::{P2, Ribbon, Scene, Stripe, Width};
use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    EdgeReject, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect, TrackedEdge,
};
use vision_metrology::{Image, Point2f};

#[derive(Parser, Debug)]
#[command(about = "Follow a synthetic edge from a perturbed prior and draw the result")]
struct Args {
    /// Where to write the overlay PNG.
    #[arg(long, default_value = "target/edge_tracker.png")]
    out: PathBuf,
}

const SIZE: (usize, usize) = (640, 400);
/// The tracked wall's distance from the ribbon's centreline along `+n`, px.
const WALL: f64 = 30.0;
/// The gap, in px of arc length along the ribbon.
const GAP: (f64, f64) = (290.0, 335.0);
const GREY: [u8; 3] = [105, 105, 105];

/// The scene: the ribbon, its truth, and the rendered `u8` image.
fn scene() -> (Ribbon, Image<u8>) {
    let ribbon = Ribbon::new(
        ribbon::Curve::s_bend(P2::new(80.0, 300.0), 0.0, 260.0, -0.9),
        Width::Const(2.0 * WALL),
    )
    .gap(GAP.0, GAP.1);
    let img = Scene::new(SIZE.0, SIZE.1, ribbon.clone(), 30.0, 160.0, 1.2)
        .gradient(P2::new(0.0, 0.0), P2::new(0.06, 0.04))
        // Its far edge falls along the scan, as the wall does, 9 px outside it.
        .parallel(Stripe {
            offset: WALL + 7.5,
            width: 3.0,
            contrast: 40.0,
        })
        .render()
        .noisy(2.0, 1)
        .to_u8();
    (ribbon, img)
}

/// The prior: the true wall from 10 px in from each end, a vertex every 8 px, moved 4 px
/// along the normal, with a 3 px Gaussian bump (σ 15 px of arc) at 30% of its length.
fn prior(ribbon: &Ribbon) -> Result<Curve> {
    let len = ribbon.length();
    let n = ((len - 20.0) / 8.0).ceil() as usize;
    let pts = (0..=n)
        .map(|k| {
            let s = 10.0 + (len - 20.0) * k as f64 / n as f64;
            let bump = 3.0 * (-(s - 0.3 * len).powi(2) / (2.0 * 15.0 * 15.0)).exp();
            (ribbon.curve.center(s) + ribbon.curve.normal(s) * (WALL + 4.0 + bump)).point()
        })
        .collect();
    Ok(Curve::open(pts)?)
}

/// The observations that are not the wall: further than 1.5 px from it, or more than 3 px
/// inside the gap.
fn wrong_locks(edge: &TrackedEdge, ribbon: &Ribbon) -> Vec<Point2f> {
    edge.stations
        .iter()
        .filter_map(|st| st.hit.ok())
        .filter(|h| {
            let (s, d) = ribbon.nearest(h.edge.p);
            (d - WALL).abs() > 1.5 || (s > GAP.0 + 3.0 && s < GAP.1 - 3.0)
        })
        .map(|h| h.edge.p)
        .collect()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (ribbon, img) = scene();
    let prior = prior(&ribbon)?;
    // The ribbon is brighter than its background, and the wall is on its `+n` side: along
    // a scan from `−n` to `+n` the wall falls.
    let cfg = EdgeTrackConfig {
        polarity: PolaritySelect::Falling,
        ..EdgeTrackConfig::default()
    };
    let mut tracker = EdgeTracker::new(cfg)?;
    let edge = tracker.track(&img, &prior, None)?;
    let mut independent = EdgeTracker::new(EdgeTrackConfig {
        selection: EdgeSelection::Independent,
        ..cfg
    })?;
    let baseline = independent.track(&img, &prior, None)?;

    // ── the quality summary ──
    let sum = &edge.summary;
    println!(
        "{} stations {:.2} px apart: {} observed (support {:.3}), longest gap {:.1} px",
        edge.stations.len(),
        edge.spacing,
        sum.n_observed,
        sum.support,
        sum.longest_gap
    );
    println!(
        "residual to the refined curve: rms {:.4} px, max {:.4} px; margin {:.3}",
        sum.residual_rms,
        sum.residual_max,
        sum.margin.context("no station observed the edge")?
    );
    let rejects: BTreeMap<&str, usize> =
        sum.rejects.iter().map(|&(r, n)| (r.as_str(), n)).collect();
    println!("not observed: {rejects:?}");

    // ── the checks, against the truth ──
    ensure!(
        sum.reject.is_none(),
        "the run was rejected: {:?}",
        sum.reject
    );
    ensure!(
        (0.8..0.95).contains(&sum.support),
        "support {}",
        sum.support
    );
    let mut curve_err = 0.0f64;
    let mut absent = 0;
    for (st, p) in edge.stations.iter().zip(edge.curve.points()) {
        let (s, d) = ribbon.nearest(*p);
        // The gap's ends are square cuts, whose pixels carry no truth.
        if (s - GAP.0).abs() > 10.0 && (s - GAP.1).abs() > 10.0 {
            curve_err = curve_err.max((d - WALL).abs());
        }
        if s > GAP.0 + 4.0 && s < GAP.1 - 4.0 {
            ensure!(st.hit.is_err(), "an observation in the gap at s = {s:.0}");
        }
        if st.hit == Err(EdgeReject::Absent) {
            absent += 1;
        }
    }
    let (ours, theirs) = (wrong_locks(&edge, &ribbon), wrong_locks(&baseline, &ribbon));
    println!(
        "against the truth: refined curve within {curve_err:.4} px, bridged gap included; \
         wrong locks: {} coupled, {} independent; {absent} stations called absent",
        ours.len(),
        theirs.len()
    );
    ensure!(curve_err < 0.3, "the refined curve is {curve_err} px off");
    ensure!(ours.is_empty(), "{} wrong locks with the path", ours.len());
    ensure!(theirs.len() >= 6, "{} wrong locks without it", theirs.len());
    ensure!(absent >= 6, "{absent} stations called absent");

    // ── the overlay ──
    let mut canvas = image::RgbImage::new(img.width() as u32, img.height() as u32);
    blit(&mut canvas, &img, 0);
    let mut polyline = |pts: &[Point2f], c: [u8; 3]| {
        for w in pts.windows(2) {
            line(&mut canvas, w[0].x, w[0].y, w[1].x, w[1].y, 0, c);
        }
    };
    polyline(prior.points(), GREY);
    polyline(edge.curve.points(), GREEN);
    for p in &theirs {
        dot(&mut canvas, p.x, p.y, 0, ORANGE);
    }
    for st in &edge.stations {
        match st.hit {
            Ok(hit) => dot(&mut canvas, hit.edge.p.x, hit.edge.p.y, 0, YELLOW),
            Err(_) => dot(&mut canvas, st.point.x, st.point.y, 0, RED),
        }
    }
    println!(
        "legend: prior grey, refined curve green, observed edges yellow, stations without \
         an observation red, the independent selection's wrong locks orange"
    );
    if let Some(dir) = args.out.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    canvas
        .save(&args.out)
        .with_context(|| format!("writing {}", args.out.display()))?;
    println!("overlay -> {}", args.out.display());
    Ok(())
}
