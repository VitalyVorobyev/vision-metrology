//! The laser extractor with its default settings on scan lines with and without a stripe,
//! against what release 0.4.4 found on the same scenes.
//!
//! Three rules hold for every scene:
//! - no more false or wrong lines than 0.4.4;
//! - without a stripe, at most 1 % false lines ([`Rule::Empty`]);
//! - at most 0.5 % of the lines that 0.4.4 finds of a good stripe are lost ([`Rule::Good`]).
//!
//! `the_scenes` checks them on few lines with a margin for sampling. The ignored test has
//! none, on 10,000 lines a scene and pixel type.

#[path = "support/laser_scenes.rs"]
mod laser_scenes;

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use laser_scenes::{Rule, Scene, scenes};
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};
use vision_metrology::{Image, Pixel};

/// Scan lines per image.
const LINES: usize = 200;
/// Lines behind each figure of 0.4.4.
const REFERENCE_LINES: f64 = 10_000.0;

/// Lines with the right centre and with a wrong one.
#[derive(Debug, Clone, Copy, Default)]
struct Count {
    right: usize,
    wrong: usize,
}

/// The counts of 0.4.4 per scene, for `u8`, `u16` and `f32`.
fn reference() -> HashMap<&'static str, [Count; 3]> {
    include_str!("fixtures/laser_scenes_0_4_4.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut fields = l.split("; ");
            let name = fields.next().expect("a name");
            let counts = std::array::from_fn(|_| {
                let (right, wrong) = fields
                    .next()
                    .and_then(|f| f.split_once(", "))
                    .expect("a pair");
                Count {
                    right: right.parse().expect("a count"),
                    wrong: wrong.parse().expect("a count"),
                }
            });
            (name, counts)
        })
        .collect()
}

fn count<P: Pixel>(scene: &Scene, grey: &[f64], gain: f64) -> Count {
    let pixels = grey.iter().map(|v| P::from_f32_sat((v * gain) as f32));
    let img = Image::from_vec(scene.width, LINES, pixels.collect()).expect("a valid image");
    let cfg = LaserExtractConfig {
        max_width: scene.max_width,
        ..Default::default()
    };
    let line = LaserExtractor::new().extract_line(&img, 0..LINES, &cfg, None);
    let mut n = Count::default();
    for s in line
        .expect("a valid config")
        .samples
        .iter()
        .filter(|s| s.valid)
    {
        let truth = (scene.truth)(s.scan_i).unwrap_or(f64::NEG_INFINITY);
        if (f64::from(s.center) - truth).abs() < 1.0 {
            n.right += 1;
        } else {
            n.wrong += 1;
        }
    }
    n
}

/// Image `seed` of `scene`, clipped to an 8-bit range, as pixel type `kind`.
fn run(scene: &Scene, kind: usize, seed: u64) -> Count {
    let mut grey = scene.image(LINES, seed);
    grey.iter_mut().for_each(|v| *v = v.clamp(0.0, 255.0));
    match kind {
        0 => count::<u8>(scene, &grey, 1.0),
        1 => count::<u16>(scene, &grey, 200.0),
        _ => count::<f32>(scene, &grey, 1.0 / 255.0),
    }
}

/// Run `images` images of every scene for each of `kinds`, and check the rules with `sigmas`
/// standard deviations of sampling noise to spare. Returns the mean share of false lines, in
/// percent, on the scenes that must have none.
fn check(images: u64, kinds: &[usize], sigmas: f64) -> f64 {
    let reference = reference();
    let scenes = scenes();
    assert_eq!(
        scenes.len(),
        reference.len(),
        "scenes without a figure of 0.4.4"
    );
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    let empty = Mutex::new((0.0, 0));
    let work = || {
        while let Some(scene) = scenes.get(next.fetch_add(1, Ordering::Relaxed)) {
            let old = reference[scene.name.as_str()];
            let striped = (0..LINES).filter(|&y| (scene.truth)(y).is_some()).count();
            for &kind in kinds {
                let mut new = Count::default();
                for seed in 1..=images {
                    let n = run(scene, kind, seed);
                    new.right += n.right;
                    new.wrong += n.wrong;
                }
                let lines = (images as usize * LINES) as f64;
                let old_wrong = old[kind].wrong as f64 / REFERENCE_LINES;
                let wrong = new.wrong as f64 / lines;
                // A false line often brings the next one along: three count as one.
                let spread = |p: f64| sigmas * (3.0 * p.max(1e-3) * (1.0 - p) / lines).sqrt();
                let mut broken = Vec::new();
                if wrong > old_wrong + spread(old_wrong) {
                    broken.push("more wrong lines than 0.4.4");
                }
                if scene.rule == Rule::Empty {
                    let mut empty = empty.lock().expect("no panic");
                    *empty = (empty.0 + 100.0 * wrong, empty.1 + 1);
                    if wrong > 0.01 + spread(0.01) {
                        broken.push("more than 1 % false lines");
                    }
                }
                let share = striped.max(1) as f64 / LINES as f64;
                let old_right = old[kind].right as f64 / (REFERENCE_LINES * share);
                let right = new.right as f64 / (lines * share);
                if scene.rule == Rule::Good
                    && old_right >= 0.98
                    && right < old_right - 0.005 - spread(0.005)
                {
                    broken.push("a good stripe is lost");
                }
                if !broken.is_empty() {
                    failures.lock().expect("no panic").push(format!(
                        "{} (type {kind}): {}; right {:.1} %, was {:.1}; wrong {:.2} %, was {:.2}",
                        scene.name,
                        broken.join(", "),
                        100.0 * right,
                        100.0 * old_right,
                        100.0 * wrong,
                        100.0 * old_wrong
                    ));
                }
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get().min(4)) {
            s.spawn(work);
        }
    });
    let failures = failures.into_inner().expect("no panic");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let (sum, n) = empty.into_inner().expect("no panic");
    sum / f64::from(n)
}

#[test]
fn the_scenes() {
    // Every scene in each pixel type, and the false lines of all the empty ones together.
    let mean = check(2, &[0, 1, 2], 4.0);
    assert!(mean < 0.15, "{mean:.3} % false lines");
}

/// The rules as they are, without a margin but the reference's own.
///
/// ```bash
/// cargo test --release -p vision-metrology --test laser_scenes -- --ignored
/// ```
#[test]
#[ignore = "10,000 lines per scene and pixel type take minutes"]
fn the_scenes_on_10_000_lines() {
    let mean = check(50, &[0, 1, 2], 2.0);
    assert!(mean < 0.1, "{mean:.3} % false lines");
}
