//! The laser extractor on scan lines with and without a stripe, against what release 0.4.4
//! found on the same scenes.
//!
//! With `min_lead` at 3 three rules hold for the scenes, but for those in [`LOST`]:
//! - no more false or wrong lines than 0.4.4;
//! - of a strong stripe at least 99.5 % of the lines that 0.4.4 finds ([`Rule::Strong`]);
//! - at most 1 % false lines on even noise ([`Rule::Noise`]).
//!
//! With the default settings noise passes for a stripe, as in 0.4.4. The first rule is asked of
//! strong stripes only, then, and the third of none. [`LOST_BY_DEFAULT`] and [`WRONG_BY_DEFAULT`]
//! fail as well.
//!
//! `the_scenes` checks them on few lines, each scene in one pixel type, with a margin for
//! sampling. The ignored test has
//! none but the reference's own, on the 10,000 lines per scene and pixel type that the
//! reference is from. `tools/laser-reference` writes the reference.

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

/// Scenes that are worse than with 0.4.4, whatever `min_lead` is: known failures.
const LOST: [&str; 6] = [
    // The step swallows one flank. 0.4.4 is within 1 px on 4 % of the lines, by chance.
    "stripe 20x beside a parallel step 60 at 3",
    // The centre is off by about 1 px, and by more on 97 % of the lines.
    "stripe 20x beside a parallel step -60 at 5",
    // A brighter band is followed for 60 lines. When it ends the stripe is 8.1 px away, which
    // is beyond `max_jump_px`, so 6 lines are lost.
    "stripe of 60 on 40 px, 60 lines with bands of 150",
    // The edge of the soft flank is anywhere along it. 1 to 2 % more centres are off by over
    // 1 px.
    "stripe 12x, 8 px, flanks 1 and 3.5",
    "stripe 12x, 12 px, flanks 1 and 3.5",
    // Line 0 has a dot brighter than the stripe. In one image of 50 noise beside it is
    // followed for some lines, which 0.4.4 leaves sooner.
    "stripe of 60 on 12, noise 1, 20 dots on line 0",
];

/// The same with the default settings alone, in one pixel type at least. Noise, the edge of the
/// step or a dot is followed where the stripe has a gap, and the stripe is searched for only 6
/// lines after that is lost.
const LOST_BY_DEFAULT: [&str; 19] = [
    "stripe of 20 on 20, noise 2, gaps of 1",
    "stripe of 20 on 20, noise 2, gaps of 10",
    "stripe of 20 on 20, noise 2, gaps of 30",
    "stripe of 20 on 20, noise 2, gaps of 100",
    "stripe of 40 on 20, noise 2, gaps of 1",
    "stripe of 40 on 20, noise 2, gaps of 3",
    "stripe of 40 on 20, noise 2, gaps of 10",
    "stripe of 40 on 20, noise 2, gaps of 30",
    "stripe of 40 on 20, noise 2, gaps of 100",
    "stripe of 40 on 20, noise 2, gaps of 1, hot pixels",
    "stripe of 40 on 20, noise 2, gaps of 10, hot pixels",
    "stripe of 40 on 20, noise 2, gaps of 30, hot pixels",
    "stripe 20x, gaps of 10, parallel step -60 at 10",
    "stripe 20x, gaps of 100, parallel step -60 at 10",
    "stripe 20x, gaps of 100, parallel step -60 at 20",
    "stripe of 60 on 0, noise 0, 80 dots on line 0",
    "stripe of 120 on 0, noise 0, 80 dots on line 0",
    "stripe of 60 on -1, noise 1, 80 dots on line 0",
    "stripe of 120 on -1, noise 1, 80 dots on line 0",
];

/// Scenes with a strong stripe and more wrong lines than 0.4.4 with the default settings alone.
/// The edge of the step is followed where the stripe has a gap, though far more lines are right,
/// too. Of the dots one in 50 images starts a track beside the stripe.
const WRONG_BY_DEFAULT: [&str; 5] = [
    "stripe 20x, gaps of 10, parallel step 60 at 10",
    "stripe 20x, gaps of 100, parallel step 60 at 10",
    "stripe 20x, gaps of 100, parallel step 60 at 20",
    "stripe of 60 on 12, noise 1, 40 dots on line 0",
    "stripe of 60 on 12, noise 1, 80 dots on line 0",
];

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

fn count<P: Pixel>(scene: &Scene, grey: &[f64], gain: f64, min_lead: f32) -> Count {
    let pixels = grey.iter().map(|v| P::from_f32_sat((v * gain) as f32));
    let img = Image::from_vec(scene.width, LINES, pixels.collect()).expect("a valid image");
    let mut cfg = LaserExtractConfig {
        max_width: scene.max_width,
        ..Default::default()
    };
    cfg.tuning.min_lead = min_lead;
    let line = LaserExtractor::new().extract_line(&img, 0..LINES, &cfg, None);
    let mut n = Count::default();
    for s in line.expect("a valid config").samples {
        let Some(stripe) = s.stripe.filter(|_| !scene.bad.contains(&s.scan_i)) else {
            continue;
        };
        if scene.is_right(s.scan_i, stripe.center) {
            n.right += 1;
        } else {
            n.wrong += 1;
        }
    }
    n
}

/// Image `seed` of `scene`, clipped to an 8-bit range, as pixel type `kind`.
fn run(scene: &Scene, kind: usize, seed: u64, min_lead: f32) -> Count {
    let mut grey = scene.image(LINES, seed);
    grey.iter_mut().for_each(|v| *v = v.clamp(0.0, 255.0));
    match kind {
        0 => count::<u8>(scene, &grey, 1.0, min_lead),
        1 => count::<u16>(scene, &grey, 200.0, min_lead),
        _ => count::<f32>(scene, &grey, 1.0 / 255.0, min_lead),
    }
}

/// Run `images` images of every scene in each pixel type, and check the rules with `sigmas`
/// standard deviations of sampling noise to spare.
fn check(min_lead: f32, images: u64, sigmas: f64) {
    let reference = reference();
    let scenes = scenes();
    assert_eq!(
        scenes.len(),
        reference.len(),
        "scenes without a figure of 0.4.4"
    );
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(scene) = scenes.get(i) else { break };
            let name = scene.name.as_str();
            if LOST.contains(&name) || min_lead == 0.0 && LOST_BY_DEFAULT.contains(&name) {
                continue;
            }
            // `input_tests.rs` compares the pixel types, so the short run draws each scene in one.
            let all = images as usize * LINES >= REFERENCE_LINES as usize;
            let kinds = reference[name].iter().enumerate();
            for (kind, old) in kinds.filter(|(kind, _)| all || kind % 3 == i % 3) {
                let mut new = Count::default();
                for seed in 1..=images {
                    let n = run(scene, kind, seed, min_lead);
                    new.right += n.right;
                    new.wrong += n.wrong;
                }
                let lines = (images as usize * LINES) as f64;
                let share = |n: usize| n as f64 / lines;
                let was = |n: usize| n as f64 / REFERENCE_LINES;
                // Lines come in runs: a false one often brings the next along, and a stripe
                // that is lost is lost for 6 lines or more.
                let spread_of = |run: f64, p: f64| {
                    let variance = run * p.max(1e-3) * (1.0 - p) / lines;
                    sigmas * variance.sqrt()
                };
                let spread = |p| spread_of(3.0, p);
                let mut broken = Vec::new();
                let judged = min_lead > 0.0
                    || scene.rule == Rule::Strong && !WRONG_BY_DEFAULT.contains(&name);
                if judged && share(new.wrong) > was(old.wrong) + spread(was(old.wrong)) {
                    broken.push("more wrong lines than 0.4.4");
                }
                if min_lead > 0.0
                    && scene.rule == Rule::Noise
                    && share(new.wrong) > 0.01 + spread(0.01)
                {
                    broken.push("more than 1 % false lines");
                }
                let least = 0.995 * was(old.right);
                // On the images of the reference itself the comparison is exact.
                let margin = if lines < REFERENCE_LINES {
                    spread_of(6.0, least)
                } else {
                    0.0
                };
                if scene.rule == Rule::Strong && share(new.right) < least - margin {
                    broken.push("a strong stripe is lost");
                }
                if !broken.is_empty() {
                    failures.lock().expect("no panic").push(format!(
                        "{} (type {kind}): {}; right {:.2} %, was {:.2}; wrong {:.2} %, was {:.2}",
                        scene.name,
                        broken.join(", "),
                        100.0 * share(new.right),
                        100.0 * was(old.right),
                        100.0 * share(new.wrong),
                        100.0 * was(old.wrong)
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
    assert!(
        failures.is_empty(),
        "min_lead {min_lead}\n{}",
        failures.join("\n")
    );
}

/// With `min_lead` a stripe among reflections can be missed, but none of them takes its place.
#[test]
fn a_lead_does_not_turn_a_stripe_into_its_reflection() {
    let bump = |x: usize, at: f32| (-0.5 * ((x as f32 - at) / 1.5).powi(2)).exp();
    let scenes: [(f32, &[f32]); 2] = [(320.0, &[-15.0, 15.0, 30.0]), (24.0, &[12.0, 24.0])];
    for (center, reflections) in scenes {
        let img = Image::from_fn(640, 40, |x, _| {
            let others: f32 = reflections.iter().map(|d| bump(x, center + d)).sum();
            (20.0 + 150.0 * (bump(x, center) + 0.5 * others)).round() as u8
        });
        for (min_lead, found) in [(0.0, 40), (3.0, 0)] {
            let mut cfg = LaserExtractConfig::default();
            cfg.tuning.min_lead = min_lead;
            let line = LaserExtractor::new()
                .extract_line(&img, 0..40, &cfg, None)
                .expect("a valid config");
            let right = |p: &&vision_metrology::Point2f| (p.x - center).abs() < 0.1;
            assert_eq!(line.points().iter().filter(right).count(), found);
            assert_eq!(
                line.points().len(),
                found,
                "a reflection was taken for the stripe"
            );
        }
    }
}

fn default_lead() -> f32 {
    LaserExtractConfig::default().tuning.min_lead
}

#[test]
fn the_scenes() {
    check(3.0, 2, 4.0);
    check(default_lead(), 2, 4.0);
}

/// The rules as they are.
///
/// ```bash
/// cargo test --release -p vision-metrology --test laser_scenes -- --ignored
/// ```
#[test]
#[ignore = "10,000 lines per scene and pixel type take minutes"]
fn the_scenes_on_10_000_lines() {
    check(3.0, 50, 2.0);
    check(default_lead(), 50, 2.0);
}
