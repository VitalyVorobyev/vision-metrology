//! Prints what release 0.4.4 finds on the laser scenes. See `Cargo.toml`.

#[path = "../../../crates/vision-metrology/tests/support/laser_scenes.rs"]
#[allow(dead_code)]
mod laser_scenes;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use laser_scenes::{Scene, scenes};
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};
use vision_metrology::{Image, Pixel};

const LINES: usize = 200;
const IMAGES: u64 = 50;

/// Lines with the right centre and with a wrong one. 0.4.4 took `prior_weight` in the units of
/// the image.
fn count<P: Pixel>(scene: &Scene, grey: &[f64], gain: f64) -> [usize; 2] {
    let pixels = grey.iter().map(|v| P::from_f32_sat((v * gain) as f32));
    let img = Image::from_vec(scene.width, LINES, pixels.collect()).expect("a valid image");
    let mut cfg = LaserExtractConfig {
        max_width: scene.max_width,
        ..Default::default()
    };
    cfg.tuning.prior_weight = (0.2 * gain) as f32;
    let line = LaserExtractor::new().extract_line(&img, 0..LINES, &cfg, None);
    let mut n = [0; 2];
    for s in line.expect("a valid config").samples {
        if s.valid && !scene.bad.contains(&s.scan_i) {
            n[usize::from(!scene.is_right(s.scan_i, s.center))] += 1;
        }
    }
    n
}

fn row(scene: &Scene) -> String {
    let mut n = [[0; 2]; 3];
    for seed in 1..=IMAGES {
        let mut grey = scene.image(LINES, seed);
        grey.iter_mut().for_each(|v| *v = v.clamp(0.0, 255.0));
        let kinds = [
            count::<u8>(scene, &grey, 1.0),
            count::<u16>(scene, &grey, 200.0),
            count::<f32>(scene, &grey, 1.0 / 255.0),
        ];
        for (sum, one) in n.iter_mut().flatten().zip(kinds.iter().flatten()) {
            *sum += one;
        }
    }
    let [a, b, c] = n.map(|[right, wrong]| format!("{right}, {wrong}"));
    format!("{}; {a}; {b}; {c}", scene.name)
}

fn main() {
    let scenes = scenes();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(vec![String::new(); scenes.len()]);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(scene) = scenes.get(i) else { break };
                    let row = row(scene);
                    rows.lock().expect("no panic")[i] = row;
                }
            });
        }
    });
    println!(
        "# What release 0.4.4 finds on the scenes of tests/support/laser_scenes.rs: the lines"
    );
    println!("# with the right centre (within 1 px) and with a wrong one, of 10,000 in 50 images");
    println!("# (seeds 1 to 50), as u8, u16 (200 levels a grey level) and f32 (0 to 1).");
    println!("# prior_weight was 0.2 grey levels in each. Written by tools/laser-reference.");
    println!("# scene; u8 right, wrong; u16; f32");
    println!("{}", rows.into_inner().expect("no panic").join("\n"));
}
