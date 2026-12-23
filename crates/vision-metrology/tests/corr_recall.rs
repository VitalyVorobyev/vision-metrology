//! How many copies of a template `corr::find_topk` finds in scenes with known truth.
//!
//! The texture is lattice noise smoothed by a Gaussian. That is a function of real
//! coordinates, so a turned copy at a fractional position is sampled exactly and not
//! interpolated from pixels.

use core::num::NonZeroUsize;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use vision_metrology::corr::{
    CorrConfig, CorrMatch, CorrMetric, CorrTemplate, CorrTemplateConfig, find_topk,
};
use vision_metrology::{Image, Rect2f};

/// Splitmix64, seeded.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (core::f64::consts::TAU * self.uniform()).cos()
    }
}

/// A texture of unit variance and blur `sigma` px over `0..w` by `0..h`, and a little beyond.
struct Texture {
    stride: usize,
    pad: usize,
    noise: Vec<f32>,
    size: (usize, usize),
    sigma: f64,
}

impl Texture {
    fn new(w: usize, h: usize, sigma: f64, rng: &mut Rng) -> Self {
        let pad = (4.0 * sigma).ceil() as usize + 3;
        let (stride, rows) = (w + 2 * pad, h + 2 * pad);
        // The sum of the squared weights of a sample is about 1 / (4 pi sigma^2).
        let sum: f64 = (-40..=40)
            .map(|i| (-f64::from(i * i) / (sigma * sigma)).exp())
            .sum();
        let noise = (0..stride * rows)
            .map(|_| (rng.normal() / sum) as f32)
            .collect();
        Self {
            stride,
            pad,
            noise,
            size: (w, h),
            sigma,
        }
    }

    /// The first lattice index with weight at `v`, and the weights.
    fn weights(&self, v: f64) -> (usize, Vec<f32>) {
        let reach = (4.0 * self.sigma).ceil() as i64;
        let first = v.floor() as i64 - reach;
        let weights = (first..first + 2 * reach + 2)
            .map(|i| (-(i as f64 - v).powi(2) / (2.0 * self.sigma * self.sigma)).exp() as f32)
            .collect();
        ((first + self.pad as i64) as usize, weights)
    }

    fn at(&self, x: f64, y: f64) -> f64 {
        let ((i, across), (j, down)) = (self.weights(x), self.weights(y));
        let row = |j: usize| {
            let row = &self.noise[j * self.stride + i..];
            across.iter().zip(row).map(|(w, n)| w * n).sum::<f32>()
        };
        let sum: f32 = down.iter().enumerate().map(|(k, w)| w * row(j + k)).sum();
        f64::from(sum)
    }

    /// The texture at the whole pixels.
    fn pixels(&self) -> Vec<f64> {
        let (w, h) = self.size;
        let rows = h + 2 * self.pad;
        let (first, weights) = self.weights(0.0);
        let mut across = vec![0.0f32; w * rows];
        for (out, noise) in across
            .chunks_exact_mut(w)
            .zip(self.noise.chunks_exact(self.stride))
        {
            for (x, out) in out.iter_mut().enumerate() {
                let taps = &noise[first + x..];
                *out = weights.iter().zip(taps).map(|(w, n)| w * n).sum();
            }
        }
        let mut out = vec![0.0f32; w * h];
        for (y, out) in out.chunks_exact_mut(w).enumerate() {
            for (k, weight) in weights.iter().enumerate() {
                let row = &across[(first + y + k) * w..][..w];
                for (out, v) in out.iter_mut().zip(row) {
                    *out += weight * v;
                }
            }
        }
        out.into_iter().map(f64::from).collect()
    }
}

/// What is hidden in a scene.
#[derive(Clone, Copy)]
struct Setup {
    size: (usize, usize),
    side: usize,
    sigma: f64,
    /// 0, 1 anywhere, or 4, one in each quarter.
    copies: usize,
    turned: bool,
    /// The background repeats the template's own pattern, with another texture on it.
    look_alike: bool,
}

/// The settings of a search that a measurement varies.
#[derive(Clone, Copy, Debug, Default)]
struct How {
    max_levels: Option<NonZeroUsize>,
    beam_width: Option<usize>,
    metric: CorrMetric,
}

struct Scene {
    template: Image<u8>,
    image: Image<u8>,
    /// Centre and angle (degrees) of each copy.
    truth: Vec<[f64; 3]>,
}

fn scene(s: Setup, seed: u64) -> Scene {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (w, h) = s.size;
    let side = s.side as f64;
    let texture = Texture::new(s.side, s.side, s.sigma, &mut rng);
    let template = texture.pixels();
    let mut image = Texture::new(w, h, s.sigma, &mut rng).pixels();
    if s.look_alike {
        for (i, v) in image.iter_mut().enumerate() {
            let own = template[(i / w % s.side) * s.side + i % w % s.side];
            *v = 0.7 * own + 0.51f64.sqrt() * *v;
        }
    }

    let middle = 0.5 * (side - 1.0);
    let reach = if s.turned { 0.7072 } else { 0.5 } * side + 1.0;
    let mut truth = Vec::new();
    for k in 0..s.copies {
        let parts = if s.copies == 1 { 1 } else { 2 };
        let mut place = |k: usize, size: usize| {
            let part = size as f64 / parts as f64;
            (k % parts) as f64 * part + reach + rng.uniform() * (part - 2.0 * reach - 1.0)
        };
        let (mut cx, mut cy) = (place(k, w), place(k / 2, h));
        let mut angle = 0.0;
        if s.turned {
            angle = 360.0 * rng.uniform() - 180.0;
        } else {
            cx = (cx - middle).round() + middle;
            cy = (cy - middle).round() + middle;
        }
        let (sin, cos) = angle.to_radians().sin_cos();
        let span = |c: f64, size: usize| {
            (c - reach).max(0.0) as usize..=((c + reach) as usize).min(size - 1)
        };
        for y in span(cy, h) {
            for x in span(cx, w) {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                let u = middle + cos * dx + sin * dy;
                let v = middle - sin * dx + cos * dy;
                let inside = -0.5..side - 0.5;
                if inside.contains(&u) && inside.contains(&v) {
                    image[y * w + x] = texture.at(u, v);
                }
            }
        }
        truth.push([cx, cy, angle]);
    }
    let grey = |v: Vec<f64>| -> Vec<u8> {
        v.into_iter()
            .map(|v| (128.0 + 25.0 * v).round() as u8)
            .collect()
    };
    Scene {
        template: Image::from_vec(s.side, s.side, grey(template)).expect("valid image"),
        image: Image::from_vec(w, h, grey(image)).expect("valid image"),
        truth,
    }
}

fn prepare(scene: &Scene, s: Setup, how: How) -> (CorrTemplate, CorrConfig) {
    let whole = Rect2f {
        x: 0.0,
        y: 0.0,
        width: s.side as f32,
        height: s.side as f32,
    };
    let cfg = CorrTemplateConfig {
        rotation: s.turned,
        max_levels: how.max_levels,
        ..Default::default()
    };
    let template = CorrTemplate::from_image(&scene.template, whole, &cfg).expect("textured");
    let mut cfg = CorrConfig {
        rotation: s.turned,
        metric: how.metric,
        ..Default::default()
    };
    cfg.tuning.beam_width = how.beam_width;
    (template, cfg)
}

/// The matches of a search for as many as there are copies, and how many copies are among them
/// within 2 px and 5 degrees.
fn search(s: Setup, seed: u64, how: How) -> (Vec<CorrMatch>, usize) {
    let scene = scene(s, seed);
    let (template, cfg) = prepare(&scene, s, how);
    let matches = find_topk(&template, &scene.image, s.copies, &cfg).expect("textured");
    let is_found = |&&[x, y, angle]: &&[f64; 3]| {
        matches.iter().any(|m| {
            let off = (f64::from(m.position.x) - x).hypot(f64::from(m.position.y) - y);
            let turn = f64::from(m.angle).to_degrees() - angle;
            off <= 2.0 && ((turn + 540.0).rem_euclid(360.0) - 180.0).abs() <= 5.0
        })
    };
    let found = scene.truth.iter().filter(is_found).count();
    (matches, found)
}

const SIZES: [usize; 12] = [24, 31, 32, 40, 47, 48, 64, 95, 96, 128, 192, 256];
const BLURS: [f64; 6] = [0.7, 1.0, 1.5, 2.0, 3.0, 4.0];

/// Reads the environment variable `name`: numbers separated by commas.
fn numbers(name: &str) -> Option<Vec<usize>> {
    let value = std::env::var(name).ok()?;
    let parsed: Result<_, core::num::ParseIntError> =
        value.split(',').map(|n| n.trim().parse()).collect();
    Some(parsed.unwrap_or_else(|e| panic!("{name}={value}: {e}")))
}

fn number(name: &str) -> Option<usize> {
    numbers(name).map(|v| v[0])
}

fn sizes() -> Vec<usize> {
    numbers("RECALL_SIZES").unwrap_or(SIZES.to_vec())
}

/// `RECALL_TURNED` 0 or 1 measures only upright or only turned copies.
fn is_measured(turned: bool) -> bool {
    number("RECALL_TURNED").is_none_or(|only| only == usize::from(turned))
}

/// `RECALL_BEAM` sets `beam_width` and `RECALL_LEVELS` sets `max_levels`; else the defaults.
fn how() -> How {
    How {
        max_levels: number("RECALL_LEVELS").and_then(NonZeroUsize::new),
        beam_width: number("RECALL_BEAM"),
        ..How::default()
    }
}

/// Prints the share of copies found per template size, and below it the standard deviation
/// between blocks of 72 copies. A block is 36 scenes: six blurs, and one copy or, in every
/// third scene, four.
///
/// `RECALL_BLOCKS` (8) sets the number of blocks and `RECALL_SEED` the scenes; for the rest see
/// [`sizes`], [`is_measured`] and [`how`].
#[test]
#[ignore = "a measurement of many minutes: run it in release with --nocapture"]
fn recall_sweep() {
    let (sizes, how) = (sizes(), how());
    let blocks = number("RECALL_BLOCKS").unwrap_or(8);
    let first_seed = number("RECALL_SEED").unwrap_or(40_000_000);
    println!("% found, {how:?}, templates of {sizes:?} px, then the worst size and blur");
    for (turned, look_alike) in [(false, false), (true, false), (false, true), (true, true)] {
        if !is_measured(turned) {
            continue;
        }
        let (mut shares, mut spreads) = (String::new(), String::new());
        let mut worst = (100.0f64, 0, 0.0);
        for &side in &sizes {
            let next = AtomicUsize::new(0);
            // Per block and blur.
            let counts = Mutex::new(vec![[[0usize; 2]; BLURS.len()]; blocks]);
            let work = || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let (block, blur) = (i / 36, i % 36 / 6);
                    if block >= blocks {
                        break;
                    }
                    let setup = Setup {
                        size: (1000, 800),
                        side,
                        sigma: BLURS[blur],
                        copies: if i % 3 == 2 { 4 } else { 1 },
                        turned,
                        look_alike,
                    };
                    let seed = first_seed + 10_000 * side + i;
                    let (_, found) = search(setup, seed as u64, how);
                    let cell = &mut counts.lock().expect("no panic")[block][blur];
                    *cell = [cell[0] + found, cell[1] + setup.copies];
                }
            };
            std::thread::scope(|s| {
                for _ in 0..4 {
                    s.spawn(work);
                }
            });
            let counts = counts.into_inner().expect("no panic");
            let share = |cells: &mut dyn Iterator<Item = [usize; 2]>| {
                let [found, all] = cells.fold([0, 0], |a, b| [a[0] + b[0], a[1] + b[1]]);
                100.0 * found as f64 / all as f64
            };
            for (blur, sigma) in BLURS.into_iter().enumerate() {
                let share = share(&mut counts.iter().map(|block| block[blur]));
                if share < worst.0 {
                    worst = (share, side, sigma);
                }
            }
            let per_block: Vec<f64> = counts
                .iter()
                .map(|block| share(&mut block.iter().copied()))
                .collect();
            let mean = per_block.iter().sum::<f64>() / blocks as f64;
            let squares: f64 = per_block.iter().map(|v| (v - mean).powi(2)).sum();
            let spread = (squares / blocks.saturating_sub(1).max(1) as f64).sqrt();
            shares += &format!(" {mean:5.1}");
            spreads += &format!(" {spread:5.1}");
        }
        println!(
            "turned {turned:<5} look-alike {look_alike:<5}{shares} | {:.0} at {} px, blur {}",
            worst.0, worst.1, worst.2
        );
        println!("{:34}{spreads}", "  standard deviation");
    }
}

/// Prints the best of `RECALL_REPEATS` (3) times of one search in a 2048x1536 image, in
/// milliseconds, per template size: with one copy on unrelated texture, with one among
/// look-alikes, and with none.
#[test]
#[ignore = "a measurement: run it in release with --nocapture, on an idle machine"]
fn time_sweep() {
    let (sizes, how) = (sizes(), how());
    let repeats = number("RECALL_REPEATS").unwrap_or(3);
    println!("ms, {how:?}, templates of {sizes:?} px");
    for turned in [false, true].into_iter().filter(|&t| is_measured(t)) {
        for (name, look_alike, copies) in [
            ("unrelated texture", false, 1),
            ("look-alikes", true, 1),
            ("no copy", false, 0),
        ] {
            print!("turned {turned:<5} {name:<18}");
            for &side in &sizes {
                let setup = Setup {
                    size: (2048, 1536),
                    side,
                    sigma: 1.5,
                    copies,
                    turned,
                    look_alike,
                };
                let scene = scene(setup, side as u64);
                let (template, cfg) = prepare(&scene, setup, how);
                let time = |_| {
                    let start = Instant::now();
                    black_box(find_topk(&template, &scene.image, 1, &cfg).expect("textured"));
                    start.elapsed().as_secs_f64() * 1e3
                };
                let best = (0..repeats).map(time).fold(f64::INFINITY, f64::min);
                print!(" {best:7.1}");
            }
            println!();
        }
    }
}

/// Copies of a template on unrelated texture are found, at any angle and at every size. The
/// sizes are those whose coarsest pyramid level is smallest, and one between.
#[test]
fn find_topk_recalls_turned_copies() {
    let mut lost = Vec::new();
    for side in [24, 31, 48, 64, 96, 128] {
        for sigma in [0.7, 1.0] {
            let setup = Setup {
                size: (900, 700),
                side,
                sigma,
                copies: 4,
                turned: true,
                look_alike: false,
            };
            let n: usize = (0..4)
                .map(|seed| search(setup, seed + 1, How::default()).1)
                .sum();
            if n < 16 {
                lost.push(format!("{side} px, blur {sigma}: {n} of 16"));
            }
        }
    }
    assert!(lost.is_empty(), "{lost:#?}");
}

/// Where the scene repeats the template's own pattern, a narrow beam returns the wrong place
/// with a high score. The automatic beam sees that the place does not stand out.
#[test]
fn an_automatic_beam_finds_copies_among_look_alikes() {
    for (side, seed) in [(96, 4), (96, 5), (128, 4), (128, 5)] {
        let setup = Setup {
            size: (900, 700),
            side,
            sigma: 0.7,
            copies: 1,
            turned: true,
            look_alike: true,
        };
        let narrow = How {
            beam_width: Some(8),
            ..How::default()
        };
        let (matches, found) = search(setup, seed, narrow);
        assert_eq!(found, 0, "{side} px, seed {seed}: too easy to show it");
        assert!(
            matches[0].score > 0.6,
            "{side} px, seed {seed}: {matches:?}"
        );
        for metric in [CorrMetric::Zncc, CorrMetric::Ssd] {
            let how = How {
                metric,
                ..How::default()
            };
            let (matches, found) = search(setup, seed, how);
            assert_eq!(found, 1, "{side} px, seed {seed}, {how:?}: {matches:?}");
        }
    }
}
