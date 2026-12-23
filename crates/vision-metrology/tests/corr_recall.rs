//! How many copies of a template `corr::find_topk` finds in scenes with known truth.
//!
//! The texture is lattice noise smoothed by a Gaussian. That is a function of real
//! coordinates, so a turned copy at a fractional position is sampled exactly and not
//! interpolated from pixels.

use core::num::NonZeroUsize;

use vision_metrology::corr::{CorrConfig, CorrTemplate, CorrTemplateConfig, find_topk};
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
    /// 1 anywhere, or 4, one in each quarter.
    copies: usize,
    turned: bool,
    /// The background repeats the template's own pattern, with another texture on it.
    look_alike: bool,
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

/// How many copies come back within 2 px and 5 degrees.
fn found(s: Setup, seed: u64, max_levels: Option<NonZeroUsize>) -> usize {
    let scene = scene(s, seed);
    let whole = Rect2f {
        x: 0.0,
        y: 0.0,
        width: s.side as f32,
        height: s.side as f32,
    };
    let cfg = CorrTemplateConfig {
        rotation: s.turned,
        max_levels,
        ..Default::default()
    };
    let template = CorrTemplate::from_image(&scene.template, whole, &cfg).expect("textured");
    let cfg = CorrConfig {
        rotation: s.turned,
        ..Default::default()
    };
    let matches = find_topk(&template, &scene.image, s.copies, &cfg).expect("textured");
    let is_found = |&&[x, y, angle]: &&[f64; 3]| {
        matches.iter().any(|m| {
            let off = (f64::from(m.position.x) - x).hypot(f64::from(m.position.y) - y);
            let turn = f64::from(m.angle).to_degrees() - angle;
            off <= 2.0 && ((turn + 540.0).rem_euclid(360.0) - 180.0).abs() <= 5.0
        })
    };
    scene.truth.iter().filter(is_found).count()
}

const SIZES: [usize; 12] = [24, 31, 32, 40, 47, 48, 64, 95, 96, 128, 192, 256];
const BLURS: [f64; 6] = [0.7, 1.0, 1.5, 2.0, 3.0, 4.0];

/// Prints the share of copies found per template size: 288 copies each, over six blurs, two
/// scenes of three with one copy and the third with four. Its seeds were not used to choose the
/// defaults. `RECALL_LEVELS=1` sets `max_levels`.
#[test]
#[ignore = "a measurement of several minutes: run it in release with --nocapture"]
fn recall_sweep() {
    let max_levels = std::env::var("RECALL_LEVELS")
        .ok()
        .and_then(|n| n.parse().ok());
    println!("% found, templates of {SIZES:?} px, then the worst size and blur");
    for (turned, look_alike) in [(false, false), (true, false), (false, true), (true, true)] {
        print!("turned {turned:<5} look-alike {look_alike:<5}");
        let mut worst = (100.0f64, 0, 0.0);
        for side in SIZES {
            let mut all = [0usize; 2];
            for (b, sigma) in BLURS.into_iter().enumerate() {
                let jobs: Vec<usize> = (0..24).collect();
                let count = |i: &usize| {
                    let setup = Setup {
                        size: (1000, 800),
                        side,
                        sigma,
                        copies: if i % 3 == 2 { 4 } else { 1 },
                        turned,
                        look_alike,
                    };
                    let seed = 2_000_000 + 10_000 * side + 100 * b + i;
                    [found(setup, seed as u64, max_levels), setup.copies]
                };
                // Four threads, as `i % 3` spreads the scenes with four copies evenly.
                let sums = std::thread::scope(|s| {
                    let workers: Vec<_> = jobs
                        .chunks(6)
                        .map(|part| s.spawn(|| part.iter().map(count).collect::<Vec<_>>()))
                        .collect();
                    let sums = workers
                        .into_iter()
                        .flat_map(|w| w.join().expect("no panic"));
                    sums.fold([0, 0], |a, b| [a[0] + b[0], a[1] + b[1]])
                });
                let share = 100.0 * sums[0] as f64 / sums[1] as f64;
                if share < worst.0 {
                    worst = (share, side, sigma);
                }
                all = [all[0] + sums[0], all[1] + sums[1]];
            }
            print!(" {:5.1}", 100.0 * all[0] as f64 / all[1] as f64);
        }
        println!(" | {:.0} at {} px, blur {}", worst.0, worst.1, worst.2);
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
            let n: usize = (0..4).map(|seed| found(setup, seed + 1, None)).sum();
            if n < 16 {
                lost.push(format!("{side} px, blur {sigma}: {n} of 16"));
            }
        }
    }
    assert!(lost.is_empty(), "{lost:#?}");
}
