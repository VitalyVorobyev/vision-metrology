//! Scan lines with and without a laser stripe, and what counts as right on each.
//!
//! Grey levels are those of an 8-bit image, in `f64`; [`Scene::image`] is before clipping to
//! 0..=255 and rounding, which [`run`](super) does per pixel type. Every scene is defined by
//! its background, its stripe, its noise and its hot pixels, and drawn from a seed.

use std::f64::consts::TAU;
use std::ops::Range;

/// Which rule a scene decides, besides that no scene may get worse than release 0.4.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// Even noise and no stripe, on 512 px and more: at most 1 % of the lines may report one.
    Noise,
    /// A strong stripe: at least 10 times the local noise and 2 to 10 px wide. At most 0.5 %
    /// of the lines that 0.4.4 finds may be lost.
    Strong,
    /// Neither: only the comparison of the wrong lines with 0.4.4 counts.
    Other,
}

/// Splitmix64, with a normal variate.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ 0x5bd1_e995)
    }

    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Box-Muller, one of the two variates.
    pub fn normal(&mut self) -> f64 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (TAU * self.uniform()).cos()
    }
}

/// A brightness step from 0 to 1 at `at`, blurred by a logistic close to a Gaussian of `blur`.
pub fn step(x: f64, at: f64, blur: f64) -> f64 {
    1.0 / (1.0 + (-(x - at) / (0.6 * blur)).exp())
}

/// A bar of width `w` about `c` with the blurs of its two flanks; its centre value is 1.
pub fn bar2(x: f64, c: f64, w: f64, left: f64, right: f64) -> f64 {
    let at = |x: f64| step(x, c - w / 2.0, left) * (1.0 - step(x, c + w / 2.0, right));
    at(x) / at(c)
}

pub fn bar(x: f64, c: f64, w: f64) -> f64 {
    bar2(x, c, w, 0.8, 0.8)
}

pub fn gauss(x: f64, c: f64, s: f64) -> f64 {
    (-0.5 * ((x - c) / s).powi(2)).exp()
}

type Field = Box<dyn Fn(f64, usize) -> f64 + Sync + Send>;

pub enum Noise {
    /// The same everywhere.
    White(f64),
    /// Variance `read² + gain · level`.
    Photon { read: f64, gain: f64 },
    /// `left` up to `at`, `right` beyond it.
    Sides { left: f64, right: f64, at: f64 },
    /// Smoothed along the line with `[q 1 q]`, of the given deviation.
    Soft { sigma: f64, q: f64 },
}

pub struct Scene {
    pub name: String,
    pub width: usize,
    pub rule: Rule,
    /// Widest accepted stripe, which 0.4.4 and later versions share.
    pub max_width: f32,
    /// Centre of the stripe on a line; `None` where there is none.
    pub truth: Box<dyn Fn(usize) -> Option<f64> + Sync + Send>,
    pub background: Field,
    pub stripe: Field,
    /// Relative deviation of the stripe's brightness from pixel to pixel, over about 3 px.
    pub speckle: f64,
    pub noise: Noise,
    /// Mean number of hot pixels per line, and the brightest of them.
    pub hot: (f64, f64),
    /// Lines that are bad on purpose, and not judged.
    pub bad: Range<usize>,
}

/// The path of a stripe that swings by 25 px and moves by up to 1.5 px a line.
pub fn path(y: usize) -> f64 {
    330.3 + 25.0 * (y as f64 / 17.0).sin()
}

impl Scene {
    fn new(name: impl Into<String>, rule: Rule) -> Self {
        Self {
            name: name.into(),
            width: 512,
            rule,
            max_width: 10.0,
            truth: Box::new(|_| None),
            background: Box::new(|_, _| 20.0),
            stripe: Box::new(|_, _| 0.0),
            speckle: 0.0,
            noise: Noise::White(2.0),
            hot: (0.0, 0.0),
            bad: 0..0,
        }
    }

    fn width(self, width: usize) -> Self {
        Self { width, ..self }
    }

    fn back(self, f: impl Fn(f64, usize) -> f64 + Sync + Send + 'static) -> Self {
        Self {
            background: Box::new(f),
            ..self
        }
    }

    fn noise(self, noise: Noise) -> Self {
        Self { noise, ..self }
    }

    fn white(self, sigma: f64) -> Self {
        self.noise(Noise::White(sigma))
    }

    fn hot(self, per_line: f64, brightest: f64) -> Self {
        Self {
            hot: (per_line, brightest),
            ..self
        }
    }

    /// A stripe of `shape(x, centre)` times `contrast` along `at`.
    fn stripe_at(
        self,
        at: impl Fn(usize) -> Option<f64> + Copy + Sync + Send + 'static,
        contrast: f64,
        shape: impl Fn(f64, f64) -> f64 + Sync + Send + 'static,
    ) -> Self {
        Self {
            truth: Box::new(at),
            stripe: Box::new(move |x, y| at(y).map_or(0.0, |c| contrast * shape(x, c))),
            ..self
        }
    }

    /// A stripe 4 px wide along [`path`].
    fn stripe(self, contrast: f64) -> Self {
        self.stripe_at(|y| Some(path(y)), contrast, |x, c| bar(x, c, 4.0))
    }

    /// Whether `center` is within 1 px of the stripe on line `y`.
    pub fn is_right(&self, y: usize, center: f32) -> bool {
        (self.truth)(y).is_some_and(|truth| (f64::from(center) - truth).abs() < 1.0)
    }

    /// `lines` scan lines in grey levels, row by row.
    pub fn image(&self, lines: usize, seed: u64) -> Vec<f64> {
        let mut rng = Rng::new(seed);
        let n = self.width;
        let mut out = Vec::with_capacity(n * lines);
        let mut white = vec![0.0; n + 2];
        for y in 0..lines {
            white.iter_mut().for_each(|v| *v = rng.normal());
            let mut grain = [0.0; 3];
            for x in 0..n {
                let at = x as f64;
                let mut light = (self.stripe)(at, y);
                if self.speckle > 0.0 {
                    grain = [grain[1], grain[2], -(1.0 - rng.uniform()).ln()];
                    let mean = (grain[0] + grain[1] + grain[2]) / 3.0;
                    light *= (1.0 + self.speckle * 3f64.sqrt() * (mean - 1.0)).max(0.0);
                }
                let level = (self.background)(at, y) + light;
                let z = white[x + 1];
                let noise = match self.noise {
                    Noise::White(s) => s * z,
                    Noise::Photon { read, gain } => {
                        (read * read + gain * level.max(0.0)).sqrt() * z
                    }
                    Noise::Sides { left, right, at: b } => z * if at < b { left } else { right },
                    Noise::Soft { sigma, q } => {
                        sigma * (z + q * (white[x] + white[x + 2])) / (1.0 + 2.0 * q * q).sqrt()
                    }
                };
                out.push(level + noise);
            }
            // The number of hot pixels varies from line to line about its mean.
            let draws = f64::max(4.0, (2.0 * self.hot.0).ceil());
            for _ in 0..draws as usize {
                let hit = rng.uniform() < self.hot.0 / draws;
                let (x, v) = (rng.uniform() * n as f64, self.hot.1 * rng.uniform());
                if hit {
                    out[y * n + x as usize] += v;
                }
            }
        }
        out
    }
}

/// Every scene, in a fixed order with unique names.
pub fn scenes() -> Vec<Scene> {
    let mut all = Vec::new();
    without_a_stripe(&mut all);
    beside_structure(&mut all);
    stripes(&mut all);
    beside_other_light(&mut all);
    after_bad_lines(&mut all);
    all
}

fn without_a_stripe(all: &mut Vec<Scene>) {
    use Rule::Other;
    let mut add = |s: Scene| all.push(s);
    for s in [0.3, 1.0, 2.0, 4.0] {
        add(Scene::new(format!("empty, noise {s}"), Rule::Noise).white(s));
    }
    for s in [1.0, 3.0, 12.0] {
        for m in [2.0, 1.0, 0.0, -1.0, -2.0, -3.0] {
            let name = format!("empty, black at {m} sigma, noise {s}");
            add(Scene::new(name, Other).back(move |_, _| m * s).white(s));
        }
        let name = format!("empty, black at -2 sigma, noise {s}, a bright fifth");
        add(Scene::new(name, Other)
            .back(move |x, _| -2.0 * s + (60.0 + 2.0 * s) * step(x, 410.3, 0.8))
            .white(s));
    }
    for (read, gain) in [(1.0, 0.025), (0.5, 0.025), (1.0, 0.1), (1.0, 0.25)] {
        for (level, from) in [(130.0, 460.3), (130.0, 384.3), (220.0, 384.3)] {
            let name = format!("empty, photon noise {read}/{gain}, {level} from {from}");
            add(Scene::new(name, Other)
                .back(move |x, _| 20.0 + (level - 20.0) * step(x, from, 0.9))
                .noise(Noise::Photon { read, gain }));
        }
        let name = format!("empty, photon noise {read}/{gain}, wide glow");
        add(Scene::new(name, Other)
            .back(|x, _| 5.0 + 200.0 * gauss(x, 256.0, 90.0))
            .noise(Noise::Photon { read, gain }));
    }
    for (width, from) in [(500, 440.3), (505, 480.3)] {
        let name = format!("empty, photon noise 1/0.25, line of {width} px, 130 from {from}");
        add(Scene::new(name, Other)
            .width(width)
            .back(move |x, _| 20.0 + 110.0 * step(x, from, 0.9))
            .noise(Noise::Photon {
                read: 1.0,
                gain: 0.25,
            }));
    }
    for w in [15.0, 30.0, 50.0, 80.0] {
        let name = format!("empty, photon noise 1/0.1, band {w} px of 110");
        add(Scene::new(name, Other)
            .back(move |x, _| 20.0 + 110.0 * bar(x, 251.7, w))
            .noise(Noise::Photon {
                read: 1.0,
                gain: 0.1,
            }));
    }
    for (left, right) in [(1.7, 3.7), (1.0, 4.0), (0.3, 3.0)] {
        for (at, lean) in [(256.0, 0.0), (420.0, 0.0), (180.0, 0.7)] {
            let name = format!("empty, noise {left} and {right} from {at}, {lean} px a line");
            let mut s = Scene::new(name, Other).back(|_, _| 60.0);
            s.noise = Noise::Sides { left, right, at };
            if lean > 0.0 {
                // The border leans with the line, and so does the level.
                s = s
                    .back(move |x, y| 20.0 + 110.0 * step(x, at + lean * y as f64, 0.9))
                    .noise(Noise::Photon {
                        read: (left * left - 20.0 * (right * right - left * left) / 110.0)
                            .max(0.0)
                            .sqrt(),
                        gain: (right * right - left * left) / 110.0,
                    });
            }
            add(s);
        }
    }
    for (white, s) in [(262.0, 2.0), (257.0, 2.0), (255.0, 2.0), (270.0, 5.0)] {
        let name = format!("empty, half white at {white}, noise {s}");
        add(Scene::new(name, Other)
            .back(move |x, _| 100.0 + (white - 100.0) * step(x, 250.3, 0.8))
            .white(s));
    }
    for (s, per_line, v) in [
        (0.0, 0.02, 200.0),
        (0.3, 0.02, 60.0),
        (1.5, 0.02, 30.0),
        (1.5, 0.02, 200.0),
        (0.0, 1.0, 200.0),
        (1.5, 1.0, 200.0),
        (1.5, 1.0, 40.0),
    ] {
        for level in [0.0, 12.0] {
            let name = format!("empty, on {level}, noise {s}, {per_line} hot pixels a line to {v}");
            let s = Scene::new(name, Other).back(move |_, _| level).white(s);
            add(s.hot(per_line, v));
        }
    }
    for w in [20, 30, 40, 64, 100, 200, 2000] {
        let rule = if w < 512 { Other } else { Rule::Noise };
        add(Scene::new(format!("empty, line of {w} px"), rule).width(w));
        let middle = w as f64 / 2.0 + 0.3;
        add(Scene::new(format!("empty, line of {w} px, step 40"), Other)
            .width(w)
            .back(move |x, _| 40.0 + 40.0 * step(x, middle, 0.8)));
        add(Scene::new(format!("empty, line of {w} px, black"), Other)
            .width(w)
            .back(|_, _| 0.0));
    }
}

fn beside_structure(all: &mut Vec<Scene>) {
    use Rule::{Other, Strong};
    let mut add = |s: Scene| all.push(s);
    // A step of `a`, on a base that stays above black.
    let edge = |a: f64, at: f64, blur: f64| {
        move |x: f64, _: usize| 20.0 + (-a).max(0.0) + a * step(x, at, blur)
    };
    for a in [8.0, 25.0, 70.0, 180.0] {
        for sign in [1.0, -1.0] {
            for blur in [0.5, 1.5, 3.0] {
                let a = sign * a;
                let name = format!("empty, step {a}, blur {blur}");
                add(Scene::new(name, Other).back(edge(a, 251.7, blur)));
            }
            for c in [5.0, 10.0, 25.0] {
                let rule = if c < 10.0 { Other } else { Strong };
                let a = sign * a;
                add(Scene::new(format!("stripe {c}x, step {a} apart"), rule)
                    .back(edge(a, 200.2, 0.9))
                    .stripe(2.0 * c));
                let name = format!("stripe {c}x crosses a step {a}");
                add(Scene::new(name, rule)
                    .back(edge(a, 330.0, 0.9))
                    .stripe(2.0 * c));
            }
        }
    }
    for a in [30.0, -30.0, 60.0, -60.0] {
        for d in [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 14.0, 20.0] {
            let name = format!("stripe 20x beside a parallel step {a} at {d}");
            add(Scene::new(name, Strong)
                .back(edge(a, 300.3 + d, 0.9))
                .stripe_at(|_| Some(300.3), 40.0, |x, c| bar(x, c, 4.0)));
        }
    }
    for w in [12.0, 14.0, 18.0, 30.0] {
        for a in [10.0, 40.0, 150.0] {
            add(Scene::new(format!("empty, band {w} px, {a}"), Other)
                .back(move |x, _| 30.0 + a * bar(x, 251.7, w)));
            add(Scene::new(format!("empty, dark band {w} px, {a}"), Other)
                .back(move |x, _| 190.0 - a * bar(x, 251.7, w)));
        }
        for c in [10.0, 25.0] {
            let name = format!("stripe {c}x crosses a band {w} px of 40");
            add(Scene::new(name, Strong)
                .back(move |x, _| 30.0 + 40.0 * bar(x, 330.7, w))
                .stripe(2.0 * c));
        }
    }
    for d in [4.0, 7.0, 11.0] {
        let stair = move |x: f64, _: usize| {
            20.0 + 50.0 * step(x, 251.7, 0.8) + 30.0 * step(x, 251.7 + d, 0.8)
        };
        add(Scene::new(format!("empty, two steps up {d} px apart"), Other).back(stair));
    }
    for slope in [0.05, 0.2, 0.45, -0.3] {
        let ramp = move |x: f64, _: usize| 10.0 + slope * x - 512.0 * slope.min(0.0);
        add(Scene::new(format!("empty, ramp {slope}"), Other).back(ramp));
        for c in [10.0, 20.0] {
            add(Scene::new(format!("stripe {c}x, ramp {slope}"), Strong)
                .back(ramp)
                .white(1.0)
                .stripe(c));
        }
    }
    for period in [60.0, 200.0] {
        let wave =
            move |x: f64, y: usize| 80.0 + 40.0 * (TAU * (x + 0.5 * y as f64) / period).sin();
        add(Scene::new(format!("empty, wave of {period} px"), Other).back(wave));
        add(
            Scene::new(format!("stripe 20x, wave of {period} px"), Strong)
                .back(wave)
                .stripe(40.0),
        );
    }
    for a in [3.0, 6.0, 10.0] {
        for period in [4.0, 7.0, 10.0, 15.0, 30.0] {
            let weave =
                move |x: f64, y: usize| 60.0 + a * (TAU * (x + 0.3 * y as f64) / period).sin();
            let name = format!("texture {a} of {period} px");
            add(Scene::new(format!("empty, {name}"), Other)
                .back(weave)
                .white(1.5));
            // The texture counts as local noise: its rms is a/√2.
            let rule = if a < 7.0 { Strong } else { Other };
            add(Scene::new(format!("stripe of 60, {name}"), rule)
                .back(weave)
                .white(1.5)
                .stripe(60.0));
        }
    }
    for q in [0.5, 1.0] {
        let soft = |s: Scene| s.noise(Noise::Soft { sigma: 2.0, q });
        add(soft(Scene::new(format!("empty, soft noise {q}"), Other)));
        for m in [0.0, -1.0, -2.0] {
            let name = format!("empty, soft noise {q}, black at {m} sigma");
            add(soft(Scene::new(name, Other)).back(move |_, _| 2.0 * m));
        }
        for c in [10.0, 20.0] {
            add(soft(Scene::new(format!("stripe {c}x, soft noise {q}"), Strong)).stripe(2.0 * c));
        }
    }
}

fn stripes(all: &mut Vec<Scene>) {
    use Rule::{Other, Strong};
    let mut add = |s: Scene| all.push(s);
    let along = |y: usize| Some(path(y));
    // Recall, and the ordinary shapes.
    for c in [4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 40.0] {
        let rule = if c < 10.0 { Other } else { Strong };
        for w in [3.0, 4.0, 5.0, 8.0] {
            add(Scene::new(format!("stripe {c}x, {w} px"), rule).stripe_at(
                along,
                2.0 * c,
                move |x, at| bar(x, at, w),
            ));
        }
        add(
            Scene::new(format!("stripe {c}x, Gaussian 1.5"), rule).stripe_at(
                along,
                2.0 * c,
                |x, at| gauss(x, at, 1.5),
            ),
        );
    }
    for w in [2.0f64, 3.0, 5.0, 8.0, 12.0] {
        for (l, r) in [(0.7, 0.7), (0.7, 1.4), (0.7, 2.2), (1.0, 3.5)] {
            for c in [6.0, 12.0] {
                let name = format!("stripe {c}x, {w} px, flanks {l} and {r}");
                let strong = c > 10.0 && w <= 10.0;
                let mut s = Scene::new(name, if strong { Strong } else { Other });
                s.max_width = w.max(6.0) as f32 + 4.0;
                add(s.stripe_at(along, 2.0 * c, move |x, at| bar2(x, at, w, l, r)));
            }
        }
    }
    for over in [1.2, 2.0, 4.0] {
        for s in [1.2, 2.0] {
            let name = format!("saturated {over} times, Gaussian {s}");
            let light = move |x, at| gauss(x, at, s);
            add(Scene::new(name, Strong).stripe_at(along, 235.0 * over, light));
        }
    }
    for q in [0.1, 0.2, 0.3, 0.5] {
        for w in [3.0, 5.0, 8.0] {
            let rule = if q > 0.1 { Other } else { Strong };
            let name = format!("stripe of 120, {w} px, speckle {q}");
            let light = move |x, at| bar2(x, at, w, 1.0, 1.0);
            let mut s = Scene::new(name, rule).stripe_at(along, 120.0, light);
            s.speckle = q;
            add(s);
        }
    }
    for (s, m) in [
        (1.0, 0.0),
        (1.0, -1.0),
        (3.0, -1.0),
        (3.0, -2.0),
        (3.0, -3.0),
        (12.0, -2.0),
    ] {
        for c in [6.0, 10.0, 18.0] {
            let name = format!("stripe {c}x, black at {m} sigma, noise {s}");
            // Clipping takes the offset off the contrast.
            let rule = if c + m < 10.0 { Other } else { Strong };
            let s0 = Scene::new(name, rule).back(move |_, _| m * s).white(s);
            add(s0.stripe(s * c));
        }
    }
    for (s, c) in [
        (0.0, 15.0),
        (0.0, 60.0),
        (0.0, 200.0),
        (0.3, 5.0),
        (0.3, 30.0),
    ] {
        add(
            Scene::new(format!("stripe of {c} on black, noise {s}"), Strong)
                .back(|_, _| 0.0)
                .white(s)
                .stripe(c),
        );
    }
    for (read, gain) in [(1.0, 0.025), (1.0, 0.1), (1.0, 0.25)] {
        for c in [10.0, 20.0] {
            let photon = |s: Scene| s.noise(Noise::Photon { read, gain });
            // The noise at the stripe's foot and at its top.
            let local = f64::sqrt(read * read + gain * 20.0);
            let top = f64::sqrt(read * read + gain * (20.0 + c * local));
            let rule = if c * local < 10.0 * top {
                Other
            } else {
                Strong
            };
            let name = format!("stripe {c}x, photon noise {read}/{gain}");
            add(photon(Scene::new(name.clone(), rule)).stripe(c * local));
            add(
                photon(Scene::new(format!("{name}, a bright quarter"), rule))
                    .back(|x, _| 130.0 - 110.0 * step(x, 128.0, 0.9))
                    .stripe(c * local),
            );
        }
    }
    for (left, right) in [(1.7, 3.7), (1.0, 4.0), (4.0, 1.0)] {
        for c in [10.0, 20.0] {
            let sides = Noise::Sides {
                left,
                right,
                at: 256.0,
            };
            add(
                Scene::new(format!("stripe {c}x, noise {left} and {right}"), Strong)
                    .back(|_, _| 60.0)
                    .noise(sides)
                    .stripe(c * right),
            );
        }
        let sides = Noise::Sides {
            left,
            right,
            at: 330.3,
        };
        let name = format!("stripe 10x along the border of noise {left} and {right}");
        add(Scene::new(name, Strong)
            .back(|_, _| 60.0)
            .noise(sides)
            .stripe_at(
                |_| Some(330.3),
                10.0 * right.max(left),
                |x, c| bar(x, c, 4.0),
            ));
    }
    add(Scene::new("stripe 10x, half white at 262", Strong)
        .back(|x, _| 262.0 - 162.0 * step(x, 200.3, 0.8))
        .stripe(20.0));
    for (s, per_line, v) in [
        (0.0, 0.02, 200.0),
        (0.3, 0.1, 200.0),
        (1.5, 0.02, 200.0),
        (1.5, 0.1, 40.0),
        (0.0, 1.0, 200.0),
        (1.5, 1.0, 200.0),
        (1.5, 3.0, 200.0),
    ] {
        for level in [0.0, 12.0] {
            for c in [15.0, 60.0] {
                let name =
                    format!("stripe of {c}, on {level}, noise {s}, {per_line} hot pixels to {v}");
                add(Scene::new(name, Strong)
                    .back(move |_, _| level)
                    .white(s)
                    .hot(per_line, v)
                    .stripe(c));
            }
        }
    }
    for gap in [1, 3, 10, 30, 100] {
        for (level, s) in [(20.0, 2.0), (0.0, 0.0)] {
            let broken = move |y: usize| (y % (gap + 20) >= gap).then(|| path(y));
            for c in [20.0, 40.0] {
                let name = format!("stripe of {c} on {level}, noise {s}, gaps of {gap}");
                add(Scene::new(name, Strong)
                    .back(move |_, _| level)
                    .white(s)
                    .stripe_at(broken, c, |x, c| bar(x, c, 4.0)));
            }
            let name = format!("stripe of 40 on {level}, noise {s}, gaps of {gap}, hot pixels");
            add(Scene::new(name, Strong)
                .back(move |_, _| level)
                .white(s)
                .hot(0.1, 200.0)
                .stripe_at(broken, 40.0, |x, c| bar(x, c, 4.0)));
        }
    }
    for a in [60.0, -60.0] {
        for (d, gap) in [(10.0, 10), (10.0, 100), (20.0, 100)] {
            // Where the stripe ends, one edge of a false pair is there for the taking.
            let broken = move |y: usize| (y % (gap + 20) >= gap).then_some(300.3);
            let name = format!("stripe 20x, gaps of {gap}, parallel step {a} at {d}");
            add(Scene::new(name, Strong)
                .back(move |x, _| 80.0 + a * step(x, 300.3 + d, 0.9))
                .stripe_at(broken, 40.0, |x, c| bar(x, c, 4.0)));
        }
    }
    for (d, r) in [
        (15.0, 0.7),
        (28.0, 0.7),
        (60.0, 0.7),
        (15.0, 2.0),
        (28.0, 2.0),
        (60.0, 2.0),
        (100.0, 5.0),
    ] {
        // The reflection does not reach the first lines, so that the stripe is found first.
        add(
            Scene::new(format!("reflection {r} times as bright at {d}"), Strong)
                .back(move |x, y| {
                    let on = if y < 10 { 0.0 } else { 40.0 * r };
                    20.0 + on * bar(x, path(y) - d, 4.0)
                })
                .stripe(40.0),
        );
    }
    for (s, c) in [(1.0, 8.0), (1.0, 10.0), (10.0, 8.0), (10.0, 10.0)] {
        // Beside a faint stripe; with noise of 1 the rounding makes flat stretches on grey.
        let rule = if c < 10.0 { Other } else { Strong };
        for (d, r) in [(45.0, 0.0), (45.0, 2.5), (120.0, 2.5), (120.0, 12.0)] {
            let name = format!("stripe {c}x, noise {s}, reflection {r} times as bright at {d}");
            add(Scene::new(name, rule)
                .white(s)
                .back(move |x, y| {
                    let on = if y < 10 { 0.0 } else { c * s * r };
                    20.0 + on * gauss(x, path(y) - d, 1.5)
                })
                .stripe_at(along, c * s, |x, at| gauss(x, at, 1.5)));
        }
    }
    for speed in [2.3, -1.8] {
        let steep = move |y: usize| Some(if speed > 0.0 { 20.0 } else { 490.0 } + speed * y as f64);
        add(
            Scene::new(format!("stripe moves by {speed} px a line"), Strong).stripe_at(
                steep,
                20.0,
                |x, c| bar(x, c, 4.0),
            ),
        );
    }
    for w in [20, 30, 40, 64, 100, 200, 2000] {
        for c in [10.0, 20.0] {
            let middle = w as f64 / 2.0 + 0.3;
            let sway = move |y: usize| Some(middle + 2.0 * (y as f64 / 17.0).sin());
            for (level, name) in [(20.0, ""), (0.0, " on black")] {
                add(
                    Scene::new(format!("stripe {c}x{name}, line of {w} px"), Strong)
                        .width(w)
                        .back(move |_, _| level)
                        .stripe_at(sway, 2.0 * c, |x, c| bar(x, c, 4.0)),
                );
            }
        }
    }
}

/// Reflections, steps and hot pixels in numbers and places that mislead an estimate of the
/// noise, on whole and on short lines.
fn beside_other_light(all: &mut Vec<Scene>) {
    use Rule::{Other, Strong};
    type Light = Box<dyn Fn(f64) -> f64 + Sync + Send>;
    let mut add = |s: Scene| all.push(s);
    let photon = |read, gain| Noise::Photon { read, gain };
    for width in [777, 2048] {
        for (level, hot) in [(0.0, 0.002), (-1.5, 0.001)] {
            let name = format!("empty, black at {level}, hot, 80 on a part of {width} px");
            add(Scene::new(name, Other)
                .width(width)
                .back(move |x, _| level + 80.0 * step(x, 0.62 * width as f64, 0.9))
                .noise(photon(1.5, 0.05))
                .hot(hot * width as f64, 200.0));
        }
    }
    add(Scene::new("empty, black, hot, leaning step 150", Other)
        .back(|x, y| 3.0 + 150.0 * step(x, 100.0 + 1.7 * y as f64, 1.3))
        .noise(photon(1.0, 0.3))
        .hot(0.5, 200.0));

    // A stripe of 100 at `c` with some light beside it.
    let strong = |name: String, width: usize, c: f64, light: Light| {
        Scene::new(name, Strong)
            .width(width)
            .back(move |x, _| 15.0 + light(x))
            .white(1.0)
            .stripe_at(move |_| Some(c), 100.0, |x, c| gauss(x, c, 1.5))
    };
    for width in [40, 56, 640] {
        for c in [16.3, 26.3, 40.3, 70.3] {
            for (d, r) in [(10.0, 0.5), (15.0, 0.3), (15.0, 0.9)] {
                if c + 14.0 < width as f64 && d + 5.0 < c {
                    let name = format!("stripe at {c} of {width} px, reflection {r} at -{d}");
                    let light = move |x| 100.0 * r * gauss(x, c - d, 1.5);
                    add(strong(name, width, c, Box::new(light)));
                }
            }
        }
        for a in [25.0, 60.0] {
            for c in [18.3, 24.3] {
                for sign in [1.0, -1.0] {
                    let name = format!("stripe at {c} of {width} px, step {} at -14", sign * a);
                    let light = move |x| a * step(sign * x, sign * (c - 14.0), 0.9);
                    add(strong(name, width, c, Box::new(light)));
                }
            }
        }
    }
    for width in [41, 48, 63] {
        let c = (width / 2) as f64 + 0.3;
        for d in [10.0, 14.0] {
            for a in [10.0, 80.0] {
                let name = format!("stripe mid {width} px, step {a} at {d}");
                let light = move |x| a * step(x, c + d, 0.9);
                add(strong(name, width, c, Box::new(light)));
            }
            for r in [0.1, 0.5] {
                let name = format!("stripe mid {width} px, reflection {r} at {d}");
                let light = move |x| 100.0 * r * gauss(x, c + d, 1.5);
                add(strong(name, width, c, Box::new(light)));
            }
        }
    }
    for r in [0.2, 0.4, 0.7, 0.9] {
        for at in [
            &[25.0][..],
            &[20.0, 38.0],
            &[15.0, 30.0, 45.0],
            &[-38.0, -20.0, 20.0, 38.0],
        ] {
            let name = format!("stripe of 100, reflections {r} at {at:?}");
            let light = move |x| {
                let one = |d: &f64| 100.0 * r * gauss(x, 320.3 + d, 1.5);
                at.iter().map(one).sum()
            };
            add(strong(name, 640, 320.3, Box::new(light)));
        }
    }
    for sigma in [0.5, 0.6, 0.8] {
        let name = format!("stripe of 150, Gaussian {sigma}");
        let light = move |x, c| gauss(x, c, sigma);
        add(Scene::new(name, Strong).stripe_at(|y| Some(path(y)), 150.0, light));
    }

    let leaning = |y: usize| 260.3 + 0.37 * y as f64;
    for c in [8.0, 12.0, 20.0] {
        // Reflections and steps that begin on line 10, once the stripe is followed.
        let comes = |name: String, light: Light| {
            let back =
                move |x: f64, y: usize| 20.0 + if y < 10 { 0.0 } else { light(x - leaning(y)) };
            Scene::new(name, if c < 20.0 { Other } else { Strong })
                .back(back)
                .stripe_at(move |y| Some(leaning(y)), c, |x, c| bar(x, c, 4.0))
        };
        for d in [9.0, 16.0, 28.0] {
            for r in [0.8, 3.0] {
                let name = format!("stripe {}x, reflection {r} comes at {d}", 0.5 * c);
                add(comes(name, Box::new(move |x| r * c * bar(x, d, 4.0))));
            }
            let name = format!("stripe {}x, step 40 comes at {d}", 0.5 * c);
            add(comes(name, Box::new(move |x| 40.0 * step(x, d, 1.0))));
        }
    }
    for sigma in [0.0, 1.0] {
        for hot in [0.64, 1.92, 6.4] {
            for c in [60.0, 220.0] {
                // The most hot pixels are as many as the rivals that a stripe may have.
                let rule = if hot > 2.0 { Other } else { Strong };
                let name = format!("stripe of {c} on black, noise {sigma}, {hot} hot of 640");
                add(Scene::new(name, rule)
                    .width(640)
                    .back(|_, _| 0.0)
                    .white(sigma)
                    .hot(hot, 200.0)
                    .stripe_at(move |y| Some(leaning(y)), c, |x, c| bar(x, c, 4.0)));
            }
        }
    }
}

/// Good stripes in images of which a few lines are bad. What is wrong there must not reach
/// the other lines.
fn after_bad_lines(all: &mut Vec<Scene>) {
    /// The same number from 0 to 1 for the same pixel.
    fn fixed(x: f64, y: usize) -> f64 {
        Rng::new(((x as u64) << 20) | y as u64).uniform()
    }
    fn dots(x: f64, every: usize) -> f64 {
        if x as usize % every == 5 {
            60.0 + 190.0 * fixed(x, every)
        } else {
            0.0
        }
    }
    type Bad = fn(f64, usize) -> f64;
    let kinds: [(&str, usize, usize, Bad); 7] = [
        ("40 dots on line 0", 0, 1, |x, _| dots(x, 15)),
        ("80 dots on line 0", 0, 1, |x, _| dots(x, 8)),
        ("60 dots on line 60", 60, 61, |x, _| dots(x, 10)),
        ("20 dots on line 0", 0, 1, |x, _| dots(x, 31)),
        ("12 dots on 70 lines", 0, 70, |x, _| dots(x, 53)),
        ("60 bright, noisy lines", 0, 60, |x, y| {
            130.0 + 28.0 * fixed(x, y)
        }),
        ("60 half black, noisy lines", 0, 60, |x, y| {
            (75.0 * fixed(x, y) - 50.0).max(0.0)
        }),
    ];
    for (level, sigma) in [(0.0, 0.0), (-1.0, 1.0), (12.0, 1.0)] {
        for c in [60.0, 120.0] {
            for (what, from, to, bad) in kinds {
                let name = format!("stripe of {c} on {level}, noise {sigma}, {what}");
                let light = move |x, y| {
                    level
                        + if (from..to).contains(&y) {
                            bad(x, y)
                        } else {
                            0.0
                        }
                };
                let scene = Scene::new(name, Rule::Strong).width(640).back(light);
                all.push(Scene {
                    bad: from..to,
                    ..scene.white(sigma).stripe(c)
                });
            }
        }
    }
    for width in [40, 60] {
        let kinds: [(&str, usize, Bad); 2] = [
            ("line 0 black and white", 1, |x, y| {
                255.0 * fixed(x, y).round()
            }),
            ("60 lines with bands of 150", 60, |x, _| {
                150.0 * (x as usize / 7 % 2) as f64
            }),
        ];
        for (what, to, bad) in kinds {
            let name = format!("stripe of 60 on {width} px, {what}");
            let middle = move |_| Some(0.45 * width as f64);
            let scene = Scene::new(name, Rule::Strong)
                .width(width)
                .back(move |x, y| 20.0 + if y < to { bad(x, y) } else { 0.0 })
                .white(1.0)
                .stripe_at(middle, 60.0, |x, c| bar(x, c, 4.0));
            all.push(Scene {
                bad: 0..to,
                ..scene
            });
        }
    }
}
