//! A straight ribbon with shaped ends, and its exact signed distance.
//!
//! The ribbon runs along the axis from `a` to `b`, `2·half` px wide. Each end closes it
//! beyond its chord (the segment across the ribbon at `a` or `b`): a half disc of radius
//! `half`, a square end `depth` px past the chord, or a skewed one, whose end line is
//! `depth` px past the chord on the axis and turned by `angle`. The shape is convex, and
//! its signed distance is exact: the distance to the nearest boundary piece, negative
//! inside.
//!
//! A pixel is `bg + (fg − bg)·Φ(−d/blur)` averaged over 4 × 4 points, for the signed
//! distance `d`. That is the exact blurred image along a straight boundary; within about
//! `blur` of a corner, or on an arc of radius `R`, it differs from the 2-D blur by an
//! amount of order `blur²/R`. An optional distractor step beyond the end changes the
//! background by `delta` DN past a line across the axis, blurred the same way, and is
//! exact.

#![allow(dead_code)]

use vision_metrology::{Image, Point2f, Vec2f};

pub type V = [f64; 2];

fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(a: V, k: f64) -> V {
    [a[0] * k, a[1] * k]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn norm(a: V) -> f64 {
    a[0].hypot(a[1])
}

/// How one end closes the ribbon beyond its chord.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum End {
    /// A half disc of the ribbon's half width.
    Round,
    /// A square end `depth` px past the chord.
    Square { depth: f64 },
    /// An end line `depth` px past the chord on the axis, turned by `angle` rad: it lies
    /// `depth + u·tan(angle)` px past the chord at `u` across the ribbon.
    Skew { depth: f64, angle: f64 },
}

impl End {
    /// How far past the chord the end lies at `u` across the ribbon.
    fn past(self, u: f64, half: f64) -> f64 {
        match self {
            Self::Round => (half * half - u * u).max(0.0).sqrt(),
            Self::Square { depth } => depth,
            Self::Skew { depth, angle } => depth + u * angle.tan(),
        }
    }
}

/// A step in the background beyond the end at `b`: `delta` DN past the line across the
/// axis `at` px beyond `b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Distractor {
    pub at: f64,
    pub delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EndScene {
    pub width: usize,
    pub height: usize,
    /// The chords' centres: the ribbon's body runs from `a` to `b`.
    pub a: V,
    pub b: V,
    pub half: f64,
    /// The end beyond `a`, and the one beyond `b`.
    pub start: End,
    pub end: End,
    pub bg: f64,
    pub fg: f64,
    pub blur: f64,
    pub distractor: Option<Distractor>,
}

/// Distance from `p` to the segment `q0`–`q1`.
fn seg_dist(p: V, q0: V, q1: V) -> f64 {
    let d = sub(q1, q0);
    let len2 = dot(d, d);
    let t = if len2 > 0.0 {
        (dot(sub(p, q0), d) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    norm(sub(p, add(q0, mul(d, t))))
}

impl EndScene {
    /// The axis's unit direction from `a` to `b`, and its normal `(−t_y, t_x)`.
    pub fn frame(&self) -> (V, V) {
        let d = sub(self.b, self.a);
        let t = mul(d, 1.0 / norm(d));
        (t, [-t[1], t[0]])
    }

    /// The walls' points on the chord at `b`: on the `−n` side, then the `+n` side.
    pub fn end_walls(&self) -> [Point2f; 2] {
        let (_, n) = self.frame();
        let p = |q: V| Point2f::new(q[0] as f32, q[1] as f32);
        [
            p(sub(self.b, mul(n, self.half))),
            p(add(self.b, mul(n, self.half))),
        ]
    }

    /// The direction out of the ribbon at `b`.
    pub fn heading(&self) -> Vec2f {
        let (t, _) = self.frame();
        Vec2f::new(t[0] as f32, t[1] as f32)
    }

    /// The signed distance from `p` to the ribbon's outline, negative inside.
    pub fn sdf(&self, p: V) -> f64 {
        let (t, n) = self.frame();
        let h = self.half;
        // In the frame of each end: `s` past its chord along its outward axis, `u` across.
        let (s_b, u) = (dot(sub(p, self.b), t), dot(sub(p, self.b), n));
        // At `a` the outward axis is `−t`, and `u` is measured along `−n` so that a skew
        // turns the same way round the ribbon's outline.
        let (s_a, u_a) = (-dot(sub(p, self.a), t), -dot(sub(p, self.a), n));
        let inside = u.abs() <= h && s_b <= self.end.past(u, h) && s_a <= self.start.past(u_a, h);
        // The boundary: two walls between the ends, and each end's own piece.
        let wall = |side: f64| {
            let q0 = add(
                self.a,
                add(mul(n, side * h), mul(t, -self.start.past(-side * h, h))),
            );
            let q1 = add(
                self.b,
                add(mul(n, side * h), mul(t, self.end.past(side * h, h))),
            );
            seg_dist(p, q0, q1)
        };
        let mut d = wall(-1.0).min(wall(1.0));
        d = d.min(self.end_piece(p, self.b, t, n, self.end));
        d = d.min(self.end_piece(p, self.a, mul(t, -1.0), mul(n, -1.0), self.start));
        if inside { -d } else { d }
    }

    /// The distance from `p` to the end piece beyond the chord at `c`, whose outward axis
    /// is `t` and across direction `n`.
    fn end_piece(&self, p: V, c: V, t: V, n: V, end: End) -> f64 {
        let h = self.half;
        match end {
            End::Round => {
                let q = sub(p, c);
                if dot(q, t) >= 0.0 {
                    (norm(q) - h).abs()
                } else {
                    norm(sub(q, mul(n, h))).min(norm(add(q, mul(n, h))))
                }
            }
            End::Square { .. } | End::Skew { .. } => {
                let q0 = add(c, add(mul(n, -h), mul(t, end.past(-h, h))));
                let q1 = add(c, add(mul(n, h), mul(t, end.past(h, h))));
                seg_dist(p, q0, q1)
            }
        }
    }

    /// The noise-free pixel means, in DN, row-major.
    pub fn render(&self) -> Vec<f64> {
        let (t, _) = self.frame();
        let mut out = Vec::with_capacity(self.width * self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                let (mut ribbon, mut step) = (0.0, 0.0);
                for i in 0..4 {
                    for j in 0..4 {
                        let q = [
                            x as f64 - 0.375 + 0.25 * f64::from(i),
                            y as f64 - 0.375 + 0.25 * f64::from(j),
                        ];
                        ribbon += phi(-self.sdf(q) / self.blur);
                        if let Some(dis) = self.distractor {
                            step += phi((dot(sub(q, self.b), t) - dis.at) / self.blur);
                        }
                    }
                }
                let delta = self.distractor.map_or(0.0, |d| d.delta);
                out.push(self.bg + (self.fg - self.bg) * ribbon / 16.0 + delta * step / 16.0);
            }
        }
        out
    }

    /// The render with seeded Gaussian noise of `sigma_dn` DN, as 8 bits.
    pub fn image(&self, sigma_dn: f64, seed: u64) -> Image<u8> {
        let mut rng = Gauss::new(seed);
        let data = self
            .render()
            .into_iter()
            .map(|v| (v + sigma_dn * rng.normal()).round().clamp(0.0, 255.0) as u8)
            .collect();
        Image::from_vec(self.width, self.height, data).expect("the scene's own size")
    }

    /// Signed distances of `pts` from the outline, px.
    pub fn distances(&self, pts: &[Point2f]) -> Vec<f64> {
        pts.iter()
            .map(|p| self.sdf([f64::from(p.x), f64::from(p.y)]))
            .collect()
    }
}

/// `Φ(z)`: the standard normal CDF, by the complementary error function's Chebyshev
/// fit (Numerical Recipes `erfcc`), to about 1e-7.
pub fn phi(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * x);
    let poly = -x * x - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let tail = 0.5 * t * poly.exp();
    if z >= 0.0 { 1.0 - tail } else { tail }
}

/// Seeded standard normal draws: xorshift64* and Box–Muller (invariant 12).
pub struct Gauss {
    state: u64,
    spare: Option<f64>,
}

impl Gauss {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            spare: None,
        }
    }

    fn unit(&mut self) -> f64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let v = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let (u1, u2) = (self.unit(), self.unit());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = std::f64::consts::TAU * u2;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}
