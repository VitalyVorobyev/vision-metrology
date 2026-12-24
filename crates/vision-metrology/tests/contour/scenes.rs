//! Rendered scenes whose boundaries are known curves, and the score of the joins made on them.

use vision_metrology::contour::{ContourBuildConfig, ContourGraph, build_graph_from_edgels};
use vision_metrology::{Edge2DConfig, Edge2DDetector, Image, Point2f};

/// The range of the random angles. Not `TAU`: the published table compares rules on scenes drawn
/// with this value.
#[allow(clippy::approx_constant)]
const TURN: f32 = 6.28;

/// Seeded xorshift64* with Box–Muller normals.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
    pub fn normal(&mut self) -> f32 {
        let (a, b) = (self.unit().max(1e-9), self.unit());
        (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
    }
    pub fn within(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// A true boundary, sampled every half pixel or finer.
pub struct Boundary {
    pub points: Vec<Point2f>,
    pub closed: bool,
}

impl Boundary {
    pub fn line(a: (f32, f32), b: (f32, f32)) -> Self {
        let n = (2.0 * (b.0 - a.0).hypot(b.1 - a.1)).ceil() as usize;
        let points = (0..=n)
            .map(|i| i as f32 / n as f32)
            .map(|t| Point2f::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t))
            .collect();
        Self {
            points,
            closed: false,
        }
    }
    pub fn circle(c: (f32, f32), r: f32) -> Self {
        let n = (13.0 * r) as usize;
        let points = (0..n)
            .map(|i| (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos())
            .map(|(s, k)| Point2f::new(c.0 + r * k, c.1 + r * s))
            .collect();
        Self {
            points,
            closed: true,
        }
    }
    fn distance(&self, p: Point2f) -> f32 {
        self.points
            .iter()
            .map(|q| (q - p).norm())
            .fold(f32::INFINITY, f32::min)
    }
}

pub struct Scene {
    pub graph: ContourGraph,
    pub truth: Vec<Boundary>,
}

pub const SIZE: usize = 96;

/// Render `level` with 4 × 4 samples a pixel, add noise, detect, cut the edgels within `gap / 2`
/// of each point of `cuts`, and build the graph.
pub fn scene(
    level: impl Fn(f32, f32) -> f32,
    truth: Vec<Boundary>,
    cuts: &[(Point2f, f32)],
    noise: f32,
    rng: &mut Rng,
) -> Scene {
    let mut data = Vec::with_capacity(SIZE * SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let mut sum = 0.0;
            for j in 0..4 {
                for i in 0..4 {
                    let at = |v: usize, k: usize| v as f32 - 0.375 + 0.25 * k as f32;
                    sum += level(at(x, i), at(y, j));
                }
            }
            data.push(
                (sum / 16.0 + noise * rng.normal())
                    .round()
                    .clamp(0.0, 255.0) as u8,
            );
        }
    }
    let image = Image::from_vec(SIZE, SIZE, data).unwrap();
    let mut edgels = Edge2DDetector::new()
        .detect(&image, &Edge2DConfig::default())
        .unwrap();
    edgels.retain(|e| cuts.iter().all(|&(c, gap)| (e.p - c).norm() > 0.5 * gap));
    let graph = build_graph_from_edgels(
        SIZE,
        SIZE,
        &edgels,
        &ContourBuildConfig {
            min_component_size: 4,
            ..Default::default()
        },
    );
    Scene { graph, truth }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Score {
    /// Joins along one boundary.
    pub right: usize,
    /// Joins that leave a boundary.
    pub wrong: usize,
    /// Joins with neither end on a known boundary, within the texture: neither right nor wrong.
    pub unknown: usize,
    /// Samples of the boundaries near the graph, near their best edge, and near their best chain.
    pub graph: usize,
    pub edge: usize,
    pub chain: usize,
    /// Closed boundaries whose best chain is closed and whole.
    pub closed: usize,
    pub loops: usize,
}

impl Score {
    pub fn add(&mut self, o: Score) {
        self.right += o.right;
        self.wrong += o.wrong;
        self.unknown += o.unknown;
        self.graph += o.graph;
        self.edge += o.edge;
        self.chain += o.chain;
        self.closed += o.closed;
        self.loops += o.loops;
    }
}

/// Which boundary the last 8 px of `points` lie on.
fn label<'a>(
    truth: &[Boundary],
    points: impl Iterator<Item = &'a Point2f> + Clone,
) -> Option<usize> {
    let mean = |b: &Boundary| {
        let (mut s, mut n) = (0.0, 0);
        for p in points.clone().take(8) {
            s += b.distance(*p);
            n += 1;
        }
        s / n as f32
    };
    (0..truth.len())
        .map(|i| (mean(&truth[i]), i))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|&(d, _)| d < 1.0)
        .map(|(_, i)| i)
}

/// `chains`: the edges of each chain in order, with whether they run backwards, and whether it is
/// closed.
pub fn score(scene: &Scene, chains: &[(Vec<(usize, bool)>, bool)]) -> Score {
    let edges = &scene.graph.edges;
    let mut s = Score::default();
    for (list, closed) in chains {
        let mut pairs: Vec<_> = list.windows(2).map(|w| (w[0], w[1])).collect();
        if *closed && !(list.len() == 1 && edges[list[0].0].is_loop) {
            pairs.push((*list.last().unwrap(), list[0]));
        }
        for ((a, ra), (b, rb)) in pairs {
            let end = |e: usize, back: bool| {
                let p = &edges[e].points;
                if back {
                    label(&scene.truth, p.iter())
                } else {
                    label(&scene.truth, p.iter().rev())
                }
            };
            // `a` is left at its end, `b` entered at its start.
            match (end(a, ra), end(b, !rb)) {
                (None, None) => s.unknown += 1,
                (x, y) if x == y => s.right += 1,
                _ => s.wrong += 1,
            }
        }
    }
    for b in &scene.truth {
        let near = |ids: &[usize]| {
            b.points
                .iter()
                .step_by(2)
                .filter(|q| {
                    ids.iter()
                        .any(|&e| edges[e].points.iter().any(|p| (p - *q).norm() < 1.5))
                })
                .count()
        };
        let all: Vec<usize> = (0..edges.len()).collect();
        let whole = near(&all);
        s.graph += whole;
        s.edge += all.iter().map(|&e| near(&[e])).max().unwrap_or(0);
        let (best, closed) = chains
            .iter()
            .map(|(l, c)| (near(&l.iter().map(|e| e.0).collect::<Vec<_>>()), *c))
            .max()
            .unwrap_or((0, false));
        s.chain += best;
        if b.closed {
            s.loops += 1;
            s.closed += usize::from(closed && best * 20 >= whole * 19);
        }
    }
    s
}

/// A line through `c` at the angle `a`, long enough to leave the image.
fn through(c: (f32, f32), a: f32) -> ((f32, f32), (f32, f32)) {
    let (s, k) = a.sin_cos();
    (
        (c.0 - 90.0 * k, c.1 - 90.0 * s),
        (c.0 + 90.0 * k, c.1 + 90.0 * s),
    )
}

/// Signed distance to that line.
fn beside(c: (f32, f32), a: f32, x: f32, y: f32) -> f32 {
    let (s, k) = a.sin_cos();
    k * (y - c.1) - s * (x - c.0)
}

pub const KINDS: [&str; 10] = [
    "rim, gaps",
    "rim, texture",
    "ring, texture, gaps",
    "T",
    "X",
    "Y",
    "bar, gaps",
    "stairs, gaps",
    "pads in a row",
    "rim on a line",
];

/// Scene `kind` with gaps of `gap` px where the kind has them.
pub fn make(kind: usize, gap: f32, noise: f32, rng: &mut Rng) -> Scene {
    let c = (48.0 + rng.within(-3.0, 3.0), 48.0 + rng.within(-3.0, 3.0));
    let a = rng.within(0.0, std::f32::consts::PI);
    let spread = 4.0 + 16.0 * rng.unit();
    // Blocks of random grey, turned with the scene.
    let blocks: Vec<f32> = (0..400).map(|_| rng.within(-1.0, 1.0)).collect();
    let texture = move |x: f32, y: f32| {
        let (s, k) = a.sin_cos();
        let (u, v) = (k * x + s * y + 160.0, k * y - s * x + 160.0);
        blocks[(u / 16.0) as usize % 20 * 20 + (v / 16.0) as usize % 20]
    };
    let far = |x: f32, y: f32| (x - c.0).hypot(y - c.1);
    let on_rim = |r: f32, t: f32| Point2f::new(c.0 + r * t.cos(), c.1 + r * t.sin());
    match kind {
        0..=2 => {
            let r = [28.0, 19.0, 19.0][kind];
            let wide = r + 6.0;
            let level = |x: f32, y: f32| {
                let d = far(x, y);
                if d < r {
                    40.0
                } else if kind == 2 && d < wide {
                    200.0
                } else if kind == 0 {
                    130.0
                } else {
                    130.0 + 60.0 * texture(x, y)
                }
            };
            let mut truth = vec![Boundary::circle(c, r)];
            let mut cuts = Vec::new();
            if kind != 1 {
                for _ in 0..2 {
                    cuts.push((on_rim(r, rng.within(0.0, TURN)), gap));
                }
            }
            if kind == 2 {
                truth.push(Boundary::circle(c, wide));
                cuts.push((on_rim(wide, rng.within(0.0, TURN)), gap));
            }
            scene(level, truth, &cuts, noise, rng)
        }
        3 => {
            let stem = a + rng.within(1.0, 2.1);
            let (p, q) = through(c, a);
            let (_, end) = through(c, stem);
            let level = |x: f32, y: f32| {
                if beside(c, a, x, y) < 0.0 {
                    40.0
                } else if beside(c, stem, x, y) < 0.0 {
                    150.0
                } else {
                    95.0
                }
            };
            scene(
                level,
                vec![Boundary::line(p, q), Boundary::line(c, end)],
                &[],
                noise,
                rng,
            )
        }
        4 => {
            let other = a + rng.within(0.7, 2.4);
            let (p, q) = through(c, a);
            let (r, s) = through(c, other);
            let level = |x: f32, y: f32| {
                40.0 + 70.0 * f32::from(beside(c, a, x, y) < 0.0)
                    + 55.0 * f32::from(beside(c, other, x, y) < 0.0)
            };
            scene(
                level,
                vec![Boundary::line(p, q), Boundary::line(r, s)],
                &[],
                noise,
                rng,
            )
        }
        5 => {
            let rays: Vec<f32> = (0..3).map(|i| a + 2.0944 * i as f32).collect();
            let level = |x: f32, y: f32| {
                let t = ((y - c.1).atan2(x - c.0) - a).rem_euclid(std::f32::consts::TAU);
                [50.0, 110.0, 190.0][((t / 2.0944) as usize).min(2)]
            };
            let truth = rays
                .iter()
                .map(|&r| Boundary::line(c, through(c, r).1))
                .collect();
            scene(level, truth, &[], noise, rng)
        }
        6 | 7 => {
            let (s, k) = a.sin_cos();
            let c2 = (c.0 - spread * s, c.1 + spread * k);
            let (p, q) = through(c, a);
            let (r, t) = through(c2, a);
            let level = |x: f32, y: f32| {
                let d = beside(c, a, x, y);
                if d < 0.0 {
                    50.0
                } else if d < spread {
                    120.0
                } else if kind == 6 {
                    50.0
                } else {
                    190.0
                }
            };
            // The two gaps lie side by side or apart.
            let at = rng.within(-12.0, 12.0);
            let cuts = [
                (Point2f::new(c.0, c.1), gap),
                (Point2f::new(c2.0 + at * k, c2.1 + at * s), gap),
            ];
            scene(
                level,
                vec![Boundary::line(p, q), Boundary::line(r, t)],
                &cuts,
                noise,
                rng,
            )
        }
        8 => {
            // Pads 16 × 24 px, `gap` + 3 px apart: their sides are in line.
            let pitch = 16.0 + gap + 3.0;
            let (s, k) = a.sin_cos();
            let mut truth = Vec::new();
            for i in -1i32..=1 {
                let m = i as f32 * pitch;
                let at = |u: f32, v: f32| (c.0 + k * (m + u) - s * v, c.1 + s * (m + u) + k * v);
                let corners = [
                    at(-8.0, -12.0),
                    at(8.0, -12.0),
                    at(8.0, 12.0),
                    at(-8.0, 12.0),
                ];
                let mut points = Vec::new();
                for j in 0..4 {
                    points.extend(Boundary::line(corners[j], corners[(j + 1) % 4]).points);
                }
                truth.push(Boundary {
                    points,
                    closed: true,
                });
            }
            let level = |x: f32, y: f32| {
                let u = k * (x - c.0) + s * (y - c.1);
                let v = k * (y - c.1) - s * (x - c.0);
                let near = (u / pitch).round().clamp(-1.0, 1.0) * pitch;
                if (u - near).abs() < 8.0 && v.abs() < 12.0 {
                    170.0
                } else {
                    60.0
                }
            };
            scene(level, truth, &[], noise, rng)
        }
        _ => {
            // A hole whose rim meets the edge between two greys.
            let r = 19.0;
            let off = rng.within(-15.0, 15.0);
            let (s, k) = a.sin_cos();
            let c2 = (c.0 - off * s, c.1 + off * k);
            let (p, q) = through(c2, a);
            let half = (r * r - off * off).sqrt();
            let level = |x: f32, y: f32| {
                if far(x, y) < r {
                    30.0
                } else if beside(c2, a, x, y) < 0.0 {
                    110.0
                } else {
                    180.0
                }
            };
            let truth = vec![
                Boundary::circle(c, r),
                Boundary::line(p, (c2.0 - half * k, c2.1 - half * s)),
                Boundary::line((c2.0 + half * k, c2.1 + half * s), q),
            ];
            scene(
                level,
                truth,
                &[(on_rim(r, rng.within(0.0, TURN)), gap)],
                noise,
                rng,
            )
        }
    }
}
