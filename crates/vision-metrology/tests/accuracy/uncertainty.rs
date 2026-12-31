//! The standard deviation that a line, circle or ellipse fit states, against the spread of
//! the fit over seeded trials.
//!
//! A ratio is the RMS of the stated standard deviation over the observed one, so 1 is right and
//! 0.9 is 10 % too small. 3000 trials leave about 2 % of noise on it. `-- --nocapture` prints
//! every case. The points are exact but for Gaussian noise across the shape; what calipers on
//! overlapping pixels do to the ratio is the last test.
//!
//! The observed spread is half the central 68 % of the values. With outliers among few points a
//! robust fit now and then keeps one of them, and lands far away. No covariance knows that. The
//! share of those trials, more than six stated deviations off, is printed and bounded, and so is
//! the ratio by the plain standard deviation, which they rule: `all` below.
use std::f64::consts::TAU;

use vision_metrology::fit::{
    Fit, FitConfig, RansacConfig, RobustLoss, fit_circle, fit_ellipse, fit_line,
};
use vision_metrology::measure::{MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape};
use vision_metrology::{Circle2f, Ellipse2f, Image, Line2f, Point2f, Similarity2f};

pub(crate) const TRIALS: u64 = 3000;

/// Seeded normal deviates.
pub(crate) struct Normal(u64);

impl Normal {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in (0, 1).
    pub(crate) fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 + 1e-17
    }

    pub(crate) fn next(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (TAU * self.unit()).cos()
    }
}

/// Values over trials with the variance stated for each.
#[derive(Default)]
pub(crate) struct Spread {
    values: Vec<f64>,
    stated: f64,
}

impl Spread {
    pub(crate) fn push(&mut self, value: f64, variance: f64) {
        self.values.push(value);
        self.stated += variance;
    }

    /// The share of values more than six stated deviations from the middle.
    pub(crate) fn stray(&self) -> f64 {
        let limit = 6.0 * (self.stated / self.values.len() as f64).sqrt();
        let mut v = self.values.clone();
        v.sort_by(f64::total_cmp);
        let middle = v[v.len() / 2];
        let stray = v.iter().filter(|&v| (v - middle).abs() > limit).count();
        stray as f64 / v.len() as f64
    }

    pub(crate) fn mean(&self) -> f64 {
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    pub(crate) fn std(&self) -> f64 {
        let mean = self.mean();
        let sum: f64 = self.values.iter().map(|v| (v - mean).powi(2)).sum();
        (sum / (self.values.len() - 1) as f64).sqrt()
    }

    /// Half the width of the central 68 % of the values, which is the standard deviation of a
    /// normal sample and does not feel a few far ones.
    pub(crate) fn width(&self) -> f64 {
        let mut v = self.values.clone();
        v.sort_by(f64::total_cmp);
        let at = |q: f64| v[(q * (v.len() - 1) as f64).round() as usize];
        0.5 * (at(0.841_345) - at(0.158_655))
    }

    /// Stated over observed.
    pub(crate) fn ratio(&self) -> f64 {
        (self.stated / self.values.len() as f64).sqrt() / self.std()
    }

    /// As [`ratio`](Self::ratio), by the central width of the values.
    pub(crate) fn central_ratio(&self) -> f64 {
        (self.stated / self.values.len() as f64).sqrt() / self.width()
    }
}

/// The contamination and the loss of a case. Lengths are in standard deviations of a point.
#[derive(Debug, Clone, Copy)]
enum Noise {
    Clean,
    /// No outliers, but a robust loss that cuts into the noise.
    CleanTukey(f64),
    CleanHuber(f64),
    /// This share of the points 8 to 16 deviations off, on either side.
    Tukey(f64, f64),
    Huber(f64, f64),
    /// No outliers and no loss, but a consensus that cuts off the noise at this distance.
    Ransac(f64),
    /// As `Tukey`, started from a consensus within the same distance.
    RansacTukey(f64, f64),
}

impl Noise {
    fn config(self, sigma: f64) -> FitConfig {
        let loss = match self {
            Self::Clean | Self::Ransac(_) => RobustLoss::None,
            Self::CleanTukey(c) | Self::Tukey(c, _) | Self::RansacTukey(c, _) => {
                RobustLoss::Tukey {
                    c: (c * sigma) as f32,
                }
            }
            Self::CleanHuber(k) | Self::Huber(k, _) => RobustLoss::Huber {
                k: (k * sigma) as f32,
            },
        };
        let ransac = match self {
            Self::RansacTukey(c, _) | Self::Ransac(c) => Some(RansacConfig {
                inlier_tol: (c * sigma) as f32,
                ..RansacConfig::default()
            }),
            _ => None,
        };
        FitConfig {
            loss,
            ransac,
            max_iters: 200,
            ..FitConfig::default()
        }
    }

    /// The displacements of `n` points.
    fn draw(self, n: usize, sigma: f64, rng: &mut Normal) -> Vec<f64> {
        let mut out: Vec<f64> = (0..n).map(|_| sigma * rng.next()).collect();
        if let Self::Tukey(_, share) | Self::Huber(_, share) | Self::RansacTukey(_, share) = self {
            for _ in 0..(share * n as f64).round() as usize {
                let i = (rng.unit() * n as f64) as usize;
                let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                out[i] = side * sigma * (8.0 + 8.0 * rng.unit());
            }
        }
        out
    }
}

const NOISES: [Noise; 8] = [
    Noise::Clean,
    Noise::CleanTukey(3.5),
    Noise::CleanHuber(1.0),
    Noise::Tukey(5.0, 0.1),
    Noise::Tukey(5.0, 0.2),
    Noise::Huber(1.5, 0.1),
    Noise::RansacTukey(5.0, 0.2),
    Noise::Ransac(3.0),
];

fn point(x: f64, y: f64) -> Point2f {
    Point2f::new(x as f32, y as f32)
}

/// One case, with a ratio per parameter.
struct Case<const P: usize> {
    central: [f64; P],
    all: [f64; P],
    /// The share of trials that landed elsewhere or state no covariance.
    stray: f64,
}

fn ratios<M, const P: usize>(
    noise: Noise,
    n: usize,
    sigma: f64,
    place: impl Fn(usize, f64) -> Point2f,
    fit: impl Fn(&[Point2f], &FitConfig) -> Fit<M>,
    read: impl Fn(&Fit<M>) -> Option<([f64; P], [f64; P])>,
) -> Case<P> {
    let mut spreads: [Spread; P] = std::array::from_fn(|_| Spread::default());
    let cfg = noise.config(sigma);
    let mut missing = 0;
    for trial in 0..TRIALS {
        let mut rng = Normal::new(trial + 1);
        let off = noise.draw(n, sigma, &mut rng);
        let pts: Vec<Point2f> = off.iter().enumerate().map(|(i, &d)| place(i, d)).collect();
        match read(&fit(&pts, &cfg)) {
            Some((values, variances)) => {
                for ((s, v), var) in spreads.iter_mut().zip(values).zip(variances) {
                    s.push(v, var);
                }
            }
            None => missing += 1,
        }
    }
    let missing = missing as f64 / TRIALS as f64;
    let stray = spreads.iter().map(Spread::stray).fold(missing, f64::max);
    Case {
        central: std::array::from_fn(|i| spreads[i].central_ratio()),
        all: std::array::from_fn(|i| spreads[i].ratio()),
        stray,
    }
}

/// The worst cases of a sweep.
struct Worst {
    name: &'static str,
    central: (f64, f64),
    /// By the plain standard deviation, over the cases without outliers.
    clean: (f64, f64),
    stray: f64,
}

impl Worst {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            central: (1.0, 1.0),
            clean: (1.0, 1.0),
            stray: 0.0,
        }
    }

    fn add<const P: usize>(&mut self, noise: Noise, case: String, c: Case<P>) {
        let text = |r: [f64; P]| r.map(|r| format!("{r:.3}")).join(" ");
        let (name, stray) = (self.name, c.stray);
        println!(
            "{name:8} {noise:?} {case} | {} | all {} | stray {stray:.4}",
            text(c.central),
            text(c.all)
        );
        let grow = |to: &mut (f64, f64), ratios: [f64; P]| {
            for r in ratios {
                assert!(r.is_finite(), "{name}: {case}");
                *to = (to.0.min(r), to.1.max(r));
            }
        };
        grow(&mut self.central, c.central);
        if matches!(
            noise,
            Noise::Clean | Noise::CleanTukey(_) | Noise::CleanHuber(_)
        ) {
            grow(&mut self.clean, c.all);
        }
        self.stray = self.stray.max(stray);
    }

    fn holds(&self, (lo, hi): (f64, f64), stray: f64) {
        println!(
            "{:8} worst {:.3?}, clean {:.3?}, stray {:.4}",
            self.name, self.central, self.clean, self.stray
        );
        for (a, b) in [self.central, self.clean] {
            assert!(a > lo && b < hi, "{}: {a} to {b}", self.name);
        }
        assert!(self.stray < stray, "{}: {} stray", self.name, self.stray);
    }
}

fn line_ratios(noise: Noise, n: usize, sigma: f64, deg: f64, len: f64, at: f64) -> Case<3> {
    let (s, c) = deg.to_radians().sin_cos();
    let place = |i: usize, d: f64| {
        let t = len * (i as f64 / (n - 1) as f64 - 0.5);
        point(at + t * c - d * s, at + t * s + d * c)
    };
    let fit = |p: &[Point2f], cfg: &FitConfig| fit_line(p, cfg).expect("a line");
    ratios(noise, n, sigma, place, fit, |f: &Fit<Line2f>| {
        let cov = f.covariance()?;
        let (dx, dy) = (f64::from(f.model.dir.x), f64::from(f.model.dir.y));
        let turn = (dy * c - dx * s).atan2(dx * c + dy * s);
        // Off the true line at a station of the truth, in its middle and past its end.
        let across = |t: f64| {
            let (x, y) = (f64::from(f.model.p.x) - at, f64::from(f.model.p.y) - at);
            let (along, off) = (x * c + y * s, y * c - x * s);
            let lever = t - along;
            let sign = if dx * c + dy * s < 0.0 { -1.0 } else { 1.0 };
            (
                off + lever * (sign * turn.sin()) / turn.cos().abs(),
                cov[(1, 1)] + lever * lever * cov[(0, 0)],
            )
        };
        let (mid, end) = (across(0.0), across(len));
        let turn = (turn.tan()).atan();
        Some(([turn, mid.0, end.0], [cov[(0, 0)], mid.1, end.1]))
    })
}

#[test]
fn a_line_states_its_spread() {
    let mut worst = Worst::new("line");
    for noise in NOISES {
        for n in [10, 32, 200] {
            for (sigma, deg, len, at) in [
                (0.1, 0.0, 100.0, 200.0),
                (0.3, 37.0, 30.0, 2000.0),
                (0.05, 90.0, 1500.0, 1000.0),
            ] {
                let r = line_ratios(noise, n, sigma, deg, len, at);
                worst.add(noise, format!("n={n} σ={sigma} {deg}° {len} px"), r);
            }
        }
    }
    worst.holds((0.8, 1.15), 0.01);
}

fn circle_ratios(noise: Noise, n: usize, sigma: f64, r: f64, arc: f64) -> Case<3> {
    let place = |i: usize, d: f64| {
        let steps = if arc >= 360.0 { n } else { n - 1 } as f64;
        let (s, c) = (0.7 + arc.to_radians() * i as f64 / steps).sin_cos();
        point(1000.0 + (r + d) * c, 700.0 + (r + d) * s)
    };
    let fit = |p: &[Point2f], cfg: &FitConfig| fit_circle(p, cfg).expect("a circle");
    ratios(noise, n, sigma, place, fit, |f: &Fit<Circle2f>| {
        let c = f.covariance()?;
        let m = f.model;
        Some((
            [m.center.x, m.center.y, m.radius].map(f64::from),
            [c[(0, 0)], c[(1, 1)], c[(2, 2)]],
        ))
    })
}

#[test]
fn a_circle_states_its_spread() {
    let mut worst = Worst::new("circle");
    for noise in NOISES {
        for n in [10, 32, 200] {
            for (sigma, r, arc) in [
                (0.1, 80.0, 360.0),
                (0.3, 10.0, 360.0),
                (0.1, 80.0, 180.0),
                (0.05, 500.0, 90.0),
                (0.05, 80.0, 60.0),
            ] {
                let v = circle_ratios(noise, n, sigma, r, arc);
                worst.add(noise, format!("n={n} σ={sigma} r={r} {arc}°"), v);
            }
        }
    }
    worst.holds((0.8, 1.15), 0.03);
}

fn ellipse_ratios(noise: Noise, n: usize, sigma: f64, (a, b): (f64, f64), arc: f64) -> Case<5> {
    let angle = -0.5f64;
    let place = |i: usize, d: f64| {
        let steps = if arc >= 360.0 { n } else { n - 1 } as f64;
        let (s, c) = (0.4 + arc.to_radians() * i as f64 / steps).sin_cos();
        let m = (b * c).hypot(a * s);
        let (x, y) = (a * c + d * b * c / m, b * s + d * a * s / m);
        let (sa, ca) = angle.sin_cos();
        point(900.0 + x * ca - y * sa, 600.0 + x * sa + y * ca)
    };
    let fit = |p: &[Point2f], cfg: &FitConfig| fit_ellipse(p, cfg).expect("an ellipse");
    ratios(noise, n, sigma, place, fit, |f: &Fit<Ellipse2f>| {
        let c = f.covariance()?;
        let m = &f.model;
        let turn = (2.0 * (f64::from(m.angle) - angle)).sin().asin() / 2.0;
        let [x, y, a, b] = [m.center.x, m.center.y, m.semi_axes.x, m.semi_axes.y].map(f64::from);
        Some(([x, y, a, b, turn], std::array::from_fn(|i| c[(i, i)])))
    })
}

#[test]
fn an_ellipse_states_its_spread() {
    let mut worst = Worst::new("ellipse");
    for noise in NOISES {
        for n in [12, 32, 200] {
            // Ten sound points for five parameters: one fit in seven keeps an outlier.
            if n < 32 && matches!(noise, Noise::Tukey(_, 0.2) | Noise::RansacTukey(..)) {
                continue;
            }
            for (sigma, axes, arc) in [
                (0.1, (80.0, 50.0), 360.0),
                (0.3, (40.0, 12.0), 360.0),
                (0.05, (300.0, 270.0), 360.0),
                (0.05, (80.0, 50.0), 240.0),
            ] {
                let v = ellipse_ratios(noise, n, sigma, axes, arc);
                worst.add(noise, format!("n={n} σ={sigma} {axes:?} {arc}°"), v);
            }
        }
    }
    worst.holds((0.8, 1.15), 0.12);
}

/// An edge at `deg` through the centre of a `size`² image, blurred by a Gaussian of 1 px, with
/// independent noise of `noise` levels on every pixel that a caliper of ±8 px can read.
fn noisy_edge(size: usize, deg: f64, noise: f64, rng: &mut Normal) -> Image<f32> {
    let (s, c) = deg.to_radians().sin_cos();
    let mid = size as f64 / 2.0;
    let data = (0..size * size)
        .map(|i| {
            let (x, y) = ((i % size) as f64 - mid, (i / size) as f64 - mid);
            let d = y * c - x * s;
            if d.abs() > 14.0 {
                return if d > 0.0 { 180.0 } else { 60.0 };
            }
            (60.0 + 120.0 * f64::from(super::gaussian_cdf(d as f32)) + noise * rng.next()) as f32
        })
        .collect();
    Image::from_vec(size, size, data).expect("an image")
}

/// Ratios for the angle and the offset of a line of 24 calipers of `width` px, `spacing` px
/// apart.
fn caliper_ratios(spacing: f64, half_width: f64, deg: f64) -> [f64; 2] {
    const N: usize = 24;
    let (s, c) = deg.to_radians().sin_cos();
    let reach = spacing * (N - 1) as f64 / 2.0;
    let size = (2.0 * (reach + half_width) + 30.0).ceil() as usize;
    let mid = size as f64 / 2.0;
    let at = |t: f64| point(mid + t * c, mid + t * s);
    let mut object = MetrologyObject::new(MetrologyShape::Line {
        a: at(-reach),
        b: at(reach),
    });
    object.n_calipers = N;
    object.caliper_half_width = half_width as f32;
    object.caliper_half_len = 8.0;
    let mut model = MetrologyModel::new();
    model.add(object).expect("an object that can be measured");
    let mut spreads: [Spread; 2] = Default::default();
    for trial in 0..400 {
        let img = noisy_edge(size, deg, 6.0, &mut Normal::new(trial + 1));
        let found = model.apply(img.as_view(), &Similarity2f::identity());
        let MetrologyFit::Line(f) = &found[0].as_ref().expect("a line").fit else {
            panic!("a line")
        };
        let cov = f.covariance().expect("a covariance");
        let (x, y) = (f64::from(f.model.p.x) - mid, f64::from(f.model.p.y) - mid);
        let (dx, dy) = (f64::from(f.model.dir.x), f64::from(f.model.dir.y));
        spreads[0].push(((dy * c - dx * s) / (dx * c + dy * s)).atan(), cov[(0, 0)]);
        spreads[1].push(y * c - x * s, cov[(1, 1)]);
    }
    spreads.map(|s| s.ratio())
}

/// Calipers that share pixels have errors in common, and the residuals do not show them.
///
/// With calipers of the width `W` at a spacing `s`, each pixel is read `W / s` times, so the
/// stated deviation is too small by about the root of that. The interpolation widens a caliper by
/// about a pixel, and two side by side still share some.
#[test]
fn overlapping_calipers_state_too_little() {
    for (half_width, deg) in [(3.0, 0.0), (5.0, 17.0)] {
        for (share, lo, hi) in [
            (4.0, 0.9, 1.1),
            (4.0 / 3.0, 0.9, 1.1),
            (1.0, 0.82, 1.0),
            (0.5, 0.55, 0.72),
            (0.25, 0.33, 0.49),
        ] {
            let width = 2.0 * half_width;
            let spacing: f64 = width * share;
            let ratios = caliper_ratios(spacing, half_width, deg);
            println!(
                "calipers {width} px wide, {spacing:.1} px apart, {deg}°: angle and offset \
                 {ratios:.3?}"
            );
            for r in ratios {
                assert!(r > lo && r < hi, "{width} px wide, {spacing} px apart: {r}");
            }
        }
    }
}

/// A part that is not quite an ellipse, and no outlier: the fit does not follow the points that
/// happen to agree and drop the rest.
#[test]
fn a_form_error_does_not_pull_a_robust_ellipse() {
    const FITS: usize = 1000;
    for (n, form, c) in [(16, 0.2, 0.3), (32, 0.5, 0.75)] {
        let cfg = FitConfig {
            loss: RobustLoss::Tukey { c },
            ..FitConfig::default()
        };
        let mut rng = Normal::new(17);
        let (mut errors, mut ratios) = (Vec::new(), Vec::new());
        for _ in 0..FITS {
            let phase = TAU * rng.unit();
            let start = rng.unit();
            let pts: Vec<Point2f> = (0..n)
                .map(|i| {
                    let a = TAU * (f64::from(i) + start) / f64::from(n);
                    let (s, c) = a.sin_cos();
                    let off = form * (3.0 * a + phase).cos() + 0.05 * rng.next();
                    let normal = (36.0 * c).hypot(60.0 * s);
                    point(
                        300.0 + 60.0 * c + off * 36.0 * c / normal,
                        200.0 + 36.0 * s + off * 60.0 * s / normal,
                    )
                })
                .collect();
            let fit = fit_ellipse(&pts, &cfg).expect("an ellipse");
            let error = (f64::from(fit.model.semi_axes.x) - 60.0).abs();
            errors.push(error);
            ratios.extend(fit.covariance().map(|v| error / v[(2, 2)].sqrt()));
        }
        let central = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() * 68 / 100]
        };
        let (error, ratio) = (central(&mut errors), central(&mut ratios));
        println!("form error, {n} points: semi-major off by {error:.3} px, {ratio:.2} sigma");
        assert!(error < 0.25, "{n} points: {error} px");
        assert!(ratio < 2.0, "{n} points: {ratio} sigma");
    }
}
