//! Masked native translation sweep with analytic texture and seeded noise.
use super::{Image, Lcg, Measured, mean_std};
use vision_metrology::corr::{TranslationConfig, TranslationEstimator, TranslationStatus};

fn render(shift: (f32, f32), gain: f32, offset: f32, noise: f32, seed: u64) -> Image<f32> {
    let mut rng = Lcg(seed);
    Image::from_vec(
        161,
        97,
        (0..161 * 97)
            .map(|i| {
                let x = (i % 161) as f32 - shift.0;
                let y = (i / 161) as f32 - shift.1;
                gain * (100.0
                    + 25.0 * (x * 0.17 + y * 0.13).sin()
                    + 20.0 * (x * 0.08 - y * 0.21).cos()
                    + 15.0 * (x * 0.31 + y * 0.07).sin()
                    + 10.0 * (x * 0.03 + y * 0.39).cos())
                    + offset
                    + rng.signed(noise)
            })
            .collect(),
    )
    .unwrap()
}

pub(super) fn sweep() -> Measured {
    measure(&[0.0, 2.0, 5.0])
}

pub(super) fn clean() -> Measured {
    measure(&[0.0])
}

fn measure(noises: &[f32]) -> Measured {
    let mut cells = Vec::new();
    let cfg = TranslationConfig::default();
    let mut estimator = TranslationEstimator::new();
    let mut mask = Image::new_fill(161, 97, 1u8);
    for y in 20..60 {
        for x in 40..100 {
            mask.data_mut()[y * 161 + x] = 0;
        }
    }
    for &noise in noises {
        for &dx in &[-0.8, 0.2, 0.7] {
            for &dy in &[-0.6, 0.3, 0.8] {
                let (mut ex, mut ey) = (Vec::new(), Vec::new());
                for seed in 1..=5 {
                    let a = render((0.0, 0.0), 1.0, 0.0, noise, seed * 971);
                    let b = render((dx, dy), 1.3, 17.0, noise, seed * 7919);
                    let result = estimator
                        .estimate(
                            a.as_view(),
                            b.as_view(),
                            Some(&mask.as_view()),
                            Some(&mask.as_view()),
                            None,
                            &cfg,
                        )
                        .unwrap();
                    assert_eq!(result.status, TranslationStatus::Accepted, "{result:?}");
                    let p = result.shift.unwrap();
                    ex.push(p.x - dx);
                    ey.push(p.y - dy);
                }
                cells.push(mean_std(&ex));
                cells.push(mean_std(&ey));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// White noise blurred by a Gaussian, as a function of real coordinates: 150 cosines
/// `[kx, ky, phase, amplitude]`, with a standard deviation of 25 grey levels.
struct Blurred(Vec<[f32; 4]>);

impl Blurred {
    const SIDE: usize = 96;

    fn new(sigma: f32, seed: u64) -> Self {
        let mut rng = Lcg(0x2545_F491_4F6C_DD1D ^ (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let limit = (3.0 / sigma).min(std::f32::consts::PI);
        let mut cosines: Vec<[f32; 4]> = (0..150)
            .map(|_| {
                let (kx, ky) = (rng.signed(limit), rng.signed(limit));
                let amplitude = (-0.5 * sigma * sigma * (kx * kx + ky * ky)).exp();
                [kx, ky, rng.signed(std::f32::consts::PI), amplitude]
            })
            .collect();
        let power: f32 = cosines.iter().map(|w| 0.5 * w[3] * w[3]).sum();
        cosines.iter_mut().for_each(|w| w[3] *= 25.0 / power.sqrt());
        Self(cosines)
    }

    /// The texture moved by `shift`, without noise.
    fn moved(&self, shift: [f32; 2]) -> Vec<f32> {
        let mut out = vec![128.0; Self::SIDE * Self::SIDE];
        for &[kx, ky, phase, amplitude] in &self.0 {
            // cos(a + b) from the two angles, which belong to a column and to a row.
            let columns: Vec<_> = (0..Self::SIDE)
                .map(|x| (kx * (x as f32 - shift[0])).sin_cos())
                .collect();
            for (y, row) in out
                .as_chunks_mut::<{ Self::SIDE }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let (s, c) = (ky * (y as f32 - shift[1]) + phase).sin_cos();
                for (v, (sx, cx)) in row.iter_mut().zip(&columns) {
                    *v += amplitude * (cx * c - sx * s);
                }
            }
        }
        out
    }
}

/// `clean` with Gaussian noise of 3 grey levels, rounded.
fn noisy(clean: &[f32], rng: &mut Lcg) -> Image<u8> {
    let pixels = clean.iter().map(|v| {
        let radius = (-2.0 * (1.0 - rng.next_unit()).ln()).sqrt();
        let noise = 3.0 * radius * (std::f32::consts::TAU * rng.next_unit()).cos();
        (v + noise).round().clamp(0.0, 255.0) as u8
    });
    Image::from_vec(Blurred::SIDE, Blurred::SIDE, pixels.collect()).unwrap()
}

/// The errors along x and y of 24 estimates under 3 grey levels of noise, and the mean variance
/// that they state, for each phase of three textures. The phases hold those where interpolation
/// (1/4) and noise (0 to 0.05) do most harm.
fn phases(sigma: f32) -> Vec<([Vec<f32>; 2], f32)> {
    let cfg = TranslationConfig {
        // The bias belongs to the refinement: no gate hides it.
        min_margin: 0.0,
        region_check: None,
        ..Default::default()
    };
    let mut estimator = TranslationEstimator::new();
    let mut cells = Vec::new();
    for seed in 0..3 {
        let texture = Blurred::new(sigma, seed);
        let still = texture.moved([0.0; 2]);
        for (k, [dx, dy]) in [0.0, 0.05, 0.25, 0.5, 0.75]
            .into_iter()
            .flat_map(|dx| [0.0, 0.25, 0.5].map(|dy| [dx, dy]))
            .enumerate()
        {
            let moved = texture.moved([dx, dy]);
            let mut rng = Lcg((100 * seed + k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (mut errors, mut variance) = ([Vec::new(), Vec::new()], 0.0);
            for _ in 0..24 {
                let (a, b) = (noisy(&still, &mut rng), noisy(&moved, &mut rng));
                let result = estimator.estimate(&a, &b, None, None, None, &cfg).unwrap();
                assert_eq!(result.status, TranslationStatus::Accepted, "{result:?}");
                let (p, c) = (result.shift.unwrap(), result.covariance.unwrap());
                errors[0].push(p.x - dx);
                errors[1].push(p.y - dy);
                variance += 0.5 * (c[0] + c[2]) / 24.0;
            }
            cells.push((errors, variance));
        }
    }
    cells
}

fn worst_phase(sigma: f32) -> Measured {
    let cells = phases(sigma);
    Measured::worst_of(cells.iter().flat_map(|(e, _)| e).map(|e| mean_std(e)))
}

pub(super) fn phase_sharp() -> Measured {
    worst_phase(1.0)
}

pub(super) fn phase_medium() -> Measured {
    worst_phase(1.5)
}

pub(super) fn phase_soft() -> Measured {
    worst_phase(3.0)
}

/// Over all phases together, the stated standard deviation is that of the errors about their mean.
#[test]
fn the_stated_covariance_is_that_of_the_scatter() {
    for sigma in [1.0, 1.5, 3.0] {
        let cells = phases(sigma);
        let n = cells.len() as f32;
        let stated = cells.iter().map(|(_, v)| v).sum::<f32>() / n;
        let spread = |e: &Vec<f32>| mean_std(e).1.powi(2) * 24.0 / 23.0;
        let found = cells.iter().flat_map(|(e, _)| e).map(spread).sum::<f32>() / (2.0 * n);
        let ratio = (stated / found).sqrt();
        println!(
            "blur {sigma}: stated {:.4} px, {ratio:.2} times the scatter",
            stated.sqrt()
        );
        assert!((0.85..1.1).contains(&ratio), "blur {sigma}: {ratio}");
    }
}
