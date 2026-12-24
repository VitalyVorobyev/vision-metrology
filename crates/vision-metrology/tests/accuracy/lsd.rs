//! Accuracy sweeps for `LsdDetector`: position and angle on a long blurred edge, and the
//! ends of a bar's side.

use super::{BRIGHT, DARK, Lcg, Measured, gaussian_cdf, mean_std, straight_edge_image};
use vision_metrology::lsd::{LineSegment2f, LsdConfig, LsdDetector};
use vision_metrology::{Image, Point2f, Vec2f};

const SIZE: usize = 160;
const ANGLES_DEG: [f32; 6] = [0.0, 7.0, 30.0, 45.0, 72.0, 90.0];
const SIGMAS: [f32; 3] = [0.5, 1.0, 2.0];
const NOISES: [f32; 3] = [0.0, 2.0, 5.0];
/// Pyramid levels: full resolution and the default half resolution.
const LEVELS: &[u32] = &[0, 1];
const TRIALS_NOISY: u64 = 5;

/// One error per detected segment of the wanted line, over every cell of the sweep whose blur and
/// noise are `wanted`.
fn sweep(
    levels: &[u32],
    wanted: impl Fn(f32, f32) -> bool,
    image: impl Fn(f32, f32, f32, f32, u64) -> (Image<u8>, Vec2f, Point2f),
    errors: impl Fn(&LineSegment2f, Vec2f, Point2f, f32) -> Vec<f32>,
) -> Measured {
    let mut det = LsdDetector::new();
    let mut cells = Vec::new();
    for angle_deg in ANGLES_DEG {
        for sigma in SIGMAS {
            for lsb in NOISES.into_iter().filter(|&lsb| wanted(sigma, lsb)) {
                for &downscale_levels in levels {
                    let cfg = LsdConfig {
                        downscale_levels,
                        ..LsdConfig::default()
                    };
                    let mut errs = Vec::new();
                    for offset in [0.0f32, 0.25, 0.5] {
                        for trial in 0..if lsb > 0.0 { TRIALS_NOISY } else { 1 } {
                            let (img, n, center) =
                                image(angle_deg.to_radians(), offset, sigma, lsb, trial);
                            let origin = center + n * offset;
                            // The longest segment on the line, so a split shows up as an
                            // error at the ends.
                            let segs = det.detect(&img, &cfg).expect("a valid config");
                            let hit = segs
                                .iter()
                                .filter(|s| (middle(s) - origin).dot(&n).abs() < 3.0)
                                .max_by(|a, b| a.length.total_cmp(&b.length))
                                .unwrap_or_else(|| {
                                    panic!("no segment: {angle_deg}° σ {sigma} noise {lsb}")
                                });
                            errs.extend(errors(hit, n, origin, angle_deg));
                        }
                    }
                    cells.push(mean_std(&errs));
                }
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

fn all(_sigma: f32, _lsb: f32) -> bool {
    true
}

fn middle(s: &LineSegment2f) -> Point2f {
    nalgebra::center(&s.p1, &s.p2)
}

fn edge(angle: f32, offset: f32, sigma: f32, lsb: f32, trial: u64) -> (Image<u8>, Vec2f, Point2f) {
    straight_edge_image(SIZE, angle, offset, sigma, lsb, trial)
}

/// Normal distance of the segment's middle from the true line, in pixels.
pub(super) fn position() -> Measured {
    sweep(LEVELS, all, edge, |s, n, origin, _| {
        vec![(middle(s) - origin).dot(&n)]
    })
}

/// Angle against the true line, in degrees.
pub(super) fn angle() -> Measured {
    sweep(LEVELS, all, edge, |s, _, _, angle_deg| {
        let d = s.angle.to_degrees() - (angle_deg + 90.0);
        vec![d - 180.0 * (d / 180.0).round()]
    })
}

/// Half-length of the bar whose side is measured, in pixels.
const HALF_LEN: f32 = 45.0;

/// A bright bar whose long side through `center + n · offset` faces the dark side of `n`.
fn bar(angle: f32, offset: f32, sigma: f32, lsb: f32, trial: u64) -> (Image<u8>, Vec2f, Point2f) {
    let n = Vec2f::new(angle.cos(), angle.sin());
    let center = Point2f::new(SIZE as f32 / 2.0, SIZE as f32 / 2.0);
    let mut rng = Lcg(0xD6E8_FEB8_6659_FD93 ^ trial.wrapping_mul(0x9E37_79B9));
    let step = |d: f32| gaussian_cdf(d / sigma);
    let img = Image::from_fn(SIZE, SIZE, |x, y| {
        let p = Point2f::new(x as f32, y as f32) - center;
        let across = p.dot(&n) - offset;
        let along = p.dot(&Vec2f::new(-n.y, n.x));
        let inside = (step(across) - step(across - 24.0))
            * (step(along + HALF_LEN) - step(along - HALF_LEN));
        let v = DARK + (BRIGHT - DARK) * inside + rng.signed(lsb);
        v.round().clamp(0.0, 255.0) as u8
    });
    (img, n, center)
}

/// How far each end of the segment runs past the bar's corner, in pixels, at the default
/// half resolution. At full resolution the ±5 grey-level noise attaches stray pixels to
/// some edges, and the refinement then cuts them short.
pub(super) fn ends() -> Measured {
    ends_where(all)
}

/// The same without the cells of blur 2 px with ±5 grey levels of noise. Noise splits some sides there,
/// and those errors hide all others.
pub(super) fn ends_ordinary() -> Measured {
    ends_where(|sigma, lsb| sigma < 2.0 || lsb < 5.0)
}

fn ends_where(wanted: impl Fn(f32, f32) -> bool) -> Measured {
    sweep(&[1], wanted, bar, |s, n, origin, _| {
        let t = Vec2f::new(-n.y, n.x);
        let (a, b) = ((s.p1 - origin).dot(&t), (s.p2 - origin).dot(&t));
        vec![a.max(b) - HALF_LEN, -HALF_LEN - a.min(b)]
    })
}
