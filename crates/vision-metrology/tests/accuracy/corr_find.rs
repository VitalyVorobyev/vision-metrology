//! `corr::find` and the correlation peak of `corr::displacement` on oblique texture: detail that
//! is fine across one slanted direction and coarse along it, whose correlation peak is an
//! ellipse with slanted axes. The texture is a function of real coordinates, so every pose is
//! exact.
use super::{Image, Lcg, Measured, Rect2f, Refine, mean_std};
use vision_metrology::corr::{
    CorrConfig, CorrTemplate, CorrTemplateConfig, DisplacementConfig, displacement, find,
};

const SIZE: usize = 112;
const MIDDLE: f32 = (SIZE - 1) as f32 / 2.0;
/// The template: an even size, so that its centre lies between pixels.
const SIDE: f32 = 64.0;
const RECT: Rect2f = Rect2f {
    x: 24.0,
    y: 24.0,
    width: SIDE,
    height: SIDE,
};
/// The angle of the fine direction, degrees.
const SLANTS: [f32; 4] = [20.0, 45.0, -30.0, 70.0];
const NOISE: f32 = 1.0;

/// Cosines of up to 0.9 rad/px across the slant and 0.15 along it.
struct Texture(Vec<[f32; 4]>);

impl Texture {
    fn new(slant: f32) -> Self {
        let mut rng = Lcg(0xD1B5_4A32_D192_ED03 ^ u64::from(slant.to_bits()));
        let (s, c) = slant.to_radians().sin_cos();
        Self(
            (0..40)
                .map(|_| {
                    let (across, along) = (rng.signed(0.9), rng.signed(0.15));
                    let amplitude = (-1.5 * across * across).exp();
                    let phase = rng.signed(std::f32::consts::PI);
                    let k = (across * c - along * s, across * s + along * c);
                    [k.0, k.1, amplitude, phase]
                })
                .collect(),
        )
    }

    /// The texture turned by `degrees` about the middle of the image and moved by `shift`.
    fn render(&self, shift: (f32, f32), degrees: f32, seed: u64) -> Image<u8> {
        let mut rng = Lcg(0x9E37_79B9_7F4A_7C15 ^ (seed + 1).wrapping_mul(0x2545_F491_4F6C_DD1D));
        let (s, c) = degrees.to_radians().sin_cos();
        let pixels = (0..SIZE * SIZE).map(|i| {
            let x = (i % SIZE) as f32 - MIDDLE - shift.0;
            let y = (i / SIZE) as f32 - MIDDLE - shift.1;
            let (x, y) = (c * x + s * y, -s * x + c * y);
            let wave = |k: &[f32; 4]| k[2] * (k[0] * x + k[1] * y + k[3]).cos();
            let v = 128.0 + 9.0 * self.0.iter().map(wave).sum::<f32>() + rng.signed(NOISE);
            v.round().clamp(0.0, 255.0) as u8
        });
        Image::from_vec(SIZE, SIZE, pixels.collect()).expect("valid image")
    }
}

/// Eight subpixel phases, spread over both axes.
fn phases() -> impl Iterator<Item = (f32, f32)> {
    (0..8u8).map(|k| (f32::from(k) / 8.0, f32::from(3 * k % 8) / 8.0))
}

/// The error of each number that `run` returns for `(reference, scene, shift, degrees)`, over
/// all textures, phases and angles. Three noise trials are a cell.
fn sweep<const N: usize>(
    angles: &[f32],
    run: impl Fn(&Image<u8>, &Image<u8>, (f32, f32), f32) -> [f32; N],
) -> Measured {
    let mut cells = Vec::new();
    for slant in SLANTS {
        let texture = Texture::new(slant);
        let reference = texture.render((0.0, 0.0), 0.0, 0);
        for shift in phases() {
            for &degrees in angles {
                let mut errors = [const { Vec::new() }; N];
                for trial in 1..=3 {
                    let scene = texture.render(shift, degrees, trial);
                    let e = run(&reference, &scene, shift, degrees);
                    errors.iter_mut().zip(e).for_each(|(all, e)| all.push(e));
                }
                cells.extend(errors.iter().map(|e| mean_std(e)));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

/// `(x, y, angle in degrees)` errors of the best match.
fn found(
    rotation: bool,
    reference: &Image<u8>,
    scene: &Image<u8>,
    shift: (f32, f32),
    turn: f32,
) -> [f32; 3] {
    let compile = CorrTemplateConfig {
        rotation,
        ..Default::default()
    };
    let template = CorrTemplate::from_image(reference, RECT, &compile).expect("a textured patch");
    let cfg = CorrConfig {
        rotation,
        ..Default::default()
    };
    let m = find(&template, scene, &cfg)
        .expect("a valid config")
        .expect("a match");
    [
        m.position.x - MIDDLE - shift.0,
        m.position.y - MIDDLE - shift.1,
        m.angle.to_degrees() - turn,
    ]
}

const TURNS: [f32; 3] = [-7.3, 3.4, 131.0];

pub(super) fn upright() -> Measured {
    sweep(&[0.0], |a, b, s, t| {
        let [x, y, _] = found(false, a, b, s, t);
        [x, y]
    })
}

pub(super) fn turned() -> Measured {
    sweep(&TURNS, |a, b, s, t| {
        let [x, y, _] = found(true, a, b, s, t);
        [x, y]
    })
}

pub(super) fn turned_angle() -> Measured {
    sweep(&TURNS, |a, b, s, t| [found(true, a, b, s, t)[2]])
}

/// The correlation peak of `displacement`, without its Lucas–Kanade stage.
pub(super) fn displacement_peak() -> Measured {
    sweep(&[0.0], |a, b, shift, _| {
        let cfg = DisplacementConfig {
            window: RECT,
            search: (4, 4),
            refine: Refine::None,
            min_score: None,
        };
        let d = displacement(a, b, &cfg).expect("a valid config");
        let d = d.shift.expect("a textured window");
        [d.x - shift.0, d.y - shift.1]
    })
}
