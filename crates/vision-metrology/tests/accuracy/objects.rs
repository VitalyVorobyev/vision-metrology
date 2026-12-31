//! Ellipse, rectangle and slot objects of a metrology model on synthetic images: bias and
//! scatter of every parameter, and the stated standard deviation against the scatter.
//!
//! The parts are blurred by 1 px, the corners of the rectangle too. "Hidden" covers half of one
//! side, or a fifth of an ellipse, with background: some calipers find nothing, and those at the
//! border of the cover read an edge that is 0.4 to 0.6 px off. The Tukey radius of 0.3 px, five
//! times the noise of a caliper at the higher noise, rejects them. With a radius of 1 px they
//! stay in: the ellipse is up to 0.17 px off, and states 2 to 3 times its spread.
use vision_metrology::fit::{Fit, FitConfig, FitStatus, RobustLoss};
use vision_metrology::measure::{MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape};
use vision_metrology::{Ellipse2f, Image, OrientedRect2f, Point2f, Similarity2f, Slot2f, Vec2f};

use super::uncertainty::{Normal, Spread};
use super::{BRIGHT, DARK, Measured, gaussian_cdf};

const W: usize = 256;
const H: usize = 224;
/// Where the part sits: off the pixel grid.
const AT: (f32, f32) = (127.3, 111.6);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Shape {
    Ellipse,
    Rect,
    Slot,
}

#[derive(Debug, Clone, Copy)]
struct Cell {
    shape: Shape,
    /// Half length and half width.
    size: (f32, f32),
    deg: f32,
    /// Standard deviation of a pixel, against a contrast of 180.
    noise: f64,
    hidden: bool,
}

/// Light on the part at `(x, y)` in its frame, 0 to 1.
fn light(shape: Shape, (a, b): (f32, f32), x: f32, y: f32) -> f32 {
    let origin = Point2f::new(0.0, 0.0);
    match shape {
        Shape::Ellipse => {
            // Near the outline, which is all that a caliper reads, the distance to first order.
            let (u, v) = (x / a, y / b);
            let q = u.hypot(v);
            let slope = (u / a).hypot(v / b).max(1e-6);
            // One more step towards the foot takes out the curvature.
            let d = (q - 1.0) * q / slope;
            let (fx, fy) = (x - d * u / a / slope, y - d * v / b / slope);
            let (fu, fv) = (fx / a, fy / b);
            let fq = fu.hypot(fv);
            let rest = (fq - 1.0) * fq / (fu / a).hypot(fv / b).max(1e-6);
            gaussian_cdf(-(d + rest))
        }
        Shape::Rect => {
            let within = |t: f32, h: f32| gaussian_cdf(h - t) - gaussian_cdf(-h - t);
            within(x, a) * within(y, b)
        }
        Shape::Slot => {
            let slot = Slot2f {
                center: origin,
                half_length: a - b,
                radius: b,
                angle: 0.0,
            };
            gaussian_cdf(-slot.signed_distance(Point2f::new(x, y)))
        }
    }
}

struct Scene {
    clean: Vec<f32>,
    /// The pixels that a caliper can read.
    near: Vec<usize>,
}

fn scene(c: &Cell) -> Scene {
    let (s, k) = c.deg.to_radians().sin_cos();
    let (a, b) = c.size;
    let mut near = Vec::new();
    let clean = (0..W * H)
        .map(|i| {
            let (dx, dy) = ((i % W) as f32 - AT.0, (i / W) as f32 - AT.1);
            let (x, y) = (dx * k + dy * s, dy * k - dx * s);
            let inner = (x.abs() / (a - 14.0).max(1.0)).max(y.abs() / (b - 14.0).max(1.0));
            let outer = (x.abs() - a).max(y.abs() - b);
            let far = match c.shape {
                Shape::Rect => inner < 1.0,
                _ => false,
            };
            if !far && outer < 14.0 {
                near.push(i);
            }
            let cover =
                c.hidden && x > 0.0 && y > b - if c.shape == Shape::Rect { 13.0 } else { 8.0 };
            let part = if cover {
                0.0
            } else {
                light(c.shape, c.size, x, y)
            };
            DARK + (BRIGHT - DARK) * part
        })
        .collect();
    Scene { clean, near }
}

fn object(c: &Cell) -> MetrologyObject {
    let (a, b) = c.size;
    let center = Point2f::new(0.0, 0.0);
    let shape = match c.shape {
        Shape::Ellipse => MetrologyShape::Ellipse {
            center,
            semi_axes: Vec2f::new(a, b),
            angle: 0.0,
        },
        Shape::Rect => MetrologyShape::Rectangle {
            center,
            half_size: Vec2f::new(a, b),
            angle: 0.0,
        },
        Shape::Slot => MetrologyShape::Slot {
            center,
            half_length: a - b,
            radius: b,
            angle: 0.0,
        },
    };
    MetrologyObject {
        n_calipers: 16,
        caliper_half_len: 7.0,
        caliper_half_width: 2.0,
        fit: FitConfig {
            loss: RobustLoss::Tukey { c: 0.3 },
            max_iters: 100,
            ..FitConfig::default()
        },
        ..MetrologyObject::new(shape)
    }
}

/// Errors in pixels of the centre, the two lengths and the angle at the end of the part, and
/// their variances.
fn errors(c: &Cell, fit: &MetrologyFit) -> Option<[(f64, f64); 5]> {
    let (a, b) = (f64::from(c.size.0), f64::from(c.size.1));
    let truth = f64::from(c.deg).to_radians();
    let read = |m: [f32; 5], lengths: [f64; 2], v: [f64; 5]| {
        let turn = f64::from(m[4]) - truth;
        let turn = turn - std::f64::consts::PI * (turn / std::f64::consts::PI).round();
        let m = m.map(f64::from);
        [
            (m[0] - f64::from(AT.0), v[0]),
            (m[1] - f64::from(AT.1), v[1]),
            (m[2] - lengths[0], v[2]),
            (m[3] - lengths[1], v[3]),
            (turn * a, v[4] * a * a),
        ]
    };
    fn variances<M>(f: &Fit<M>, cov: Option<nalgebra::SMatrix<f64, 5, 5>>) -> Option<[f64; 5]> {
        (f.status == FitStatus::Converged)
            .then_some(cov)?
            .map(|c| std::array::from_fn(|i| c[(i, i)]))
    }
    Some(match fit {
        MetrologyFit::Ellipse(f) => {
            let Ellipse2f {
                center: p,
                semi_axes: s,
                angle,
            } = &f.model;
            read(
                [p.x, p.y, s.x, s.y, *angle],
                [a, b],
                variances(f, f.covariance())?,
            )
        }
        MetrologyFit::Rectangle(r) => {
            let f = r.rect.as_ref().ok()?;
            let OrientedRect2f {
                center: p,
                half_size: s,
                angle,
            } = f.model;
            read(
                [p.x, p.y, s.x, s.y, angle],
                [a, b],
                variances(f, f.covariance())?,
            )
        }
        MetrologyFit::Slot(r) => {
            let f = r.slot.as_ref().ok()?;
            let m = f.model;
            read(
                [m.center.x, m.center.y, m.half_length, m.radius, m.angle],
                [a - b, b],
                variances(f, f.covariance())?,
            )
        }
        _ => return None,
    })
}

fn run(c: &Cell, trials: u64) -> [Spread; 5] {
    let mut model = MetrologyModel::new();
    model
        .add(object(c))
        .expect("an object that can be measured");
    let fixture = Similarity2f::new(Vec2f::new(AT.0, AT.1), c.deg.to_radians(), 1.0);
    let scene = scene(c);
    let mut out: [Spread; 5] = Default::default();
    for trial in 0..trials {
        let mut rng = Normal::new(trial + 1);
        let mut data = scene.clean.clone();
        for &i in &scene.near {
            data[i] += (c.noise * rng.next()) as f32;
        }
        let img = Image::from_vec(W, H, data).expect("an image");
        let found = model.apply(img.as_view(), &fixture);
        let fit = &found[0]
            .as_ref()
            .unwrap_or_else(|e| panic!("{c:?}: {e}"))
            .fit;
        let got = errors(c, fit).unwrap_or_else(|| panic!("{c:?}: {fit:?}"));
        for (s, (e, v)) in out.iter_mut().zip(got) {
            s.push(e, v);
        }
    }
    out
}

fn cells(shape: Shape) -> Vec<Cell> {
    let mut out = Vec::new();
    for size in [(80.0, 40.0), (45.0, 24.0)] {
        for deg in [0.0, 17.0, 45.0] {
            for noise in [2.0, 8.0] {
                for hidden in [false, true] {
                    out.push(Cell {
                        shape,
                        size,
                        deg,
                        noise,
                        hidden,
                    });
                }
            }
        }
    }
    out
}

fn sweep(shape: Shape) -> Measured {
    let cells = cells(shape).into_iter().flat_map(|c| {
        let spreads = run(&c, 25);
        spreads.map(|s| (s.mean() as f32, s.std() as f32))
    });
    Measured::worst_of(cells)
}

pub(super) fn ellipse() -> Measured {
    sweep(Shape::Ellipse)
}

pub(super) fn rect() -> Measured {
    sweep(Shape::Rect)
}

pub(super) fn slot() -> Measured {
    sweep(Shape::Slot)
}

/// 16 calipers of 4 px stand at least 5 px apart on the large parts and closer on the small
/// ones, so only the large ones are held to it.
#[test]
fn objects_state_their_spread() {
    for shape in [Shape::Ellipse, Shape::Rect, Shape::Slot] {
        for hidden in [false, true] {
            let c = Cell {
                shape,
                size: (80.0, 40.0),
                deg: 17.0,
                noise: 8.0,
                hidden,
            };
            let spreads = run(&c, 600);
            let ratios = spreads.each_ref().map(Spread::ratio);
            println!("{shape:?} hidden {hidden}: {ratios:.3?}");
            for r in ratios {
                assert!((0.85..1.15).contains(&r), "{c:?}: {ratios:?}");
            }
        }
    }
}
