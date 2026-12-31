//! Convergence basins: how far a prior may be off the ribbon and still converge.
//!
//! The fixtures are the arc (R = 150 px) and the sine of `tests/ribbon.rs` with a ribbon 30 px
//! wide, blurred by σ = 1.2 px, under 2 DN of seeded noise. They are tracked with the
//! default config, except that `min_width` is 20 px: the default 30 px would sit on the
//! ribbon's own width. A prior is the truth from 15 px in from each end, a vertex every
//! 4 px, perturbed by one of:
//! - a translation of `m` px along the true normal (a parallel curve);
//! - a rotation of `m` degrees about the prior's midpoint;
//! - a sine of amplitude `m` px along the normal, at a wavelength of `L/2` or `L/4`;
//! - a Gaussian bump of `m` px at the middle, σ_b = 5 or 15 px of arc;
//! - a 5 px translation plus the rotation, or plus the σ_b = 15 bump.
//!
//! A prior has converged when every refined station with truth is within
//! [`CONVERGED_PX`] of the true centreline after the configured passes. A basin is the
//! largest magnitude that converges: [`basin`] walks up in coarse steps to the first
//! failure, then bisects. The pinned basins must not shrink by more than 10%.
//!
//! A translation beyond `max_offset + max_width/2` plus a margin finds nothing, and at no
//! translation does a station take anything but the ribbon for a hit.

use std::f64::consts::TAU;

use super::ribbon_scene::{Curve, P2, RibbonShape, Scene, Width};
use super::{BG, FG, SIZE, arc, errors, open, prior, sine};
use vision_metrology::measure::{RibbonConfig, RibbonStop, RibbonTracker};
use vision_metrology::{Image, Point2f};

const WIDTH: f64 = 30.0;
const SIGMA: f64 = 1.2;
const NOISE_DN: f64 = 2.0;
/// A prior has converged when no refined station with truth is further than this, px,
/// from the true centreline.
const CONVERGED_PX: f64 = 0.1;
/// The fixed translation of the combined perturbations, px.
const SHIFT: f64 = 5.0;

struct Fixture {
    name: &'static str,
    shape: RibbonShape,
    img: Image<u8>,
}

fn fixture(name: &'static str, curve: Curve, seed: u64) -> Fixture {
    let shape = RibbonShape::new(curve, Width::Const(WIDTH));
    let img = Scene::new(SIZE.0, SIZE.1, shape.clone(), BG, FG, SIGMA)
        .render()
        .noisy(NOISE_DN, seed)
        .to_u8();
    Fixture { name, shape, img }
}

fn fixtures() -> [Fixture; 2] {
    [fixture("arc", arc(), 23), fixture("sine", sine(), 29)]
}

/// The default config, with a width range that holds the 30 px ribbon with room.
fn config() -> RibbonConfig {
    RibbonConfig {
        min_width: 20.0,
        ..RibbonConfig::default()
    }
}

/// How a prior is moved off the truth; the magnitude `m` is the basin's variable.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Perturbation {
    /// `m` px along the true normal.
    Translate,
    /// `m` degrees about the prior's midpoint.
    Rotate,
    /// `m·sin(2π·cycles·s/L)` px along the normal.
    Sine { cycles: f64 },
    /// `m·exp(−(s − L/2)²/(2σ_b²))` px along the normal.
    Bump { sigma: f64 },
    /// [`SHIFT`] px along the normal, then `m` degrees about the midpoint.
    ShiftRotate,
    /// [`SHIFT`] px along the normal plus a σ_b = 15 px bump of `m` px.
    ShiftBump,
}

impl Perturbation {
    /// The perturbed prior, from 15 px in from each end.
    fn prior(self, shape: &RibbonShape, m: f64) -> Vec<Point2f> {
        let len = shape.length();
        let bump = |a: f64, sigma: f64, s: f64| {
            a * (-(s - 0.5 * len).powi(2) / (2.0 * sigma * sigma)).exp()
        };
        let bend = |s: f64| match self {
            Self::Translate => m,
            Self::Rotate => 0.0,
            Self::Sine { cycles } => m * (TAU * cycles * s / len).sin(),
            Self::Bump { sigma } => bump(m, sigma, s),
            Self::ShiftRotate => SHIFT,
            Self::ShiftBump => SHIFT + bump(m, 15.0, s),
        };
        let pts = prior(shape, 15.0, len - 15.0, P2::new(0.0, 0.0), bend);
        if !matches!(self, Self::Rotate | Self::ShiftRotate) {
            return pts;
        }
        let mid = pts[pts.len() / 2];
        let (s, c) = (m.to_radians() as f32).sin_cos();
        pts.iter()
            .map(|p| {
                let v = p - mid;
                Point2f::new(mid.x + c * v.x - s * v.y, mid.y + s * v.x + c * v.y)
            })
            .collect()
    }

    /// The walk: coarse step, resolution and the largest magnitude tried.
    fn walk(self) -> (f64, f64, f64) {
        match self {
            Self::Translate | Self::Rotate | Self::ShiftRotate => (1.0, 0.1, 40.0),
            Self::Sine { .. } | Self::Bump { .. } | Self::ShiftBump => (0.5, 0.05, 30.0),
        }
    }
}

/// The largest magnitude that converges with every coarse step below it: a walk up by
/// `coarse` to `max`, then a bisection between the last success and the first failure
/// down to `resolution`.
fn basin(coarse: f64, resolution: f64, max: f64, mut ok: impl FnMut(f64) -> bool) -> f64 {
    let mut good = 0.0;
    let mut m = coarse;
    let mut bad = loop {
        if m > max + 1e-9 {
            return good;
        }
        if !ok(m) {
            break m;
        }
        good = m;
        m += coarse;
    };
    while bad - good > resolution + 1e-9 {
        let mid = 0.5 * (good + bad);
        if ok(mid) {
            good = mid;
        } else {
            bad = mid;
        }
    }
    good
}

/// The basin of `p` on `f`.
fn basin_of(f: &Fixture, tracker: &mut RibbonTracker, p: Perturbation) -> f64 {
    let (coarse, resolution, max) = p.walk();
    basin(coarse, resolution, max, |m| {
        let prior = open(&p.prior(&f.shape, m));
        let got = tracker
            .track(f.img.as_view(), &prior, None)
            .expect("tracked");
        let (center, _, n) = errors(&got, &f.shape);
        n > 0 && got.track.stop != RibbonStop::TooFewValid && center < CONVERGED_PX
    })
}

/// Each perturbation with its measured basin on the arc and on the sine, with the default
/// config; px, or degrees for a rotation. Their docs table is in `docs/performance.md`.
const PINNED: [(Perturbation, f64, f64); 8] = [
    (Perturbation::Translate, 15.0, 15.0),
    (Perturbation::Rotate, 21.0, 15.9),
    (Perturbation::Sine { cycles: 2.0 }, 7.22, 12.78),
    (Perturbation::Sine { cycles: 4.0 }, 3.31, 4.12),
    (Perturbation::Bump { sigma: 5.0 }, 0.91, 0.69),
    (Perturbation::Bump { sigma: 15.0 }, 15.47, 16.41),
    (Perturbation::ShiftRotate, 16.9, 16.3),
    (Perturbation::ShiftBump, 10.34, 10.03),
];

#[test]
fn the_basins_hold() {
    for (k, f) in fixtures().iter().enumerate() {
        let mut tracker = RibbonTracker::new(config()).expect("a valid config");
        for (p, arc, sine) in PINNED {
            let pinned = [arc, sine][k];
            let got = basin_of(f, &mut tracker, p);
            eprintln!("{} {p:?}: basin {got:.2} (pinned {pinned})", f.name);
            assert!(
                got >= 0.9 * pinned,
                "{} {p:?}: the basin shrank to {got:.2} from {pinned}",
                f.name
            );
        }
    }
}

#[test]
fn a_translation_beyond_the_reach_never_locks_on() {
    // Beyond max_offset + max_width/2 + 5 px, no strip holds both of the ribbon's edges.
    let cfg = config();
    let beyond = f64::from(cfg.track.max_offset + 0.5 * cfg.max_width) + 5.0;
    let mut tracker = RibbonTracker::new(cfg).expect("a valid config");
    for f in fixtures() {
        for d in [16.0, 20.0, 30.0, 45.0, beyond, beyond + 20.0] {
            for d in [d, -d] {
                let prior = Perturbation::Translate.prior(&f.shape, d);
                let got = tracker
                    .track(f.img.as_view(), &open(&prior), None)
                    .expect("tracked");
                // A hit, if any, is the ribbon: its centre on the true centreline.
                for smp in &got.samples {
                    if let Ok(hit) = smp.hit {
                        let off = f.shape.nearest(hit.pair.center).1;
                        assert!(off.abs() < 0.5, "{} at {d} px: a hit {off} px off", f.name);
                    }
                }
                if d.abs() >= beyond {
                    assert_eq!(got.track.stop, RibbonStop::TooFewValid, "{} at {d}", f.name);
                    assert_eq!(got.summary.support, 0.0, "{} at {d}", f.name);
                }
            }
        }
    }
}
