//! Measured bead ends (`measure::BeadCapper`, and `BeadTracker` with `BeadConfig::ends`) on
//! the end fixture (`tests/bead/end_scene.rs`): a straight light bead 20 px wide, 140 DN
//! on 40 DN, blurred by σ 1 px, whose exact signed distance scores every rim point.
//!
//! The capper rows start the rim from the walls' exact points on the chord, for the bead's
//! axis at 0°, 17° and 108° and two sub-pixel phases, clean and under 5 DN of seeded noise
//! (five trials). A cell pools the signed distance of every rim point, positive outside
//! the bead, over its trials; a row reports the worst cell's |mean| and spread:
//! - `bead_cap_round`: a half disc of the bead's half width;
//! - `bead_cap_square`: a square end half a chord (5 px) past the chord, where the tracker
//!   places it;
//! - `bead_cap_skew`: an end line turned by 20°, 5 px past the chord at one wall and
//!   12.3 px at the other;
//! - `bead_cap_clipped`: the half disc, moved across its axis until a wall's last point is
//!   1 px inside the image's edge, so that side of the rim runs off the image; only the
//!   rim points with evidence pool;
//! - `bead_cap_distractor`: the square end with a step 30 DN darker 4 px beyond it.
//!
//! `bead_ends_tracked` runs the tracker with measured ends from a prior that runs 10 px
//! past each end and is 2 px off, on a bead 160 px long with a half disc at one end and a
//! square end at the other, under the same noise, and pools both rims.

use vision_metrology::measure::{
    BeadCap, BeadCapConfig, BeadCapper, BeadConfig, BeadPolarity, BeadTracker,
};
use vision_metrology::{Image, Point2f};

use super::end_scene::{Distractor, End, EndScene};
use super::{Measured, mean_std};

const HALF: f64 = 10.0;
const BG: f64 = 40.0;
const FG: f64 = 180.0;
const BLUR: f64 = 1.0;
const NOISE_DN: f64 = 5.0;
const TRIALS: u64 = 5;

/// A scene whose end at `b` is `end`, the axis at `angle_deg`, the chord's centre moved
/// by `phase` px off the pixel grid; the body runs 60 px back, off the scene's far side.
fn scene(end: End, angle_deg: f64, phase: f64) -> EndScene {
    let a = angle_deg.to_radians();
    let t = [a.cos(), a.sin()];
    let b = [40.0 + phase, 40.0 + 0.6 * phase];
    EndScene {
        width: 80,
        height: 80,
        a: [b[0] - 60.0 * t[0], b[1] - 60.0 * t[1]],
        b,
        half: HALF,
        start: End::Square { depth: 0.0 },
        end,
        bg: BG,
        fg: FG,
        blur: BLUR,
        distractor: None,
    }
}

/// The rim of `sc`'s end from its exact walls, or `None` when it was not measured.
fn cap(img: &Image<u8>, sc: &EndScene) -> Option<BeadCap> {
    let mut capper = BeadCapper::new(BeadCapConfig::default()).expect("default config");
    capper
        .measure(img, None, sc.end_walls(), sc.heading(), BeadPolarity::Light)
        .ok()
}

/// The worst cell of a capper row: every angle and phase, clean and noisy, with `adjust`
/// applied to each scene; `observed_only` pools only the rim points with evidence.
fn capper_row(end: End, adjust: impl Fn(EndScene) -> EndScene, observed_only: bool) -> Measured {
    let mut cells = Vec::new();
    for angle in [0.0, 17.0, 108.0] {
        for phase in [0.0, 0.37] {
            let sc = adjust(scene(end, angle, phase));
            for (noise, trials) in [(0.0, 1), (NOISE_DN, TRIALS)] {
                let mut d = Vec::new();
                for trial in 0..trials {
                    let img = sc.image(noise, 0xCA9 + 31 * trial);
                    let rim = cap(&img, &sc).unwrap_or_else(|| {
                        panic!("{end:?} at {angle}° phase {phase} noise {noise}: not measured")
                    });
                    let kept: Vec<Point2f> = rim
                        .rim
                        .iter()
                        .zip(&rim.rim_evidence)
                        .filter(|(_, e)| !observed_only || e.is_some())
                        .map(|(p, _)| *p)
                        .collect();
                    d.extend(sc.distances(&kept).into_iter().map(|v| v as f32));
                }
                cells.push(mean_std(&d));
            }
        }
    }
    Measured::worst_of(cells.into_iter())
}

pub fn round() -> Measured {
    capper_row(End::Round, |s| s, false)
}

pub fn square() -> Measured {
    capper_row(End::Square { depth: 0.5 * HALF }, |s| s, false)
}

pub fn skew() -> Measured {
    let angle = 20f64.to_radians();
    let depth = 0.5 * HALF + HALF * angle.tan();
    capper_row(End::Skew { depth, angle }, |s| s, false)
}

pub fn clipped() -> Measured {
    // The bead moves across its axis until its `+n` wall's last point is 1 px inside the
    // image's edge, so the rim's `+n` side runs off the image.
    capper_row(
        End::Round,
        |mut s| {
            let (_, n) = s.frame();
            let r = [s.b[0] + HALF * n[0], s.b[1] + HALF * n[1]];
            let (dx, dy) = edge_shift(r, n, 80.0, -1.0);
            for p in [&mut s.a, &mut s.b] {
                p[0] += dx;
                p[1] += dy;
            }
            s
        },
        true,
    )
}

/// The shift along `t` that puts `p` `beyond` px past the first image edge it meets
/// heading along `t` (inside when negative), on a square image of side `size` (pixel
/// centres `0..size − 1`).
fn edge_shift(p: [f64; 2], t: [f64; 2], size: f64, beyond: f64) -> (f64, f64) {
    let last = size - 1.0;
    let mut room = f64::INFINITY;
    for (p, d) in [(p[0], t[0]), (p[1], t[1])] {
        if d > 1e-9 {
            room = room.min((last - p) / d);
        } else if d < -1e-9 {
            room = room.min(-p / d);
        }
    }
    let s = room + beyond;
    (s * t[0], s * t[1])
}

pub fn distractor() -> Measured {
    capper_row(
        End::Square { depth: 0.5 * HALF },
        |s| EndScene {
            distractor: Some(Distractor {
                at: 0.5 * HALF + 4.0,
                delta: -30.0,
            }),
            ..s
        },
        false,
    )
}

/// The tracker with measured ends: both rims, pooled per cell over the trials.
pub fn tracked() -> Measured {
    let mut cells = Vec::new();
    for angle in [0.0, 17.0, 108.0] {
        let a = f64::to_radians(angle);
        let t = [a.cos(), a.sin()];
        let c = [110.0, 110.0];
        let sc = EndScene {
            width: 220,
            height: 220,
            a: [c[0] - 80.0 * t[0], c[1] - 80.0 * t[1]],
            b: [c[0] + 80.0 * t[0], c[1] + 80.0 * t[1]],
            half: HALF,
            start: End::Round,
            end: End::Square { depth: 0.0 },
            bg: BG,
            fg: FG,
            blur: BLUR,
            distractor: None,
        };
        let n = [-t[1], t[0]];
        let prior: Vec<Point2f> = (0..=45)
            .map(|k| {
                let s = -90.0 + 4.0 * f64::from(k);
                Point2f::new(
                    (c[0] + s * t[0] + 2.0 * n[0]) as f32,
                    (c[1] + s * t[1] + 2.0 * n[1]) as f32,
                )
            })
            .collect();
        let cfg = BeadConfig {
            min_width: 10.0,
            max_width: 30.0,
            ends: Some(BeadCapConfig::default()),
            ..BeadConfig::default()
        };
        let mut tracker = BeadTracker::new(cfg).expect("valid");
        for (noise, trials) in [(0.0, 1), (NOISE_DN, TRIALS)] {
            let mut d = Vec::new();
            for trial in 0..trials {
                let img = sc.image(noise, 0x7E4 + 17 * trial);
                let bead = tracker.track(&img, &prior).expect("tracked");
                let ends = bead.ends.expect("ends are on");
                for end in [&ends.start, &ends.end] {
                    let rim = end.cap.as_ref().unwrap_or_else(|r| {
                        panic!("tracked end at {angle}°, noise {noise}: {}", r.as_str())
                    });
                    d.extend(sc.distances(&rim.rim).into_iter().map(|v| v as f32));
                }
            }
            cells.push(mean_std(&d));
        }
    }
    Measured::worst_of(cells.into_iter())
}
