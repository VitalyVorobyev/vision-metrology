//! `EdgeTracker` on the bead fixture restricted to one wall (ADR-0024): independent
//! per-station selection against the coupled path.
//!
//! The scene is a ribbon 40 px wide, 60 DN on 80 DN, under 2 DN of seeded noise (five
//! trials), along the fixture's line, arc and sine. The tracker follows its `+n` wall,
//! 20 px from the centreline, with the default config and the wall's polarity, from a
//! prior that starts 8 px in from each end. Each case runs both selections on the same
//! images and reports, as the worst of the three curves:
//! - **position RMS**, px: the refined curve's signed distance from the true wall, over
//!   the stations where the wall exists;
//! - **angle RMS**, degrees: the refined curve's normal (`Curve::frames`, window 10 px)
//!   against the true one, over the same stations;
//! - **wrong locks**: the share of observed stations whose edge is more than 1.5 px from
//!   the true wall, or where there is no wall to observe;
//! - **coverage**: the share of stations with a wall that observed it within 1.5 px.
//!
//! Stations within 6 px of a gap's or an occluder's boundary are counted in neither.
//!
//! The cases:
//! - `clean`: blur σ 1 px, the prior 2 px off and bent by a further 1 px;
//! - `dark`: the ribbon darker than its background, so the wall rises along the scan;
//! - `blur_0.6`, `blur_2`, `blur_3`: the blur σ;
//! - `gap`: no ribbon over 40 px in the middle;
//! - `occluder`: a bright disc of radius 14 px on the wall, excluded by the mask;
//! - `gap_distractor`: the gap, beside a stripe 3 px wide and 40 DN bright whose far edge
//!   has the wall's polarity 9 px outside it and continues through the gap;
//! - `distractor_expected`: the same stripe at 90 DN, stronger than the wall, with no
//!   gap; the prior wanders by ±4.25 px about 1.25 px outside the wall, so that it is nearer
//!   the stripe's edge than the wall over a fifth of its length, and the config expects
//!   the edge on the prior (`EdgeExpectation::default`);
//! - `prior_offset`: the prior 6 px off the wall;
//! - `prior_rotated`: the prior rotated by 3° about its middle.

use std::f64::consts::TAU;

use vision_metrology::Image;
use vision_metrology::curve::Curve as PriorCurve;
use vision_metrology::measure::{
    EdgeExpectation, EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect, TrackedEdge,
};

use super::ribbon::{Curve, P2, Ribbon, Scene, Stripe, Width};

const BG: f64 = 80.0;
const CONTRAST: f64 = 60.0;
const WIDTH: f64 = 40.0;
const NOISE_DN: f64 = 2.0;
const TRIALS: u64 = 5;
const SIZE: (usize, usize) = (360, 240);
/// The prior starts and stops this far from the ribbon's ends, px.
const END: f64 = 8.0;
/// An observation further than this from the wall is a wrong lock, px.
const LOCK_TOL: f64 = 1.5;
/// Stations this close to a gap's or an occluder's boundary are not counted, px.
const BOUNDARY: f64 = 6.0;
const OCCLUDER_RADIUS: f64 = 14.0;

/// The three curves, inside the image with room for the ribbon and its distractor.
fn curves() -> [(&'static str, Curve); 3] {
    [
        (
            "line",
            Curve::line(P2::new(40.0, 85.0), P2::new(320.0, 135.0)),
        ),
        ("arc", Curve::arc(P2::new(180.0, 330.0), 250.0, -2.2, 1.15)),
        (
            "sine",
            Curve::sine(P2::new(40.0, 110.0), P2::polar(0.0), 280.0, 15.0, 200.0),
        ),
    ]
}

/// How the prior differs from the true wall.
#[derive(Clone, Copy)]
enum Prior {
    /// 2 px off, bent by a further 1 px.
    Bent,
    /// A constant offset, px.
    Offset(f64),
    /// Rotated about its middle, degrees.
    Rotated(f64),
    /// 1.25 px off, wandering by ±4.25 px over three periods.
    Wander,
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    psf: f64,
    dark: bool,
    gap: bool,
    occluder: bool,
    stripe: Option<f64>,
    expected: bool,
    prior: Prior,
}

const CLEAN: Case = Case {
    name: "clean",
    psf: 1.0,
    dark: false,
    gap: false,
    occluder: false,
    stripe: None,
    expected: false,
    prior: Prior::Bent,
};

const CASES: [Case; 11] = [
    CLEAN,
    Case {
        name: "dark",
        dark: true,
        ..CLEAN
    },
    Case {
        name: "blur_0.6",
        psf: 0.6,
        ..CLEAN
    },
    Case {
        name: "blur_2",
        psf: 2.0,
        ..CLEAN
    },
    Case {
        name: "blur_3",
        psf: 3.0,
        ..CLEAN
    },
    Case {
        name: "gap",
        gap: true,
        ..CLEAN
    },
    Case {
        name: "occluder",
        occluder: true,
        ..CLEAN
    },
    Case {
        name: "gap_distractor",
        gap: true,
        stripe: Some(40.0),
        ..CLEAN
    },
    Case {
        name: "distractor_expected",
        stripe: Some(90.0),
        expected: true,
        prior: Prior::Wander,
        ..CLEAN
    },
    Case {
        name: "prior_offset",
        prior: Prior::Offset(6.0),
        ..CLEAN
    },
    Case {
        name: "prior_rotated",
        prior: Prior::Rotated(3.0),
        ..CLEAN
    },
];

/// One selection's numbers on one case.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Metrics {
    pub position_rms: f64,
    pub angle_rms_deg: f64,
    pub wrong_locks: f64,
    pub coverage: f64,
}

impl Metrics {
    /// The worse of the two, metric by metric.
    fn worst(self, o: Self) -> Self {
        Self {
            position_rms: self.position_rms.max(o.position_rms),
            angle_rms_deg: self.angle_rms_deg.max(o.angle_rms_deg),
            wrong_locks: self.wrong_locks.max(o.wrong_locks),
            coverage: self.coverage.min(o.coverage),
        }
    }
}

/// Sums over a curve's trials.
#[derive(Default)]
struct Tally {
    pos2: f64,
    ang2: f64,
    with_wall: usize,
    observed: usize,
    wrong: usize,
    covered: usize,
}

impl Tally {
    fn metrics(&self) -> Metrics {
        let n = self.with_wall.max(1) as f64;
        Metrics {
            position_rms: (self.pos2 / n).sqrt(),
            angle_rms_deg: (self.ang2 / n).sqrt().to_degrees(),
            wrong_locks: self.wrong as f64 / self.observed.max(1) as f64,
            coverage: self.covered as f64 / n,
        }
    }
}

/// The prior for `ribbon`'s `+n` wall.
fn prior(ribbon: &Ribbon, how: Prior) -> PriorCurve {
    let len = ribbon.length();
    let n = ((len - 2.0 * END) / 4.0).ceil() as usize;
    let wall =
        |s: f64, off: f64| ribbon.curve.center(s) + ribbon.curve.normal(s) * (0.5 * WIDTH + off);
    let stations = (0..=n).map(|k| END + (len - 2.0 * END) * k as f64 / n as f64);
    let pts: Vec<P2> = match how {
        Prior::Bent => stations
            .map(|s| wall(s, 2.0 + (TAU * s / len).sin()))
            .collect(),
        Prior::Offset(d) => stations.map(|s| wall(s, d)).collect(),
        Prior::Wander => stations
            .map(|s| wall(s, 1.25 + 4.25 * (3.0 * TAU * s / len).sin()))
            .collect(),
        Prior::Rotated(deg) => {
            let c = wall(0.5 * len, 0.0);
            let (sin, cos) = deg.to_radians().sin_cos();
            stations
                .map(|s| {
                    let v = wall(s, 0.0) - c;
                    c + P2::new(cos * v.x - sin * v.y, sin * v.x + cos * v.y)
                })
                .collect()
        }
    };
    PriorCurve::open(pts.into_iter().map(P2::point).collect()).expect("a prior")
}

/// Whether the wall exists at arc length `s`, or is too near a boundary to count: `None`.
fn wall_at(ribbon: &Ribbon, occluder: Option<P2>, s: f64) -> Option<bool> {
    let len = ribbon.length();
    if s < END + 4.0 || s > len - END - 4.0 {
        return None;
    }
    for &(a, b) in &ribbon.gaps {
        if s > a + BOUNDARY && s < b - BOUNDARY {
            return Some(false);
        }
        if s > a - BOUNDARY && s < b + BOUNDARY {
            return None;
        }
    }
    if let Some(c) = occluder {
        let p = ribbon.curve.center(s) + ribbon.curve.normal(s) * (0.5 * WIDTH);
        let d = (p - c).norm();
        if d < OCCLUDER_RADIUS - BOUNDARY {
            return Some(false);
        }
        if d < OCCLUDER_RADIUS + BOUNDARY {
            return None;
        }
    }
    Some(true)
}

/// Add one result to `tally`.
fn score(got: &TrackedEdge, ribbon: &Ribbon, occluder: Option<P2>, tally: &mut Tally) {
    let frames = got.curve.frames(10.0).expect("frames");
    for (i, st) in got.stations.iter().enumerate() {
        let (s, d) = ribbon.nearest(got.curve.points()[i]);
        let Some(wall) = wall_at(ribbon, occluder, s) else {
            continue;
        };
        if wall {
            tally.with_wall += 1;
            let e = d - 0.5 * WIDTH;
            tally.pos2 += e * e;
            let (n, truth) = (frames.normals[i], ribbon.normal(s));
            let turn = f64::from(n.x * truth.y - n.y * truth.x)
                .atan2(f64::from(n.x * truth.x + n.y * truth.y));
            tally.ang2 += turn * turn;
        }
        let Ok(hit) = st.hit else { continue };
        tally.observed += 1;
        let (_, de) = ribbon.nearest(hit.edge.p);
        if wall && (de - 0.5 * WIDTH).abs() <= LOCK_TOL {
            tally.covered += 1;
        } else {
            tally.wrong += 1;
        }
    }
}

/// Paint the occluder on `img` and return the mask that excludes it.
fn occlude(img: &mut Image<u8>, c: P2) -> Image<u8> {
    let (w, h) = (img.width(), img.height());
    let mut mask = Image::new_fill(w, h, 255u8);
    for y in 0..h {
        for x in 0..w {
            let d = (P2::new(x as f64, y as f64) - c).norm();
            if d <= OCCLUDER_RADIUS {
                img.as_view_mut().row_mut(y)[x] = 230;
                mask.as_view_mut().row_mut(y)[x] = 0;
            }
        }
    }
    mask
}

/// `[independent, coupled]` on `case`, each the worst of the three curves.
fn run(case: Case) -> [Metrics; 2] {
    let mut worst: [Option<Metrics>; 2] = [None, None];
    for (name, curve) in curves() {
        let len = curve.length();
        let mut ribbon = Ribbon::new(curve, Width::Const(WIDTH));
        if case.gap {
            ribbon = ribbon.gap(0.5 * len - 20.0, 0.5 * len + 20.0);
        }
        let fg = if case.dark {
            BG - CONTRAST
        } else {
            BG + CONTRAST
        };
        let mut scene = Scene::new(SIZE.0, SIZE.1, ribbon.clone(), BG, fg, case.psf);
        if let Some(contrast) = case.stripe {
            // Its near edge 6 px outside the wall, its far edge 9 px.
            scene = scene.parallel(Stripe {
                offset: 0.5 * WIDTH + 7.5,
                width: 3.0,
                contrast,
            });
        }
        let clean = scene.render();
        let prior = prior(&ribbon, case.prior);
        let occluder = case.occluder.then(|| {
            ribbon.curve.center(0.5 * len) + ribbon.curve.normal(0.5 * len) * (0.5 * WIDTH)
        });
        let base = EdgeTrackConfig {
            polarity: if case.dark {
                PolaritySelect::Rising
            } else {
                PolaritySelect::Falling
            },
            expected: case.expected.then(EdgeExpectation::default),
            ..EdgeTrackConfig::default()
        };
        let selections = [EdgeSelection::Independent, base.selection];
        for (slot, selection) in worst.iter_mut().zip(selections) {
            let mut tracker =
                EdgeTracker::new(EdgeTrackConfig { selection, ..base }).expect("valid");
            let mut tally = Tally::default();
            for trial in 0..TRIALS {
                let mut img = clean.noisy(NOISE_DN, 0xE0 << 8 | trial).to_u8();
                let mask = occluder.map(|c| occlude(&mut img, c));
                let mask = mask.as_ref().map(|m| m.as_view());
                let got = tracker
                    .track(img.as_view(), &prior, mask.as_ref())
                    .expect("tracked");
                score(&got, &ribbon, occluder, &mut tally);
            }
            let m = tally.metrics();
            let mode = if selection == EdgeSelection::Independent {
                "independent"
            } else {
                "coupled"
            };
            eprintln!(
                "edge {:<19} {name:<4} {mode:<11}: position {:.4} px, angle {:.3} deg, \
                 wrong locks {:5.1}%, coverage {:5.1}%",
                case.name,
                m.position_rms,
                m.angle_rms_deg,
                100.0 * m.wrong_locks,
                100.0 * m.coverage
            );
            *slot = Some(slot.map_or(m, |w| w.worst(m)));
        }
    }
    worst.map(|m| m.expect("three curves"))
}

/// The envelope of one selection on one case: about 1.5× the measured position and angle
/// RMS, and the measured wrong locks and coverage with a little room.
struct Pin {
    position_rms: f64,
    angle_rms_deg: f64,
    wrong_locks: f64,
    coverage: f64,
}

const fn pin(position_rms: f64, angle_rms_deg: f64, wrong_locks: f64, coverage: f64) -> Pin {
    Pin {
        position_rms,
        angle_rms_deg,
        wrong_locks,
        coverage,
    }
}

/// `[independent, coupled]` per case, in [`CASES`] order. The measured values are in
/// `docs/performance.md`.
const PINS: [[Pin; 2]; 11] = [
    [
        pin(0.055, 0.54, 0.000, 1.000),
        pin(0.055, 0.54, 0.000, 1.000),
    ],
    [
        pin(0.060, 0.60, 0.000, 1.000),
        pin(0.060, 0.60, 0.000, 1.000),
    ],
    [
        pin(0.033, 0.53, 0.000, 1.000),
        pin(0.033, 0.53, 0.000, 1.000),
    ],
    [
        pin(0.233, 1.02, 0.000, 1.000),
        pin(0.233, 1.02, 0.000, 1.000),
    ],
    [
        pin(0.557, 2.31, 0.019, 0.981),
        pin(0.588, 2.29, 0.013, 0.987),
    ],
    [
        pin(0.055, 0.53, 0.000, 1.000),
        pin(0.055, 0.53, 0.000, 1.000),
    ],
    [
        pin(0.055, 0.45, 0.000, 1.000),
        pin(0.055, 0.45, 0.000, 1.000),
    ],
    [
        pin(0.293, 6.87, 0.188, 1.000),
        pin(0.055, 0.53, 0.000, 1.000),
    ],
    [
        pin(6.935, 21.54, 0.437, 0.563),
        pin(0.064, 0.56, 0.000, 1.000),
    ],
    [
        pin(0.057, 0.53, 0.000, 1.000),
        pin(0.057, 0.53, 0.000, 1.000),
    ],
    [
        pin(0.057, 0.55, 0.000, 1.000),
        pin(0.057, 0.55, 0.000, 1.000),
    ],
];

#[test]
fn edge_tracker_envelopes_hold() {
    for (case, pins) in CASES.iter().zip(&PINS) {
        let got = run(*case);
        for ((m, p), mode) in got.iter().zip(pins).zip(["independent", "coupled"]) {
            let name = case.name;
            eprintln!(
                "edge_{name}_{mode}: position {:.4} px, angle {:.3} deg, wrong locks {:.4}, \
                 coverage {:.4}",
                m.position_rms, m.angle_rms_deg, m.wrong_locks, m.coverage
            );
            assert!(
                m.position_rms <= p.position_rms,
                "{name}, {mode}: position RMS {:.4} px exceeds {:.4}",
                m.position_rms,
                p.position_rms
            );
            assert!(
                m.angle_rms_deg <= p.angle_rms_deg,
                "{name}, {mode}: angle RMS {:.3} deg exceeds {:.3}",
                m.angle_rms_deg,
                p.angle_rms_deg
            );
            assert!(
                m.wrong_locks <= p.wrong_locks,
                "{name}, {mode}: wrong locks {:.4} exceed {:.4}",
                m.wrong_locks,
                p.wrong_locks
            );
            assert!(
                m.coverage >= p.coverage,
                "{name}, {mode}: coverage {:.4} below {:.4}",
                m.coverage,
                p.coverage
            );
        }
    }
}
