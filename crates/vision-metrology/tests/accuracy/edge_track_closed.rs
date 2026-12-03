//! `EdgeTracker` on closed priors (ADR-0024): a disc and a kidney, tracked round.
//!
//! The parts come from `examples/common/closed_shape.rs`, 60 DN above an 80 DN
//! background, under 2 DN of seeded noise (five trials): a disc of radius 70 px, and a
//! kidney with an outer arc of radius 88 px, a concave inner arc of radius 36 px and
//! round ends of radius 26 px. The prior is closed, 2 px outside the outline and bent by
//! a further 1 px, three times round the loop, and each trial starts it at another
//! vertex. The tracker runs with the default config for a rising edge. Each case runs
//! both selections on the same images and reports, as the worse of the two shapes, the
//! open rows' metrics (`edge_track.rs`): position RMS, angle RMS, wrong locks, coverage.
//!
//! The cases:
//! - `clean`: blur σ 1 px;
//! - `blur_2`: blur σ 2 px;
//! - `gap`: no contrast over 40 px of the outline;
//! - `occluder`: a bright disc of radius 14 px on the outline, excluded by the mask.
//!
//! The gap and the occluder sit where the first trial's prior starts, so that trial's
//! seam is inside them.
//!
//! Three more numbers come from the clean scene, with the coupled selection, sixteen start
//! vertices per trial:
//! - **seam step**: the RMS change of the position error from the last station to the
//!   first, over the RMS change between any two neighbours;
//! - **seam bend**: the same for the error's second difference at the first and last
//!   stations, which is what a kink in the tangent would show in;
//! - **start vertex**: the largest difference, px along the normal, between the refined
//!   curves of one image tracked from two start vertices.

use std::f64::consts::TAU;

use vision_metrology::Image;
use vision_metrology::curve::Curve;
use vision_metrology::measure::{
    EdgeSelection, EdgeTrackConfig, EdgeTracker, PolaritySelect, TrackedEdge,
};

use super::closed_shape::{Part, Shape};
use super::edge_track::Metrics;
use super::ribbon::P2;

const BG: f64 = 80.0;
const CONTRAST: f64 = 60.0;
const NOISE_DN: f64 = 2.0;
const TRIALS: u64 = 5;
const SIZE: (usize, usize) = (320, 320);
/// An observation further than this from the outline is a wrong lock, px.
const LOCK_TOL: f64 = 1.5;
/// Stations this close to a gap's or an occluder's boundary are not counted, px.
const BOUNDARY: f64 = 6.0;
const OCCLUDER_RADIUS: f64 = 14.0;
/// The gap, in px of arc length; it passes through arc length 0.
const GAP: (f64, f64) = (-20.0, 20.0);
/// Start vertices per trial for the seam and start-vertex numbers.
const STARTS: usize = 16;

fn shapes() -> [(&'static str, Shape); 2] {
    [
        (
            "disc",
            Shape::Disc {
                center: P2::new(160.3, 158.6),
                radius: 70.0,
            },
        ),
        (
            "kidney",
            Shape::Kidney {
                center: P2::new(172.4, 160.7),
                radius: 62.0,
                half_width: 26.0,
                half_angle: 1.9,
                heading: 2.8,
            },
        ),
    ]
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    psf: f64,
    gap: bool,
    occluder: bool,
}

const CASES: [Case; 4] = [
    Case {
        name: "clean",
        psf: 1.0,
        gap: false,
        occluder: false,
    },
    Case {
        name: "blur_2",
        psf: 2.0,
        gap: false,
        occluder: false,
    },
    Case {
        name: "gap",
        psf: 1.0,
        gap: true,
        occluder: false,
    },
    Case {
        name: "occluder",
        psf: 1.0,
        gap: false,
        occluder: true,
    },
];

/// The closed prior round `shape` from arc length `s0`, a vertex about every 1.25 px.
fn prior(shape: &Shape, s0: f64) -> Curve {
    let len = shape.length();
    let count = (len / 1.25).round() as usize;
    let pts = shape.outline(count, s0, |s| 2.0 + (3.0 * TAU * s / len).sin());
    Curve::closed(pts.into_iter().map(P2::point).collect()).expect("a closed prior")
}

/// Each refined vertex's arc length on the outline and signed distance from it.
fn errors(edge: &TrackedEdge, shape: &Shape) -> Vec<(f64, f64)> {
    edge.curve
        .points()
        .iter()
        .map(|p| shape.nearest(P2::new(f64::from(p.x), f64::from(p.y))))
        .collect()
}

/// Whether the outline exists at arc length `s`, or is too near a boundary to count.
fn wall_at(part: &Part, occluder: Option<P2>, s: f64) -> Option<bool> {
    let depth = part.gap_depth(s);
    if depth > BOUNDARY {
        return Some(false);
    }
    if depth > -BOUNDARY {
        return None;
    }
    if let Some(c) = occluder {
        let d = (part.shape.at(s).0 - c).norm();
        if d < OCCLUDER_RADIUS - BOUNDARY {
            return Some(false);
        }
        if d < OCCLUDER_RADIUS + BOUNDARY {
            return None;
        }
    }
    Some(true)
}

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

    fn add(&mut self, got: &TrackedEdge, part: &Part, occluder: Option<P2>) {
        let frames = got.curve.frames(10.0).expect("frames");
        let errs = errors(got, &part.shape);
        // The truth's normals the same way: the outline at the same arc lengths, over
        // the same window, so that the chord's own rounding of a bend cancels.
        let on_outline = errs.iter().map(|e| part.shape.at(e.0).0.point()).collect();
        let truth = Curve::closed(on_outline)
            .and_then(|c| c.frames(10.0))
            .expect("the outline's frames");
        for (i, st) in got.stations.iter().enumerate() {
            let (s, d) = errs[i];
            let Some(wall) = wall_at(part, occluder, s) else {
                continue;
            };
            if wall {
                self.with_wall += 1;
                self.pos2 += d * d;
                let (n, t) = (frames.normals[i], truth.normals[i]);
                let turn = f64::from(n.x * t.y - n.y * t.x).atan2(f64::from(n.x * t.x + n.y * t.y));
                self.ang2 += turn * turn;
            }
            let Ok(hit) = st.hit else { continue };
            self.observed += 1;
            let p = P2::new(f64::from(hit.edge.p.x), f64::from(hit.edge.p.y));
            if wall && part.shape.nearest(p).1.abs() <= LOCK_TOL {
                self.covered += 1;
            } else {
                self.wrong += 1;
            }
        }
    }
}

/// Paint the occluder on `img` and return the mask that excludes it.
fn occlude(img: &mut Image<u8>, c: P2) -> Image<u8> {
    let (w, h) = (img.width(), img.height());
    let mut mask = Image::new_fill(w, h, 255u8);
    for y in 0..h {
        for x in 0..w {
            if (P2::new(x as f64, y as f64) - c).norm() <= OCCLUDER_RADIUS {
                img.as_view_mut().row_mut(y)[x] = 230;
                mask.as_view_mut().row_mut(y)[x] = 0;
            }
        }
    }
    mask
}

fn base() -> EdgeTrackConfig {
    EdgeTrackConfig::new(PolaritySelect::Rising)
}

/// `[independent, coupled]` on `case`, each the worse of the two shapes.
fn run(case: Case) -> [Metrics; 2] {
    let mut worst: [Option<Metrics>; 2] = [None, None];
    for (name, shape) in shapes() {
        let len = shape.length();
        let mut part = Part::new(SIZE.0, SIZE.1, shape, BG, BG + CONTRAST, case.psf);
        if case.gap {
            part = part.gap(GAP.0, GAP.1);
        }
        let clean = part.render();
        let occluder = case.occluder.then(|| shape.at(0.0).0);
        let selections = [EdgeSelection::Independent, base().selection];
        for (slot, selection) in worst.iter_mut().zip(selections) {
            let cfg = EdgeTrackConfig {
                selection,
                ..base()
            };
            let mut tracker = EdgeTracker::new(cfg).expect("valid");
            let mut tally = Tally::default();
            for trial in 0..TRIALS {
                let mut img = clean.noisy(NOISE_DN, 0xC10 << 8 | trial).to_u8();
                let mask = occluder.map(|c| occlude(&mut img, c));
                let mask = mask.as_ref().map(|m| m.as_view());
                let prior = prior(&shape, len * trial as f64 / TRIALS as f64);
                let got = tracker
                    .track(img.as_view(), &prior, mask.as_ref())
                    .expect("tracked");
                assert!(got.curve.is_closed());
                tally.add(&got, &part, occluder);
            }
            let m = tally.metrics();
            let mode = if selection == EdgeSelection::Independent {
                "independent"
            } else {
                "coupled"
            };
            eprintln!(
                "closed edge {:<8} {name:<6} {mode:<11}: position {:.4} px, angle {:.3} deg, \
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
    worst.map(|m| m.expect("two shapes"))
}

/// The largest difference between two refined curves of `shape`, px along its normal:
/// each vertex of `a` against `b`'s error at the same arc length, linear between `b`'s
/// vertices.
fn apart(a: &TrackedEdge, b: &TrackedEdge, shape: &Shape) -> f64 {
    let len = shape.length();
    let mut eb = errors(b, shape);
    eb.sort_by(|x, y| x.0.total_cmp(&y.0));
    let n = eb.len();
    errors(a, shape)
        .iter()
        .map(|&(s, d)| {
            let k = eb.partition_point(|e| e.0 <= s);
            let (s0, d0) = eb[(k + n - 1) % n];
            let (s1, d1) = eb[k % n];
            let span = (s1 - s0).rem_euclid(len);
            let f = if span > 0.0 {
                (s - s0).rem_euclid(len) / span
            } else {
                0.0
            };
            (d - (d0 + f * (d1 - d0))).abs()
        })
        .fold(0.0, f64::max)
}

/// The seam and start-vertex numbers on the clean scene, the worse of the two shapes.
struct Seam {
    step_ratio: f64,
    bend_ratio: f64,
    start_vertex: f64,
}

fn seam() -> Seam {
    let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt();
    let mut out = Seam {
        step_ratio: 0.0,
        bend_ratio: 0.0,
        start_vertex: 0.0,
    };
    for (name, shape) in shapes() {
        let len = shape.length();
        let clean = Part::new(SIZE.0, SIZE.1, shape, BG, BG + CONTRAST, 1.0).render();
        let mut tracker = EdgeTracker::new(base()).expect("valid");
        let (mut seam_step, mut seam_bend) = (Vec::new(), Vec::new());
        let (mut step, mut bend) = (Vec::new(), Vec::new());
        let mut moved = 0.0f64;
        for trial in 0..TRIALS {
            let img = clean.noisy(NOISE_DN, 0x5EA << 8 | trial).to_u8();
            let mut first: Option<TrackedEdge> = None;
            for start in 0..STARTS {
                // No multiple of the spacing, so the stations differ from start to start.
                let s0 = len * (start as f64 / STARTS as f64) + 1.3 * (trial + 1) as f64;
                let got = tracker
                    .track(img.as_view(), &prior(&shape, s0), None)
                    .expect("tracked");
                let e: Vec<f64> = errors(&got, &shape).iter().map(|x| x.1).collect();
                let n = e.len();
                for i in 0..n {
                    let d1 = e[(i + 1) % n] - e[i];
                    let d2 = e[(i + n - 1) % n] - 2.0 * e[i] + e[(i + 1) % n];
                    step.push(d1);
                    bend.push(d2);
                    if i == n - 1 {
                        seam_step.push(d1);
                    }
                    if i == 0 || i == n - 1 {
                        seam_bend.push(d2);
                    }
                }
                match &first {
                    Some(f) => moved = moved.max(apart(&got, f, &shape)),
                    None => first = Some(got),
                }
            }
        }
        let (rs, rb) = (rms(&seam_step) / rms(&step), rms(&seam_bend) / rms(&bend));
        eprintln!(
            "closed edge seam {name:<6}: step {:.4} px at the seam, {:.4} px anywhere \
             (ratio {rs:.3}); bend {:.4} px, {:.4} px (ratio {rb:.3}); start vertex \
             {moved:.4} px; {} seams",
            rms(&seam_step),
            rms(&step),
            rms(&seam_bend),
            rms(&bend),
            seam_step.len()
        );
        out.step_ratio = out.step_ratio.max(rs);
        out.bend_ratio = out.bend_ratio.max(rb);
        out.start_vertex = out.start_vertex.max(moved);
    }
    out
}

/// `[independent, coupled]` per case, in [`CASES`] order, as `(position RMS px, angle RMS
/// deg, wrong locks, coverage)`: about 1.5× the measured position and angle, and the
/// measured wrong locks and coverage. The measured values are in `docs/performance.md`.
const PINS: [[(f64, f64, f64, f64); 2]; 4] = [
    [(0.060, 0.22, 0.0, 1.0), (0.060, 0.22, 0.0, 1.0)],
    [(0.238, 0.95, 0.0, 1.0), (0.238, 0.95, 0.0, 1.0)],
    [(0.061, 0.32, 0.0, 1.0), (0.061, 0.29, 0.0, 1.0)],
    [(0.061, 0.23, 0.0, 0.99), (0.061, 0.23, 0.0, 0.99)],
];
/// The seam's step and bend against any other station's: 1 when the seam is a station
/// like any other. Measured over 80 seams per shape: 1.01 (step) and 1.07 (bend); over 320, 0.98 to
/// 1.04.
const SEAM_RATIO: f64 = 1.5;
/// The start vertex's reach, px: 1.5× the measured 0.049.
const START_VERTEX_PX: f64 = 0.075;

#[test]
fn closed_edge_tracker_envelopes_hold() {
    for (case, pins) in CASES.iter().zip(&PINS) {
        let got = run(*case);
        for ((m, p), mode) in got.iter().zip(pins).zip(["independent", "coupled"]) {
            let name = case.name;
            eprintln!(
                "closed_edge_{name}_{mode}: position {:.4} px, angle {:.3} deg, wrong locks \
                 {:.4}, coverage {:.4}",
                m.position_rms, m.angle_rms_deg, m.wrong_locks, m.coverage
            );
            assert!(
                m.position_rms <= p.0,
                "{name}, {mode}: position RMS {:.4} px exceeds {:.4}",
                m.position_rms,
                p.0
            );
            assert!(
                m.angle_rms_deg <= p.1,
                "{name}, {mode}: angle RMS {:.3} deg exceeds {:.3}",
                m.angle_rms_deg,
                p.1
            );
            assert!(
                m.wrong_locks <= p.2,
                "{name}, {mode}: wrong locks {:.4} exceed {:.4}",
                m.wrong_locks,
                p.2
            );
            assert!(
                m.coverage >= p.3,
                "{name}, {mode}: coverage {:.4} below {:.4}",
                m.coverage,
                p.3
            );
        }
    }
}

#[test]
fn a_closed_edge_has_no_seam() {
    let s = seam();
    eprintln!(
        "closed_edge_seam: step ratio {:.3}, bend ratio {:.3}, start vertex {:.4} px",
        s.step_ratio, s.bend_ratio, s.start_vertex
    );
    assert!(
        s.step_ratio <= SEAM_RATIO,
        "seam step ratio {:.3}",
        s.step_ratio
    );
    assert!(
        s.bend_ratio <= SEAM_RATIO,
        "seam bend ratio {:.3}",
        s.bend_ratio
    );
    assert!(
        s.start_vertex <= START_VERTEX_PX,
        "start vertex moves the curve by {:.4} px",
        s.start_vertex
    );
}
