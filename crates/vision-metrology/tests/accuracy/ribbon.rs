//! The ribbon fixture (`examples/common/ribbon_scene.rs`) and the checks that pin it.
//!
//! The fixture renders a ribbon of known width along a centreline: a line, an arc, an
//! S-bend of two tangent arcs, or a sine. The ribbon is a box across the normal, blurred
//! by a 1-D Gaussian and averaged over each pixel by 4 × 4 Gauss–Legendre quadrature, with
//! optional gaps, highlight stripes, parallel distractor stripes, straight distractor steps,
//! a background gradient, and seeded noise quantised to `u8`, `u16` or `f32`. Its truth is
//! continuous: a point maps to an arc length `s` and a signed distance `d` along the normal
//! `(−t_y, t_x)`, and the edges sit at `d = ±w(s)/2` exactly.
//!
//! - **Closed form.** A straight ribbon is a bar, the difference of two straight steps, and
//!   for a straight edge the 1-D normal blur is the isotropic PSF. So it must equal
//!   `strip.rs`'s exact pixel mean, over angles, blurs, widths and subpixel phases.
//! - **Truth geometry.** `nearest` inverts `center(s) + d·normal(s)` for every curve kind.
//! - **Rendering.** The ribbon level, its edges, gaps, square ends and a distractor step land
//!   where the truth says.
//!
//! The tracker rows run `measure::RibbonTracker` over a grid of these scenes: a line at
//! 17°, an arc of radius 150 px and a sine of amplitude 8 px and period 160 px; ribbon
//! widths 8, 30 and 60 px; a blur of σ 0.8 or 1.5 px; 0, 2 or 5 DN of seeded Gaussian
//! noise (5 trials when noisy) on 140 DN of contrast, quantised to `u8`. The config is
//! the default with a width range of `w/2` to `3w/2`. The prior is the truth moved 2 px
//! along the normal and bent by a further 1 px sine over the ribbon's length, and it stops
//! `2σ + half_width + 2` px short of each end of the ribbon, whose square ends put pixels
//! without truth under a strip there. A cell pools its
//! stations over trials; a row reports the worst cell's |mean| and spread:
//! - `ribbon_center_normal`: the final stage's pair centre, its signed distance from the
//!   true centreline;
//! - `ribbon_width`: the final stage's width minus the true width;
//! - `ribbon_track_curve`: the refined station, its signed distance from the true
//!   centreline.

use std::f64::consts::TAU;
use std::sync::OnceLock;

use vision_metrology::Point2f;
use vision_metrology::measure::{RibbonConfig, RibbonCoupling, RibbonPairing, RibbonTracker};

use super::ribbon_scene::{Curve, P2, Raster, RibbonShape, Scene, Step, Stripe, Width};
use super::strip::{HI, LO, render_steps};
use super::{Measured, mean_std, open};

/// The straight-ribbon cross-check's worst pixel, in DN at 160 DN contrast. Measured:
/// 6.6e-5 DN, the 4 × 4 quadrature's error (a 6 × 6 rule gives 1.9e-6 DN). About 1.5× that.
const CLOSED_FORM_TOL_DN: f64 = 1e-4;

#[test]
fn a_straight_ribbon_matches_the_closed_form() {
    const SIZE: usize = 64;
    let mut worst = 0.0f64;
    for &angle in &[0.0f64, 17.0, 45.0, 108.0] {
        let t = P2::polar(angle.to_radians());
        let n = t.perp();
        for &sigma in &[0.6, 1.2] {
            for &w in &[3.0, 8.5] {
                for &phase in &[0.0, 0.3, 0.55, 0.8] {
                    // The ends are 100 px out, well off the image.
                    let c = P2::new(32.0, 32.0) + n * phase;
                    let line = Curve::line(c - t * 100.0, c + t * 100.0);
                    let shape = RibbonShape::new(line, Width::Const(w));
                    let got = Scene::new(SIZE, SIZE, shape, LO, HI, sigma).render();
                    let mid = n.dot(c);
                    let steps = [(mid - 0.5 * w, 1.0), (mid + 0.5 * w, -1.0)];
                    let want = render_steps(SIZE, (n.x, n.y), &steps, sigma);
                    for (g, e) in got.data.iter().zip(&want) {
                        worst = worst.max((g - e).abs());
                    }
                }
            }
        }
    }
    eprintln!(
        "ribbon vs closed form: max |Δ| {worst:.2e} DN at {} DN contrast",
        HI - LO
    );
    assert!(
        worst < CLOSED_FORM_TOL_DN,
        "a straight ribbon must equal the closed-form bar, worst pixel {worst:.2e} DN"
    );
}

// ── truth geometry ───────────────────────────────────────────────────────

/// One curve of each kind, with the round-trip tolerance its projection meets.
fn curves() -> Vec<(&'static str, Curve, f64)> {
    let a = P2::new(10.3, 20.7);
    vec![
        (
            "line",
            Curve::line(a, a + P2::polar(17f64.to_radians()) * 150.0),
            1e-9,
        ),
        (
            "clockwise arc",
            Curve::arc(P2::new(128.4, 127.6), 60.0, 0.3, 2.0),
            1e-9,
        ),
        (
            "anticlockwise arc",
            Curve::arc(P2::new(128.4, 127.6), 45.0, 2.9, -2.5),
            1e-9,
        ),
        (
            "S-bend",
            Curve::s_bend(P2::new(20.0, 60.0), 0.2, 50.0, 1.2),
            1e-9,
        ),
        (
            "sine",
            Curve::sine(P2::new(15.0, 90.0), P2::polar(0.15), 230.0, 10.0, 120.0),
            1e-6,
        ),
    ]
}

#[test]
fn nearest_inverts_the_normal_offset() {
    // Every |d| stays below each curve's smallest radius of curvature (the sine's is 36 px).
    for (name, curve, tol) in curves() {
        let len = curve.length();
        let (mut ds, mut dd) = (0.0f64, 0.0f64);
        for k in 0..=20 {
            let s = len * (0.02 + 0.96 * f64::from(k) / 20.0);
            for &d in &[-15.0, -3.3, 0.0, 2.5, 15.0] {
                let p = curve.center(s) + curve.normal(s) * d;
                let (s2, d2) = curve.nearest(p);
                ds = ds.max((s2 - s).abs());
                dd = dd.max((d2 - d).abs());
            }
        }
        assert!(
            ds < tol && dd < tol,
            "{name}: nearest(center(s) + d·normal(s)) must return (s, d), off by |Δs| {ds:.1e}, \
             |Δd| {dd:.1e}"
        );
    }
}

// ── rendering ────────────────────────────────────────────────────────────

#[test]
fn levels_edges_gaps_and_ends_land_where_the_truth_says() {
    // A light ribbon along y = 40 from x = −10 to 70, so s = x + 10; its width grows from 8 to
    // 16, 14 px at x = 50. No ribbon over s ∈ [30, 40], x ∈ [20, 30]. A step at x = 85 is
    // brighter to its right; a stripe parallel to the ribbon sits 25 px below it.
    let line = Curve::line(P2::new(-10.0, 40.0), P2::new(70.0, 40.0));
    let shape = RibbonShape::new(line, Width::Linear { w0: 8.0, w1: 16.0 }).gap(30.0, 40.0);
    let scene = Scene::new(96, 80, shape, 50.0, 180.0, 0.8)
        .gradient(P2::new(48.0, 40.0), P2::new(0.25, -0.1))
        .parallel(Stripe {
            offset: 25.0,
            width: 8.0,
            contrast: 40.0,
        })
        .step(Step {
            point: P2::new(85.0, 0.0),
            normal: P2::new(1.0, 0.0),
            contrast: 25.0,
        });
    let img = scene.render();
    let above = |x: usize, y: usize| img.at(x, y) - scene.background(P2::new(x as f64, y as f64));

    assert!((scene.shape.width(60.0) - 14.0).abs() < 1e-12);
    assert!(
        (above(50, 40) - 130.0).abs() < 1e-6,
        "centre {}",
        above(50, 40)
    );
    // A pixel centred on an edge (d = ±7) averages to half the contrast.
    for y in [33, 47] {
        assert!(
            (above(50, y) - 65.0).abs() < 1e-3,
            "edge y {y}: {}",
            above(50, y)
        );
    }
    assert!(
        above(50, 54).abs() < 1e-6,
        "beside the ribbon: {}",
        above(50, 54)
    );
    // The gap and the square end leave background; the parallel stripe goes on in the gap.
    assert_eq!(above(25, 40), 0.0, "in the gap");
    assert_eq!(above(75, 40), 0.0, "past the end");
    assert!(
        (above(25, 65) - 40.0).abs() < 1e-3,
        "stripe {}",
        above(25, 65)
    );
    // The step: on it, half its contrast; well to either side, all or nothing.
    assert!(
        (above(85, 5) - 12.5).abs() < 1e-6,
        "on the step: {}",
        above(85, 5)
    );
    assert!(
        (above(93, 5) - 25.0).abs() < 1e-9,
        "right of the step: {}",
        above(93, 5)
    );
    assert_eq!(above(77, 5), 0.0, "left of the step");
    // A dark ribbon is the same with the levels swapped.
    let dark = Scene {
        fg: 10.0,
        ..scene.clone()
    }
    .render();
    let below = dark.at(50, 40) - scene.background(P2::new(50.0, 40.0));
    assert!((below + 40.0).abs() < 1e-6, "dark centre {below}");
}

// ── the tracker ──────────────────────────────────────────────────────────

const TRACK_BG: f64 = 40.0;
const TRACK_FG: f64 = 180.0;
const TRACK_WIDTHS: [f64; 3] = [8.0, 30.0, 60.0];
const TRACK_SIGMAS: [f64; 2] = [0.8, 1.5];
const TRACK_NOISES_DN: [f64; 3] = [0.0, 2.0, 5.0];
const TRACK_TRIALS: u64 = 5;

/// A curve built at an origin.
type MakeCurve = fn(P2) -> Curve;

/// A curve of each kind, built at `origin` (the line's start, the sine's origin, the
/// arc's top-left corner).
fn track_curves() -> [(&'static str, MakeCurve); 3] {
    [
        ("line", |o| {
            Curve::line(o, o + P2::polar(17f64.to_radians()) * 200.0)
        }),
        // From −2.2 to −0.9 rad: the arc's top is 150 px above its centre, its left end
        // 88 px left of it.
        ("arc", |o| {
            Curve::arc(o + P2::new(88.3, 150.0), 150.0, -2.2, 1.3)
        }),
        ("sine", |o| {
            Curve::sine(o, P2::polar(0.1), 200.0, 8.0, 160.0)
        }),
    ]
}

/// The curve of `make` moved so that a ribbon of half-width `reach` px, blur included, fits
/// inside the smallest image around it, and that image's size.
fn fitted(make: MakeCurve, reach: f64) -> (Curve, usize, usize) {
    let probe = make(P2::new(0.0, 0.0));
    let len = probe.length();
    let (mut lo, mut hi) = (P2::new(f64::MAX, f64::MAX), P2::new(f64::MIN, f64::MIN));
    for k in 0..=200 {
        let c = probe.center(len * f64::from(k) / 200.0);
        lo = P2::new(lo.x.min(c.x), lo.y.min(c.y));
        hi = P2::new(hi.x.max(c.x), hi.y.max(c.y));
    }
    let margin = reach.ceil() + 2.0;
    let origin = P2::new(margin - lo.x, margin - lo.y);
    let size = |span: f64| (span + 2.0 * margin).ceil() as usize + 1;
    (make(origin), size(hi.x - lo.x), size(hi.y - lo.y))
}

/// One scene of the sweep, rendered once: a curve, a ribbon width and a blur.
struct TrackScene {
    label: String,
    shape: RibbonShape,
    clean: Raster,
    prior: Vec<Point2f>,
}

impl TrackScene {
    fn new(name: &str, make: MakeCurve, w: f64, sigma: f64, cfg: &RibbonConfig) -> Self {
        let (curve, width, height) = fitted(make, 0.5 * w + 6.0 * sigma);
        let shape = RibbonShape::new(curve, Width::Const(w));
        let len = shape.length();
        // The prior stops short of the square ends, where the pixels carry no truth: no
        // strip line comes within a pixel of them.
        let end = 2.0 * sigma + f64::from(cfg.track.half_width) + 2.0;
        let n = ((len - 2.0 * end) / 4.0).ceil() as usize;
        let prior = (0..=n)
            .map(|k| {
                let s = end + (len - 2.0 * end) * k as f64 / n as f64;
                let bend = 2.0 + (TAU * s / len).sin();
                (shape.curve.center(s) + shape.curve.normal(s) * bend).point()
            })
            .collect();
        let clean = Scene::new(width, height, shape.clone(), TRACK_BG, TRACK_FG, sigma).render();
        Self {
            label: format!("{name} w {w} σ {sigma}"),
            shape,
            clean,
            prior,
        }
    }
}

/// One cell's errors, px, pooled over its stations and trials.
#[derive(Default)]
struct TrackErrors {
    center: Vec<f32>,
    width: Vec<f32>,
    curve: Vec<f32>,
}

impl TrackErrors {
    /// Track `scene` under `noise` DN, seeded by `seed`, and pool every station.
    fn add(&mut self, tracker: &mut RibbonTracker, scene: &TrackScene, noise: f64, seed: u64) {
        let img = scene.clean.noisy(noise, seed).to_u8();
        let got = tracker
            .track(img.as_view(), &open(&scene.prior), None)
            .unwrap_or_else(|e| panic!("{} at {noise} DN: {e:?}", scene.label));
        let shape = &scene.shape;
        for smp in &got.samples {
            self.curve.push(shape.nearest(smp.point).1 as f32);
            if let Ok(hit) = smp.hit {
                let (s, d) = shape.nearest(hit.pair.center);
                self.center.push(d as f32);
                self.width
                    .push((f64::from(hit.pair.width) - shape.width(s)) as f32);
            }
        }
    }
}

/// The worst cells of the tracker sweep: centre, width and refined curve. Run once, for
/// the three rows that report it.
fn track_sweep() -> &'static [Measured; 3] {
    static SWEEP: OnceLock<[Measured; 3]> = OnceLock::new();
    SWEEP.get_or_init(|| sweep(RibbonPairing::PerStation))
}

/// The same sweep with coupled pairing (ADR-0019), its defaults.
fn coupled_sweep() -> &'static [Measured; 3] {
    static SWEEP: OnceLock<[Measured; 3]> = OnceLock::new();
    SWEEP.get_or_init(|| sweep(RibbonPairing::Coupled(RibbonCoupling::default())))
}

/// The sweep's worst cells with `pairing`.
fn sweep(pairing: RibbonPairing) -> [Measured; 3] {
    {
        let mut cells: [Vec<(f32, f32)>; 3] = Default::default();
        let mut cell = 0u64;
        for (name, make) in track_curves() {
            for &w in &TRACK_WIDTHS {
                let cfg = RibbonConfig {
                    min_width: (0.5 * w) as f32,
                    max_width: (1.5 * w) as f32,
                    pairing,
                    ..RibbonConfig::default()
                };
                let mut tracker = RibbonTracker::new(cfg).expect("a valid config");
                for &sigma in &TRACK_SIGMAS {
                    let scene = TrackScene::new(name, make, w, sigma, &cfg);
                    for &noise in &TRACK_NOISES_DN {
                        cell += 1;
                        let trials = if noise > 0.0 { TRACK_TRIALS } else { 1 };
                        let mut errs = TrackErrors::default();
                        for trial in 0..trials {
                            errs.add(&mut tracker, &scene, noise, cell << 8 | trial);
                        }
                        // Nearly every station must hit, or the rows would describe a few.
                        let (hits, n) = (errs.center.len(), errs.curve.len());
                        assert!(
                            hits * 20 >= n * 19,
                            "{} at {noise} DN: {hits} hits of {n} stations",
                            scene.label
                        );
                        let errors = [&errs.center, &errs.width, &errs.curve];
                        let [c, wd, cv] = errors.map(|e| mean_std(e));
                        let mode = if pairing == RibbonPairing::PerStation {
                            ""
                        } else {
                            "coupled "
                        };
                        eprintln!(
                            "{mode}ribbon {} at {noise} DN: centre {:+.4} ± {:.4}, width {:+.4} ± \
                             {:.4}, curve {:+.4} ± {:.4} ({hits} hits of {n})",
                            scene.label, c.0, c.1, wd.0, wd.1, cv.0, cv.1
                        );
                        for (k, m) in [c, wd, cv].into_iter().enumerate() {
                            cells[k].push(m);
                        }
                    }
                }
            }
        }
        cells.map(|c| Measured::worst_of(c.into_iter()))
    }
}

pub(super) fn ribbon_center_normal_sweep() -> Measured {
    track_sweep()[0]
}

pub(super) fn ribbon_width_sweep() -> Measured {
    track_sweep()[1]
}

pub(super) fn ribbon_track_curve_sweep() -> Measured {
    track_sweep()[2]
}

pub(super) fn ribbon_coupled_center_normal_sweep() -> Measured {
    coupled_sweep()[0]
}

pub(super) fn ribbon_coupled_width_sweep() -> Measured {
    coupled_sweep()[1]
}

pub(super) fn ribbon_coupled_track_curve_sweep() -> Measured {
    coupled_sweep()[2]
}
