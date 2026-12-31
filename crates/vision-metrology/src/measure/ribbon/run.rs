//! The two-stage run: tracking passes that move the curve, then the final measurement.
//!
//! The algorithm is written once, over a [`Probe`] that performs each caliper measurement
//! and is told what each station and pass did. [`Quiet`] only measures; the tracing probe
//! in `trace.rs` measures through `diagnostics::explain_input` and records everything. Each stage
//! chooses its stations' walls per station (`pairing.rs`) or along the whole curve
//! (`coupled_stage.rs`), as the config's pairing says.

use vm_primitives::{Error, Pixel, Point2f, Vec2f};

use super::cap::{CapCore, RibbonCap, RibbonCapReject};
use super::config::{RibbonCaliper, RibbonConfig, strip_spec};
use super::coupled_stage::{self, CoupledScratch, Stage};
use super::coupling::RibbonPairing;
use super::curve::{station_count, step_scale};
use super::ends::{EndScratch, Side, measure_ends};
use super::pairing::{Gates, choose, sort_edges};
use super::result::{
    RibbonHit, RibbonPass, RibbonPathScore, RibbonReject, RibbonSample, RibbonSolve, RibbonStop,
    RibbonSummary, RibbonTrack, RibbonWall, TrackedRibbon,
};
use super::stats::{Tally, ribbon_stats};
use crate::curve::stations::{V2, perp};
use crate::curve::uniform::{arc_lengths, chord_tangents, curvature, resample};
use crate::measure::below::AllBelow;
use crate::measure::caliper::Input;
use crate::measure::stations::{
    Penalty, SolveScratch, longest_run_missing, offset_window, solve_offsets,
};
use crate::measure::strip::StripSpec;
use crate::measure::{Caliper, MeasureEdge, MeasureStrip, RejectReason};

/// Where one station measures: its point, its unit tangent and normal, and the window
/// `[lo, hi]` its pair's centre offset must fall in, in pixels along the normal.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pose {
    pub point: V2,
    pub tangent: V2,
    pub normal: V2,
    pub window: (f64, f64),
}

/// What one stage made of one station.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Outcome {
    /// The pair, or why there is none.
    pub hit: Result<RibbonHit, RibbonReject>,
    /// The one wall of a [`RibbonReject::OneSided`] station.
    pub wall: Option<RibbonWall>,
    /// The coupled path's margin, at a station with a wall.
    pub margin: Option<f32>,
    /// The ribbon's centre offset for the tracking solve, where the stage saw the ribbon.
    pub obs: Option<f64>,
}

impl Outcome {
    /// A per-station pair or rejection.
    fn pair(hit: Result<RibbonHit, RibbonReject>) -> Self {
        Self {
            obs: hit.as_ref().ok().map(|h| f64::from(h.offset)),
            hit,
            wall: None,
            margin: None,
        }
    }
}

/// What the run reports to, and measures through.
pub(super) trait Probe {
    /// What a measurement leaves for its station's report.
    type Seen;

    /// Measure with `cal` as placed, and leave its edges in `edges`.
    fn measure<P: Pixel>(
        &mut self,
        cal: &mut Caliper,
        img: Input<'_, P>,
        edges: &mut Vec<MeasureEdge>,
    ) -> (Result<(), RejectReason>, Self::Seen);

    /// Station `i` measured, in tracking pass `pass` or in the final stage when `None`:
    /// where, what `measure` saw there, and what the stage made of it.
    fn station(
        &mut self,
        _pass: Option<usize>,
        _i: usize,
        _pose: &Pose,
        _strip: &MeasureStrip,
        _seen: Self::Seen,
        _out: &Outcome,
    ) {
    }

    /// Tracking pass `pass` solved: the last IRLS weights (0 at an invalid station) and the
    /// correction applied to each station, in pixels along its normal. A pass with too
    /// few pairs to solve reports zeros for both.
    fn solved(&mut self, _pass: usize, _weights: &[f64], _corrections: &[f64]) {}

    /// The end stage measured `side` from final station `station`: `core` holds its rays'
    /// evidence, and `cap` is what it made of them.
    fn cap(
        &mut self,
        _side: Side,
        _station: usize,
        _core: &CapCore,
        _cap: &Result<RibbonCap, RibbonCapReject>,
    ) {
    }
}

/// The probe [`RibbonTracker::track`](super::RibbonTracker::track) runs with: it measures and
/// records nothing.
pub(super) struct Quiet;

impl Probe for Quiet {
    type Seen = ();

    fn measure<P: Pixel>(
        &mut self,
        cal: &mut Caliper,
        img: Input<'_, P>,
        edges: &mut Vec<MeasureEdge>,
    ) -> (Result<(), RejectReason>, ()) {
        edges.clear();
        let measured = cal
            .measure_input(img)
            .map(|found| edges.extend_from_slice(found));
        (measured, ())
    }
}

/// Reusable buffers: after the first call at a size, a run allocates only its result
/// (invariant 6).
#[derive(Debug, Clone, Default)]
pub(super) struct Scratch {
    /// The prior, then each pass's moved stations, before resampling.
    src: Vec<V2>,
    cum: Vec<f64>,
    /// The stations.
    pts: Vec<V2>,
    tan: Vec<V2>,
    normals: Vec<V2>,
    kappa: Vec<f64>,
    /// One stage's poses and outcomes.
    poses: Vec<Pose>,
    outs: Vec<Outcome>,
    /// Each station's observed centre offset, read where `valid`.
    obs: Vec<f64>,
    valid: Vec<bool>,
    /// The correction applied to each station.
    applied: Vec<f64>,
    edges: Vec<MeasureEdge>,
    solve: SolveScratch,
    coupled: CoupledScratch,
    ends: EndScratch,
    /// What the calipers of the last stage read.
    below: AllBelow,
}

/// The gates of a stage whose caliper is `c`.
fn gates(cfg: &RibbonConfig, c: &RibbonCaliper) -> Gates {
    Gates {
        polarity: cfg.polarity,
        min_width: f64::from(cfg.min_width),
        max_width: f64::from(cfg.max_width),
        max_offset: f64::from(c.max_offset),
        clearance: cfg.clearance.map(f64::from),
        min_margin: cfg.min_margin.map(f64::from),
    }
}

/// Tangents, normals and curvature of the current stations, `h` apart.
fn frame(s: &mut Scratch, h: f64, window: f64) {
    chord_tangents(&s.pts, h, window, &mut s.tan);
    curvature(&s.tan, h, &mut s.kappa);
    s.normals.clear();
    s.normals.extend(s.tan.iter().map(|&t| perp(t)));
}

/// Drop the edges located outside the image, in border fill: they are not evidence, and a
/// strip off the image would otherwise find whatever the border mode extends from the
/// image's edge.
pub(super) fn retain_inside<P: Pixel>(edges: &mut Vec<MeasureEdge>, img: Input<'_, P>) {
    let (w, h) = (
        img.image.width().saturating_sub(1) as f32,
        img.image.height().saturating_sub(1) as f32,
    );
    edges.retain(|e| e.p.x >= 0.0 && e.p.y >= 0.0 && e.p.x <= w && e.p.y <= h);
}

/// Place `cal` at `pose`, measure through `probe`, and choose the pair.
#[allow(clippy::too_many_arguments)]
fn measure_station<P: Pixel, R: Probe>(
    probe: &mut R,
    cal: &mut Caliper,
    img: Input<'_, P>,
    edges: &mut Vec<MeasureEdge>,
    spec: &StripSpec,
    g: &Gates,
    pose: &Pose,
    station: (Option<usize>, usize),
    below: &mut AllBelow,
) -> Outcome {
    let strip = spec.place(pose.point, pose.normal);
    cal.set_placed_strip(strip);
    let (measured, seen) = probe.measure(cal, img, edges);
    below.add(cal);
    let hit = match measured {
        Ok(()) => {
            retain_inside(edges, img);
            if edges.is_empty() {
                Err(RibbonReject::Caliper(RejectReason::OffImage))
            } else {
                sort_edges(edges);
                let center_t = 0.5 * strip.geometry.length;
                choose(edges, center_t, pose.window, g)
            }
        }
        Err(reason) => Err(RibbonReject::Caliper(reason)),
    };
    let out = Outcome::pair(hit);
    probe.station(station.0, station.1, pose, &strip.strip, seen, &out);
    out
}

/// The pose of station `i` with an offset reach of `reach` px.
fn pose_at(s: &Scratch, i: usize, reach: f64) -> Pose {
    Pose {
        point: s.pts[i],
        tangent: s.tan[i],
        normal: s.normals[i],
        window: offset_window(s.kappa[i], reach),
    }
}

/// One stage over every station, as `cfg.pairing` says: each station's outcome into
/// `s.outs`, each reported to `probe`, and the coupled path's score. `h` is the station
/// spacing and `pass` the tracking pass, `None` in the final stage.
#[allow(clippy::too_many_arguments)]
fn measure_stage<P: Pixel, R: Probe>(
    probe: &mut R,
    cal: &mut Caliper,
    img: Input<'_, P>,
    s: &mut Scratch,
    cfg: &RibbonConfig,
    c: &RibbonCaliper,
    h: f64,
    pass: Option<usize>,
) -> Option<RibbonPathScore> {
    let spec = strip_spec(c, cfg);
    let reach = f64::from(c.max_offset);
    s.poses.clear();
    for i in 0..s.pts.len() {
        let pose = pose_at(s, i, reach);
        s.poses.push(pose);
    }
    s.outs.clear();
    s.below = AllBelow::default();
    match &cfg.pairing {
        RibbonPairing::PerStation => {
            let g = gates(cfg, c);
            for (i, pose) in s.poses.iter().enumerate() {
                let (edges, below, at) = (&mut s.edges, &mut s.below, (pass, i));
                let out = measure_station(probe, cal, img, edges, &spec, &g, pose, at, below);
                s.outs.push(out);
            }
            None
        }
        RibbonPairing::Coupled(coupling) => {
            let stage = Stage {
                spec,
                polarity: cfg.polarity,
                min_width: f64::from(cfg.min_width),
                max_width: f64::from(cfg.max_width),
                reach,
                h,
                clearance: cfg.clearance.map(f64::from),
                cfg: coupling,
            };
            Some(coupled_stage::measure(
                probe,
                cal,
                img,
                &s.poses,
                &mut s.edges,
                &mut s.outs,
                &mut s.coupled,
                &stage,
                pass,
                &mut s.below,
            ))
        }
    }
}

/// Track `prior` on `img` and measure the ribbon along the refined curve.
pub(super) fn run<P: Pixel, R: Probe>(
    cfg: &RibbonConfig,
    track_cal: &mut Caliper,
    measure_cal: &mut Caliper,
    s: &mut Scratch,
    img: Input<'_, P>,
    prior: &[Point2f],
    probe: &mut R,
) -> Result<TrackedRibbon, Error> {
    s.src.clear();
    s.src
        .extend(prior.iter().map(|p| [f64::from(p.x), f64::from(p.y)]));
    let length = arc_lengths(&s.src, &mut s.cum);
    let n = station_count(length, f64::from(cfg.spacing))?;
    resample(&s.src, &s.cum, n, &mut s.pts);
    let mut h = length / (n - 1) as f64;

    let t = &cfg.tuning;
    let window = f64::from(t.tangent_window_px);
    let mut passes = Vec::with_capacity(t.passes.get());
    let mut stop = RibbonStop::PassLimit;
    for pass in 0..t.passes.get() {
        frame(s, h, window);
        let path = measure_stage(probe, track_cal, img, s, cfg, &cfg.track, h, Some(pass));
        let mut tally = Tally::default();
        s.obs.clear();
        s.valid.clear();
        for out in &s.outs {
            if let Err(r) = out.hit {
                tally.add(r);
            }
            s.obs.push(out.obs.unwrap_or(0.0));
            s.valid.push(out.obs.is_some());
        }
        let n_valid = s.valid.iter().filter(|&&v| v).count();
        let support = n_valid as f64 / n as f64;
        let gap = longest_run_missing(s.valid.iter().copied()) as f64 * h;
        let mut record = RibbonPass {
            n_valid,
            support: support as f32,
            longest_gap: gap as f32,
            solve: None,
            rejects: tally.to_vec(),
            path,
        };
        if n_valid == 0 || support < f64::from(t.min_support) {
            s.applied.clear();
            s.applied.resize(n, 0.0);
            s.solve.smooth.weights.clear();
            s.solve.smooth.weights.resize(n, 0.0);
            probe.solved(pass, s.solve.weights(), &s.applied);
            passes.push(record);
            stop = RibbonStop::TooFewValid;
            break;
        }

        let penalty = Penalty::new(
            f64::from(t.damping),
            f64::from(t.tension_px),
            f64::from(t.bending_px),
            h,
        );
        let solved = solve_offsets(
            &s.obs,
            &s.valid,
            penalty,
            t.loss,
            t.irls_iters.get(),
            &mut s.solve,
        )
        .ok_or(Error::Degenerate("ribbon solve is not finite"))?;
        let alpha = step_scale(&s.pts, &s.normals, &s.kappa, s.solve.d());
        let solved_max = s.solve.d().iter().fold(0.0f64, |m, d| m.max(d.abs()));
        s.applied.clear();
        s.applied.extend(s.solve.d().iter().map(|&d| alpha * d));
        let (mut sum2, mut max) = (0.0f64, 0.0f64);
        s.src.clear();
        for ((&p, &nrm), &c) in s.pts.iter().zip(&s.normals).zip(&s.applied) {
            sum2 += c * c;
            max = max.max(c.abs());
            s.src.push([p[0] + c * nrm[0], p[1] + c * nrm[1]]);
        }
        probe.solved(pass, s.solve.weights(), &s.applied);
        let moved = arc_lengths(&s.src, &mut s.cum);
        resample(&s.src, &s.cum, n, &mut s.pts);
        h = moved / (n - 1) as f64;

        record.solve = Some(RibbonSolve {
            correction_rms: (sum2 / n as f64).sqrt() as f32,
            correction_max: max as f32,
            residual_rms: solved.residual_rms as f32,
            residual_max: solved.residual_max as f32,
            step_scale: alpha as f32,
            irls_iters: solved.irls_iters,
        });
        passes.push(record);
        // Judged on the solved correction, so a step the fold guard shortened is never
        // taken for convergence.
        if alpha == 1.0 && solved_max < f64::from(t.tol) {
            stop = RibbonStop::Converged;
            break;
        }
    }

    // The final stage: new poses on the refined stations, the stricter caliper, no
    // feedback into the curve.
    frame(s, h, window);
    let path = measure_stage(probe, measure_cal, img, s, cfg, &cfg.measure, h, None);
    let mut tally = Tally::default();
    let mut samples = Vec::with_capacity(n);
    for (pose, out) in s.poses.iter().zip(&s.outs) {
        if let Err(r) = out.hit {
            tally.add(r);
        }
        samples.push(RibbonSample {
            point: Point2f::new(pose.point[0] as f32, pose.point[1] as f32),
            normal: Vec2f::new(pose.normal[0] as f32, pose.normal[1] as f32),
            hit: out.hit,
            wall: out.wall,
            margin: out.margin,
        });
    }
    let hits = samples.iter().filter_map(|smp| smp.hit.as_ref().ok());
    let stats = ribbon_stats(hits);
    let n_used = stats.map_or(0, |st| st.n_used);
    let gap = longest_run_missing(samples.iter().map(|smp| smp.hit.is_ok()));
    let ends = cfg.ends.as_ref().map(|c| {
        measure_ends(
            probe,
            img,
            &samples,
            &s.poses,
            h,
            cfg.polarity,
            c,
            &mut s.ends,
        )
    });
    Ok(TrackedRibbon {
        centerline: samples.iter().map(|smp| smp.point).collect(),
        spacing: h as f32,
        summary: RibbonSummary {
            support: (n_used as f64 / n as f64) as f32,
            longest_gap: (gap as f64 * h) as f32,
            stats,
            rejects: tally.to_vec(),
            path,
            below_threshold: s.below.get(),
        },
        samples,
        track: RibbonTrack { passes, stop },
        ends,
    })
}
