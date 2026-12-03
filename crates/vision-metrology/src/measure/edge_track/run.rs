//! The run: stations on the prior, one strip caliper each, the selection, the smoothing
//! solve, and the result.
//!
//! The algorithm is written once, over a [`Probe`] that performs each caliper measurement
//! and is told what each station came to. [`Quiet`] only measures; the tracing probe in
//! `trace.rs` measures through `diagnostics::explain` and keeps every station's evidence.

use std::num::NonZeroUsize;

use vm_primitives::{Error, ImageView, Pixel, Point2f, Vec2f};

use super::config::{EdgeSelection, EdgeTrackConfig, strip_extent};
use super::path::{Cand, EdgePath, Setup, sat};
use super::result::{
    EdgeHit, EdgeReject, EdgeStation, EdgeSummary, EdgeTrackReject, Tally, TrackedEdge,
};
use crate::curve::Curve;
use crate::curve::stations::{V2, perp, station_count};
use crate::curve::uniform::{
    arc_lengths, chord_tangents, chord_tangents_closed, curvature, curvature_closed, resample,
};
use crate::measure::stations::{
    Penalty, SolveScratch, longest_run_missing, longest_run_missing_closed, offset_window,
    solve_offsets,
};
use crate::measure::{Caliper, MeasureEdge, MeasureStrip, RejectReason};

/// What the run reports to, and measures through.
pub(super) trait Probe {
    /// What a measurement leaves for its station's report.
    type Seen;

    /// Measure with `cal` as placed, and leave its edges in `edges`.
    fn measure<P: Pixel>(
        &mut self,
        cal: &mut Caliper,
        img: &ImageView<'_, P>,
        edges: &mut Vec<MeasureEdge>,
    ) -> (Result<(), RejectReason>, Self::Seen);

    /// One station of the finished run, in station order: its strip, the offsets
    /// `(lo, hi)` it admitted, what `measure` saw there, and what it reports.
    fn station(
        &mut self,
        _strip: &MeasureStrip,
        _window: (f64, f64),
        _seen: Self::Seen,
        _station: &EdgeStation,
    ) {
    }
}

/// The probe [`EdgeTracker::track`](super::EdgeTracker::track) runs with: it measures and
/// records nothing.
pub(super) struct Quiet;

impl Probe for Quiet {
    type Seen = ();

    fn measure<P: Pixel>(
        &mut self,
        cal: &mut Caliper,
        img: &ImageView<'_, P>,
        edges: &mut Vec<MeasureEdge>,
    ) -> (Result<(), RejectReason>, ()) {
        edges.clear();
        let measured = cal.measure(img).map(|found| edges.extend_from_slice(found));
        (measured, ())
    }
}

/// Reusable buffers: after the first call at a size, a run allocates only its result
/// (invariant 6).
#[derive(Debug, Clone, Default)]
pub(super) struct Scratch {
    /// The prior's vertices, in `f64`.
    src: Vec<V2>,
    cum: Vec<f64>,
    /// The stations.
    pts: Vec<V2>,
    tan: Vec<V2>,
    kappa: Vec<f64>,
    windows: Vec<(f64, f64)>,
    strips: Vec<MeasureStrip>,
    edges: Vec<MeasureEdge>,
    /// Every station's candidates, one run per station.
    cands: Vec<Cand>,
    runs: Vec<(usize, usize)>,
    /// Why a station has no candidate, where it has none.
    empty: Vec<Option<EdgeReject>>,
    /// Each station's observed offset, read where `valid`.
    obs: Vec<f64>,
    valid: Vec<bool>,
    path: EdgePath,
    solve: SolveScratch,
}

/// The strip geometry of a run: every strip has the same length and counts.
#[derive(Debug, Clone, Copy)]
struct StripSpec {
    half_len: f64,
    half_width: f32,
    samples: NonZeroUsize,
    across: NonZeroUsize,
}

impl StripSpec {
    /// The strips, as [`strip_extent`] sizes them; the config's validation caps the counts.
    fn new(cfg: &EdgeTrackConfig) -> Self {
        let e = strip_extent(cfg);
        let count = |v: f64| NonZeroUsize::new(v as usize).unwrap_or(NonZeroUsize::MIN);
        Self {
            half_len: e.half_len,
            half_width: cfg.caliper.half_width,
            samples: count(e.samples),
            across: count(e.across),
        }
    }

    /// The strip through `point`, scanning along `normal` from `−n` to `+n`.
    fn place(&self, [x, y]: V2, [nx, ny]: V2) -> MeasureStrip {
        let h = self.half_len;
        MeasureStrip {
            start: Point2f::new((x - h * nx) as f32, (y - h * ny) as f32),
            end: Point2f::new((x + h * nx) as f32, (y + h * ny) as f32),
            half_width: self.half_width,
            samples: Some(self.samples),
            across: Some(self.across),
        }
    }
}

/// Half a pixel's diagonal: a pixel whose centre is this close to a box touches it.
const PIXEL_REACH: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Whether `mask` excludes a pixel that touches the box around `p` reaching from
/// `along.0` to `along.1` px along the scan `n` and `across` px to either side along `t`.
/// Every pixel of the box's bounding rectangle is tested, so an isolated excluded pixel
/// is found at any orientation. Pixels off the image are not the mask's to exclude.
fn masked(
    mask: &ImageView<'_, u8>,
    p: V2,
    (n, t): (V2, V2),
    along: (f64, f64),
    across: f64,
) -> bool {
    let (lo, hi) = (along.0 - PIXEL_REACH, along.1 + PIXEL_REACH);
    let side = across + PIXEL_REACH;
    // The box's corners bound it.
    let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for a in [lo, hi] {
        for c in [-side, side] {
            let (x, y) = (p[0] + a * n[0] + c * t[0], p[1] + a * n[1] + c * t[1]);
            (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
        }
    }
    if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
        return false;
    }
    let (w, h) = (mask.width() as f64, mask.height() as f64);
    let (xa, xb) = (x0.floor().max(0.0), x1.ceil().min(w - 1.0));
    let (ya, yb) = (y0.floor().max(0.0), y1.ceil().min(h - 1.0));
    if xa > xb || ya > yb {
        return false;
    }
    for y in ya as usize..=yb as usize {
        let row = mask.row(y);
        for (x, &m) in row
            .iter()
            .enumerate()
            .take(xb as usize + 1)
            .skip(xa as usize)
        {
            if m != 0 {
                continue;
            }
            let (dx, dy) = (x as f64 - p[0], y as f64 - p[1]);
            let (a, c) = (dx * n[0] + dy * n[1], dx * t[0] + dy * t[1]);
            if a >= lo && a <= hi && c.abs() <= side {
                return true;
            }
        }
    }
    false
}

/// What the candidates of one station are filtered and scored with.
struct Filter<'a, 'm> {
    cfg: &'a EdgeTrackConfig,
    mask: Option<&'a ImageView<'m, u8>>,
    /// The image's last column and row.
    last: (f32, f32),
    /// How far, in pixels, a masked pixel spoils an edge: the derivative kernel's reach,
    /// `4σ`, and a pixel of interpolation.
    guard: f64,
    /// The strip's half-width, in pixels.
    half_width: f64,
}

impl Filter<'_, '_> {
    /// Append the candidates among `edges` to `cands`: on the image, inside `window`, and
    /// clear of the mask. When there are none, the reason. `frame` is the station's normal
    /// and tangent.
    fn collect(
        &self,
        edges: &[MeasureEdge],
        center_t: f64,
        spacing: f32,
        window: (f64, f64),
        frame: (V2, V2),
        cands: &mut Vec<Cand>,
    ) -> Option<EdgeReject> {
        let start = cands.len();
        let (mut on_image, mut hidden) = (false, false);
        for e in edges {
            // An edge in border fill is not evidence.
            if !(e.p.x >= 0.0 && e.p.y >= 0.0 && e.p.x <= self.last.0 && e.p.y <= self.last.1) {
                continue;
            }
            on_image = true;
            let offset = f64::from(e.t) - center_t;
            if !(offset >= window.0 && offset <= window.1) {
                continue;
            }
            // The kernel reaches `guard` px from the edge along the scan, and as far beyond
            // the strip's outer lines.
            let p = [f64::from(e.p.x), f64::from(e.p.y)];
            let (g, across) = (self.guard, self.half_width + self.guard);
            if self
                .mask
                .is_some_and(|m| masked(m, p, frame, (-g, g), across))
            {
                hidden = true;
                continue;
            }
            let strength = e.amplitude / spacing;
            let loss = self.cfg.expected.map_or(0.0, |x| {
                let z = (offset - f64::from(x.offset)) / f64::from(x.width);
                f64::from(x.weight) * (1.0 - (-0.5 * z * z).exp())
            });
            cands.push(Cand {
                edge: *e,
                offset,
                strength,
                cost: -sat(strength, self.cfg.saturation) + loss as f32,
            });
        }
        if cands.len() > start {
            None
        } else if !on_image {
            Some(EdgeReject::Caliper(RejectReason::OffImage))
        } else if hidden {
            Some(EdgeReject::Masked)
        } else {
            Some(EdgeReject::Offset)
        }
    }
}

/// Track the edge on `img` along `prior`.
pub(super) fn run<P: Pixel, R: Probe>(
    cfg: &EdgeTrackConfig,
    cal: &mut Caliper,
    s: &mut Scratch,
    img: &ImageView<'_, P>,
    prior: &Curve,
    mask: Option<&ImageView<'_, u8>>,
    probe: &mut R,
) -> Result<TrackedEdge, Error> {
    let closed = prior.is_closed();
    if let Some(m) = mask
        && (m.width(), m.height()) != (img.width(), img.height())
    {
        return Err(Error::SizeMismatch {
            expected: img.width() * img.height(),
            actual: m.width() * m.height(),
        });
    }
    s.src.clear();
    s.src.extend(
        prior
            .points()
            .iter()
            .map(|p| [f64::from(p.x), f64::from(p.y)]),
    );
    if closed {
        // Once round, back to the first vertex.
        s.src.push(s.src[0]);
    }
    let length = arc_lengths(&s.src, &mut s.cum);
    let ends = station_count(length, f64::from(cfg.spacing)).ok_or(Error::InvalidConfig(
        "edge prior needs more than 2^22 stations at this spacing",
    ))?;
    // An open prior has a station at each end of every interval; a closed one has a
    // station per interval, and none repeated at the seam.
    let n = if closed { (ends - 1).max(3) } else { ends };
    resample(&s.src, &s.cum, n + usize::from(closed), &mut s.pts);
    s.pts.truncate(n);
    if s.pts.iter().all(|p| *p == s.pts[0]) {
        return Err(Error::Degenerate("edge prior's stations coincide"));
    }
    let h = length / (n - usize::from(!closed)) as f64;
    let t = &cfg.tuning;
    let window = f64::from(t.tangent_window_px);
    if closed {
        chord_tangents_closed(&s.pts, h, window, &mut s.tan);
        curvature_closed(&s.tan, h, &mut s.kappa);
    } else {
        chord_tangents(&s.pts, h, window, &mut s.tan);
        curvature(&s.tan, h, &mut s.kappa);
    }

    // Every station's strip, measured; its candidates kept.
    let spec = StripSpec::new(cfg);
    let reach = f64::from(cfg.max_offset);
    let filter = Filter {
        cfg,
        mask,
        last: (
            img.width().saturating_sub(1) as f32,
            img.height().saturating_sub(1) as f32,
        ),
        guard: 4.0 * f64::from(cfg.caliper.profile.sigma) + 1.0,
        half_width: f64::from(cfg.caliper.half_width),
    };
    s.windows.clear();
    s.strips.clear();
    s.cands.clear();
    s.runs.clear();
    s.empty.clear();
    // Holds nothing for the quiet probe, so it does not allocate.
    let mut seen = Vec::with_capacity(n);
    for i in 0..n {
        let (point, tangent) = (s.pts[i], s.tan[i]);
        let normal = perp(tangent);
        let window = offset_window(s.kappa[i], reach);
        let strip = spec.place(point, normal);
        cal.set_strip(strip);
        let (measured, sn) = probe.measure(cal, img, &mut s.edges);
        seen.push(sn);
        let start = s.cands.len();
        let frame = (normal, tangent);
        let empty = match measured {
            Err(r) => Some(EdgeReject::Caliper(r)),
            Ok(()) => filter.collect(
                &s.edges,
                // The station's position along the strip, from the strip's own `f64`
                // geometry.
                0.5 * strip.geometry().length,
                cal.spacing(),
                window,
                frame,
                &mut s.cands,
            ),
        };
        // A station that found nothing with excluded pixels in its window is masked,
        // whatever its strip made of what was left.
        let empty = empty.map(|r| match mask {
            Some(m) if masked(m, point, frame, window, filter.half_width) => EdgeReject::Masked,
            _ => r,
        });
        s.runs.push((start, s.cands.len()));
        s.empty.push(empty);
        s.windows.push(window);
        s.strips.push(strip);
    }

    // The selection.
    let setup = Setup {
        reach,
        h,
        closed,
        margin_tol: f64::from(t.margin_tol_px),
    };
    match &cfg.selection {
        EdgeSelection::Independent => s.path.independent(&s.cands, &s.runs, &setup),
        EdgeSelection::Coupled(c) => s.path.coupled(
            &s.cands,
            &s.runs,
            &s.windows,
            &setup,
            c,
            -sat(c.absent_level, cfg.saturation),
        ),
    }

    // The refined curve: a robust smoothing of the observed offsets, bridged across the
    // stations that observed nothing.
    s.obs.clear();
    s.valid.clear();
    for c in &s.path.chosen {
        s.obs.push(c.map_or(0.0, |i| s.cands[i].offset));
        s.valid.push(c.is_some());
    }
    let n_observed = s.valid.iter().filter(|&&v| v).count();
    let support = n_observed as f64 / n as f64;
    let missing = if closed {
        longest_run_missing_closed(&s.valid)
    } else {
        longest_run_missing(s.valid.iter().copied())
    };
    let gap = missing as f64 * h;
    let mut reject = None;
    let mut solved = None;
    if n_observed == 0 || support < f64::from(t.min_support) {
        reject = Some(EdgeTrackReject::TooFewObserved);
    } else {
        let open = Penalty::new(0.0, f64::from(t.tension_px), f64::from(t.bending_px), h);
        let penalty = if closed { open.cyclic() } else { open };
        solved = Some(
            solve_offsets(
                &s.obs,
                &s.valid,
                penalty,
                t.loss,
                t.irls_iters.get(),
                &mut s.solve,
            )
            .ok_or(Error::Degenerate("edge solve lost positive definiteness"))?,
        );
        if t.max_gap.is_some_and(|g| gap > f64::from(g)) {
            reject = Some(EdgeTrackReject::GapTooLong);
        }
    }

    let mut tally = Tally::default();
    let mut stations = Vec::with_capacity(n);
    let mut points = Vec::with_capacity(n);
    let (mut sum2, mut max) = (0.0f64, 0.0f64);
    for i in 0..n {
        let (point, tangent) = (s.pts[i], s.tan[i]);
        let normal = perp(tangent);
        let (u, weight) = match solved {
            Some(_) => (s.solve.d()[i], s.solve.weights()[i]),
            None => (0.0, 0.0),
        };
        let hit = match s.path.chosen[i] {
            Some(j) => {
                let c = &s.cands[j];
                let r = c.offset - u;
                sum2 += r * r;
                max = max.max(r.abs());
                Ok(EdgeHit {
                    edge: c.edge,
                    offset: c.offset as f32,
                    strength: c.strength,
                    residual: r as f32,
                    weight: weight as f32,
                })
            }
            None => Err(s.empty[i].unwrap_or(EdgeReject::Absent)),
        };
        if let Err(r) = hit {
            tally.add(r);
        }
        let v = |[x, y]: V2| Vec2f::new(x as f32, y as f32);
        stations.push(EdgeStation {
            point: Point2f::new(point[0] as f32, point[1] as f32),
            tangent: v(tangent),
            normal: v(normal),
            hit,
            smoothed: u as f32,
            margin: s.path.margins[i],
        });
        points.push(Point2f::new(
            (point[0] + u * normal[0]) as f32,
            (point[1] + u * normal[1]) as f32,
        ));
    }
    for (((station, strip), &window), sn) in
        stations.iter().zip(&s.strips).zip(&s.windows).zip(seen)
    {
        probe.station(strip, window, sn, station);
    }
    let residual_rms = if n_observed > 0 {
        (sum2 / n_observed as f64).sqrt()
    } else {
        0.0
    };
    Ok(TrackedEdge {
        curve: if closed {
            Curve::closed(points)?
        } else {
            Curve::open(points)?
        },
        stations,
        spacing: h as f32,
        summary: EdgeSummary {
            n_observed,
            support: support as f32,
            longest_gap: gap as f32,
            residual_rms: residual_rms as f32,
            residual_max: max as f32,
            margin: s.path.margin(),
            irls_iters: solved.map_or(0, |v| v.irls_iters),
            rejects: tally.to_vec(),
            reject,
        },
    })
}
