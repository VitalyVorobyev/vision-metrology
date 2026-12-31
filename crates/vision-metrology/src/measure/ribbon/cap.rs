//! A ribbon's end, measured as a rim swept by rays from the middle of the chord between the
//! walls' last points, and chosen as one exact path over the rays.
//!
//! ## Geometry
//!
//! The walls' last points `L` and `R` give the chord's midpoint `c = (L + R)/2`, its half
//! length `h = |R − L|/2` and its unit direction `u = (R − L)/2h`. The outward direction
//! `o` is the chord's normal on the side the heading points to. Ray `k` of `K` leaves `c`
//! at angle `a = πk/(K − 1)`, in direction `−cos(a)·u + sin(a)·o`: the first ray runs
//! through `L`, the middle one along `o`, the last through `R`. Each ray is sampled at
//! radii `0, b, 2b, …` up to `reach · h`, for the radius step `b`.
//!
//! ## The path
//!
//! The rim's state on each ray is a radius bin, on the shared min-path (ADR-0020): one
//! plane of one dimension. Ray `k` pays `−h·Δa·e` for the saturated evidence `e` of its
//! bin where it is evidence, negative or at least the rim's least mean evidence `e_min`,
//! and nothing elsewhere: not evidence, or weaker positive evidence costs what featureless
//! background does. A step between rays pays
//! `κ·b²·Δj²/(h·Δa)`, bounded by the slope. The first and last rays are softly pinned to
//! the bins within one of `h`, and their rim points are then placed on `L` and `R`
//! exactly. Every other chosen bin with evidence at a local maximum of the response moves
//! to the vertex of the parabola through it and its neighbours, within half a bin.
//!
//! ## When an end is measured
//!
//! A ray at angle `a` from the chord meets a wall's extension at `h/|cos a|`, within the
//! search when `|cos a| ≥ 1/reach`. The walls alone can therefore give a rim strong mean
//! evidence. The *front* rays, those with `|cos a| < 1/reach` (the middle third at the
//! default reach) and always the ray or two nearest `o`, are the ones only an end can
//! explain: the end is measured when enough of their points are observed, their mean
//! evidence reaches the least a rim may have, and the rim in front does not run to the
//! search's edge.

// Invariants 6 (scratch reused), 12 (ties to the lower bin, through the min-path) and
// 20 (positions and sums in f64).

use std::f64::consts::PI;

use crate::contrast::ImageScale;
use vm_primitives::edge::{ProfileSample, ProfileSampler, ProfileSamplerConfig, ProfileStation};
use vm_primitives::{AsImageView, Error, ImageView, Pixel, Point2f, Vec2f};

use super::cap_config::{RibbonCapConfig, radius_bins, validate_cap};
use super::config::RibbonPolarity;
use crate::measure::numeric::minpath::{Grid, LayeredPath, Steps};
use crate::measure::strip::sat;

/// A measured ribbon end: the rim from the first wall's last point round to the second's.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct RibbonCap {
    /// One point per ray, in image coordinates: from the first wall's last point, round
    /// the end on its outward side, to the second wall's. The first and last points are
    /// the walls' points.
    pub rim: Vec<Point2f>,
    /// Each rim point's saturated evidence, in `(−1, 1)`, parallel to `rim`; `None` where
    /// its sample's support left the image or the mask, or where it lies on the slope of
    /// an edge whose peak cannot be located, because the derivative does not fall on both
    /// sides of it before invalid samples or the end of the ray. A point with little or no
    /// evidence lies where the path's smoothness carried it across rays without an edge.
    pub rim_evidence: Vec<Option<f32>>,
    /// The middle of the chord between the walls' last points: every ray starts here.
    pub center: Point2f,
    /// The unit normal of the chord on the side the ribbon was heading.
    pub outward: Vec2f,
    /// Half the chord's length, in pixels.
    pub half_chord: f32,
    /// How far the rim reaches past the chord along `outward`, in pixels: the largest
    /// `(p − center)·outward` over the points with evidence. A round end of radius `half_chord` reads `half_chord`, a
    /// square end at the chord reads about 0.
    pub extent: f32,
    /// The mean of `rim_evidence` over the points that have one, in `(−1, 1)`.
    pub evidence: f32,
    /// The fraction of rim points with evidence, in `[0, 1]`.
    pub coverage: f32,
}

/// Why a ribbon end was not measured. The end then stays the chord between the walls'
/// last points, as far as the measurement can tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RibbonCapReject {
    /// The tracker found no station with both walls to start the rim from.
    NoWalls,
    /// The walls' points coincide or are not finite, the heading is zero, not finite or
    /// along the chord, or the chord is too long for the radius grid.
    Geometry,
    /// Less than [`RibbonCapConfig::min_coverage`] of the rim's points, or of its front
    /// points, have evidence: the end lies off the image or under the mask.
    Unobserved,
    /// The rim's mean evidence was below [`RibbonCapConfig::min_evidence`]: no edge of the
    /// ribbon's polarity bounds it, as on a flat image or a ribbon of the other polarity.
    /// In an image of 0 to 1 it is the [`saturation`](RibbonCapConfig::saturation), which needs
    /// its `full_scale`.
    Weak,
    /// The walls are there but no end closes the ribbon within the search: the front points'
    /// mean evidence is below [`RibbonCapConfig::min_evidence`], or the rim in front runs to
    /// the search's edge. The ribbon goes on past [`reach`](RibbonCapConfig::reach) half
    /// chords, as when a prior stops short of the end.
    Open,
}

impl RibbonCapReject {
    /// A stable snake_case name: `"no_walls"`, `"geometry"`, `"unobserved"`, `"weak"` or
    /// `"open"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoWalls => "no_walls",
            Self::Geometry => "geometry",
            Self::Unobserved => "unobserved",
            Self::Weak => "weak",
            Self::Open => "open",
        }
    }
}

/// Measures a ribbon's end from its walls' last points: a rim swept by rays over the half
/// turn on the ribbon's outward side, chosen as one exact path (see [`RibbonCapConfig`]).
///
/// The search is bounded by the walls' own geometry: it reaches
/// [`reach`](RibbonCapConfig::reach) half chords from the chord's midpoint, whatever curve
/// led there. [`RibbonTracker`](super::RibbonTracker) measures each end of a ribbon with one
/// when [`RibbonConfig::ends`](super::RibbonConfig::ends) is set.
///
/// The capper owns its sampler and every buffer, so after the first call at a given size
/// [`measure`](Self::measure) allocates only its result.
///
/// # Example
/// ```
/// use vision_metrology::measure::{RibbonCapConfig, RibbonCapper, RibbonPolarity};
/// use vision_metrology::{Image, Point2f, Vec2f};
///
/// // A light ribbon 20 px wide running up the image, closed by a half disc of radius 10
/// // centred on (40, 30).
/// let (w, h) = (80usize, 80usize);
/// let data: Vec<u8> = (0..w * h)
///     .map(|i| {
///         let (x, y) = ((i % w) as f32 - 40.0, (i / w) as f32 - 30.0);
///         let d = if y > 0.0 { x.abs() - 10.0 } else { x.hypot(y) - 10.0 };
///         (40.0 + 160.0 * (0.5 - d).clamp(0.0, 1.0)).round() as u8
///     })
///     .collect();
/// let img = Image::from_vec(w, h, data).unwrap();
///
/// // The walls end on the chord y = 30, and the ribbon heads up (−y).
/// let walls = [Point2f::new(30.0, 30.0), Point2f::new(50.0, 30.0)];
/// let mut capper = RibbonCapper::new(RibbonCapConfig::default()).unwrap();
/// let cap = capper
///     .measure(&img.as_view(), None, walls, Vec2f::new(0.0, -1.0), RibbonPolarity::Light)
///     .unwrap();
/// for p in &cap.rim {
///     let r = (p.x - 40.0).hypot(p.y - 30.0);
///     assert!((r - 10.0).abs() < 0.6, "rim point at radius {r}");
/// }
/// assert!((cap.extent - 10.0).abs() < 0.6);
/// ```
#[derive(Debug, Clone)]
pub struct RibbonCapper {
    cfg: RibbonCapConfig,
    core: CapCore,
}

impl RibbonCapper {
    /// A capper for `cfg`.
    ///
    /// Fails with [`Error::InvalidConfig`] when a setting is out of range: a non-positive
    /// σ, saturation, radius step or slope, a reach below 1, a negative stiffness, fewer
    /// than 3 rays, `min_evidence` outside `[0, 1)` or `min_coverage` outside `(0, 1]`.
    pub fn new(cfg: RibbonCapConfig) -> Result<Self, Error> {
        validate_cap(&cfg)?;
        Ok(Self {
            cfg,
            core: CapCore::default(),
        })
    }

    /// The current config.
    pub fn config(&self) -> &RibbonCapConfig {
        &self.cfg
    }

    /// Replace the config, keeping the buffers. Validated as [`new`](Self::new) does; on
    /// an error the capper keeps its old config.
    pub fn set_config(&mut self, cfg: RibbonCapConfig) -> Result<(), Error> {
        validate_cap(&cfg)?;
        self.cfg = cfg;
        Ok(())
    }

    /// Measure the end of a ribbon whose walls' last points are `walls`, heading out of the
    /// ribbon along `heading` (any length; only its side of the chord matters), on `img`.
    ///
    /// `mask`, when given, has the image's size, and a zero pixel is not evidence. The rim
    /// runs from `walls[0]` to `walls[1]`. A ribbon lighter than its background is
    /// [`RibbonPolarity::Light`].
    ///
    /// An end that cannot be measured is a typed [`RibbonCapReject`]. A mask whose size
    /// differs from the image's leaves every ray unobserved.
    pub fn measure<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        mask: Option<ImageView<'_, u8>>,
        walls: [Point2f; 2],
        heading: Vec2f,
        polarity: RibbonPolarity,
    ) -> Result<RibbonCap, RibbonCapReject> {
        let img = img.as_view();
        let mut cfg = self.cfg;
        cfg.saturation = ImageScale::default().saturation(cfg.saturation, &img, mask);
        self.core
            .measure(&img, mask, walls, heading, polarity, &cfg)
    }
}

type V2 = [f64; 2];

/// The rays of the last measurement.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Fan {
    pub center: V2,
    /// The chord's unit direction, from the first wall to the second.
    pub along: V2,
    pub outward: V2,
    pub half_chord: f64,
    /// Rays and radius bins per ray.
    pub rays: usize,
    pub bins: usize,
    /// The radius step, in pixels.
    pub step: f64,
}

impl Fan {
    /// Ray `k`'s unit direction.
    pub(super) fn ray(&self, k: usize) -> V2 {
        let a = PI * k as f64 / (self.rays - 1) as f64;
        let (s, c) = a.sin_cos();
        [
            -c * self.along[0] + s * self.outward[0],
            -c * self.along[1] + s * self.outward[1],
        ]
    }
}

/// The measurement and its buffers, shared by [`RibbonCapper`] and the tracker's end stage.
#[derive(Debug, Clone, Default)]
pub(super) struct CapCore {
    sampler: ProfileSampler,
    stations: Vec<ProfileStation>,
    offsets: Vec<f32>,
    samples: Vec<Option<ProfileSample>>,
    /// Ray-major: the derivative along each ray, signed so the ribbon's edge is positive, in
    /// pixel values per pixel; 0 where not `valid`.
    pub resp: Vec<f32>,
    /// Whether each sample is evidence: valid, and, where positive, on the slope of a peak
    /// that is seen to fall on both sides.
    pub valid: Vec<bool>,
    /// Whether each sample's support lies on valid pixels.
    raw: Vec<bool>,
    path: LayeredPath,
    steps: Steps,
    /// The last measurement's rays; `None` when its geometry was rejected.
    pub fan: Option<Fan>,
}

/// The vertex of the parabola through `(−1, a)`, `(0, b)`, `(1, c)`, within half a step.
fn vertex(a: f32, b: f32, c: f32) -> f64 {
    let (a, b, c) = (f64::from(a), f64::from(b), f64::from(c));
    let den = a - 2.0 * b + c;
    if den < 0.0 {
        (0.5 * (a - c) / den).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// Whether the peak of the derivative `g` at `j` can be located: its neighbours are valid,
/// and on each side `g` falls to half the peak before it rises above the peak, meets an
/// invalid sample or leaves the ray. A rising tail cut short by invalid samples, ripples
/// on it included, fails on its outer side.
fn located_peak(raw: &[bool], g: &[f32], j: usize) -> bool {
    let (m, top) = (g.len(), g[j]);
    let falls = |side: &mut dyn Iterator<Item = usize>| {
        for k in side {
            if !raw[k] || g[k] > top {
                return false;
            }
            if g[k] <= 0.5 * top {
                return true;
            }
        }
        false
    };
    j > 0
        && j + 1 < m
        && raw[j - 1]
        && raw[j + 1]
        && falls(&mut (0..j).rev())
        && falls(&mut (j + 1..m))
}

/// Whether each sample is evidence, into `ok`: valid (`raw`) and, where the derivative `g`
/// is above the dead zone `eps`, on the slope of a peak that [`located_peak`] accepts. A
/// derivative at or below `eps` is not an edge, so rounding on a flat stretch does not
/// decide it. A climb from a sample moves to its larger neighbour while one is larger, so
/// it runs one way: climbs to the left are resolved from the left, climbs to the right
/// from the right.
fn climbs_to_peak(raw: &[bool], g: &[f32], eps: f32, ok: &mut [bool]) {
    let m = g.len();
    let up = |j: usize| {
        let mut best = j;
        if j > 0 && g[j - 1] > g[best] {
            best = j - 1;
        }
        if j + 1 < m && g[j + 1] > g[best] {
            best = j + 1;
        }
        best
    };
    // First `ok[j]` holds whether the climb from `j` passes only valid samples and ends on
    // a located peak.
    for j in 0..m {
        ok[j] = raw[j]
            && match up(j) {
                n if n == j => g[j] > eps && located_peak(raw, g, j),
                n if n < j => ok[n],
                _ => false,
            };
    }
    for j in (0..m).rev() {
        if up(j) > j {
            ok[j] = raw[j] && ok[j + 1];
        }
    }
    for j in 0..m {
        ok[j] = raw[j] && (g[j] <= eps || ok[j]);
    }
}

/// Whether ray `k` is a front ray, one only an end can explain: `|cos a| < 1/reach`, or
/// among the rays nearest the outward direction.
fn is_front(fan: &Fan, reach: f64, k: usize) -> bool {
    let cos = |k: usize| (PI * k as f64 / (fan.rays - 1) as f64).cos().abs();
    let nearest = (0..fan.rays).map(cos).fold(f64::INFINITY, f64::min);
    let c = cos(k);
    c < 1.0 / reach || c <= nearest + 1e-12
}

/// A front point within this many bins of the search's last bin has run to its edge.
const EDGE_BINS: usize = 2;

/// The refined bin of an evidence sample at `j` on a ray's responses `g`, evidence where
/// `ok`: at a local maximum, the vertex of the parabola through it and its neighbours,
/// within half a bin; elsewhere `j`. A bin beside a maximum is where the path's smoothness
/// held the rim, and moving it onto the maximum measured worse on every end fixture.
fn refine(g: &[f32], ok: &[bool], j: usize) -> f64 {
    let m = g.len();
    let peak = j > 0 && j + 1 < m && ok[j] && g[j] > 0.0 && g[j] >= g[j - 1] && g[j] >= g[j + 1];
    if peak {
        j as f64 + vertex(g[j - 1], g[j], g[j + 1])
    } else {
        j as f64
    }
}

impl CapCore {
    /// The rays for `walls` and `heading`, or `None` when their geometry is degenerate.
    fn fan(walls: [Point2f; 2], heading: Vec2f, cfg: &RibbonCapConfig) -> Option<Fan> {
        let l = [f64::from(walls[0].x), f64::from(walls[0].y)];
        let r = [f64::from(walls[1].x), f64::from(walls[1].y)];
        let chord = [r[0] - l[0], r[1] - l[1]];
        let len = chord[0].hypot(chord[1]);
        let hd = [f64::from(heading.x), f64::from(heading.y)];
        let hn = hd[0].hypot(hd[1]);
        if !(len.is_finite() && len > 1e-6 && hn.is_finite() && hn > 0.0) {
            return None;
        }
        let along = [chord[0] / len, chord[1] / len];
        let mut outward = [-along[1], along[0]];
        let side = (outward[0] * hd[0] + outward[1] * hd[1]) / hn;
        if side.abs() < 1e-3 {
            return None;
        }
        if side < 0.0 {
            outward = [-outward[0], -outward[1]];
        }
        let half_chord = 0.5 * len;
        let bins = radius_bins(cfg, half_chord)?;
        Some(Fan {
            center: [0.5 * (l[0] + r[0]), 0.5 * (l[1] + r[1])],
            along,
            outward,
            half_chord,
            rays: cfg.tuning.rays,
            bins,
            step: f64::from(cfg.tuning.step_px),
        })
    }

    /// Measure one end with the saturation of `cfg` resolved for `img`; see
    /// [`RibbonCapper::measure`].
    pub(super) fn measure<P: Pixel>(
        &mut self,
        img: &ImageView<'_, P>,
        mask: Option<ImageView<'_, u8>>,
        walls: [Point2f; 2],
        heading: Vec2f,
        polarity: RibbonPolarity,
        cfg: &RibbonCapConfig,
    ) -> Result<RibbonCap, RibbonCapReject> {
        self.fan = Self::fan(walls, heading, cfg);
        let fan = self.fan.ok_or(RibbonCapReject::Geometry)?;
        self.sample(img, mask, &fan, polarity, cfg);
        self.solve(&fan, cfg);
        self.read_out(&fan, cfg)
    }

    /// Fill `resp` and `valid` along every ray.
    fn sample<P: Pixel>(
        &mut self,
        img: &ImageView<'_, P>,
        mask: Option<ImageView<'_, u8>>,
        fan: &Fan,
        polarity: RibbonPolarity,
        cfg: &RibbonCapConfig,
    ) {
        let c = Point2f::new(fan.center[0] as f32, fan.center[1] as f32);
        self.stations.clear();
        self.stations.extend((0..fan.rays).map(|k| {
            let d = fan.ray(k);
            ProfileStation {
                p: c,
                n: Vec2f::new(d[0] as f32, d[1] as f32),
            }
        }));
        self.offsets.clear();
        self.offsets
            .extend((0..fan.bins).map(|j| (j as f64 * fan.step) as f32));
        let n = fan.rays * fan.bins;
        self.samples.clear();
        self.samples.resize(n, None);
        let scfg = ProfileSamplerConfig { sigma: cfg.sigma };
        // The config and the geometry are checked, so an error is only a mask whose size
        // differs from the image's: nothing is observed.
        let sampled = self.sampler.sample(
            img,
            mask,
            &self.stations,
            &self.offsets,
            &scfg,
            &mut self.samples,
        );
        // The ribbon's edge falls outwards on a light ribbon and rises on a dark one.
        let sign = match polarity {
            RibbonPolarity::Light => -1.0f32,
            RibbonPolarity::Dark => 1.0,
        };
        self.resp.clear();
        self.raw.clear();
        for smp in &self.samples {
            match smp.filter(|_| sampled.is_ok()) {
                Some(s) if s.derivative.is_finite() => {
                    self.resp.push(sign * s.derivative);
                    self.raw.push(true);
                }
                _ => {
                    self.resp.push(0.0);
                    self.raw.push(false);
                }
            }
        }
        // Responses this small are no edge: a flat image's rounding is not evidence.
        let eps = 1e-3 * cfg.saturation.value();
        // A rising derivative that runs into an invalid sample is the tail of an edge that
        // cannot be seen: a positive sample is evidence only where climbing the derivative
        // from it along the ray ends on a peak seen to fall on both sides.
        self.valid.clear();
        for (raw, g) in self
            .raw
            .chunks_exact(fan.bins)
            .zip(self.resp.chunks_exact(fan.bins))
        {
            let start = self.valid.len();
            self.valid.resize(start + raw.len(), false);
            climbs_to_peak(raw, g, eps, &mut self.valid[start..]);
        }
        for (r, &v) in self.resp.iter_mut().zip(&self.valid) {
            if !v {
                *r = 0.0;
            }
        }
    }

    /// Solve the rim's path over the rays.
    fn solve(&mut self, fan: &Fan, cfg: &RibbonCapConfig) {
        let (k_rays, m) = (fan.rays, fan.bins);
        let da = PI / (k_rays - 1) as f64;
        let w = fan.half_chord * da;
        let b = fan.step;
        let t = &cfg.tuning;
        self.steps.coef = [(f64::from(t.stiffness) * b * b / w) as f32, 0.0];
        self.steps.band = [
            ((f64::from(t.max_slope) * w / b + 1e-9).floor() as usize).max(1),
            0,
        ];
        self.steps.switch.clear();
        self.steps.switch.push(0.0);
        let grid = Grid {
            planes: 1,
            dims: [m, 1],
        };
        self.path.reset(k_rays, grid, &self.steps);
        let s = cfg.saturation.value();
        // A sample that is not evidence costs what featureless background does: nothing.
        // Neither does positive evidence weaker than a rim's least: near the chord's middle
        // the rays crowd together, and one noise blob gives several of them a weak, aligned
        // response that would otherwise draw the rim across an unobserved stretch.
        let floor = cfg.min_evidence;
        for k in 0..k_rays {
            let resp = &self.resp[k * m..(k + 1) * m];
            let valid = &self.valid[k * m..(k + 1) * m];
            for ((u, &g), &v) in self.path.unary_mut(k).iter_mut().zip(resp).zip(valid) {
                let e = sat(g, s);
                *u = if v && (e <= 0.0 || e >= floor) {
                    (-w * f64::from(e)) as f32
                } else {
                    0.0
                };
            }
        }
        // Soft pins: far above any path's evidence, `w` per ray at most.
        let pin = (1e3 * (w * k_rays as f64 + 1.0)) as f32;
        let jh = ((fan.half_chord / b).round() as usize).min(m - 1);
        let (lo, hi) = (jh.saturating_sub(1), (jh + 1).min(m - 1));
        for k in [0, k_rays - 1] {
            self.path.pin(k, 0, [lo, 0], [hi, 0], pin);
        }
        // Every unary is finite, so a path exists.
        let solved = self.path.solve_with(false);
        debug_assert!(solved.is_some(), "a rim path always exists");
    }

    /// The rim from the solved path.
    fn read_out(&self, fan: &Fan, cfg: &RibbonCapConfig) -> Result<RibbonCap, RibbonCapReject> {
        let (k_rays, m) = (fan.rays, fan.bins);
        let reach = f64::from(cfg.reach);
        let mut rim = Vec::with_capacity(k_rays);
        let mut rim_evidence = Vec::with_capacity(k_rays);
        let (mut sum, mut count, mut extent) = (0.0f64, 0usize, f64::NEG_INFINITY);
        let (mut front_sum, mut front_seen, mut front) = (0.0f64, 0usize, 0usize);
        let mut open = false;
        for (k, &j) in self.path.path().iter().enumerate() {
            let (g, ok) = (
                &self.resp[k * m..(k + 1) * m],
                &self.valid[k * m..(k + 1) * m],
            );
            let e = ok[j].then(|| sat(g[j], cfg.saturation.value()));
            let d = fan.ray(k);
            // The pinned rays end on the walls' points themselves.
            let r = if k == 0 || k + 1 == k_rays {
                fan.half_chord
            } else if e.is_some() {
                refine(g, ok, j) * fan.step
            } else {
                j as f64 * fan.step
            };
            if let Some(e) = e {
                sum += f64::from(e);
                count += 1;
                extent = extent.max(r * (d[0] * fan.outward[0] + d[1] * fan.outward[1]));
            }
            if is_front(fan, reach, k) {
                front += 1;
                if let Some(e) = e {
                    front_sum += f64::from(e);
                    front_seen += 1;
                }
                open |= j + 1 + EDGE_BINS >= m;
            }
            let p = [fan.center[0] + r * d[0], fan.center[1] + r * d[1]];
            rim.push(Point2f::new(p[0] as f32, p[1] as f32));
            rim_evidence.push(e);
        }
        let min_coverage = f64::from(cfg.min_coverage);
        let coverage = count as f64 / k_rays as f64;
        if coverage < min_coverage || (front_seen as f64) < min_coverage * front as f64 {
            return Err(RibbonCapReject::Unobserved);
        }
        let min_evidence = f64::from(cfg.min_evidence);
        let evidence = sum / count as f64;
        if evidence < min_evidence {
            return Err(RibbonCapReject::Weak);
        }
        if open || front_sum / (front_seen as f64) < min_evidence {
            return Err(RibbonCapReject::Open);
        }
        Ok(RibbonCap {
            rim,
            rim_evidence,
            center: Point2f::new(fan.center[0] as f32, fan.center[1] as f32),
            outward: Vec2f::new(fan.outward[0] as f32, fan.outward[1] as f32),
            half_chord: fan.half_chord as f32,
            extent: extent as f32,
            evidence: evidence as f32,
            coverage: coverage as f32,
        })
    }
}

#[cfg(test)]
#[path = "cap_tests.rs"]
mod tests;
