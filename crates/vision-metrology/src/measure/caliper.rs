//! The reusable caliper: a placed geometry, a 1-D profile, subpixel edges.

use std::num::NonZeroUsize;

use vm_primitives::{
    AsImageView, Derivative1D, Edge1DConfig, Edge1DDetector, EdgePolarity, Error,
    HalfContrastConfig, ImageView, LevelCrossing1D, LevelEdge, LevelOutcome, Pixel, Point2f,
    SubpixRefine,
};

use super::config::{
    Derivative, EdgeSelect, Locate, MeasureConfig, OffImage, PolaritySelect, RejectReason,
};
use super::continuous::{ContinuousProfile, Scan};
use super::placement::{
    MeasureArc, MeasureRadial, MeasureRect, MeasureStrip, PlacedStrip, Placement,
};
use super::sampling::{fill_profile, fill_strip_profile, local_gradient};
use super::select::{Candidate, MeasureEdge, MeasurePair, pair_edges, select_edges};

/// Image and optional visibility travelling together through sampling, refinement
/// and the obliquity gate. Only bead tracking supplies a mask, after validation.
#[derive(Clone, Copy)]
pub(super) struct Input<'a, P: Pixel> {
    pub image: &'a ImageView<'a, P>,
    pub mask: Option<&'a ImageView<'a, u8>>,
}

/// A reusable caliper: place it, then measure frame after frame.
///
/// Owns the profile buffer, the 1-D detector and the output vectors, so a
/// measurement allocates nothing after the first call at a given size. Results
/// are handed back as borrowed slices for the same reason; copy them if you
/// need to outlive the next call.
///
/// # Example
/// ```
/// use vision_metrology::measure::{Caliper, MeasureConfig, MeasureRect};
/// use vision_metrology::{Image, Point2f};
///
/// // A vertical step: dark left of x = 30, bright from x = 30 on.
/// let mut data = vec![20u8; 64 * 64];
/// for y in 0..64 {
///     for x in 30..64 {
///         data[y * 64 + x] = 200;
///     }
/// }
/// let img = Image::from_vec(64, 64, data).unwrap();
///
/// // Scan horizontally through the step, averaging 21 rows.
/// let mut cal = Caliper::rect(
///     MeasureRect {
///         center: Point2f::new(32.0, 32.0),
///         angle: 0.0,
///         half_len: 20.0,
///         half_width: 10.0,
///     },
///     MeasureConfig::default(),
/// )?;
///
/// let edges = cal.measure(&img.as_view()).expect("an edge");
/// assert_eq!(edges.len(), 1);
/// // Pixel centres: the transition sits between x = 29 and x = 30.
/// assert!((edges[0].p.x - 29.5).abs() < 0.05, "found at {}", edges[0].p.x);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Caliper {
    placement: Placement,
    cfg: MeasureConfig,
    det: Edge1DDetector,
    levels_finder: LevelCrossing1D,
    /// The sampler and buffers of [`Derivative::Continuous`].
    cont: ContinuousProfile,
    profile: Vec<f32>,
    /// Edges that passed threshold, polarity and the obliquity gate, before `select`.
    cands: Vec<Candidate>,
    /// The candidates `select` kept (refined, for `Locate::HalfContrast`).
    chosen: Vec<Candidate>,
    /// The level crossings behind the last call's edges.
    levels: Vec<LevelEdge>,
    edges: Vec<MeasureEdge>,
    pairs: Vec<MeasurePair>,
    /// Whether the last call computed a derivative response for its profile.
    fresh: bool,
}

impl Caliper {
    /// Place a caliper on a rectangle.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a placement and a config that no image can be measured
    /// with: see [`set_config`](Self::set_config).
    pub fn rect(rect: MeasureRect, cfg: MeasureConfig) -> Result<Self, Error> {
        Self::new(Placement::Rect(rect), cfg)
    }

    /// Place a caliper on an arc.
    ///
    /// # Errors
    /// As [`rect`](Self::rect).
    pub fn arc(arc: MeasureArc, cfg: MeasureConfig) -> Result<Self, Error> {
        Self::new(Placement::Arc(arc), cfg)
    }

    /// Place a caliper radially on a circle, averaging along the arc.
    ///
    /// Prefer this over [`rect`](Self::rect) whenever the edge being measured
    /// is curved — see [`MeasureRadial`].
    ///
    /// # Errors
    /// As [`rect`](Self::rect).
    pub fn radial(radial: MeasureRadial, cfg: MeasureConfig) -> Result<Self, Error> {
        Self::new(Placement::Radial(radial), cfg)
    }

    /// Place a caliper on a strip between two points.
    ///
    /// The strip can fix its sample counts and reports `t` as the distance from
    /// `start` — see [`MeasureStrip`].
    ///
    /// # Errors
    /// As [`rect`](Self::rect).
    pub fn strip(strip: MeasureStrip, cfg: MeasureConfig) -> Result<Self, Error> {
        Self::new(Placement::Strip(strip.into()), cfg)
    }

    fn new(placement: Placement, cfg: MeasureConfig) -> Result<Self, Error> {
        check(&placement, &cfg)?;
        Ok(Self::unchecked(placement, cfg))
    }

    /// A caliper for [`place`](Self::place) to put somewhere.
    pub(super) fn idle() -> Self {
        let origin = MeasureRect {
            center: Point2f::origin(),
            angle: 0.0,
            half_len: 1.0,
            half_width: 0.0,
        };
        Self::unchecked(Placement::Rect(origin), MeasureConfig::default())
    }

    /// A tracker's caliper, on a strip and with a config that [`check_strip`] passed.
    pub(super) fn on_checked_strip(strip: PlacedStrip, cfg: MeasureConfig) -> Self {
        Self::unchecked(Placement::Strip(strip), cfg)
    }

    fn unchecked(placement: Placement, cfg: MeasureConfig) -> Self {
        Self {
            placement,
            det: Edge1DDetector::new(),
            levels_finder: LevelCrossing1D::new(),
            cont: ContinuousProfile::default(),
            cfg,
            profile: Vec::new(),
            cands: Vec::new(),
            chosen: Vec::new(),
            levels: Vec::new(),
            edges: Vec::new(),
            pairs: Vec::new(),
            fresh: false,
        }
    }

    /// Move the caliper to a new rectangle, keeping its buffers.
    ///
    /// # Errors
    /// As [`set_config`](Self::set_config).
    pub fn set_rect(&mut self, rect: MeasureRect) -> Result<(), Error> {
        self.place(Placement::Rect(rect), self.cfg)
    }

    /// Move the caliper to a new arc, keeping its buffers.
    ///
    /// # Errors
    /// As [`set_config`](Self::set_config).
    pub fn set_arc(&mut self, arc: MeasureArc) -> Result<(), Error> {
        self.place(Placement::Arc(arc), self.cfg)
    }

    /// Move the caliper to a new radial placement, keeping its buffers.
    ///
    /// # Errors
    /// As [`set_config`](Self::set_config).
    pub fn set_radial(&mut self, radial: MeasureRadial) -> Result<(), Error> {
        self.place(Placement::Radial(radial), self.cfg)
    }

    /// Move the caliper to a new strip, keeping its buffers.
    ///
    /// # Errors
    /// As [`set_config`](Self::set_config).
    pub fn set_strip(&mut self, strip: MeasureStrip) -> Result<(), Error> {
        self.place(Placement::Strip(strip.into()), self.cfg)
    }

    /// Replace the extraction config.
    ///
    /// # Errors
    /// Every constructor and setter checks the config together with the placement, so that
    /// [`measure`](Self::measure) has nothing left to refuse. The error is
    /// [`Error::InvalidConfig`], and the caliper stays as it was, when
    /// - a number in the placement is NaN or infinite, its scan has no length (a `half_len` or
    ///   `radius` that is not positive, an `angle_extent` of 0, a strip whose ends are one
    ///   point), or its half-width is negative;
    /// - a threshold or a distance in the config is NaN, the sampling step is not positive and
    ///   finite, or σ or the smoothing radius is negative or not finite;
    /// - a value of [`Locate::HalfContrast`] is negative, or its far flank is nearer than its
    ///   near one;
    /// - the scan needs more than 4 million samples along or across it, or a smoothing kernel
    ///   of more than 65 536 samples to a side.
    pub fn set_config(&mut self, cfg: MeasureConfig) -> Result<(), Error> {
        self.place(self.placement, cfg)
    }

    /// Set the placement and the config in one step: each alone may not go with the old other.
    pub(super) fn place(&mut self, placement: Placement, cfg: MeasureConfig) -> Result<(), Error> {
        check(&placement, &cfg)?;
        self.placement = placement;
        self.cfg = cfg;
        Ok(())
    }

    /// Move a tracker's caliper to another strip of the length and counts that
    /// [`check_strip`] passed, whose geometry is known in `f64`.
    pub(super) fn set_placed_strip(&mut self, strip: PlacedStrip) {
        self.placement = Placement::Strip(strip);
    }

    /// Replace a tracker's config by one that [`check_strip`] passed.
    pub(super) fn set_checked_config(&mut self, cfg: MeasureConfig) {
        self.cfg = cfg;
    }

    /// The current config.
    pub fn config(&self) -> &MeasureConfig {
        &self.cfg
    }

    /// The averaged 1-D profile from the last [`measure`](Self::measure) call.
    ///
    /// Useful for diagnostics — plotting it shows immediately whether a missed
    /// edge was a threshold problem or a placement problem.
    pub fn profile(&self) -> &[f32] {
        &self.profile
    }

    /// Distance between profile samples, in pixels, at the current placement and config.
    ///
    /// The scan's extent divided by `samples − 1`, where the extent is `2·half_len` for a
    /// rect or radial placement, `|angle_extent|·radius` of arc length for an arc and the
    /// length for a strip. It differs from
    /// [`ProfileConfig::step`](super::ProfileConfig::step) whenever the extent is not a
    /// whole number of steps; a profile shorter than two samples reports `step`.
    ///
    /// It converts a profile index, such as [`LevelEdge::x`], to pixels along the scan:
    /// index `x` sits `x · spacing` from the first sample.
    pub fn spacing(&self) -> f32 {
        self.spacing_f64() as f32
    }

    /// [`spacing`](Self::spacing) before rounding.
    pub(crate) fn spacing_f64(&self) -> f64 {
        let step = self.cfg.profile.step;
        self.placement
            .spacing(step, self.placement.profile_len(step))
    }

    /// Number of lines averaged across the scan.
    pub(crate) fn across(&self) -> usize {
        self.placement.across_count()
    }

    /// The edges that passed threshold, polarity and the obliquity gate on the last call,
    /// before `select`.
    pub(crate) fn candidates(&self) -> impl ExactSizeIterator<Item = MeasureEdge> + '_ {
        self.cands.iter().map(|c| c.edge)
    }

    /// The derivative response of the last call's profile, in input units per profile
    /// sample, with [`Derivative::Continuous`]'s validity per sample (`None` otherwise:
    /// every sample of the default derivatives is read, border fill included); `None`
    /// when the last call stopped before differentiating its profile. Valid until the next
    /// call.
    pub(crate) fn response(&self) -> Option<(&[f32], Option<&[bool]>)> {
        if !self.fresh {
            return None;
        }
        Some(if self.continuous() {
            (&self.cont.resp, Some(self.cont.valid()))
        } else {
            (self.det.response(), None)
        })
    }

    /// The smoothed profile and the derivative response of the last profile, recomputed
    /// with the current config. Off the hot path: it allocates both, and leaves every
    /// result of the last call as it was.
    pub(crate) fn smoothed_and_response(&mut self) -> (Vec<f32>, Vec<f32>) {
        if self.continuous() {
            return (self.profile.clone(), self.cont.resp.clone());
        }
        let det_cfg = self.detector_config(self.spacing_f64(), SubpixRefine::Parabolic3);
        let smoothed = self.det.smooth_validated(&self.profile, &det_cfg).to_vec();
        let _ = self.det.detect_validated(&self.profile, &det_cfg);
        (smoothed, self.det.response().to_vec())
    }

    /// The level crossings behind the edges of the last [`measure`](Self::measure) call:
    /// the one crossing of [`Locate::MidpointCrossing`], one per refined edge of
    /// [`Locate::HalfContrast`], none for [`Locate::GradientPeak`].
    ///
    /// Positions are in profile samples, like the [`profile`](Self::profile) index
    /// ([`spacing`](Self::spacing) converts them to pixels); the levels are on the input
    /// pixel scale. A rejected call keeps the crossings it found
    /// before the gate that rejected it.
    pub fn levels(&self) -> &[LevelEdge] {
        &self.levels
    }

    /// Extract edges from the image under the current placement.
    ///
    /// `Ok` carries the edges, valid until the next call on this caliper; `Err`
    /// names the gate that rejected them. On a production line the distinction
    /// between "no edge in the window" and "the crossing was too oblique" is
    /// the difference between a missing part and a mis-taught recipe, so there
    /// is no variant of this call that discards it — an empty `Ok(&[])` is
    /// unrepresentable, because an extraction that found nothing always has a
    /// [`RejectReason`].
    pub fn measure<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
    ) -> Result<&[MeasureEdge], RejectReason> {
        let img = img.as_view();
        self.measure_input(Input {
            image: &img,
            mask: None,
        })
    }

    pub(super) fn measure_input<P: Pixel>(
        &mut self,
        input: Input<'_, P>,
    ) -> Result<&[MeasureEdge], RejectReason> {
        let inside = self.build_profile(input);
        if !inside && self.cfg.profile.off_image == OffImage::Reject {
            self.clear_results();
            return Err(RejectReason::OffImage);
        }
        match self.extract(input, !inside) {
            Some(reason) => Err(reason),
            None => Ok(&self.edges),
        }
    }

    /// Extract opposite-polarity edge pairs — one per bar or gap crossed.
    ///
    /// Pairs are formed greedily in scan order: each edge is matched with the
    /// next edge of the opposite polarity, and both are then consumed. This is
    /// the behaviour that reads a bar as one object rather than two.
    ///
    /// Ignores [`MeasureConfig::select`] and [`MeasureConfig::polarity`] —
    /// pairing needs every edge of both polarities to be visible.
    /// [`MeasureConfig::locate`] still applies; [`Locate::MidpointCrossing`] finds a
    /// single edge, so it never forms a pair.
    ///
    /// `Err` names the gate that left no edge, as for [`measure`](Self::measure). An empty
    /// list means that edges were found and no two of them form a pair: there is one edge, or
    /// all have the same polarity. To see them, call
    /// [`diagnostics::explain`](super::diagnostics::explain) with this caliper and
    /// `select: All` and `polarity: Any` in its config. Its `candidates` are the edges, with
    /// position, polarity and amplitude, and its `response` shows how far the missing side
    /// is below `threshold`.
    pub fn measure_pairs<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
    ) -> Result<&[MeasurePair], RejectReason> {
        let saved = (self.cfg.select, self.cfg.polarity);
        self.cfg.select = EdgeSelect::All;
        self.cfg.polarity = PolaritySelect::Any;
        let rejected = self.measure(img).err();
        (self.cfg.select, self.cfg.polarity) = saved;
        if let Some(reason) = rejected {
            return Err(reason);
        }

        pair_edges(&self.edges, &mut self.pairs);
        Ok(&self.pairs)
    }

    /// Whether the profile comes from [`Derivative::Continuous`].
    fn continuous(&self) -> bool {
        self.cfg.profile.derivative == Derivative::Continuous
    }

    /// Where the continuous sampler evaluates, for the current placement and profile.
    fn scan(&self) -> Scan {
        let (step, n) = (self.cfg.profile.step, self.profile.len());
        Scan {
            placement: self.placement,
            n,
            across: self.placement.across_count(),
            sigma: self.cfg.profile.sigma,
            spacing: self.placement.spacing(step, n),
        }
    }

    /// Fill `profile` with the cross-averaged intensity along the scan axis (for
    /// [`Derivative::Continuous`], the smoothed intensity, and its response).
    ///
    /// Returns `false` when any sample fell outside the image (for `Continuous`, when any
    /// sample's support did), so the caller can report [`RejectReason::OffImage`] rather
    /// than silently measuring border fill.
    fn build_profile<P: Pixel>(&mut self, input: Input<'_, P>) -> bool {
        let img = input.image;
        let n = self.placement.profile_len(self.cfg.profile.step);
        self.profile.clear();
        self.profile.resize(n, 0.0);
        if self.continuous() {
            let scan = self.scan();
            return self.cont.build(input, scan, &mut self.profile);
        }
        if n == 0 || img.width() == 0 || img.height() == 0 {
            return false;
        }
        let half_width = self.placement.half_width();
        let across = self.placement.across_count();
        let border = self.cfg.profile.border;
        let profile = &mut self.profile;
        // One loop per placement, so the per-sample geometry is not dispatched in it.
        match self.placement {
            Placement::Rect(r) => fill_profile(profile, img, half_width, across, border, |i, s| {
                r.sample_point(i, n, s)
            }),
            Placement::Arc(a) => fill_profile(profile, img, half_width, across, border, |i, s| {
                a.sample_point(i, n, s)
            }),
            Placement::Radial(r) => {
                fill_profile(profile, img, half_width, across, border, |i, s| {
                    r.sample_point(i, n, s)
                })
            }
            Placement::Strip(st) => {
                fill_strip_profile(profile, img, st.geometry, half_width, across, border)
            }
        }
    }

    fn clear_results(&mut self) {
        self.fresh = false;
        self.cands.clear();
        self.chosen.clear();
        self.levels.clear();
        self.edges.clear();
        self.pairs.clear();
    }

    /// Locate edges on the profile, gate and select them, and fill `edges`.
    fn extract<P: Pixel>(&mut self, input: Input<'_, P>, off_image: bool) -> Option<RejectReason> {
        self.clear_results();
        let n = self.profile.len();
        if n < 3 {
            return Some(RejectReason::ProfileTooShort);
        }
        // Border fill is not evidence: a continuous profile reads 0 there, which a level
        // method would take for an intensity.
        let level = !matches!(self.cfg.locate, Locate::GradientPeak { .. });
        if level && self.continuous() && !self.cont.all_valid() {
            return Some(RejectReason::OffImage);
        }
        // `sigma` and the level methods' distances are in pixels, the profile in samples.
        let spacing = self.placement.spacing(self.cfg.profile.step, n);
        let found = match self.cfg.locate {
            Locate::GradientPeak { refine } => self
                .gradient_candidates(input, spacing, refine)
                .and_then(|()| self.gate_and_select(input)),
            Locate::MidpointCrossing {
                endpoint_samples,
                min_contrast,
            } => self
                .midpoint_candidate(spacing, endpoint_samples, min_contrast)
                .and_then(|()| self.gate_and_select(input)),
            Locate::HalfContrast {
                flank_near_px,
                flank_far_px,
                tol_px,
                max_iter,
                min_contrast,
            } => {
                let hc = HalfContrastConfig {
                    flank_near: in_samples(flank_near_px, spacing),
                    flank_far: in_samples(flank_far_px, spacing),
                    tol: in_samples(tol_px, spacing),
                    max_iter,
                    min_contrast,
                };
                self.gradient_candidates(input, spacing, SubpixRefine::Parabolic3)
                    .and_then(|()| self.gate_and_select(input))
                    .and_then(|()| self.refine_half_contrast(spacing, &hc))
            }
        };
        match found {
            Ok(()) => {
                self.edges.extend(self.chosen.iter().map(|c| c.edge));
                None
            }
            // A profile partly made of border fill that held nothing reports that.
            Err(RejectReason::NoEdge | RejectReason::LowContrast | RejectReason::NoCrossing)
                if off_image =>
            {
                Some(RejectReason::OffImage)
            }
            Err(reason) => Some(reason),
        }
    }

    /// The 1-D detector configuration for a profile sampled every `spacing` pixels.
    fn detector_config(&self, spacing: f64, refine: SubpixRefine) -> Edge1DConfig {
        Edge1DConfig {
            sigma: in_samples(self.cfg.profile.sigma, spacing).max(1e-3),
            derivative: derivative_in_samples(self.cfg.profile.derivative, spacing),
            border: self.cfg.profile.border,
            pos_thresh: self.cfg.threshold,
            neg_thresh: self.cfg.threshold,
            refine,
        }
    }

    /// Fill `cands` with the derivative peaks that pass threshold and polarity, mapped to
    /// image space.
    fn gradient_candidates<P: Pixel>(
        &mut self,
        input: Input<'_, P>,
        spacing: f64,
        refine: SubpixRefine,
    ) -> Result<(), RejectReason> {
        // Detect *both* polarities and filter afterwards. Pushing the polarity
        // into the detector's thresholds would make a wrong-polarity edge
        // indistinguishable from no edge at all, and those two call for
        // opposite fixes.
        let threshold = self.cfg.threshold;
        let det_cfg = self.detector_config(spacing, refine);
        let want = self.cfg.polarity;
        let denom = profile_denom(self.profile.len());
        let placement = self.placement;
        let peaks = if self.continuous() {
            let scan = self.scan();
            self.cont.find_peaks(input, scan, threshold);
            &self.cont.peaks
        } else {
            self.det.detect_validated(&self.profile, &det_cfg)
        };
        self.fresh = true;
        let mut any_peak = false;
        for pk in peaks.iter().filter(|pk| pk.strength >= threshold) {
            any_peak = true;
            if want.admits(pk.polarity) {
                let (p, t) = placement.point_at(pk.x, denom);
                self.cands.push(Candidate {
                    x: pk.x,
                    edge: MeasureEdge {
                        p,
                        t,
                        amplitude: pk.strength,
                        polarity: pk.polarity,
                    },
                });
            }
        }
        match (self.cands.is_empty(), any_peak) {
            (false, _) => Ok(()),
            (true, true) => Err(RejectReason::WrongPolarity),
            (true, false) => Err(RejectReason::NoEdge),
        }
    }

    /// Put the one midpoint crossing in `cands`, checking contrast, then polarity, then
    /// that a crossing exists.
    fn midpoint_candidate(
        &mut self,
        spacing: f64,
        endpoint_samples: NonZeroUsize,
        min_contrast: f32,
    ) -> Result<(), RejectReason> {
        let det_cfg = self.detector_config(spacing, SubpixRefine::Parabolic3);
        let n = self.profile.len();
        let continuous = self.continuous();
        let smooth = smoothed(&mut self.det, &self.profile, &det_cfg, continuous);
        let (before, after) = self
            .levels_finder
            .end_levels(smooth, endpoint_samples)
            .map_err(|_| RejectReason::ProfileTooShort)?;
        let contrast = (f64::from(after) - f64::from(before)).abs();
        if contrast < f64::from(min_contrast) {
            return Err(RejectReason::LowContrast);
        }
        let polarity = if after > before {
            EdgePolarity::Rising
        } else {
            EdgePolarity::Falling
        };
        let first_admits = match self.cfg.select {
            EdgeSelect::StrongestInOrder(seq) => seq.first.admits(polarity),
            _ => true,
        };
        if !(self.cfg.polarity.admits(polarity) && first_admits) {
            return Err(RejectReason::WrongPolarity);
        }
        let level = (0.5 * (f64::from(before) + f64::from(after))) as f32;
        let middle = (n - 1) as f64 / 2.0;
        let off_middle = |x: f32| (f64::from(x) - middle).abs();
        let x = self
            .levels_finder
            .crossings(smooth, level, polarity)
            .iter()
            .copied()
            .reduce(|best, x| {
                if off_middle(x) < off_middle(best) {
                    x
                } else {
                    best
                }
            })
            .ok_or(RejectReason::NoCrossing)?;
        let (p, t) = self.placement.point_at(x, profile_denom(n));
        self.cands.push(Candidate {
            x,
            edge: MeasureEdge {
                p,
                t,
                amplitude: contrast as f32,
                polarity,
            },
        });
        self.levels.push(LevelEdge::new(x, before, after, level, 1));
        Ok(())
    }

    /// Obliquity gate on `cands`, then `select` into `chosen`.
    fn gate_and_select<P: Pixel>(&mut self, input: Input<'_, P>) -> Result<(), RejectReason> {
        // The image gradient at the edge must point along the scan axis, give or take.
        if self.cfg.max_obliquity_deg < 180.0 {
            let cos_max = self.cfg.max_obliquity_deg.to_radians().cos();
            let denom = profile_denom(self.profile.len());
            let placement = self.placement;
            self.cands.retain(|c| {
                let dir = placement.scan_dir(c.x, denom);
                match local_gradient(input, c.edge.p) {
                    Some(g) => g.dot(&dir).abs() >= cos_max,
                    None => false,
                }
            });
            if self.cands.is_empty() {
                return Err(RejectReason::TooOblique);
            }
        }
        select_edges(&self.cands, self.cfg.select, &mut self.chosen)
    }

    /// Move each chosen edge to its local half-contrast crossing.
    fn refine_half_contrast(
        &mut self,
        spacing: f64,
        hc: &HalfContrastConfig,
    ) -> Result<(), RejectReason> {
        let det_cfg = self.detector_config(spacing, SubpixRefine::Parabolic3);
        let denom = profile_denom(self.profile.len());
        let placement = self.placement;
        let continuous = self.continuous();
        let smooth = smoothed(&mut self.det, &self.profile, &det_cfg, continuous);
        for c in &mut self.chosen {
            let level = match self.levels_finder.half_contrast(smooth, c.x, hc) {
                Ok(LevelOutcome::Found(level)) => level,
                Ok(LevelOutcome::LowContrast { .. }) => return Err(RejectReason::LowContrast),
                Ok(LevelOutcome::NoCrossing) => return Err(RejectReason::NoCrossing),
                Ok(_) => unreachable!("unhandled LevelOutcome variant"),
                Err(_) => unreachable!("checked when the config was set"),
            };
            let (p, t) = placement.point_at(level.x, denom);
            c.x = level.x;
            c.edge.p = p;
            c.edge.t = t;
            c.edge.amplitude = (f64::from(level.after) - f64::from(level.before)).abs() as f32;
            self.levels.push(level);
        }
        if self.chosen.windows(2).any(|w| w[0].x >= w[1].x) {
            return Err(RejectReason::IncompleteSequence);
        }
        Ok(())
    }
}

/// Whether the settings and the placement describe a scan of bounded size: see
/// [`Caliper::set_config`].
fn check(placement: &Placement, cfg: &MeasureConfig) -> Result<(), Error> {
    const MAX_SAMPLES: usize = 1 << 22;
    const MAX_RADIUS: f64 = 65_536.0;
    let ensure = |ok: bool, what| ok.then_some(()).ok_or(Error::InvalidConfig(what));
    let p = &cfg.profile;
    ensure(
        placement.is_valid(),
        "a caliper's placement must be finite, with a length and a radius above 0 and a \
         half-width not below 0",
    )?;
    let level = match cfg.locate {
        Locate::GradientPeak { .. } => 0.0,
        Locate::MidpointCrossing { min_contrast, .. } => min_contrast,
        Locate::HalfContrast {
            flank_near_px,
            flank_far_px,
            tol_px,
            max_iter,
            min_contrast,
        } => {
            HalfContrastConfig {
                flank_near: flank_near_px,
                flank_far: flank_far_px,
                tol: tol_px,
                max_iter,
                min_contrast,
            }
            .validate()?;
            0.0
        }
    };
    let gates = [cfg.threshold, cfg.max_obliquity_deg, level];
    ensure(
        !gates.iter().any(|v| v.is_nan()),
        "a caliper's threshold, max_obliquity_deg and locate settings must not be NaN",
    )?;
    ensure(
        p.step.is_finite() && p.step > 0.0,
        "a caliper's step must be finite and positive",
    )?;
    let radius_px = match p.derivative {
        Derivative::SmoothThenCentral { radius_px } => radius_px,
        _ => 3.0 * p.sigma,
    };
    ensure(
        [p.sigma, radius_px]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
        "a caliper's sigma and smoothing radius must be finite and not negative",
    )?;
    let n = placement.profile_len(p.step);
    ensure(
        n.max(placement.across_count()) <= MAX_SAMPLES,
        "a caliper takes at most 2^22 samples along and across its scan",
    )?;
    // Too short a scan has no spacing to speak of, and `measure` its own reason.
    ensure(
        n < 3 || f64::from(radius_px) / placement.spacing(p.step, n) <= MAX_RADIUS,
        "a caliper's smoothing kernel reaches at most 65536 samples to a side",
    )
}

/// The check of [`Caliper::set_config`], for a tracker that will place many strips like
/// `strip`.
pub(super) fn check_strip(strip: PlacedStrip, cfg: &MeasureConfig) -> Result<(), Error> {
    check(&Placement::Strip(strip), cfg)
}

/// `(n − 1)` as the divisor that maps a profile index to its fraction of the scan, at
/// least 1.
fn profile_denom(n: usize) -> f32 {
    (n.saturating_sub(1)).max(1) as f32
}

/// A distance in pixels as profile samples, divided in `f64` so that equal extents give
/// equal kernels.
fn in_samples(px: f32, spacing: f64) -> f32 {
    (f64::from(px) / spacing) as f32
}

/// The profile the level methods read: the detector's smoothing of it, or the profile
/// itself when [`Derivative::Continuous`] sampled it smoothed.
fn smoothed<'a>(
    det: &'a mut Edge1DDetector,
    profile: &'a [f32],
    cfg: &Edge1DConfig,
    continuous: bool,
) -> &'a [f32] {
    if continuous {
        profile
    } else {
        det.smooth_validated(profile, cfg)
    }
}

/// The detector's derivative operator for a profile sampled every `spacing` pixels.
/// [`Derivative::Continuous`] does not use the detector.
fn derivative_in_samples(d: Derivative, spacing: f64) -> Derivative1D {
    match d {
        Derivative::DerivativeOfGaussian | Derivative::Continuous => {
            Derivative1D::DerivativeOfGaussian
        }
        Derivative::SmoothThenCentral { radius_px } => Derivative1D::SmoothThenCentral {
            radius: NonZeroUsize::new((f64::from(radius_px) / spacing).round().max(1.0) as usize)
                .unwrap_or(NonZeroUsize::MIN),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::Caliper;
    use crate::measure::{
        Derivative, EdgeSelect, Locate, MeasureArc, MeasureConfig, MeasureRadial, MeasureRect,
        MeasureStrip, PolaritySelect, ProfileConfig, RejectReason,
    };
    use vm_primitives::{EdgePolarity, Error, Image, Point2f};

    /// Image with a vertical step: `< edge_x` dark, `>= edge_x` bright.
    fn step_image(w: usize, h: usize, edge_x: usize) -> Image<u8> {
        let data: Vec<u8> = (0..w * h)
            .map(|i| if (i % w) >= edge_x { 200u8 } else { 20 })
            .collect();
        Image::from_vec(w, h, data).expect("valid image")
    }

    /// A bright bar between `x0` and `x1` on a dark background.
    fn bar_image(w: usize, h: usize, x0: usize, x1: usize) -> Image<u8> {
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let x = i % w;
                if x >= x0 && x < x1 { 200u8 } else { 20 }
            })
            .collect();
        Image::from_vec(w, h, data).expect("valid image")
    }

    fn rect(cx: f32, cy: f32, angle: f32, half_len: f32, half_width: f32) -> MeasureRect {
        MeasureRect {
            center: Point2f::new(cx, cy),
            angle,
            half_len,
            half_width,
        }
    }

    #[test]
    fn finds_a_step_at_the_right_subpixel_position() {
        let img = step_image(96, 96, 40);
        let mut cal = Caliper::rect(rect(48.0, 48.0, 0.0, 24.0, 10.0), MeasureConfig::default())
            .expect("a valid caliper");
        let edges = cal.measure(img.as_view()).expect("an edge");

        assert_eq!(edges.len(), 1, "one step, one edge: {edges:?}");
        // Under the pixel-centre convention the transition between the last
        // dark pixel (39) and the first bright one (40) sits at 39.5.
        assert!(
            (edges[0].p.x - 39.5).abs() < 0.05,
            "edge at {}, expected 39.5",
            edges[0].p.x
        );
        assert!((edges[0].p.y - 48.0).abs() < 1e-4, "must stay on the axis");
        assert_eq!(edges[0].polarity, EdgePolarity::Rising);
    }

    /// The whole point of a caliper: the answer must not depend on how the
    /// measurement is oriented.
    #[test]
    fn a_rotated_caliper_finds_the_same_edge() {
        let img = step_image(128, 128, 60);
        // Scan the vertical step at increasing obliquity. The scan crosses the
        // edge at x = 59.5 whatever the angle, so the found point must land
        // there; `t` grows as 1/cos(angle) because the path is longer.
        for deg in [0.0f32, 10.0, 20.0, 30.0] {
            let a = deg.to_radians();
            let mut cal = Caliper::rect(rect(64.0, 64.0, a, 30.0, 6.0), MeasureConfig::default())
                .expect("a valid caliper");
            let edges = cal.measure(img.as_view()).expect("an edge");
            assert_eq!(edges.len(), 1, "deg={deg}: {edges:?}");
            assert!(
                (edges[0].p.x - 59.5).abs() < 0.1,
                "deg={deg}: x = {}, expected 59.5",
                edges[0].p.x
            );
        }
    }

    /// Averaging across the caliper must not move the edge, only steady it.
    #[test]
    fn cross_averaging_does_not_shift_the_edge() {
        let img = step_image(96, 96, 40);
        let mut positions = Vec::new();
        for hw in [0.0f32, 1.0, 5.0, 15.0] {
            let mut cal = Caliper::rect(rect(48.0, 48.0, 0.0, 24.0, hw), MeasureConfig::default())
                .expect("a valid caliper");
            let edges = cal.measure(img.as_view()).expect("an edge");
            assert_eq!(edges.len(), 1, "half_width={hw}");
            positions.push(edges[0].p.x);
        }
        for (i, &x) in positions.iter().enumerate() {
            assert!(
                (x - 39.5).abs() < 0.02,
                "half_width index {i}: x = {x}, expected 39.5"
            );
        }
    }

    #[test]
    fn polarity_selects_the_transition_direction() {
        let img = bar_image(96, 96, 30, 60);
        let base = MeasureRect {
            center: Point2f::new(48.0, 48.0),
            angle: 0.0,
            half_len: 40.0,
            half_width: 8.0,
        };

        let mut any = Caliper::rect(base, MeasureConfig::default()).expect("a valid caliper");
        assert_eq!(
            any.measure(img.as_view()).expect("edges").len(),
            2,
            "both bar edges"
        );

        let mut rising = Caliper::rect(
            base,
            MeasureConfig {
                polarity: PolaritySelect::Rising,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        let r = rising.measure(img.as_view()).expect("a rising edge");
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].polarity, EdgePolarity::Rising);
        assert!((r[0].p.x - 29.5).abs() < 0.1, "x = {}", r[0].p.x);

        let mut falling = Caliper::rect(
            base,
            MeasureConfig {
                polarity: PolaritySelect::Falling,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        let f = falling.measure(img.as_view()).expect("a falling edge");
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].polarity, EdgePolarity::Falling);
        assert!((f[0].p.x - 59.5).abs() < 0.1, "x = {}", f[0].p.x);
    }

    #[test]
    fn select_narrows_to_one_edge() {
        let img = bar_image(96, 96, 30, 60);
        let base = rect(48.0, 48.0, 0.0, 40.0, 8.0);

        let mut first = Caliper::rect(
            base,
            MeasureConfig {
                select: EdgeSelect::First,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        let e = first.measure(img.as_view()).expect("an edge");
        assert_eq!(e.len(), 1);
        assert!((e[0].p.x - 29.5).abs() < 0.1);

        let mut last = Caliper::rect(
            base,
            MeasureConfig {
                select: EdgeSelect::Last,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        let e = last.measure(img.as_view()).expect("an edge");
        assert_eq!(e.len(), 1);
        assert!((e[0].p.x - 59.5).abs() < 0.1);
    }

    #[test]
    fn pairs_respect_strict_bounds_after_a_valid_measurement() {
        let img = bar_image(128, 96, 40, 70);
        let mut cfg = MeasureConfig::default();
        cfg.profile.off_image = super::OffImage::Reject;
        let inside = rect(64., 48., 0., 50., 10.);
        let mut cal = Caliper::rect(inside, cfg).expect("a valid caliper");
        assert_eq!(cal.measure_pairs(&img).map(<[_]>::len), Ok(1));
        cal.set_rect(rect(64., 4., 0., 50., 10.)).expect("valid");
        assert_eq!(cal.measure_pairs(&img), Err(RejectReason::OffImage));
        assert_eq!(cal.measure(&img), Err(RejectReason::OffImage));
        cal.set_rect(inside).expect("valid");
        assert_eq!(cal.measure_pairs(&img).map(<[_]>::len), Ok(1));
    }

    /// The bar-width measurement a caliper exists to make.
    #[test]
    fn pairs_measure_bar_width() {
        let img = bar_image(128, 96, 40, 70);
        let mut cal = Caliper::rect(rect(64.0, 48.0, 0.0, 50.0, 10.0), MeasureConfig::default())
            .expect("a valid caliper");
        let pairs = cal.measure_pairs(img.as_view()).expect("two edges");

        assert_eq!(pairs.len(), 1, "one bar: {pairs:?}");
        // Edges at 39.5 and 69.5 -> width 30.0 exactly.
        assert!(
            (pairs[0].width - 30.0).abs() < 0.05,
            "width {}",
            pairs[0].width
        );
        assert!(
            (pairs[0].center.x - 54.5).abs() < 0.05,
            "centre {:?}",
            pairs[0].center
        );
        assert_eq!(pairs[0].first.polarity, EdgePolarity::Rising);
        assert_eq!(pairs[0].second.polarity, EdgePolarity::Falling);
    }

    #[test]
    fn every_pixel_type_measures_the_same_edge() {
        let u8_img = step_image(96, 96, 40);
        let u16_img = Image::from_vec(
            96,
            96,
            u8_img.data().iter().map(|&v| u16::from(v)).collect(),
        )
        .expect("valid");
        let f32_img = Image::from_vec(
            96,
            96,
            u8_img.data().iter().map(|&v| f32::from(v)).collect(),
        )
        .expect("valid");

        let geom = rect(48.0, 48.0, 0.0, 24.0, 6.0);
        let cfg = MeasureConfig::default();

        let x8 = Caliper::rect(geom, cfg)
            .expect("a valid caliper")
            .measure(u8_img.as_view())
            .expect("an edge")[0]
            .p
            .x;
        let x16 = Caliper::rect(geom, cfg)
            .expect("a valid caliper")
            .measure(u16_img.as_view())
            .expect("an edge")[0]
            .p
            .x;
        let x32 = Caliper::rect(geom, cfg)
            .expect("a valid caliper")
            .measure(f32_img.as_view())
            .expect("an edge")[0]
            .p
            .x;
        assert_eq!(x8, x16);
        assert_eq!(x8, x32);
    }

    /// An arc caliper crossing a radial spoke.
    #[test]
    fn arc_caliper_finds_a_radial_feature() {
        // A dark wedge from 0 to 30 degrees on a bright disc.
        let (w, h) = (128usize, 128usize);
        let c = Point2f::new(64.0, 64.0);
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let (dx, dy) = (x - c.x, y - c.y);
                let phi = dy.atan2(dx);
                if (0.0..30.0f32.to_radians()).contains(&phi) {
                    20u8
                } else {
                    200
                }
            })
            .collect();
        let img = Image::from_vec(w, h, data).expect("valid image");

        let mut cal = Caliper::arc(
            MeasureArc {
                center: c,
                radius: 40.0,
                angle_start: -20.0f32.to_radians(),
                angle_extent: 70.0f32.to_radians(),
                half_width: 4.0,
            },
            MeasureConfig::default(),
        )
        .expect("a valid caliper");
        let edges = cal.measure(img.as_view()).expect("an edge");

        // Two boundaries: entering the wedge at 0 degrees, leaving at 30.
        assert_eq!(edges.len(), 2, "{edges:?}");
        let angles: Vec<f32> = edges
            .iter()
            .map(|e| (e.p.y - c.y).atan2(e.p.x - c.x).to_degrees())
            .collect();
        assert!((angles[0] - 0.0).abs() < 1.5, "angles = {angles:?}");
        assert!((angles[1] - 30.0).abs() < 1.5, "angles = {angles:?}");
    }

    /// Anti-aliased disc: the true edge sits at exactly `r` in every direction.
    fn disc(w: usize, h: usize, c: Point2f, r: f32) -> Image<u8> {
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let p = Point2f::new((i % w) as f32, (i / w) as f32);
                let cover = (r + 0.5 - (p - c).norm()).clamp(0.0, 1.0);
                (20.0 + 180.0 * cover).round() as u8
            })
            .collect();
        Image::from_vec(w, h, data).expect("valid image")
    }

    /// The reason [`MeasureRadial`] exists.
    ///
    /// A rect caliper averages along a straight chord. On a circle of radius 40
    /// a sample 5 px to the side sits at radius 40.31 — outside the edge — so
    /// the averaged profile is contaminated and the measured radius comes out
    /// low. Averaging along the arc keeps every sample at the same radius.
    #[test]
    fn averaging_along_a_chord_biases_a_curved_edge_inward() {
        let c = Point2f::new(80.0, 80.0);
        let img = disc(160, 160, c, 40.0);
        let cfg = MeasureConfig::default();

        for hw in [2.0f32, 5.0, 10.0] {
            let mut chord = Caliper::rect(
                MeasureRect {
                    center: Point2f::new(c.x + 40.0, c.y),
                    angle: 0.0,
                    half_len: 8.0,
                    half_width: hw,
                },
                cfg,
            )
            .expect("a valid caliper");
            let r_chord = chord.measure(img.as_view()).expect("an edge")[0].p.x - c.x;

            let mut arc = Caliper::radial(
                MeasureRadial {
                    center: c,
                    radius: 40.0,
                    angle: 0.0,
                    half_len: 8.0,
                    half_width: hw,
                },
                cfg,
            )
            .expect("a valid caliper");
            let r_arc = arc.measure(img.as_view()).expect("an edge")[0].p.x - c.x;

            // The chord fit reads low, and worse as the caliper widens.
            assert!(
                r_chord < 40.0 - 0.01,
                "half_width={hw}: chord radius {r_chord} should be biased low"
            );
            // Arc-following averaging stays on the true edge regardless. This
            // is a *single* caliper; the metrology model averages 32 of them
            // and lands inside 0.01 px.
            assert!(
                (r_arc - 40.0).abs() < 0.05,
                "half_width={hw}: arc radius {r_arc}, expected 40.0"
            );
            assert!(
                (40.0 - r_chord) > (40.0 - r_arc),
                "half_width={hw}: arc ({r_arc}) should beat chord ({r_chord})"
            );
        }
    }

    /// The textbook operator and the log-parabola refinement find the same ideal step.
    #[test]
    fn every_derivative_and_refinement_finds_the_step() {
        use crate::measure::{Derivative, Locate};
        use vm_primitives::SubpixRefine;
        let img = step_image(96, 96, 40);
        for derivative in [
            Derivative::DerivativeOfGaussian,
            Derivative::SmoothThenCentral { radius_px: 3.0 },
        ] {
            for refine in [SubpixRefine::Parabolic3, SubpixRefine::Gaussian3] {
                let cfg = MeasureConfig {
                    locate: Locate::GradientPeak { refine },
                    profile: ProfileConfig {
                        derivative,
                        step: 0.5,
                        ..ProfileConfig::default()
                    },
                    ..MeasureConfig::default()
                };
                let mut cal =
                    Caliper::rect(rect(48.0, 48.0, 0.0, 24.0, 4.0), cfg).expect("a valid caliper");
                let e = cal.measure(img.as_view()).expect("an edge");
                assert_eq!(e.len(), 1, "{derivative:?} {refine:?}");
                assert!(
                    (e[0].p.x - 39.5).abs() < 0.02,
                    "{derivative:?} {refine:?}: x = {}",
                    e[0].p.x
                );
            }
        }
    }

    /// Oversampling the profile must not move the answer.
    ///
    /// Only down to `step = 1.0`: coarser steps genuinely cost resolution,
    /// because subpixel refinement interpolates between samples that are now
    /// further apart. `step = 2.0` quantises the answer to about ±0.5 px, which
    /// is the trade the field documents.
    #[test]
    fn the_profile_step_does_not_move_the_edge() {
        let img = step_image(96, 96, 40);
        for step in [0.25f32, 0.5, 1.0] {
            let mut cal = Caliper::rect(
                rect(48.0, 48.0, 0.0, 24.0, 6.0),
                MeasureConfig {
                    profile: ProfileConfig {
                        step,
                        ..ProfileConfig::default()
                    },
                    ..MeasureConfig::default()
                },
            )
            .expect("a valid caliper");
            let e = cal.measure(img.as_view()).expect("an edge");
            assert_eq!(e.len(), 1, "step={step}");
            assert!(
                (e[0].p.x - 39.5).abs() < 0.05,
                "step={step}: x = {}",
                e[0].p.x
            );
        }
    }

    /// A caliper crossing an edge at a glancing angle reports a position along
    /// its own axis, not the edge normal. The obliquity gate rejects it.
    #[test]
    fn the_obliquity_gate_rejects_a_glancing_crossing() {
        let img = step_image(160, 160, 80);
        // 75 degrees off the edge normal: the crossing is nearly along the edge.
        let geom = rect(80.0, 80.0, 75.0f32.to_radians(), 60.0, 2.0);

        let mut ungated = Caliper::rect(geom, MeasureConfig::default()).expect("a valid caliper");
        assert!(
            ungated.measure(img.as_view()).is_ok(),
            "ungated, the glancing crossing is still reported"
        );

        let mut gated = Caliper::rect(
            geom,
            MeasureConfig {
                max_obliquity_deg: 30.0,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        assert_eq!(gated.measure(img.as_view()), Err(RejectReason::TooOblique));

        // Straight on, the same gate passes.
        let mut straight = Caliper::rect(
            rect(80.0, 80.0, 0.0, 20.0, 2.0),
            MeasureConfig {
                max_obliquity_deg: 30.0,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        assert!(straight.measure(img.as_view()).is_ok());
    }

    /// Every rejection path must name itself.
    #[test]
    fn rejections_say_which_gate_fired() {
        let flat = Image::from_vec(64, 64, vec![128u8; 64 * 64]).expect("valid");
        let img = step_image(96, 96, 40);

        // Nothing to find.
        let mut none = Caliper::rect(rect(32.0, 32.0, 0.0, 20.0, 4.0), MeasureConfig::default())
            .expect("a valid caliper");
        assert_eq!(none.measure(flat.as_view()), Err(RejectReason::NoEdge));

        // A rising-only caliper pointed the wrong way down a rising edge.
        let mut wrong = Caliper::rect(
            rect(48.0, 48.0, core::f32::consts::PI, 24.0, 4.0),
            MeasureConfig {
                polarity: PolaritySelect::Rising,
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        assert_eq!(
            wrong.measure(img.as_view()),
            Err(RejectReason::WrongPolarity)
        );

        // Too short to convolve.
        let mut tiny = Caliper::rect(rect(48.0, 48.0, 0.0, 0.4, 1.0), MeasureConfig::default())
            .expect("a valid caliper");
        assert_eq!(
            tiny.measure(img.as_view()),
            Err(RejectReason::ProfileTooShort)
        );
    }

    fn half_contrast(near: f32, far: f32, tol_px: f32, min_contrast: f32) -> Locate {
        Locate::HalfContrast {
            flank_near_px: near,
            flank_far_px: far,
            tol_px,
            max_iter: core::num::NonZeroUsize::new(5).expect("nonzero"),
            min_contrast,
        }
    }

    /// A caliper that cannot run on any image is never made, and a setter that refuses leaves
    /// the caliper as it was.
    #[test]
    fn a_caliper_that_cannot_run_is_refused_when_it_is_set() {
        let img = bar_image(128, 96, 40, 70);
        let good = rect(64.0, 48.0, 0.0, 50.0, 10.0);
        let cfg = MeasureConfig::default();
        let mut cal = Caliper::rect(good, cfg).expect("a valid caliper");
        let want = cal.measure(&img).expect("two edges").to_vec();

        let nan = f32::NAN;
        let with = |change: fn(&mut MeasureConfig)| {
            let mut cfg = MeasureConfig::default();
            change(&mut cfg);
            cfg
        };
        let configs = [
            with(|c| c.threshold = f32::NAN),
            with(|c| c.max_obliquity_deg = f32::NAN),
            with(|c| c.profile.step = 0.0),
            with(|c| c.profile.step = f32::NAN),
            with(|c| c.profile.sigma = -1.0),
            with(|c| c.profile.sigma = f32::INFINITY),
            with(|c| c.profile.sigma = 1e6),
            with(|c| {
                c.profile.derivative = Derivative::SmoothThenCentral { radius_px: -1.0 };
            }),
            with(|c| {
                c.locate = Locate::MidpointCrossing {
                    min_contrast: f32::NAN,
                    endpoint_samples: core::num::NonZeroUsize::MIN,
                };
            }),
            with(|c| c.locate = half_contrast(-1.0, 8.0, 0.01, 0.0)),
            with(|c| c.locate = half_contrast(8.0, 3.0, 0.01, 0.0)),
            with(|c| c.locate = half_contrast(3.0, 8.0, -0.01, 0.0)),
            with(|c| c.locate = half_contrast(3.0, 8.0, 0.01, f32::NAN)),
        ];
        for bad in configs {
            assert!(matches!(
                Caliper::rect(good, bad),
                Err(Error::InvalidConfig(_))
            ));
            assert!(matches!(cal.set_config(bad), Err(Error::InvalidConfig(_))));
        }

        let arc = |radius, angle_extent, half_width| MeasureArc {
            center: Point2f::new(64.0, 48.0),
            radius,
            angle_start: 0.0,
            angle_extent,
            half_width,
        };
        let radial = |radius, half_len| MeasureRadial {
            center: Point2f::new(64.0, 48.0),
            radius,
            angle: 0.0,
            half_len,
            half_width: 2.0,
        };
        let strip = |x| MeasureStrip {
            start: Point2f::new(10.0, 40.0),
            end: Point2f::new(x, 40.0),
            half_width: 2.0,
            samples: None,
            across: None,
        };
        for bad in [
            rect(nan, 48.0, 0.0, 50.0, 10.0),
            rect(64.0, 48.0, 0.0, f32::INFINITY, 10.0),
            rect(64.0, 48.0, 0.0, 50.0, -1.0),
            rect(64.0, 48.0, 0.0, 3e6, 10.0),
            rect(64.0, 48.0, 0.0, 0.0, 10.0),
            rect(64.0, 48.0, 0.0, -30.0, 10.0),
        ] {
            assert!(Caliper::rect(bad, cfg).is_err() && cal.set_rect(bad).is_err());
        }
        for bad in [
            arc(nan, 1.0, 2.0),
            arc(20.0, 1.0, -1.0),
            arc(0.0, 1.0, 2.0),
            arc(-20.0, 1.0, 2.0),
            arc(20.0, 0.0, 2.0),
        ] {
            assert!(Caliper::arc(bad, cfg).is_err() && cal.set_arc(bad).is_err());
        }
        for bad in [
            radial(nan, 5.0),
            radial(20.0, nan),
            radial(20.0, 0.0),
            radial(20.0, -5.0),
            radial(0.0, 5.0),
            radial(-20.0, 5.0),
        ] {
            assert!(Caliper::radial(bad, cfg).is_err() && cal.set_radial(bad).is_err());
        }
        for bad in [strip(nan), strip(1e30), strip(10.0)] {
            assert!(Caliper::strip(bad, cfg).is_err() && cal.set_strip(bad).is_err());
        }

        assert_eq!(cal.config(), &cfg);
        assert_eq!(cal.measure(&img), Ok(&want[..]));
        // Without a width it is one line, and the arc scans either way.
        cal.set_rect(rect(64.0, 48.0, 0.0, 50.0, 0.0))
            .expect("a valid placement");
        assert_eq!(cal.measure(&img).map(<[_]>::len), Ok(2));
        cal.set_arc(arc(20.0, -1.0, 0.0))
            .expect("a valid placement");
    }

    #[test]
    fn a_flat_region_produces_no_edges() {
        let img = Image::from_vec(64, 64, vec![128u8; 64 * 64]).expect("valid");
        let mut cal = Caliper::rect(rect(32.0, 32.0, 0.0, 20.0, 5.0), MeasureConfig::default())
            .expect("a valid caliper");
        let rejected = cal.measure(img.as_view()).map(<[_]>::to_vec);
        assert_eq!(rejected, Err(RejectReason::NoEdge));
        let rejected = cal.measure_pairs(img.as_view()).map(<[_]>::to_vec);
        assert_eq!(rejected, Err(RejectReason::NoEdge));

        // One edge is no pair, and no rejection either.
        let step = Image::from_fn(64, 64, |x, _| if x < 30 { 40u8 } else { 200 });
        assert_eq!(cal.measure_pairs(&step), Ok(&[][..]));
    }

    #[test]
    fn the_profile_is_available_for_diagnostics() {
        let img = step_image(96, 96, 40);
        let mut cal = Caliper::rect(rect(48.0, 48.0, 0.0, 24.0, 4.0), MeasureConfig::default())
            .expect("a valid caliper");
        let _ = cal.measure(img.as_view());
        let prof = cal.profile();
        assert_eq!(prof.len(), 49, "2*24 + 1 samples");
        assert!((prof[0] - 20.0).abs() < 1e-3, "dark end: {}", prof[0]);
        assert!((prof[48] - 200.0).abs() < 1e-3, "bright end: {}", prof[48]);
    }

    /// A caliper reaching outside the image must clamp, not panic.
    #[test]
    fn overhanging_the_image_is_safe() {
        let img = step_image(64, 64, 30);
        let mut cal = Caliper::rect(rect(2.0, 2.0, 0.0, 40.0, 20.0), MeasureConfig::default())
            .expect("a valid caliper");
        let _ = cal.measure(img.as_view());
    }

    /// An ordered sequence reads a bar as its rising edge, then its falling edge.
    #[test]
    fn strongest_in_order_reads_a_bar_in_scan_order() {
        use crate::measure::EdgeSequence;
        let img = bar_image(96, 96, 30, 60);
        let (rising, falling) = (PolaritySelect::Rising, PolaritySelect::Falling);
        let measure = |first, second, polarity| {
            let cfg = MeasureConfig {
                polarity,
                select: EdgeSelect::StrongestInOrder(EdgeSequence { first, second }),
                ..MeasureConfig::default()
            };
            Caliper::rect(rect(48.0, 48.0, 0.0, 40.0, 8.0), cfg)
                .expect("a valid caliper")
                .measure(img.as_view())
                .map(|e| e.iter().map(|e| e.p.x).collect::<Vec<_>>())
        };

        let bar = measure(rising, Some(falling), PolaritySelect::Any).expect("both edges");
        assert_eq!(bar.len(), 2);
        assert!(
            (bar[0] - 29.5).abs() < 0.1 && (bar[1] - 59.5).abs() < 0.1,
            "{bar:?}"
        );

        // Falling, then rising: nothing rises after x = 59.5.
        assert_eq!(
            measure(falling, Some(rising), PolaritySelect::Any),
            Err(RejectReason::IncompleteSequence)
        );
        // `polarity` filters first: only the falling edge is left for a rising entry.
        assert_eq!(
            measure(rising, Some(falling), PolaritySelect::Falling),
            Err(RejectReason::WrongPolarity)
        );
    }

    /// "After" is along the profile, not along `t`: an arc swept clockwise has `t`
    /// decreasing, and the sequence still follows the scan.
    #[test]
    fn strongest_in_order_follows_the_profile_on_a_clockwise_arc() {
        use crate::measure::EdgeSequence;
        let (w, h) = (128usize, 128usize);
        let c = Point2f::new(64.0, 64.0);
        // A dark wedge from 0 to 30 degrees on a bright disc.
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 - c.x, (i / w) as f32 - c.y);
                if (0.0..30.0f32.to_radians()).contains(&y.atan2(x)) {
                    20u8
                } else {
                    200
                }
            })
            .collect();
        let img = Image::from_vec(w, h, data).expect("valid image");
        let mut cal = Caliper::arc(
            MeasureArc {
                center: c,
                radius: 40.0,
                angle_start: 50.0f32.to_radians(),
                angle_extent: -70.0f32.to_radians(),
                half_width: 4.0,
            },
            MeasureConfig {
                select: EdgeSelect::StrongestInOrder(EdgeSequence {
                    first: PolaritySelect::Falling,
                    second: Some(PolaritySelect::Rising),
                }),
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        let edges = cal.measure(img.as_view()).expect("both wedge edges");
        let angles: Vec<f32> = edges
            .iter()
            .map(|e| (e.p.y - c.y).atan2(e.p.x - c.x).to_degrees())
            .collect();
        // Sweeping from 50 down to -20 degrees, the scan enters the wedge at 30
        // degrees and leaves it at 0: 20 and 50 degrees of travel.
        assert!((angles[0] - 30.0).abs() < 1.5, "{angles:?}");
        assert!((angles[1] - 0.0).abs() < 1.5, "{angles:?}");
        for (edge, travelled) in edges.iter().zip([20.0f32, 50.0]) {
            let along = travelled.to_radians() * 40.0;
            assert!((edge.t - along).abs() < 1.0, "{along} px along: {edges:?}");
        }
    }

    /// An arc measures the same whichever end it is scanned from: `t` is the distance
    /// travelled from `angle_start`, pairs come in the order of travel with a positive
    /// width, and a transition changes its polarity with the direction.
    #[test]
    fn an_arc_reads_the_same_in_both_directions() {
        let (c, radius) = (Point2f::new(100.3, 99.1), 60.0f32);
        // Two bright wedges, 20 to 35 and 50 to 70 degrees, anti-aliased along the arc.
        let bars = [(20.0f32, 35.0f32), (50.0, 70.0)];
        let data: Vec<f32> = (0..200 * 200)
            .map(|i| {
                let (x, y) = ((i % 200) as f32 - c.x, (i / 200) as f32 - c.y);
                let (phi, r) = (y.atan2(x).to_degrees(), x.hypot(y));
                let d = bars
                    .iter()
                    .map(|&(a, b)| (phi - a).min(b - phi).to_radians() * r)
                    .fold(f32::MIN, f32::max);
                40.0 + 160.0 * (d + 0.5).clamp(0.0, 1.0)
            })
            .collect();
        let img = Image::from_vec(200, 200, data).expect("valid image");
        let on_arc = |degrees: f32| degrees.to_radians() * radius;
        let flanks = Locate::HalfContrast {
            flank_near_px: 3.0,
            flank_far_px: 6.0,
            tol_px: 1e-3,
            max_iter: std::num::NonZeroUsize::new(20).expect("positive"),
            min_contrast: 10.0,
        };
        for derivative in [
            Derivative::DerivativeOfGaussian,
            Derivative::SmoothThenCentral { radius_px: 3.0 },
            Derivative::Continuous,
        ] {
            for locate in [Locate::default(), flanks] {
                let read = |start: f32, extent: f32| {
                    let mut cfg = MeasureConfig {
                        locate,
                        threshold: 1.0,
                        ..MeasureConfig::default()
                    };
                    cfg.profile.derivative = derivative;
                    let arc = MeasureArc {
                        center: c,
                        radius,
                        angle_start: start.to_radians(),
                        angle_extent: extent.to_radians(),
                        half_width: 2.0,
                    };
                    let mut cal = Caliper::arc(arc, cfg).expect("a valid caliper");
                    let edges = cal.measure(img.as_view()).expect("four edges").to_vec();
                    (
                        edges,
                        cal.measure_pairs(img.as_view()).expect("pairs").to_vec(),
                    )
                };
                let (fwd, fwd_pairs) = read(5.0, 80.0);
                let (back, back_pairs) = read(85.0, -80.0);
                let what = format!("{derivative:?} {locate:?}");
                assert_eq!((fwd.len(), back.len()), (4, 4), "{what}");
                for (k, (a, b)) in fwd.iter().zip(back.iter().rev()).enumerate() {
                    let truth = [20.0f32, 35.0, 50.0, 70.0][k];
                    assert!((a.t - on_arc(truth - 5.0)).abs() < 0.2, "{what}: {a:?}");
                    assert!(
                        (a.t + b.t - on_arc(80.0)).abs() < 2e-3,
                        "{what}: {a:?} {b:?}"
                    );
                    assert!((a.p - b.p).norm() < 2e-3, "{what}: {a:?} {b:?}");
                    assert_ne!(a.polarity, b.polarity, "{what}");
                }
                assert_eq!((fwd_pairs.len(), back_pairs.len()), (2, 2), "{what}");
                for (a, b) in fwd_pairs.iter().zip(back_pairs.iter().rev()) {
                    assert!((a.width - b.width).abs() < 2e-3, "{what}: {a:?} {b:?}");
                    for pair in [a, b] {
                        assert!(pair.width > 0.0 && pair.first.t < pair.second.t, "{what}");
                        assert_eq!(pair.first.polarity, EdgePolarity::Rising, "{what}");
                    }
                }
            }
        }
    }

    mod strip {
        use std::num::NonZeroUsize;

        use super::super::Caliper;
        use crate::measure::{
            Derivative, MeasureConfig, MeasureStrip, OffImage, ProfileConfig, RejectReason,
        };
        use vm_primitives::{EdgePolarity, Image, Point2f};

        fn nz(n: usize) -> Option<NonZeroUsize> {
            NonZeroUsize::new(n)
        }

        fn strip(
            start: (f32, f32),
            end: (f32, f32),
            half_width: f32,
            n: usize,
            a: usize,
        ) -> MeasureStrip {
            MeasureStrip {
                start: Point2f::new(start.0, start.1),
                end: Point2f::new(end.0, end.1),
                half_width,
                samples: nz(n),
                across: nz(a),
            }
        }

        /// The textbook settings: σ = 1 sample, a radius-3 Gaussian, central
        /// differences, strict bounds, a response floor of 0.01 on a [0, 1] image.
        fn textbook(spacing: f32) -> MeasureConfig {
            MeasureConfig {
                threshold: 0.01,
                profile: ProfileConfig {
                    sigma: spacing,
                    derivative: Derivative::SmoothThenCentral {
                        radius_px: 3.0 * spacing,
                    },
                    off_image: OffImage::Reject,
                    ..ProfileConfig::default()
                },
                ..MeasureConfig::default()
            }
        }

        /// A bright bar on columns 16..48 of a 9 × 64 image in [0, 1].
        fn bar() -> Image<f32> {
            let data = (0..9 * 64)
                .map(|i| {
                    if (16..48).contains(&(i % 64)) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            Image::from_vec(64, 9, data).expect("valid image")
        }

        /// On the plane `2x + 3y` every sample of a straight strip is exact, so the
        /// profile of a diagonal strip 3 wide is a straight ramp from 25 to 100.
        #[test]
        fn the_strip_profile_is_bilinear_and_averaged_across() {
            let data = (0..30 * 30)
                .map(|i| 2.0 * (i % 30) as f32 + 3.0 * (i / 30) as f32)
                .collect();
            let img: Image<f32> = Image::from_vec(30, 30, data).expect("valid image");
            let mut cal =
                Caliper::strip(strip((5.0, 5.0), (20.0, 20.0), 1.0, 16, 3), textbook(1.0))
                    .expect("a valid caliper");
            let _ = cal.measure(img.as_view());
            let prof = cal.profile();
            assert_eq!(prof.len(), 16);
            for (i, &v) in prof.iter().enumerate() {
                let want = 25.0 + 5.0 * i as f32;
                assert!(
                    (v - want).abs() < 1e-4,
                    "profile[{i}] = {v}, expected {want}"
                );
            }
        }

        /// Positions are distances from `start` in image pixels, whatever the
        /// direction or the number of samples.
        #[test]
        fn edges_are_distances_from_the_start() {
            let img = bar();
            for (start, end, n) in [
                ((0.0, 4.0), (63.0, 4.0), 64),
                ((63.0, 4.0), (0.0, 4.0), 64),
                ((0.0, 4.0), (63.0, 4.0), 127),
            ] {
                let spacing = 63.0 / (n - 1) as f32;
                let mut cal = Caliper::strip(strip(start, end, 0.0, n, 1), textbook(spacing))
                    .expect("a valid caliper");
                let edges = cal.measure(img.as_view()).expect("two edges");
                let ts: Vec<f32> = edges.iter().map(|e| e.t).collect();
                assert_eq!(edges.len(), 2, "{start:?} -> {end:?}, n={n}: {ts:?}");
                assert!((ts[0] - 15.5).abs() < 1e-4, "{start:?}, n={n}: {ts:?}");
                assert!((ts[1] - 47.5).abs() < 1e-4, "{start:?}, n={n}: {ts:?}");
                assert_eq!(edges[0].polarity, EdgePolarity::Rising);
                assert_eq!(edges[1].polarity, EdgePolarity::Falling);
            }
        }

        /// A strip ending exactly on the last pixel centre is inside; one row lower
        /// than the image is not, and `Reject` says so before looking for edges.
        #[test]
        fn strict_bounds_accept_the_last_pixel_centre_and_reject_beyond() {
            let img = bar();
            let mut inside =
                Caliper::strip(strip((0.0, 8.0), (63.0, 8.0), 0.0, 64, 1), textbook(1.0))
                    .expect("a valid caliper");
            assert!(inside.measure(img.as_view()).is_ok());

            let short: Image<f32> = Image::from_vec(64, 3, vec![0.0; 64 * 3]).expect("valid");
            let mut out = Caliper::strip(strip((0.0, 4.0), (63.0, 4.0), 0.0, 64, 1), textbook(1.0))
                .expect("a valid caliper");
            assert_eq!(out.measure(short.as_view()), Err(RejectReason::OffImage));

            // A wide strip whose outer line leaves the image is rejected too.
            let mut wide =
                Caliper::strip(strip((0.0, 7.0), (63.0, 7.0), 2.0, 64, 5), textbook(1.0))
                    .expect("a valid caliper");
            assert_eq!(wide.measure(img.as_view()), Err(RejectReason::OffImage));
        }

        /// Without explicit counts a strip samples like a rect: one sample per step
        /// along, about one line per pixel across.
        #[test]
        fn unset_counts_follow_the_step() {
            let img = bar();
            let mut cal = Caliper::strip(
                MeasureStrip {
                    samples: None,
                    across: None,
                    ..strip((0.0, 4.0), (63.0, 4.0), 1.5, 2, 2)
                },
                MeasureConfig::default(),
            )
            .expect("a valid caliper");
            let _ = cal.measure(img.as_view());
            assert_eq!(cal.profile().len(), 64, "floor(63 / 1) + 1");
        }

        #[test]
        fn a_strip_without_a_length_is_refused() {
            let nowhere = strip((5.0, 4.0), (5.0, 4.0), 0.0, 16, 1);
            assert!(matches!(
                Caliper::strip(nowhere, textbook(1.0)),
                Err(vm_primitives::Error::InvalidConfig(_))
            ));
        }
    }

    /// The level methods: `Locate::MidpointCrossing` and `Locate::HalfContrast`.
    mod levels {
        use std::num::NonZeroUsize;

        use super::super::Caliper;
        use crate::measure::{
            Derivative, EdgeSelect, EdgeSequence, Locate, MeasureConfig, MeasureStrip, OffImage,
            PolaritySelect, ProfileConfig, RejectReason,
        };
        use vm_primitives::{EdgePolarity, Image, Point2f};

        fn nz(n: usize) -> NonZeroUsize {
            NonZeroUsize::new(n).expect("nonzero")
        }

        /// A 3-row f32 image whose every row is `row`.
        fn rows(row: &[f32]) -> Image<f32> {
            let data = (0..3).flat_map(|_| row.iter().copied()).collect();
            Image::from_vec(row.len(), 3, data).expect("valid image")
        }

        /// A one-line strip along row 1 sampling every column once.
        fn along(w: usize) -> MeasureStrip {
            MeasureStrip {
                start: Point2f::new(0.0, 1.0),
                end: Point2f::new((w - 1) as f32, 1.0),
                half_width: 0.0,
                samples: NonZeroUsize::new(w),
                across: NonZeroUsize::new(1),
            }
        }

        fn midpoint(min_contrast: f32) -> Locate {
            Locate::MidpointCrossing {
                endpoint_samples: nz(3),
                min_contrast,
            }
        }

        fn half_contrast(min_contrast: f32) -> Locate {
            Locate::HalfContrast {
                flank_near_px: 3.0,
                flank_far_px: 8.0,
                tol_px: 0.01,
                max_iter: nz(5),
                min_contrast,
            }
        }

        /// CaliperBench's textbook settings (σ of one sample, a radius-3 Gaussian, strict
        /// bounds) with the given locate method.
        fn textbook(locate: Locate) -> MeasureConfig {
            MeasureConfig {
                threshold: 0.01,
                locate,
                profile: ProfileConfig {
                    derivative: Derivative::SmoothThenCentral { radius_px: 3.0 },
                    off_image: OffImage::Reject,
                    ..ProfileConfig::default()
                },
                ..MeasureConfig::default()
            }
        }

        /// A smoothing σ so small that the Gaussian is `[0, 1, 0]` in `f32`: the level
        /// methods then read the profile exactly as sampled.
        fn unsmoothed(locate: Locate) -> MeasureConfig {
            MeasureConfig {
                locate,
                profile: ProfileConfig {
                    sigma: 1e-3,
                    off_image: OffImage::Reject,
                    ..ProfileConfig::default()
                },
                ..MeasureConfig::default()
            }
        }

        fn measure(
            row: &[f32],
            cfg: MeasureConfig,
        ) -> Result<Vec<(f32, EdgePolarity)>, RejectReason> {
            Caliper::strip(along(row.len()), cfg)
                .expect("a valid caliper")
                .measure(rows(row).as_view())
                .map(|e| e.iter().map(|e| (e.t, e.polarity)).collect())
        }

        /// A unit step at column 16 (CaliperBench's `test_textbook_method_comparison`):
        /// the smoothed step is antisymmetric about 15.5, so the mid level crosses there.
        #[test]
        fn midpoint_finds_the_middle_of_a_step() {
            let step: Vec<f32> = (0..64).map(|x| if x >= 16 { 1.0 } else { 0.0 }).collect();
            let mut cal =
                Caliper::strip(along(64), textbook(midpoint(0.05))).expect("a valid caliper");
            let edges = cal
                .measure(rows(&step).as_view())
                .expect("one edge")
                .to_vec();
            assert_eq!(edges.len(), 1);
            assert!((edges[0].t - 15.5).abs() < 1e-5, "t = {}", edges[0].t);
            assert_eq!(edges[0].polarity, EdgePolarity::Rising);
            assert!((edges[0].amplitude - 1.0).abs() < 1e-6);
            let levels = cal.levels();
            assert_eq!(levels.len(), 1);
            // The normalised kernel sums to 1 within an `f32` ulp.
            let (l, eps) = (levels[0], 1e-6);
            assert!(l.before.abs() < eps && (l.after - 1.0).abs() < eps, "{l:?}");
            assert!((l.level - 0.5).abs() < eps, "{l:?}");
            assert_eq!(l.x, edges[0].t, "one sample per pixel from x = 0");

            // Two entries in the sequence: the midpoint gives one edge, so the second is
            // missing.
            let pair = MeasureConfig {
                select: EdgeSelect::StrongestInOrder(EdgeSequence {
                    first: PolaritySelect::Rising,
                    second: Some(PolaritySelect::Falling),
                }),
                ..textbook(midpoint(0.05))
            };
            assert_eq!(measure(&step, pair), Err(RejectReason::IncompleteSequence));
        }

        /// By hand: the end levels are the medians of (0, 0.3, 0.1) and (1, 0.7, 0.9),
        /// so the level is 0.5, crossed rising only between 0.2 and 0.6, at
        /// `4 + 0.3 / 0.4 = 4.75`.
        #[test]
        fn midpoint_on_a_hand_computed_profile() {
            let row = [0.0, 0.3, 0.1, 0.1, 0.2, 0.6, 0.9, 1.0, 0.8, 1.0, 0.7, 0.9];
            let mut cal = Caliper::strip(along(row.len()), unsmoothed(midpoint(0.05)))
                .expect("a valid caliper");
            let edges = cal
                .measure(rows(&row).as_view())
                .expect("one edge")
                .to_vec();
            assert_eq!(cal.profile(), &row[..], "the profile is the row itself");
            assert!((edges[0].t - 4.75).abs() < 1e-6, "t = {}", edges[0].t);
            assert!((edges[0].amplitude - 0.8).abs() < 1e-6);
            let l = cal.levels()[0];
            assert_eq!((l.before, l.after), (0.1, 0.9));
            assert!((l.level - 0.5).abs() < 1e-7);
        }

        /// Two rising crossings 11 samples either side of the middle (31.5): the earlier
        /// one wins the tie. Each crosses `0.5` halfway between 0.25 and 0.75.
        #[test]
        fn midpoint_ties_go_to_the_earlier_crossing() {
            let mut row = vec![0.0f32; 64];
            row[20] = 0.25;
            row[21] = 0.75;
            row[22..=30].fill(1.0);
            row[42] = 0.25;
            row[43] = 0.75;
            row[44..].fill(1.0);
            let edges = measure(&row, unsmoothed(midpoint(0.05))).expect("one edge");
            assert_eq!(edges, vec![(20.5, EdgePolarity::Rising)]);
        }

        /// CaliperBench's order: contrast, then polarity, then the crossing.
        #[test]
        fn midpoint_checks_contrast_then_polarity_then_crossing() {
            let falling: Vec<f32> = (0..32).map(|x| if x < 16 { 0.8 } else { 0.2 }).collect();
            let rising_only = |locate| MeasureConfig {
                polarity: PolaritySelect::Rising,
                ..unsmoothed(locate)
            };
            // Too little contrast for 0.7: that is reported before the wrong polarity.
            assert_eq!(
                measure(&falling, rising_only(midpoint(0.7))),
                Err(RejectReason::LowContrast)
            );
            assert_eq!(
                measure(&falling, rising_only(midpoint(0.05))),
                Err(RejectReason::WrongPolarity)
            );
            // The first entry of a sequence filters the polarity too.
            let sequence = MeasureConfig {
                select: EdgeSelect::StrongestInOrder(EdgeSequence {
                    first: PolaritySelect::Rising,
                    second: None,
                }),
                ..unsmoothed(midpoint(0.05))
            };
            assert_eq!(
                measure(&falling, sequence),
                Err(RejectReason::WrongPolarity)
            );
            assert_eq!(
                measure(&falling, unsmoothed(midpoint(0.05))),
                Ok(vec![(15.5, EdgePolarity::Falling)])
            );
            // Equal end levels pass a zero contrast floor; a flat profile is never crossed.
            assert_eq!(
                measure(&[0.5; 32], unsmoothed(midpoint(0.0))),
                Err(RejectReason::NoCrossing)
            );
            // A bar returns to its start level: no contrast between the ends.
            let mut bar = vec![0.0f32; 64];
            bar[16..48].fill(1.0);
            assert_eq!(
                measure(&bar, textbook(midpoint(0.05))),
                Err(RejectReason::LowContrast)
            );
        }

        /// A pixel-integrated step from `dark` to `bright` at `edge`, blurred by a Gaussian
        /// of σ = 1.2 px, plus `shade · x`.
        fn shaded_step(w: usize, edge: f64, dark: f64, bright: f64, shade: f64) -> Vec<f32> {
            let cover = |x: f64| (x + 0.5 - (x - 0.5).max(edge)).clamp(0.0, 1.0);
            (0..w)
                .map(|x| {
                    let x = x as f64;
                    let (mut acc, mut sum) = (0.0, 0.0);
                    for k in -6..=6 {
                        let wk = (-0.5 * (f64::from(k) / 1.2).powi(2)).exp();
                        acc += wk * cover(x + f64::from(k));
                        sum += wk;
                    }
                    (dark + (bright - dark) * acc / sum + shade * x) as f32
                })
                .collect()
        }

        /// On a symmetric bar the half-contrast edges are the gradient ones, refined onto
        /// the mid level of each side.
        #[test]
        fn half_contrast_refines_each_selected_edge() {
            let mut bar = vec![0.0f32; 64];
            bar[16..48].fill(1.0);
            let mut cal =
                Caliper::strip(along(64), textbook(half_contrast(0.0))).expect("a valid caliper");
            let edges = cal
                .measure(rows(&bar).as_view())
                .expect("two edges")
                .to_vec();
            assert_eq!(edges.len(), 2);
            assert!((edges[0].t - 15.5).abs() < 1e-4, "{edges:?}");
            assert!((edges[1].t - 47.5).abs() < 1e-4, "{edges:?}");
            assert_eq!(edges[0].polarity, EdgePolarity::Rising);
            assert_eq!(edges[1].polarity, EdgePolarity::Falling);
            let levels = cal.levels();
            assert_eq!(levels.len(), 2);
            let eps = 1e-6;
            assert!(levels[0].before.abs() < eps && (levels[0].after - 1.0).abs() < eps);
            assert!((levels[1].before - 1.0).abs() < eps && levels[1].after.abs() < eps);
            assert!((edges[0].amplitude - 1.0).abs() < eps);

            // A gradient peak leaves no level crossings behind.
            cal.set_config(textbook(Locate::default())).expect("valid");
            let _ = cal.measure(rows(&bar).as_view());
            assert!(cal.levels().is_empty());
        }

        /// Shading along the scan moves the end levels but not the local ones: the
        /// half-contrast edge stays on the step, the midpoint does not.
        #[test]
        fn half_contrast_reads_local_levels_where_the_midpoint_reads_the_ends() {
            let edge = 37.3;
            let row = shaded_step(100, edge, 0.1, 0.8, 0.004);
            let found = |locate| measure(&row, textbook(locate)).expect("an edge")[0].0;
            let local = found(half_contrast(0.05));
            let ends = found(midpoint(0.05));
            assert!(
                (f64::from(local) - edge).abs() < 0.03,
                "half contrast at {local}"
            );
            assert!((f64::from(ends) - edge).abs() > 0.1, "midpoint at {ends}");
        }

        /// A staircase 0 → ½ → 1 with steps 4 px apart has two gradient peaks but one
        /// half-contrast edge: both seeds converge onto the crossing between the steps,
        /// so the refined edges are no longer in increasing order.
        #[test]
        fn half_contrast_merging_two_seeds_is_an_incomplete_sequence() {
            let row: Vec<f32> = (0..64)
                .map(|x| match x {
                    ..30 => 0.0,
                    30..34 => 0.5,
                    _ => 1.0,
                })
                .collect();
            let gradient = measure(&row, textbook(Locate::default())).expect("two peaks");
            assert_eq!(gradient.len(), 2, "{gradient:?}");
            assert_eq!(
                measure(&row, textbook(half_contrast(0.0))),
                Err(RejectReason::IncompleteSequence)
            );
            // One seed alone refines onto the middle of the staircase.
            let strongest = MeasureConfig {
                select: EdgeSelect::First,
                ..textbook(half_contrast(0.0))
            };
            let one = measure(&row, strongest).expect("one edge");
            assert!((one[0].0 - 31.5).abs() < 0.05, "{one:?}");
        }

        #[test]
        fn half_contrast_names_low_contrast_and_a_missing_crossing() {
            let row = shaded_step(64, 30.0, 0.2, 0.5, 0.0);
            assert_eq!(
                measure(&row, textbook(half_contrast(0.5))),
                Err(RejectReason::LowContrast)
            );
            // The step 2 px from the start: the flank 3–8 px before it is off the profile.
            let near_start = shaded_step(64, 2.0, 0.2, 0.8, 0.0);
            assert_eq!(
                measure(&near_start, textbook(half_contrast(0.0))),
                Err(RejectReason::NoCrossing)
            );
        }
    }

    /// `spacing()` on placements whose extent is not a whole number of steps: the real
    /// distance between samples, the rate at which an edge's `t` advances per profile index.
    mod spacing {
        use std::num::NonZeroUsize;

        use super::super::Caliper;
        use crate::measure::{Locate, MeasureArc, MeasureConfig, MeasureRect};
        use vm_primitives::{Image, Point2f};

        fn midpoint() -> MeasureConfig {
            MeasureConfig {
                locate: Locate::MidpointCrossing {
                    endpoint_samples: NonZeroUsize::new(3).expect("nonzero"),
                    min_contrast: 10.0,
                },
                ..MeasureConfig::default()
            }
        }

        /// A rect of `half_len = 10.3` at `step = 1` takes 21 samples over 20.6 px: they
        /// are 1.03 px apart, not 1.
        #[test]
        fn a_rect_reports_the_real_sample_distance() {
            let img = super::step_image(96, 96, 40);
            let rect = MeasureRect {
                center: Point2f::new(41.3, 48.0),
                angle: 0.0,
                half_len: 10.3,
                half_width: 4.0,
            };
            let mut cal = Caliper::rect(rect, midpoint()).expect("a valid caliper");
            let edges = cal.measure(img.as_view()).expect("an edge").to_vec();
            let n = cal.profile().len();
            assert_eq!(n, 21);
            let spacing = cal.spacing();
            assert!((spacing - 20.6 / 20.0).abs() < 1e-6, "spacing {spacing}");
            let gap = (rect.sample_point(1, n, 0.0) - rect.sample_point(0, n, 0.0)).norm();
            assert!(
                (spacing - gap).abs() < 1e-5,
                "spacing {spacing}, samples {gap} apart"
            );

            // The crossing at x = 39.5 is `level.x · spacing` from the first sample.
            assert!(
                (edges[0].p.x - 39.5).abs() < 0.05,
                "edge at {}",
                edges[0].p.x
            );
            let level = cal.levels()[0];
            let t = level.x * spacing - rect.half_len;
            assert!(
                (t - edges[0].t).abs() < 1e-4,
                "t {t}, edge t {}",
                edges[0].t
            );
            assert!(
                (rect.center.x + t - edges[0].p.x).abs() < 1e-4,
                "x {}",
                rect.center.x + t
            );
        }

        /// An arc of radius 30 over 0.75 rad is 22.5 px of arc length in 23 samples.
        #[test]
        fn an_arc_reports_the_real_arc_length_between_samples() {
            // Dark above row 64, bright from row 64 on: the arc crosses it at y = 63.5.
            let data: Vec<u8> = (0..128 * 128)
                .map(|i| if i / 128 >= 64 { 200 } else { 20 })
                .collect();
            let img = Image::from_vec(128, 128, data).expect("valid image");
            let arc = MeasureArc {
                center: Point2f::new(64.0, 64.0),
                radius: 30.0,
                angle_start: -0.375,
                angle_extent: 0.75,
                half_width: 2.0,
            };
            let mut cal = Caliper::arc(arc, midpoint()).expect("a valid caliper");
            let edges = cal.measure(img.as_view()).expect("an edge").to_vec();
            let n = cal.profile().len();
            assert_eq!(n, 23);
            let spacing = cal.spacing();
            assert!((spacing - 22.5 / 22.0).abs() < 1e-6, "spacing {spacing}");

            assert!(
                (edges[0].p.y - 63.5).abs() < 0.05,
                "edge at {}",
                edges[0].p.y
            );
            let level = cal.levels()[0];
            let t = level.x * spacing;
            assert!(
                (t - edges[0].t).abs() < 1e-4,
                "t {t}, edge t {}",
                edges[0].t
            );
            // Arc length from the start to the crossing, from the crossing's own angle.
            let phi = ((edges[0].p.y - 64.0) / 30.0).asin();
            let expected = (phi - arc.angle_start) * arc.radius;
            assert!((t - expected).abs() < 1e-3, "t {t}, expected {expected}");
        }
    }
}
