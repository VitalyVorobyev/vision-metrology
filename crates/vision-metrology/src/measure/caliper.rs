//! The reusable caliper: a placed geometry, a 1-D profile, subpixel edges.

use std::f32::consts::PI;
use std::num::NonZeroUsize;

use vm_primitives::{
    AsImageView, Derivative1D, Edge1DConfig, Edge1DDetector, EdgePolarity, Error,
    HalfContrastConfig, ImageView, LevelCrossing1D, LevelEdge, LevelOutcome, Pixel, Point2f,
    SubpixRefine,
};

use crate::contrast::ImageScale;

use super::below::BelowThreshold;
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
/// and the obliquity gate. Only ribbon tracking supplies a mask, after validation.
#[derive(Clone, Copy)]
pub(super) struct Input<'a, P: Pixel> {
    pub image: &'a ImageView<'a, P>,
    pub mask: Option<ImageView<'a, u8>>,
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
    /// The config's threshold on the last call's image.
    threshold: f32,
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
    /// The largest `x` and `y` of the last call's image, when its profile holds border fill.
    overhangs: Option<(f32, f32)>,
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
            threshold: 0.0,
            cfg,
            profile: Vec::new(),
            cands: Vec::new(),
            chosen: Vec::new(),
            levels: Vec::new(),
            edges: Vec::new(),
            pairs: Vec::new(),
            fresh: false,
            overhangs: None,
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

    /// The response an edge needed on the last call's image.
    pub(crate) fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Whether no edge could pass the threshold in what the last call read, after a call that
    /// found nothing: see [`BelowThreshold`]. `None` after one with an edge, for
    /// [`Locate::MidpointCrossing`], which has no threshold, and when nothing was read.
    pub fn below_threshold(&self) -> Option<BelowThreshold> {
        let used = !matches!(self.cfg.locate, Locate::MidpointCrossing { .. });
        if !(used && self.edges.is_empty()) || self.profile.len() < 3 {
            return None;
        }
        if self.continuous() {
            let read = self.profile.iter().zip(self.cont.valid());
            return BelowThreshold::of(
                read.filter(|&(_, &ok)| ok).map(|(&v, _)| v),
                self.threshold,
            );
        }
        BelowThreshold::of(self.profile.iter().copied(), self.threshold)
    }

    /// Whether the last call read any value.
    pub(super) fn read_any(&self) -> bool {
        !self.continuous() || self.cont.valid().contains(&true)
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
        let scale = &mut ImageScale::default();
        self.threshold = scale.slope(self.cfg.threshold, input.image, input.mask);
        let inside = self.build_profile(input);
        if !inside && self.cfg.profile.off_image == OffImage::Reject {
            self.clear_results();
            return Err(RejectReason::OffImage);
        }
        self.overhangs = (!inside).then(|| {
            let last = |n: usize| n.saturating_sub(1) as f32;
            (last(input.image.width()), last(input.image.height()))
        });
        match self.extract(input) {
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
    fn extract<P: Pixel>(&mut self, input: Input<'_, P>) -> Option<RejectReason> {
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
                if self.overhangs.is_some() =>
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
            pos_thresh: self.threshold,
            neg_thresh: self.threshold,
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
        let threshold = self.threshold;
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
            let (p, t) = placement.point_at(pk.x, denom);
            if in_fill(p, self.overhangs) {
                continue;
            }
            any_peak = true;
            if want.admits(pk.polarity) {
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
        if in_fill(p, self.overhangs) {
            return Err(RejectReason::OffImage);
        }
        Ok(())
    }

    /// Obliquity gate on `cands`, then `select` into `chosen`.
    fn gate_and_select<P: Pixel>(&mut self, input: Input<'_, P>) -> Result<(), RejectReason> {
        // The image gradient at the edge must point along the scan axis, give or take.
        if self.cfg.max_obliquity < PI {
            let cos_max = self.cfg.max_obliquity.cos();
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
            if in_fill(p, self.overhangs) {
                return Err(RejectReason::OffImage);
            }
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
    ensure(
        !(cfg.threshold.checked_value()?.is_nan() || level.is_nan()),
        "a caliper's threshold and locate settings must not be NaN",
    )?;
    // An angle in degrees does not pass.
    ensure(
        (0.0..=PI).contains(&cfg.max_obliquity),
        "a caliper's max_obliquity must be in [0, pi] radians",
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

/// Whether an edge at `p` lies outside the image, whose largest coordinates are `last`: border
/// fill made it. A point on the outermost pixel centres may round to just outside.
fn in_fill(p: Point2f, last: Option<(f32, f32)>) -> bool {
    const ROUNDING: f32 = 1e-3;
    last.is_some_and(|(x, y)| {
        !(p.x >= -ROUNDING && p.y >= -ROUNDING && p.x <= x + ROUNDING && p.y <= y + ROUNDING)
    })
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
    use std::num::NonZeroUsize;

    use super::Caliper;
    use crate::Contrast;
    use crate::measure::{
        Derivative, EdgeSelect, EdgeSequence, Locate, MeasureArc, MeasureConfig, MeasureRadial,
        MeasureRect, MeasureStrip, OffImage, PolaritySelect, ProfileConfig, RejectReason,
    };
    use vm_primitives::{EdgePolarity, Error, Image, Point2f, SubpixRefine};

    /// A bright bar on columns `x0..x1` of a dark image: its edges are at `x0 − 0.5` and
    /// `x1 − 0.5`, half way between the pixel centres.
    fn bar_image(w: usize, h: usize, x0: usize, x1: usize) -> Image<u8> {
        Image::from_fn(w, h, |x, _| if (x0..x1).contains(&x) { 200 } else { 20 })
    }

    fn rect(cx: f32, cy: f32, angle: f32, half_len: f32, half_width: f32) -> MeasureRect {
        MeasureRect {
            center: Point2f::new(cx, cy),
            angle,
            half_len,
            half_width,
        }
    }

    fn strip(start: (f32, f32), end: (f32, f32), half_width: f32, across: usize) -> MeasureStrip {
        MeasureStrip {
            start: Point2f::new(start.0, start.1),
            end: Point2f::new(end.0, end.1),
            half_width,
            samples: None,
            across: NonZeroUsize::new(across),
        }
    }

    /// Which edges of a bar each polarity and selection returns, or why none.
    #[test]
    fn polarity_and_select_choose_among_the_edges_of_a_bar() {
        use PolaritySelect::{Any, Falling, Rising};
        let img = bar_image(96, 96, 30, 60);
        let order = |first, second| EdgeSelect::StrongestInOrder(EdgeSequence { first, second });
        let (r, f) = ((29.5, EdgePolarity::Rising), (59.5, EdgePolarity::Falling));
        for (polarity, select, want) in [
            (Any, EdgeSelect::All, Ok(&[r, f][..])),
            (Rising, EdgeSelect::All, Ok(&[r])),
            (Falling, EdgeSelect::All, Ok(&[f])),
            (Any, EdgeSelect::First, Ok(&[r])),
            (Any, EdgeSelect::Last, Ok(&[f])),
            (Any, order(Rising, Some(Falling)), Ok(&[r, f])),
            // Nothing rises after the falling edge.
            (
                Any,
                order(Falling, Some(Rising)),
                Err(RejectReason::IncompleteSequence),
            ),
            // `polarity` filters first: only the falling edge is left for a rising entry.
            (
                Falling,
                order(Rising, Some(Falling)),
                Err(RejectReason::WrongPolarity),
            ),
        ] {
            let cfg = MeasureConfig {
                polarity,
                select,
                ..MeasureConfig::default()
            };
            let mut cal =
                Caliper::rect(rect(48.0, 48.0, 0.0, 40.0, 8.0), cfg).expect("a valid caliper");
            let got = cal.measure(img.as_view());
            assert_eq!(
                got.map(<[_]>::len),
                want.map(<[_]>::len),
                "{polarity:?} {select:?}"
            );
            for (e, (x, polarity)) in got.iter().copied().flatten().zip(want.unwrap_or(&[])) {
                assert_eq!(e.polarity, *polarity);
                assert!(
                    (e.p.x - x).abs() < 0.05 && (e.p.y - 48.0).abs() < 1e-4,
                    "{e:?}"
                );
            }
        }
    }

    /// The bar-width measurement a caliper exists to make; one edge is no pair, and no
    /// rejection either.
    #[test]
    fn pairs_measure_bar_width() {
        let mut cal = Caliper::rect(rect(64.0, 48.0, 0.0, 50.0, 10.0), MeasureConfig::default())
            .expect("a valid caliper");
        let img = bar_image(128, 96, 40, 70);
        let pairs = cal.measure_pairs(img.as_view()).expect("two edges");
        assert_eq!(pairs.len(), 1, "one bar: {pairs:?}");
        let (width, x) = (pairs[0].width, pairs[0].center.x);
        assert!(
            (width - 30.0).abs() < 0.05 && (x - 54.5).abs() < 0.05,
            "{pairs:?}"
        );
        assert_eq!(cal.measure_pairs(bar_image(128, 96, 40, 128)), Ok(&[][..]));
        let flat = Image::new_fill(128, 96, 128u8);
        assert_eq!(cal.measure_pairs(&flat), Err(RejectReason::NoEdge));
    }

    /// On the plane `2x + 3y + 100` a bilinear sample is exact, so the profile is the plane
    /// along the scan: over one line or the mean of several, for a rect and for a strip.
    #[test]
    fn a_profile_is_bilinear_and_averaged_across() {
        let img = Image::from_fn(60, 60, |x, y| 2.0 * x as f32 + 3.0 * y as f32 + 100.0);
        let cfg = MeasureConfig::default();
        let (along, step) = (0.6f32, 1.0f32);
        let (s, c) = along.sin_cos();
        let start = Point2f::new(30.0 - 10.0 * c, 30.0 - 10.0 * s);
        let end = Point2f::new(30.0 + 10.0 * c, 30.0 + 10.0 * s);
        for (half_width, across) in [(0.0, 1), (2.0, 5)] {
            let line = strip((start.x, start.y), (end.x, end.y), half_width, across);
            for cal in [
                Caliper::rect(rect(30.0, 30.0, along, 10.0, half_width), cfg),
                Caliper::strip(line, cfg),
            ] {
                let mut cal = cal.expect("a valid caliper");
                let _ = cal.measure(img.as_view());
                assert_eq!(cal.profile().len(), 21, "one sample per step");
                for (i, &v) in cal.profile().iter().enumerate() {
                    let t = i as f32 * step;
                    let want = 2.0 * (start.x + t * c) + 3.0 * (start.y + t * s) + 100.0;
                    assert!((v - want).abs() < 1e-3, "sample {i} is {v}, not {want}");
                }
            }
        }
        // `s` runs to the left of the scan: +90° from it, in image axes.
        let p = rect(30.0, 30.0, along, 10.0, 2.0).sample_point(0, 21, 2.0);
        let want = Point2f::new(start.x - 2.0 * s, start.y + 2.0 * c);
        assert!((p - want).norm() < 1e-5, "{p:?}, not {want:?}");
    }

    /// Under `Reject` a line on the first or last pixel centres is inside and one 1/8 px
    /// beyond is not, nor is a wide caliper whose outer line is; the caliper works again
    /// once it is back.
    #[test]
    fn strict_bounds_end_at_the_outer_pixel_centres() {
        let img = bar_image(64, 40, 16, 48);
        let mut cfg = MeasureConfig::default();
        cfg.profile.off_image = OffImage::Reject;
        let good = rect(31.5, 20.0, 0.0, 31.5, 0.0);
        let mut by_rect = Caliper::rect(good, cfg).expect("a valid caliper");
        let mut by_strip = Caliper::rect(good, cfg).expect("a valid caliper");
        for (x0, x1, y, half_width, inside) in [
            (0.0f32, 63.0f32, 0.0f32, 0.0f32, true),
            (0.0, 63.0, 39.0, 0.0, true),
            (-0.125, 63.0, 20.0, 0.0, false),
            (0.0, 63.125, 20.0, 0.0, false),
            (0.0, 63.0, -0.125, 0.0, false),
            (0.0, 63.0, 39.125, 0.0, false),
            (0.0, 63.0, 38.0, 1.0, true),
            (0.0, 63.0, 38.0, 2.0, false),
        ] {
            let (center, half_len) = (0.5 * (x0 + x1), 0.5 * (x1 - x0));
            let placed = by_rect.set_rect(rect(center, y, 0.0, half_len, half_width));
            placed.expect("a valid placement");
            let across = if half_width == 0.0 { 1 } else { 3 };
            let placed = by_strip.set_strip(strip((x0, y), (x1, y), half_width, across));
            placed.expect("a valid placement");
            for cal in [&mut by_rect, &mut by_strip] {
                let edges = if inside {
                    Ok(2)
                } else {
                    Err(RejectReason::OffImage)
                };
                let pairs = edges.map(|n| n / 2);
                assert_eq!(
                    cal.measure(&img).map(<[_]>::len),
                    edges,
                    "{x0}..{x1} at {y}"
                );
                assert_eq!(
                    cal.measure_pairs(&img).map(<[_]>::len),
                    pairs,
                    "{x0}..{x1} at {y}"
                );
            }
        }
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
        // Covered linearly over a pixel: the edge is 40 px out in every direction.
        let img = Image::from_fn(160, 160, |x, y| {
            let out = (Point2f::new(x as f32, y as f32) - c).norm();
            (20.0 + 180.0 * (40.5 - out).clamp(0.0, 1.0)).round() as u8
        });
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

    /// The textbook operator and the log-parabola refinement find the same ideal step, at any
    /// sample spacing up to a pixel.
    #[test]
    fn every_derivative_and_refinement_finds_the_step() {
        let img = bar_image(96, 96, 40, 96);
        for derivative in [
            Derivative::DerivativeOfGaussian,
            Derivative::SmoothThenCentral { radius_px: 3.0 },
        ] {
            for refine in [SubpixRefine::Parabolic3, SubpixRefine::Gaussian3] {
                for step in [0.25, 0.5, 1.0] {
                    let cfg = MeasureConfig {
                        locate: Locate::GradientPeak { refine },
                        profile: ProfileConfig {
                            derivative,
                            step,
                            ..ProfileConfig::default()
                        },
                        ..MeasureConfig::default()
                    };
                    let mut cal = Caliper::rect(rect(48.0, 48.0, 0.0, 24.0, 4.0), cfg)
                        .expect("a valid caliper");
                    let e = cal.measure(img.as_view()).expect("an edge");
                    assert!(
                        e.len() == 1 && (e[0].p.x - 39.5).abs() < 0.02,
                        "{derivative:?} {refine:?}, step {step}: {e:?}"
                    );
                }
            }
        }
    }

    /// A caliper crossing an edge at a glancing angle reports a position along
    /// its own axis, not the edge normal. The obliquity gate rejects it.
    #[test]
    fn the_obliquity_gate_rejects_a_glancing_crossing() {
        let img = bar_image(160, 160, 80, 160);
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
                max_obliquity: 30f32.to_radians(),
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        assert_eq!(gated.measure(img.as_view()), Err(RejectReason::TooOblique));

        // Straight on, the same gate passes.
        let mut straight = Caliper::rect(
            rect(80.0, 80.0, 0.0, 20.0, 2.0),
            MeasureConfig {
                max_obliquity: 30f32.to_radians(),
                ..MeasureConfig::default()
            },
        )
        .expect("a valid caliper");
        assert!(straight.measure(img.as_view()).is_ok());
    }

    /// Every rejection path must name itself.
    #[test]
    fn rejections_say_which_gate_fired() {
        let flat = Image::new_fill(96, 96, 128u8);
        let img = bar_image(96, 96, 40, 96);
        let rising = MeasureConfig {
            polarity: PolaritySelect::Rising,
            ..MeasureConfig::default()
        };
        // Scanned from the bright side the edge falls; 0.8 px is too short to convolve.
        let back = core::f32::consts::PI;
        for (img, geom, why) in [
            (
                &flat,
                rect(48.0, 48.0, 0.0, 24.0, 4.0),
                RejectReason::NoEdge,
            ),
            (
                &img,
                rect(48.0, 48.0, back, 24.0, 4.0),
                RejectReason::WrongPolarity,
            ),
            (
                &img,
                rect(48.0, 48.0, 0.0, 0.4, 1.0),
                RejectReason::ProfileTooShort,
            ),
        ] {
            let mut cal = Caliper::rect(geom, rising).expect("a valid caliper");
            assert_eq!(cal.measure(img.as_view()), Err(why));
        }
    }

    fn half_contrast(near: f32, far: f32, tol_px: f32, min_contrast: f32) -> Locate {
        Locate::HalfContrast {
            flank_near_px: near,
            flank_far_px: far,
            tol_px,
            max_iter: NonZeroUsize::new(5).expect("nonzero"),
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
            with(|c| c.threshold = Contrast::Raw(f32::NAN)),
            with(|c| c.max_obliquity = f32::NAN),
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
                    endpoint_samples: NonZeroUsize::MIN,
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
        let strip = |x| strip((10.0, 40.0), (x, 40.0), 2.0, 0);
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
            max_iter: NonZeroUsize::new(20).expect("positive"),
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
                        threshold: Contrast::Raw(1.0),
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

    /// The level methods, `Locate::MidpointCrossing` and `Locate::HalfContrast`, on a one-line
    /// strip that samples each column of a 3-row image once.
    mod levels {
        use super::*;

        fn midpoint(min_contrast: f32) -> Locate {
            Locate::MidpointCrossing {
                endpoint_samples: NonZeroUsize::new(3).expect("nonzero"),
                min_contrast,
            }
        }

        /// CaliperBench's textbook settings (σ of one sample, a radius-3 Gaussian, strict
        /// bounds) with the given locate method.
        fn textbook(locate: Locate) -> MeasureConfig {
            MeasureConfig {
                threshold: Contrast::Raw(0.01),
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
            let mut cfg = textbook(locate);
            cfg.profile.derivative = Derivative::DerivativeOfGaussian;
            cfg.profile.sigma = 1e-3;
            cfg
        }

        fn along(row: &[f32], cfg: MeasureConfig) -> (Caliper, Image<f32>) {
            let line = strip((0.0, 1.0), ((row.len() - 1) as f32, 1.0), 0.0, 1);
            let img = Image::from_fn(row.len(), 3, |x, _| row[x]);
            (Caliper::strip(line, cfg).expect("a valid caliper"), img)
        }

        type Edges = Result<Vec<(f32, EdgePolarity)>, RejectReason>;

        fn measure(row: &[f32], cfg: MeasureConfig) -> Edges {
            let (mut cal, img) = along(row, cfg);
            let edges = cal.measure(img.as_view());
            edges.map(|e| e.iter().map(|e| (e.t, e.polarity)).collect())
        }

        /// By hand: the end levels are the medians of (0, 0.3, 0.1) and (1, 0.7, 0.9),
        /// so the level is 0.5, crossed rising only between 0.2 and 0.6, at
        /// `4 + 0.3 / 0.4 = 4.75`.
        #[test]
        fn midpoint_on_a_hand_computed_profile() {
            let row = [0.0, 0.3, 0.1, 0.1, 0.2, 0.6, 0.9, 1.0, 0.8, 1.0, 0.7, 0.9];
            let (mut cal, img) = along(&row, unsmoothed(midpoint(0.05)));
            let e = cal.measure(img.as_view()).expect("one edge")[0];
            assert_eq!(cal.profile(), &row[..], "the profile is the row itself");
            assert!(
                (e.t - 4.75).abs() < 1e-6 && (e.amplitude - 0.8).abs() < 1e-6,
                "{e:?}"
            );
            assert_eq!(cal.levels().len(), 1);
            let l = cal.levels()[0];
            assert_eq!((l.before, l.after, l.x), (0.1, 0.9, e.t));
            assert!((l.level - 0.5).abs() < 1e-7);
            // A gradient peak leaves no level crossings behind.
            cal.set_config(textbook(Locate::default())).expect("valid");
            let _ = cal.measure(img.as_view());
            assert!(cal.levels().is_empty());
        }

        /// Of several rising crossings of 0.5, each half way between two samples, the one
        /// nearest the middle of the profile, 31.5, wins; of two as near, the earlier.
        #[test]
        fn midpoint_takes_the_crossing_nearest_the_middle() {
            let crossing_at = |a: usize, b: usize| {
                let mut row = vec![0.0f32; 64];
                for from in [a, b] {
                    (row[from], row[from + 1]) = (0.25, 0.75);
                    row[from + 2..from + 9].fill(1.0);
                }
                row[b + 2..].fill(1.0);
                measure(&row, unsmoothed(midpoint(0.05))).expect("one edge")
            };
            let rising = |t| vec![(t, EdgePolarity::Rising)];
            assert_eq!(crossing_at(20, 42), rising(20.5));
            assert_eq!(crossing_at(19, 42), rising(42.5));
            assert_eq!(crossing_at(20, 43), rising(20.5));
        }

        /// CaliperBench's order: contrast, then polarity, then the crossing.
        #[test]
        fn midpoint_checks_contrast_then_polarity_then_crossing() {
            use PolaritySelect::{Any, Falling, Rising};
            let falling: Vec<f32> = (0..32).map(|x| if x < 16 { 0.8 } else { 0.2 }).collect();
            // A bar returns to its start level: no contrast between the ends.
            let bar: Vec<f32> = (0..64).map(|x| f32::from((16..48).contains(&x))).collect();
            let order =
                |first, second| EdgeSelect::StrongestInOrder(EdgeSequence { first, second });
            let edge = Ok(vec![(15.5, EdgePolarity::Falling)]);
            for (row, min_contrast, polarity, select, want) in [
                (
                    &falling[..],
                    0.7,
                    Rising,
                    EdgeSelect::All,
                    Err(RejectReason::LowContrast),
                ),
                (
                    &falling,
                    0.05,
                    Rising,
                    EdgeSelect::All,
                    Err(RejectReason::WrongPolarity),
                ),
                // The first entry of a sequence filters the polarity too; a second entry
                // misses, as the midpoint gives one edge.
                (
                    &falling,
                    0.05,
                    Any,
                    order(Rising, None),
                    Err(RejectReason::WrongPolarity),
                ),
                (
                    &falling,
                    0.05,
                    Any,
                    order(Falling, Some(Rising)),
                    Err(RejectReason::IncompleteSequence),
                ),
                (&falling, 0.05, Any, EdgeSelect::All, edge),
                // Equal end levels pass a zero contrast floor; a flat profile has no crossing.
                (
                    &[0.5; 32],
                    0.0,
                    Any,
                    EdgeSelect::All,
                    Err(RejectReason::NoCrossing),
                ),
                (
                    &bar,
                    0.05,
                    Any,
                    EdgeSelect::All,
                    Err(RejectReason::LowContrast),
                ),
            ] {
                let cfg = MeasureConfig {
                    polarity,
                    select,
                    ..unsmoothed(midpoint(min_contrast))
                };
                assert_eq!(
                    measure(row, cfg),
                    want,
                    "{polarity:?} {select:?} {min_contrast}"
                );
            }
        }

        /// A step from `dark` to `bright` at `edge`, integrated over each pixel and blurred by
        /// a Gaussian of σ = 1.2 px, plus `shade · x`.
        fn shaded_step(w: usize, edge: f64, dark: f64, bright: f64, shade: f64) -> Vec<f32> {
            let cover = |x: f64| (x + 0.5 - (x - 0.5).max(edge)).clamp(0.0, 1.0);
            let kernel =
                (-6..=6).map(|k| (f64::from(k), (-0.5 * (f64::from(k) / 1.2).powi(2)).exp()));
            let sum: f64 = kernel.clone().map(|k| k.1).sum();
            (0..w)
                .map(|x| x as f64)
                .map(|x| {
                    let blurred: f64 = kernel.clone().map(|(k, wk)| wk * cover(x + k)).sum();
                    (dark + (bright - dark) * blurred / sum + shade * x) as f32
                })
                .collect()
        }

        /// Shading along the scan moves the end levels but not the local ones: the
        /// half-contrast edge stays on the step, the midpoint does not.
        #[test]
        fn half_contrast_reads_local_levels_where_the_midpoint_reads_the_ends() {
            let row = shaded_step(100, 37.3, 0.1, 0.8, 0.004);
            let found = |locate| measure(&row, textbook(locate)).expect("an edge")[0].0;
            let (local, ends) = (
                found(half_contrast(3.0, 8.0, 0.01, 0.05)),
                found(midpoint(0.05)),
            );
            assert!((local - 37.3).abs() < 0.03, "half contrast at {local}");
            assert!((ends - 37.3).abs() > 0.1, "midpoint at {ends}");
        }

        /// A staircase 0 → ½ → 1 with steps 4 px apart has two gradient peaks but one
        /// half-contrast edge: both seeds converge onto the crossing between the steps,
        /// so the refined edges are no longer in increasing order.
        #[test]
        fn half_contrast_merging_two_seeds_is_an_incomplete_sequence() {
            let level = |x: usize| 0.5 * f32::from(x >= 30) + 0.5 * f32::from(x >= 34);
            let row: Vec<f32> = (0..64).map(level).collect();
            let half = textbook(half_contrast(3.0, 8.0, 0.01, 0.0));
            let gradient = measure(&row, textbook(Locate::default())).expect("two peaks");
            assert_eq!(gradient.len(), 2, "{gradient:?}");
            assert_eq!(measure(&row, half), Err(RejectReason::IncompleteSequence));
            // One seed alone refines onto the middle of the staircase.
            let first = MeasureConfig {
                select: EdgeSelect::First,
                ..half
            };
            let one = measure(&row, first).expect("one edge");
            assert!((one[0].0 - 31.5).abs() < 0.05, "{one:?}");
        }

        #[test]
        fn half_contrast_names_low_contrast_and_a_missing_crossing() {
            // The second step is 2 px from the start: the flank before it is off the profile.
            for (edge, bright, min_contrast, why) in [
                (30.0, 0.5, 0.5, RejectReason::LowContrast),
                (2.0, 0.8, 0.0, RejectReason::NoCrossing),
            ] {
                let row = shaded_step(64, edge, 0.2, bright, 0.0);
                let cfg = textbook(half_contrast(3.0, 8.0, 0.01, min_contrast));
                assert_eq!(measure(&row, cfg), Err(why));
            }
        }

        /// Scans of 20.6 px and 22.5 px at a step of 1 px take 21 and 23 samples: `spacing()`
        /// is the real distance between them, at which an edge's `t` advances.
        #[test]
        fn spacing_is_the_real_sample_distance() {
            let level = Locate::MidpointCrossing {
                endpoint_samples: NonZeroUsize::new(3).expect("nonzero"),
                min_contrast: 10.0,
            };
            let cfg = MeasureConfig {
                locate: level,
                ..MeasureConfig::default()
            };
            // The arc crosses the row edge at y = 63.5, `asin(-0.5 / 30)` from angle 0.
            let arc = MeasureArc {
                center: Point2f::new(64.0, 64.0),
                radius: 30.0,
                angle_start: -0.375,
                angle_extent: 0.75,
                half_width: 2.0,
            };
            let below = Image::from_fn(128, 128, |_, y| if y >= 64 { 200u8 } else { 20 });
            let crossing = 30.0 * ((-0.5f32 / 30.0).asin() + 0.375);
            for (cal, img, length, n, start, t) in [
                (
                    Caliper::rect(rect(41.3, 48.0, 0.0, 10.3, 4.0), cfg),
                    bar_image(96, 96, 40, 96),
                    20.6f32,
                    21,
                    -10.3,
                    -1.8,
                ),
                (Caliper::arc(arc, cfg), below, 22.5, 23, 0.0, crossing),
            ] {
                let mut cal = cal.expect("a valid caliper");
                let edge = cal.measure(img.as_view()).expect("an edge")[0];
                let spacing = cal.spacing();
                assert_eq!(cal.profile().len(), n);
                assert!(
                    (spacing - length / (n - 1) as f32).abs() < 1e-6,
                    "{spacing}"
                );
                assert!((edge.t - t).abs() < 0.05, "edge at {}, not {t}", edge.t);
                let from_level = start + cal.levels()[0].x * spacing;
                assert!(
                    (from_level - edge.t).abs() < 1e-4,
                    "{from_level}, {}",
                    edge.t
                );
            }
        }
    }
}
