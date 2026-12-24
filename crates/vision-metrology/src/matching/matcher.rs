//! Coarse-to-fine shape search.

use std::f32::consts::{PI, TAU};

use vm_primitives::{
    AsImageView, DirectionField, Error, Pixel, Point2f, Pyramid, PyramidConfig, Similarity2f,
    TiledField, Vec2f, similarity_from_parts, wrap_angle,
};

use super::config::{Polarity, Refinement, ShapeSearchConfig};
use super::model::{ModelPoint, ShapeModel};
use super::nms::{InstanceMask, suppress};
use super::refine::{
    CAPTURE_PX, LevelField, Pose, SceneEdges, capture, interpolate, least_squares,
};
use super::score::{Bound, RotPoint, rotate_into, score_pose, score_span};
use super::search::{Candidate, Grid, Span, cap_candidates, collect_local_maxima};

/// One located instance of a [`ShapeModel`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ShapeMatch {
    /// Maps reference-image coordinates to scene coordinates.
    ///
    /// The model origin is baked in, so a point measured in the reference image
    /// — a fiducial, a measurement ROI corner — maps into the scene with
    /// `pose * p` and no offset bookkeeping:
    /// `Translation(position) ∘ sR ∘ Translation(−model.origin())`.
    pub pose: Similarity2f,
    /// Where the model's reference point landed, in level-0 image coordinates.
    pub position: Point2f,
    /// Similarity score in `[0, 1]`; roughly `1 − occluded_fraction`.
    pub score: f32,
    /// Model points that found any gradient at all.
    ///
    /// `support / point_count` and `score` differ when edges are present but
    /// misoriented, which is the signature of a wrong pose on a busy scene.
    pub support: usize,
    /// Pyramid level the reported score was evaluated at.
    pub level: usize,
}

impl ShapeMatch {
    /// A match from its stored values, or one made up for a test. The arguments are the
    /// fields, and nothing is checked: `position` must be where `pose` takes the model's
    /// [`origin`](ShapeModel::origin).
    pub fn new(
        pose: Similarity2f,
        position: Point2f,
        score: f32,
        support: usize,
        level: usize,
    ) -> Self {
        Self {
            pose,
            position,
            score,
            support,
            level,
        }
    }

    /// Rotation in radians, wrapped to `(-π, π]`.
    #[inline]
    pub fn angle(&self) -> f32 {
        self.pose.isometry.rotation.angle()
    }

    /// Uniform scale factor.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.pose.scaling()
    }
}

/// Score maps for a rolling three-angle window.
#[derive(Debug, Default)]
struct MapBuffers {
    prev: Vec<f32>,
    cur: Vec<f32>,
    next: Vec<f32>,
    first: Vec<f32>,
}

impl MapBuffers {
    fn resize(&mut self, n: usize) {
        for b in [
            &mut self.prev,
            &mut self.cur,
            &mut self.next,
            &mut self.first,
        ] {
            b.clear();
            b.resize(n, f32::NEG_INFINITY);
        }
    }
}

/// The settings of one search that hold on every pyramid level.
#[derive(Debug, Clone, Copy)]
struct Limits {
    /// The coarsest level searched, and the finest.
    levels: (usize, usize),
    min_contrast: f32,
    min_score: f32,
    /// Where a candidate may step to on its way down.
    angles: (f32, f32),
    scales: (f32, f32),
}

impl Limits {
    /// The score a candidate needs on `level`. The final pose is scored independently after
    /// refinement.
    fn threshold(&self, cfg: &ShapeSearchConfig, level: usize) -> f32 {
        let proposal = cfg.tuning.proposal_min_score.unwrap_or(self.min_score);
        if level > self.levels.1 {
            proposal * cfg.tuning.coarse_score_factor
        } else {
            proposal
        }
    }
}

/// Reusable coarse-to-fine shape matcher.
///
/// Reuses the scene pyramid, one [`DirectionField`] per level and candidate
/// buffers. Once sized for the scene and candidate count, only the returned
/// matches allocate. Changing pyramid depths can resize image buffers.
///
/// # Example
/// ```no_run
/// use std::num::NonZeroUsize;
///
/// use vision_metrology::Image;
/// use vision_metrology::matching::{ShapeMatcher, ShapeModel, ShapeSearchConfig};
///
/// # fn run(model: &ShapeModel) -> Result<(), vision_metrology::Error> {
/// let scene: Image<u8> = Image::new_fill(1280, 1024, 0);
/// let mut matcher = ShapeMatcher::new();
/// let cfg = ShapeSearchConfig {
///     min_score: Some(0.6),
///     max_matches: NonZeroUsize::new(4),
///     ..Default::default()
/// };
///
/// for m in matcher.find(&scene.as_view(), model, &cfg)? {
///     println!("{:?} at {:.1} deg, score {:.2}", m.position, m.angle().to_degrees(), m.score);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Default)]
pub struct ShapeMatcher {
    pyr: Pyramid,
    fields: Vec<DirectionField>,
    rot: Vec<RotPoint>,
    cands: Vec<Candidate>,
    shoulders: Vec<Candidate>,
    next: Vec<Candidate>,
    maps: MapBuffers,
    mask: InstanceMask,
    refined: Vec<ShapeMatch>,
    nms_scratch: Vec<(i32, i32)>,
    truncated: bool,
}

impl ShapeMatcher {
    /// Create a matcher with empty scratch buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the last search hit `max_candidates` and discarded candidates.
    ///
    /// A truncated search can miss the true instance, so this distinguishes
    /// "not present" from "gave up" — worth surfacing when a search on a
    /// cluttered scene comes back empty.
    #[inline]
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// Find instances of `model` in a scene of any [`Pixel`] type.
    ///
    /// [`Contrast::Raw`](super::Contrast::Raw) `min_contrast` is expressed on
    /// the input pixel scale, so it needs raising for 16-bit data and re-tuning
    /// for `f32`; [`Contrast::FractionOfRange`](super::Contrast::FractionOfRange)
    /// avoids that by measuring the scene.
    ///
    /// The result is empty when nothing matches, and when a range in `cfg` does not meet that
    /// of the model. A search that finds nothing tries
    /// [more candidates](super::ShapeSearchTuning::max_candidates) before it gives up.
    ///
    /// A NaN or infinite pixel is not an error: it has no edge, so the model points near it
    /// find nothing and lower the score. An image without a finite pixel gives an empty
    /// result, like one without the part. Check your image first if that can happen.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when a setting in `cfg` is NaN or outside the range its
    /// documentation gives, when a range in `cfg` ends before it starts, and when the model's
    /// ranges cut by those of `cfg` still have no smallest angle or no largest scale.
    pub fn find<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        model: &ShapeModel,
        cfg: &ShapeSearchConfig,
    ) -> Result<Vec<ShapeMatch>, Error> {
        self.truncated = false;
        check(cfg)?;
        // An empty grid cannot produce candidates. Avoid even scanning for contrast.
        let Some(angles) = search_angles(cfg.angle_range, model.angle_range()) else {
            return Ok(Vec::new());
        };
        let Some(scales) = intersect(cfg.scale_range, model.scale_range()) else {
            return Ok(Vec::new());
        };
        // An angle sweep covers at most one turn, so it needs only a start. A scale sweep
        // needs both ends.
        if !angles.0.is_finite() {
            return Err(Error::InvalidConfig(
                "the search has no smallest angle: set angle_range",
            ));
        }
        if !scales.1.is_finite() {
            return Err(Error::InvalidConfig(
                "the search has no largest scale: set scale_range",
            ));
        }
        let img = img.as_view();
        let min_contrast = cfg.min_contrast.resolve(img);
        // Invariant 3: the scene must be decimated with the same kernel the
        // model was, so the choice is read off the model rather than from this
        // call's config.
        self.pyr.build_with(
            img,
            model.num_levels(),
            &PyramidConfig {
                pre_smooth: model.pre_smooth(),
            },
        );
        self.run(model, cfg, min_contrast, angles, scales)
    }

    fn run(
        &mut self,
        model: &ShapeModel,
        cfg: &ShapeSearchConfig,
        min_contrast: f32,
        angles: (f32, f32),
        scales: (f32, f32),
    ) -> Result<Vec<ShapeMatch>, Error> {
        let n_lv = model.num_levels().min(self.pyr.num_levels());
        if n_lv == 0 {
            return Ok(Vec::new());
        }

        if self.fields.len() < n_lv {
            self.fields.resize_with(n_lv, DirectionField::new);
        }
        let top = n_lv - 1;

        // ---- exhaustive top level -----------------------------------------
        // Only the top level is swept exhaustively, so only its field is built whole.
        let field = &mut self.fields[top];
        field.build_image_f32(
            self.pyr.level(top).expect("top < n_lv"),
            model.smooth(),
            min_contrast,
        )?;
        let span = Span::for_level(cfg.roi, top, field.width(), field.height());
        if span.is_empty() {
            return Ok(Vec::new());
        }
        let lvl = model.level(top).expect("top < num_levels");
        let ang = Grid::angles(angles, step_at(cfg.tuning.angle_step, lvl.angle_step, top));
        let sca = Grid::scales(scales, step_at(cfg.tuning.scale_step, lvl.scale_step, top));
        let limits = Limits {
            levels: (top, cfg.tuning.last_level.min(top)),
            min_contrast,
            // Scores lie in [0, 1], so no floor is a floor of 0.
            min_score: cfg.min_score.unwrap_or(0.0),
            // A full turn has no ends: a candidate where the grid begins may step to either side.
            angles: if is_full_turn(angles) {
                (f32::NEG_INFINITY, f32::INFINITY)
            } else {
                angles
            },
            scales,
        };
        let coarse = limits.threshold(cfg, top);
        let bound = Bound::new(lvl.points.len(), cfg.tuning.greediness, coarse);

        self.cands.clear();
        self.shoulders.clear();
        self.maps.resize(span.width() * span.height());
        for si in 0..sca.len() {
            sweep_angles(
                field,
                &lvl.points,
                span,
                &ang,
                sca.scale_at(si),
                model.polarity(),
                bound,
                coarse,
                &mut self.rot,
                &mut self.maps,
                (&mut self.cands, &mut self.shoulders),
            );
        }
        self.truncated = cap_candidates(&mut self.cands, cfg.tuning.max_candidates);
        self.descend(model, cfg, &limits);

        // A coarse outline of few points, or a partly hidden one, scores alike over a ridge
        // several steps long, and the ridge peaks where the descent can no longer reach the
        // part. When no peak leads to a match, the best positions of the single angles are tried.
        // On real parts, 16 of them recover most of the lost parts, 32 recover as many as 128,
        // and more add false matches and time. So they get a quarter of the budget, 32 by
        // default, and `truncated` speaks of the first candidates only.
        if self.refined.is_empty() && !self.shoulders.is_empty() {
            let budget = cfg.tuning.max_candidates.div_ceil(4);
            cap_candidates(&mut self.shoulders, budget);
            core::mem::swap(&mut self.cands, &mut self.shoulders);
            self.descend(model, cfg, &limits);
        }

        let base = self.pyr.level(0).expect("nonempty pyramid");
        Ok(suppress(
            &mut self.mask,
            (base.width(), base.height()),
            &model.level(0).expect("level 0 exists").points,
            &mut self.refined,
            cfg.max_overlap,
            cfg.max_matches,
            &mut self.nms_scratch,
        ))
    }

    /// Take the candidates of the top level down to the finest one, and leave the poses that
    /// reach the minimum score there in `refined`.
    fn descend(&mut self, model: &ShapeModel, cfg: &ShapeSearchConfig, limits: &Limits) {
        let (top, last) = limits.levels;
        let (min_contrast, scales) = (limits.min_contrast, limits.scales);
        let polarity = model.polarity();
        let Self {
            pyr,
            fields,
            rot,
            cands,
            next,
            refined,
            ..
        } = self;

        // Every level below the top is read in small windows around surviving candidates, so
        // those fields are built lazily, tile by tile, as the descent asks for them. On a
        // 1280×1024 scene this removes ~5 ms of gradient work per call.
        //
        // Borrow one tiled field per descent step. Keep only the final
        // session alive for subpixel refinement.
        let (lower, upper) = fields[..=top].split_at_mut(top);
        let top_field: &DirectionField = &upper[0];

        // ---- propagate down ------------------------------------------------
        // Swapping local references keeps the larger top-level buffer
        // available for the next search at any depth.
        let (mut cands, mut next) = (cands, next);
        let mut final_tiles = None;
        for (level, field) in lower.iter_mut().enumerate().skip(last).rev() {
            let lvl = model.level(level).expect("level < num_levels");
            let img = pyr.level(level).expect("level < n_lv");
            let mut tiled = field.begin_tiled_f32(img, model.smooth(), min_contrast);
            let span = Span::for_level(cfg.roi, level, img.width(), img.height());
            let thresh = limits.threshold(cfg, level);
            let bound = Bound::new(lvl.points.len(), cfg.tuning.greediness, thresh);
            next.clear();
            for cand in cands.iter() {
                // Candidates arrive in the coarser level's coordinates;
                // `refine_candidate` evaluates around the doubled position.
                ensure_tiles_at(&mut tiled, lvl.radius, 2 * cand.x, 2 * cand.y, cand.scale);
                if let Some(best) = refine_candidate(
                    &tiled,
                    &lvl.points,
                    span,
                    *cand,
                    step_at(cfg.tuning.angle_step, lvl.angle_step, level),
                    step_at(cfg.tuning.scale_step, lvl.scale_step, level),
                    limits.angles,
                    scales,
                    polarity,
                    bound,
                    rot,
                ) && best.score >= thresh
                {
                    next.push(best);
                }
            }
            core::mem::swap(&mut cands, &mut next);
            if level == last {
                final_tiles = Some(tiled);
            }
        }

        // ---- refine, score, suppress ---------------------------------------
        let lvl = model.level(last).expect("last < num_levels");
        let up = (1usize << last) as f32;
        let shift = 0.5 * (up - 1.0);

        let mut edges = SceneEdges {
            field: match final_tiles {
                Some(tiled) => LevelField::Tiled(tiled),
                None => LevelField::Full(top_field),
            },
            min_contrast,
            polarity,
        };
        let angle_step = step_at(cfg.tuning.angle_step, lvl.angle_step, last);
        // A fixed scale has no neighbouring step to interpolate over.
        let scale_step = if scales.1 > scales.0 {
            step_at(cfg.tuning.scale_step, lvl.scale_step, last)
        } else {
            0.0
        };

        refined.clear();
        for cand in cands.iter() {
            let mut pose = Pose {
                x: cand.x as f32,
                y: cand.y as f32,
                angle: cand.angle,
                scale: cand.scale,
            };
            if cfg.refinement != Refinement::None {
                // `LeastSquares` goes on from here, `SingleFit` ends here.
                let settled_px = match cfg.refinement {
                    Refinement::LeastSquares => 0.5,
                    _ => 0.02,
                };
                let on_edges = capture(
                    &mut edges,
                    &lvl.points,
                    pose,
                    lvl.radius,
                    scales,
                    settled_px,
                );
                pose = on_edges.unwrap_or_else(|| {
                    interpolate(
                        edges.field.around(lvl.radius, pose),
                        &lvl.points,
                        pose,
                        angle_step,
                        scale_step,
                        polarity,
                        rot,
                    )
                });
            }
            if cfg.refinement == Refinement::LeastSquares {
                pose = least_squares(&mut edges, &lvl.points, pose, lvl.radius);
            }

            let (score, support) = score_pose(
                edges.field.around(lvl.radius, pose),
                &lvl.points,
                pose.x,
                pose.y,
                pose.angle,
                pose.scale,
                polarity,
            );
            if score < limits.min_score {
                continue;
            }

            let position = Point2f::new(up * pose.x + shift, up * pose.y + shift);
            refined.push(ShapeMatch {
                pose: pose_from(position, pose.angle, pose.scale, model.origin()),
                position,
                score,
                support,
                level: last,
            });
        }
    }
}

/// Build the lazy tiles that scoring or refining a pose reads.
///
/// The window is the model's reach at this pose's scale plus ±2 px of grid
/// refinement, or `CAPTURE_PX` of climbing along the normals with the samples
/// around it. Refinement asks again for every pose it moves to. Tiles are
/// 64 px, so the margin rarely adds tiles.
pub(super) fn ensure_tiles_at(
    field: &mut TiledField<'_>,
    radius: f32,
    cx: i32,
    cy: i32,
    scale: f32,
) {
    const MARGIN: f32 = CAPTURE_PX + 4.0;
    let reach = radius * scale.max(0.1) * 1.1 + MARGIN;
    let r = reach.ceil() as i32;
    field.ensure_rect(cx - r, cy - r, cx + r + 1, cy + r + 1);
}

/// `Translation(position) ∘ sR ∘ Translation(−origin)`, as a similarity.
///
/// `pub(crate)`: `scale::find_scale_invariant` reuses this to rebuild a
/// match's pose in the *original* (pre-resample) model's frame after
/// verifying against a `resample_at`-built model — see that module for why.
pub(crate) fn pose_from(
    position: Point2f,
    angle: f32,
    scale: f32,
    origin: Point2f,
) -> Similarity2f {
    let (sn, cs) = wrap_angle(angle).sin_cos();
    let t = Vec2f::new(
        position.x - scale * (cs * origin.x - sn * origin.y),
        position.y - scale * (sn * origin.x + cs * origin.y),
    );
    similarity_from_parts(t, wrap_angle(angle), scale)
}

/// Steps this wide leave every pose range after one step, and scaled model points still fit
/// an `i32`.
const WIDEST_STEP: f32 = 1e3;

/// A level-0 step scaled to level `l`, or the model's own derived step.
///
/// The model radius halves per level, so one pixel of tip motion corresponds to
/// twice the angle: an explicitly configured level-0 step doubles per level.
#[inline]
fn step_at(configured: Option<f32>, derived: f32, level: usize) -> f32 {
    match configured {
        Some(step) if step > 0.0 => (step * (1usize << level) as f32).min(WIDEST_STEP),
        _ => derived,
    }
}

/// The checks of a search's settings that need no model.
fn check(cfg: &ShapeSearchConfig) -> Result<(), Error> {
    let t = &cfg.tuning;
    let ensure = |ok: bool, what| ok.then_some(()).ok_or(Error::InvalidConfig(what));
    let unit = 0.0..=1.0;
    ensure(
        cfg.min_score.is_none_or(|v| unit.contains(&v)),
        "min_score must be in [0, 1]",
    )?;
    let highest = cfg.min_score.unwrap_or(0.0);
    ensure(
        t.proposal_min_score
            .is_none_or(|v| (0.0..=highest).contains(&v)),
        "proposal_min_score must be in [0, min_score]",
    )?;
    ensure(cfg.max_overlap >= 0.0, "max_overlap must not be negative")?;
    ensure(!cfg.min_contrast.is_nan(), "min_contrast must not be NaN")?;
    for (start, end) in [cfg.angle_range, cfg.scale_range].into_iter().flatten() {
        // Also false for NaN.
        ensure(start <= end, "a search range must not end before it starts")?;
    }
    ensure(
        cfg.scale_range.is_none_or(|(_, end)| end > 0.0),
        "scale_range must reach above 0",
    )?;
    ensure(
        cfg.roi
            .is_none_or(|r| !(r.x.is_nan() || r.y.is_nan()) && r.width >= 0.0 && r.height >= 0.0),
        "roi must not hold NaN, and its width and height must not be negative",
    )?;
    ensure(!t.greediness.is_nan(), "greediness must not be NaN")?;
    for step in [t.angle_step, t.scale_step].into_iter().flatten() {
        ensure(!step.is_nan(), "a search step must not be NaN")?;
    }
    ensure(
        t.coarse_score_factor.is_finite() && t.coarse_score_factor >= 0.0,
        "coarse_score_factor must be finite and not negative",
    )
}

/// True for a range that holds every angle. The ends of a turn may be rounded.
fn is_full_turn(range: (f32, f32)) -> bool {
    range.1 - range.0 >= TAU - 1e-4
}

/// The angles to sweep.
///
/// A model of a full turn allows every angle. A request of a turn or more then asks for all of
/// them, and a smaller one is moved by whole turns to begin inside the model's turn, where `f32`
/// resolves it best. With a narrower model the two ranges are intersected, unwrapped.
fn search_angles(requested: Option<(f32, f32)>, allowed: (f32, f32)) -> Option<(f32, f32)> {
    let asked = match requested {
        Some(asked) if is_full_turn(allowed) => asked,
        _ => return intersect(requested, allowed),
    };
    let bounded = allowed.0.is_finite();
    if is_full_turn(asked) && bounded {
        return Some(allowed);
    }
    if !asked.0.is_finite() {
        return intersect(requested, allowed);
    }
    let origin = if bounded { allowed.0 } else { -PI };
    let turn = f64::from(TAU);
    let back = turn * ((f64::from(asked.0) - f64::from(origin)) / turn).floor();
    let moved = |a: f32| (f64::from(a) - back) as f32;
    Some((moved(asked.0), moved(asked.1)))
}

/// A shared endpoint is one grid value. A gap leaves no value to search.
fn intersect(requested: Option<(f32, f32)>, allowed: (f32, f32)) -> Option<(f32, f32)> {
    let (start, end) = requested.unwrap_or(allowed);
    let lo = start.max(allowed.0);
    let hi = end.min(allowed.1);
    (start <= end && lo <= hi).then_some((lo, hi))
}

#[allow(clippy::too_many_arguments)]
fn sweep_angles(
    field: &DirectionField,
    points: &[ModelPoint],
    span: Span,
    ang: &Grid,
    scale: f32,
    polarity: Polarity,
    bound: Bound,
    threshold: f32,
    rot: &mut Vec<RotPoint>,
    maps: &mut MapBuffers,
    (peaks, shoulders): (&mut Vec<Candidate>, &mut Vec<Candidate>),
) {
    let n = ang.len();
    // The angle dimension of the local-maximum test needs the map before and
    // after the one being tested. For a full circle the ring is closed by
    // evaluating the last angle up front and keeping a copy of the first.
    if ang.cyclic && n > 2 {
        fill_map(
            field,
            points,
            ang.angle_at(n - 1),
            scale,
            span,
            polarity,
            bound,
            rot,
            &mut maps.prev,
        );
    } else {
        maps.prev.fill(f32::NEG_INFINITY);
    }
    fill_map(
        field,
        points,
        ang.angle_at(0),
        scale,
        span,
        polarity,
        bound,
        rot,
        &mut maps.cur,
    );
    if ang.cyclic && n > 2 {
        maps.first.copy_from_slice(&maps.cur);
    }

    for ai in 0..n {
        if ai + 1 < n {
            fill_map(
                field,
                points,
                ang.angle_at(ai + 1),
                scale,
                span,
                polarity,
                bound,
                rot,
                &mut maps.next,
            );
        } else if ang.cyclic && n > 2 {
            maps.next.copy_from_slice(&maps.first);
        } else {
            maps.next.fill(f32::NEG_INFINITY);
        }

        collect_local_maxima(
            &maps.prev,
            &maps.cur,
            &maps.next,
            span,
            ang.angle_at(ai),
            scale,
            threshold,
            peaks,
            shoulders,
        );

        core::mem::swap(&mut maps.prev, &mut maps.cur);
        core::mem::swap(&mut maps.cur, &mut maps.next);
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_map(
    field: &DirectionField,
    points: &[ModelPoint],
    angle: f32,
    scale: f32,
    span: Span,
    polarity: Polarity,
    bound: Bound,
    rot: &mut Vec<RotPoint>,
    buf: &mut [f32],
) {
    rotate_into(points, angle, scale, rot);
    let mw = span.width();
    for iy in 0..span.height() {
        let row = &mut buf[iy * mw..(iy + 1) * mw];
        score_span(
            field,
            rot,
            span.y0 + iy as i32,
            span.x0,
            polarity,
            bound,
            row,
        );
    }
}

/// Track one candidate from level `l+1` into level `l`.
///
/// The position window is 5×5 because two independent errors stack: the halving
/// itself is ambiguous by ±1, and the coarse localisation is good to about ±1.
/// Angle and scale get 5 steps each for the same reason — the model radius
/// doubles when descending a level, so the coarse winner lands within ±1 of the
/// fine step, and 5 leaves a margin for noise.
#[allow(clippy::too_many_arguments)]
fn refine_candidate(
    field: &DirectionField,
    points: &[ModelPoint],
    span: Span,
    cand: Candidate,
    angle_step: f32,
    scale_step: f32,
    angles: (f32, f32),
    scales: (f32, f32),
    polarity: Polarity,
    bound: Bound,
    rot: &mut Vec<RotPoint>,
) -> Option<Candidate> {
    let (bx, by) = (2 * cand.x, 2 * cand.y);
    let mut best: Option<Candidate> = None;

    // A degenerate search dimension collapses to the single admissible value:
    // with `scale_range = (1, 1)` the five (1 + step)^si values all sit inside
    // the ±1% tolerance below, and sweeping them quintuples the cost of
    // refining every candidate at every level for poses that cannot differ.
    let si_range = if scales.1 <= scales.0 { 0..=0 } else { -2..=2 };
    let ai_range = if angles.1 <= angles.0 { 0..=0 } else { -2..=2 };

    for si in si_range {
        let scale = cand.scale * (1.0 + scale_step).powi(si);
        if scale < scales.0 * 0.99 || scale > scales.1 * 1.01 {
            continue;
        }
        for ai in ai_range.clone() {
            let angle = cand.angle + ai as f32 * angle_step;
            if angle < angles.0 - angle_step || angle > angles.1 + angle_step {
                continue;
            }
            rotate_into(points, angle, scale, rot);
            // Each 5-position row goes through the blocked span scorer — the
            // same per-lane sums, chunk boundaries and abort thresholds as
            // `score_at`, so the scores (and therefore the selected best) are
            // bit-identical to the pose-at-a-time loop this replaces.
            let mut row = [f32::NEG_INFINITY; 5];
            for dy in -2i32..=2 {
                let qy = by + dy;
                score_span(field, rot, qy, bx - 2, polarity, bound, &mut row);
                for (i, &score) in row.iter().enumerate() {
                    let qx = bx - 2 + i as i32;
                    if !span.contains(qx, qy) || score == f32::NEG_INFINITY {
                        continue;
                    }
                    if best.is_none_or(|b| score > b.score) {
                        best = Some(Candidate {
                            x: qx,
                            y: qy,
                            angle,
                            scale,
                            score,
                        });
                    }
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::{intersect, pose_from, step_at};
    use vm_primitives::Point2f;

    #[test]
    fn pose_maps_the_model_origin_onto_the_reported_position() {
        let origin = Point2f::new(30.0, -12.0);
        let position = Point2f::new(640.0, 512.0);
        let pose = pose_from(position, 0.7, 1.3, origin);
        let q = pose * nalgebra::Point2::new(origin.x, origin.y);
        assert!((q.x - position.x).abs() < 1e-3, "{q}");
        assert!((q.y - position.y).abs() < 1e-3, "{q}");
    }

    #[test]
    fn pose_carries_the_requested_angle_and_scale() {
        let pose = pose_from(Point2f::new(5.0, 5.0), -0.4, 0.75, Point2f::default());
        assert!((pose.isometry.rotation.angle() + 0.4).abs() < 1e-5);
        assert!((pose.scaling() - 0.75).abs() < 1e-5);
    }

    #[test]
    fn step_scaling_follows_the_halving_radius() {
        assert!((step_at(Some(0.01), 9.9, 0) - 0.01).abs() < 1e-9);
        assert!((step_at(Some(0.01), 9.9, 3) - 0.08).abs() < 1e-9);
        // Zero means "use the model's own derived step".
        assert!((step_at(None, 9.9, 3) - 9.9).abs() < 1e-9);
    }

    #[test]
    fn range_intersection_distinguishes_empty_from_fixed() {
        let model = (-0.5, 0.5);
        assert_eq!(intersect(None, model), Some(model));
        assert_eq!(intersect(Some((-1.0, 1.0)), model), Some(model));
        assert_eq!(intersect(Some((0.1, 0.2)), model), Some((0.1, 0.2)));
        assert_eq!(intersect(Some((0.5, 0.7)), model), Some((0.5, 0.5)));
        for range in [(0.6, 1.0), (-1.0, -0.6), (0.2, 0.1), (f32::NAN, 0.0)] {
            assert_eq!(intersect(Some(range), model), None);
        }
    }
}
