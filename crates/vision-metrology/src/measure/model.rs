//! Metrology model: nominal geometry, calipers, robust fit, at a fixture pose.

use vm_primitives::{
    AsImageView, Circle2f, Ellipse2f, Error, ImageView, Line2f, Pixel, Point2f, Similarity2f, Vec2f,
};

use crate::contrast::{Contrast, ImageScale};
use crate::fit::{
    Fit, FitConfig, FitStatus, RectFit, SlotFit, fit_circle, fit_ellipse, fit_line, fit_rect,
    fit_slot,
};

use super::below::{AllBelow, BelowThreshold};
use super::layout::{PARTS, caliper_placements, part_shares};
use super::placement::Placement;
use super::{Caliper, EdgeSelect, MeasureConfig, MeasureEdge, MeasureRadial, MeasureRect};

/// A nominal primitive to measure.
///
/// Coordinates are in **model space** — the frame the part was taught in.
/// [`MetrologyModel::apply`] maps them into the image with the fixture pose, so
/// a model taught once follows the part wherever it lands.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum MetrologyShape {
    /// A line segment from `a` to `b`. Calipers are placed along it, scanning
    /// perpendicular.
    Line {
        /// Start of the nominal segment.
        a: Point2f,
        /// End of the nominal segment.
        b: Point2f,
    },
    /// A circle or arc. Calipers are placed around it, scanning radially.
    Circle {
        /// Nominal centre.
        center: Point2f,
        /// Nominal radius.
        radius: f32,
        /// Angular range `(start, extent)` in radians. `None` measures the
        /// full circle.
        arc: Option<(f32, f32)>,
    },
    /// A full ellipse, such as a round hole seen at an angle. Calipers are placed around it at
    /// equal arc length, each scanning outwards along the normal.
    ///
    /// A caliper averages along the circle of curvature under it. Where that circle is small, at
    /// the tips of a flat ellipse, the averaging half-width is limited to a third of its radius.
    Ellipse {
        /// Nominal centre.
        center: Point2f,
        /// Nominal semi-axes, in either order: `x` along `angle`, `y` across it.
        semi_axes: Vec2f,
        /// Direction of `semi_axes.x`, in radians.
        angle: f32,
    },
    /// A rectangle with square corners. The calipers are shared out evenly over the four sides,
    /// the first sides taking what is left over, and keep clear of the corners by
    /// [`MetrologyObject::corner_margin`]. They scan outwards.
    Rectangle {
        /// Nominal centre.
        center: Point2f,
        /// Half the nominal size: `x` along `angle`, `y` across it.
        half_size: Vec2f,
        /// Direction of `half_size.x`, in radians.
        angle: f32,
    },
    /// A slot: two parallel sides closed by two half circles. The calipers are shared out evenly
    /// over the two sides and the two ends, in this order, as for a rectangle.
    Slot {
        /// Nominal centre.
        center: Point2f,
        /// Distance from the centre to the centre of either half circle.
        half_length: f32,
        /// Radius of the half circles, and half the width of the slot.
        radius: f32,
        /// Direction of the length, in radians.
        angle: f32,
    },
}

/// The fitted primitive behind a [`MetrologyResult`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MetrologyFit {
    /// A fitted line, with residuals.
    Line(Fit<Line2f>),
    /// A fitted circle, with residuals.
    Circle(Fit<Circle2f>),
    /// A fitted ellipse, with residuals.
    Ellipse(Fit<Ellipse2f>),
    /// A fitted rectangle and each of its sides alone. Side 0 is the one that faces the nominal
    /// `angle`.
    Rectangle(RectFit),
    /// A fitted slot, and each of its sides and ends alone.
    Slot(SlotFit),
}

/// What was measured for one object: the fit, and the caliper edges it came
/// from.
///
/// The hits travel with the fit, so they cannot fall out of step with it
/// across calls. Overlaying the hits on the image is the fastest way to see *why* a fit came
/// out the way it did (usually one caliper that found the wrong edge), so they
/// belong to the result that used them.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MetrologyResult {
    /// The fitted primitive with its residual statistics.
    pub fit: MetrologyFit,
    /// The caliper edges the fit was computed from, in caliper order.
    ///
    /// Shorter than `n_placed` when some calipers found nothing, or only an edge outside the
    /// image, which border fill makes up.
    pub hits: Vec<MeasureEdge>,
    /// How many calipers were placed: the object's `n_calipers`. [`n_used`](Self::n_used) says
    /// how many of them the fit used.
    pub n_placed: usize,
}

impl MetrologyResult {
    /// RMS deviation of the measured points from the fitted primitive, in pixels.
    ///
    /// For a rectangle or a slot with a part missing, from the parts fitted alone.
    pub fn rms(&self) -> f32 {
        self.residuals().rms()
    }

    /// Largest deviation, in pixels — the number a form tolerance is checked
    /// against. As [`rms`](Self::rms) for a shape with a part missing.
    pub fn max_dev(&self) -> f32 {
        self.residuals().max_dev
    }

    /// Whether the fit ended at the best one: see [`FitStatus`].
    ///
    /// [`FitStatus::Incomplete`] for a rectangle or a slot with a part missing, and
    /// [`FitStatus::LowCoverage`] when the fit used less than
    /// [`MetrologyObject::min_share`] of the calipers. The fit inside carries the same status.
    pub fn status(&self) -> FitStatus {
        self.residuals().status
    }

    /// How many caliper points the fit used, of [`n_placed`](Self::n_placed).
    pub fn n_used(&self) -> usize {
        self.residuals().n_used
    }

    /// Mark the converged fits that used less than `min_share` of their calipers, of which a part
    /// of a rectangle or a slot has its own: as many as `shares` says.
    fn check_coverage(&mut self, min_share: f32, shares: [usize; PARTS]) {
        fn mark<M>(fit: &mut Result<Fit<M>, Error>, n: usize, min_share: f32) {
            if let Ok(f) = fit {
                f.status = f.status.and(covered(f.n_used, n, min_share));
            }
        }
        let n = self.n_placed;
        let whole = covered(self.n_used(), n, min_share);
        match &mut self.fit {
            MetrologyFit::Line(f) => f.status = f.status.and(whole),
            MetrologyFit::Circle(f) => f.status = f.status.and(whole),
            MetrologyFit::Ellipse(f) => f.status = f.status.and(whole),
            MetrologyFit::Rectangle(RectFit { rect, sides }) => {
                mark(rect, n, min_share);
                for (side, n) in sides.iter_mut().zip(shares) {
                    mark(side, n, min_share);
                }
            }
            MetrologyFit::Slot(SlotFit { slot, sides, ends }) => {
                mark(slot, n, min_share);
                let (of_sides, of_ends) = shares.split_at(sides.len());
                for (side, &n) in sides.iter_mut().zip(of_sides) {
                    mark(side, n, min_share);
                }
                for (end, &n) in ends.iter_mut().zip(of_ends) {
                    mark(end, n, min_share);
                }
            }
        }
    }

    fn residuals(&self) -> Residuals {
        match &self.fit {
            MetrologyFit::Line(f) => f.into(),
            MetrologyFit::Circle(f) => f.into(),
            MetrologyFit::Ellipse(f) => f.into(),
            MetrologyFit::Rectangle(f) => match &f.rect {
                Ok(f) => f.into(),
                Err(_) => Residuals::of_parts(&f.sides, &[] as &[Result<Fit<Line2f>, Error>]),
            },
            MetrologyFit::Slot(f) => match &f.slot {
                Ok(f) => f.into(),
                Err(_) => Residuals::of_parts(&f.sides, &f.ends),
            },
        }
    }
}

/// The status of a fit to `n_used` of `n` calipers.
fn covered(n_used: usize, n: usize, min_share: f32) -> FitStatus {
    // The quotient in `f32`, so that 11 of 20 is a share of 0.55.
    if n_used as f32 / n as f32 >= min_share {
        FitStatus::Converged
    } else {
        FitStatus::LowCoverage
    }
}

/// What a fit says about its residuals, whatever it fitted.
struct Residuals {
    sum_sq: f64,
    max_dev: f32,
    n_used: usize,
    status: FitStatus,
}

impl<M> From<&Fit<M>> for Residuals {
    fn from(fit: &Fit<M>) -> Self {
        Self {
            sum_sq: f64::from(fit.rms).powi(2) * fit.n_used as f64,
            max_dev: fit.max_dev,
            n_used: fit.n_used,
            status: fit.status,
        }
    }
}

impl Residuals {
    fn of_parts<A, B>(a: &[Result<Fit<A>, Error>], b: &[Result<Fit<B>, Error>]) -> Self {
        let a = a.iter().flatten().map(Self::from);
        let b = b.iter().flatten().map(Self::from);
        let none = Self {
            sum_sq: 0.0,
            max_dev: 0.0,
            n_used: 0,
            status: FitStatus::Incomplete,
        };
        a.chain(b).fold(none, |all, part| Self {
            sum_sq: all.sum_sq + part.sum_sq,
            max_dev: all.max_dev.max(part.max_dev),
            n_used: all.n_used + part.n_used,
            ..all
        })
    }

    fn rms(&self) -> f32 {
        (self.sum_sq / self.n_used.max(1) as f64).sqrt() as f32
    }
}

/// One nominal primitive plus how to measure it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetrologyObject {
    /// The nominal geometry, in model space.
    pub shape: MetrologyShape,
    /// How many calipers to distribute along it.
    pub n_calipers: usize,
    /// Half-length of each caliper along its scan, in pixels of model space: how far either
    /// side of nominal to search. Make it comfortably larger than the expected deviation and
    /// comfortably smaller than the distance to the next edge. Positive.
    pub caliper_half_len: f32,
    /// Half-width of each caliper across its scan, in pixels of model space: how much to
    /// average along the edge. Not negative.
    pub caliper_half_width: f32,
    /// Clearance between a caliper and the corner of a rectangle, or the point where a side of a
    /// slot turns into its end, in pixels of model space. Not negative.
    ///
    /// It is counted along the outline from the edge of the averaging width, so the blur of the
    /// corner stays out of the average: the default of 3 px is enough for an edge blurred by
    /// up to 1 px. The other shapes have no corners and ignore it.
    pub corner_margin: f32,
    /// The least share of the calipers, in `[0, 1]`, that the fit must use. Below it the status
    /// is [`FitStatus::LowCoverage`] in place of [`FitStatus::Converged`]. A side of a rectangle
    /// and a side or an end of a slot, fitted alone, is held against its own calipers.
    ///
    /// Where a cover hides a part of the object, the calipers at its border find the cover, and
    /// the fewer good ones there are, the further these pull the fit. 0 accepts any share.
    pub min_share: f32,
    /// Edge extraction parameters.
    pub measure: MeasureConfig,
    /// Fitting parameters. A robust loss here is what makes a single bad
    /// caliper — a scratch, a highlight — not move the result.
    pub fit: FitConfig,
}

impl MetrologyObject {
    /// A sensible object for `shape`: 32 calipers, ±10 px search, ±5 px averaging, 3 px clear
    /// of corners, at least half of the calipers used.
    ///
    /// The calipers overlap on an outline shorter than 32 × 10 px, and the fit then states too
    /// small a covariance ([`Fit::covariance`]). Lower `n_calipers` or
    /// `caliper_half_width` when you read it.
    pub fn new(shape: MetrologyShape) -> Self {
        Self {
            shape,
            n_calipers: 32,
            caliper_half_len: 10.0,
            caliper_half_width: 5.0,
            corner_margin: 3.0,
            min_share: 0.5,
            // A caliper on a nominal edge should return that edge, not every
            // edge it crosses; `Strongest` is the sane default for a model
            // whose geometry is already approximately right.
            measure: MeasureConfig {
                select: EdgeSelect::Strongest,
                ..MeasureConfig::default()
            },
            fit: FitConfig::default(),
        }
    }
}

/// A set of nominal primitives measured together at a fixture pose.
///
/// This is the piece that turns detection into inspection: a `ShapeMatcher` says
/// *where the part is*, and its `ShapeMatch::reference_pose` is the fixture this model
/// is applied at. The objects are drawn once, in the image the part was taught from.
///
/// # Example
/// ```
/// use vision_metrology::measure::{
///     MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape,
/// };
/// use vision_metrology::{Image, Point2f, Similarity2f, Vec2f};
///
/// // A bright disc of radius 30 centred at (64, 64).
/// let (w, h) = (128usize, 128usize);
/// let data: Vec<u8> = (0..w * h)
///     .map(|i| {
///         let (x, y) = ((i % w) as f32 - 64.0, (i / w) as f32 - 64.0);
///         // Anti-aliased, so the true edge is exactly at r = 30.
///         let cover = (30.5 - (x * x + y * y).sqrt()).clamp(0.0, 1.0);
///         (20.0 + 180.0 * cover).round() as u8
///     })
///     .collect();
/// let img = Image::from_vec(w, h, data).unwrap();
///
/// let mut model = MetrologyModel::new();
/// model.add(MetrologyObject::new(MetrologyShape::Circle {
///     center: Point2f::new(64.0, 64.0),
///     radius: 30.0,
///     arc: None,
/// })).expect("an object that can be measured");
///
/// // Identity fixture: the model is already in image coordinates.
/// let results = model.apply(&img.as_view(), &Similarity2f::identity());
/// let MetrologyFit::Circle(fit) = &results[0].as_ref().expect("measured").fit else { panic!("a circle") };
/// assert!((fit.model.radius - 30.0).abs() < 0.05, "r = {}", fit.model.radius);
/// assert!(fit.rms < 0.05, "rms = {}", fit.rms);
/// ```
#[derive(Debug, Clone, Default)]
pub struct MetrologyModel {
    objects: Vec<MetrologyObject>,
    caliper: Option<Caliper>,
    points: Vec<Point2f>,
    /// Of each object at the last `apply`.
    below: Vec<Option<BelowThreshold>>,
}

impl MetrologyModel {
    /// An empty model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an object. Returns its index, which indexes into
    /// [`apply`](Self::apply)'s result.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for an object that no image can be measured with, and the model
    /// stays as it was: fewer calipers than its fit needs (2 for a line, 3 for a circle, 5 for an
    /// ellipse, 8 for a rectangle, 12 for a slot), a nominal shape or a caliper without a length, a side or an end that leaves no room between its
    /// corner margins, a `min_share` outside `[0, 1]`, and a caliper or fit setting that
    /// [`Caliper::set_config`] or [`fit_line`](crate::fit::fit_line) refuses.
    pub fn add(&mut self, object: MetrologyObject) -> Result<usize, Error> {
        object.fit.validate()?;
        let cal = self.caliper.get_or_insert_with(Caliper::idle);
        // The unit of the model is its own, and only the fixture says how many pixels it has. So
        // the calipers are checked at the scale that leaves them two samples to a side.
        let short = 2.0 * object.measure.profile.step / object.caliper_half_len;
        let scale = if short.is_normal() && short > 0.0 {
            short
        } else {
            1.0
        };
        let fixture = Similarity2f::new(Vec2f::zeros(), 0.0, scale);
        for placement in caliper_placements(&object, &fixture)? {
            cal.place(placement.into(), object.measure)?;
        }
        self.objects.push(object);
        Ok(self.objects.len() - 1)
    }

    /// Why the last [`apply`](Self::apply) found no edge of object `index`, when none of its
    /// calipers could have found one: see [`BelowThreshold`]. The error in its slot says only
    /// that there were too few points.
    pub fn below_threshold(&self, index: usize) -> Option<BelowThreshold> {
        self.below.get(index).copied().flatten()
    }

    /// The objects, in the order they will be measured.
    pub fn objects(&self) -> &[MetrologyObject] {
        &self.objects
    }

    /// Measure every object, with the model's nominal geometry mapped through
    /// `fixture`.
    ///
    /// `fixture` is normally `ShapeMatch::reference_pose` from a shape match. One entry per object, in
    /// [`objects`](Self::objects) order, so index `i` is always object `i` —
    /// there is no variant that drops the failures and renumbers the rest.
    /// An object that could not be measured names its [`Error`]:
    /// - [`Error::InsufficientData`] when too few calipers found an edge, and
    ///   [`below_threshold`](Self::below_threshold) then says whether any could have;
    /// - [`Error::Degenerate`] when the edges found do not determine the shape;
    /// - [`Error::InvalidConfig`] when `fixture` leaves it no place: a scale of 0, or one that
    ///   makes a caliper too long to sample.
    ///
    /// An object of which too few calipers found their edge is a result with
    /// [`FitStatus::LowCoverage`]: see [`MetrologyObject::min_share`].
    ///
    /// A rectangle or a slot of which some parts were found is a result, with
    /// [`FitStatus::Incomplete`] and the error of each missing part in its fit. It is an error
    /// only when no part was found.
    /// [`explain_model`](super::diagnostics::explain_model) says for each caliper why it found
    /// nothing.
    pub fn apply<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        fixture: &Similarity2f,
    ) -> Vec<Result<MetrologyResult, Error>> {
        let img = img.as_view();
        let objects = core::mem::take(&mut self.objects);
        let mut out = Vec::with_capacity(objects.len());
        let mut scale = ImageScale::default();
        self.below.clear();
        for obj in &objects {
            let mut below = AllBelow::default();
            let obj = on_image(obj, &img, &mut scale);
            out.push(self.measure_one(&img, fixture, &obj, &mut below));
            self.below.push(below.get());
        }
        self.objects = objects;
        out
    }

    fn measure_one<P: Pixel>(
        &mut self,
        img: &ImageView<'_, P>,
        fixture: &Similarity2f,
        obj: &MetrologyObject,
        below: &mut AllBelow,
    ) -> Result<MetrologyResult, Error> {
        let placements = caliper_placements(obj, fixture)?;
        let cal = self.caliper.get_or_insert_with(Caliper::idle);
        measure_placed(
            cal,
            obj,
            &placements,
            &mut self.points,
            below,
            |cal| match cal.measure(img) {
                Ok(&[e, ..]) => Some(e),
                _ => None,
            },
        )
    }
}

/// `obj` with its threshold as a number for `img`, measured once for all calipers.
pub(crate) fn on_image<P: Pixel>(
    obj: &MetrologyObject,
    img: &ImageView<'_, P>,
    scale: &mut ImageScale,
) -> MetrologyObject {
    let mut obj = *obj;
    obj.measure.threshold = Contrast::Raw(scale.slope(obj.measure.threshold, img, None));
    obj
}

/// Measure `obj` with `cal` at each of `placements`, in order, and fit the hits.
///
/// `probe` runs one measurement on the placed caliper and returns the edge it hit, if
/// any: the first edge `measure` returns. [`MetrologyModel::apply`] and
/// [`diagnostics::explain_model`](super::diagnostics::explain_model) both measure through
/// here, so the traced model fits exactly what the applied one does.
pub(crate) fn measure_placed(
    cal: &mut Caliper,
    obj: &MetrologyObject,
    placements: &[CaliperShape],
    points: &mut Vec<Point2f>,
    below: &mut AllBelow,
    mut probe: impl FnMut(&mut Caliper) -> Option<MeasureEdge>,
) -> Result<MetrologyResult, Error> {
    let mut hits: Vec<MeasureEdge> = Vec::new();
    points.clear();
    // Where the points of each part end.
    let shares = part_shares(obj);
    let mut ends = [0; PARTS];
    let mut calipers = placements.iter();
    for (share, end) in shares.into_iter().zip(&mut ends) {
        for &placement in calipers.by_ref().take(share) {
            cal.place(placement.into(), obj.measure)?;
            if let Some(e) = probe(cal) {
                points.push(e.p);
                hits.push(e);
            }
            below.add(cal);
        }
        *end = points.len();
    }
    let part = |k: usize| &points[if k == 0 { 0 } else { ends[k - 1] }..ends[k]];

    let fit = match obj.shape {
        MetrologyShape::Line { .. } => MetrologyFit::Line(fit_line(points, &obj.fit)?),
        MetrologyShape::Circle { .. } => MetrologyFit::Circle(fit_circle(points, &obj.fit)?),
        MetrologyShape::Ellipse { .. } => MetrologyFit::Ellipse(fit_ellipse(points, &obj.fit)?),
        MetrologyShape::Rectangle { .. } => {
            let fit = fit_rect([part(0), part(1), part(2), part(3)], &obj.fit)?;
            if let [Err(e), Err(_), Err(_), Err(_)] = &fit.sides {
                return Err(e.clone());
            }
            MetrologyFit::Rectangle(fit)
        }
        MetrologyShape::Slot { .. } => {
            let fit = fit_slot([part(0), part(1)], [part(2), part(3)], &obj.fit)?;
            if let ([Err(e), Err(_)], [Err(_), Err(_)]) = (&fit.sides, &fit.ends) {
                return Err(e.clone());
            }
            MetrologyFit::Slot(fit)
        }
    };
    let mut result = MetrologyResult {
        fit,
        hits,
        n_placed: placements.len(),
    };
    result.check_coverage(obj.min_share, shares);
    Ok(result)
}

/// Where one caliper of a [`MetrologyObject`] sits, once placed — either a
/// [`MeasureRect`] (lines and straight sides) or a [`MeasureRadial`] (circles, ellipses and
/// round ends).
///
/// This is exactly what [`MetrologyModel::apply`] hands a [`Caliper`] via
/// `set_rect`/`set_radial`; [`diagnostics::layout`](super::diagnostics::layout)
/// exposes the same values without measuring, for overlay drawing.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CaliperShape {
    /// A rectangular caliper — see [`MeasureRect`].
    Rect(MeasureRect),
    /// A radial caliper on a circle — see [`MeasureRadial`]. Note that
    /// `MeasureRadial::center` is the *circle's* centre, on an ellipse the centre of curvature, not the caliper's
    /// own position on the circle — the field name is inherited from the
    /// measurement geometry, not an overlay-box convention.
    Radial(MeasureRadial),
}

impl From<CaliperShape> for Placement {
    fn from(shape: CaliperShape) -> Self {
        match shape {
            CaliperShape::Rect(r) => Self::Rect(r),
            CaliperShape::Radial(r) => Self::Radial(r),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MetrologyFit, MetrologyModel, MetrologyObject, MetrologyShape};
    use crate::fit::{FitConfig, FitStatus};
    use crate::measure::diagnostics::layout;
    use crate::measure::{Derivative, Locate, MeasureConfig, ProfileConfig};
    use std::num::NonZeroUsize;
    use vm_primitives::{Error, Image, Point2f, Similarity2f, Vec2f, Vec2fExt};

    /// Taught once, measured wherever the part lands, at any scale: a disc of radius 20 at the
    /// origin and the near side of a slab at `x` 40 to 60. Pixels are covered linearly over one
    /// pixel at a boundary, so the edge lies on it in every direction.
    #[test]
    fn a_model_is_measured_where_the_fixture_puts_it() {
        let origin = Point2f::origin();
        let mut model = MetrologyModel::new();
        let circle = model
            .add(MetrologyObject::new(MetrologyShape::Circle {
                center: origin,
                radius: 20.0,
                arc: None,
            }))
            .expect("an object that can be measured");
        let line = model
            .add(MetrologyObject::new(MetrologyShape::Line {
                a: Point2f::new(40.0, -20.0),
                b: Point2f::new(40.0, 20.0),
            }))
            .expect("an object that can be measured");
        assert_eq!((circle, line), (0, 1));
        for (tx, ty, turn, scale) in [
            (90.0f32, 80.0f32, 0.0f32, 1.0f32),
            (90.3, 100.2, 0.9, 1.0),
            (80.0, 90.0, -0.4, 1.5),
        ] {
            let fixture = Similarity2f::new(Vec2f::new(tx, ty), turn, scale);
            let img = Image::from_fn(200, 200, |x, y| {
                let p = fixture.inverse() * Point2f::new(x as f32, y as f32);
                let slab = (p.x - 50.0).abs() - 10.0;
                let cover = 0.5 - scale * slab.min(p.coords.norm() - 20.0);
                (20.0 + 180.0 * cover.clamp(0.0, 1.0)).round() as u8
            });
            let got = model.apply(img.as_view(), &fixture);
            let [Ok(disc), Ok(side)] = &got[..] else {
                panic!("both are measured: {got:?}")
            };
            let (MetrologyFit::Circle(c), MetrologyFit::Line(l)) = (&disc.fit, &side.fit) else {
                panic!("a circle and a line")
            };
            let off = (c.model.center - fixture * origin).norm();
            let grown = (c.model.radius - 20.0 * scale).abs();
            assert!(
                off < 0.02 && grown < 0.03,
                "centre {off}, radius {grown} px off"
            );
            // The line's distance from the disc's centre, along its normal.
            let away = (l.model.p - fixture * origin)
                .dot(&l.model.dir.perp())
                .abs();
            assert!((away - 40.0 * scale).abs() < 0.03, "line {away} px away");
            assert!((l.model.dir.dot(&(fixture * Vec2f::x()))).abs() < 1e-3);
            for (r, rms, max_dev) in [(disc, c.rms, c.max_dev), (side, l.rms, l.max_dev)] {
                assert!(rms > 0.0 && rms < 0.04, "rms {rms}");
                assert!((r.rms() / rms - 1.0).abs() < 1e-5, "{} of {rms}", r.rms());
                assert_eq!((r.max_dev(), r.n_used(), r.hits.len()), (max_dev, 32, 32));
            }
        }
    }

    /// Two thirds of a bore under a cover: what is left still fits a circle, which is 0.2 px off
    /// in diameter with a small RMS. The result says how few calipers it rests on.
    #[test]
    fn a_fit_of_a_few_calipers_is_not_converged() {
        let truth = (Point2f::new(1080.3, 79.6), 42.25);
        let scene = |covered: f32| {
            Image::from_fn(1160, 160, |x, y| {
                let d = Point2f::new(x as f32, y as f32) - truth.0;
                let turn = d.y.atan2(d.x).rem_euclid(core::f32::consts::TAU);
                let bore = 20.0 + 180.0 * (truth.1 + 0.5 - d.norm()).clamp(0.0, 1.0);
                let noise = ((x * 7 + y * 13) % 11) as f32 * 0.6 - 3.0;
                (if turn < covered { 110.0 } else { bore } + noise).round() as u8
            })
        };
        let object = |min_share| MetrologyObject {
            min_share,
            ..MetrologyObject::new(MetrologyShape::Circle {
                center: Point2f::new(1080.0, 80.0),
                radius: 42.0,
                arc: None,
            })
        };
        for (degrees, min_share, want) in [
            (0.0_f32, 0.5, FitStatus::Converged),
            (120.0, 0.5, FitStatus::Converged),
            (120.0, 0.9, FitStatus::LowCoverage),
            (230.0, 0.5, FitStatus::LowCoverage),
            (230.0, 0.0, FitStatus::Converged),
        ] {
            let mut model = MetrologyModel::new();
            model.add(object(min_share)).expect("an object");
            let image = scene(degrees.to_radians());
            let mut got = model.apply(&image, &Similarity2f::identity());
            let got = got.remove(0).expect("a circle");
            let MetrologyFit::Circle(fit) = &got.fit else {
                panic!("a circle")
            };
            assert_eq!(got.n_placed, 32);
            assert_eq!(
                (got.status(), fit.status),
                (want, want),
                "{degrees}: {got:?}"
            );
        }
        // A side has calipers of its own: here 2 of 8 see the first one.
        let image = Image::from_fn(160, 160, |x, y| {
            let hidden = y < 40 && x > 62;
            let on = (40..120).contains(&x) && (40..120).contains(&y) && !hidden;
            if on || hidden { 200_u8 } else { 20 }
        });
        let mut model = MetrologyModel::new();
        let shape = MetrologyShape::Rectangle {
            center: Point2f::new(79.5, 79.5),
            half_size: Vec2f::new(40.0, 40.0),
            angle: 0.0,
        };
        model.add(MetrologyObject::new(shape)).expect("an object");
        let got = model.apply(&image, &Similarity2f::identity()).remove(0);
        let Ok(MetrologyFit::Rectangle(fit)) = got.map(|r| r.fit) else {
            panic!("a rectangle")
        };
        let of_sides = fit.sides.map(|s| s.expect("a side").status);
        let low = |s: &&FitStatus| **s == FitStatus::LowCoverage;
        assert_eq!(fit.rect.expect("a rectangle").status, FitStatus::Converged);
        assert_eq!(of_sides.iter().filter(low).count(), 1, "{of_sides:?}");
        for bad in [f32::NAN, -0.1, 1.1] {
            let got = MetrologyModel::new().add(object(bad));
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{bad}");
        }
    }

    /// A disc half outside the image. The clamped border has an edge where a caliper leaves the
    /// disc along it, which no fit may use, whichever way the edge is located.
    #[test]
    fn an_edge_outside_the_image_is_not_measured() {
        let center = Point2f::new(-20.0, 60.0);
        let image = Image::from_fn(100, 120, |x, y| {
            let r = (Point2f::new(x as f32, y as f32) - center).norm();
            (20.0 + 180.0 * (40.5 - r).clamp(0.0, 1.0)).round() as u8
        });
        let turned = |image: &Image<u8>| Image::from_fn(120, 100, |x, y| image.as_view().row(x)[y]);
        for (image, center) in [
            (turned(&image), Point2f::new(center.y, center.x)),
            (image, center),
        ] {
            for (locate, derivative) in [
                (Locate::default(), Derivative::default()),
                (Locate::default(), Derivative::Continuous),
                (
                    Locate::HalfContrast {
                        flank_near_px: 2.0,
                        flank_far_px: 5.0,
                        tol_px: 0.01,
                        max_iter: NonZeroUsize::new(5).unwrap(),
                        min_contrast: 20.0,
                    },
                    Derivative::default(),
                ),
                (
                    Locate::MidpointCrossing {
                        endpoint_samples: NonZeroUsize::new(3).unwrap(),
                        min_contrast: 20.0,
                    },
                    Derivative::default(),
                ),
            ] {
                let measure = MeasureConfig {
                    locate,
                    profile: ProfileConfig {
                        derivative,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut model = MetrologyModel::new();
                let object = MetrologyObject::new(MetrologyShape::Circle {
                    center,
                    radius: 40.0,
                    arc: None,
                });
                model.add(MetrologyObject { measure, ..object }).unwrap();
                let got = model.apply(&image, &Similarity2f::identity()).remove(0);
                let got = got.expect("a circle");
                let inside = |p: Point2f| p.x > -0.01 && p.y > -0.01;
                assert!(got.hits.iter().all(|e| inside(e.p)), "{locate:?}: {got:?}");
                assert_eq!((got.n_placed, got.status()), (32, FitStatus::LowCoverage));
                assert!(got.n_used() < 16);
            }
        }
    }

    /// An object that no image can be measured with is refused when it is added, and leaves the
    /// others alone; the unit of the model is no reason. One that a fixture leaves no place says so; it does not read as a missing
    /// part.
    #[test]
    fn an_object_without_a_place_is_a_config_error() {
        let center = Point2f::new(32.0, 32.0);
        let line = |b| MetrologyObject::new(MetrologyShape::Line { a: center, b });
        let circle = |radius, arc| {
            MetrologyObject::new(MetrologyShape::Circle {
                center,
                radius,
                arc,
            })
        };
        let sized = |half_len, half_width| MetrologyObject {
            caliper_half_len: half_len,
            caliper_half_width: half_width,
            ..circle(20.0, None)
        };
        let counted = |n_calipers| MetrologyObject {
            n_calipers,
            ..circle(20.0, None)
        };
        let objects = [
            counted(4),
            counted(1),
            sized(0.0, 5.0),
            sized(-10.0, 5.0),
            sized(f32::NAN, 5.0),
            sized(10.0, -5.0),
            circle(0.0, None),
            circle(-20.0, None),
            circle(20.0, Some((0.0, 0.0))),
            line(center),
            line(Point2f::new(f32::NAN, 32.0)),
            MetrologyObject {
                measure: MeasureConfig {
                    max_obliquity: f32::NAN,
                    ..MeasureConfig::default()
                },
                ..circle(20.0, None)
            },
            MetrologyObject {
                fit: FitConfig {
                    tol: f32::NAN,
                    ..FitConfig::default()
                },
                ..circle(20.0, None)
            },
            counted(5),
            counted(2),
            MetrologyObject {
                n_calipers: 4,
                ..MetrologyObject::new(MetrologyShape::Ellipse {
                    center,
                    semi_axes: Vec2f::new(20.0, 12.0),
                    angle: 0.0,
                })
            },
        ];
        let mut model = MetrologyModel::new();
        for (i, obj) in objects.into_iter().enumerate() {
            match (i, model.add(obj)) {
                (0, Ok(at)) => assert_eq!(at, 0),
                (13, Ok(at)) => assert_eq!(at, 1),
                (_, got) => assert!(matches!(got, Err(Error::InvalidConfig(_))), "object {i}"),
            }
        }
        for unit in [1e-9_f32, 1.0, 1e6] {
            let mut object = circle(20.0 / unit, None);
            object.caliper_half_len /= unit;
            object.caliper_half_width /= unit;
            assert_eq!(MetrologyModel::new().add(object), Ok(0), "{unit}");
        }
        let img = Image::<u8>::new_fill(64, 64, 0);
        for (scale, room) in [(0.5, true), (1.0, true), (2.0, true), (1e9, false)] {
            let fixture = Similarity2f::from_scaling(scale);
            let (placed, applied) = (layout(&model, &fixture), model.apply(&img, &fixture));
            assert_eq!((placed.len(), applied.len()), (2, 2));
            for (i, (placed, applied)) in placed.iter().zip(&applied).enumerate() {
                let calipers = placed.as_ref().expect("a place");
                let at = |k: usize| (calipers[k].object_index, calipers[k].caliper_index);
                let n = model.objects()[i].n_calipers;
                assert!(calipers.len() == n && (0..n).all(|k| at(k) == (i, k)));
                // Placed, and nothing to see, or a caliper too long to sample.
                let why = applied.as_ref().expect_err("an empty image");
                assert_eq!(
                    !matches!(why, Error::InvalidConfig(_)),
                    room,
                    "{scale}: {why}"
                );
            }
        }
    }
}
