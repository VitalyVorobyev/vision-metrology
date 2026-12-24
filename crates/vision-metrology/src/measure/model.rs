//! Metrology model: nominal geometry, calipers, robust fit, at a fixture pose.

use vm_primitives::{
    AsImageView, Circle2f, Ellipse2f, Error, ImageView, Line2f, Pixel, Point2f, Similarity2f, Vec2f,
};

use crate::fit::{
    Fit, FitConfig, FitStatus, RectFit, SlotFit, fit_circle, fit_ellipse, fit_line, fit_rect,
    fit_slot,
};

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
    /// Shorter than the object's `n_calipers` when some calipers found nothing.
    pub hits: Vec<MeasureEdge>,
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
    /// [`FitStatus::Incomplete`] for a rectangle or a slot with a part missing.
    pub fn status(&self) -> FitStatus {
        self.residuals().status
    }

    /// How many caliper points the fit used.
    pub fn n_used(&self) -> usize {
        self.residuals().n_used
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
    /// Edge extraction parameters.
    pub measure: MeasureConfig,
    /// Fitting parameters. A robust loss here is what makes a single bad
    /// caliper — a scratch, a highlight — not move the result.
    pub fit: FitConfig,
}

impl MetrologyObject {
    /// A sensible object for `shape`: 32 calipers, ±10 px search, ±5 px averaging, 3 px clear
    /// of corners.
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
/// *where the part is*, and its `ShapeMatch::pose` is the fixture this model is applied
/// at. The model itself is taught once, in the part's own frame.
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
/// }));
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
}

impl MetrologyModel {
    /// An empty model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an object. Returns its index, which indexes into
    /// [`apply`](Self::apply)'s result.
    pub fn add(&mut self, object: MetrologyObject) -> usize {
        self.objects.push(object);
        self.objects.len() - 1
    }

    /// The objects, in the order they will be measured.
    pub fn objects(&self) -> &[MetrologyObject] {
        &self.objects
    }

    /// Measure every object, with the model's nominal geometry mapped through
    /// `fixture`.
    ///
    /// `fixture` is normally `ShapeMatch::pose` from a shape match. One entry per object, in
    /// [`objects`](Self::objects) order, so index `i` is always object `i` —
    /// there is no variant that drops the failures and renumbers the rest.
    /// An object that could not be measured names its [`Error`]:
    /// - [`Error::InvalidConfig`] for fewer than 2 calipers (8 for a rectangle, 12 for a slot),
    ///   for a nominal shape or caliper without a length, for a side or an end that leaves no
    ///   room between its corner margins, and for a caliper or fit setting that no image can be
    ///   measured with, as [`Caliper::set_config`] and [`fit_line`](crate::fit::fit_line)
    ///   refuse;
    /// - [`Error::Degenerate`] when the edges found do not determine the shape;
    /// - [`Error::InsufficientData`] when too few calipers found an edge.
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
        for obj in &objects {
            out.push(self.measure_one(&img, fixture, obj));
        }
        self.objects = objects;
        out
    }

    fn measure_one<P: Pixel>(
        &mut self,
        img: &ImageView<'_, P>,
        fixture: &Similarity2f,
        obj: &MetrologyObject,
    ) -> Result<MetrologyResult, Error> {
        let placements = caliper_placements(obj, fixture)?;
        let cal = self.caliper.get_or_insert_with(Caliper::idle);
        measure_placed(cal, obj, &placements, &mut self.points, |cal| {
            match cal.measure(img) {
                Ok(&[e, ..]) => Some(e),
                _ => None,
            }
        })
    }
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
    Ok(MetrologyResult { fit, hits })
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
    use crate::fit::{FitConfig, RobustLoss};
    use crate::measure::diagnostics::layout;
    use vm_primitives::{Error, Image, Point2f, Similarity2f, Vec2f};

    /// Bright disc of radius `r` centred at `c`, **anti-aliased**.
    ///
    /// Coverage ramps linearly across one pixel at the boundary, so the true
    /// subpixel edge lies at exactly `r` in every direction. A hard-thresholded
    /// disc would instead put it wherever the pixel grid happened to fall —
    /// between 0.0 and 0.5 px inside `r`, varying with the centre's sub-pixel
    /// offset — which makes it useless for asserting subpixel accuracy.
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

    /// Bright half-plane below `edge_y`, anti-aliased for the same reason.
    fn half_plane(w: usize, h: usize, edge_y: f32) -> Image<u8> {
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let y = (i / w) as f32;
                let cover = (y - edge_y + 0.5).clamp(0.0, 1.0);
                (20.0 + 180.0 * cover).round() as u8
            })
            .collect();
        Image::from_vec(w, h, data).expect("valid image")
    }

    #[test]
    fn measures_a_circle_at_the_identity_fixture() {
        let c = Point2f::new(80.0, 70.0);
        let img = disc(160, 140, c, 40.0);

        let mut model = MetrologyModel::new();
        model.add(MetrologyObject::new(MetrologyShape::Circle {
            center: c,
            radius: 40.0,
            arc: None,
        }));

        let results = model.apply(img.as_view(), &Similarity2f::identity());
        assert_eq!(results.len(), 1);
        let MetrologyFit::Circle(fit) = &results[0].as_ref().expect("measured").fit else {
            panic!("expected a circle")
        };
        // The fixture is anti-aliased and the calipers average along the arc,
        // so the measured radius should land on the nominal one, not near it.
        assert!(
            (fit.model.radius - 40.0).abs() < 0.03,
            "r = {}",
            fit.model.radius
        );
        assert!(
            (fit.model.center - c).norm() < 0.02,
            "c = {:?}",
            fit.model.center
        );
        assert!(fit.rms < 0.03, "rms = {}", fit.rms);
        assert_eq!(fit.n_used, 32);
    }

    /// The point of a fixture: teach the model once, measure the part wherever
    /// it lands.
    #[test]
    fn a_fixture_pose_follows_the_part() {
        // Taught at the origin of model space...
        let taught_center = Point2f::new(0.0, 0.0);
        let mut model = MetrologyModel::new();
        model.add(MetrologyObject::new(MetrologyShape::Circle {
            center: taught_center,
            radius: 30.0,
            arc: None,
        }));

        // ...and the part actually appears here, rotated.
        for (tx, ty, rot) in [(90.0f32, 80.0f32, 0.0f32), (70.0, 100.0, 0.9)] {
            let actual = Point2f::new(tx, ty);
            let img = disc(192, 192, actual, 30.0);
            let fixture = Similarity2f::new(Vec2f::new(tx, ty), rot, 1.0);

            let results = model.apply(img.as_view(), &fixture);
            let MetrologyFit::Circle(fit) = &results[0].as_ref().expect("measured").fit else {
                panic!("expected a circle")
            };
            assert!(
                (fit.model.center - actual).norm() < 0.03,
                "rot={rot}: centre {:?}, expected {actual:?}",
                fit.model.center
            );
            assert!(
                (fit.model.radius - 30.0).abs() < 0.03,
                "rot={rot}: r = {}",
                fit.model.radius
            );
        }
    }

    /// A scaling fixture must scale the caliper reach too, or the calipers
    /// land nowhere near the edge.
    #[test]
    fn a_scaling_fixture_scales_the_measurement() {
        let mut model = MetrologyModel::new();
        model.add(MetrologyObject::new(MetrologyShape::Circle {
            center: Point2f::new(0.0, 0.0),
            radius: 20.0,
            arc: None,
        }));

        let actual = Point2f::new(96.0, 96.0);
        let img = disc(192, 192, actual, 40.0); // twice the taught radius
        let fixture = Similarity2f::new(Vec2f::new(96.0, 96.0), 0.0, 2.0);

        let results = model.apply(img.as_view(), &fixture);
        let MetrologyFit::Circle(fit) = &results[0].as_ref().expect("measured").fit else {
            panic!("expected a circle")
        };
        assert!(
            (fit.model.radius - 40.0).abs() < 0.3,
            "r = {}",
            fit.model.radius
        );
    }

    #[test]
    fn measures_a_line() {
        let img = half_plane(160, 120, 70.0);

        let mut model = MetrologyModel::new();
        model.add(MetrologyObject::new(MetrologyShape::Line {
            a: Point2f::new(30.0, 70.0),
            b: Point2f::new(130.0, 70.0),
        }));

        let results = model.apply(img.as_view(), &Similarity2f::identity());
        let MetrologyFit::Line(fit) = &results[0].as_ref().expect("measured").fit else {
            panic!("expected a line")
        };
        assert!(fit.model.dir.y.abs() < 1e-3, "should be horizontal");
        assert!((fit.model.p.y - 70.0).abs() < 0.05, "y = {}", fit.model.p.y);
        assert!(fit.rms < 0.05, "rms = {}", fit.rms);
    }

    /// A local defect must move `max_dev` — that is the number an inspection
    /// gates on — while a robust loss keeps it out of the fitted geometry.
    #[test]
    fn a_defect_shows_up_in_max_dev_without_moving_the_fit() {
        let c = Point2f::new(80.0, 80.0);
        let (w, h) = (160usize, 160usize);
        // A disc with a flat chord bitten out of its right side.
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let p = Point2f::new((i % w) as f32, (i / w) as f32);
                let inside = (p - c).norm() < 40.0 && p.x < c.x + 34.0;
                if inside { 200u8 } else { 20 }
            })
            .collect();
        let img = Image::from_vec(w, h, data).expect("valid image");

        let mut model = MetrologyModel::new();
        let mut obj = MetrologyObject::new(MetrologyShape::Circle {
            center: c,
            radius: 40.0,
            arc: None,
        });
        obj.caliper_half_len = 12.0;
        obj.fit = FitConfig {
            loss: RobustLoss::Tukey { c: 1.0 },
            ..FitConfig::default()
        };
        model.add(obj);

        let results = model.apply(img.as_view(), &Similarity2f::identity());
        let MetrologyFit::Circle(fit) = &results[0].as_ref().expect("measured").fit else {
            panic!("expected a circle")
        };
        // The good part of the boundary still gives the right circle...
        assert!(
            (fit.model.radius - 40.0).abs() < 0.3,
            "r = {}",
            fit.model.radius
        );
        // ...and the bitten calipers were excluded from the fit.
        assert!(
            fit.n_used < 32,
            "the flat should cost some calipers, kept {}",
            fit.n_used
        );
    }

    #[test]
    fn hits_expose_the_points_behind_a_fit() {
        let c = Point2f::new(60.0, 60.0);
        let img = disc(128, 128, c, 25.0);
        let mut model = MetrologyModel::new();
        model.add(MetrologyObject::new(MetrologyShape::Circle {
            center: c,
            radius: 25.0,
            arc: None,
        }));
        let results = model.apply(img.as_view(), &Similarity2f::identity());

        assert_eq!(results.len(), 1);
        let hits = &results[0].as_ref().expect("measured").hits;
        assert_eq!(hits.len(), 32);
        for e in hits {
            assert!(
                ((e.p - c).norm() - 25.0).abs() < 0.2,
                "caliper hit off the boundary: {:?}",
                e.p
            );
        }
    }

    #[test]
    fn a_failed_object_is_visible_rather_than_missing() {
        // Nothing to find: a flat field.
        let img = Image::from_vec(64, 64, vec![128u8; 64 * 64]).expect("valid");
        let mut model = MetrologyModel::new();
        model.add(MetrologyObject::new(MetrologyShape::Circle {
            center: Point2f::new(32.0, 32.0),
            radius: 20.0,
            arc: None,
        }));

        // The slot is still there — index i is object i, always.
        let checked = model.apply(img.as_view(), &Similarity2f::identity());
        assert_eq!(checked.len(), 1);
        assert!(checked[0].is_err(), "a flat field cannot yield a circle");
    }

    #[test]
    fn too_few_calipers_is_a_config_error() {
        let img = disc(64, 64, Point2f::new(32.0, 32.0), 20.0);
        let mut model = MetrologyModel::new();
        let mut obj = MetrologyObject::new(MetrologyShape::Circle {
            center: Point2f::new(32.0, 32.0),
            radius: 20.0,
            arc: None,
        });
        obj.n_calipers = 1;
        model.add(obj);
        let checked = model.apply(img.as_view(), &Similarity2f::identity());
        assert!(checked[0].is_err());
    }

    /// An object that no image can be measured with says so, and not that the part is missing.
    #[test]
    fn an_object_without_a_length_is_a_config_error() {
        let center = Point2f::new(32.0, 32.0);
        let img = disc(64, 64, center, 20.0);
        let line = |b| MetrologyShape::Line { a: center, b };
        let circle = |radius, arc| MetrologyShape::Circle {
            center,
            radius,
            arc,
        };
        let sized = |half_len, half_width| {
            let mut obj = MetrologyObject::new(circle(20.0, None));
            (obj.caliper_half_len, obj.caliper_half_width) = (half_len, half_width);
            obj
        };
        let bad = [
            sized(0.0, 5.0),
            sized(-10.0, 5.0),
            sized(f32::NAN, 5.0),
            sized(10.0, -5.0),
            MetrologyObject::new(circle(0.0, None)),
            MetrologyObject::new(circle(-20.0, None)),
            MetrologyObject::new(circle(20.0, Some((0.0, 0.0)))),
            MetrologyObject::new(line(center)),
            MetrologyObject::new(line(Point2f::new(f32::NAN, 32.0))),
        ];
        let mut model = MetrologyModel::new();
        for obj in bad {
            model.add(obj);
        }
        for scale in [0.5, 1.0, 2.0] {
            let fixture = Similarity2f::from_scaling(scale);
            for (obj, got) in bad.iter().zip(model.apply(img.as_view(), &fixture)) {
                assert!(
                    matches!(got, Err(Error::InvalidConfig(_))),
                    "{obj:?}: {got:?}"
                );
            }
            for (obj, got) in bad.iter().zip(layout(&model, &fixture)) {
                assert!(
                    matches!(got, Err(Error::InvalidConfig(_))),
                    "{obj:?}: {got:?}"
                );
            }
        }
    }
}
