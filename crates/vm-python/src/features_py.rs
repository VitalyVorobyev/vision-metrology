//! Python bindings for the features of one laser profile: pieces, steps, seams, corners,
//! extreme points and areas.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit::Fit;
use vision_metrology::profile as native;
use vision_metrology::{Circle2f, Line2f, Point2f, Point3f};

use crate::config::PieceConfig;
use crate::convert::Coords;
use crate::error::{ConfigError, value_error};
use crate::fit_py::{Circle, Line};
use crate::laser_profile_py::{LaserPlane, LaserProfile, tuple3, vec3};
use crate::relate_py::{Measured, MeasuredPoint};
use crate::repr::{PyRepr, class_repr, opt};

/// `(N, 3)` rows as points. NaN rows stay.
pub(crate) fn points3(array: &Coords<'_>, name: &str) -> PyResult<Vec<Point3f>> {
    let rows = array.rows::<3>(name)?;
    Ok(rows.into_iter().map(Point3f::from).collect())
}

/// The frame of a profile: an origin and the directions `across` and `up`.
#[pyclass(from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct ProfileFrame {
    inner: native::ProfileFrame,
}

#[pymethods]
impl ProfileFrame {
    #[new]
    fn new(
        origin: (f32, f32, f32),
        across: (f32, f32, f32),
        up: (f32, f32, f32),
    ) -> PyResult<Self> {
        native::ProfileFrame::new(Point3f::from(vec3(origin)), vec3(across), vec3(up))
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// The x and z axes of the frame of the points.
    #[staticmethod]
    fn xz() -> Self {
        Self {
            inner: native::ProfileFrame::xz(),
        }
    }

    /// The frame of a light sheet, for profiles in the camera frame.
    #[staticmethod]
    fn of_sheet(sheet: LaserPlane) -> PyResult<Self> {
        native::ProfileFrame::of_sheet(&sheet.inner)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    #[getter]
    fn origin(&self) -> (f32, f32, f32) {
        tuple3(self.inner.origin().coords)
    }

    #[getter]
    fn across(&self) -> (f32, f32, f32) {
        tuple3(self.inner.across())
    }

    #[getter]
    fn up(&self) -> (f32, f32, f32) {
        tuple3(self.inner.up())
    }

    fn __repr__(&self) -> String {
        format!(
            "ProfileFrame(origin={:?}, across={:?}, up={:?})",
            self.origin(),
            self.across(),
            self.up()
        )
    }
}

/// A piece of a profile in Python, with its fit as `$shape`.
macro_rules! piece_class {
    ($(#[$doc:meta])+ $name:ident($model:ty => $shape:ident)) => {
        $(#[$doc])+
        #[pyclass(skip_from_py_object)]
        #[derive(Debug, Clone)]
        pub struct $name {
            inner: native::Piece<$model>,
        }

        #[pymethods]
        impl $name {
            #[getter]
            fn fit(&self) -> Option<$shape> {
                self.inner.fit.as_ref().ok().cloned().map($shape::from)
            }

            #[getter]
            fn reject(&self) -> Option<&'static str> {
                self.inner.fit.as_ref().err().map(|why| why.as_str())
            }

            #[getter]
            fn n_points(&self) -> usize {
                self.inner.n_points
            }

            #[getter]
            fn longest_hole(&self) -> f64 {
                self.inner.longest_hole
            }

            #[getter]
            fn correlation(&self) -> Option<f64> {
                self.inner.correlation
            }

            fn __repr__(&self) -> String {
                format!(
                    "{}(reject={}, n_points={}, longest_hole={:.3}, correlation={})",
                    stringify!($name),
                    self.reject().map_or("None".into(), |why| format!("'{why}'")),
                    self.inner.n_points,
                    self.inner.longest_hole,
                    opt(&self.inner.correlation)
                )
            }
        }
    };
}

piece_class! {
    /// A straight piece of a profile.
    LinePiece(Line2f => Line)
}
piece_class! {
    /// A round piece of a profile.
    CirclePiece(Circle2f => Circle)
}

/// The step from one straight piece to another.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct Step {
    pub height: Option<Measured>,
    pub angle: Measured,
    pub reject: Option<String>,
}

class_repr!(Step(height, angle, reject));

#[pymethods]
impl Step {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl From<native::Step> for Step {
    fn from(s: native::Step) -> Self {
        Self {
            height: s.height.ok().map(Measured::from),
            angle: s.angle.into(),
            reject: s.height.err().map(|why| why.as_str().into()),
        }
    }
}

/// Two straight pieces and the corner between them.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Corner {
    pub point: MeasuredPoint,
    pub angle: Measured,
}

class_repr!(Corner(point, angle));

#[pymethods]
impl Corner {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// Gap and flush of two sheets.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct Seam {
    pub gap: Option<Measured>,
    pub flush: Step,
    pub reject: Option<String>,
}

class_repr!(Seam(gap, flush, reject));

#[pymethods]
impl Seam {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// The edge of a sheet: a fitted circle or a point.
#[derive(FromPyObject)]
enum EdgeArg<'py> {
    Round(PyRef<'py, Circle>),
    Point(PyRef<'py, MeasuredPoint>),
}

/// One side of a `seam`.
#[pyclass(skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct Sheet {
    inner: native::Sheet,
}

#[pymethods]
impl Sheet {
    #[new]
    fn new(face: &Line, edge: EdgeArg<'_>) -> Self {
        let edge = match edge {
            EdgeArg::Round(c) => native::SheetEdge::Round(c.fit.clone()),
            EdgeArg::Point(p) => native::SheetEdge::Point(p.inner),
        };
        let face: Fit<Line2f> = face.fit.clone();
        Self {
            inner: native::Sheet { face, edge },
        }
    }

    fn __repr__(&self) -> String {
        let p = self.inner.face.model.p;
        let edge = match &self.inner.edge {
            native::SheetEdge::Round(c) => format!("a circle of radius {:.3}", c.model.radius),
            native::SheetEdge::Point(p) => format!("a point at ({:.3}, {:.3})", p.x, p.y),
        };
        format!(
            "<Sheet: face through ({:.3}, {:.3}), edge {edge}>",
            p.x, p.y
        )
    }
}

/// The highest or the lowest point of a profile.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct Extremum {
    pub point: Option<(f32, f32)>,
    pub height: Option<Measured>,
    pub reject: Option<String>,
}

class_repr!(Extremum(point, height, reject));

#[pymethods]
impl Extremum {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// The area between a profile and a line.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Area {
    pub above: Measured,
    pub below: Measured,
    pub net: Measured,
    pub length: f64,
    pub missing: f64,
}

class_repr!(Area(above, below, net, length, missing));

#[pymethods]
impl Area {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// A laser profile in two dimensions.
#[pyclass(frozen, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct Profile {
    inner: native::Profile,
}

#[pymethods]
impl Profile {
    #[new]
    fn new(py: Python<'_>, points: Coords<'_>) -> PyResult<Self> {
        let points = points.points("points")?;
        let inner = py.detach(|| native::Profile::new(points.into_iter().map(Some).collect()));
        Ok(Self { inner })
    }

    /// The profile of a lifted stripe, in `frame`, the x and z axes by default.
    #[staticmethod]
    #[pyo3(signature = (laser, frame=None))]
    fn from_laser(laser: PyRef<'_, LaserProfile>, frame: Option<ProfileFrame>) -> Self {
        let frame = frame.map_or_else(native::ProfileFrame::xz, |f| f.inner);
        Self {
            inner: native::Profile::from_laser(&laser.inner, &frame),
        }
    }

    /// The profile of points in space, one row per scan line, NaN where there is none.
    #[staticmethod]
    #[pyo3(signature = (points, frame=None))]
    fn from_points(
        py: Python<'_>,
        points: Coords<'_>,
        frame: Option<ProfileFrame>,
    ) -> PyResult<Self> {
        let points = points3(&points, "points")?;
        let frame = frame.map_or_else(native::ProfileFrame::xz, |f| f.inner);
        let inner =
            py.detach(|| native::Profile::from_points(points.into_iter().map(Some), &frame));
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.points().len()
    }

    /// `(N, 2)` points, NaN rows where there is none.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let missing = Point2f::new(f32::NAN, f32::NAN);
        let points = self.inner.points();
        Array2::from_shape_fn((points.len(), 2), |(i, k)| {
            points[i].unwrap_or(missing).coords[k]
        })
        .into_pyarray(py)
    }

    #[pyo3(signature = (range, config=None))]
    fn line(
        &self,
        py: Python<'_>,
        range: (f32, f32),
        config: Option<PieceConfig>,
    ) -> PyResult<LinePiece> {
        let cfg = config.unwrap_or_default().to_native()?;
        py.detach(|| self.inner.line(range.0..range.1, &cfg))
            .map(|inner| LinePiece { inner })
            .map_err(value_error)
    }

    #[pyo3(signature = (range, config=None))]
    fn circle(
        &self,
        py: Python<'_>,
        range: (f32, f32),
        config: Option<PieceConfig>,
    ) -> PyResult<CirclePiece> {
        let cfg = config.unwrap_or_default().to_native()?;
        py.detach(|| self.inner.circle(range.0..range.1, &cfg))
            .map(|inner| CirclePiece { inner })
            .map_err(value_error)
    }

    #[pyo3(signature = (range, extreme, width, datum=None))]
    fn extremum(
        &self,
        py: Python<'_>,
        range: (f32, f32),
        extreme: &str,
        width: f32,
        datum: Option<PyRef<'_, Line>>,
    ) -> PyResult<Extremum> {
        let extreme = match extreme {
            "highest" => native::Extreme::Highest,
            "lowest" => native::Extreme::Lowest,
            other => {
                return Err(ConfigError::new_err(format!(
                    "unknown extreme '{other}'; expected 'highest' or 'lowest'"
                )));
            }
        };
        let datum = datum.map(|d| d.fit.clone());
        let found = py
            .detach(|| (self.inner).extremum(range.0..range.1, extreme, datum.as_ref(), width))
            .map_err(value_error)?;
        Ok(match found {
            Ok(e) => Extremum {
                point: Some((e.point.x, e.point.y)),
                height: Some(e.height.into()),
                reject: None,
            },
            Err(why) => Extremum {
                point: None,
                height: None,
                reject: Some(why.as_str().into()),
            },
        })
    }

    fn area(
        &self,
        py: Python<'_>,
        range: (f32, f32),
        datum: &Line,
        max_hole: f32,
    ) -> PyResult<Area> {
        let datum = datum.fit.clone();
        let a = py
            .detach(|| self.inner.area(range.0..range.1, &datum, max_hole))
            .map_err(value_error)?;
        Ok(Area {
            above: a.above.into(),
            below: a.below.into(),
            net: a.net.into(),
            length: a.length,
            missing: a.missing,
        })
    }

    fn end_of_face(
        &self,
        py: Python<'_>,
        face: &Line,
        end: &str,
        drop: f32,
    ) -> PyResult<Option<MeasuredPoint>> {
        let end = match end {
            "left" => native::FaceEnd::Left,
            "right" => native::FaceEnd::Right,
            other => {
                return Err(ConfigError::new_err(format!(
                    "unknown end '{other}'; expected 'left' or 'right'"
                )));
            }
        };
        let face = face.fit.clone();
        py.detach(|| self.inner.end_of_face(&face, end, drop))
            .map(|p| p.map(|inner| MeasuredPoint { inner }))
            .map_err(value_error)
    }

    fn __repr__(&self) -> String {
        let points = self.inner.points();
        let n = points.iter().flatten().count();
        format!("<Profile: {n} points on {} scan lines>", points.len())
    }
}

/// The step from the piece `datum` to the piece `other`.
#[pyfunction]
fn step(datum: &Line, other: &Line, max_angle: f64) -> PyResult<Step> {
    native::step(&datum.fit, &other.fit, max_angle)
        .map(Step::from)
        .map_err(value_error)
}

/// The corner of two straight pieces.
#[pyfunction]
fn corner(a: &Line, b: &Line) -> Option<Corner> {
    native::corner(&a.fit, &b.fit).map(|c| Corner {
        point: MeasuredPoint { inner: c.point },
        angle: c.angle.into(),
    })
}

/// Gap and flush between two sheets.
#[pyfunction]
fn seam(datum: &Sheet, other: &Sheet, max_angle: f64) -> PyResult<Seam> {
    let s = native::seam(&datum.inner, &other.inner, max_angle).map_err(value_error)?;
    Ok(Seam {
        gap: s.gap.ok().map(Measured::from),
        flush: s.flush.into(),
        reject: s.gap.err().map(|why| why.as_str().into()),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PieceConfig>()?;
    m.add_class::<ProfileFrame>()?;
    m.add_class::<Profile>()?;
    m.add_class::<LinePiece>()?;
    m.add_class::<CirclePiece>()?;
    m.add_class::<Step>()?;
    m.add_class::<Corner>()?;
    m.add_class::<Seam>()?;
    m.add_class::<Sheet>()?;
    m.add_class::<Extremum>()?;
    m.add_class::<Area>()?;
    m.add_function(wrap_pyfunction!(step, m)?)?;
    m.add_function(wrap_pyfunction!(corner, m)?)?;
    m.add_function(wrap_pyfunction!(seam, m)?)?;
    Ok(())
}
