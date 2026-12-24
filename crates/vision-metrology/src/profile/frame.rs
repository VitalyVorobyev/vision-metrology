//! The 2-D frame of a profile.

use vm_primitives::{Error, Point2f, Point3f, Vec3f};

/// The frame that a [`Profile`](super::Profile) lies in: an origin, the direction `across`, which
/// is its first coordinate, and the direction `up`, its second one. Heights are measured along
/// `up`.
///
/// It has the units and the frame of the 3-D points that it is applied to, usually millimetres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileFrame {
    origin: Point3f,
    across: Vec3f,
    up: Vec3f,
}

impl ProfileFrame {
    /// The frame at `origin` with the directions `across` and `up`, of any length.
    ///
    /// `up` is kept, and `across` is turned square to it in their common plane.
    ///
    /// # Errors
    /// [`Error::Degenerate`] for a number that is not finite, a direction without a length, or
    /// directions less than 5° apart.
    pub fn new(origin: Point3f, across: Vec3f, up: Vec3f) -> Result<Self, Error> {
        let finite = |v: &Vec3f| v.iter().all(|c| c.is_finite());
        if !(finite(&origin.coords) && finite(&across) && finite(&up)) {
            return Err(Error::Degenerate("profile frame: not finite"));
        }
        let (a, u) = (across.cast::<f64>(), up.cast::<f64>());
        let (na, nu) = (a.norm(), u.norm());
        if na == 0.0 || nu == 0.0 {
            return Err(Error::Degenerate(
                "profile frame: a direction has no length",
            ));
        }
        let (a, u) = (a / na, u / nu);
        let square = a - u * a.dot(&u);
        // The sine of the angle between them.
        if square.norm() < 5f64.to_radians().sin() {
            return Err(Error::Degenerate(
                "profile frame: across and up have the same direction",
            ));
        }
        Ok(Self {
            origin,
            across: square.normalize().cast(),
            up: u.cast(),
        })
    }

    /// The `x` and `z` axes of the frame of the points, as for profiles in the frame of a table
    /// with `z` up and the feed along `y`.
    pub fn xz() -> Self {
        Self {
            origin: Point3f::origin(),
            across: Vec3f::x(),
            up: Vec3f::z(),
        }
    }

    /// The frame of a light sheet, for profiles in the camera frame.
    ///
    /// `up` points towards the camera: against the optical axis, laid into the sheet. `across` is
    /// `up × n` with the [normal](crate::metric::LaserPlane::normal) `n` of the sheet, so the
    /// camera sees the profile with `across` to the left when `up` is up. The origin is the point
    /// of the sheet nearest to the camera, so heights are negative and as large as the working
    /// distance. A step and a gap do not depend on it.
    ///
    /// # Errors
    /// [`Error::Degenerate`] when the sheet is less than 5° from square to the optical axis.
    #[cfg(feature = "metric")]
    pub fn of_sheet(sheet: &crate::metric::LaserPlane) -> Result<Self, Error> {
        let n = sheet.normal();
        let towards = -Vec3f::z();
        let up = towards - n * n.dot(&towards);
        if f64::from(up.norm()) < 5f64.to_radians().sin() {
            return Err(Error::Degenerate(
                "profile frame: the sheet is square to the optical axis",
            ));
        }
        Self::new(Point3f::from(-n * sheet.offset()), up.cross(&n), up)
    }

    /// Where the frame begins.
    pub fn origin(&self) -> Point3f {
        self.origin
    }

    /// Unit vector of the first coordinate.
    pub fn across(&self) -> Vec3f {
        self.across
    }

    /// Unit vector of the second coordinate, square to [`across`](Self::across).
    pub fn up(&self) -> Vec3f {
        self.up
    }

    /// The coordinates of `p` along `across` and `up`. What lies square to both is dropped.
    pub fn project(&self, p: Point3f) -> Point2f {
        let d = p.coords.cast::<f64>() - self.origin.coords.cast::<f64>();
        Point2f::new(
            d.dot(&self.across.cast()) as f32,
            d.dot(&self.up.cast()) as f32,
        )
    }
}
