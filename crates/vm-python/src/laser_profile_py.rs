//! Python bindings for laser profiles (`metric::LaserPlane`, `laser_line_to_profile`) and
//! the ray primitives under them (`pixel_to_ray`, `ray_plane_intersect`).
//!
//! The Rust config `LaserProfileConfig` has one field, so Python takes it as the
//! `min_incidence_deg` keyword. The profile comes back as arrays, one row per sample, with
//! NaN rows and a reason string where a sample was rejected.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, ndarray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::metric::{
    CameraModel as NativeCameraModel, LaserPlane as NativeLaserPlane,
    LaserProfile as NativeProfile, LaserProfileConfig, LaserProfileReject, Plane3 as NativePlane3,
};
use vision_metrology::{Point2f, Point3f, Vec3f};

use crate::laser_py::LaserLine;
use crate::metric_py::{CameraModel, Plane3, pose_from_numpy};

/// A laser light sheet `n . X + d = 0` in the camera frame, millimetres. Construction
/// normalises `n` and turns it to point at the camera (`d > 0`).
#[pyclass(from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct LaserPlane {
    inner: NativeLaserPlane,
}

fn tuple3(v: Vec3f) -> (f32, f32, f32) {
    (v.x, v.y, v.z)
}

fn vec3(t: (f32, f32, f32)) -> Vec3f {
    Vec3f::new(t.0, t.1, t.2)
}

#[pymethods]
impl LaserPlane {
    #[new]
    fn new(n: (f32, f32, f32), d: f32) -> PyResult<Self> {
        NativeLaserPlane::new(vec3(n), d)
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(format!("LaserPlane: {e}")))
    }

    /// The sheet through `point` with normal `normal`, camera frame, mm.
    #[staticmethod]
    fn from_point_normal(point: (f32, f32, f32), normal: (f32, f32, f32)) -> PyResult<Self> {
        NativeLaserPlane::from_point_normal(Point3f::new(point.0, point.1, point.2), vec3(normal))
            .map(|inner| Self { inner })
            .map_err(|e| PyValueError::new_err(format!("LaserPlane: {e}")))
    }

    /// Unit normal, pointing from the sheet towards the camera.
    #[getter]
    fn normal(&self) -> (f32, f32, f32) {
        tuple3(self.inner.normal())
    }

    /// The camera centre's distance from the sheet, mm (`d > 0`).
    #[getter]
    fn offset(&self) -> f32 {
        self.inner.offset()
    }

    /// The same plane as a `Plane3` in the camera frame.
    fn as_plane3(&self) -> Plane3 {
        self.inner.as_plane3().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "LaserPlane(normal={:?}, offset={:.3})",
            self.normal(),
            self.offset()
        )
    }
}

/// A laser stripe in millimetres: one row per `LaserLine` sample, in sample order.
#[pyclass]
pub struct LaserProfile {
    inner: NativeProfile,
}

fn reject_str(r: LaserProfileReject) -> &'static str {
    match r {
        LaserProfileReject::InvalidSample => "invalid_sample",
        LaserProfileReject::GrazingRay => "grazing_ray",
        LaserProfileReject::BehindCamera => "behind_camera",
        _ => "other",
    }
}

impl LaserProfile {
    /// One `f64` column per sample, NaN where rejected.
    fn column<'py>(
        &self,
        py: Python<'py>,
        f: impl Fn(&vision_metrology::metric::LaserProfilePoint) -> f32,
    ) -> Bound<'py, PyArray1<f64>> {
        let v: Vec<f64> = self
            .inner
            .samples()
            .iter()
            .map(|s| s.outcome.as_ref().map_or(f64::NAN, |h| f(h) as f64))
            .collect();
        v.into_pyarray(py)
    }
}

fn rows3<'py>(
    py: Python<'py>,
    pts: impl ExactSizeIterator<Item = [f64; 3]>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = pts.len();
    let flat: Vec<f64> = pts.flatten().collect();
    let arr = ndarray::Array2::from_shape_vec((n, 3), flat)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py))
}

#[pymethods]
impl LaserProfile {
    fn __len__(&self) -> usize {
        self.inner.samples().len()
    }

    /// `(N,)` scan indices, in sample order.
    #[getter]
    fn scan_i<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let v: Vec<u64> = self
            .inner
            .samples()
            .iter()
            .map(|s| s.scan_i as u64)
            .collect();
        v.into_pyarray(py)
    }

    /// `(N, 3)` points in mm, NaN rows where rejected.
    #[getter]
    fn xyz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows3(
            py,
            self.inner.samples().iter().map(|s| match &s.outcome {
                Ok(h) => [h.point.x as f64, h.point.y as f64, h.point.z as f64],
                Err(_) => [f64::NAN; 3],
            }),
        )
    }

    /// `(N,)` extractor scores, NaN where rejected.
    #[getter]
    fn score<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.column(py, |h| h.score)
    }

    /// `(N,)` extractor stripe widths in pixels, NaN where rejected.
    #[getter]
    fn width<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.column(py, |h| h.width)
    }

    /// `(N,)` millimetres of 3-D displacement per pixel of stripe-centre error along the
    /// scan direction, NaN where rejected.
    #[getter]
    fn mm_per_px<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.column(py, |h| h.mm_per_px)
    }

    /// Per sample: `None` for a lifted point, else `"invalid_sample"`, `"grazing_ray"` or
    /// `"behind_camera"`.
    #[getter]
    fn reject(&self) -> Vec<Option<&'static str>> {
        self.inner
            .samples()
            .iter()
            .map(|s| s.outcome.err().map(reject_str))
            .collect()
    }

    /// `(M, 3)` lifted points only, in sample order.
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows3(
            py,
            self.inner
                .points()
                .iter()
                .map(|p| [p.x as f64, p.y as f64, p.z as f64]),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "LaserProfile(samples={}, points={})",
            self.inner.samples().len(),
            self.inner.points().len()
        )
    }
}

/// Lift every sample of `line` onto the light sheet `plane`. `pose`, when given, is a
/// `(4, 4)` camera-from-reference transform and maps the points into the reference frame.
#[pyfunction]
#[pyo3(signature = (camera, plane, line, pose=None, min_incidence_deg=5.0))]
pub fn laser_line_to_profile(
    camera: CameraModel,
    plane: LaserPlane,
    line: PyRef<'_, LaserLine>,
    pose: Option<PyReadonlyArray2<'_, f64>>,
    min_incidence_deg: f32,
) -> PyResult<LaserProfile> {
    let camera: NativeCameraModel = camera.into();
    let pose = pose.as_ref().map(pose_from_numpy).transpose()?;
    let cfg = LaserProfileConfig { min_incidence_deg };
    let native_line = line.to_native();
    vision_metrology::metric::laser_line_to_profile(
        &camera,
        &plane.inner,
        &native_line,
        pose.as_ref(),
        &cfg,
    )
    .map(|inner| LaserProfile { inner })
    .map_err(|e| PyValueError::new_err(format!("laser_line_to_profile: {e}")))
}

fn points2(arr: &PyReadonlyArray2<'_, f32>, what: &str, cols: usize) -> PyResult<Vec<f32>> {
    use numpy::PyUntypedArrayMethods;
    if arr.shape().len() != 2 || arr.shape()[1] != cols {
        return Err(PyValueError::new_err(format!(
            "{what} must be shape (N, {cols}), got {:?}",
            arr.shape()
        )));
    }
    Ok(arr
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("{what} array not C-contiguous: {e}")))?
        .to_vec())
}

/// Unit camera-frame rays for `(N, 2)` `float32` distorted pixels. Returns `(N, 3)`
/// `float64`.
#[pyfunction]
pub fn pixel_to_ray<'py>(
    py: Python<'py>,
    camera: CameraModel,
    pixels: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let camera: NativeCameraModel = camera.into();
    let flat = points2(&pixels, "pixels", 2)?;
    rows3(
        py,
        flat.as_chunks::<2>().0.iter().map(|p| {
            let r = vision_metrology::metric::pixel_to_ray(&camera, Point2f::new(p[0], p[1]));
            [r.x as f64, r.y as f64, r.z as f64]
        }),
    )
}

/// Intersect the rays `origin + t * dir` (`t >= 0`, `dirs` an `(N, 3)` `float32` array)
/// with `plane`. Returns `(N, 3)` `float64` points; a ray parallel to the plane, or
/// meeting it behind its origin, gets a NaN row.
#[pyfunction]
pub fn ray_plane_intersect<'py>(
    py: Python<'py>,
    origin: (f32, f32, f32),
    dirs: PyReadonlyArray2<'py, f32>,
    plane: Plane3,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let plane: NativePlane3 = plane.into();
    let o = Point3f::new(origin.0, origin.1, origin.2);
    let flat = points2(&dirs, "dirs", 3)?;
    rows3(
        py,
        flat.as_chunks::<3>().0.iter().map(
            |d| match vision_metrology::metric::ray_plane_intersect(
                o,
                Vec3f::new(d[0], d[1], d[2]),
                &plane,
            ) {
                Some(p) => [p.x as f64, p.y as f64, p.z as f64],
                None => [f64::NAN; 3],
            },
        ),
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LaserPlane>()?;
    m.add_class::<LaserProfile>()?;
    m.add_function(pyo3::wrap_pyfunction!(laser_line_to_profile, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pixel_to_ray, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(ray_plane_intersect, m)?)?;
    Ok(())
}
