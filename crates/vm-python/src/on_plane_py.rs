//! Python bindings for `metric::ImageToPlane`, `fit_line_on_plane` and `fit_circle_on_plane`.

use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit::FitConfig as NativeFitConfig;
use vision_metrology::metric;

use crate::config::FitConfig;
use crate::convert::{Coords, In2};
use crate::error::value_error;
use crate::fit_py::{Circle, Line};
use crate::metric_py::{CameraModel, Plane3, camera_from_py, plane_from_py, pose_from_numpy};
use crate::repr::PyRepr;

/// Where a pixel lies on the plane that is measured, in millimetres.
#[pyclass(frozen)]
pub struct ImageToPlane {
    pub(crate) inner: metric::ImageToPlane,
    /// What it was made from, for `__repr__`.
    source: Source,
}

enum Source {
    Scale(f32),
    Calibrated(CameraModel, metric::Pose3, Plane3),
}

#[pymethods]
impl ImageToPlane {
    /// The same number of millimetres for every pixel.
    #[staticmethod]
    fn scale(mm_per_px: f32) -> PyResult<Self> {
        Ok(Self {
            inner: metric::ImageToPlane::scale(mm_per_px).map_err(value_error)?,
            source: Source::Scale(mm_per_px),
        })
    }

    /// The point where the ray of a pixel meets `plane`.
    #[staticmethod]
    fn calibrated(camera: CameraModel, pose: In2<'_, f64>, plane: Plane3) -> PyResult<Self> {
        let native = camera_from_py(camera)?;
        let pose = pose_from_numpy(&pose)?;
        Ok(Self {
            inner: metric::ImageToPlane::calibrated(&native, &pose, &plane_from_py(plane)?),
            source: Source::Calibrated(camera, pose, plane),
        })
    }

    /// The positions of `(N, 2)` pixels, `(N, 2)` `float64`. A pixel without one gets a `NaN`
    /// row, so a batch never fails for one bad point.
    fn map(&self, py: Python<'_>, pixels: Coords<'_>) -> PyResult<Py<PyArray2<f64>>> {
        let points = pixels.points("pixels")?;
        let to_mm = &self.inner;
        let out: Vec<f64> = py.detach(|| {
            let row = |&p| {
                to_mm
                    .map(p)
                    .map_or([f64::NAN; 2], |p| [p.x, p.y].map(f64::from))
            };
            points.iter().flat_map(row).collect()
        });
        let arr = numpy::ndarray::Array2::from_shape_vec((points.len(), 2), out)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        Ok(arr.into_pyarray(py).unbind())
    }

    fn __repr__(&self) -> String {
        match &self.source {
            Source::Scale(mm_per_px) => format!("ImageToPlane.scale({})", mm_per_px.py_repr()),
            Source::Calibrated(camera, pose, plane) => {
                let pose = pose.to_homogeneous();
                let rows: Vec<Vec<f32>> = (0..4)
                    .map(|i| pose.row(i).iter().copied().collect())
                    .collect();
                format!(
                    "ImageToPlane.calibrated({}, {}, {})",
                    camera.__repr__(),
                    rows.py_repr(),
                    plane.__repr__()
                )
            }
        }
    }
}

macro_rules! on_plane {
    ($name:ident, $shape:ident) => {
        /// Repeat a fit to edge points in pixels on the plane, in millimetres.
        #[pyfunction]
        #[pyo3(signature = (image_to_plane, points, fit, config=None))]
        fn $name<'py>(
            py: Python<'py>,
            image_to_plane: &ImageToPlane,
            points: Coords<'py>,
            fit: &$shape,
            config: Option<FitConfig>,
        ) -> PyResult<$shape> {
            let points = points.points("points")?;
            let config = match config {
                Some(config) => config.to_native()?,
                None => NativeFitConfig::default(),
            };
            let (to_mm, fit) = (&image_to_plane.inner, &fit.fit);
            py.detach(|| metric::$name(to_mm, &points, fit, &config))
                .map(Into::into)
                .map_err(value_error)
        }
    };
}
on_plane!(fit_line_on_plane, Line);
on_plane!(fit_circle_on_plane, Circle);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ImageToPlane>()?;
    m.add_function(wrap_pyfunction!(fit_line_on_plane, m)?)?;
    m.add_function(wrap_pyfunction!(fit_circle_on_plane, m)?)
}
