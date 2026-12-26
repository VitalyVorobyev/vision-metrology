//! Python bindings for `metric::fit_line_on_plane` and `metric::fit_circle_on_plane`.

use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit::FitConfig as NativeFitConfig;
use vision_metrology::metric;

use crate::config::FitConfig;
use crate::convert::{Coords, In2};
use crate::error::value_error;
use crate::fit_py::{Circle, Line};
use crate::metric_py::{CameraModel, Plane3, camera_from_py, plane_from_py, pose_from_numpy};

macro_rules! on_plane {
    ($name:ident, $shape:ident) => {
        /// Repeat a fit to edge points in pixels on a plane, in millimetres.
        #[pyfunction]
        #[pyo3(signature = (camera, pose, plane, points, fit, config=None))]
        fn $name<'py>(
            py: Python<'py>,
            camera: CameraModel,
            pose: In2<'py, f64>,
            plane: Plane3,
            points: Coords<'py>,
            fit: &$shape,
            config: Option<FitConfig>,
        ) -> PyResult<$shape> {
            let camera = camera_from_py(camera)?;
            let pose = pose_from_numpy(&pose)?;
            let plane = plane_from_py(plane)?;
            let points = points.points("points")?;
            let config = match config {
                Some(config) => config.to_native()?,
                None => NativeFitConfig::default(),
            };
            let fit = &fit.fit;
            py.detach(|| metric::$name(&camera, &pose, &plane, &points, fit, &config))
                .map(Into::into)
                .map_err(value_error)
        }
    };
}
on_plane!(fit_line_on_plane, Line);
on_plane!(fit_circle_on_plane, Circle);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_line_on_plane, m)?)?;
    m.add_function(wrap_pyfunction!(fit_circle_on_plane, m)?)
}
