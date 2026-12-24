//! Python bindings for height maps and the planes fitted to them.

use numpy::ndarray::Array2;
use numpy::{Element, IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit;
use vision_metrology::profile as native;
use vision_metrology::{Error, Image, Isometry3f, Point2f, Vec2f};

use crate::config::FitConfig;
use crate::convert::{Coords, In2, image_from_numpy};
use crate::error::value_error;
use crate::features_py::points3;
use crate::fit_py::matrix;
use crate::laser_profile_py::vec3;
use crate::metric_py::pose_from_numpy;
use crate::relate_py::Measured;
use crate::repr::{PyRepr, class_repr};
use crate::shared::Shared;

/// A plane fitted as a height over x and y.
#[pyclass(frozen, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct PlaneFit {
    inner: fit::PlaneFit,
}

#[pymethods]
impl PlaneFit {
    #[getter]
    fn center(&self) -> (f64, f64) {
        self.inner.center.into()
    }

    #[getter]
    fn height(&self) -> f64 {
        self.inner.height
    }

    #[getter]
    fn slope(&self) -> (f64, f64) {
        self.inner.slope.into()
    }

    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    #[getter]
    fn rms(&self) -> f64 {
        self.inner.rms
    }

    #[getter]
    fn max_dev(&self) -> f64 {
        self.inner.max_dev
    }

    #[getter]
    fn n_used(&self) -> usize {
        self.inner.n_used
    }

    #[getter]
    fn normal(&self) -> (f64, f64, f64) {
        let n = self.inner.normal();
        (n.x, n.y, n.z)
    }

    #[getter]
    fn covariance(&self, py: Python<'_>) -> Option<Py<PyArray2<f64>>> {
        self.inner.covariance().map(|c| matrix(py, &c))
    }

    #[getter]
    fn point_sigma(&self) -> Option<f64> {
        self.inner.point_sigma()
    }

    fn at(&self, x: f64, y: f64) -> f64 {
        self.inner.at(x, y)
    }

    fn sigma_at(&self, x: f64, y: f64) -> Option<f64> {
        self.inner.sigma_at(x, y)
    }

    fn __repr__(&self) -> String {
        let p = &self.inner;
        format!(
            "PlaneFit(center=({:.3}, {:.3}), height={:.4}, slope=({:.5}, {:.5}), rms={:.4}, max_dev={:.4}, n_used={}, status='{}')",
            p.center[0],
            p.center[1],
            p.height,
            p.slope[0],
            p.slope[1],
            p.rms,
            p.max_dev,
            p.n_used,
            self.status()
        )
    }
}

/// Fit a plane to points in space, by the distance along z.
#[pyfunction]
#[pyo3(signature = (pts, config=None))]
fn fit_plane(py: Python<'_>, pts: Coords<'_>, config: Option<FitConfig>) -> PyResult<PlaneFit> {
    let points = points3(&pts, "pts")?;
    let cfg = config.unwrap_or_default().to_native()?;
    py.detach(|| fit::fit_plane(&points, &cfg))
        .map(|inner| PlaneFit { inner })
        .map_err(value_error)
}

/// The cells of a `HeightMap`.
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct HeightGrid {
    pub origin: (f32, f32),
    pub step: (f32, f32),
    pub width: usize,
    pub height: usize,
}

class_repr!(HeightGrid(origin, step, width, height));

#[pymethods]
impl HeightGrid {
    #[new]
    fn new(origin: (f32, f32), step: (f32, f32), width: usize, height: usize) -> Self {
        Self {
            origin,
            step,
            width,
            height,
        }
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

impl HeightGrid {
    fn native(&self) -> native::HeightGrid {
        native::HeightGrid {
            origin: Point2f::new(self.origin.0, self.origin.1),
            step: Vec2f::new(self.step.0, self.step.1),
            width: self.width,
            height: self.height,
        }
    }
}

/// How flat a surface is.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Flatness {
    pub zone: f64,
    pub highest: f64,
    pub lowest: f64,
    pub n_cells: usize,
    pub n_missing: usize,
}

class_repr!(Flatness(zone, highest, lowest, n_cells, n_missing));

#[pymethods]
impl Flatness {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// A volume over and under a plane.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Volume {
    pub above: f64,
    pub below: f64,
    pub net: Measured,
    pub area: f64,
    pub missing_area: f64,
}

class_repr!(Volume(above, below, net, area, missing_area));

#[pymethods]
impl Volume {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// The step from one plane to another.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct PlaneStep {
    pub height: Measured,
    pub angle: f64,
}

class_repr!(PlaneStep(height, angle));

#[pymethods]
impl PlaneStep {
    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

/// A copy of an image as a `(height, width)` array.
fn array<T: Element + Copy>(py: Python<'_>, image: Image<T>) -> Bound<'_, PyArray2<T>> {
    let (w, h) = (image.width(), image.height());
    Array2::from_shape_vec((h, w), image.data().to_vec())
        .expect("one value per cell")
        .into_pyarray(py)
}

/// Heights over a grid in x and y.
#[pyclass(frozen, skip_from_py_object)]
pub struct HeightMap {
    inner: Shared<native::HeightMap>,
}

impl HeightMap {
    fn of(map: native::HeightMap) -> Self {
        Self {
            inner: Shared::new(map),
        }
    }

    /// Runs `f` on the map and the mask with the GIL released.
    fn masked<R: Send>(
        &self,
        py: Python<'_>,
        mask: Option<In2<'_, u8>>,
        f: impl FnOnce(&native::HeightMap, Option<&Image<u8>>) -> Result<R, Error> + Send,
    ) -> PyResult<R> {
        let mask = mask.map(|m| image_from_numpy(py, &m)).transpose()?;
        self.inner
            .with(py, |map| f(map, mask.as_ref()))
            .map_err(value_error)
    }
}

#[pymethods]
impl HeightMap {
    #[new]
    fn new(grid: HeightGrid) -> PyResult<Self> {
        native::HeightMap::new(grid.native())
            .map(Self::of)
            .map_err(value_error)
    }

    /// A map from heights that exist already, NaN where one is missing.
    #[staticmethod]
    fn from_image(py: Python<'_>, grid: HeightGrid, heights: In2<'_, f32>) -> PyResult<Self> {
        let heights = image_from_numpy(py, &heights)?;
        py.detach(|| native::HeightMap::from_image(grid.native(), &heights))
            .map(Self::of)
            .map_err(value_error)
    }

    #[pyo3(signature = (points, map_from_points=None))]
    fn add(
        &self,
        py: Python<'_>,
        points: Coords<'_>,
        map_from_points: Option<In2<'_, f64>>,
    ) -> PyResult<usize> {
        let points = points3(&points, "points")?;
        let pose = map_from_points.as_ref().map(pose_from_numpy).transpose()?;
        let pose = pose.unwrap_or_else(Isometry3f::identity);
        Ok(self.inner.with(py, |map| map.add(&points, &pose)))
    }

    fn add_at(
        &self,
        py: Python<'_>,
        points: Coords<'_>,
        feed: (f32, f32, f32),
        position: f64,
    ) -> PyResult<usize> {
        let points = points3(&points, "points")?;
        Ok(self
            .inner
            .with(py, |map| map.add_at(&points, vec3(feed), position)))
    }

    #[getter]
    fn grid(&self, py: Python<'_>) -> HeightGrid {
        let g = self.inner.with(py, |map| map.grid());
        HeightGrid {
            origin: (g.origin.x, g.origin.y),
            step: (g.step.x, g.step.y),
            width: g.width,
            height: g.height,
        }
    }

    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        array(py, self.inner.with(py, |map| map.image().clone()))
    }

    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u32>> {
        array(py, self.inner.with(py, |map| map.counts().clone()))
    }

    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        array(py, self.inner.with(py, |map| map.mask()))
    }

    fn between<'py>(&self, py: Python<'py>, low: f32, high: f32) -> Bound<'py, PyArray2<u8>> {
        array(py, self.inner.with(py, |map| map.between(low, high)))
    }

    fn get(&self, py: Python<'_>, col: usize, row: usize) -> Option<f32> {
        self.inner.with(py, |map| map.get(col, row))
    }

    fn center(&self, py: Python<'_>, col: usize, row: usize) -> (f32, f32) {
        let p = self.inner.with(py, |map| map.center(col, row));
        (p.x, p.y)
    }

    fn over(&self, py: Python<'_>, plane: PyRef<'_, PlaneFit>) -> Self {
        let plane = plane.inner.clone();
        Self::of(self.inner.with(py, |map| map.over(&plane)))
    }

    fn fill_holes(&self, py: Python<'_>, max_cells: usize) -> Self {
        Self::of(self.inner.with(py, |map| map.fill_holes(max_cells)))
    }

    #[pyo3(signature = (mask=None, config=None))]
    fn plane(
        &self,
        py: Python<'_>,
        mask: Option<In2<'_, u8>>,
        config: Option<FitConfig>,
    ) -> PyResult<PlaneFit> {
        let cfg = config.unwrap_or_default().to_native()?;
        self.masked(py, mask, |map, mask| {
            map.plane(mask.map(Image::as_view), &cfg)
        })
        .map(|inner| PlaneFit { inner })
    }

    #[pyo3(signature = (plane, mask=None, share=1.0))]
    fn flatness(
        &self,
        py: Python<'_>,
        plane: PyRef<'_, PlaneFit>,
        mask: Option<In2<'_, u8>>,
        share: f64,
    ) -> PyResult<Flatness> {
        let plane = plane.inner.clone();
        let f = self.masked(py, mask, |map, mask| {
            map.flatness(&plane, mask.map(Image::as_view), share)
        })?;
        Ok(Flatness {
            zone: f.zone,
            highest: f.highest,
            lowest: f.lowest,
            n_cells: f.n_cells,
            n_missing: f.n_missing,
        })
    }

    #[pyo3(signature = (plane, mask=None))]
    fn volume(
        &self,
        py: Python<'_>,
        plane: PyRef<'_, PlaneFit>,
        mask: Option<In2<'_, u8>>,
    ) -> PyResult<Volume> {
        let plane = plane.inner.clone();
        let v = self.masked(py, mask, |map, mask| {
            map.volume(&plane, mask.map(Image::as_view))
        })?;
        Ok(Volume {
            above: v.above,
            below: v.below,
            net: v.net.into(),
            area: v.area,
            missing_area: v.missing_area,
        })
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let n = self.inner.with(py, |map| {
            map.counts().data().iter().filter(|n| **n > 0).count()
        });
        let g = self.grid(py);
        format!(
            "<HeightMap: {} x {} cells, {n} measured>",
            g.width, g.height
        )
    }
}

/// The step between two regions of a height map.
#[pyfunction]
fn plane_step(datum: &PlaneFit, other: &PlaneFit) -> PlaneStep {
    let s = native::plane_step(&datum.inner, &other.inner);
    PlaneStep {
        height: s.height.into(),
        angle: s.angle,
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PlaneFit>()?;
    m.add_class::<HeightGrid>()?;
    m.add_class::<HeightMap>()?;
    m.add_class::<Flatness>()?;
    m.add_class::<Volume>()?;
    m.add_class::<PlaneStep>()?;
    m.add_function(wrap_pyfunction!(fit_plane, m)?)?;
    m.add_function(wrap_pyfunction!(plane_step, m)?)?;
    Ok(())
}
