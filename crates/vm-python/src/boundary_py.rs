//! Python bindings for region boundaries and iso-contours.

use crate::convert::In2;
use crate::error::value_error;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::segment::{
    BoundaryLoop as NativeLoop, LoopKind, boundaries as native_boundaries,
    boundaries_of_mask as native_boundaries_of_mask, iso_contours as native_iso_contours,
};
use vm_primitives::Point2f;

use crate::convert::{any_image_from_numpy, image_from_numpy, with_any_image};
use crate::repr::opt;
use crate::segment::{labels_from_numpy, parse_connectivity};

fn points_to_pyarray(py: Python<'_>, pts: &[Point2f]) -> PyResult<Py<PyArray2<f32>>> {
    let flat: Vec<f32> = pts.iter().flat_map(|p| [p.x, p.y]).collect();
    let arr = numpy::ndarray::Array2::from_shape_vec((pts.len(), 2), flat)
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(arr.into_pyarray(py).unbind())
}

/// One closed boundary loop of a labelled region, traced along pixel-cell boundaries.
///
/// The loop closes from the last point back to the first. The region is on the right of
/// travel on screen (x right, y down): an outer loop is clockwise on screen with a
/// positive `signed_area`, a hole counter-clockwise with a negative one.
#[pyclass(get_all, skip_from_py_object)]
pub struct BoundaryLoop {
    /// The label of the region this loop bounds.
    pub label: u32,
    /// `"outer"` or `"hole"`.
    pub kind: &'static str,
    /// For a hole, the index of its outer loop in the returned list; else `None`.
    pub parent: Option<usize>,
    /// `(N, 2)` float32 corner vertices `(x, y)` at half-pixel coordinates.
    pub points: Py<PyArray2<f32>>,
    /// `(N,)` bool: segment `i` (from point `i` to the next) lies on the image border.
    pub on_border: Py<PyArray1<bool>>,
    /// True when any segment lies on the image border.
    pub is_clipped: bool,
    /// Shoelace area in image axes: the enclosed pixel count, negative for a hole.
    pub signed_area: f64,
}

#[pymethods]
impl BoundaryLoop {
    fn __repr__(&self) -> String {
        format!(
            "BoundaryLoop(label={}, kind='{}', parent={}, signed_area={}, is_clipped={})",
            self.label,
            self.kind,
            opt(&self.parent),
            self.signed_area,
            if self.is_clipped { "True" } else { "False" }
        )
    }
}

/// One iso-contour: a closed loop, or an open chain ending where the image ended.
#[pyclass(get_all, skip_from_py_object)]
pub struct IsoContour {
    /// `(N, 2)` float32 vertices `(x, y)` in pixel-centre coordinates.
    pub points: Py<PyArray2<f32>>,
    /// True for a loop; false for a chain whose ends lie on the outermost pixel centres.
    pub closed: bool,
}

#[pymethods]
impl IsoContour {
    fn __repr__(&self, py: Python<'_>) -> String {
        let n = self.points.bind(py).shape()[0];
        format!(
            "IsoContour(points={n}, closed={})",
            if self.closed { "True" } else { "False" }
        )
    }
}

fn loops_to_py(py: Python<'_>, loops: Vec<NativeLoop>) -> PyResult<Vec<Py<BoundaryLoop>>> {
    loops
        .into_iter()
        .map(|l| {
            let kind = match l.kind {
                LoopKind::Outer => "outer",
                LoopKind::Hole => "hole",
                _ => return Err(PyValueError::new_err("unknown boundary loop kind")),
            };
            Py::new(
                py,
                BoundaryLoop {
                    label: l.label,
                    kind,
                    parent: l.parent,
                    points: points_to_pyarray(py, &l.points)?,
                    is_clipped: l.is_clipped(),
                    signed_area: l.signed_area(),
                    on_border: PyArray1::from_vec(py, l.on_border).unbind(),
                },
            )
        })
        .collect()
}

/// Trace each labelled region's outer loop and holes along pixel-cell boundaries.
///
/// `connectivity` (4 or 8) is the foreground connectivity the labels were made with;
/// holes take the complementary one. Loops are ordered by label, each outer loop followed
/// by its holes. The result is a prior for placing a measurement, not a measurement.
#[pyfunction]
#[pyo3(signature = (label_img, n_labels, connectivity=8))]
pub fn boundaries(
    py: Python<'_>,
    label_img: In2<'_, i32>,
    n_labels: u32,
    connectivity: u8,
) -> PyResult<Vec<Py<BoundaryLoop>>> {
    let conn = parse_connectivity(connectivity)?;
    // The tracer allocates nothing per label, so any positive value is a region.
    let map = labels_from_numpy(&label_img, n_labels, None)?;
    loops_to_py(py, py.detach(|| native_boundaries(&map, conn)))
}

/// Label a binary `uint8` image (`pixel > 0`) and trace its components' boundaries.
#[pyfunction]
#[pyo3(signature = (img, connectivity=8))]
pub fn boundaries_of_mask(
    py: Python<'_>,
    img: In2<'_, u8>,
    connectivity: u8,
) -> PyResult<Vec<Py<BoundaryLoop>>> {
    let conn = parse_connectivity(connectivity)?;
    let image = image_from_numpy(py, &img)?;
    loops_to_py(py, py.detach(|| native_boundaries_of_mask(&image, conn)))
}

/// Marching-squares iso-contours of a `uint8`, `uint16` or `float32` image at `level`.
///
/// A pixel is inside when `value >= level`; the inside is on the right of travel on
/// screen. Contours that reach the outermost pixel centres are returned open. Raises
/// `ValueError` when `level` or a pixel is not finite.
#[pyfunction]
pub fn iso_contours<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    level: f32,
) -> PyResult<Vec<Py<IsoContour>>> {
    let any = any_image_from_numpy(py, img)?;
    let contours = py
        .detach(|| with_any_image!(any, view => native_iso_contours(view, level)))
        .map_err(value_error)?;
    contours
        .into_iter()
        .map(|c| {
            Py::new(
                py,
                IsoContour {
                    points: points_to_pyarray(py, &c.points)?,
                    closed: c.closed,
                },
            )
        })
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BoundaryLoop>()?;
    m.add_class::<IsoContour>()?;
    m.add_function(wrap_pyfunction!(boundaries, m)?)?;
    m.add_function(wrap_pyfunction!(boundaries_of_mask, m)?)?;
    m.add_function(wrap_pyfunction!(iso_contours, m)?)?;
    Ok(())
}
