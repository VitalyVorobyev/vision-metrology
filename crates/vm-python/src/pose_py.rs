//! Python bindings for `fit::fit_rigid` and `fit::fit_similarity`.

use crate::convert::{Coords, In1};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use vision_metrology::fit::{self, Fit, RigidFit, SimilarityFit};
use vm_primitives::Point2f;

use crate::config::FitConfig;

enum Inner {
    Rigid(RigidFit),
    Similarity(SimilarityFit),
}

/// A rigid or similarity transform fitted to point pairs: `dst ≈ T · src`.
///
/// Lengths (`tx`, `ty`, `rms`, `max_dev`) are in the units of the points.
#[pyclass(skip_from_py_object)]
pub struct PoseFit {
    inner: Inner,
}

impl PoseFit {
    /// `(angle, scale, tx, ty)`.
    fn parts(&self) -> (f32, f32, f32, f32) {
        match &self.inner {
            Inner::Rigid(r) => {
                let m = &r.fit.model;
                (m.rotation.angle(), 1.0, m.translation.x, m.translation.y)
            }
            Inner::Similarity(s) => {
                let m = &s.fit.model;
                let t = m.isometry.translation;
                (m.isometry.rotation.angle(), m.scaling(), t.x, t.y)
            }
        }
    }

    fn status_str(&self) -> &'static str {
        match &self.inner {
            Inner::Rigid(r) => r.fit.status.as_str(),
            Inner::Similarity(s) => s.fit.status.as_str(),
        }
    }

    fn stats(&self) -> (f32, f32, usize, &[u32]) {
        fn of<M>(f: &Fit<M>) -> (f32, f32, usize, &[u32]) {
            (f.rms, f.max_dev, f.n_used, &f.inliers)
        }
        match &self.inner {
            Inner::Rigid(r) => of(&r.fit),
            Inner::Similarity(s) => of(&s.fit),
        }
    }
}

fn matrix<const N: usize>(py: Python<'_>, m: &nalgebra::SMatrix<f64, N, N>) -> Py<PyArray2<f64>> {
    Array2::from_shape_fn((N, N), |(r, c)| m[(r, c)])
        .into_pyarray(py)
        .unbind()
}

#[pymethods]
impl PoseFit {
    /// Rotation angle in radians, in `(-π, π]`.
    #[getter]
    fn angle(&self) -> f32 {
        self.parts().0
    }

    /// Uniform scale; `1.0` for a rigid fit.
    #[getter]
    fn scale(&self) -> f32 {
        self.parts().1
    }

    /// X of the translation: where the origin of `src` lands.
    #[getter]
    fn tx(&self) -> f32 {
        self.parts().2
    }

    /// Y of the translation.
    #[getter]
    fn ty(&self) -> f32 {
        self.parts().3
    }

    /// RMS of `‖dst − T · src‖` over the pairs used.
    #[getter]
    fn rms(&self) -> f32 {
        self.stats().0
    }

    /// Largest `‖dst − T · src‖` over the pairs used.
    #[getter]
    fn max_dev(&self) -> f32 {
        self.stats().1
    }

    /// How many pairs the fit used.
    #[getter]
    fn n_used(&self) -> usize {
        self.stats().2
    }

    /// "converged", or "not_converged" when the fit ran out of iterations.
    #[getter]
    fn status(&self) -> &'static str {
        self.status_str()
    }

    /// Indices of the pairs the fit used, ascending (`uint32`).
    #[getter]
    fn inliers(&self, py: Python<'_>) -> Py<PyArray1<u32>> {
        self.stats().3.to_vec().into_pyarray(py).unbind()
    }

    /// Parameter covariance (`float64`): `(3, 3)` over `(angle, tx, ty)` for a rigid
    /// fit, `(4, 4)` over `(angle, tx, ty, ln scale)` for a similarity. `None` for a
    /// similarity fitted to two pairs, which leave no residual.
    #[getter]
    fn covariance(&self, py: Python<'_>) -> Option<Py<PyArray2<f64>>> {
        match &self.inner {
            Inner::Rigid(r) => Some(matrix(py, &r.cov)),
            Inner::Similarity(s) => s.cov.as_ref().map(|c| matrix(py, c)),
        }
    }

    /// `(2, 2)` covariance of the mapped point `T · (x, y)`, or `None` when
    /// `covariance` is.
    fn point_covariance(&self, py: Python<'_>, x: f32, y: f32) -> Option<Py<PyArray2<f64>>> {
        let p = Point2f::new(x, y);
        let c = match &self.inner {
            Inner::Rigid(r) => Some(r.point_covariance(p)),
            Inner::Similarity(s) => s.point_covariance(p),
        };
        c.map(|c| matrix(py, &c))
    }

    /// The transform as a 3×3 homogeneous matrix, rows first.
    fn matrix(&self) -> [[f32; 3]; 3] {
        let (angle, scale, tx, ty) = self.parts();
        let (s, c) = angle.sin_cos();
        [
            [scale * c, -scale * s, tx],
            [scale * s, scale * c, ty],
            [0.0, 0.0, 1.0],
        ]
    }

    fn __repr__(&self) -> String {
        let (angle, scale, tx, ty) = self.parts();
        let (rms, max_dev, n_used, _) = self.stats();
        format!(
            "PoseFit(angle={angle:.5}, scale={scale:.5}, tx={tx:.3}, ty={ty:.3}, \
             rms={rms:.4}, max_dev={max_dev:.4}, n_used={n_used}, status='{}')",
            self.status_str()
        )
    }
}

fn native_err(e: vm_primitives::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

type Pairs = (Vec<Point2f>, Vec<Point2f>, Option<Vec<f32>>);

fn pairs(src: Coords<'_>, dst: Coords<'_>, weights: Option<In1<'_, f32>>) -> PyResult<Pairs> {
    let weights = weights.map(|w| w.row_major()).transpose()?;
    Ok((src.points("src")?, dst.points("dst")?, weights))
}

/// Fit the rigid transform `dst ≈ T · src` to `(N, 2)` float point pairs.
///
/// `weights`, when given, is `(N,)` float32, non-negative; only ratios matter. Raises
/// `ValueError` for mismatched lengths, fewer than two pairs, coincident points or no
/// RANSAC consensus.
#[pyfunction]
#[pyo3(signature = (src, dst, weights=None, config=None))]
pub fn fit_rigid(
    py: Python<'_>,
    src: Coords<'_>,
    dst: Coords<'_>,
    weights: Option<In1<'_, f32>>,
    config: Option<FitConfig>,
) -> PyResult<PoseFit> {
    let cfg = config.unwrap_or_default().to_native()?;
    let (src, dst, w) = pairs(src, dst, weights)?;
    let fit = py
        .detach(|| fit::fit_rigid(&src, &dst, w.as_deref(), &cfg))
        .map_err(native_err)?;
    Ok(PoseFit {
        inner: Inner::Rigid(fit),
    })
}

/// Fit the similarity transform (rotation, uniform scale, translation)
/// `dst ≈ T · src` to `(N, 2)` float point pairs. Arguments and errors as `fit_rigid`.
#[pyfunction]
#[pyo3(signature = (src, dst, weights=None, config=None))]
pub fn fit_similarity(
    py: Python<'_>,
    src: Coords<'_>,
    dst: Coords<'_>,
    weights: Option<In1<'_, f32>>,
    config: Option<FitConfig>,
) -> PyResult<PoseFit> {
    let cfg = config.unwrap_or_default().to_native()?;
    let (src, dst, w) = pairs(src, dst, weights)?;
    let fit = py
        .detach(|| fit::fit_similarity(&src, &dst, w.as_deref(), &cfg))
        .map_err(native_err)?;
    Ok(PoseFit {
        inner: Inner::Similarity(fit),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PoseFit>()?;
    m.add_function(wrap_pyfunction!(fit_rigid, m)?)?;
    m.add_function(wrap_pyfunction!(fit_similarity, m)?)?;
    Ok(())
}
