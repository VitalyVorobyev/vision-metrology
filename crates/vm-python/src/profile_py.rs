//! Python binding for `vm_primitives::edge::ProfileSampler`.

use crate::convert::{Coords, In1, In2};
use crate::error::{ConfigError, value_error};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::edge::{ProfileSampler as NativeSampler, ProfileSamplerConfig, ProfileStation};
use vm_primitives::{Point2f, Vec2f};

use crate::convert::{any_image_from_numpy, image_from_numpy, with_any_image};
use crate::shared::Shared;

/// The three `(N, M)` arrays `ProfileSampler.sample` returns.
type Profiles<'py> = (
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<bool>>,
);

/// Continuous derivative-of-Gaussian profiles along arbitrary directions — mirrors
/// `vm_primitives::edge::ProfileSampler` with its config's `sigma`.
#[pyclass]
pub struct ProfileSampler {
    /// The sampler and its config's `sigma`.
    state: Shared<(NativeSampler, f32)>,
}

fn checked_sigma(sigma: f32) -> PyResult<f32> {
    if sigma.is_finite() && sigma > 0.0 {
        Ok(sigma)
    } else {
        Err(ConfigError::new_err(format!(
            "sigma must be finite and positive, got {sigma}"
        )))
    }
}

#[pymethods]
impl ProfileSampler {
    #[new]
    #[pyo3(signature = (sigma = ProfileSamplerConfig::default().sigma))]
    fn new(sigma: f32) -> PyResult<Self> {
        Ok(Self {
            state: Shared::new((NativeSampler::new(), checked_sigma(sigma)?)),
        })
    }

    /// Gaussian σ in pixels; the support reaches 4σ from each sample.
    #[getter]
    fn sigma(&self, py: Python<'_>) -> f32 {
        self.state.with(py, |(_, sigma)| *sigma)
    }

    #[setter]
    fn set_sigma(&self, py: Python<'_>, sigma: f32) -> PyResult<()> {
        let sigma = checked_sigma(sigma)?;
        self.state.with(py, |(_, current)| *current = sigma);
        Ok(())
    }

    /// Sample station `i` at `points[i] + offsets[j] · normals[i]` (normalised).
    ///
    /// Returns `(value, derivative, valid)`, each `(N, M)`: the smoothed intensity, its
    /// derivative along the normal (input units per pixel), and whether the sample's
    /// support lay inside the image and the mask (non-zero = valid). Invalid samples
    /// read NaN.
    #[pyo3(signature = (img, points, normals, offsets, mask = None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        img: &Bound<'py, PyAny>,
        points: Coords<'py>,
        normals: Coords<'py>,
        offsets: In1<'py, f32>,
        mask: Option<In2<'py, u8>>,
    ) -> PyResult<Profiles<'py>> {
        let p = points.rows::<2>("points")?;
        let n = normals.rows::<2>("normals")?;
        if p.len() != n.len() {
            return Err(PyValueError::new_err(format!(
                "points and normals must have the same length, got {} and {}",
                p.len(),
                n.len()
            )));
        }
        let stations: Vec<ProfileStation> = p
            .iter()
            .zip(&n)
            .map(|(&[x, y], &[nx, ny])| ProfileStation {
                p: Point2f::new(x, y),
                n: Vec2f::new(nx, ny),
            })
            .collect();
        let offsets = offsets.row_major()?;
        let mask = mask.map(|m| image_from_numpy(py, &m)).transpose()?;
        let any = any_image_from_numpy(py, img)?;
        let out = self
            .state
            .with(py, |(sampler, sigma)| {
                let cfg = ProfileSamplerConfig { sigma: *sigma };
                let mut out = vec![None; stations.len() * offsets.len()];
                with_any_image!(any, view => sampler.sample(
                    view,
                    mask.as_ref().map(|m| m.as_view()).as_ref(),
                    &stations,
                    &offsets,
                    &cfg,
                    &mut out,
                ))
                .map(|()| out)
            })
            .map_err(value_error)?;
        let shape = (stations.len(), offsets.len());
        let value = out
            .iter()
            .map(|s| s.map_or(f32::NAN, |s| s.value))
            .collect();
        let derivative = out
            .iter()
            .map(|s| s.map_or(f32::NAN, |s| s.derivative))
            .collect();
        let valid = out.iter().map(Option::is_some).collect();
        let array =
            |v| Array2::from_shape_vec(shape, v).map_err(|e| PyValueError::new_err(e.to_string()));
        Ok((
            array(value)?.into_pyarray(py),
            array(derivative)?.into_pyarray(py),
            Array2::from_shape_vec(shape, valid)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        ))
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("ProfileSampler(sigma={})", self.sigma(py))
    }
}
