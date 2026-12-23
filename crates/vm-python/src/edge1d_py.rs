//! Python bindings for `vm_primitives::edge`: standalone 1-D edge detector and level-crossing
//! locator.

use crate::convert::In1;
use crate::repr::opt;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vm_primitives::edge::{
    Derivative1D, Edge1DConfig as NativeEdge1DConfig, Edge1DDetector as NativeEdge1DDetector,
    EdgePolarity, HalfContrastConfig as NativeHalfContrastConfig,
    LevelCrossing1D as NativeLevelCrossing1D, LevelOutcome, SubpixRefine,
};

use crate::config::{not_one_of, parse_border, positive};
use crate::shared::Shared;
use crate::types::LevelEdge;

fn polarity_str(p: EdgePolarity) -> String {
    match p {
        EdgePolarity::Rising => "rising".to_string(),
        EdgePolarity::Falling => "falling".to_string(),
    }
}

fn parse_polarity(s: &str) -> PyResult<EdgePolarity> {
    match s {
        "rising" => Ok(EdgePolarity::Rising),
        "falling" => Ok(EdgePolarity::Falling),
        other => Err(not_one_of("polarity", other, &["rising", "falling"])),
    }
}

/// `ValueError` for a config the native detector would panic on.
pub(crate) fn check_edge_config(cfg: &NativeEdge1DConfig) -> PyResult<()> {
    cfg.validate()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// [`check_edge_config`] for a bare `sigma`.
pub(crate) fn check_sigma(sigma: f32) -> PyResult<()> {
    check_edge_config(&NativeEdge1DConfig {
        sigma,
        ..NativeEdge1DConfig::default()
    })
}

/// A detected 1-D edge peak with subpixel sample position and derivative strength.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct EdgePeak {
    /// Subpixel position in samples along the input signal.
    pub x: f32,
    /// Integer sample index of the peak in the derivative response.
    pub idx: usize,
    /// Signed derivative response at the peak.
    pub value: f32,
    /// Absolute derivative magnitude (`|value|`).
    pub strength: f32,
    /// `"rising"` or `"falling"`.
    pub polarity: String,
}

#[pymethods]
impl EdgePeak {
    fn __repr__(&self) -> String {
        format!(
            "EdgePeak(x={:.3}, idx={}, strength={:.3}, polarity='{}')",
            self.x, self.idx, self.strength, self.polarity
        )
    }
}

/// Configuration for [`Edge1DDetector`].
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct Edge1DConfig {
    /// Gaussian smoothing sigma in samples.
    pub sigma: f32,
    /// Minimum positive derivative response for rising peaks.
    pub pos_thresh: f32,
    /// Minimum absolute negative derivative response for falling peaks.
    pub neg_thresh: f32,
    /// Subpixel refinement: `"none"`, `"parabolic"` (default), `"gaussian"`, or `"centroid"`.
    pub refine: String,
    /// Half-width when `refine == "centroid"`.
    pub centroid_radius: usize,
    /// Border mode: `"clamp"`, `"reflect101"`, or `"constant"`.
    pub border: String,
    /// Constant fill value when `border == "constant"`.
    pub border_value: f32,
    /// Optional radius for Gaussian smoothing followed by central differences; `None` uses DoG.
    pub smooth_radius: Option<usize>,
}

impl Default for Edge1DConfig {
    fn default() -> Self {
        let d = NativeEdge1DConfig::default();
        Self {
            sigma: d.sigma,
            pos_thresh: d.pos_thresh,
            neg_thresh: d.neg_thresh,
            refine: "parabolic".to_string(),
            centroid_radius: 3,
            border: "clamp".to_string(),
            border_value: 0.0,
            smooth_radius: None,
        }
    }
}

#[pymethods]
impl Edge1DConfig {
    #[new]
    #[pyo3(signature = (
        sigma=1.2,
        pos_thresh=0.0,
        neg_thresh=0.0,
        refine="parabolic",
        centroid_radius=3,
        border="clamp",
        border_value=0.0,
        smooth_radius=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sigma: f32,
        pos_thresh: f32,
        neg_thresh: f32,
        refine: &str,
        centroid_radius: usize,
        border: &str,
        border_value: f32,
        smooth_radius: Option<usize>,
    ) -> PyResult<Self> {
        let cfg = Self {
            sigma,
            pos_thresh,
            neg_thresh,
            refine: refine.to_string(),
            centroid_radius,
            border: border.to_string(),
            border_value,
            smooth_radius,
        };
        cfg.to_native()?;
        Ok(cfg)
    }

    fn __repr__(&self) -> String {
        format!(
            "Edge1DConfig(sigma={}, pos_thresh={}, neg_thresh={}, refine={:?}, centroid_radius={}, border={:?}, border_value={}, smooth_radius={})",
            self.sigma,
            self.pos_thresh,
            self.neg_thresh,
            self.refine,
            self.centroid_radius,
            self.border,
            self.border_value,
            opt(&self.smooth_radius),
        )
    }
}

impl Edge1DConfig {
    fn to_native(&self) -> PyResult<NativeEdge1DConfig> {
        let refine = match self.refine.as_str() {
            "none" => SubpixRefine::None,
            "parabolic" => SubpixRefine::Parabolic3,
            "gaussian" => SubpixRefine::Gaussian3,
            "centroid" => SubpixRefine::Centroid {
                radius: self.centroid_radius,
            },
            other => {
                return Err(not_one_of(
                    "refine",
                    other,
                    &["none", "parabolic", "gaussian", "centroid"],
                ));
            }
        };
        let border = parse_border(&self.border, self.border_value)?;
        let derivative = match self.smooth_radius {
            None => Derivative1D::DerivativeOfGaussian,
            Some(r) => Derivative1D::SmoothThenCentral {
                radius: positive("smooth_radius", r)?,
            },
        };
        let cfg = NativeEdge1DConfig {
            sigma: self.sigma,
            derivative,
            border,
            pos_thresh: self.pos_thresh,
            neg_thresh: self.neg_thresh,
            refine,
        };
        check_edge_config(&cfg)?;
        Ok(cfg)
    }
}

/// Reusable 1-D subpixel edge detector over 1-D float32 profiles.
#[pyclass]
pub struct Edge1DDetector {
    inner: Shared<NativeEdge1DDetector>,
}

#[pymethods]
impl Edge1DDetector {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Shared::new(NativeEdge1DDetector::new()),
        }
    }

    /// Detect rising and falling edge peaks in a 1-D `float32` array.
    #[pyo3(signature = (signal, config=None))]
    pub fn detect(
        &self,
        py: Python<'_>,
        signal: In1<'_, f32>,
        config: Option<Edge1DConfig>,
    ) -> PyResult<Vec<EdgePeak>> {
        let samples = signal.row_major()?;
        let native_cfg = config.unwrap_or_default().to_native()?;
        Ok(self.inner.with(py, |detector| {
            detector
                .detect_in_ref(&samples, &native_cfg)
                .iter()
                .map(|p| EdgePeak {
                    x: p.x,
                    idx: p.idx,
                    value: p.value,
                    strength: p.strength,
                    polarity: polarity_str(p.polarity),
                })
                .collect()
        }))
    }

    /// Return the 1-D derivative response computed by the last `detect` call.
    pub fn response<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner
            .with(py, |detector| detector.response().to_vec())
            .into_pyarray(py)
    }

    /// Smooth a 1-D `float32` signal with the Gaussian specified by `config`.
    #[pyo3(signature = (signal, config=None))]
    pub fn smooth<'py>(
        &self,
        py: Python<'py>,
        signal: In1<'py, f32>,
        config: Option<Edge1DConfig>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let samples = signal.row_major()?;
        let native_cfg = config.unwrap_or_default().to_native()?;
        Ok(self
            .inner
            .with(py, |detector| {
                detector.smooth_in_ref(&samples, &native_cfg).to_vec()
            })
            .into_pyarray(py))
    }
}

/// Configuration for [`LevelCrossing1D::half_contrast`].
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct HalfContrastConfig {
    pub flank_near: f32,
    pub flank_far: f32,
    pub tol: f32,
    pub max_iter: usize,
    pub min_contrast: f32,
}

impl Default for HalfContrastConfig {
    fn default() -> Self {
        let d = NativeHalfContrastConfig::default();
        Self {
            flank_near: d.flank_near,
            flank_far: d.flank_far,
            tol: d.tol,
            max_iter: d.max_iter.get(),
            min_contrast: d.min_contrast,
        }
    }
}

#[pymethods]
impl HalfContrastConfig {
    #[new]
    #[pyo3(signature = (flank_near=3.0, flank_far=8.0, tol=0.01, max_iter=5, min_contrast=0.0))]
    fn new(
        flank_near: f32,
        flank_far: f32,
        tol: f32,
        max_iter: usize,
        min_contrast: f32,
    ) -> PyResult<Self> {
        let cfg = Self {
            flank_near,
            flank_far,
            tol,
            max_iter,
            min_contrast,
        };
        cfg.to_native()?;
        Ok(cfg)
    }

    fn __repr__(&self) -> String {
        format!(
            "HalfContrastConfig(flank_near={}, flank_far={}, tol={}, max_iter={}, min_contrast={})",
            self.flank_near, self.flank_far, self.tol, self.max_iter, self.min_contrast,
        )
    }
}

impl HalfContrastConfig {
    fn to_native(&self) -> PyResult<NativeHalfContrastConfig> {
        let cfg = NativeHalfContrastConfig {
            flank_near: self.flank_near,
            flank_far: self.flank_far,
            tol: self.tol,
            max_iter: positive("max_iter", self.max_iter)?,
            min_contrast: self.min_contrast,
        };
        cfg.validate()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(cfg)
    }
}

/// Reusable 1-D level-crossing edge locator over `float32` profiles.
#[pyclass]
#[derive(Default)]
pub struct LevelCrossing1D {
    inner: Shared<NativeLevelCrossing1D>,
}

#[pymethods]
impl LevelCrossing1D {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    /// Medians of the first and last `count` samples of `signal`.
    pub fn end_levels(
        &self,
        py: Python<'_>,
        signal: In1<'_, f32>,
        count: usize,
    ) -> PyResult<(f32, f32)> {
        let samples = signal.row_major()?;
        if samples.is_empty() {
            return Err(PyValueError::new_err("signal must not be empty"));
        }
        let n = positive("count", count)?;
        Ok(self
            .inner
            .with(py, |locator| locator.end_levels(&samples, n)))
    }

    /// Interpolated crossings of `level` with `polarity` (`"rising"` or `"falling"`).
    #[pyo3(signature = (signal, level, polarity="rising"))]
    pub fn crossings(
        &self,
        py: Python<'_>,
        signal: In1<'_, f32>,
        level: f32,
        polarity: &str,
    ) -> PyResult<Vec<f32>> {
        let samples = signal.row_major()?;
        let pol = parse_polarity(polarity)?;
        Ok(self.inner.with(py, |locator| {
            locator.crossings(&samples, level, pol).to_vec()
        }))
    }

    /// Refine `seed` to the crossing of the local half-contrast level; returns `None` when not
    /// found or below `min_contrast`.
    #[pyo3(signature = (signal, seed, config=None))]
    pub fn half_contrast(
        &self,
        py: Python<'_>,
        signal: In1<'_, f32>,
        seed: f32,
        config: Option<HalfContrastConfig>,
    ) -> PyResult<Option<LevelEdge>> {
        let samples = signal.row_major()?;
        let native_cfg = config.unwrap_or_default().to_native()?;
        let outcome = self
            .inner
            .with(py, |locator| {
                locator.half_contrast(&samples, seed, &native_cfg)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(match outcome {
            LevelOutcome::Found(edge) => Some(LevelEdge::from(edge)),
            LevelOutcome::LowContrast { .. } | LevelOutcome::NoCrossing => None,
            _ => None,
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EdgePeak>()?;
    m.add_class::<Edge1DConfig>()?;
    m.add_class::<Edge1DDetector>()?;
    m.add_class::<HalfContrastConfig>()?;
    m.add_class::<LevelCrossing1D>()?;
    Ok(())
}
