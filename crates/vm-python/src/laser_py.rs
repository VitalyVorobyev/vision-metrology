//! Python bindings for `vision_metrology::laser`: subpixel laser stripe extraction.

use crate::error::{ConfigError, value_error};
use crate::repr::{PyRepr, class_repr};
use numpy::{IntoPyArray, PyArray2, ndarray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::laser::{
    CenterSmoothing, CoarseMethod, ColAccess, LaserExtractConfig as NativeConfig,
    LaserExtractTuning, LaserExtractor as NativeExtractor, LaserLine as NativeLine,
    LaserSample as NativeSample, ScanAxis,
};
use vm_primitives::BorderMode;

use crate::config::not_one_of;
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::edge1d_py::check_edge_config;
use crate::shared::Shared;

/// Configuration for [`LaserExtractor`] and [`extract_laser_line`].
#[pyclass(get_all, set_all, from_py_object)]
#[derive(Debug, Clone)]
pub struct LaserExtractConfig {
    /// Scan axis: `"rows"` (default) or `"cols"`.
    pub axis: String,
    /// Minimum detection score to accept a sample as valid, in the image's
    /// intensity units.
    pub min_score: f32,
    /// Minimum accepted stripe width in pixels.
    pub min_width: f32,
    /// Maximum accepted stripe width in pixels.
    pub max_width: f32,
    /// Gaussian DoG derivative standard deviation in pixels.
    pub sigma: f32,
    /// Coarse estimator: `"center_of_mass"` (default) or `"max"`.
    pub coarse: String,
    /// Half-width in pixels of the window searched about the expected centre.
    pub roi_half_width: usize,
    /// Largest distance in pixels of the stripe from its expected centre, which the
    /// last centre and the slope of the last lines give.
    pub max_jump_px: f32,
    /// Maximum consecutive invalid scan lines before the search starts afresh.
    pub max_gap_scans: usize,
    /// What an edge pair loses per pixel between it and the expected centre:
    /// its score is divided by `1 + prior_weight * distance`.
    pub prior_weight: f32,
    /// Median smoothing half-window (0 disables post-smoothing).
    pub smoothing_half_window: usize,
    /// How many times as strong as the other pairs of edges on its line a stripe
    /// must be (0, the default, asks nothing; 3 keeps lines without a stripe empty).
    pub min_lead: f32,
    /// Largest distance in pixels of the stripe from the brightest spot of its line, for
    /// images with a lit target in view. `None`, the default, searches the whole line.
    pub search_half_width: Option<usize>,
}

impl Default for LaserExtractConfig {
    fn default() -> Self {
        let d = NativeConfig::default();
        Self {
            axis: "rows".to_string(),
            min_score: d.min_score,
            min_width: d.min_width,
            max_width: d.max_width,
            sigma: d.tuning.edge_cfg.sigma,
            coarse: "center_of_mass".to_string(),
            roi_half_width: d.tuning.roi_half_width,
            max_jump_px: d.tuning.max_jump_px,
            max_gap_scans: d.tuning.max_gap_scans,
            prior_weight: d.tuning.prior_weight,
            smoothing_half_window: 0,
            min_lead: d.tuning.min_lead,
            search_half_width: None,
        }
    }
}

#[pymethods]
impl LaserExtractConfig {
    #[new]
    #[pyo3(signature = (
        axis="rows",
        min_score=0.0,
        min_width=2.0,
        max_width=10.0,
        sigma=1.2,
        coarse="center_of_mass",
        roi_half_width=32,
        max_jump_px=8.0,
        max_gap_scans=5,
        prior_weight=0.02,
        smoothing_half_window=0,
        min_lead=0.0,
        search_half_width=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        axis: &str,
        min_score: f32,
        min_width: f32,
        max_width: f32,
        sigma: f32,
        coarse: &str,
        roi_half_width: usize,
        max_jump_px: f32,
        max_gap_scans: usize,
        prior_weight: f32,
        smoothing_half_window: usize,
        min_lead: f32,
        search_half_width: Option<usize>,
    ) -> PyResult<Self> {
        let cfg = Self {
            axis: axis.to_string(),
            min_score,
            min_width,
            max_width,
            sigma,
            coarse: coarse.to_string(),
            roi_half_width,
            max_jump_px,
            max_gap_scans,
            prior_weight,
            smoothing_half_window,
            min_lead,
            search_half_width,
        };
        cfg.to_native()?;
        Ok(cfg)
    }

    fn __repr__(&self) -> String {
        self.py_repr()
    }
}

class_repr!(LaserExtractConfig(
    axis,
    min_score,
    min_width,
    max_width,
    sigma,
    coarse,
    roi_half_width,
    max_jump_px,
    max_gap_scans,
    prior_weight,
    min_lead,
    smoothing_half_window,
    search_half_width
));

impl LaserExtractConfig {
    fn to_native(&self) -> PyResult<NativeConfig> {
        let axis = match self.axis.as_str() {
            "rows" => ScanAxis::Rows,
            "cols" => ScanAxis::Cols {
                access: ColAccess::Gather,
            },
            other => return Err(not_one_of("axis", other, &["rows", "cols"])),
        };
        let coarse = match (self.coarse.as_str(), self.search_half_width) {
            ("center_of_mass", None) => CoarseMethod::CenterOfMass {
                half_width: 8,
                threshold_frac: 0.5,
            },
            ("center_of_mass", Some(search_half_width)) => {
                CoarseMethod::NearBrightest { search_half_width }
            }
            ("max", None) => CoarseMethod::Max,
            ("max", Some(_)) => {
                return Err(ConfigError::new_err(
                    "search_half_width needs coarse=\"center_of_mass\"",
                ));
            }
            (other, _) => return Err(not_one_of("coarse", other, &["center_of_mass", "max"])),
        };
        let mut tuning = LaserExtractTuning {
            coarse,
            roi_half_width: self.roi_half_width,
            max_jump_px: self.max_jump_px,
            max_gap_scans: self.max_gap_scans,
            prior_weight: self.prior_weight,
            min_lead: self.min_lead,
            smoothing: if self.smoothing_half_window > 0 {
                CenterSmoothing::Median {
                    half_window: self.smoothing_half_window,
                }
            } else {
                CenterSmoothing::None
            },
            ..LaserExtractTuning::default()
        };
        tuning.edge_cfg.sigma = self.sigma;
        tuning.edge_cfg.border = BorderMode::Clamp;
        check_edge_config(&tuning.edge_cfg)?;
        Ok(NativeConfig {
            axis,
            min_score: self.min_score,
            min_width: self.min_width,
            max_width: self.max_width,
            tuning,
        })
    }
}

/// What was found on one scan line. The values are `None` when there is no stripe.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct LaserSample {
    /// Index of the row or column scanned.
    pub scan_i: usize,
    /// Subpixel center of the stripe along the scan axis.
    pub center: Option<f32>,
    /// Detected stripe width in pixels.
    pub width: Option<f32>,
    /// Detection score (higher is better).
    pub score: Option<f32>,
    /// Left or top edge position in subpixel coordinates.
    pub left: Option<f32>,
    /// Right or bottom edge position in subpixel coordinates.
    pub right: Option<f32>,
    /// `True` if a stripe was found on this scan line.
    pub valid: bool,
}

impl From<&NativeSample> for LaserSample {
    fn from(s: &NativeSample) -> Self {
        Self {
            scan_i: s.scan_i,
            center: s.stripe.map(|s| s.center),
            width: s.stripe.map(|s| s.width),
            score: s.stripe.map(|s| s.score),
            left: s.stripe.map(|s| s.left),
            right: s.stripe.map(|s| s.right),
            valid: s.stripe.is_some(),
        }
    }
}

#[pymethods]
impl LaserSample {
    fn __repr__(&self) -> String {
        match (self.center, self.width) {
            (Some(center), Some(width)) => format!(
                "LaserSample(scan_i={}, center={center:.3}, width={width:.2}, valid=True)",
                self.scan_i
            ),
            _ => format!("LaserSample(scan_i={}, valid=False)", self.scan_i),
        }
    }
}

/// Extracted laser stripe across a range of scan lines.
#[pyclass]
pub struct LaserLine {
    pub(crate) inner: NativeLine,
}

#[pymethods]
impl LaserLine {
    /// Scan axis string (`"rows"` or `"cols"`).
    #[getter]
    pub fn axis(&self) -> &str {
        match self.inner.axis {
            ScanAxis::Rows => "rows",
            ScanAxis::Cols { .. } => "cols",
        }
    }

    /// Per-scan-line samples including invalid scan lines.
    #[getter]
    pub fn samples(&self) -> Vec<LaserSample> {
        self.inner.samples.iter().map(LaserSample::from).collect()
    }

    /// Valid subpixel `(x, y)` center points as an `(N, 2)` float32 array.
    pub fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let points = self.inner.points();
        let flat = points.iter().flat_map(|p| [p.x, p.y]).collect();
        let arr = ndarray::Array2::from_shape_vec((points.len(), 2), flat)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        Ok(arr.into_pyarray(py))
    }
}

/// Reusable laser stripe extractor with scratch buffers for fast row/column scanning.
#[pyclass]
pub struct LaserExtractor {
    inner: Shared<NativeExtractor>,
}

#[pymethods]
impl LaserExtractor {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Shared::new(NativeExtractor::new()),
        }
    }

    /// Extract a laser stripe from `img` (`uint8`, `uint16`, or `float32`).
    #[pyo3(signature = (img, config=None, scan_range=None))]
    pub fn extract_line(
        &self,
        py: Python<'_>,
        img: &Bound<'_, PyAny>,
        config: Option<LaserExtractConfig>,
        scan_range: Option<(usize, usize)>,
    ) -> PyResult<LaserLine> {
        let native_cfg = config.unwrap_or_default().to_native()?;
        let any = any_image_from_numpy(py, img)?;
        let line = with_any_image!(any, view => {
            let axis_len = match native_cfg.axis {
                ScanAxis::Rows => view.height(),
                ScanAxis::Cols { .. } => view.width(),
            };
            let (start, end) = scan_range.unwrap_or((0, axis_len));
            if start > end || end > axis_len {
                return Err(PyValueError::new_err(format!(
                    "scan_range ({start}, {end}) out of bounds for axis length {axis_len}"
                )));
            }
            self.inner
                .with(py, |extractor| {
                    extractor.extract_line(view, start..end, &native_cfg, None)
                })
                .map_err(value_error)?
        });
        Ok(LaserLine { inner: line })
    }
}

/// Extract a laser stripe from `img` (`uint8`, `uint16`, or `float32`) in one call.
#[pyfunction]
#[pyo3(signature = (img, config=None, scan_range=None))]
pub fn extract_laser_line(
    py: Python<'_>,
    img: &Bound<'_, PyAny>,
    config: Option<LaserExtractConfig>,
    scan_range: Option<(usize, usize)>,
) -> PyResult<LaserLine> {
    let ext = LaserExtractor::new();
    ext.extract_line(py, img, config, scan_range)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LaserExtractConfig>()?;
    m.add_class::<LaserSample>()?;
    m.add_class::<LaserLine>()?;
    m.add_class::<LaserExtractor>()?;
    m.add_function(pyo3::wrap_pyfunction!(extract_laser_line, m)?)?;
    Ok(())
}
