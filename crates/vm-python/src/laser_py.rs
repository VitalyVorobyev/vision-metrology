//! Python bindings for `vision_metrology::laser`: subpixel laser stripe extraction.

use numpy::{IntoPyArray, PyArray2, ndarray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vision_metrology::laser::{
    CenterSmoothing, CoarseMethod, ColAccess, LaserExtractConfig as NativeConfig,
    LaserExtractTuning, LaserExtractor as NativeExtractor, LaserLine as NativeLine,
    LaserSample as NativeSample, ScanAxis,
};
use vm_primitives::{BorderMode, Point2f};

use crate::config::not_one_of;
use crate::convert::{any_image_from_numpy, with_any_image};
use crate::edge1d_py::{check_edge_config, check_sigma};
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
    /// Least sum of the two edge strengths, in standard deviations of the edge
    /// detector's response to the scan line's noise (0 disables it).
    pub noise_gate: f32,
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
            noise_gate: d.tuning.noise_gate,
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
        noise_gate=7.0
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
        noise_gate: f32,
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
            noise_gate,
        };
        cfg.to_native()?;
        Ok(cfg)
    }
}

impl LaserExtractConfig {
    fn to_native(&self) -> PyResult<NativeConfig> {
        let axis = match self.axis.as_str() {
            "rows" => ScanAxis::Rows,
            "cols" => ScanAxis::Cols {
                access: ColAccess::Gather,
            },
            other => return Err(not_one_of("axis", other, &["rows", "cols"])),
        };
        let coarse = match self.coarse.as_str() {
            "center_of_mass" => CoarseMethod::CenterOfMass {
                half_width: 8,
                threshold_frac: 0.5,
            },
            "max" => CoarseMethod::Max,
            other => return Err(not_one_of("coarse", other, &["center_of_mass", "max"])),
        };
        let mut tuning = LaserExtractTuning {
            coarse,
            roi_half_width: self.roi_half_width,
            max_jump_px: self.max_jump_px,
            max_gap_scans: self.max_gap_scans,
            prior_weight: self.prior_weight,
            noise_gate: self.noise_gate,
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

/// Per-scan-line detection result for a laser stripe.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone)]
pub struct LaserSample {
    /// Index of the row or column scanned.
    pub scan_i: usize,
    /// Subpixel center of the stripe along the scan axis.
    pub center: f32,
    /// Detected stripe width in pixels.
    pub width: f32,
    /// Detection score (higher is better).
    pub score: f32,
    /// Left or top edge position in subpixel coordinates.
    pub left: f32,
    /// Right or bottom edge position in subpixel coordinates.
    pub right: f32,
    /// `True` if a valid stripe pair was found on this scan line.
    pub valid: bool,
}

#[pymethods]
impl LaserSample {
    fn __repr__(&self) -> String {
        format!(
            "LaserSample(scan_i={}, center={:.3}, width={:.2}, valid={})",
            self.scan_i, self.center, self.width, self.valid
        )
    }
}

/// Extracted laser stripe across a range of scan lines.
#[pyclass]
pub struct LaserLine {
    axis_name: String,
    samples_list: Vec<LaserSample>,
    pts: Vec<[f32; 2]>,
}

impl From<NativeLine> for LaserLine {
    fn from(line: NativeLine) -> Self {
        let axis_name = match line.axis {
            ScanAxis::Rows => "rows".to_string(),
            ScanAxis::Cols { .. } => "cols".to_string(),
        };
        let samples_list = line
            .samples
            .into_iter()
            .map(|s| LaserSample {
                scan_i: s.scan_i,
                center: s.center,
                width: s.width,
                score: s.score,
                left: s.left,
                right: s.right,
                valid: s.valid,
            })
            .collect();
        let pts = line.points.into_iter().map(|p| [p.x, p.y]).collect();
        Self {
            axis_name,
            samples_list,
            pts,
        }
    }
}

impl LaserLine {
    /// The native line, for `laser_line_to_profile`.
    pub(crate) fn to_native(&self) -> NativeLine {
        let axis = if self.axis_name == "cols" {
            ScanAxis::Cols {
                access: ColAccess::Gather,
            }
        } else {
            ScanAxis::Rows
        };
        NativeLine {
            axis,
            samples: self
                .samples_list
                .iter()
                .map(|s| NativeSample {
                    scan_i: s.scan_i,
                    center: s.center,
                    width: s.width,
                    score: s.score,
                    left: s.left,
                    right: s.right,
                    valid: s.valid,
                })
                .collect(),
            points: self.pts.iter().map(|&[x, y]| Point2f::new(x, y)).collect(),
        }
    }
}

#[pymethods]
impl LaserLine {
    /// Scan axis string (`"rows"` or `"cols"`).
    #[getter]
    pub fn axis(&self) -> &str {
        &self.axis_name
    }

    /// Per-scan-line samples including invalid scan lines.
    #[getter]
    pub fn samples(&self) -> Vec<LaserSample> {
        self.samples_list.clone()
    }

    /// Valid subpixel `(x, y)` center points as an `(N, 2)` float32 array.
    pub fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let mut flat = Vec::with_capacity(self.pts.len() * 2);
        for [x, y] in &self.pts {
            flat.push(*x);
            flat.push(*y);
        }
        let arr = ndarray::Array2::from_shape_vec((self.pts.len(), 2), flat)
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
    #[pyo3(signature = (sigma=None))]
    pub fn new(sigma: Option<f32>) -> PyResult<Self> {
        let mut extractor = NativeExtractor::new();
        if let Some(s) = sigma {
            check_sigma(s)?;
            extractor.set_sigma(s);
        }
        Ok(Self {
            inner: Shared::new(extractor),
        })
    }

    /// Update the Gaussian sigma used by the internal 1-D DoG detector.
    pub fn set_sigma(&self, py: Python<'_>, sigma: f32) -> PyResult<()> {
        check_sigma(sigma)?;
        self.inner.with(py, |extractor| extractor.set_sigma(sigma));
        Ok(())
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
                .map_err(|e| PyValueError::new_err(format!("{e}")))?
        });
        Ok(LaserLine::from(line))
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
    let ext = LaserExtractor::new(None)?;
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
