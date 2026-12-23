//! Python bindings for `corr`: cross-correlation matching (`CorrTemplate` /
//! `find` / `find_topk`) and inter-frame subpixel `displacement`.
//!
//! `u8`-only, unlike most of this library's `ImageAny`-dispatched entry
//! points — corrmatch's published API (0.2.6) is `u8`-only, so a `uint16`/
//! `float32` array is a `ValueError` here rather than a silent quantization.

use crate::convert::In2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use vision_metrology::corr::{
    CorrTemplate as NativeCorrTemplate, displacement as native_displacement, find as native_find,
    find_topk as native_find_topk,
};

use crate::config::{CorrConfig, CorrTemplateConfig, DisplacementConfig};
use crate::convert::{image_from_numpy, to_rect};

/// One match: the template's centre in scene coordinates, its rotation
/// (radians, zero unless the search enabled rotation), and a correlation
/// score. Not `ShapeMatch`: `score` is a raw correlation coefficient (ZNCC
/// in `[-1, 1]`, or a negative SSE for `metric='ssd'`), not an
/// occlusion-robust `1 - occluded_fraction`, and there is no scale.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct CorrMatch {
    pub x: f32,
    pub y: f32,
    pub angle: f32,
    pub score: f32,
}

impl From<vision_metrology::corr::CorrMatch> for CorrMatch {
    fn from(m: vision_metrology::corr::CorrMatch) -> Self {
        Self {
            x: m.position.x,
            y: m.position.y,
            angle: m.angle,
            score: m.score,
        }
    }
}

#[pymethods]
impl CorrMatch {
    fn __repr__(&self) -> String {
        format!(
            "CorrMatch(x={:.3}, y={:.3}, angle={:.4}, score={:.4})",
            self.x, self.y, self.angle, self.score
        )
    }
}

/// Compiled matching assets for one reference patch: corrmatch's own
/// pyramid, and — when `config.rotation` is set — a per-level angle bank of
/// masked ZNCC/SSD plans. Build once, reuse across many `find`/`find_topk`
/// calls.
#[pyclass]
pub struct CorrTemplate {
    inner: NativeCorrTemplate,
}

#[pymethods]
impl CorrTemplate {
    /// Compiles a reference patch out of a `(H, W)` `uint8` array. `rect` is
    /// `(x, y, width, height)`, rounded to whole pixels and clamped to the
    /// image.
    #[new]
    #[pyo3(signature = (image, rect, config=None))]
    pub fn new(
        py: Python<'_>,
        image: In2<'_, u8>,
        rect: (f32, f32, f32, f32),
        config: Option<CorrTemplateConfig>,
    ) -> PyResult<Self> {
        let img = image_from_numpy(py, &image)?;
        let cfg = config.unwrap_or_default().to_native();
        let inner = py
            .detach(|| NativeCorrTemplate::from_image(img.as_view(), to_rect(rect), &cfg))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Template width in pixels, as compiled (the rounded `rect`).
    #[getter]
    pub fn width(&self) -> usize {
        self.inner.width()
    }

    /// Template height in pixels, as compiled (the rounded `rect`).
    #[getter]
    pub fn height(&self) -> usize {
        self.inner.height()
    }

    /// Whether this template was compiled with rotation support.
    #[getter]
    pub fn is_rotated(&self) -> bool {
        self.inner.is_rotated()
    }

    fn __repr__(&self) -> String {
        format!(
            "CorrTemplate(width={}, height={}, rotated={})",
            self.inner.width(),
            self.inner.height(),
            self.inner.is_rotated()
        )
    }
}

/// Finds `template`'s best match in a `(H, W)` `uint8` scene.
#[pyfunction]
#[pyo3(signature = (template, scene, config=None))]
pub fn find(
    py: Python<'_>,
    template: &CorrTemplate,
    scene: In2<'_, u8>,
    config: Option<CorrConfig>,
) -> PyResult<CorrMatch> {
    let img = image_from_numpy(py, &scene)?;
    let cfg = config.unwrap_or_default().to_native()?;
    let m = py
        .detach(|| native_find(&template.inner, img.as_view(), &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(m.into())
}

/// Finds up to `k` matches in a `(H, W)` `uint8` scene, best score first.
#[pyfunction]
#[pyo3(signature = (template, scene, k, config=None))]
pub fn find_topk<'py>(
    py: Python<'py>,
    template: &CorrTemplate,
    scene: In2<'py, u8>,
    k: usize,
    config: Option<CorrConfig>,
) -> PyResult<Bound<'py, PyList>> {
    let img = image_from_numpy(py, &scene)?;
    let cfg = config.unwrap_or_default().to_native()?;
    let ms = py
        .detach(|| native_find_topk(&template.inner, img.as_view(), k, &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    PyList::new(py, ms.into_iter().map(CorrMatch::from))
}

/// Subpixel shift from `prev` to `curr`: `(dx, dy)` in pixels, plus the
/// stage-1 (corrmatch ZNCC) score at the accepted match. Stage 2
/// (Lucas-Kanade, when `config.refine` requests it) only refines
/// `(dx, dy)` — it has no score of its own. `status` is "accepted", or
/// "image_edge" where the window was found against an edge of `curr`.
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Displacement {
    pub dx: f32,
    pub dy: f32,
    pub score: f32,
    pub status: &'static str,
}

#[pymethods]
impl Displacement {
    fn __repr__(&self) -> String {
        format!(
            "Displacement(dx={:.4}, dy={:.4}, score={:.4}, status={:?})",
            self.dx, self.dy, self.score, self.status
        )
    }
}

/// Tracks `config.window` (in `prev`) into `curr`. Both `(H, W)` `uint8`.
///
/// Two-stage: a bounded ZNCC search (corrmatch, rotation off) around the
/// window's position in `prev`, then — by default — translation-only
/// inverse-compositional Lucas-Kanade on top, which removes the quadratic
/// peak's bias toward integer pixel positions. Neither stage is moved by one
/// gain and one offset over the window, unless grey values saturate.
///
/// Raises `ValueError` when the correlation stays below `min_score`, or when
/// the window matches better just outside `search` than inside it. Only
/// placements with the whole window inside `curr` are searched: check `status`,
/// or keep the window `search` pixels from every edge.
#[pyfunction]
pub fn displacement(
    py: Python<'_>,
    prev: In2<'_, u8>,
    curr: In2<'_, u8>,
    config: &DisplacementConfig,
) -> PyResult<Displacement> {
    let prev_img = image_from_numpy(py, &prev)?;
    let curr_img = image_from_numpy(py, &curr)?;
    let cfg = config.to_native();
    let d = py
        .detach(|| native_displacement(prev_img.as_view(), curr_img.as_view(), &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Displacement {
        dx: d.shift.x,
        dy: d.shift.y,
        score: d.score,
        status: d.status.as_str(),
    })
}
