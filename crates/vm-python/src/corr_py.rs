//! Python bindings for `corr`: cross-correlation matching (`CorrTemplate` /
//! `find` / `find_topk`) and inter-frame subpixel `displacement`.
//!
//! A template takes `uint8`, `uint16` or `float32` and searches scenes of its own dtype.
//! `displacement` takes `uint8` only.

use crate::convert::In2;
use crate::repr::{boolean, opt};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use vision_metrology::corr::{
    CorrTemplate as NativeCorrTemplate, displacement as native_displacement,
    find_topk as native_find_topk,
};

use crate::config::{CorrConfig, CorrTemplateConfig, DisplacementConfig};
use crate::convert::{AnyImage, any_image_from_numpy, image_from_numpy, to_rect, with_any_image};

/// One match: the template's centre in scene coordinates, its rotation
/// (radians, zero unless the search enabled rotation), and a correlation
/// score. Not `ShapeMatch`: `score` is a raw correlation coefficient (ZNCC
/// in `[-1, 1]`, or a negative mean squared difference for `metric='ssd'`), not an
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

enum AnyTemplate {
    U8(NativeCorrTemplate<u8>),
    U16(NativeCorrTemplate<u16>),
    F32(NativeCorrTemplate<f32>),
}

impl From<NativeCorrTemplate<u8>> for AnyTemplate {
    fn from(t: NativeCorrTemplate<u8>) -> Self {
        Self::U8(t)
    }
}

impl From<NativeCorrTemplate<u16>> for AnyTemplate {
    fn from(t: NativeCorrTemplate<u16>) -> Self {
        Self::U16(t)
    }
}

impl From<NativeCorrTemplate<f32>> for AnyTemplate {
    fn from(t: NativeCorrTemplate<f32>) -> Self {
        Self::F32(t)
    }
}

macro_rules! with_template {
    ($template:expr, $t:ident => $body:expr) => {
        match &$template.inner {
            AnyTemplate::U8($t) => $body,
            AnyTemplate::U16($t) => $body,
            AnyTemplate::F32($t) => $body,
        }
    };
}

/// One reference patch, prepared for matching: its pyramid and, when
/// `config.rotation` is set, its renderings at every angle. Build once, reuse
/// across many `find`/`find_topk` calls.
#[pyclass]
pub struct CorrTemplate {
    inner: AnyTemplate,
}

impl CorrTemplate {
    fn dtype(&self) -> &'static str {
        match self.inner {
            AnyTemplate::U8(_) => "uint8",
            AnyTemplate::U16(_) => "uint16",
            AnyTemplate::F32(_) => "float32",
        }
    }

    /// Up to `k` matches in `scene`, which must have the template's dtype.
    fn search(
        &self,
        py: Python<'_>,
        scene: &AnyImage,
        k: usize,
        config: Option<CorrConfig>,
    ) -> PyResult<Vec<CorrMatch>> {
        let cfg = config.unwrap_or_default().to_native()?;
        let found = match (&self.inner, scene) {
            (AnyTemplate::U8(t), AnyImage::U8(s)) => {
                py.detach(|| native_find_topk(t, s.as_view(), k, &cfg))
            }
            (AnyTemplate::U16(t), AnyImage::U16(s)) => {
                py.detach(|| native_find_topk(t, s.as_view(), k, &cfg))
            }
            (AnyTemplate::F32(t), AnyImage::F32(s)) => {
                py.detach(|| native_find_topk(t, s.as_view(), k, &cfg))
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "scene must have the dtype of the template, which is {}",
                    self.dtype()
                )));
            }
        };
        let found = found.map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(found.into_iter().map(CorrMatch::from).collect())
    }
}

#[pymethods]
impl CorrTemplate {
    /// Compiles a reference patch out of a `(H, W)` `uint8`, `uint16` or `float32`
    /// array. `rect` is `(x, y, width, height)`, rounded to whole pixels and clamped
    /// to the image.
    #[new]
    #[pyo3(signature = (image, rect, config=None))]
    pub fn new(
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        rect: (f32, f32, f32, f32),
        config: Option<CorrTemplateConfig>,
    ) -> PyResult<Self> {
        let image = any_image_from_numpy(py, image)?;
        let cfg = config.unwrap_or_default().to_native()?;
        let inner = py.detach(|| {
            with_any_image!(&image, view => {
                NativeCorrTemplate::from_image(view, to_rect(rect), &cfg).map(AnyTemplate::from)
            })
        });
        let inner = inner.map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Template width in pixels, as compiled (the rounded `rect`).
    #[getter]
    pub fn width(&self) -> usize {
        with_template!(self, t => t.width())
    }

    /// Template height in pixels, as compiled (the rounded `rect`).
    #[getter]
    pub fn height(&self) -> usize {
        with_template!(self, t => t.height())
    }

    /// Whether this template was compiled with rotation support.
    #[getter]
    pub fn is_rotated(&self) -> bool {
        with_template!(self, t => t.is_rotated())
    }

    fn __repr__(&self) -> String {
        format!(
            "CorrTemplate(width={}, height={}, rotated={}, dtype='{}')",
            self.width(),
            self.height(),
            boolean(self.is_rotated()),
            self.dtype()
        )
    }
}

/// Finds `template`'s best match in a `(H, W)` scene of the template's dtype; `None` when there
/// is none: every score is below `config.min_score`, the scene has no contrast, or it is
/// smaller than the template.
#[pyfunction]
#[pyo3(signature = (template, scene, config=None))]
pub fn find(
    py: Python<'_>,
    template: &CorrTemplate,
    scene: &Bound<'_, PyAny>,
    config: Option<CorrConfig>,
) -> PyResult<Option<CorrMatch>> {
    let scene = any_image_from_numpy(py, scene)?;
    Ok(template.search(py, &scene, 1, config)?.first().copied())
}

/// Finds up to `k` matches in a `(H, W)` scene of the template's dtype, best score first;
/// an empty list when there is none.
#[pyfunction]
#[pyo3(signature = (template, scene, k, config=None))]
pub fn find_topk<'py>(
    py: Python<'py>,
    template: &CorrTemplate,
    scene: &Bound<'py, PyAny>,
    k: usize,
    config: Option<CorrConfig>,
) -> PyResult<Bound<'py, PyList>> {
    let scene = any_image_from_numpy(py, scene)?;
    PyList::new(py, template.search(py, &scene, k, config)?)
}

/// Subpixel shift from `prev` to `curr`: `(dx, dy)` in pixels, plus the
/// stage-1 (corrmatch ZNCC) score of the match. Stage 2 (Lucas-Kanade, when
/// `config.refine` requests it) only refines `(dx, dy)` — it has no score of its own.
///
/// Check `status` first: only "accepted" is a measurement. The others are "low_texture"
/// (`dx`, `dy` and `score` are `None`), "low_score", "search_boundary" and "image_edge".
#[pyclass(get_all, skip_from_py_object)]
#[derive(Debug, Clone, Copy)]
pub struct Displacement {
    pub dx: Option<f32>,
    pub dy: Option<f32>,
    pub score: Option<f32>,
    pub status: &'static str,
}

#[pymethods]
impl Displacement {
    fn __repr__(&self) -> String {
        format!(
            "Displacement(dx={}, dy={}, score={}, status='{}')",
            opt(&self.dx),
            opt(&self.dy),
            opt(&self.score),
            self.status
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
/// A window that is not found is a result, whose `status` says why: a correlation below
/// `min_score` ("low_score"), or a window that matches better just outside `search` than
/// inside it ("search_boundary"). Only placements with the whole window inside `curr` are
/// searched: check `status`, or keep the window `search` pixels from every edge. Raises
/// `ValueError` for a window or a search radius that does not fit the images.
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
        dx: d.shift.map(|s| s.x),
        dy: d.shift.map(|s| s.y),
        score: d.score,
        status: d.status.as_str(),
    })
}
