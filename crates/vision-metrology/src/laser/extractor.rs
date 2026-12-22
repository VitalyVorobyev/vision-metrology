//! The reusable [`LaserExtractor`] and its public entry points.

use std::any::Any;
use std::ops::Range;

use vm_primitives::{AsImageView, Edge1DDetector, Error, ImageView, Pixel};

use super::postprocess::{build_points, smooth_valid_centers};
use super::scan::{extract_cols_gather_samples, extract_rows_samples};
use super::types::{CenterSmoothing, ColAccess, LaserExtractConfig, LaserLine, ScanAxis};

/// Reusable laser stripe extractor.
///
/// Reuses detector scratch and a native-width column buffer per pixel type.
/// Column buffers allocate only on first use or growth.
#[derive(Debug, Clone)]
pub struct LaserExtractor {
    detector: Edge1DDetector,
    columns: Columns,
}

// Keep the generic extractor usable across all three sealed Pixel types.
// Type selection occurs once per image, outside the column loop.
#[derive(Debug, Clone, Default)]
struct Columns {
    u8s: Vec<u8>,
    u16s: Vec<u16>,
    floats: Vec<f32>,
}

impl Columns {
    fn buffer<P: Pixel>(&mut self) -> &mut Vec<P> {
        (&mut self.u8s as &mut dyn Any)
            .downcast_mut::<Vec<P>>()
            .or_else(|| (&mut self.u16s as &mut dyn Any).downcast_mut())
            .or_else(|| (&mut self.floats as &mut dyn Any).downcast_mut())
            .expect("one buffer for every sealed Pixel type")
    }
}

/// Resolve the transposed view that [`ColAccess::Transposed`] requires.
///
/// Both failures here are ordinary API misuse -- forgetting the argument, or
/// passing a view that is not actually the transpose -- rather than broken
/// internal invariants, so they are reported instead of asserted.
fn transposed_view<'t, T>(
    img: &ImageView<'_, T>,
    transposed: Option<&'t ImageView<'t, T>>,
) -> Result<&'t ImageView<'t, T>, Error> {
    let img_t = transposed.ok_or(Error::InvalidConfig(
        "ColAccess::Transposed requires a transposed image",
    ))?;
    if img_t.width() != img.height() || img_t.height() != img.width() {
        return Err(Error::InvalidConfig(
            "transposed image dimensions must be the original's, swapped",
        ));
    }
    Ok(img_t)
}

impl Default for LaserExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl LaserExtractor {
    /// Create a new extractor with reusable scratch buffers.
    pub fn new() -> Self {
        Self {
            detector: Edge1DDetector::new(),
            columns: Columns::default(),
        }
    }

    /// Update the Gaussian sigma used by the internal 1-D edge detector.
    pub fn set_sigma(&mut self, sigma: f32) {
        self.detector.set_sigma(sigma);
    }

    /// Extract a laser stripe over `scan_range` rows or columns, from an image
    /// of any [`Pixel`] type.
    ///
    /// Pass `transposed` when using `ColAccess::Transposed` (the transposed
    /// image must have dimensions swapped relative to `img`).
    ///
    /// The result has one sample per scan line of `scan_range`, and none when
    /// the range is empty, which includes a reversed one.
    ///
    /// # Errors
    /// - [`Error::OutOfBounds`] when `scan_range` ends past the image's rows
    ///   (for [`ScanAxis::Rows`]) or columns (for [`ScanAxis::Cols`]).
    /// - [`Error::InvalidConfig`] when `cfg.axis` selects
    ///   `ColAccess::Transposed` but `transposed` is `None`, or when the
    ///   supplied view is not the transpose of `img`.
    pub fn extract_line<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        scan_range: Range<usize>,
        cfg: &LaserExtractConfig,
        transposed: Option<&ImageView<'_, P>>,
    ) -> Result<LaserLine, Error> {
        let img = img.as_view();
        let scan_lines = match cfg.axis {
            ScanAxis::Rows => img.height(),
            ScanAxis::Cols { .. } => img.width(),
        };
        if scan_range.end > scan_lines {
            return Err(Error::OutOfBounds);
        }
        self.detector.set_sigma(cfg.tuning.edge_cfg.sigma);
        let mut samples = match cfg.axis {
            ScanAxis::Rows => extract_rows_samples(&mut self.detector, &img, scan_range, cfg),
            ScanAxis::Cols {
                access: ColAccess::Gather,
            } => extract_cols_gather_samples(
                &mut self.detector,
                &img,
                scan_range,
                cfg,
                self.columns.buffer(),
            ),
            ScanAxis::Cols {
                access: ColAccess::Transposed,
            } => {
                let img_t = transposed_view(&img, transposed)?;
                extract_rows_samples(&mut self.detector, img_t, scan_range, cfg)
            }
        };

        if let CenterSmoothing::Median { half_window } = cfg.tuning.smoothing {
            smooth_valid_centers(&mut samples, half_window);
        }

        let points = build_points(&samples, cfg.axis);
        Ok(LaserLine {
            axis: cfg.axis,
            samples,
            points,
        })
    }
}
