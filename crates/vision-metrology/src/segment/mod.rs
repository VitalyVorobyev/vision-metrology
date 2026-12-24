//! Image segmentation.
//!
//! This module finds regions, selects and measures them, and turns them into ordered
//! geometry:
//!
//! 1. **Binary thresholding** — global binary thresholding (`threshold_binary`),
//!    Otsu global optimal threshold (`otsu_threshold`), and adaptive
//!    (local-mean) threshold (`adaptive_threshold`). For every pixel type: a band between two
//!    levels (`threshold_band`), two levels with hysteresis (`threshold_hysteresis`), and the
//!    contrast to the neighbourhood (`threshold_local_contrast`).
//! 2. **Connected-component labeling (CCL)** — two-pass union-find with path
//!    compression; C4 and C8 connectivity.
//! 3. **Watershed** — marker-based priority-queue flood-fill on a relief, such as a
//!    gradient magnitude.
//! 4. **Edgel region growing** — chamfer-distance driven region fill using a
//!    `ContourGraph` as the boundary source.
//! 5. **Region boundaries** — `boundaries` traces each labelled region's outer loop and
//!    holes along pixel-cell boundaries, with exact half-pixel vertices and exact area.
//! 6. **Iso-contours** — `iso_contours` runs marching squares on a scalar image.
//! 7. **Masks** — set operations (`combine_masks`, `invert_mask`) and hole filling
//!    (`fill_holes`).
//! 8. **Selection** — `keep_regions` keeps the regions that a measurement chose and numbers
//!    them without gaps; `remove_border_regions` drops those that the image cuts off.
//! 9. **Measurement** — `component_stats` and `blob_features` from the shape of a region,
//!    `gray_features` from an image under it, `inscribed_circles` for its thickest place.
//!
//! Labelling, the watershed and region growing return a [`LabelMap`], and everything that
//! measures regions takes one, so their results can be passed on as they are.
//!
//! Boundaries and iso-contours of a mask are priors for placing a measurement on the
//! image the mask came from. They are not measurements of that image.
//!
//! All public functions follow the library's conventions:
//! - Pixel centers at `i as f32`.
//! - Default border mode: `Clamp`.
//! - Hot paths are allocation-free (per-row or per-scan).
//! - Fallible functions return `Result<T, vm_primitives::Error>`.

mod blob;
mod boundary;
mod ccl;
mod flood;
mod gray;
mod inscribed;
mod iso;
mod label_map;
mod levels;
mod local_contrast;
mod mask;
mod region;
mod select;
mod threshold;
mod watershed;
mod window;

pub use blob::{BlobFeatures, MinAreaRect, blob_features};
pub use boundary::{BoundaryLoop, LoopKind, boundaries, boundaries_of_mask};
pub use ccl::{ComponentStats, component_stats, label_connected_components};
pub use gray::{GrayFeatureConfig, GrayFeatures, gray_features};
pub use inscribed::{InscribedCircle, inscribed_circles};
pub use iso::{IsoContour, iso_contours};
pub use label_map::LabelMap;
pub use levels::{threshold_band, threshold_hysteresis};
pub use local_contrast::{Foreground, LocalContrastConfig, threshold_local_contrast};
pub use mask::{MaskOp, combine_masks, fill_holes, invert_mask};
pub use region::{RegionGrowConfig, grow_regions};
pub use select::{keep_regions, remove_border_regions};
pub use threshold::{AdaptiveThreshConfig, adaptive_threshold, otsu_threshold, threshold_binary};
pub use watershed::watershed;
