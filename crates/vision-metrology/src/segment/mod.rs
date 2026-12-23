//! Image segmentation.
//!
//! This module provides four segmentation modes, and two ways to turn a region into
//! ordered geometry:
//!
//! 1. **Binary thresholding** — global binary thresholding (`threshold_binary`),
//!    Otsu global optimal threshold (`otsu_threshold`), and adaptive
//!    (local-mean) threshold (`adaptive_threshold`).
//! 2. **Connected-component labeling (CCL)** — two-pass union-find with path
//!    compression; C4 and C8 connectivity.
//! 3. **Watershed** — marker-based priority-queue flood-fill on a relief, such as a
//!    gradient magnitude.
//! 4. **Edgel region growing** — chamfer-distance driven region fill using a
//!    `ContourGraph` as the boundary source.
//! 5. **Region boundaries** — `boundaries` traces each labelled region's outer loop and
//!    holes along pixel-cell boundaries, with exact half-pixel vertices and exact area.
//! 6. **Iso-contours** — `iso_contours` runs marching squares on a scalar image.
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
mod iso;
mod label_map;
mod region;
mod threshold;
mod watershed;

pub use blob::{BlobFeatures, MinAreaRect, blob_features};
pub use boundary::{BoundaryLoop, LoopKind, boundaries, boundaries_of_mask};
pub use ccl::{ComponentStats, component_stats, label_connected_components};
pub use iso::{IsoContour, iso_contours};
pub use label_map::LabelMap;
pub use region::{RegionGrowConfig, grow_regions};
pub use threshold::{AdaptiveThreshConfig, adaptive_threshold, otsu_threshold, threshold_binary};
pub use watershed::watershed;
