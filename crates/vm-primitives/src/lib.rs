#![doc = include_str!("../README.md")]

pub mod edge;
pub mod filter;
pub mod geom;
pub mod morph;
pub mod prep;
pub mod pyr;
pub mod raster;

/// The working set, for `use vm_primitives::prelude::*;`.
///
/// Everything here is also reachable by its module path — the prelude is a
/// convenience, not a second API. Types that only a few callers need
/// (`DirectionField`, `StructuringElement`, the morphology functions) are deliberately left out; import those from their module.
pub mod prelude {
    pub use crate::edge::{
        Edge1DConfig, Edge1DDetector, Edge2DConfig, Edge2DDetector, EdgePolarity, Edgel, SmoothKind,
    };
    pub use crate::filter::FilterWorkspace;
    pub use crate::geom::{
        Circle2f, Conic2f, Ellipse2f, Line2f, OrientedRect2f, Point2f, Rect2f, Similarity2f,
        Slot2f, Vec2f, Vec2fExt,
    };
    pub use crate::pyr::{PreSmooth, Pyramid, PyramidConfig};
    pub use crate::raster::{
        AsImageView, BorderMode, Connectivity, Error, Image, ImageView, ImageViewMut, Pixel,
    };
}

// ---------------------------------------------------------------------------
// Flat re-exports — everything available at crate root
// ---------------------------------------------------------------------------

pub use edge::{
    Derivative1D, DirectionField, Edge1DConfig, Edge1DDetector, Edge2DConfig, Edge2DDetector,
    EdgePeak, EdgePolarity, Edgel, GradientBuffers, HalfContrastConfig, Hysteresis,
    LevelCrossing1D, LevelEdge, LevelOutcome, ProfileSample, ProfileSampler, ProfileSamplerConfig,
    ProfileStation, SmoothKind, Subpix2D, SubpixRefine,
};
// For `vision-metrology` only, not part of the API.
#[doc(hidden)]
pub use edge::{DoGKernel1D, TiledField};
pub use filter::{
    FilterWorkspace, LocalStats, binomial, binomial_with_border, black_hat, black_hat_with_border,
    box_mean, box_mean_with_border, close_gray, close_gray_with_border, dilate_gray,
    dilate_gray_with_border, erode_gray, erode_gray_with_border, gaussian, gaussian_with_border,
    local_stats, local_stats_with_border, median, median_with_border, morph_gradient,
    morph_gradient_with_border, open_gray, open_gray_with_border, top_hat, top_hat_with_border,
};
pub use geom::{
    Affine2f, Circle2f, Conic2f, Ellipse2f, Isometry2f, Isometry3f, Line2f, OrientedRect2f,
    Point2f, Point3f, Polyline2f, Projective2f, Rect2f, Similarity2f, Slot2f, Vec2f, Vec2fExt,
    Vec3f, parabolic_peak_offset, sample_bilinear_at, similarity_from_parts, similarity_parts,
    transform_point, transform_vec, wrap_angle,
};
#[doc(hidden)]
pub use morph::DistanceScratch;
pub use morph::{
    StructuringElement, chamfer_distance, close_binary, dilate_binary, erode_binary,
    euclidean_distance, open_binary, thin_binary,
};
pub use prep::{
    Channel, ChannelOrder, ColorView, Histogram, HistogramBins, ImageCheck, ImageOp, LUMA_BT601,
    LUMA_BT709, ShadingCorrection, ShadingModel, apply_lut, check_image, combine_images,
    combine_with_value, histogram, linear_map, stretch_contrast,
};
pub use pyr::{PreSmooth, Pyramid, PyramidConfig, base_to_level, level_to_base};
pub use raster::{
    AsImageView, BorderMode, Connectivity, Error, Image, ImageView, ImageViewMut, Pixel,
    sample_bicubic, sample_bilinear, sample_nearest,
};
