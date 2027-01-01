#![doc = include_str!("../README.md")]

#[cfg(feature = "contour")]
pub mod contour;
#[cfg(any(feature = "matching", feature = "measure"))]
mod contrast;
#[cfg(feature = "corr")]
pub mod corr;
#[cfg(feature = "curve")]
pub mod curve;
#[cfg(feature = "fit")]
pub mod fit;
#[cfg(feature = "laser")]
pub mod laser;
#[cfg(feature = "lsd")]
pub mod lsd;
#[cfg(feature = "matching")]
pub mod matching;
#[cfg(feature = "measure")]
pub mod measure;
#[cfg(feature = "metric")]
pub mod metric;
#[cfg(feature = "profile")]
pub mod profile;
#[cfg(feature = "relate")]
pub mod relate;
#[cfg(feature = "scale")]
pub mod scale;
#[cfg(feature = "segment")]
pub mod segment;
#[cfg(feature = "surface")]
pub mod surface;
#[cfg(feature = "warp")]
pub mod warp;

/// The lower crate, re-exported whole so one dependency is enough.
///
/// Reach anything not in the curated list below through this: e.g.
/// `vision_metrology::vm_primitives::sample_bilinear`.
pub use vm_primitives;

/// The working set, for `use vision_metrology::prelude::*;`.
///
/// Each group follows its module's feature gate, so the prelude shrinks with
/// the build rather than failing it. Everything here is also reachable at its
/// module path — the prelude is a convenience, not a second API. Free
/// functions whose names say nothing out of context (`corr::find`,
/// `corr::displacement`) stay at their module path.
// Invariant 17: an explicit list, also for the primitives, so nothing added to
// `vm-primitives` lands here unseen.
pub mod prelude {
    pub use vm_primitives::{
        Affine2f, AsImageView, BorderMode, ChannelOrder, Circle2f, ColorView, Conic2f,
        Connectivity, Edge1DConfig, Edge1DDetector, Edge2DConfig, Edge2DDetector, EdgePolarity,
        Edgel, Ellipse2f, Error, FilterWorkspace, Hysteresis, Image, ImageCheck, ImageOp,
        ImageView, ImageViewMut, Isometry2f, LUMA_BT601, Line2f, OrientedRect2f, Pixel, Point2f,
        Polyline2f, PreSmooth, Projective2f, Pyramid, PyramidConfig, Rect2f, ShadingCorrection,
        Similarity2f, Slot2f, SmoothKind, StructuringElement, SubpixRefine, Vec2f, Vec2fExt,
        binomial, black_hat, box_mean, chamfer_distance, check_image, close_binary, close_gray,
        combine_images, combine_with_value, dilate_binary, dilate_gray, erode_binary, erode_gray,
        euclidean_distance, gaussian, linear_map, median, morph_gradient, open_binary, open_gray,
        stretch_contrast, thin_binary, top_hat,
    };

    #[cfg(any(feature = "matching", feature = "measure"))]
    pub use crate::Contrast;
    #[cfg(all(feature = "contour", feature = "fit"))]
    pub use crate::contour::{
        ArcPrimitive, ContourPrimitive, ContourSegmentConfig, ContourSegments,
        LineSegmentPrimitive, UnexplainedReason, UnexplainedStretch, segment_contour_edge,
        segment_polyline, simplify_polyline_rdp,
    };
    #[cfg(feature = "contour")]
    pub use crate::contour::{
        ChainConfig, ContourBuildConfig, ContourChain, ContourGraph, build_graph_from_edgels,
        smooth_polyline,
    };
    #[cfg(feature = "corr")]
    pub use crate::corr::{
        CorrConfig, CorrMatch, CorrTemplate, CorrTemplateConfig, Displacement, DisplacementConfig,
        DisplacementStatus, Refine, TranslationConfig, TranslationEstimator,
    };
    #[cfg(feature = "curve")]
    pub use crate::curve::{
        Curve, CurveFrames, CurvePoint, NearestPoint, OffsetConfig, OffsetCurve, Side,
    };
    #[cfg(feature = "fit")]
    pub use crate::fit::{
        Fit, FitConfig, PlaneFit, RansacConfig, RectFit, RigidFit, RobustLoss, SimilarityFit,
        SlotFit, fit_circle, fit_ellipse, fit_line, fit_plane, fit_rect, fit_rigid, fit_similarity,
        fit_slot,
    };
    #[cfg(feature = "laser")]
    pub use crate::laser::{LaserExtractConfig, LaserExtractor, LaserLine};
    #[cfg(feature = "lsd")]
    pub use crate::lsd::{LineSegment2f, LsdConfig, LsdDetector};
    #[cfg(feature = "matching")]
    pub use crate::matching::{
        CropSpec, Polarity, Refinement, ShapeMatch, ShapeMatcher, ShapeModel, ShapeModelBuilder,
        ShapeModelConfig, ShapeModelTuning, ShapeSearchConfig, ShapeSearchTuning,
    };
    #[cfg(feature = "measure")]
    pub use crate::measure::{
        Caliper, Derivative, EdgeReject, EdgeSelect, EdgeSequence, EdgeTrackConfig, EdgeTracker,
        Locate, MeasureConfig, MeasureEdge, MeasureRect, MeasureStrip, MetrologyFit,
        MetrologyModel, MetrologyObject, MetrologyResult, MetrologyShape, PolaritySelect,
        RejectReason, RibbonCapConfig, RibbonCapReject, RibbonCapper, RibbonConfig, RibbonReject,
        RibbonStop, RibbonTracker, TrackedEdge, TrackedRibbon,
    };
    #[cfg(feature = "metric")]
    pub use crate::metric::{
        BrownConrady5, CameraModel, LaserPlane, PinholeIntrinsics, Plane3, PlaneGrid, Pose3,
        distort_pixel, homography_plane_to_image, pixel_to_plane, pixel_to_ray, plane_grid_map,
        ray_plane_intersect, undistort_map, undistort_pixel,
    };
    #[cfg(all(feature = "metric", feature = "laser"))]
    pub use crate::metric::{LaserProfile, LaserProfileConfig, laser_line_to_profile};
    #[cfg(feature = "relate")]
    pub use crate::relate::{
        Measured, Tolerance, circle_circle_distance, diameter, gap, line_circle_distance,
        line_line_angle, line_line_intersection, point_line_distance, point_point_distance,
    };
    #[cfg(feature = "scale")]
    pub use crate::scale::{
        ScaleEstimate, ScaleHint, ScaleInvariantConfig, estimate_scale_logpolar,
        estimate_scale_moments, find_scale_invariant,
    };
    #[cfg(feature = "segment")]
    pub use crate::segment::{
        AdaptiveThreshConfig, BlobFeatures, BoundaryLoop, ComponentStats, Foreground,
        GrayFeatureConfig, GrayFeatures, InscribedCircle, IsoContour, LabelMap,
        LocalContrastConfig, LoopKind, MaskOp, MinAreaRect, adaptive_threshold, blob_features,
        boundaries, boundaries_of_mask, combine_masks, component_stats, fill_holes, gray_features,
        inscribed_circles, invert_mask, iso_contours, keep_regions, label_components,
        otsu_threshold, remove_border_regions, threshold_band, threshold_binary,
        threshold_hysteresis, threshold_local_contrast, watershed,
    };
    #[cfg(feature = "surface")]
    pub use crate::surface::{InspectConfig, Inspection, Limit, ReferenceModel, SurfaceInspector};
    #[cfg(feature = "warp")]
    pub use crate::warp::{Interp, Map};
}

#[cfg(any(feature = "matching", feature = "measure"))]
pub use contrast::Contrast;

// The primitive *types* most callers of this crate need by name (invariant 17).
// Deliberately an explicit list rather than a glob: a glob would make every
// addition to `vm-primitives` a potential name collision here, and hide what
// this crate's surface actually is. Free functions (sampling, angle and
// similarity helpers) stay at their `vm_primitives` path.
pub use vm_primitives::{
    Affine2f, AsImageView, BorderMode, Circle2f, Conic2f, Connectivity, Edge1DConfig,
    Edge1DDetector, Edge2DConfig, Edge2DDetector, EdgePolarity, Edgel, Ellipse2f, Error,
    FilterWorkspace, Image, ImageView, ImageViewMut, Isometry2f, Isometry3f, Line2f,
    OrientedRect2f, Pixel, Point2f, Point3f, Polyline2f, PreSmooth, Projective2f, Pyramid,
    PyramidConfig, Rect2f, Similarity2f, Slot2f, SmoothKind, SubpixRefine, Vec2f, Vec2fExt, Vec3f,
};
