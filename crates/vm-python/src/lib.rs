//! PyO3 Python extension module for the `vision-metrology` library.
//!
//! ## Module: `vision_metrology`
//!
//! This module exposes both object-oriented detector/matcher classes and
//! declarative free functions.

// `#[pyclass(from_py_object)]` generates a `.clone()` when extracting a pyclass by
// value, and clippy (1.99+) reports it as `clone_on_copy` on every `Copy` pyclass.
// The call is in macro output, not in this crate's code.
#![allow(clippy::clone_on_copy)]

mod boundary_py;
mod config;
mod contour_py;
mod convert;
mod corr_py;
mod curve_py;
mod detector;
mod edge1d_py;
mod error;
mod features_py;
mod filter_py;
mod fit_py;
mod functions;
mod height_py;
mod laser_profile_py;
mod laser_py;
mod match_py;
mod measure_py;
mod metric_py;
mod morph_py;
mod mosaic_py;
mod on_plane_py;
mod pose_py;
mod prep_py;
mod profile_py;
mod regions_py;
mod relate_py;
mod repr;
mod rig_py;
mod scale_py;
mod segment;
mod shape;
mod shared;
mod similarity_py;
mod surface_py;
mod translation_py;
mod types;
mod warp_py;

use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

use crate::config::SimilarityConfig;
use crate::config::{MotionNoise, RigPoseConfig, RigPoseTuning, RigSmootherConfig};
use config::{
    Contrast, CorrConfig, CorrSearchTuning, CorrTemplateConfig, CorrTemplateTuning,
    DisplacementConfig, Edge2DConfig, FitConfig, Locate, LogPolarScaleConfig, LsdConfig,
    MeasureConfig, MomentScaleConfig, Refine, RegionCheck, RibbonCaliper, RibbonCapConfig,
    RibbonCapTuning, RibbonConfig, RibbonCoupling, RibbonTuning, ScaleInvariantConfig,
    ShapeModelConfig, ShapeSearchConfig, ShapeSearchTuning, TranslationConfig, TranslationTuning,
};
use corr_py::{CorrMatch, CorrTemplate, Displacement, displacement, find, find_topk};
use curve_py::{Curve, CurveFrames, CurvePoint, NearestPoint, OffsetCurve, OffsetDefect};
use detector::Edge2DDetector;
use match_py::{CropSpec, LevelInfo, ShapeMatcher, ShapeModel};
use measure_py::{
    Caliper, CaliperDiagnostics, CaliperPlacement, CaliperTrace, MeasureRejected, MetrologyError,
    MetrologyModel, MetrologyObject, MetrologyResult, MetrologyShape, ObjectTrace, RibbonCap,
    RibbonCapRejected, RibbonCapTrace, RibbonCapper, RibbonEnd, RibbonEnds, RibbonPass,
    RibbonPassTrace, RibbonSolve, RibbonStationTrace, RibbonTrace, RibbonTracker, TrackedRibbon,
};
use metric_py::{
    BrownConrady5, CameraModel, PinholeIntrinsics, Plane3, PlaneGrid, load_laser_plane,
    load_rig_extrinsics, load_table_calibration, pixel_to_plane, plane_grid_map, plane_to_pixel,
    undistort_map,
};
use profile_py::ProfileSampler;
use rig_py::{RigPoseEstimator, RigSmoothed, RigTrajectory};
use scale_py::{
    ScaleEstimate, estimate_scale_logpolar, estimate_scale_moments, find_scale_invariant_center,
    find_scale_invariant_roi,
};
use segment::{BlobFeatures, MinAreaRect, Segmenter};
use shape::{Fitter, LsdDetector};
use similarity_py::{Similarity, SimilarityEstimator};
use translation_py::{Translation, TranslationEstimator};
use types::{
    ComponentStats, Edgel, LevelEdge, LineSegment, MeasureEdge, MeasurePair, PoseConstraint,
    ShapeMatch,
};
use warp_py::Map;

/// `vision_metrology` — Python bindings for the vision-metrology library.
#[pymodule]
fn vision_metrology(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Config types
    m.add_class::<Edge2DConfig>()?;
    m.add_class::<LsdConfig>()?;
    m.add_class::<FitConfig>()?;
    m.add_class::<Contrast>()?;
    m.add_class::<ShapeModelConfig>()?;
    m.add_class::<ShapeSearchTuning>()?;
    m.add_class::<ShapeSearchConfig>()?;
    m.add_class::<MeasureConfig>()?;
    m.add_class::<Locate>()?;
    m.add_class::<RibbonCaliper>()?;
    m.add_class::<RibbonTuning>()?;
    m.add_class::<RibbonConfig>()?;
    m.add_class::<RibbonCoupling>()?;
    m.add_class::<RibbonCapTuning>()?;
    m.add_class::<RibbonCapConfig>()?;
    m.add_class::<config::EdgeCaliper>()?;
    m.add_class::<config::EdgeExpectation>()?;
    m.add_class::<config::EdgeCoupling>()?;
    m.add_class::<config::EdgeTrackTuning>()?;
    m.add_class::<config::EdgeTrackConfig>()?;
    m.add_class::<CropSpec>()?;
    m.add_class::<CorrTemplateTuning>()?;
    m.add_class::<CorrTemplateConfig>()?;
    m.add_class::<CorrSearchTuning>()?;
    m.add_class::<CorrConfig>()?;
    m.add_class::<Refine>()?;
    m.add_class::<DisplacementConfig>()?;
    m.add_class::<MomentScaleConfig>()?;
    m.add_class::<LogPolarScaleConfig>()?;
    m.add_class::<ScaleInvariantConfig>()?;

    // Stateful classes
    m.add_class::<Edge2DDetector>()?;
    m.add_class::<ProfileSampler>()?;
    m.add_class::<LsdDetector>()?;
    m.add_class::<Fitter>()?;
    m.add_class::<ShapeModel>()?;
    m.add_class::<LevelInfo>()?;
    m.add_class::<ShapeMatcher>()?;
    m.add_class::<Segmenter>()?;
    m.add_class::<Caliper>()?;
    m.add_class::<MetrologyModel>()?;
    m.add_class::<RibbonTracker>()?;
    m.add_class::<RibbonCapper>()?;
    m.add_class::<measure_py::EdgeTracker>()?;
    m.add_class::<measure_py::TrackedEdge>()?;
    m.add_class::<measure_py::EdgeTrace>()?;
    m.add_class::<Map>()?;
    m.add_class::<CorrTemplate>()?;

    // metric: the calibration bridge
    m.add_class::<PinholeIntrinsics>()?;
    m.add_class::<BrownConrady5>()?;
    m.add_class::<CameraModel>()?;
    m.add_class::<Plane3>()?;
    m.add_class::<PlaneGrid>()?;
    m.add_class::<MotionNoise>()?;
    m.add_class::<RigPoseTuning>()?;
    m.add_class::<RigPoseConfig>()?;
    m.add_class::<RigSmootherConfig>()?;
    m.add_class::<RigPoseEstimator>()?;
    m.add_class::<RigTrajectory>()?;
    m.add_class::<RigSmoothed>()?;

    // curve: planar curve geometry
    m.add_class::<Curve>()?;
    m.add_class::<CurveFrames>()?;
    m.add_class::<CurvePoint>()?;
    m.add_class::<NearestPoint>()?;
    m.add_class::<OffsetCurve>()?;
    m.add_class::<OffsetDefect>()?;

    // Result types
    m.add_class::<Edgel>()?;
    m.add_class::<LineSegment>()?;
    m.add_class::<PoseConstraint>()?;
    m.add_class::<ShapeMatch>()?;
    m.add_class::<ComponentStats>()?;
    m.add_class::<MinAreaRect>()?;
    m.add_class::<BlobFeatures>()?;
    m.add_class::<MeasureEdge>()?;
    m.add_class::<LevelEdge>()?;
    m.add_class::<MeasurePair>()?;
    m.add_class::<MetrologyShape>()?;
    m.add_class::<MetrologyObject>()?;
    m.add_class::<MetrologyResult>()?;
    m.add_class::<MetrologyError>()?;
    m.add_class::<CaliperPlacement>()?;
    m.add_class::<CaliperTrace>()?;
    m.add_class::<ObjectTrace>()?;
    m.add_class::<CaliperDiagnostics>()?;
    m.add_class::<TrackedRibbon>()?;
    m.add_class::<RibbonPass>()?;
    m.add_class::<RibbonSolve>()?;
    m.add_class::<RibbonTrace>()?;
    m.add_class::<RibbonPassTrace>()?;
    m.add_class::<RibbonStationTrace>()?;
    m.add_class::<RibbonCap>()?;
    m.add_class::<RibbonEnd>()?;
    m.add_class::<RibbonEnds>()?;
    m.add_class::<RibbonCapTrace>()?;
    m.add_class::<CorrMatch>()?;
    m.add_class::<Displacement>()?;
    m.add_class::<Translation>()?;
    m.add_class::<RegionCheck>()?;
    m.add_class::<TranslationConfig>()?;
    m.add_class::<TranslationTuning>()?;
    m.add_class::<TranslationEstimator>()?;
    m.add_class::<ScaleEstimate>()?;

    // Exceptions
    m.add("ConfigError", m.py().get_type::<error::ConfigError>())?;
    m.add("MeasureRejected", m.py().get_type::<MeasureRejected>())?;
    m.add("RibbonCapRejected", m.py().get_type::<RibbonCapRejected>())?;

    // metric: free functions
    m.add_function(wrap_pyfunction!(pixel_to_plane, m)?)?;
    m.add_function(wrap_pyfunction!(plane_grid_map, m)?)?;
    m.add_function(wrap_pyfunction!(undistort_map, m)?)?;
    m.add_function(wrap_pyfunction!(plane_to_pixel, m)?)?;
    m.add_function(wrap_pyfunction!(load_rig_extrinsics, m)?)?;
    m.add_function(wrap_pyfunction!(load_laser_plane, m)?)?;
    m.add_function(wrap_pyfunction!(load_table_calibration, m)?)?;
    mosaic_py::register(m)?;
    on_plane_py::register(m)?;
    laser_profile_py::register(m)?;
    features_py::register(m)?;
    height_py::register(m)?;
    surface_py::register(m)?;

    // corr: cross-correlation matching + displacement
    m.add_function(wrap_pyfunction!(find, m)?)?;
    m.add_function(wrap_pyfunction!(find_topk, m)?)?;
    m.add_function(wrap_pyfunction!(displacement, m)?)?;

    // scale: estimate-then-verify
    m.add_function(wrap_pyfunction!(estimate_scale_moments, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_scale_logpolar, m)?)?;
    m.add_function(wrap_pyfunction!(find_scale_invariant_roi, m)?)?;
    m.add_function(wrap_pyfunction!(find_scale_invariant_center, m)?)?;

    // Declarative free functions
    functions::register(m)?;

    // Experimental API, outside the compatibility promise. `vision_metrology.experimental`
    // (python/vision_metrology/experimental.py) re-exports this submodule.
    let experimental = PyModule::new(m.py(), "_experimental")?;
    experimental.add_class::<Similarity>()?;
    experimental.add_class::<SimilarityConfig>()?;
    experimental.add_class::<SimilarityEstimator>()?;
    m.add_submodule(&experimental)?;
    Ok(())
}
