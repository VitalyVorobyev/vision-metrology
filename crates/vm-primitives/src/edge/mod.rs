//! 1D and 2D edge primitives for high-throughput metrology.
//!
//! - [`Edge1DDetector`]: subpixel derivative peaks on a 1-D signal.
//! - [`LevelCrossing1D`]: level crossings on a 1-D profile — the end levels, every
//!   interpolated crossing of a level, and an edge refined to its local half-contrast
//!   crossing.
//! - [`Edge2DDetector`]: subpixel 2-D edgels; [`DirectionField`]: dense gradient
//!   directions.
//! - [`ProfileSampler`]: a continuous derivative-of-Gaussian profile, and the smoothed
//!   intensity, at any point along any direction, honouring a validity mask.
//!
//! Coordinates follow pixel-center convention: sample `signal[i]` is located at
//! position `x = i`.
//!
//! Thresholds in [`Edge1DConfig`] default to zero. In production,
//! configure thresholds for your sensor/illumination or add auto-thresholding
//! on top.

// Submodules are private: every name lives at `edge::…`, one canonical path
// (invariant 17). The split is a file-size concern, not an API one.
mod conv1d;
mod edge1d;
mod edge2d;
mod gradient;
mod kernels1d;
mod level1d;
mod profile;

pub use edge1d::{
    Derivative1D, Edge1DConfig, Edge1DDetector, EdgePeak, EdgePolarity, SubpixRefine,
};
pub use edge2d::{
    Edge2DConfig, Edge2DDetector, Edgel, GradientBuffers, Hysteresis, SmoothKind, Subpix2D,
};
pub use gradient::DirectionField;
// Public because `vision-metrology` builds on them, and hidden because nobody else has to.
#[doc(hidden)]
pub use gradient::TiledField;
#[doc(hidden)]
pub use kernels1d::DoGKernel1D;
pub use level1d::{HalfContrastConfig, LevelCrossing1D, LevelEdge, LevelOutcome};
pub use profile::{ProfileSample, ProfileSampler, ProfileSamplerConfig, ProfileStation};
