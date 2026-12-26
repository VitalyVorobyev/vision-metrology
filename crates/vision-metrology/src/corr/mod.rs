//! Cross-correlation matching and inter-frame subpixel displacement.
//!
//! [`CorrTemplate`] prepares a patch of an image once, and [`find`] and [`find_topk`] search it
//! in others with the `corrmatch` engine. Positions are pixel-centre coordinates and angles
//! radians, as in [`crate::matching`].
//!
//! # `corr` vs `matching`
//!
//! [`crate::matching`]'s `ShapeMatcher` compares edge directions. It ignores illumination,
//! tolerates occlusion (`score ≈ 1 - occluded_fraction`), and searches translation, rotation
//! and **uniform scale**. `corr` compares grey levels: it works on texture without clear
//! edges, but [`CorrMetric::Zncc`] tolerates only one gain and one offset over the whole
//! window, not a gradient or a shadow across it, and [`CorrMetric::Ssd`] neither. It has **no
//! scale search**. [`displacement`] tolerates the same gain and offset in its subpixel
//! refinement. Use `corr` for a target of known scale (tracking, small motion between
//! frames, confirming a pose that another stage found) and `matching` for teach-and-find.
//!
//! # Pixel types
//!
//! [`CorrTemplate`] takes `u8`, `u16` and `f32` images and searches scenes of its own type at
//! full precision. A NaN or infinite pixel anywhere in the patch or the scene is an error.
//! [`displacement`] takes the same three, one for both frames.
//!
//! # A match that the image does not fix
//!
//! On a straight edge or stripes the position along them is arbitrary, and the score is high all
//! the same. [`CorrMatch::fixed`] is then `false`, and the status of [`displacement`] is
//! [`DisplacementStatus::NotFixed`]. Both results carry a covariance, which says in which
//! direction. An edge that no lens blurred, or that is drawn without noise, can pass.
//!
//! [`TranslationEstimator`] registers the content of two frames under one mask each, for
//! `u8`, `u16` and `f32`. It reports a typed status, photometry, covariance and regional
//! consistency. The experimental `SimilarityEstimator` (feature `corr-experimental`) adds
//! rotation and scale near a prediction.
//!
//! [`masked_zncc`] searches nothing. It says how well two images of one size agree as they lie.
//!
//! # Quick start
//!
//! ```no_run
//! use vision_metrology::corr;
//! use vision_metrology::prelude::*;
//!
//! # fn main() -> Result<(), vision_metrology::Error> {
//! let reference = Image::<u8>::zeros(640, 480);
//! let rect = Rect2f { x: 280.0, y: 200.0, width: 64.0, height: 64.0 };
//! let template = CorrTemplate::from_image(&reference, rect, &CorrTemplateConfig::default())?;
//!
//! let scene = Image::<u8>::zeros(640, 480);
//! if let Some(m) = corr::find(&template, &scene, &CorrConfig::default())? {
//!     println!("score {:.3} at {:?}", m.score, m.position);
//! }
//! # Ok(())
//! # }
//! ```

mod adapter;
mod config;
mod displacement;
#[cfg(test)]
mod fixtures;
mod masked;
mod plane;
#[cfg(feature = "corr-experimental")]
mod similarity;
mod subpixel;
mod template;
mod translation;

pub use adapter::CorrPixel;
pub use config::{
    CorrConfig, CorrMetric, CorrSearchTuning, CorrTemplateConfig, CorrTemplateTuning,
    DisplacementConfig, Refine,
};
pub use displacement::{Displacement, DisplacementStatus, displacement};
pub use masked::{MaskedZncc, masked_zncc};
#[cfg(feature = "corr-experimental")]
pub use similarity::{Similarity, SimilarityConfig, SimilarityEstimator};
pub use template::{CorrMatch, CorrTemplate, find, find_topk};

pub use translation::{
    RegionCheck, Translation, TranslationConfig, TranslationEstimator, TranslationStatus,
    TranslationTuning,
};
