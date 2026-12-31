//! An edge threshold and its unit, as a config document states it.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vision_metrology::Contrast;

use crate::in_range;

/// An edge threshold, with its unit. A caliper compares it with the derivative of its profile,
/// the shape matcher with the Scharr gradient, which answers a step of height `h` with `16 h`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContrastDoc {
    /// Response in the tool's own unit, on the input pixel scale. Not negative.
    Raw(f32),
    /// Grey levels, of 255: the images here have 8 bits. Not negative.
    GrayLevels(f32),
    /// Fraction of the difference between the image's largest and smallest value,
    /// in `[0, 1]`.
    FractionOfRange(f32),
}

impl From<Contrast> for ContrastDoc {
    fn from(c: Contrast) -> Self {
        match c {
            Contrast::Raw(v) => Self::Raw(v),
            Contrast::GrayLevels { levels, full_scale } => {
                Self::GrayLevels(levels * (full_scale / 255.0))
            }
            Contrast::FractionOfRange(f) => Self::FractionOfRange(f),
            // `Contrast` is non-exhaustive; the defaults are the variants above.
            _ => Self::Raw(0.0),
        }
    }
}

impl From<ContrastDoc> for Contrast {
    fn from(c: ContrastDoc) -> Self {
        match c {
            ContrastDoc::Raw(v) => Self::Raw(v),
            ContrastDoc::GrayLevels(v) => Self::gray_levels(v),
            ContrastDoc::FractionOfRange(f) => Self::FractionOfRange(f),
        }
    }
}

impl ContrastDoc {
    pub(crate) fn validate(self, name: &str) -> Result<(), String> {
        match self {
            Self::Raw(v) | Self::GrayLevels(v) => in_range(name, v, 0.0, 1.0e7),
            Self::FractionOfRange(f) => in_range(name, f, 0.0, 1.0),
        }
    }
}
