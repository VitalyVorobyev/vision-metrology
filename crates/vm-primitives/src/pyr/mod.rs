//! Image pyramids for coarse-to-fine processing.
//!
//! A [`Pyramid`] halves the image at every level with a 2×2 box mean, and is
//! generic over the source [`Pixel`](crate::raster::Pixel) type: levels are always
//! `f32`, inputs may be `u8`, `u16` or `f32`.
//!
//! ## Decimation policy
//! - Output size is `(w / 2, h / 2)`; a trailing odd column or row is dropped.
//! - Each destination pixel is the mean of one non-overlapping 2×2 block, so
//!   level `L+1` summarises non-overlapping 2×2 neighbourhoods of level `L`.
//! - Integer types round half-up; `f32` scales by `0.25`.
//!
//! ## Coordinates
//! [`level_to_base`] and [`base_to_level`] are the single implementation of the
//! level↔level-0 mapping. Never re-derive it inline.
//!
//! ## Aliasing
//! A box mean has no stop-band. [`PreSmooth`] adds a symmetric discrete
//! binomial low-pass pre-filter (`Binomial121`, `Binomial5`, `Binomial7`, or
//! `BinomialOrder`) before decimation without altering level-0 pixels.
//! It is **off by default**: a stored shape model and the scene it is searched
//! in must share the same kernel.

// Invariants 2 (one coordinate mapping) and 3 (same aliasing on both sides).

mod downsample;
mod pyramid;

pub use pyramid::{PreSmooth, Pyramid, PyramidConfig, base_to_level, level_to_base};
