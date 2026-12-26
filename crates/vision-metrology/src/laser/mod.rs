//! Fast laser stripe extraction for industrial machine vision.
//!
//! Core strategy:
//! - Run 1D DoG edge detection on each scan line.
//! - Select bright-on-dark opposite-polarity edge pairs.
//! - Use an ROI and a predicted centre for speed and robustness.
//!
//! Axis modes:
//! - [`ScanAxis::Rows`] is fastest (contiguous row slices).
//! - [`ScanAxis::Cols`] with [`ColAccess::Gather`] gathers column samples.
//! - [`ScanAxis::Cols`] with [`ColAccess::Transposed`] reuses row scanning
//!   when caller supplies a transposed image view.
//!
//! All three give the same samples for the same scan lines.
//!
//! By default the edges of a lit target or part in view are taken for a stripe where there is
//! none. [`CoarseMethod::NearBrightest`] is for such images.
//!
//! Module layout: `types` holds the public data types, `extractor` the
//! reusable entry points, and the private `scan` / `pairing` / `coarse` /
//! `gather` / `gate` / `postprocess` modules each own one stage of the
//! pipeline. The stages are internal: [`LaserExtractor`] is the surface.

mod coarse;
mod extractor;
mod gate;
mod gather;
mod pairing;
mod postprocess;
mod scan;
mod types;

#[cfg(test)]
mod gate_tests;
#[cfg(test)]
mod input_tests;
#[cfg(test)]
mod target_tests;
#[cfg(test)]
mod tests;

pub use extractor::LaserExtractor;
pub use types::{
    CenterSmoothing, CoarseMethod, ColAccess, LaserExtractConfig, LaserExtractTuning, LaserLine,
    LaserSample, LaserStripe, ScanAxis,
};
