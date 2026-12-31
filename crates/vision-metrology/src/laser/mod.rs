//! Fast laser stripe extraction for industrial machine vision.
//!
//! On each scan line the 1-D derivative-of-Gaussian detector finds the edges, and every rising edge
//! with a falling one 2 to 10 px after it is a candidate. The stripe is then chosen over all lines
//! together: the candidates that follow a smooth course for long enough. The edges of a lit target in view,
//! reflections and noise do not, and lines that have only those give no stripe.
//!
//! Axis modes:
//! - [`ScanAxis::Rows`] is fastest (contiguous row slices).
//! - [`ScanAxis::Cols`] with [`ColAccess::Gather`] gathers column samples.
//! - [`ScanAxis::Cols`] with [`ColAccess::Transposed`] reuses row scanning
//!   when caller supplies a transposed image view.
//!
//! All three give the same samples for the same scan lines.
//!
//! Module layout: `types` holds the public data types and `extractor` the entry point. Of the private
//! modules `scan` reads the lines, `pairing` and `candidates` find the pairs on one, `path` chooses
//! among them, and `postprocess` smooths the result.

mod candidates;
mod extractor;
mod pairing;
mod path;
mod postprocess;
mod scan;
mod types;

#[cfg(test)]
mod input_tests;
#[cfg(test)]
mod target_tests;
#[cfg(test)]
mod tests;

pub use extractor::LaserExtractor;
pub use types::{
    CenterSmoothing, ColAccess, LaserExtractConfig, LaserExtractTuning, LaserLine, LaserSample,
    LaserStripe, ScanAxis,
};
