//! Line-segment detection (LSD).
//!
//! Conic and ellipse fitting live in [`fit`](crate::fit); this module is the
//! one detector.
//!
//! ## Line Segment Detection (LSD)
//! [`LsdDetector`] implements gradient-coherence region growing with NFA
//! (Number of False Alarms) validation. Segments are returned as
//! [`LineSegment2f`] with subpixel endpoints, support-region width, and NFA
//! score.
//!
//! ```rust
//! use vision_metrology::lsd::{LsdConfig, LsdDetector};
//! use vm_primitives::{Image, Point2f};
//!
//! // Build a 64×64 image with a horizontal step edge at y=32.
//! let w = 64usize;
//! let h = 64usize;
//! let data: Vec<u8> = (0..h).flat_map(|y| {
//!     let v: u8 = if y >= 32 { 255 } else { 0 };
//!     vec![v; w]
//! }).collect();
//! let img = Image::from_vec(w, h, data).expect("valid image");
//!
//! let mut det = LsdDetector::new();
//! let cfg = LsdConfig { downscale_levels: 0, ..LsdConfig::default() };
//! let segs = det.detect(&img.as_view(), &cfg)?;
//! // At least one segment should be detected on a clean step edge.
//! assert!(!segs.is_empty());
//! # Ok::<(), vm_primitives::Error>(())
//! ```
//!
//! ## Coordinate conventions
//! All types follow the pixel-center convention: integer coordinate `i` refers
//! to the **center** of pixel `i`. Subpixel positions are `i as f32 + delta`
//! where `delta ∈ [-0.5, 0.5]`.
//!
//! ## Border mode
//! Gradient computation in LSD uses `Clamp` border replication (consistent
//! with `vm_primitives::edge` and `vm_primitives::raster`).
//!
//! ## Allocation policy
//! All per-frame scratch allocations (level-line field, region buffers, seed
//! order) are owned by [`LsdDetector`] and reused across `detect` calls. Only
//! the output `Vec<LineSegment2f>` is allocated per call.

mod detect;
mod field;
mod nfa;
mod rect;
mod region;
#[cfg(test)]
mod tests;

pub use detect::{LineSegment2f, LsdConfig, LsdDetector};
