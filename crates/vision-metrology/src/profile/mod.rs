//! Measuring on laser profiles in millimetres, and on height maps made of them.
//!
//! A [`Profile`] is one stripe in two dimensions, `x` along it and `y` up, with a gap where a scan
//! line has no point. Its pieces are fitted in ranges that you name, and the dimensions between
//! them carry a standard deviation, as in [`relate`](crate::relate).
//!
//! | Feature | Function |
//! |---|---|
//! | A straight or round piece, a bend radius | [`Profile::line`], [`Profile::circle`] |
//! | Height step | [`step`] |
//! | Gap and flush of two sheets | [`seam`] |
//! | Corner point and angle | [`corner`] |
//! | Highest or lowest point | [`Profile::extremum`] |
//! | Section of a ribbon or a groove | [`Profile::area`] |
//! | End of a face at a sharp edge | [`Profile::end_of_face`] |
//!
//! A [`HeightMap`] is a grid of heights from many profiles:
//!
//! | Feature | Function |
//! |---|---|
//! | Plane under a mask, and the heights over it | [`HeightMap::plane`], [`HeightMap::over`] |
//! | Flatness | [`HeightMap::flatness`] |
//! | Volume over and under a plane | [`HeightMap::volume`] |
//! | Step between two regions | [`plane_step`] |
//! | Regions for `segment` and `morph` | [`HeightMap::between`], [`HeightMap::image`] |
//!
//! Check a value with [`Tolerance::check`](crate::relate::Tolerance::check).
//!
//! **Experimental:** may change in any minor release ([what that means](crate#experimental)).
//! The definitions and the numbers were tested on rendered images of a synthetic
//! scanner only, not on parts of known size.
//!
//! # What the standard deviation says
//! Neighbouring samples of a stripe share speckle and pixels. The covariance of a [`Piece`] allows
//! for it: it is widened by the correlation that the residuals show ([`Piece::correlation`]). It
//! does not hold an error that moves all points together, such as a wrong calibration of the light
//! sheet or of the camera.
//!
//! # Example
//! ```
//! use vision_metrology::Point2f;
//! use vision_metrology::profile::{PieceConfig, Profile, step};
//!
//! // Two levels 1.5 mm apart, sampled every 0.1 mm, each point off by 0.01 mm.
//! let points = (0..200)
//!     .map(|i| {
//!         let level = if i < 100 { 0.0 } else { 1.5 };
//!         let off = if (i / 2) % 2 == 0 { 0.01 } else { -0.01 };
//!         Some(Point2f::new(0.1 * i as f32, level + off))
//!     })
//!     .collect();
//! let profile = Profile::new(points);
//!
//! let cfg = PieceConfig::default();
//! let lower = profile.line(0.5..9.0, &cfg)?.fit?;
//! let upper = profile.line(11.0..19.0, &cfg)?.fit?;
//! let height = step(&lower, &upper, 0.05)?.height.expect("side by side");
//! assert!((height.value - 1.5).abs() < 0.005);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod area;
mod correlation;
mod extremum;
mod frame;
mod height;
mod piece;
mod seam;
mod step;
mod surface;

pub use area::Area;
pub use extremum::{Extreme, Extremum, ExtremumReject};
pub use frame::ProfileFrame;
pub use height::{HeightGrid, HeightMap};
pub use piece::{Piece, PieceConfig, PieceReject, Profile};
pub use seam::{FaceEnd, Seam, SeamReject, Sheet, SheetEdge, seam};
pub use step::{Corner, Step, StepReject, corner, step};
pub use surface::{Flatness, PlaneStep, Volume, plane_step};
