//! Junction-aware contour graph extraction from 2D edgels.
//!
//! This module builds contour topology from integer-grid adjacency while keeping
//! subpixel polyline geometry from `vm_primitives::edge` edgels:
//! - Node pixels are defined by degree `!= 2` in the chosen connectivity.
//! - Degree-2 pixels are traced as chain points between nodes.
//! - Pure loop components (all degree-2) are represented by a loop edge and a
//!   `LoopAnchor` node.
//!
//! [`Connectivity::C8`](vm_primitives::Connectivity::C8) links diagonal neighbours too, and is
//! the default.
//!
//! A boundary is often several edges: it breaks at every junction and at every gap.
//! [`ContourGraph::chains`] joins the edges that continue each other. With the `curve` feature a
//! chain or an edge becomes a `curve::Curve`, for its length, frames and offsets.

#[cfg(feature = "fit")]
mod breaks;
mod build;
mod chain;
#[cfg(feature = "fit")]
mod evidence;
mod graph;
mod grid;
#[cfg(feature = "fit")]
mod joints;
#[cfg(feature = "fit")]
mod moments;
#[cfg(feature = "fit")]
mod primitive;
#[cfg(feature = "fit")]
mod settle;
mod smooth;
#[cfg(feature = "fit")]
mod together;
#[cfg(feature = "fit")]
mod ways;

pub use build::{ContourBuildConfig, build_graph_from_detector_output, build_graph_from_edgels};
pub use chain::{ChainConfig, ChainEdge, ContourChain};
pub use graph::{ContourGraph, EdgeId, GraphEdge, Node, NodeId, NodeKind};
#[cfg(feature = "fit")]
pub use primitive::{
    ArcPrimitive, ContourPrimitive, ContourSegmentConfig, ContourSegments, LineSegmentPrimitive,
    UnexplainedReason, UnexplainedStretch, segment_contour_edge, segment_polyline,
    simplify_polyline_rdp,
};
pub use smooth::smooth_polyline;
