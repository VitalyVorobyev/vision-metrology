//! What a search returns.

use vm_primitives::{Point2f, Similarity2f};

use super::constraint::PoseConstraint;

/// One located instance of a [`ShapeModel`](super::ShapeModel).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ShapeMatch {
    /// Maps reference-image coordinates to scene coordinates.
    ///
    /// The model origin is baked in, so a point measured in the reference image
    /// — a fiducial, a measurement ROI corner — maps into the scene with
    /// `pose * p` and no offset bookkeeping:
    /// `Translation(position) ∘ sR ∘ Translation(−model.origin())`.
    pub pose: Similarity2f,
    /// Where the model's reference point landed, in level-0 image coordinates.
    pub position: Point2f,
    /// Similarity score in `[0, 1]`; roughly `1 − occluded_fraction`.
    pub score: f32,
    /// Model points that found any gradient at all.
    ///
    /// `support / point_count` and `score` differ when edges are present but
    /// misoriented, which is the signature of a wrong pose on a busy scene.
    pub support: usize,
    /// Pyramid level the reported score was evaluated at.
    pub level: usize,
    /// How well the edges found in the scene fix this pose. `None` only for a match from
    /// [`new`](Self::new).
    ///
    /// It counts the model points of `level` that lie on a scene edge of their own direction, to
    /// within 30°, with the rotation and the scale free within the ranges of the search. When a cover hides what holds the part in one direction, it falls far below
    /// [that of the model](super::ShapeModel::constraint), while the score only says how much is
    /// hidden.
    pub constraint: Option<PoseConstraint>,
}

impl ShapeMatch {
    /// A match from its stored values, or one made up for a test. The arguments are the
    /// fields, `constraint` is `None`, and nothing is checked: `position` must be where `pose`
    /// takes the model's [`origin`](super::ShapeModel::origin).
    pub fn new(
        pose: Similarity2f,
        position: Point2f,
        score: f32,
        support: usize,
        level: usize,
    ) -> Self {
        Self {
            pose,
            position,
            score,
            support,
            level,
            constraint: None,
        }
    }

    /// Rotation in radians, wrapped to `(-π, π]`.
    #[inline]
    pub fn angle(&self) -> f32 {
        self.pose.isometry.rotation.angle()
    }

    /// Uniform scale factor.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.pose.scaling()
    }
}
