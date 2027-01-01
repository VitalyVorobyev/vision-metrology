//! What a search returns.

use vm_primitives::{Point2f, Similarity2f};

use super::constraint::PoseConstraint;

/// One located instance of a [`ShapeModel`](super::ShapeModel).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ShapeMatch {
    /// Maps coordinates of the model frame, those of
    /// [`model_geometry`](super::ShapeModel::model_geometry), to scene coordinates:
    /// `Translation(position) ∘ sR ∘ Translation(−model.origin())`.
    ///
    /// The model frame is the reference image, unless the model has a
    /// [`reference_angle`](super::ShapeModel::reference_angle) or comes from
    /// [`resample_at`](super::ShapeModel::resample_at).
    pub pose: Similarity2f,
    /// Maps coordinates of the reference image to scene coordinates, for any model.
    ///
    /// A point measured in the image the model was taught from, such as a hole beside the edges
    /// that are matched, maps into the scene with `reference_pose * p`. It is what
    /// [`MetrologyModel::apply`](crate::measure::MetrologyModel::apply) takes for objects drawn
    /// in that image. A model from `resample_at` that was stored before format 6 does not know
    /// its reference image: resample it again.
    pub reference_pose: Similarity2f,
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
    /// takes the model's [`origin`](super::ShapeModel::origin). `reference_pose` is `pose`: set
    /// the field for a model whose frame is not that of its reference image.
    pub fn new(
        pose: Similarity2f,
        position: Point2f,
        score: f32,
        support: usize,
        level: usize,
    ) -> Self {
        Self {
            pose,
            reference_pose: pose,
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
