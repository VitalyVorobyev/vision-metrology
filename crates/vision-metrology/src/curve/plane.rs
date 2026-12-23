//! A pixel curve mapped onto a calibrated plane.

use vm_primitives::Error;

use super::Curve;
use crate::metric::{CameraModel, Plane3, Pose3, pixel_to_plane};

impl Curve {
    /// This pixel curve on a calibrated plane, in the plane's coordinates (millimetres):
    /// every vertex goes through [`pixel_to_plane`], and
    /// the open or closed flag is kept.
    ///
    /// Lengths, tangents, normals and curvature of the result are metric, because they
    /// are computed from the mapped points. A pixel-space tangent or normal is not a
    /// metric one under perspective or lens distortion, so take
    /// [`frames`](Curve::frames) from the returned curve and never transform the pixel
    /// curve's. The map is exact per vertex and the result is again a polyline: a
    /// straight pixel segment that is curved in the plane (strong distortion, long
    /// segments) is cut short by its chord, so resample the pixel curve finely enough
    /// first.
    ///
    /// `pose` is the camera-from-reference transform and `plane` is in the reference
    /// frame, as for [`pixel_to_plane`].
    ///
    /// # Errors
    /// [`Error::Degenerate`] when a vertex does not map (its ray is parallel to the
    /// plane or meets it behind the camera, or the lens model cannot place the pixel), when a mapped vertex is not finite, or when
    /// the mapped curve has no length. No vertex is dropped.
    pub fn to_plane(
        &self,
        camera: &CameraModel,
        pose: &Pose3,
        plane: &Plane3,
    ) -> Result<Curve, Error> {
        let mapped = self
            .points
            .iter()
            .map(|&p| pixel_to_plane(camera, pose, plane, p))
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Degenerate("curve point does not map onto the plane"))?;
        Self::build(mapped, self.closed)
    }
}
