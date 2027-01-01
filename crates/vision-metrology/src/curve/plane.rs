//! A pixel curve mapped onto the plane that is measured.

use vm_primitives::Error;

use super::Curve;
use crate::metric::ImageToPlane;

impl Curve {
    /// This pixel curve on the plane that is measured, in the plane's coordinates (millimetres):
    /// every vertex goes through [`ImageToPlane::map`], and the open or closed flag is kept.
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
    /// # Errors
    /// [`Error::Degenerate`] when a vertex does not map (see [`ImageToPlane::map`]), when a
    /// mapped vertex is not finite, or when the mapped curve has no length. No vertex is
    /// dropped.
    pub fn to_plane(&self, image_to_plane: &ImageToPlane) -> Result<Curve, Error> {
        let mapped = self
            .points
            .iter()
            .map(|&p| image_to_plane.map(p))
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Degenerate("curve point does not map onto the plane"))?;
        Self::build(mapped, self.closed)
    }
}
