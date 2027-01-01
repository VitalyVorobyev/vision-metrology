//! From a pixel to millimetres on the plane that is measured, by a calibration or by a scale.

use vm_primitives::{Error, Point2f};

use super::project::pixel_to_plane;
use super::types::{CameraModel, Plane3, Pose3};

/// Where a pixel lies on the plane that is measured, in millimetres.
///
/// - [`scale`](Self::scale) needs one number, the millimetres per pixel: for a telecentric lens,
///   or a camera that looks squarely at a flat part.
/// - [`calibrated`](Self::calibrated) needs the camera, its pose and the plane. It takes out a
///   tilt, the perspective and the lens distortion.
///
/// [`fit_circle_on_plane`](super::fit_circle_on_plane),
/// [`fit_line_on_plane`](super::fit_line_on_plane) and `Curve::to_plane` take either.
///
/// ```
/// use vision_metrology::Point2f;
/// use vision_metrology::metric::ImageToPlane;
///
/// let to_mm = ImageToPlane::scale(0.02)?;
/// let mm = to_mm.map(Point2f::new(500.0, 100.0)).expect("a finite pixel");
/// assert!((mm - Point2f::new(10.0, 2.0)).norm() < 1e-6);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageToPlane(Kind);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Scale(f32),
    Calibrated {
        camera: CameraModel,
        pose: Pose3,
        plane: Plane3,
    },
}

impl ImageToPlane {
    /// The same number of millimetres for every pixel: `(x, y)` px lies at
    /// `(x, y) * mm_per_px` mm, with the axes of the image and the origin at the centre of
    /// pixel `(0, 0)`.
    ///
    /// It is right for a square view without lens distortion, of a surface at the distance where the
    /// scale was taken. **An error of the scale is common to all lengths**, and no standard
    /// deviation of a fit holds it.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `mm_per_px` is not finite and positive.
    pub fn scale(mm_per_px: f32) -> Result<Self, Error> {
        if !(mm_per_px.is_finite() && mm_per_px > 0.0) {
            return Err(Error::InvalidConfig(
                "mm_per_px must be finite and positive",
            ));
        }
        Ok(Self(Kind::Scale(mm_per_px)))
    }

    /// The point where the ray of a pixel meets `plane`, exact for every pixel.
    ///
    /// `pose` is camera from reference, and `plane` is in the reference frame. **Its normal must
    /// have unit length**: another length gives wrong positions without an error.
    ///
    /// **Coordinates.** The origin is the point of the plane nearest to the reference origin,
    /// and the axes are those of [`Plane3::reference_from_plane`], in millimetres. For
    /// [`Plane3::xy`] they are the reference frame's own `x` and `y`.
    pub fn calibrated(camera: &CameraModel, pose: &Pose3, plane: &Plane3) -> Self {
        Self(Kind::Calibrated {
            camera: *camera,
            pose: *pose,
            plane: *plane,
        })
    }

    /// The position of `pixel` on the plane, in millimetres.
    ///
    /// `None` for a pixel that is not finite. With a scale also when the position is out of the
    /// range of `f32`. With a calibration also when the ray is parallel to the plane or meets it
    /// behind the camera, and when the lens model cannot place the pixel (see
    /// [`undistort_pixel`](super::undistort_pixel)).
    pub fn map(&self, pixel: Point2f) -> Option<Point2f> {
        match &self.0 {
            Kind::Scale(mm_per_px) => {
                let p = pixel * *mm_per_px;
                (p.x.is_finite() && p.y.is_finite()).then_some(p)
            }
            Kind::Calibrated {
                camera,
                pose,
                plane,
            } => pixel_to_plane(camera, pose, plane, pixel),
        }
    }

    /// Whether a shape on the plane is the shape in the image, in another unit.
    #[cfg(feature = "fit")]
    pub(super) fn is_scale(&self) -> bool {
        matches!(self.0, Kind::Scale(_))
    }

    /// The position of `pixel`, and the length there of one pixel along the unit vector
    /// `across`. A scale is returned as it is, without the rounding of two positions.
    #[cfg(feature = "fit")]
    pub(super) fn map_with_length(
        &self,
        pixel: Point2f,
        across: vm_primitives::Vec2f,
    ) -> Option<(Point2f, f32)> {
        let at = self.map(pixel)?;
        let length = match self.0 {
            Kind::Scale(mm_per_px) => mm_per_px,
            Kind::Calibrated { .. } => (self.map(pixel + across)? - at).norm(),
        };
        Some((at, length))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_multiplies_a_finite_pixel_and_must_be_a_length() {
        let to_mm = ImageToPlane::scale(0.25).expect("a scale");
        let at = |x, y| to_mm.map(Point2f::new(x, y));
        assert_eq!(at(-8.0, 2000.5), Some(Point2f::new(-2.0, 500.125)));
        assert_eq!((at(f32::NAN, 1.0), at(1.0, f32::INFINITY)), (None, None));
        let wide = ImageToPlane::scale(f32::MAX).expect("a scale");
        assert_eq!(wide.map(Point2f::new(0.0, 2.0)), None);
        for bad in [0.0, -0.02, f32::NAN, f32::INFINITY] {
            let refused = ImageToPlane::scale(bad);
            assert!(
                matches!(refused, Err(Error::InvalidConfig(text)) if text.contains("mm_per_px")),
                "{bad}: {refused:?}"
            );
        }
    }
}
