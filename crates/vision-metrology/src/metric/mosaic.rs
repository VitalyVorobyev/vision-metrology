//! Several cameras' views of one plane on one grid.
// The rule is ADR 0012.

use vm_primitives::{AsImageView, BorderMode, Error, Image, Pixel, Point2f};

use super::distortion::undistort_pixel;
use super::homography::plane_grid_map;
use super::project::pixel_to_plane;
use super::types::{CameraModel, Plane3, PlaneGrid, Pose3};
use crate::warp::Interp;

/// One camera's view of the plane, drawn on the grid of a [`Mosaic`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MosaicView<P> {
    /// The view, with the fill value where the camera does not show the plane.
    pub image: Image<P>,
    /// 255 where the camera shows the plane, 0 elsewhere.
    pub mask: Image<u8>,
    /// How far from the camera's principal point each grid pixel was read, in pixels of the
    /// camera. Infinite where the camera cannot see it from any position in its image plane.
    pub off_axis: Image<f32>,
}

/// Several cameras' views of one plane, put together on one grid by [`mosaic`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Mosaic<P> {
    /// The composite. Every pixel comes from one camera, and none is blended.
    pub image: Image<P>,
    /// The index of the camera that each pixel comes from, or 255 where no camera shows it.
    pub source: Image<u8>,
    /// What each camera shows, in the order of the cameras.
    pub views: Vec<MosaicView<P>>,
}

/// Draw the images of several calibrated cameras on one grid, each pixel from one camera.
///
/// Where several cameras show a grid pixel, it comes from the one that reads it closest to its
/// own principal point, in pixels, and at equal distances from the first of them. A pixel that no
/// camera shows has the value `fill`.
///
/// Nothing is blended, so each pixel belongs to one calibration. Exposure is not
/// matched: a seam shows where two cameras differ in brightness.
///
/// The grid lies on the reference plane `z = 0`. For another plane, multiply each pose by
/// [`Plane3::reference_from_plane`]. **The plane must be the surface that you look at**: off it, each
/// camera shows the part at another place. [`corr::masked_zncc`](crate::corr::masked_zncc) of two
/// views shows that.
///
/// The maps are built anew in each call. The images are sampled as by
/// [`Interp::Bilinear`], without a prefilter.
///
/// # Errors
/// - [`Error::SizeMismatch`] unless there is one image for each camera.
/// - [`Error::InsufficientData`] without a camera.
/// - [`Error::InvalidConfig`] for more than 255 cameras, and for a grid without a size, or with an
///   origin or a scale that is not finite or a scale that is not positive.
///
/// # Example
/// ```
/// use vision_metrology::metric::*;
/// use vision_metrology::Image;
///
/// let camera = CameraModel {
///     intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 320.0, cy: 240.0, skew: 0.0 },
///     ..Default::default()
/// };
/// // Two cameras 200 mm apart, 400 mm above the plane. Each sees 320 × 240 mm.
/// let cameras = [-100.0, 100.0].map(|x| (camera, Pose3::translation(-x, 0.0, 400.0)));
/// let images = [Image::new_fill(640, 480, 80u8), Image::new_fill(640, 480, 90u8)];
///
/// let grid = PlaneGrid::covering(&cameras, &[(640, 480); 2], 0.0, 520)?;
/// let mosaic = mosaic(&cameras, &images, &grid, 0)?;
/// let (image, source) = (mosaic.image.as_view(), mosaic.source.as_view());
/// assert_eq!((image.row(100)[10], source.row(100)[10]), (80, 0));
/// assert_eq!((image.row(100)[510], source.row(100)[510]), (90, 1));
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn mosaic<P: Pixel>(
    cameras: &[(CameraModel, Pose3)],
    images: &[impl AsImageView<Pixel = P>],
    grid: &PlaneGrid,
    fill: P,
) -> Result<Mosaic<P>, Error> {
    paired(cameras, images)?;
    if cameras.len() > usize::from(u8::MAX) {
        return Err(Error::InvalidConfig("a mosaic takes at most 255 cameras"));
    }
    let scale = grid.mm_per_px;
    let finite = grid.origin_mm.iter().all(|v| v.is_finite()) && scale.is_finite();
    if !(finite && scale > 0.0 && grid.w > 0 && grid.h > 0) {
        return Err(Error::InvalidConfig(
            "the grid needs a size, a finite origin and a positive scale",
        ));
    }
    let views = (cameras.iter().zip(images))
        .map(|((camera, pose), image)| view(camera, pose, image, grid, fill))
        .collect::<Result<Vec<_>, _>>()?;

    let mut image = Image::new_fill(grid.w, grid.h, fill);
    let mut source = Image::new_fill(grid.w, grid.h, u8::MAX);
    let mut nearest = vec![f32::INFINITY; grid.w * grid.h];
    // `0u8..` would step past 255 after the last of 255 views.
    for (index, view) in (0..u8::MAX).zip(&views) {
        let out = image.data_mut().iter_mut().zip(source.data_mut());
        let seen = view.image.data().iter().zip(view.mask.data());
        for (((out, seen), &off), nearest) in
            (out.zip(seen).zip(view.off_axis.data())).zip(&mut nearest)
        {
            if *seen.1 != 0 && off < *nearest {
                *nearest = off;
                *out.0 = *seen.0;
                *out.1 = index;
            }
        }
    }
    Ok(Mosaic {
        image,
        source,
        views,
    })
}

fn view<P: Pixel>(
    camera: &CameraModel,
    pose: &Pose3,
    image: impl AsImageView<Pixel = P>,
    grid: &PlaneGrid,
    fill: P,
) -> Result<MosaicView<P>, Error> {
    let map = plane_grid_map(camera, pose, grid);
    let mut drawn = Image::new_fill(grid.w, grid.h, fill);
    let mut mask = Image::new_fill(grid.w, grid.h, 0u8);
    map.apply_with_mask(
        image,
        drawn.data_mut(),
        mask.data_mut(),
        Interp::Bilinear,
        BorderMode::Constant(fill),
    )?;
    let k = &camera.intrinsics;
    let off_axis = (map.coords().iter())
        .map(|p| (p.x - k.cx).hypot(p.y - k.cy))
        .collect();
    Ok(MosaicView {
        image: drawn,
        mask,
        off_axis: Image::from_vec(grid.w, grid.h, off_axis)?,
    })
}

/// One of `items` for each camera, and a camera at all.
fn paired<T>(cameras: &[(CameraModel, Pose3)], items: &[T]) -> Result<(), Error> {
    if cameras.is_empty() {
        return Err(Error::InsufficientData { need: 1, got: 0 });
    }
    if cameras.len() != items.len() {
        return Err(Error::SizeMismatch {
            expected: cameras.len(),
            actual: items.len(),
        });
    }
    Ok(())
}

/// Samples along each side of an image border.
const BORDER_SAMPLES: usize = 40;
/// Rounding of a coordinate on the plane, as a share of the distances it comes from: up to 2.5e-7
/// was measured. A pixel is 1e-5 of them with a lens of 100,000 px focal length.
const ROUNDING: f64 = 1e-6;

impl PlaneGrid {
    /// The grid, `w` pixels wide, that holds what several cameras see of the plane `z = 0`.
    ///
    /// `sizes` are the `(width, height)` of the cameras' images. The grid spans the footprints of
    /// all image borders, and `margin` times their extent more on every side: 0.02 is 2 %. Where
    /// the lens model ends inside the image, the edge of what it covers counts.
    ///
    /// The height follows from the footprint. **A view that reaches the horizon of the plane has a footprint
    /// without an end**, and gives a grid that is very long or very coarse. So does an image one or two
    /// pixels wide. Check `h` and `mm_per_px` before you use it: [`mosaic`] allocates what it asks for.
    ///
    /// # Errors
    /// - [`Error::SizeMismatch`] unless there is one size for each camera, and
    ///   [`Error::InsufficientData`] without a camera.
    /// - [`Error::InvalidConfig`] for a `w` of 0 and for a `margin` that is negative or not
    ///   finite.
    /// - [`Error::Degenerate`] when no camera sees the plane, or only a point of it or a line along
    ///   an axis, up to rounding.
    pub fn covering(
        cameras: &[(CameraModel, Pose3)],
        sizes: &[(usize, usize)],
        margin: f32,
        w: usize,
    ) -> Result<Self, Error> {
        paired(cameras, sizes)?;
        if w == 0 || !(margin.is_finite() && margin >= 0.0) {
            return Err(Error::InvalidConfig(
                "a grid needs a width, and a margin that is finite and not negative",
            ));
        }
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        // The largest number behind a coordinate on the plane, which sets its rounding.
        let mut reach = 0.0f64;
        for ((camera, pose), &(width, height)) in cameras.iter().zip(sizes) {
            if width == 0 || height == 0 {
                continue;
            }
            let corner = Point2f::new((width - 1) as f32, (height - 1) as f32);
            let seen = border(corner)
                .map(|p| covered(camera, corner, p))
                .filter_map(|p| pixel_to_plane(camera, pose, &Plane3::xy(), p))
                .filter(|p| p.x.is_finite() && p.y.is_finite());
            let distance = f64::from(pose.inverse().translation.vector.norm());
            for p in seen {
                reach = reach.max(distance);
                for (axis, v) in [p.x, p.y].map(f64::from).into_iter().enumerate() {
                    low[axis] = low[axis].min(v);
                    high[axis] = high[axis].max(v);
                    reach = reach.max(v.abs());
                }
            }
        }
        // Negative, infinitely, when nothing was seen.
        let extent = [high[0] - low[0], high[1] - low[1]];
        if !extent.iter().all(|&e| e > ROUNDING * reach) {
            return Err(Error::Degenerate("the cameras see no area of the plane"));
        }
        let margin = f64::from(margin);
        let grown = 1.0 + 2.0 * margin;
        let mm_per_px = grown * extent[0] / w as f64;
        Ok(Self {
            origin_mm: Point2f::new(
                (low[0] - margin * extent[0]) as f32,
                (low[1] - margin * extent[1]) as f32,
            ),
            mm_per_px: mm_per_px as f32,
            w,
            h: (grown * extent[1] / mm_per_px).round().max(1.0) as usize,
        })
    }
}

/// Samples along the border of an image whose last pixel is `corner`.
fn border(corner: Point2f) -> impl Iterator<Item = Point2f> {
    (0..BORDER_SAMPLES).flat_map(move |i| {
        let t = i as f32 / (BORDER_SAMPLES - 1) as f32;
        let (u, v) = (t * corner.x, t * corner.y);
        [(u, 0.0), (u, corner.y), (0.0, v), (corner.x, v)].map(|(x, y)| Point2f::new(x, y))
    })
}

/// The border pixel, or, where the lens model does not cover it, the last covered pixel on the
/// way to it from the principal point.
///
/// Only the lens counts here, not the horizon: samples from inside the image would lie anywhere
/// up to infinity on a plane seen across it.
fn covered(camera: &CameraModel, corner: Point2f, border: Point2f) -> Point2f {
    let seen = |p: Point2f| undistort_pixel(camera, p).x.is_finite();
    if seen(border) {
        return border;
    }
    let k = &camera.intrinsics;
    let centre = Point2f::new(k.cx.clamp(0.0, corner.x), k.cy.clamp(0.0, corner.y));
    let at = |t: f32| centre + (border - centre) * t;
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if seen(at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(lo)
}
