# Coordinates, Buffers & Conventions

Every measurement error caused by a half-pixel offset or an inverted angle compounds down a
metrology pipeline. `vision-metrology` enforces one spatial convention across all modules so
edgels, contours, geometric fits, calipers, shape templates, warps, and camera projections compose
directly.

## Pixel-Center Coordinate System

Integer pixel coordinates $(x, y)$ identify the **center** of pixel `(x, y)`, not its top-left
corner. A pixel covers the unit square centered on $(x, y)$:

$$[x - 0.5,\; x + 0.5] \times [y - 0.5,\; y + 0.5]$$

- `+x` increases rightward across columns `0 .. width - 1`.
- `+y` increases downward across rows `0 .. height - 1`.
- For an image of dimensions $W \times H$, the outer image boundary spans $[-0.5, W - 0.5] \times [-0.5, H - 0.5]$, and its geometric center sits at $\left(\frac{W - 1}{2}, \frac{H - 1}{2}\right)$.

<figure>
  <img src="../figures/pixel-center.svg" alt="Pixel-center coordinate diagram" width="460" />
  <figcaption>Pixel `(0, 0)` spans `[-0.5, +0.5]²`; neighboring integer coordinates lie 1.0 px apart.</figcaption>
</figure>

Three consequences matter in practice:

1. **Synthetic ground truth:** when rendering an anti-aliased test circle at `(cx, cy)`, evaluate distance to `(x as f32, y as f32)`, never `(x + 0.5, y + 0.5)`.
2. **Pyramid alignment:** downsampling by a $2 \times 2$ box average shifts integer coordinates cleanly via the level mapping covered in [Interpolation, Pyramids & Warps](interpolation-pyramids.md).
3. **Boxes of pixels:** a region of interest and the bounding box of a region name whole pixels. `Rect2f { x: 4, width: 6, .. }` is columns 4 to 9, whose outline runs from 3.5 to 9.5. Points, fits and `MinAreaRect` are in pixel-centre coordinates.

## Image Storage & Zero-Copy Views

`vm_primitives::Image<T>` owns a tightly packed row-major `Vec<T>` buffer (`stride == width`),
while `ImageView<'a, T>` and `ImageViewMut<'a, T>` represent borrowed, possibly **strided** slices
(for example, zero-copy crops into a larger image, or camera buffers with row padding):

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::{Image, ImageView};

let img = Image::<u8>::new_fill(640, 480, 128);
let view: ImageView<'_, u8> = img.as_view();
let sub = view.subview(100, 50, 200, 120)?; // x, y, width, height; the stride stays 640
# assert_eq!((sub.width(), sub.height(), sub.stride()), (200, 120, 640));
# Ok(())
# }
```

- Algorithms that are generic over the pixel type accept `vm_primitives::Pixel`: `u8`, `u16` and `f32`. A label map is a [`LabelMap`](../segmentation/regions-and-blobs.md#label-maps), one `u32` per pixel.
- Prefer passing `&ImageView` over cloning sub-images.
- In Python, images are 2-D NumPy arrays. Each call copies the array into an `Image`. Any memory layout works, including a crop, a transpose or a Fortran-ordered array, in either byte order; a C-ordered array in native byte order converts fastest. The mask of a `numpy.ma` masked array is ignored, so fill the masked values first or pass a `mask` argument where a function has one.

## Numeric Precision & Angle Conventions

| Quantity | Type | Why |
| --- | --- | --- |
| Image buffers & subpixel coordinates | `f32` (`Point2f`, `Vec2f`, `Circle2f`, `Line2f`, `Ellipse2f`) | Cache efficiency and SIMD-friendly layouts (`~10⁻⁷` relative precision suffices for 10⁴ px frames) |
| Moment sums, Gaussian/convolution accumulation, nonlinear solves | `f64` internally | Prevents catastrophic cancellation and bias in Gauss–Newton updates, Taubin/Fitzgibbon eigenproblems, and wide calipers |

All 2-D transforms (`Isometry2f`, `Similarity2f`, `Affine2f`, `Projective2f` re-exported from
`nalgebra`) operate in pixel-center coordinates:

- Angles $\theta$ are measured in **radians**, positive clockwise in image coordinates (`+x` toward `+y`), consistent with $\operatorname{atan2}(y, x)$.
- `wrap_angle(theta)` normalizes angles to $(-\pi, \pi]$.
- Decompose and reconstruct similarity transforms unambiguously with `similarity_parts` and `similarity_from_parts`:

$$\mathbf{T}(s, \theta, \mathbf{t}) \begin{bmatrix} x \\ y \end{bmatrix} = s \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} t_x \\ t_y \end{bmatrix}$$

## Determinism & Workspace Reuse

Production inspection loops frequently run inside a 20–30 ms frame budget. Rather than allocating
scratch buffers on every frame, stateful detectors and workspaces own reusable buffers and expose
`*_into` or `&mut self` entry points:

- `FilterWorkspace` (`box_mean_into`, `binomial_into`, `gaussian_into`, `median_into`, grayscale morphology `*_into`)
- `Edge2DDetector` (internal gradient, magnitude, NMS, and hysteresis stacks)
- `Pyramid` (reused level storage across frames)
- `ShapeMatcher`, `MetrologyModel`, `TranslationEstimator`, `BeadTracker`

Algorithms do not draw from entropy sources (`OsRng` or `rand::thread_rng`); randomized estimators
such as RANSAC use deterministic seeded LCGs so unit tests, accuracy gates, and customer replay logs
remain reproducible.
