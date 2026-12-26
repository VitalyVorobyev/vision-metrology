# Interpolation, Pyramids & Warps

Subpixel operators evaluate images at continuous coordinates $(x, y) \in \mathbb{R}^2$ and across
scales. Consistent boundary handling, sampling kernels, and pyramid mappings keep those evaluations
aligned.

## Border Modes & Sampling

Out-of-bounds integer coordinates $i \notin [0, N - 1]$ are resolved by `BorderMode<T>`:

| Variant | Virtual Extension Beyond `[0, N - 1]` | Typical Use |
| --- | --- | --- |
| `BorderMode::Clamp` | Replicates nearest boundary sample ($x_{-1} = x_0$, $x_N = x_{N-1}$) | Default for filters, calipers, local gradients |
| `BorderMode::Constant(v)` | Returns literal fill value `v` | Warps where off-image regions must stay distinct |
| `BorderMode::Reflect101` | Mirrors without duplicating edge pixel (`... c b a b c d c b ...`) | Zero-gradient extrapolation for smooth smoothing kernels |

Given an integer tap policy, continuous coordinates $(x, y)$ are evaluated by three core samplers in
`vm_primitives`:

- **`sample_nearest`** rounds $(x, y)$ to the nearest pixel index `(x.round(), y.round())`.
- **`sample_bilinear`** interpolates across the $2 \times 2$ neighborhood $\lfloor x \rfloor, \lfloor x \rfloor + 1$ and $\lfloor y \rfloor, \lfloor y \rfloor + 1$ with fractional weights $\alpha = x - \lfloor x \rfloor$, $\beta = y - \lfloor y \rfloor$:

$$I(x, y) = (1 - \alpha)(1 - \beta)\,I_{00} + \alpha(1 - \beta)\,I_{10} + (1 - \alpha)\beta\,I_{01} + \alpha\beta\,I_{11}$$

Bilinear interpolation runs in `f32` even for `u8`/`u16` sources, returning smooth values without
integer staircase artifacts inside calipers and derivative profiles.

- **`sample_bicubic`** puts a cubic through four pixels on each axis ($4 \times 4$ in all). For a fraction
  $t$ the weights of the pixels at $-1, 0, 1, 2$ are the Lagrange polynomials

$$-\tfrac{t(t-1)(t-2)}{6}, \quad \tfrac{(t+1)(t-1)(t-2)}{2}, \quad -\tfrac{(t+1)\,t\,(t-2)}{2}, \quad \tfrac{(t+1)\,t\,(t-1)}{6}$$

  It reproduces cubic polynomials and keeps fine texture sharper. Beside a step it overshoots by up to
  6.4 % of the step's height, and by up to 13 % at a corner, so keep it away from masks and labels.

## 2×2 Box-Average Pyramids

`vm_primitives::pyr::Pyramid` reduces image dimensions by a factor of $2$ per level using a
non-overlapping $2 \times 2$ block mean:

$$I_{l+1}(x, y) = \frac{1}{4}\sum_{dy \in \{0,1\}} \sum_{dx \in \{0,1\}} I_l(2x + dx,\; 2y + dy)$$

Trailing odd rows or columns are dropped, and levels are stored as `Image<f32>`. Because a $2 \times 2$
box mean leaves high spatial frequencies weakly attenuated, `PyramidConfig` optionally applies a
symmetric discrete binomial pre-filter before decimation without altering `level(0)` itself:

- `PreSmooth::None` — raw $2 \times 2$ box mean (default).
- `PreSmooth::Binomial121` — 3-tap $[1, 2, 1]/4$ separable pre-filter.
- `PreSmooth::Binomial5` — 5-tap $[1, 4, 6, 4, 1]/16$ Burt–Adelson kernel ($\sigma = 1.0$).
- `PreSmooth::Binomial7` — 7-tap $[1, 6, 15, 20, 15, 6, 1]/64$ kernel ($\sigma \approx 1.22$).
- `PreSmooth::BinomialOrder(order)` — general even order $2\dots 12$ ($3$ to $13$ taps).

When teaching a shape model and searching a scene, both sides must share the same `PreSmooth`
setting so subpixel peaks and coarse-level responses agree.

<figure>
  <img src="../assets/pyramid-levels.png" alt="Five pyramid levels of a circuit board photo" width="640" />
  <figcaption>Illustration: five levels at their true sizes. Each halves the width and height of the one before.</figcaption>
</figure>

### Exact Level ↔ Base Coordinate Mapping

Because pixel $(0, 0)$ at level $1$ averages base pixels $(0, 0), (1, 0), (0, 1), (1, 1)$, its center
sits at $(0.5, 0.5)$ — **not** $(0.0, 0.0)$. For any pyramid level $l \ge 0$ with scale factor $s = 2^l$,
`level_to_base` and `base_to_level` implement the exact inverse pair:

$$x_0 = s \cdot x_l + \frac{s - 1}{2}, \qquad x_l = \frac{x_0 - \frac{s - 1}{2}}{s}$$

Notice how this matches interval arithmetic on cell centers: substituting $x_l = 0$ at $l = 2$ ($s = 4$)
gives $x_0 = \frac{4 - 1}{2} = 1.5$, the exact midpoint of `[0, 1, 2, 3]`. Always call
`level_to_base` and `base_to_level` rather than multiplying or dividing coordinates by $2^l$ alone.

## Image Warping (`warp::Map`)

`vision_metrology::warp::Map` decouples coordinate calculation from pixel gathering. Building a
`Map` evaluates the destination-to-source mapping once on a grid of destination pixel centers `(i, j)`:

$$\text{dst}(x, y) = \text{src}\bigl(\text{map}(x, y)\bigr)$$

Because warping uses backward (`dst -> src`) gather rather than forward scatter, every destination
pixel is written once with zero holes.

| Constructor | Transform Parameterization | Use Case |
| --- | --- | --- |
| `Map::affine(w, h, &dst_to_src)` | `Affine2f` ($2 \times 3$ matrix) | Cropping a found part into its model frame, ROI rotation |
| `Map::projective(w, h, &dst_to_src)` | `Projective2f` ($3 \times 3$ homography) | Bird's-eye plane rectification, perspective unwrap |
| `Map::polar(center, r, phi, w, h)` | Center, radius range (px) and angle range (rad) | Unwrapping circular rings, washers, cans |
| `Map::log_polar(center, r, phi, w, h)` | As `polar`, with logarithmic radius steps | Turning a rotation and scale into a shift |
| `Map::from_fn(w, h, f)` | Any `Fn(f32, f32) -> (f32, f32)` from destination to source | Camera undistortion maps & custom grids |

The pose returned by shape matching carries model coordinates to scene coordinates. In a crop drawn
in the model frame the destination is the model, so that pose already is the `dst -> src` transform.
Take the inverse only when your transform carries the source to the destination.

Calling `map.apply(&src, &mut dst, interp, border)` resamples using `Interp::Nearest`,
`Interp::Bilinear` or `Interp::Bicubic`, while `map.apply_with_mask(...)` outputs a validity mask where a destination pixel
is `255` **only if every source tap** read by the kernel lies inside `src` (all 4 taps for
`Interp::Bilinear`, all 16 for `Interp::Bicubic`). Keeping the validity mask prevents border fill from masquerading as a high-contrast
step edge in downstream calipers or templates.

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

let src = Image::<u8>::new_fill(256, 256, 128);
let part_pose = Similarity2f::new(Vec2f::new(120.0, 95.0), 0.35, 1.0);
let dst_to_src: Affine2f = nalgebra::convert(part_pose); // the model frame is the destination
let map = Map::affine(64, 64, &dst_to_src);

let mut dst = vec![0u8; 64 * 64];
let mut mask = vec![0u8; 64 * 64];
map.apply_with_mask(&src, &mut dst, &mut mask, Interp::Bilinear, BorderMode::Constant(0))?;
# Ok(())
# }
```

When minifying by more than $2\times$, build a `Pyramid` first and sample from the matching coarse
level to prevent aliasing.
