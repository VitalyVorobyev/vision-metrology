# Linear Filters & Exact Median

Low-level image filtering in `vm_primitives::filter` provides fast separable convolutions and exact
order-statistic filtering. A `FilterWorkspace` keeps the scratch buffers between frames.

## Separable Linear Convolutions

A 2-D kernel $K$ is **separable** when it factors as an outer product $K = \mathbf{k}_y \mathbf{k}_x^\top$.
Convolving horizontally by width $2r+1$ and then vertically by height $2r+1$ reduces arithmetic cost
from $(2r+1)^2$ multiply-adds per pixel to $2(2r+1)$, and `FilterWorkspace` keeps the
intermediate buffers so that a warmed-up workspace allocates nothing for frames of the same size.

| Operator | Kernel / Scale Parameter | Border Support | Complexity per Pixel |
| --- | --- | --- | --- |
| `box_mean` | Radius $r \ge 0$ (`(2r+1) × (2r+1)` uniform mean) | `Clamp` default; `*_with_border` for `Constant` / `Reflect101` | $O(1)$ running sum (independent of $r$) |
| `binomial` | Even order $k \in \{2, 4, 6, 8, 10, 12\}$ (`C(k, j)/2^k`) | `Clamp` default; `*_with_border` for `Constant` / `Reflect101` | $O(k)$ integer shifts for `u8` |
| `gaussian` | `sigma: f32 > 0`, exact FIR below $\sigma = 8$ ($r = \lceil 3\sigma \rceil$), 3-box cascade from $\sigma = 8$ | `Clamp` default; `*_with_border` for `Constant` / `Reflect101` | $O(\lceil 3\sigma \rceil)$ FIR / $O(1)$ cascade |

For a Gaussian kernel with standard deviation $\sigma$, weights are sampled at integer offsets
$d \in [-r, r]$ and normalized to unit sum:

$$k[d] = \frac{\exp\!\left(-\frac{d^2}{2\sigma^2}\right)}{\sum_{j=-r}^{r} \exp\!\left(-\frac{j^2}{2\sigma^2}\right)}, \qquad r = \lceil 3\sigma \rceil$$

Box mean uses a separable sliding-sum recurrence with constant per-pixel work regardless of window
radius $r$. Binomial smoothing (even `order` in `2..=12`) uses exact integer binomial weights
(`C(order, j) / 2^order`, rounded half up), giving a compact integer-friendly approximation to
small Gaussians ($\sigma = \sqrt{\text{order} / 4}$).

## Exact Median Filtering in $O(1)$ per Radius

Square-window median filtering suppresses salt-and-pepper sensor noise and specular outliers while
preserving sharp step edges — something Gaussian smoothing blurs. A naive $(2r+1)^2$ sort per pixel
degrades quadratically with radius; `vm_primitives::filter::median` dispatches across three exact
algorithms for `u8` images:

| Window Radius | Strategy | Per-Pixel Work | Memory |
| --- | --- | --- | --- |
| $r = 0$ | Identity copy | $1$ copy | None |
| $r = 1$ ($3 \times 3$) | Vectorized sorting network + reuse across adjacent pixels | Minimal compare-exchange | Registers only |
| $2 \le r \le 127$ | Perreault–Hébert $O(1)$ constant-time sliding histogram with L1-cache row stripping and hierarchical $16 \times 16$ coarse/fine bins (`u16` counters) | Independent of $r$ | L1-resident column histograms |
| $128 \le r \le 32{,}767$ | Same Perreault–Hébert constant-time algorithm with `u32` histogram counters (prevents `u16` overflow when $(2r+1)^2 > 65{,}535$) | Independent of $r$ | $O(W)$ column histograms |

Every path computes the **exact** square median `(2r + 1)^2 / 2` order statistic with clamped borders
(or any `BorderMode<u8>`).

<figure>
  <img src="../assets/showcase-morphology.png" alt="Four panels of a circuit board: input, median, top-hat and gradient" width="640" />
  <figcaption>Illustration: input and 3×3 median (top), white top-hat with radius 9 and morphological gradient of the median (bottom). The lower two are brightened for display.</figcaption>
</figure>

### Rust: Zero-Allocation Workspace vs Free Functions

For single-shot calls, free functions allocate and return an `Image`. For frame-rate pipelines, keep a
`FilterWorkspace` and call `*_into` (with an auto-resized `Image::empty()`, or `*_into_view` for
strided `ImageViewMut` buffers). Primary entry points default to `BorderMode::Clamp`; `*_with_border`
and `*_with_border_into` accept an explicit `BorderMode`:

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

let src_u8 = Image::<u8>::new_fill(1280, 1024, 120);
let mut dst_u8 = Image::empty();
let mut dst_f32 = Image::empty();

let mut ws = FilterWorkspace::new();

// Auto-resizes on first call; zero heap allocations once `ws` has warmed up on this frame size.
ws.median_into(&src_u8, 3, &mut dst_u8)?;
ws.gaussian_with_border_into(&src_u8, 1.2, BorderMode::Reflect101, &mut dst_f32)?;
# Ok(())
# }
```

Notice the input types: integer-histogram and rank filters (`box_mean`, `binomial`, `median`, and
van Herk grayscale morphology) operate on `u8` inputs, while continuous-sigma `gaussian` accepts
any `Pixel` (`u8`, `u16`, or `f32`) and returns `Image<f32>`.

### Python

Python exposes matching free functions (`vm.box_mean`, `vm.binomial`, `vm.gaussian`, `vm.median`)
plus a reusable `vm.FilterWorkspace` class for tight frame loops:

```python
import numpy as np
import vision_metrology as vm

img_u8 = np.random.default_rng(0).integers(0, 256, (480, 640), dtype=np.uint8)

flt = vm.FilterWorkspace()
denoised = flt.median(img_u8, radius=3)
smoothed = flt.gaussian(img_u8, sigma=1.2, border="reflect101")
```
