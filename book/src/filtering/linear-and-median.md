# Linear Filters & Exact Median

Low-level image filtering in `vm_primitives::filter` provides fast separable convolutions and exact
order-statistic filtering for both `u8` and `f32` images, with zero-allocation `FilterWorkspace` reuse.

## Separable Linear Convolutions

A 2-D kernel $K$ is **separable** when it factors as an outer product $K = \mathbf{k}_y \mathbf{k}_x^\top$.
Convolving horizontally by width $2r+1$ and then vertically by height $2r+1$ reduces arithmetic cost
from $(2r+1)^2$ multiply-adds per pixel to $2(2r+1)$, and `FilterWorkspace` holds a single `f32` (or
`i32` fixed-point for `u8`) scratch buffer so no intermediate allocation occurs across frames.

| Operator | Kernel / Scale Parameter | Border Support | Complexity per Pixel |
| --- | --- | --- | --- |
| `box_mean` | Radius $r \ge 0$ (`(2r+1) × (2r+1)` uniform mean) | `Clamp`, `Constant`, `Reflect101` | $O(1)$ running sum (independent of $r$) |
| `binomial` | Order $k \in [1, 4]$ (`[1,2,1]/4` repeated) | `Clamp`, `Constant`, `Reflect101` | $O(k)$ integer shifts for `u8` |
| `gaussian` | $\sigma > 0$, truncated at radius $r = \lceil 3\sigma \rceil$ | `Clamp`, `Constant`, `Reflect101` | $O(\lceil 3\sigma \rceil)$ separable |

For a Gaussian kernel with standard deviation $\sigma$, weights are sampled at integer offsets
$d \in [-r, r]$ and normalized to unit sum:

$$k[d] = \frac{\exp\!\left(-\frac{d^2}{2\sigma^2}\right)}{\sum_{j=-r}^{r} \exp\!\left(-\frac{j^2}{2\sigma^2}\right)}, \qquad r = \lceil 3\sigma \rceil$$

Box mean uses a separable sliding-sum recurrence with constant per-pixel work regardless of window
radius $r$. Binomial smoothing (`order = 1..=4`) uses exact normalized `[1, 2, 1] / 4` passes, giving a
compact integer-friendly approximation to small Gaussians ($\sigma \approx \sqrt{k / 2}$).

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

### Rust: Zero-Allocation Workspace vs Free Functions

For single-shot calls, free functions allocate and return an `Image`. For frame-rate pipelines, keep a
`FilterWorkspace` and call `*_into`:

```rust
use vision_metrology::{BorderMode, Image};
use vision_metrology::vm_primitives::filter::FilterWorkspace;

let src_u8 = Image::<u8>::new_fill(1280, 1024, 120);
let mut dst_u8 = Image::<u8>::new_fill(1280, 1024, 0);
let src_f32 = Image::<f32>::new_fill(1280, 1024, 120.0);
let mut dst_f32 = Image::<f32>::new_fill(1280, 1024, 0.0);

let mut ws = FilterWorkspace::new();

// Zero heap allocations once `ws` has warmed up on this frame size.
ws.median_into(&src_u8.as_view(), 3, BorderMode::Clamp, &mut dst_u8.as_view_mut())?;
ws.gaussian_into(&src_f32.as_view(), 1.2, BorderMode::Reflect101, &mut dst_f32.as_view_mut())?;
```

Notice the input types: integer-histogram and rank filters (`box_mean`, `binomial`, `median`, and
van Herk grayscale morphology) operate on `u8` views, while continuous-sigma `gaussian` operates
on `f32` views.

### Python

Python exposes matching free functions (`vm.box_mean`, `vm.binomial`, `vm.gaussian`, `vm.median`)
plus a reusable `vm.FilterWorkspace` class for tight frame loops:

```python
import vision_metrology as vm

flt = vm.FilterWorkspace()
denoised = flt.median(img_u8, radius=3)
smoothed = flt.gaussian(img_f32, sigma=1.2, border="reflect101")
```
