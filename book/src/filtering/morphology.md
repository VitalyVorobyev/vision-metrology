# Morphological Filtering

Morphological operators probe an image with a structuring element $B$ to suppress small bright or dark
structures, normalize uneven illumination, bridge gaps, or extract clean binary silhouettes.
`vision-metrology` splits morphology into two specialized paths:

- **Binary morphology (`vm_primitives::morph`)** for foreground masks (`0` / non-zero `u8`), supporting square and disk structuring elements, Zhang–Suen thinning, and chamfer distance transforms.
- **Grayscale morphology (`vm_primitives::filter`)** using the separable van Herk–Gil-Werman algorithm in $O(1)$ comparisons per pixel regardless of radius $r$.

## Binary Morphology & Distance Transforms

For binary masks (`u8`, non-zero treated as foreground), `StructuringElement::Square(r)` and
`StructuringElement::Disk(r)` define windows of size $(2r + 1) \times (2r + 1)$:

- `erode_binary(&view, &se)` / `dilate_binary(&view, &se)` shrink or grow foreground components.
- `open_binary = dilate(erode(img))` removes isolated bright specks and thin bridges smaller than $B$.
- `close_binary = erode(dilate(img))` fills small dark pinholes and narrow cracks.
- `thin_binary(&view)` applies Zhang–Suen morphological skeletonization until an 8-connected
  1-pixel-wide skeleton remains (used automatically inside contour-graph construction).
- `euclidean_distance(&view)` is the exact distance of each pixel to the nearest foreground pixel, and infinite
  in a mask without one.
- `chamfer_distance(&view)` computes a dense 2-D Euclidean-approximate distance map (to foreground
  edges or seeds), for splitting touching parts and proximity queries. Values are exact along rows and
  columns, and otherwise between 5.7 % below and 5.4 % above the true distance.

The time of erosion, dilation, opening and closing does not depend on the radius. A closing works on an
image larger by the radius on every side.

Erosion, dilation, opening and closing treat everything outside the image as background. Erosion
therefore also eats into a region from the image border, while opening never adds foreground and closing never removes
any, up to the border.

In Python, call `vm.erode_binary`, `vm.dilate_binary`, `vm.open_binary` and `vm.close_binary` with
`shape="square" | "disk"` and `radius`, and `vm.thin_binary`, `vm.euclidean_distance` and `vm.chamfer_distance`.

## Grayscale Morphology in $O(1)$ per Radius (van Herk–Gil-Werman)

For rectangular structuring elements of radius $r$ ($k = 2r + 1$), flat grayscale erosion and dilation
decompose into a 1-D horizontal sliding extremum followed by a vertical sliding extremum:

$$(f \oplus B_r)(x, y) = \max_{dy \in [-r, r]} \left( \max_{dx \in [-r, r]} f(x + dx, y + dy) \right)$$

Instead of scanning all $k$ neighbors per pixel, the **van Herk–Gil-Werman** algorithm partitions
each row (or column) into contiguous blocks of length $k$ and scans each block in two directions:

- Forward prefix extrema $g[i] = \max_{c \le t \le i} x[t]$ from each block start $c$
- Backward suffix extrema $h[i] = \max_{i \le t \le c + k - 1} x[t]$ from each block end

<figure>
  <img src="../figures/van-herk.svg" alt="van Herk-Gil-Werman forward prefix and backward suffix block extrema diagram" width="600" />
  <figcaption>Each output pixel combines one backward suffix value and one forward prefix value: at most 3 comparisons per pixel per pass, independent of radius $r$.</figcaption>
</figure>

$$\text{out}[j] = \max\!\bigl(h[j - r],\; g[j + r]\bigr)$$

The run time of `erode_gray` and `dilate_gray` therefore does not grow with $r$. The
[Performance & Accuracy Report](/vision-metrology/performance/) has the timings.

## Composite Grayscale Operators

| Operator | Definition | Typical Metrology Use |
| --- | --- | --- |
| `open_gray(src, r)` | $\text{dilate}(\text{erode}(I))$ | Estimate smooth slowly varying illumination background beneath small bright features |
| `close_gray(src, r)` | $\text{erode}(\text{dilate}(I))$ | Estimate smooth bright background above small dark cracks or ribbons |
| `morph_gradient(src, r)` | $\text{dilate}(I) - \text{erode}(I)$ | Contrast-normalized non-directional edge response |
| `top_hat(src, r)` | $I - \text{open}(I)$ | Isolate bright objects narrower than $2r+1$ under uneven lighting |
| `black_hat(src, r)` | $\text{close}(I) - I$ | Isolate dark defects/scratches narrower than $2r+1$ under uneven lighting |

Opening never raises a pixel and closing never lowers one, with every border mode. `BorderMode::Constant(c)`
puts the image on an endless plane of value $c$, and both steps of a composite run on that plane.

<figure>
  <img src="../assets/showcase-morphology.png" alt="Four panels of a circuit board: input, median, top-hat and gradient" width="640" />
  <figcaption>Illustration: input and 3×3 median (top), white top-hat with radius 9 and morphological gradient of the median (bottom). The lower two are brightened for display.</figcaption>
</figure>

### Recipe: Flat-Field Background Removal with `top_hat` / `black_hat`

Suppose you want to segment dark laser-etched characters or dark defects of width $\le 12\text{ px}$ on
brushed metal with a strong illumination gradient across the frame:

1. Pick radius $r$ larger than the feature half-width ($r = 10$ gives a $21 \times 21$ element, wide
   enough to bridge a 12-px stroke cleanly).
2. Run `black_hat` (or `top_hat` for bright markings on dark background). The `close_gray` step bridges
   every dark stroke without smoothing out the slow illumination ramp, so subtracting $I$ leaves a
   near-zero background and crisp negative-contrast strokes turned positive.
3. Threshold the result cleanly with `otsu_threshold`:

```python
import numpy as np
import vision_metrology as vm

# Dark 12 px strokes on metal that brightens from left to right.
img = np.tile(np.linspace(90, 220, 640), (480, 1)).astype(np.uint8)
for x in range(80, 600, 60):
    img[180:300, x : x + 12] //= 2

enhanced = vm.black_hat(img, radius=10)
thresh = vm.otsu_threshold(enhanced)
mask = vm.threshold_binary(enhanced, thresh)
```
