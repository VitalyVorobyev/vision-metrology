# Segmentation, Watershed & Blob Features

`vision_metrology::segment` bridges pixel-level thresholding, classical morphological splitting,
edgel-guided region growing, and calibrated shape descriptors for connected blobs.

## Thresholding: Global Otsu & Local Adaptive

- **`otsu_threshold(&img)`** takes `u8`, `u16` and `f32`, builds a histogram of the grey values and maximizes the
  between-class variance:

$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2$$

  The histogram has one bin per grey level for `u8` and `u16`, and 4096 even steps between the smallest and
  the largest value for `f32`. For scenes with a bright and a dark class.
- **`adaptive_threshold(&img_u8, &cfg)`** compares each pixel $I(x, y)$ against the local square mean
  over $(2r + 1) \times (2r + 1)$ (`AdaptiveThreshConfig { radius: 15, offset: 0.0 }`). Near
  the border the mean is over the part of the window inside the image:

$$\text{fg}(x, y) \iff I(x, y) > \mu_{r}(x, y) - \text{offset}$$

  Handles slowly varying gradients where no single global threshold separates foreground everywhere.
  A positive `offset` admits more foreground; a negative one demands pixels brighter than their
  surroundings.

- **`threshold_band`**, **`threshold_hysteresis`** and **`threshold_local_contrast`** take `u8`, `u16` and
  `f32`. The last compares each pixel $v$ with the mean $\mu$ and the standard deviation $\sigma$ of its
  window:

$$\text{fg} \iff v - \mu > \max(k\,\sigma,\; c)$$

  `min_contrast` $c$ keeps noise out where the window holds no object, and `deviations` $k$ follows the
  contrast of the image. For dark objects the left side is $\mu - v$.

The [regions guide](../guides/regions.md) says which to
use when, and goes from an image to measured blobs.

## Label Maps

Labelling, the watershed and region growing all return a `LabelMap`: a `u32` label per pixel
(`labels()`), `0` for the background and `1` to `count()` for the regions. `component_stats`,
`blob_features` and `boundaries` take one, so any of the three results goes straight into them.
Labels from elsewhere, such as the instance masks of a network, come in through
`LabelMap::new(image)`.

In Python the three return `(labels, n)`, an `int32` array and the number of regions, and the
measuring functions take both: `vm.blob_features(labels, n)`.

## Connected Components (`ccl`)

`label_components(&binary_u8, connectivity)` labels regions in two passes with union-find, under
`Connectivity::C4` or `C8`. Calling `component_stats(&labels, min_area)` aggregates area
(`pixel_count`), bounding box `bbox`, and pixel-center centroid per component with
`pixel_count >= min_area`.

`bbox` is made of whole pixels, ready to use as a region of interest: `x` and `y` are the first
column and row, `width` and `height` count columns and rows. The `min_area_rect` of
`blob_features` is geometry in pixel-centre coordinates instead. Around columns 4 to 9 the box has
`x = 4` and `width = 6`; the upright rectangle has the same width and runs from 3.5 to 9.5.

## Marker-Seeded Watershed & Edgel Region Growing

When touching objects must be separated or smooth interiors segmented cleanly without binarization:

- **`watershed(relief, markers)`** runs Meyer's priority-flood watershed on an `f32` relief, such as a
  gradient magnitude, starting from explicit `(x, y)` seed pixels (`markers`), assigning each pixel its nearest catchment
  basin: `markers[i]` gets label `i + 1`, and the ridge between two basins is `0`. A marker outside
  the relief is an error.
  To split touching parts, flood the negated `chamfer_distance` to the background from one seed per
  part: the lines then fall on the necks. Only the order of the values matters, and they may be
  negative.
- **`grow_regions(&graph, &cfg)`** turns a `ContourGraph` into filled region labels:
  1. Rasterizes all graph edgels and computes `chamfer_distance` from edge cells.
  2. Marks pixels within `max_gap` (`RegionGrowConfig::max_gap`, default `2.0` px) as boundary barriers (`0`).
  3. Labels remaining connected interiors and drops regions smaller than `min_area` (default `50` px),
     numbering the rest without gaps.

Because `grow_regions` anchors boundaries directly to subpixel `Edge2DDetector` contours rather than
intensity thresholds, it segments parts even across large lighting jumps inside the frame.

## Ordered Boundaries (`boundaries`) & Iso-Contours (`iso_contours`)

A labelled region becomes ordered geometry in two ways. Both give a **prior**: a curve that says
where to look. Neither is a measurement of the image the mask was made from, so place calipers or
a tracker on that image along the prior before reporting a dimension.

**`boundaries(&labels, connectivity)`** (or `boundaries_of_mask(&binary, connectivity)`, which labels
first; `vm.boundaries(labels, n, connectivity)` and `vm.boundaries_of_mask(mask, connectivity)` in
Python) follows the cracks between pixels. Pixel $(x, y)$ covers the cell
$[x - \tfrac12, x + \tfrac12] \times [y - \tfrac12, y + \tfrac12]$, so every vertex of a
`BoundaryLoop` sits at an exact half-pixel coordinate:

| Convention | Rule |
| --- | --- |
| Loops | One `Outer` loop per component and one `Hole` loop per hole; `parent` is the index of the hole's outer loop |
| Vertices | Corners only (collinear crack vertices are merged); the loop closes from the last point to the first |
| Winding | The region is on the right of travel on screen (x right, y down): outer loops clockwise, holes counter-clockwise |
| Area | `signed_area()` $= \tfrac12 \sum (x_i y_{i+1} - x_{i+1} y_i)$ is the enclosed pixel count for an outer loop and minus the hole's pixel count for a hole, exactly |
| Connectivity | Pass the connectivity the labels were made with. Holes take the complementary one (C4 holes for a C8 foreground) |
| Diagonal contact | C8: one loop passing through the shared vertex twice. C4: the loop turns away, so two components give two loops |
| Order | By label; each outer loop followed by its holes in raster order of their first vertex; every loop starts at its top-most, then left-most vertex |
| Image border | A region cut by the border is closed along it, at $-\tfrac12$ or $\text{size} - \tfrac12$. `on_border[i]` flags segment $i$ and `is_clipped()` the loop: a flagged segment is where the image ended, not an edge of the part |

Any non-zero value in the label map is a region, so an external model's label map works too.
Python raises `ValueError` for a negative label. A crack loop is a staircase; thin it with `simplify_polyline_rdp` when a short polygon
is wanted.

**`iso_contours(&img, level)`** (`vm.iso_contours(img, level)`) is marching squares on a `u8`,
`u16` or `f32` image, for a soft mask or a probability map:

- Samples are the pixel centres and a pixel is inside when `value >= level`. A vertex lies on the
  segment between two neighbouring centres, placed by linear interpolation.
- A saddle cell (inside corners on one diagonal) is decided by the mean of its four corners: at or
  above the level joins the inside corners, below separates them.
- The inside is on the right of travel on screen, the winding of an outer `BoundaryLoop`.
- A contour that reaches the outermost pixel centres is returned as an open chain
  (`closed == false`) and is never closed along the border.
- Contours are sorted by their first point in raster order. A loop starts at its top-most, then
  left-most vertex.
- A non-finite `level` or pixel is an error (`ValueError` in Python).

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::prelude::*;

let mask = Image::<u8>::from_fn(64, 64, |x, y| {
    if (10..40).contains(&x) && (20..50).contains(&y) { 255 } else { 0 }
});
let probability = Image::<f32>::from_fn(64, 64, |x, y| {
    let d = (x as f32 - 32.0).hypot(y as f32 - 32.0) - 15.0;
    (0.5 - 0.2 * d).clamp(0.0, 1.0)
});

let labels = label_components(&mask, Connectivity::C8);
# assert_eq!(boundaries(&labels, Connectivity::C8).len(), 1);
for l in boundaries(&labels, Connectivity::C8) {
    if l.kind == LoopKind::Outer && !l.is_clipped() {
        let keep = simplify_polyline_rdp(&l.points, 0.75)?;
        // ... l.points[keep[i]] is the prior polygon for label `l.label`
    }
}
let soft_edges = iso_contours(&probability, 0.5)?;
# assert_eq!(soft_edges.len(), 1);
# Ok(())
# }
```

## Geometric Blob Descriptors (`blob_features`)

`blob_features(&labels, min_area)` measures the shape of every region of a `LabelMap` with at least
`min_area` pixels. In Python, pass what `label_components` returned:
`labels, n = vm.label_components(mask)`, then `vm.blob_features(labels, n, min_area=20)`.

<figure>
  <img src="../assets/showcase-blobs.png" alt="Holes of the pads of a circuit board in boxes, with six other regions" width="640" />
  <figcaption>The limit of blobs. Dark regions that something bright encloses, chosen by area alone: 41 of the 43 pad holes (green), 2 missed (rose) and 6 other regions (amber). The centres are 1.7 px from the approximate labels on average, which check the place to 4 px only. The threshold and the area were chosen on this photo. Area does not tell the hole of a pad from another hole: use <a href="../matching/shape-matching.md">shape matching</a> to pick one kind of part, and blobs to count and measure regions that already stand apart.</figcaption>
</figure>

| Feature / Field | Mathematical Definition | Interpretation |
| --- | --- | --- |
| `pixel_count`, `centroid` | Pixel count $N$ and $(\bar{x}, \bar{y}) = (\frac{1}{N}\sum x,\; \frac{1}{N}\sum y)$ | Area and subpixel mass center in pixel-center coordinates |
| `semi_major`, `semi_minor`, `orientation` | Unit-square-corrected central second moments $\mu_{20}, \mu_{11}, \mu_{02}$ ($\frac{1}{12}$ intra-pixel variance added to $\mu_{20}, \mu_{02}$), semi-axes $2\sqrt{\lambda_{1,2}}$, angle $\theta = \frac{1}{2}\operatorname{atan2}(2\mu_{11}, \mu_{20}-\mu_{02})$ | Equivalent uniform-disk ellipse semi-axes & principal orientation in $[-\frac{\pi}{2}, \frac{\pi}{2}]$ |
| `elongation` | $\text{semi\_major} / \text{semi\_minor}$ ($\ge 1$) | Aspect ratio invariant to rotation |
| `perimeter` | **4-direction Cauchy–Crofton** integral over grid boundary runs (weighted diagonal steps vs cardinal steps) | Rotation-unbiased Euclidean perimeter (eliminates Manhattan staircase $\sqrt{2}$ overestimation) |
| `circularity` | $\dfrac{4\pi \cdot \text{pixel\_count}}{\text{perimeter}^2}$ clamped to $[0, 1]$ | $1.0$ for an ideal circle; `< 1` for elongated/lobed shapes |
| `convex_area`, `solidity` | Andrew's monotone-chain pixel-footprint hull area $A_{\text{shoelace}} + \frac{1}{2}P_{\text{hull}} + 1$ and $\text{pixel\_count} / \text{convex\_area}$ | Measures concavities, notches, and missing chunks |
| `min_area_rect`, `rectangularity` | Rotating-calipers minimum-area enclosing rectangle (`center`, `width`, `height`, `angle`) and $\dfrac{\text{pixel\_count}}{\text{width}\cdot\text{height}}$ | Oriented bounding box & box-fill efficiency |

> **Subtle detail:** Polygon vertex coordinates of discrete pixels sit at integer pixel centers
> $(x, y)$, whose bare shoelace area undercounts by a half-pixel boundary rim. Adding
> $\frac{1}{2}P_{\text{hull}} + 1$ aligns `convex_area` with unit-cell pixel footprints so even
> thin bars and small disks satisfy $\text{solidity} \le 1.0$ reliably.
