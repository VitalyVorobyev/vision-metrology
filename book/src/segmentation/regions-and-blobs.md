# Segmentation, Watershed & Blob Features

`vision_metrology::segment` bridges pixel-level thresholding, classical morphological splitting,
edgel-guided region growing, and calibrated shape descriptors for connected blobs.

## Thresholding: Global Otsu & Local Adaptive

- **`otsu_threshold(&img_u8)`** builds a 256-bin intensity histogram and maximizes between-class variance:

$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2$$

  Allocation-free (`O(256)` histogram scan on the stack), fast on bimodal bright/dark scenes.
- **`adaptive_threshold(&img_u8, &cfg)`** compares each pixel $I(x, y)$ against the local square mean
  over $(2r + 1) \times (2r + 1)$ (`AdaptiveThreshConfig { radius: 15, offset: 0.0 }`, clamped borders):

$$\text{fg}(x, y) \iff I(x, y) > \mu_{r}(x, y) + \text{offset}$$

  Handles slowly varying gradients where no single global threshold separates foreground everywhere.
  Positive `offset` makes segmentation stricter.

## Connected Components (`ccl`)

`label_connected_components(&binary_u8)` performs single-pass two-stage equivalence labeling (`CcLabel`),
returning a `label_map: Image<u32>` (`0` background, `1..=K` foreground components) and `num_labels`.
Calling `component_stats(&cc, min_area)` aggregates area (`pixel_count`), bounding box `bbox`, and
pixel-center centroid per component with `pixel_count >= min_area`.

## Marker-Seeded Watershed & Edgel Region Growing

When touching objects must be separated or smooth interiors segmented cleanly without binarization:

- **`watershed(gradient, markers)`** runs Meyer's priority-flood watershed on a `f32` gradient magnitude
  map starting from explicit `(x, y)` seed pixels (`markers`), assigning each pixel its nearest catchment
  basin label (`1..=markers.len()` as `i32`, boundaries/unlabeled `<= 0`). Pair it with eroded distance-map
  peaks or known fixture seeds to split touching parts cleanly.
- **`grow_regions(&graph, &cfg)`** turns a `ContourGraph` into filled region labels (`Image<i32>`):
  1. Rasterizes all graph edgels and computes `chamfer_distance` from edge cells.
  2. Marks pixels within `max_gap` (`RegionGrowConfig::max_gap`, default `2.0` px) as boundary barriers (`-1`).
  3. Labels remaining connected interiors and drops regions smaller than `min_area` (default `50` px).

Because `grow_regions` anchors boundaries directly to subpixel `Edge2DDetector` contours rather than
intensity thresholds, it segments parts even across large lighting jumps inside the frame.

## Geometric Blob Descriptors (`blob_features`)

Given a connected-component labeling `cl: &CcLabel` (`blob_features(&cl, min_area)` in Rust, or
`vm.blob_features(labels, min_area=...)` on the `uint32` label map in Python), `blob_features`
extracts comprehensive shape metrics per object:

<figure>
  <img src="../assets/showcase-blobs.png" alt="Top-hat binarisation, binary opening, CCL, and oriented blob descriptors on Raspberry Pi Pico 2 castellated pads" width="640" />
  <figcaption>White top-hat illumination normalization followed by `threshold_binary`, `open_binary`, `label_connected_components`, and `blob_features` on a Raspberry Pi Pico 2 board, plotting each pad's oriented `MinAreaRect` and principal axes.</figcaption>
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
