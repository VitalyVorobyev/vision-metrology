# Accuracy Envelopes & Performance Budgets

Every release build of `vision-metrology` is continuously gated on both **subpixel accuracy
envelopes** (enforced deterministically across parameter sweeps) and **Criterion microbenchmarks**
sized for 1280 × 1024 industrial inspection frames inside a 20–30 ms budget. For side-by-side
processed images with exact resolutions, completed task outputs, and VGA/SXGA timings, see the
hosted [visual performance report](https://vitalyvorobyev.github.io/vision-metrology/performance/).

## Accuracy Envelopes (Synthetic Ground Truth)

Accuracy gates render anti-aliased synthetic edges, stripes, blobs, fillets, and textures from
analytic formulas under seeded uniform noise up to 5 grey levels (`u8` quantized), then assert that
worst-case cell bias and spread remain below pinned thresholds (`~1.5×` the measured worst case):

| Operator | Quantity | Unit | Measured \|Bias\| | Measured $\sigma$ | Enforced Envelope (Bias / $\sigma$) |
| --- | --- | --- | ---: | ---: | --- |
| `Edge1DDetector` | Edge position | px | `0.042` | `0.095` | `0.07 / 0.15` |
| `Edge2DDetector` | Edgel position | px | `0.097` | `1.608` | `0.15 / 2.40` |
| `Caliper` (rect) | Edge position | px | `0.026` | `0.062` | `0.05 / 0.12` |
| `fit_circle` | Center & radius | px | `0.325` | `1.135` | `0.50 / 1.75` |
| `fit_ellipse` | Center & semi-axes | px | `0.4459` | `1.2979` | `0.67 / 1.95` |
| `fit_rigid` (point pairs, up to 40% wrong) | Rotation / position at the support centroid | deg / point units | `0.0042 / 0.0044` | `0.0633 / 0.0424` | `0.0065 / 0.095` · `0.0066 / 0.064` |
| `fit_similarity` (point pairs, up to 40% wrong) | Rotation / scale | deg / frac | `0.0077 / 0.0001` | `0.0670 / 0.0011` | `0.012 / 0.10` · `0.0003 / 0.0017` |
| `LaserExtractor` | Stripe centerline | px | `0.0433` | `0.1149` | `0.065 / 0.18` |
| `segment::blob_features` | Semi-axes & oriented box | px | `0.9666` | `0.4714` | `1.45 / 0.71` |
| `contour::segment_polyline` | Fillet arc radius | px | `0.0148` | `0.0301` | `0.025 / 0.046` |
| `curve::Curve` (spacing 0.5–4 px) | Arc length / position at arc length | px | `0.0219 / 0.0254` | `0.0092 / 0.0065` | `0.033 / 0.014` · `0.038 / 0.0098` |
| `curve::Curve` (window 2 spacings) | Normal angle / curvature | deg / frac | `0.0054 / 0.00007` | `0.0030 / 0.0010` | `0.0081 / 0.0045` · `0.00012 / 0.0015` |
| `curve::Curve::offset` (spacing 0.5–4 px) | Offset distance, circle / spiral | px | `0.0155 / 0.0097` | `0.0083 / 0.0061` | `0.023 / 0.0125` · `0.015 / 0.0092` |
| `curve::Curve::offset` (on a plane, 0.25–1 mm) | Offset distance, circle / spiral | µm | `2.88 / 2.46` | `1.45 / 1.49` | `4.3 / 2.2` · `3.7 / 2.2` |
| `curve::Curve::offset` (ellipse folds) | Ends of a fold's stretch | px | `0.149` | `0.492` | `0.22 / 0.74` |
| `segment::boundaries` | Distance to a rasterised circle / concave polygon | px | `0.1065 / 0.2106` | `0.3139 / 0.4588` | `0.16 / 0.47` · `0.32 / 0.69` |
| `segment::iso_contours` | Distance to a blurred disc's edge | px | `0.0251` | `0.0260` | `0.038 / 0.039` |
| `ShapeMatcher` | Translation | px | `0.003` | `0.011` | `0.02 / 0.03` |
| `ShapeMatcher` | Rotation | deg | `0.000` | `0.001` | `0.05 / 0.05` |
| `ShapeMatcher` (0.5–2.0×) | Scale / position | frac / px | `0.0017 / 0.0191` | `0.0012 / 0.0048` | `0.003 / 0.0018` · `0.04 / 0.01` |
| `corr::displacement` (LK) | Subpixel shift | px | `0.0204` | `0.0141` | `0.035 / 0.022` |
| `corr::TranslationEstimator` | Masked motion (noisy) | px | `0.0871` | `0.0104` | `0.14 / 0.016` |

## Throughput on 1280 × 1024 Frames

Measured on an Apple M4 Pro (single thread, `--release` profile):

| Stage / Operation | Typical Time | Notes |
| --- | ---: | --- |
| `box_mean` (`u8`, $r = 1\dots 8$) | `0.63–1.06 ms` | $O(1)$ running sum; exact integer rounding |
| `gaussian` (`f32`, $\sigma = 1\dots 6$) | `0.85–3.52 ms` | Separable; switches to flat ~4.5 ms 3-box cascade above $\sigma = 8$ |
| `median` (`u8`, $r = 1$ / $r = 3\dots 15$) | `0.28 ms` / `19.9–29.1 ms` | Sorting network at $r = 1$; $O(1)$-per-radius Perreault–Hébert for $r \ge 2$ |
| `erode_gray` / `dilate_gray` (`u8`, $r = 1\dots 15$) | `1.13–1.32 ms` | Separable van Herk–Gil-Werman; ~2.46 ms for `open_gray` / `top_hat` |
| `Edge2DDetector::detect` (`u8`, full frame) | `5.6 ms` | Zero heap allocation beyond output `Vec<Edgel>` once warmed |
| `ShapeMatcher::find` (full 360°, 800-pt model) | `3.4–6.5 ms` | Tracked ROI prior (`±60 px, ±10°`) drops to `1.5 ms` |
| `BeadTracker::track` (300 stations, 3 passes) | `2.46–2.66 ms` | Coupled dynamic programming fits comfortably under 3 ms |
| `fit_circle` / `fit_ellipse` (500 / 100 pts) | `2.6 µs` / `1.6 µs` | Sub-microsecond algebraic start + IRLS refinement |

## Engineering Tips for Frame-Rate Pipelines

1. **Always build in `--release` (thin LTO enabled by default).** Debug profiles run 10–30× slower on
   tight inner loops and vectorization.
2. **Hoist workspaces out of the frame loop.** Reuse `FilterWorkspace`, `Pyramid`, `Edge2DDetector`,
   `ShapeMatcher`, `MetrologyModel`, and `BeadTracker` across frames to eliminate steady-state heap
   allocations.
3. **Avoid accidental strided copies in Python.** Pass C-contiguous `uint8` or `float32` NumPy arrays;
   transpose (`img.T`) makes arrays Fortran-contiguous and forces a temporary copy across FFI.
4. **Use tracked priors & pyramid crops.** Restricting `ShapeSearchConfig::roi` and `angle_range` cuts
   `ShapeMatcher` frame time by 2–4× cleanly when part motion between frames is bounded.
