# Laser Stripes & Bead Tracking

Sheet-of-light laser profilometry and robotic adhesive/sealant bead inspection share a common
geometric core: tracking a thin ribbon across noisy metallic textures, specular highlights, and
partial dropouts without scanning the whole image wastefully.

<figure>
  <img src="../assets/laser-stripe.png" alt="Laser stripe opposite-polarity edge pair extraction" width="520" />
  <figcaption>`LaserExtractor` brackets each bright stripe between its rising and falling DoG peaks to stay immune to flat-top saturation.</figcaption>
</figure>

## Opposite-Polarity Laser Extraction (`LaserExtractor`)

Pure intensity peak finders (`argmax` or parabolic intensity fits) fail as soon as a laser stripe
clips at `255` on bright aluminum or splits asymmetrically over micro-machined textures.
`vision_metrology::laser::LaserExtractor` locates the **left rising wall** and **right falling wall**
via opposite-polarity `Edge1DDetector` DoG peaks (`best_edge_pair`) and reports their midpoint:

$$c_i = \frac{x_{\text{rise}} + x_{\text{fall}}}{2}, \qquad w_i = x_{\text{fall}} - x_{\text{rise}}$$

### Pipeline Stages per Scan Line

1. **Axis & scan order (`ScanAxis`):** walks `Rows` (row-by-row for near-vertical stripes) or
   `Cols { access: ColAccess::Gather | Transposed }` (column-by-column for horizontal stripes).
2. **Coarse seed & ROI crop (`CoarseMethod`):** locates an initial center via `CenterOfMass { half_width: 8, threshold_frac: 0.5 }` (default) or `Max`, optionally blended with the previous valid row's position (`prior_weight = 0.2`), and crops a local search window of width `2 * roi_half_width + 1` (`roi_half_width = 32`).
3. **1-D DoG + pairing:** detects subpixel rising/falling edges (`sigma = 1.2`, `Parabolic3` refinement) and selects the best valid opposite-polarity pair satisfying `[min_width, max_width]` (`2.0..=10.0` px default) and `min_score`.
4. **Continuity tracking & post-filter (`CenterSmoothing`):** rejects sudden position jumps exceeding `max_jump_px` (`8.0` px), resets prediction after `max_gap_scans` (`5`) consecutive dropouts, and optionally applies running median smoothing (`CenterSmoothing::Median { half_window }`) to suppress single-line outliers while preserving corners.

In Python, construct `vm.LaserExtractor()` or call `vm.extract_laser_line(img, config)` directly.

## Curve-Prior Bead Tracking (`BeadTracker`)

When inspecting an adhesive bead, solder seam, or weld trace along an expected nominal trajectory,
`vision_metrology::measure::BeadTracker` refines a prior polyline through multi-pass normal strips:

<figure>
  <img src="../assets/bead-tracking.png" alt="Bead tracking result along S-shaped path with gap and distractor diagnostics" width="520" />
  <figcaption>Multi-pass `BeadTracker` overlay: nominal prior (grey), search strips (blue), tracked centerline (green), detected walls (yellow), and rejected gap/interference stations (red/orange).</figcaption>
</figure>

1. **Arc-length stationing (`spacing`):** resamples the `prior` polyline into stations spaced by
   `BeadConfig::spacing` pixels with smooth local path normals.
2. **Strip caliper probing:** samples a `MeasureStrip` along each station normal and looks for an
   opposite-polarity edge pair matching `polarity` (`BeadPolarity::Light` or `Dark`) and width range
   `[min_width, max_width]`.
3. **Interference & ambiguity checks:** rejects stations where an unexpected adjacent edge enters
   within `clearance` outside the bead walls, or where a competing candidate leaves score margin
   $1 - s_2/s_1 < \text{min\_margin}$. Under `BeadPairing::Coupled`, dynamic programming scores paths
   globally across stations (penalizing width jumps and wall discontinuities).
4. **Robust regularized solve:** smooths surviving station offsets along arc length via a weighted
   Whittaker smoother, shifts stations along normals, and iterates for `passes` stages before issuing
   a final strict pass emitting per-station `BeadHit` / `BeadReject` diagnostics and quality summary.
