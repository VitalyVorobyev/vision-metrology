# Laser Stripes & Ribbon Tracking

Sheet-of-light laser profilometry and robotic inspection of dispensed adhesive and sealant share a common
geometric core: tracking a thin ribbon across noisy metallic textures, specular highlights, and
partial dropouts without scanning the whole image wastefully.

<figure>
  <img src="../assets/showcase-laser.png" alt="A laser stripe with its extracted centreline and the error per column" width="640" />
  <figcaption>The centreline (green) of a simulated stripe over a photo of machined steel, and below it the error against the known stripe in each column: 0.12 px rms, 0.58 px at worst. The dashed cyan lines are at ±0.5 px. Nothing is reported in the occluded gap (hatched).</figcaption>
</figure>

## Opposite-Polarity Laser Extraction (`LaserExtractor`)

Pure intensity peak finders (`argmax` or parabolic intensity fits) fail as soon as a laser stripe
clips at `255` on bright aluminum or splits asymmetrically over micro-machined textures.
`vision_metrology::laser::LaserExtractor` locates the **left rising wall** and **right falling wall**
via opposite-polarity `Edge1DDetector` DoG peaks and reports their midpoint:

$$c_i = \frac{x_{\text{rise}} + x_{\text{fall}}}{2}, \qquad w_i = x_{\text{fall}} - x_{\text{rise}}$$

### Pipeline Stages per Scan Line

1. **Axis & scan order (`ScanAxis`):** walks `Rows` (row-by-row for near-vertical stripes) or
   `Cols { access: ColAccess::Gather | Transposed }` (column-by-column for horizontal stripes).
2. **1-D DoG + pairing:** detects subpixel rising/falling edges (`sigma = 1.2`, `Parabolic3` refinement) on the whole line, and
   keeps the 32 strongest opposite-polarity pairs within `[min_width, max_width]` (`2.0..=10.0` px default) whose score,
   $2\min(s_{\text{rise}}, s_{\text{fall}})$ with the edge strengths $s$, reaches `min_score`.
3. **One path over all lines:** chooses at most one pair per line by dynamic programming. A piece of stripe
   earns 1 for each line that it covers and pays `min_lines` (`12`) once, so a shorter piece is worth nothing and a line without a stripe
   stays empty. One that the first or the last line cuts off needs about half. A deviation from the straight course through its last 6 points, a change of width and a change of strength cost
   something. On a line with many edges as strong as the pair's own, the line earns less, down to a quarter. A pair fainter than the brightest light on the line, by a share $f$, earns $1.5 f$ less. At a step or a kink the course begins again at a cost.
4. **Gaps & post-filter (`CenterSmoothing`):** a piece may pass over up to `max_gap_lines` (`5`) lines in a row, each at a cost, and optionally a
   running median (`CenterSmoothing::Median { half_window }`) suppresses single-line outliers while preserving corners and slopes.

In Python, construct `vm.LaserExtractor()` or call `vm.extract_laser_line(img, config)` directly.

## From Stripe to Millimetres (`laser_line_to_profile`)

With a calibrated camera and a calibrated light sheet, every stripe sample is a point in
space. `vision_metrology::metric::LaserPlane` holds the sheet $\mathbf n \cdot X + d = 0$ in
the **camera frame**, in millimetres. Construction normalises $\mathbf n$ and turns it
towards the camera ($d > 0$), so a calibration that exports the opposite sign gives the same
results. `metric::laser_line_to_profile` (features `metric` and `laser`) takes each entry of
`LaserLine::samples`, forms its pixel (`(center, scan_i)` for a row scan, `(scan_i, center)`
for a column scan), undistorts it into the ray $r = (x, y, 1)$ and intersects:

$$P = -\frac{d}{\mathbf n \cdot r}\, r$$

A line without a stripe, or whose ray is nearly parallel to the sheet, or whose pixel the lens
model cannot place, gets a reason instead of a point. Each point carries its **conditioning** `mm_per_px`,
$\lVert \partial P / \partial c \rVert$: the millimetres it moves per pixel of stripe-centre
error, lens distortion included. It grows as $1/\sin$ of the angle between ray and sheet.

The [laser guide](../guides/laser.md)
has runnable code, the settings to choose, the frames and the usual failures.

## Curve-Prior Ribbon Tracking (`RibbonTracker`)

When inspecting a line of adhesive, a solder seam or a weld trace along an expected nominal trajectory,
`vision_metrology::measure::RibbonTracker` refines a prior polyline through multi-pass normal strips:

<figure>
  <img src="../assets/showcase-ribbon.png" alt="A concrete crack with its tracked walls and centreline" width="640" />
  <figcaption>A concrete crack, turned by 90°, tracked from a prior up to 16 px off (dashed cyan). All of the centreline (green) lies on the hand-drawn mask of the crack (white), 1.1 px from its middle in the median. Of the 392 wall points, 57 lie outside the mask (rose), where another edge was taken. The mask is about twice as wide as the crack, so it cannot check the width, and it checks the place to 4 px only.</figcaption>
</figure>

1. **Arc-length stationing (`spacing`):** resamples the `prior` polyline into stations spaced by
   `RibbonConfig::spacing` pixels with smooth local path normals.
2. **Strip caliper probing:** samples a `MeasureStrip` along each station normal and looks for an
   opposite-polarity edge pair matching `polarity` (`RibbonPolarity::Light` or `Dark`) and width range
   `[min_width, max_width]`.
3. **Interference & ambiguity checks:** rejects stations where an unexpected adjacent edge enters
   within `clearance` outside the ribbon walls, or where a competing candidate leaves score margin
   $1 - s_2/s_1 < \text{min\_margin}$. Under `RibbonPairing::Coupled`, dynamic programming scores paths
   globally across stations (penalizing width jumps and wall discontinuities).
4. **Robust regularized solve:** smooths surviving station offsets along arc length via a weighted
   Whittaker smoother, shifts stations along normals, and iterates `tuning.passes` times before
   a final strict pass. That pass gives a `RibbonHit` or a `RibbonReject` per station and a summary.
5. **Measured ends (optional):** with `RibbonConfig::ends` set, each end is measured as a rim
   pinned to the last walls: rays fan from the middle of the end station's chord and one exact
   path over them picks a radius per ray, reported in `TrackedRibbon::ends` as a `RibbonCap` or a
   typed `RibbonCapReject`. `RibbonCapper` measures one end from given walls.
