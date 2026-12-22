# Laser Stripes & Bead Tracking

Sheet-of-light laser profilometry and robotic adhesive/sealant bead inspection share a common
geometric core: tracking a thin ribbon across noisy metallic textures, specular highlights, and
partial dropouts without scanning the whole image wastefully.

<figure>
  <img src="../assets/showcase-laser.png" alt="A laser stripe with its extracted centreline and the error per column" width="640" />
  <figcaption>The centreline (green) of a simulated stripe over a photo of machined steel, and below it the error against the known stripe in each column. The dashed cyan lines are at ±0.5 px. Nothing is reported in the occluded gap (hatched).</figcaption>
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

## From Stripe to Millimetres (`laser_line_to_profile`)

With a calibrated camera and a calibrated light sheet, every stripe sample is a point in
space. `vision_metrology::metric::LaserPlane` holds the sheet $\mathbf n \cdot X + d = 0$ in
the **camera frame**, in millimetres. Construction normalises $\mathbf n$ and turns it
towards the camera ($d > 0$), so a calibration that exports the opposite sign gives the same
results. `metric::laser_line_to_profile` (features `metric` and `laser`) takes each entry of
`LaserLine::samples`, forms its pixel (`(center, scan_i)` for a row scan, `(scan_i, center)`
for a column scan), undistorts it into the ray $r = (x, y, 1)$ and intersects:

$$P = -\frac{d}{\mathbf n \cdot r}\, r$$

The result has one entry per sample, in order, with its `scan_i`. Each entry is either a
`LaserProfilePoint` (the point, the pixel, the extractor's `score` and `width`) or a
`LaserProfileReject`: `InvalidSample` (no stripe on that line), `GrazingRay` (the ray meets
the sheet at less than `min_incidence_deg`, 5° by default) or `BehindCamera`.
`LaserProfile::points()` lists the lifted points alone. With a camera-from-reference `Pose3`,
the points come back in the reference frame.

The extractor reports no covariance, so none is invented. Each point carries instead its
**conditioning** `mm_per_px`: the millimetres the point moves per pixel of stripe-centre
error along the scan direction, $\lVert \partial P / \partial c \rVert$, computed
analytically through the lens distortion. It grows as $1/\sin$ of the ray-sheet angle, and
multiplied by the extractor's centre error it gives the profile's.

```rust
# fn main() -> Result<(), vision_metrology::Error> {
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};
use vision_metrology::metric::{LaserPlane, LaserProfileConfig, laser_line_to_profile};
# use vision_metrology::metric::{CameraModel, PinholeIntrinsics, Pose3};
# use vision_metrology::{Image, Vec3f};
#
# let img = Image::<u8>::from_fn(640, 480, |x, _| if (300..305).contains(&x) { 200 } else { 10 });
# let camera = CameraModel {
#     intrinsics: PinholeIntrinsics { fx: 1000.0, fy: 1000.0, cx: 320.0, cy: 240.0, skew: 0.0 },
#     distortion: Default::default(),
# };
# let cam_from_table = Pose3::translation(0.0, 0.0, 500.0);

let line = LaserExtractor::new().extract_line(&img, 0..img.height(), &LaserExtractConfig::default(), None)?;
let sheet = LaserPlane::new(Vec3f::new(2.0, 0.0, 1.0), -520.0)?; // camera frame, mm
let profile = laser_line_to_profile(&camera, &sheet, &line, Some(&cam_from_table), &LaserProfileConfig::default())?;
for s in profile.samples() {
    match s.outcome {
        Ok(p) => println!("{}: {:?} mm, {:.3} mm/px", s.scan_i, p.point, p.mm_per_px),
        Err(why) => println!("{}: {why:?}", s.scan_i),
    }
}
# assert_eq!(profile.points().len(), 480);
# Ok(())
# }
```

In Python, `vm.laser_line_to_profile(camera, vm.LaserPlane(n, d), line, pose=None)` returns
per-sample arrays (`xyz`, `mm_per_px`, `scan_i`) with NaN rows and a `reject` string where a
sample was rejected. The ray primitives are `vm.pixel_to_ray` and `vm.ray_plane_intersect`.

## Curve-Prior Bead Tracking (`BeadTracker`)

When inspecting an adhesive bead, solder seam, or weld trace along an expected nominal trajectory,
`vision_metrology::measure::BeadTracker` refines a prior polyline through multi-pass normal strips:

<figure>
  <img src="../assets/showcase-bead.png" alt="A concrete crack with its tracked walls and centreline" width="640" />
  <figcaption>A concrete crack tracked from a coarse prior (dashed cyan): the walls found at each station (amber) and the smoothed centreline (green). Where the crack's edge crumbles, the walls scatter.</figcaption>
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
   Whittaker smoother, shifts stations along normals, and iterates `tuning.passes` times before
   a final strict pass. That pass gives a `BeadHit` or a `BeadReject` per station and a summary.
5. **Measured ends (optional):** with `BeadConfig::ends` set, each end is measured as a rim
   pinned to the last walls: rays fan from the middle of the end station's chord and one exact
   path over them picks a radius per ray, reported in `TrackedBead::ends` as a `BeadCap` or a
   typed `BeadCapReject`. `BeadCapper` measures one end from given walls.
