# Measuring on laser profiles

This guide goes from the images of a laser scan to a step, a gap, a ribbon section or a volume in
millimetres, each with its standard deviation and a verdict.

```text
images → laser: stripe centres → metric: points in mm → profile: pieces, step, gap, area
                                                      → profile: height map, plane, volume
                                                      → Tolerance::check
```

![A laser image, its section with a gap and a step, and the height map of the whole scan](assets/showcase-profiles.png)

A simulated scan of two sheets with a gap of 1.0 mm, a step of 0.3 mm and a weld spot. They measure 1.001 and 0.299 mm. Top: one image, with the stripe that was
found. Middle: its section, heights enlarged four times, with the fitted faces and the two ends of the gap.
Bottom: the height map of 50 images. The bright and the black cells in the gap are stray points: noise taken for a stripe.

`profile_dimensions` runs the whole chain on drawn images of a part of known size, and checks its
own numbers: [in Rust](../crates/vision-metrology/examples/profile_dimensions.rs) and [in
Python](../examples/python/profile_dimensions.py). How a stripe is found and turned into millimetres
is in [laser stripes and profiles](laser.md).

> **Experimental:** may change in any minor release
> ([what that means](../crates/vision-metrology/README.md#experimental)).
> The definitions and the numbers here were tested on rendered images of a synthetic scanner
> only. Before you rely on them, measure a part whose size you know. What would lift this is a set of scans
> with heights known from another instrument.

## In short

```rust
use vision_metrology::{Line2f, Point2f};
use vision_metrology::fit::Fit;
use vision_metrology::profile::{FaceEnd, PieceConfig, Profile, Sheet, SheetEdge, seam};
use vision_metrology::relate::{Measured, Tolerance, Verdict};

// Two sheets, 1 mm apart, the right one 0.3 mm higher. One point every 0.05 mm, off by 0.01 mm.
let points = (0..401)
    .map(|i| {
        let x = 0.05 * (i as f32 - 200.0);
        let off = if i % 4 < 2 { 0.01 } else { -0.01 };
        let level = if x < 0.0 { 0.0 } else { 0.3 };
        // No point in the gap.
        (x.abs() > 0.49).then(|| Point2f::new(x, level + off))
    })
    .collect();
let profile = Profile::new(points);

// The flat faces beside the gap, by their range along the profile.
let cfg = PieceConfig::default();
let left = profile.line(-9.0..-1.0, &cfg)?.fit?;
let right = profile.line(1.0..9.0, &cfg)?.fit?;
// Where each face ends: a sharp edge.
let end = |face: &Fit<Line2f>, side| profile.end_of_face(face, side, 0.1).map(|p| p.expect("an end"));
let datum = Sheet { edge: SheetEdge::Point(end(&left, FaceEnd::Right)?), face: left };
let other = Sheet { edge: SheetEdge::Point(end(&right, FaceEnd::Left)?), face: right };

let s = seam(&datum, &other, 0.05)?;
let (gap, flush) = (s.gap.expect("a gap"), s.flush.height.expect("side by side"));
println!("gap {:.3}, flush {:.3} ± {:.4}", gap.value, flush.value, flush.sigma.unwrap());

// Random error, and an allowance of 0.004 mm for what it does not hold.
let total = flush.with_allowance(0.004)?;
let limits = Tolerance { lower: Some(0.2), upper: Some(0.4) };
assert_eq!(limits.check(total, 2.0)?, Verdict::Pass);
# Ok::<(), Box<dyn std::error::Error>>(())
```

```python
import numpy as np
import vision_metrology as vm

# A plate with a pad 0.8 mm high, as a map with cells of 0.1 by 0.5 mm, each off by about 0.005 mm.
grid = vm.HeightGrid(origin=(0.0, 0.0), step=(0.1, 0.5), width=80, height=40)
row, col = np.mgrid[:40, :80]
pad = (col >= 30) & (col < 50) & (row >= 10) & (row < 30)
heights = 0.8 * pad + np.random.default_rng(1).normal(0, 0.005, pad.shape)
height_map = vm.HeightMap.from_image(grid, heights.astype(np.float32))

plate = height_map.plane((~pad).astype(np.uint8))
top = height_map.plane(pad.astype(np.uint8))
print(round(vm.plane_step(plate, top).height.value, 2))  # 0.8

volume = height_map.volume(plate, pad.astype(np.uint8))
print(round(volume.net.value, 1), volume.missing_area)  # 16.0 0.0
total = volume.net.with_allowance(0.004 * volume.area)
print(vm.Tolerance(15.5, 16.5).check(total, k=2))  # pass
```

## From points to a profile

A `Profile` has two coordinates: the first runs along the profile, the second is the height. The
frame says which directions these are:

- **`ProfileFrame::xz`** when the points are in the frame of a table with `z` up and the feed along
  `y`: give `laser_line_to_profile` the pose of the table. The profile is then the true section of
  the part, even if the light sheet leans.
- **`ProfileFrame::of_sheet`** for a head without a table. Up is towards the camera. Without a pose
  the points are in the frame of the camera, whose `z` points away from it: `xz` would turn a rise
  into a drop.
- **`ProfileFrame::new`** for your own origin and directions.

The frame has no default.

A scan line without a point stays in its place, as `None` in Rust and as a NaN row in Python. No
function fills it. `Profile::from_laser` also keeps the brightness of the stripe, with which
`end_of_face` finds a sharp edge.

## Name the pieces

**You say where each piece lies, as a range along the profile.** The library does not split a
profile by itself. When the part moves, find an edge or a corner of it first and shift the ranges.

- End a range before the edge, by 0.5 mm or 10 samples. A range that reaches over it pulls the line.
- Use pieces that are as long as the part allows. A step from pieces of 13 mm has a third of the
  scatter of one from pieces of 1 mm.
- **Set a robust loss**: `FitConfig` with a Tukey radius of 5 times the scatter of the points, which
  is `rms` of a good piece. The defaults have none. With it, a short piece of an edge or a
  reflection is dropped, and a longer one makes the piece fail with a reason, where a plain fit
  gives a wrong number.

| Reason for no fit | Meaning | What to do |
|---|---|---|
| `TooFewPoints` | Fewer than `min_points`, 10 | Move the range, or check the stripe |
| `Hole` | A stretch without points longer than `max_hole`, 20 % of the range, also at its ends | A shadow, or a range past the end of the part |
| `OtherShape` | The robust loss dropped more than 20 % of the points | A reflection, an edge, or a radius that is too small |
| `Undetermined` | The points do not say, such as a circle through a straight piece | |

## The features

| Function | Value | Definition |
|---|---|---|
| `step` | length, angle | Between two pieces, **midway between the ends that face each other**, square to the first one. Positive when the second is above |
| `seam` | two lengths | The **gap** along the face of the first sheet, between the outermost points of the two edges, and the **flush**, which is the step between the faces |
| `corner` | point, angle | Where two lines cross, and the angle between the pieces: 180° for a flat sheet. A rounded bend has no surface there |
| `Profile::circle` | radius | Of a bend, on the side that the laser sees |
| `Profile::extremum` | point, height | The crown or the bottom of a **round** shape, smoothed over a width that you give. The highest single sample is the one with the largest error |
| `Profile::area` | area | Between the profile and a line: the section of a ribbon. Above and below apart, and `net` |

The first piece is the datum. All of these give a reason instead of a number when there is none:
pieces at more than your `max_angle`, sheets that touch, a crown that cannot be measured.

### Crowns

`extremum` smooths the profile by a parabola over `width`. Take a width below the size of the crown
that holds 11 samples or more, and a range that reaches down on both sides. It gives a reason and no
number when the profile does not fall clearly on both sides before

| Reason | it comes to |
|---|---|
| `AtEnd` | the end of the range. A ramp and a level piece have no crown |
| `Hole` | a stretch without samples of more than a quarter of `width`: a shadow, or a shiny top |
| `OtherShape` | an edge or a ridge |
| `TooFewPoints` | a place with fewer than 5 samples on a side. Take a larger width |

For **a flat top**, such as a rib, fit a `line` to it and take the `step`. For a ridge take the
`corner` of its flanks. **An edge or a ridge within a few times the noise passes the test now and
then**. At a scatter of 0.01 mm and a `width` of 1 mm, one of 8 ribs of 0.1 mm did, and read
0.02 mm too high; at 2 mm it was two of three. Of ridges with flanks of 17°, 4 of 10 did, and read
0.03 mm too low ([evidence](evidence/profiles.md#what-has-no-crown)).

### Edges of a gap

- **A sharp edge:** `end_of_face` finds where the stripe falls to half of its brightness. In a gap
  with a floor both stripes are seen, and it is where the profile crosses the middle between the
  face and the floor. Dim samples on the edge do not count. A gap is right to within 0.01 mm on average at 0.05 mm per pixel, with a floor
  and without. `drop` ends the face at a slope, such as a chamfer.
- **A rounded edge:** fit the circle and give `SheetEdge::Round`. The gap then begins at the
  outermost point of the circle, as on a drawing. The laser hardly lights that point. A radius of 1
  mm at 0.05 mm per sample has 18 points on the edge, too few to show their own noise: take it from
  the face, `circle.with_point_sigma(face.point_sigma())`. Expect a scatter of 0.06 mm, a gap that
  is 0.02 mm too small on average, and a `sigma` that is up to 1.8 times too large.
- **Do not mix them up.** With `end_of_face` at edges with a radius of 0.3 mm a gap of 1 mm measures
  0.14 mm too large, and nothing in the result shows it.

## Height maps

`HeightMap` collects profiles into a grid. Its two steps may differ, as when the feed is longer than
the distance of two samples.

- **Give each profile its place:** `add_at(points, feed, position)` with the way of the head for one
  unit of the encoder, or `add(points, pose)` for any pose.
- **A cell holds the mean of the samples nearest to its centre.** `counts` says how many. Do not
  choose cells narrower than the samples: with cells of one sample each some stay empty by chance.
- **A missing cell stays missing.** It is NaN in `image` and 0 in `mask`. `plane`, `flatness` and
  `volume` leave it out and say how much is missing. `fill_holes(max_cells)` closes small holes,
  only when you ask.

| Function | Definition |
|---|---|
| `plane` | The plane through the cells under a mask, with its covariance |
| `over` | The map of the distances from a plane |
| `flatness` | The width of the zone parallel to the plane that holds the cells, or a `share` of them. **Noise makes it wider**, by 6 to 8 times the scatter of a cell. A flat plate measured 0.08 mm at a scatter of 0.012 mm |
| `volume` | Over and under a plane. `missing_area` is not in it |
| `plane_step` | From one region to another: the middle of the second over the plane of the first |

**To use the operators for images on a map**, take `between(low, high)` for a mask: labelling,
morphology and boundaries work on it, and a missing cell is background. Operators on the heights
themselves do not measure over missing cells:

| Operator on `image()` | With a missing cell |
|---|---|
| `threshold_binary`, `threshold_band`, `threshold_hysteresis` | It is background |
| `otsu_threshold` | It is left out |
| `threshold_local_contrast`, `iso_contours`, `corr::find` | Error |
| `gray_features` | Error, if it lies in a region or beside it |
| `Edge2DDetector`, `Caliper` | No edge at the cell. Edges away from it are found |
| `gaussian` | NaN over the whole window |

## What the standard deviation covers

Neighbouring samples share speckle and pixels, so 200 samples count as about 50. The covariance of a
piece and of a plane allows for the correlation that the residuals show, and counts at least 4
samples as one in a piece of up to 250. On rendered scans it is 0.9 to 1.3 times the spread of
repeated measurements for most features ([evidence](evidence/profiles.md)). It is too large by up to
2 for a gap with a floor and for one between rounded edges. For points that have nothing in common
give `correlation: Some(1.0)`, or it is twice too large.

**These are averages.** Where more than 4 samples count as one, as on a rippled surface, the `sigma`
of a single piece of 260 samples is below 0.7 times the true one in a quarter of the cases. Average
it over several profiles before you compare it with a tolerance.

| Error | In `sigma`? | What to do |
|---|---|---|
| Speckle and noise of the sensor | Yes | |
| A ripple of the surface, or a range that reaches over an edge | Yes, as noise. The value is still shifted | Shorten the range |
| **The place of a level stripe between two pixel rows**, common to all its samples | **No** | Add 0.04 px in height, below |
| The end of a sharp edge | In part | Add 0.02 mm, or 0.4 px, to a gap |
| An overexposed stripe at a sharp edge: a gap comes out 0.055 mm too small at 2.4 times the full range | No | Lower the exposure |
| A stain at a sharp edge, darker than a quarter of the face, ends it there | No | Compare gaps of neighbouring profiles |
| A reflection over the whole piece | **No, and nothing shows it** | Compare with the nominal size |
| A reflection [brighter than the stripe](laser.md#how-the-stripe-is-chosen) over a part of the piece | Not enough | `robust` refuses it. Mask the reflection |
| A wrong calibration of the sheet, the camera or the pose | No | Below |

**Add an allowance.** One pixel of the image is `mm_per_px / sin(angle)` of height, with the angle
between the light sheet and the optical axis: 0.1 mm at 0.05 mm per pixel and 30°. So 0.04 px are
0.004 mm. Without it, a step measured on a fine, bright stripe without speckle is off by more than 3
`sigma` in one of 7 cases; with it in none of 300. For a volume the allowance counts over the
whole area.

This number comes from rendered images. On real parts the allowance for a clear edge in a photograph
was 0.03 to 0.19 px, against 0.04 px for a drawn one
([why](dimensions.md#what-the-standard-deviation-covers)), and it is not known for a stripe. Measure
it: scan the same part several times, moved a little and with another exposure, and take the
standard deviation of the results.

### A wrong light sheet

An error of the calibrated light sheet moves all points together. For a head 300 mm away with 0.05
mm per pixel ([evidence](evidence/profiles.md#a-wrong-light-sheet)):

| Error of the sheet | Angle | A height | A step of 2 mm | A level surface |
|---|---:|---:|---:|---|
| 0.05 mm along its normal | 15° | 0.19 mm | 0.001 mm | |
| | 30° | 0.09 mm | 0.001 mm | |
| | 45° | 0.05 mm | 0.001 mm | |
| 0.1° about the profile | 15° | 0.007 mm | 0.013 mm, 0.7 % | |
| | 30° | 0.003 mm | 0.006 mm, 0.3 % | |
| | 45° | 0.002 mm | 0.004 mm, 0.2 % | |
| 0.1° about the vertical | 15° | | | leans by 6.5 µm per mm |
| | 30° | | | leans by 3.0 µm per mm |
| | 45° | | | leans by 1.8 µm per mm |

So a step, a gap and a flatness do not feel an offset, and absolute heights do. **Check the scale
with a gauge block of the size of your step.**

## Is it the right number

**A confident wrong step or gap comes from points that are wrong together.** Their scatter is small,
so `sigma` is too.

- **Compare with the nominal size.** Further off than the part can be made is a wrong piece.
- **Look at several profiles.** A stain or a reflection moves along the part, a real gap does not.
- **Set a robust loss**, and read the reason when a piece has none.
- **Do not saturate** the stripe at an edge that you measure.
- Keep speckle low. At a contrast of 0.3 the scatter of a step is three times that at 0.1, and 8 %
  of the gaps between sharp edges are above 3 `sigma`, by up to 0.3 mm
  ([evidence](evidence/profiles.md#wrong-and-sure-of-it)).
