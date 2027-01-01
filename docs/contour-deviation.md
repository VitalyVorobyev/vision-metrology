# Compare an outline with a drawing

`relate::contour_deviation` compares the edge points of a part with its nominal contour. It says how far the
outline is off at each place, where it is outside the limits, and **which stretches were not seen at all**.

```text
drawing ─► nominal contour, placed ─► EdgeTracker ─► edge points ─► ImageToPlane ─► contour_deviation ─► ranges, pass or fail
                                                         in px           in mm
```

For a width, a diameter or an angle use [dimensions and tolerances](dimensions.md).

## In short

A plate is drawn at 0.02 mm per pixel with a bump of 0.06 mm on its upper side. A clamp covers 0.4 mm of its lower side.

```rust
use vision_metrology::curve::Curve;
use vision_metrology::metric::ImageToPlane;
use vision_metrology::measure::{EdgeTrackConfig, EdgeTracker, PolaritySelect};
use vision_metrology::relate::{ContourDeviationConfig, Tolerance, Verdict, contour_deviation};
use vision_metrology::{Image, Point2f};

// A bright plate, with a bump around x = 160 and a clamp around x = 110.
let image = Image::from_fn(320, 240, |x, y| {
    let (x, y) = (x as f32, y as f32);
    let t = (x - 160.0) / 30.0;
    let bump = if t.abs() < 0.5 { 1.5 * (1.0 + (std::f32::consts::TAU * t).cos()) } else { 0.0 };
    let inside = (x - 70.3).min(250.3 - x).min(y - 60.4 + bump).min(180.4 - y);
    let clamp = (x - 110.0).abs() < 10.0 && y > 160.0;
    let level = if clamp { 0.0 } else { (inside + 0.5).clamp(0.0, 1.0) };
    (50.0 + 130.0 * level).round() as u8
});

// The nominal contour where the plate should be, in pixels. Clockwise on screen, its normal points into the plate.
let corners = [(70.3, 60.4), (250.3, 60.4), (250.3, 180.4), (70.3, 180.4)];
let nominal = Curve::closed(corners.map(|(x, y)| Point2f::new(x, y)).to_vec())?;

// An edge every 2 px. Along the normal it goes from dark to bright.
let cfg = EdgeTrackConfig { spacing: 2.0, ..EdgeTrackConfig::new(PolaritySelect::Rising) };
let edge = EdgeTracker::new(cfg)?.track(&image, &nominal, None)?;

// All three in millimetres. A station without an edge stays without one.
let to_mm = ImageToPlane::scale(0.02)?;
let nominal = nominal.to_plane(&to_mm)?;
let stations: Option<Vec<_>> = edge.stations.iter().map(|s| to_mm.map(s.point)).collect();
let edges: Vec<_> = edge.stations.iter().map(|s| to_mm.map(s.hit.ok()?.edge.p)).collect();

let mut cfg = ContourDeviationConfig::new(0.1); // no more than 0.1 mm may stay unseen
cfg.point_sigma = Some(0.001);
let found = contour_deviation(&nominal, &stations.expect("on the plane"), &edges, &cfg)?;

// Up to 0.04 mm too much material, or 0.02 too little. The normal points into the plate.
let limits = Tolerance { lower: Some(-0.04), upper: Some(0.02) };
for range in found.outside(&limits)? {
    println!("{:.2} to {:.2} mm along the contour: {:.3} mm", range.s_start, range.s_end, range.peak);
}
println!("longest stretch not seen: {:.2} mm", found.longest_unseen);
assert_eq!(found.check(&limits, 2.0)?, Verdict::Fail);

// With wider limits the bump is allowed, but the stretch under the clamp is still unknown.
let wide = Tolerance { lower: Some(-0.08), upper: Some(0.08) };
assert!(found.outside(&wide)?.is_empty());
assert_eq!(found.check(&wide, 2.0)?, Verdict::Uncertain);
# Ok::<(), vision_metrology::Error>(())
```

```python
import numpy as np
import vision_metrology as vm

# A bright plate, with a bump around x = 160 and a clamp around x = 110.
y, x = np.mgrid[:240, :320]
t = (x - 160) / 30
bump = np.where(abs(t) < 0.5, 1.5 * (1 + np.cos(2 * np.pi * t)), 0)
inside = np.minimum.reduce([x - 70.3, 250.3 - x, y - 60.4 + bump, 180.4 - y])
level = np.clip(inside + 0.5, 0, 1)
level[(abs(x - 110) < 10) & (y > 160)] = 0
image = np.round(50 + 130 * level).astype(np.uint8)

# The nominal contour where the plate should be. Clockwise on screen, its normal points into the plate.
corners = np.array([(70.3, 60.4), (250.3, 60.4), (250.3, 180.4), (70.3, 180.4)])
nominal = vm.Curve(corners, closed=True)

# An edge every 2 px. Along the normal it goes from dark to bright.
tracker = vm.EdgeTracker(vm.EdgeTrackConfig("rising", spacing=2))
edge = tracker.track(image, corners, closed=True)

# All three in millimetres. A station without an edge is a NaN row, and stays one.
to_mm = vm.ImageToPlane.scale(0.02)
found = vm.contour_deviation(nominal.to_plane(to_mm), to_mm.map(edge.points), to_mm.map(edge.edge),
                             max_unseen=0.1, point_sigma=0.001)

# Up to 0.04 mm too much material, or 0.02 too little. The normal points into the plate.
limits = vm.Tolerance(lower=-0.04, upper=0.02)
for bad in found.outside(limits):
    print(round(bad.s_start, 2), round(bad.s_end, 2), round(bad.peak, 3))  # 1.68 1.88 -0.059
print(round(found.longest_unseen, 2))  # 0.36
print(found.check(limits, k=2))  # fail

# With wider limits the bump is allowed, but the stretch under the clamp is still unknown.
print(found.check(vm.Tolerance(-0.08, 0.08), k=2))  # uncertain
```

The nominal contour comes from a drawing, a list of points or an image of a good part. Place it
with the pose of the part: map its points with `ShapeMatch::reference_pose`
([locate a part](shape-matching.md)), or leave it where a fixture holds the part. **Keep its sharp corners**: a
contour that was thinned out cuts them, and then a good part deviates there.

**The tracker needs it in pixels.** From a drawing in millimetres, divide by the scale that `ImageToPlane::scale` takes, or map each point with
`metric::plane_to_pixel` for a calibrated camera.

**The polarity is that along the normal**, from `−n` to `+n`. A bright plate is `Rising` when its contour runs clockwise on screen. A hole in it
run the same way is `Falling`, and so is the plate when its contour is reversed. With the wrong polarity no station sees an edge, and the
error says so.

**From an image of a good part, take the edge points**, not the boundary of a mask, which goes from pixel to pixel in steps. Use the
boundary as the prior of the tracker, and the edges that it finds, in order, as the nominal contour. A second image of the same drawn
part then reads at most 0.18 px off, 0.03 rms. Against the mask's boundary it is 0.44 px, and against the smoothed `curve` of one
pass, which keeps some of the steps, 0.56. A curve [tracked twice](edge-tracker.md#closed-priors) is nearly as good as the edge points: 0.16 px, 0.06 rms.

## Too much or too little material

The sign is that of [`Curve`](curve.md): positive on the side of the normal `n = (−t_y, t_x)`. To make it "positive is too
much material", for either direction of the contour:

- **For an outer contour**, take `-d * area.signum()` with `area = nominal.signed_area()`.
- **For a hole**, take `d * area.signum()`.

In Python these are `-found.deviation * np.sign(nominal.signed_area())` and the same without the minus. Limits that differ on
the two sides turn with the sign: up to 0.3 mm too much and 0.1 too little on an outer contour of positive
area is `lower: Some(-0.3), upper: Some(0.1)`.

## What you get

| Field | Meaning |
|---|---|
| `stations` | At each station its arc length `s`, and the signed `deviation`, or `None` where nothing was seen |
| `smallest`, `largest` | The extremes, as `Measured` |
| `zone` | Twice the largest distance: the width of the zone, centred on the nominal contour, that holds all points |
| `rms` | The root-mean-square deviation |
| `longest_unseen` | The longest stretch of the contour without an edge. Above `max_unseen` the part cannot pass |
| `seen` | The share of the contour that the stations with an edge stand for |
| `motion` | With a best fit, how the points were moved |

- `outside(&limits)` lists the stretches beyond signed limits, each with its peak. `check(&limits, k)` decides on the part.
- **The two agree.** While `outside` finds a stretch, `check` with the same limits is never a pass.
- **The deviation is the distance to the nominal contour**, not the offset along the scan, which is longer at a corner. For a corner
  made with a radius of 10 px it is 2.9 px, and the offset says 4.1.
- It is the zone that a profile of a line has on a drawing, without claiming conformity to ISO 1101.

## What was not seen

**With an unseen stretch longer than `max_unseen` a part never passes.** The verdict is `Uncertain` where it would be a pass,
whatever `k` is. This includes the two ends of an open contour and the stretch across the first point of a closed one. A
deviation that was found elsewhere still fails the part.

An edge is missing where something covers the contour, and also **where the part is off by more than the search range** of the
tracker (`max_offset`, 10 px). A square tab of 14 px leaves 20 px unseen, and every other point of that part is good.

### How narrow a defect can hide

**A narrow defect can hide even when it is high.** Beside its flank a strip still sees the nominal edge: with a part of its
width, and through the blur of the image and the smoothing of the strip, which reach sideways too. So the stretch without an edge is
shorter than the defect. In a burr 4 px wide and 25 px high, stations 1 px apart can all see the nominal edge, and the part passes.

A defect of at least this width, in pixels, makes the part fail or leaves it uncertain, **if all the conditions below hold**:

```text
w = max_unseen + 2 · half_width + 4 · √(sigma² + blur²)
```

`half_width` and `sigma` are those of `EdgeTrackConfig::caliper`, both 1 px by default, and `blur` is the σ of the image's own blur. The conditions:

1. **The defect is that wide everywhere from the nominal contour to the limit**, not only where it crosses the limit. A burr with a wide head
   on a narrow stem can pass: the strips see the nominal edge on both sides of the stem.
2. **It is at least twice as high as the limit.** A lower one can read too low when it is only this wide.
3. **`threshold` is at least twice the noise**, the standard deviation of the grey levels in an even area of the image, and at least a fortieth of the
   edge's `strength`. With more noise a strip inside the defect takes the noise for an edge. **Nothing warns you**: good parts still pass. The
   default of 5 is enough for a noise of up to 2.5 grey levels, and for the strength of any edge on an 8-bit image.
4. **`max_unseen` is 2.5 spacings.** One station without an edge is then accepted, and two in a row are not. Other ratios were not measured.
5. `sigma` is 1 px or more. With less the edge is pulled towards the pixel grid.

**For a narrower defect change the strip too**, not only the spacing. `half_width: 0` reads a single line, and its edges scatter only a little
more. A higher `threshold` sees less beside a flank: **2 stands in the formula in place of 4** when `threshold` is at least a quarter of the
`strength` that the tracker reports on a good part, and still at least twice the noise. The larger of the two demands wins. On low contrast a quarter of the
strength can be less than the default of 5, and then the noise decides how far you may go down. Where the contrast
later falls, a good part becomes uncertain.

With these conditions and a blur of 0.7 px:

| Spacing | `half_width` | `threshold` | `max_unseen` | `w` |
|---:|---:|---|---:|---:|
| 4 px, the default | 1 px | 5, the default | 10 px | 16.9 px |
| 2 px | 1 px | 5 | 5 px | 11.9 px |
| 1 px | 1 px | 5 | 2.5 px | 9.4 px |
| 0.5 px | 0 | 5 | 1.25 px | 6.1 px |
| 0.5 px | 0 | a quarter of the `strength` | 1.25 px | 3.7 px |

**The blur comes from the strength of a good edge.** `strength` is the steepest slope of the edge after both smoothings, in grey levels per
pixel, and for a Gaussian blur that gives

```text
√(sigma² + blur²) ≈ contrast / (2.5 · strength)
```

with the `contrast` in grey levels between the two sides, and the median `strength` over the stations. **It comes out too small**, by up to 13 % at a blur of 0.7 px
and 18 % at 0.5, so take 1.2 times the result.

**A missing feature of the drawing reads at most half its width**, because the nearest nominal point is then on its own side. A nominal tab
of 4 × 6 px that the part does not have reads 1.5 to 2.0 px: it is beyond limits of ±1 px, and within ±2 px.

What was drawn and measured is in the [evidence](evidence/edge-tracker.md#how-narrow-a-defect-can-hide).

`longest_unseen` decides whether the part can pass. `seen` only says how much of the outline the result rests on: each station without an
edge lowers it by its own stretch, so with every second one missing it is 0.5.

## As placed, or after a best fit

By default the points are compared where they lie, so a part that is shifted or turned deviates. That is what a drawing asks
for when it locates the contour by datums.

`ContourAlignment::BestFit` first turns and shifts the points so that the sum of their squared distances is smallest. It tells the
shape from the place, and **it hides a shift**. Always look at `motion` too:

| Drawn part, 320 × 200 px | As placed | After a best fit | `motion.largest` |
|---|---:|---:|---:|
| Shifted by 2.00 px | 2.05 | 0.30 | 2.00 |
| Turned by 0.6° | 1.64 | 0.35 | 1.97 |
| A bump of 3 px | 2.93 | 2.86 | 0.08 |

Each is the middle of 20 images with noise; the ranges are in the [evidence](evidence/edge-tracker.md#an-outline-against-its-nominal-contour).

- `motion.shift` is how far the centre of the points was moved, and `motion.transform` the whole motion. The part itself is off in the
  opposite direction.
- Along a straight line, or round a circle, the contour does not say how far the part is along it, and the points are not moved that way.
- A fail after a best fit does not prove that no position would pass: least squares does not look for the smallest largest
  deviation.
- A pose from `ShapeMatcher` is already a fit to the outline, and hides a shift in the same way. To check the place, take
  the pose from the datum features.

## Noise and the limits

`point_sigma` is the standard deviation of one edge point, and `k` the guard on either side of a limit, as in
[`Tolerance::check`](dimensions.md). Take the scatter on a good part, `summary.residual_rms` of the tracker, and add in quadrature
[what one edge does not show](dimensions.md#what-the-standard-deviation-covers): 0.04 px for a sharp edge in even light, more
on real parts.

**`sigma` holds for one point, and the extremes are taken over all of them.** On a perfect contour with independent
noise the largest `|d|` is not 0:

| Stations | On average | 1 contour in 100 is above |
|---:|---:|---:|
| 100 | 2.7 `point_sigma` | 3.9 |
| 1000 | 3.4 | 4.3 |

So on average the noise only makes the extremes larger: with many stations a good part close to a limit can fail. Take
`k = 4` before you call a fail proven. With a `point_sigma` of 0.05 px it is 0.2 px.
In millimetres multiply `point_sigma` by the scale.

## What it cannot show

- **A narrow or a hidden defect**, unless the spacing and `max_unseen` [are chosen for it](#how-narrow-a-defect-can-hide).
- **A perfect sharp corner.** Blur rounds it, and that reads as up to 0.7 px at a blur of σ 0.7 px.
  Leave out the stations next to a sharp corner when the limits are that tight, and allow for the unseen stretch.
- **A perfect small radius.** It reads inside the curve by about `1 / R` px with the default strip: 0.04 px at a radius of 24 px,
  0.19 at 5 and 0.28 at 3.
- **The edge of something else.** A cover with a clear edge of its own inside the search range can be taken for the part. Keep
  `max_offset` small, and use the tracker's mask.
- **An error that all points share**, such as [the scale](metric.md#what-a-single-number-leaves-out), the height of the plane or the light.
