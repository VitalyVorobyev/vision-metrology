# Laser stripes and profiles

`laser::LaserExtractor` finds the centre of a laser stripe on every row or column of an
image. `metric::laser_line_to_profile` turns those centres into 3-D points in millimetres,
given a calibrated camera and light sheet.

## Extract a stripe

```rust
use vision_metrology::Image;
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};

// A vertical stripe, 2 px σ, centred on x = 40.3.
let img = Image::from_fn(96, 64, |x, _| {
    let d = (x as f32 - 40.3) / 2.0;
    10.0 + 200.0 * (-0.5 * d * d).exp()
});

let mut extractor = LaserExtractor::new();
let line = extractor.extract_line(
    img.as_view(),
    0..img.height(),
    &LaserExtractConfig::default(),
    None,
).expect("the rows are inside the image");
assert_eq!(line.points.len(), 64);
assert!((line.points[10].x - 40.3).abs() < 0.05);
```

```python
import numpy as np
import vision_metrology as vm

x = np.arange(96, dtype=np.float32)
row = 10 + 200 * np.exp(-0.5 * ((x - 40.3) / 2) ** 2)
img = np.tile(row.astype(np.float32), (64, 1))

line = vm.LaserExtractor().extract_line(img, vm.LaserExtractConfig(axis="rows"))
print(round(float(line.points()[10, 0]), 1))  # 40.3
```

The centre is the midpoint between the stripe's rising and falling edge. It stays usable
when the stripe saturates, where the position of the brightest pixel means nothing.

- `line.samples` has one entry per scan line. An entry with `valid == false` found no
  stripe, and its other values mean nothing.
- `line.points` has the valid centres only, as image points.

Reuse one extractor over a sequence: it keeps its buffers.

## Choose the settings

| Setting | Default | Change it when |
|---|---|---|
| `axis` | rows | The stripe runs closer to horizontal: scan columns |
| `min_width`, `max_width` | 2–10 px | Always check these against your stripe. The width is the distance between its two edges, not its full extent: about 4.8 px for a Gaussian stripe of σ 2 px |
| `min_score` | 0 | Reflections or texture are taken for the stripe where it is missing. The score is twice the strength of the weaker edge, about half the contrast for a stripe of σ 1.5 px, so it scales with the image's intensity |
| `noise_gate` | 7.5 | The stripe is very faint, or the background has strong fine texture. See [below](#noise-and-reflections) |
| `max_jump_px` | 8 px | The surface has steps that move the stripe further between neighbouring lines, or a reflection is [nearer than this](#noise-and-reflections) |
| `prior_weight` | 0.02 | A brighter reflection lies within `max_jump_px`. A pair of edges `d` px from the expected centre has its score divided by `1 + prior_weight · d` |
| `max_gap_scans` | 5 | After more than this many empty lines the whole line is searched afresh |
| `roi_half_width` | 32 px | The stripe is wider than about 20 px, or moves by more than this from its first line to the second |
| `smoothing` | none | Single lines jump. The running median keeps corners and slopes. It does not reach the first and last line of a run |

In Rust all but `axis`, the widths and `min_score` are in `LaserExtractConfig::tuning`.

Scanning columns copies each column first. If you already hold a transposed image,
`ColAccess::Transposed` avoids the copy. The samples are the same.

### Noise and reflections

While the extractor follows a stripe it expects the next centre near the last one, moved on by
the slope of the last few lines. Two settings decide what it can confuse with the stripe there:

- **`noise_gate`, in standard deviations of the noise.** Some pair of edges is found on every
  line, if only one made of noise. The extractor estimates the noise of each line, and drops a
  pair unless both of its edges stand out from it and are about equally strong. At the default
  of 7.5, fewer than 1 line of 100 without a stripe gives one, also beside a brightness step, on
  a slanted background and on one clipped to black. A stripe of σ 1.5 px is found on 92 lines
  of 100 at a contrast of 6 times the noise, on 69 at 5 times and on 33 at 4 times. The others
  are gaps. At a gate of 6 that is 97, 90 and 66 lines, but up to 5 lines of 100 without a stripe
  give one, and up to 3 of 100 with a faint one give a wrong centre. The gate follows the image,
  so it holds for every pixel type and exposure.
- **`max_jump_px` below the distance of the nearest reflection.** Further away, a brighter
  reflection does not take the place of the stripe. The stripe may move faster than this
  from line to line, as long as its *slope* changes by less. After a larger step the
  extractor reports no stripe, and finds it again after `max_gap_scans` lines.

Some cases remain:

- When the scan begins, and after a gap, the whole line is searched and the brighter of two
  stripes wins.
- A pair more than 32 times as strong as the stripe, anywhere on the line, ends the track: mask
  such a reflection.
- **Strong fine texture hides the stripe.** The extractor cannot tell texture that repeats every
  7 to 15 px from noise. With ±10 grey levels of it, a stripe with a contrast of 40 is not found
  at all. Set `noise_gate` to 0 and `min_score` between the scores of the texture and of the
  stripe, here 10 and 17. To see both scores, extract with a `min_score` of 0, once with the laser
  off.
- **Where the stripe crosses a brightness step** within about 5 px, its lines are gaps, because
  the step moves one of its edges.
- **A stripe with one flank more than twice as wide as the other** has gaps, and at three times it
  is not found. `noise_gate` 0 with a `min_score` finds it.
- **Scan lines shorter than about 40 px** say little about their noise. They need a contrast of
  10 times the noise, and the first few lines may be gaps. Under 20 px only a strong stripe is
  found on every line.

### Images that are not 8-bit

The settings are the same for `u8`, `u16` and `f32` images of any range. Only `min_score` is in
the image's intensity units: scale it with the range when you set it.

## From pixels to millimetres

You need the camera's intrinsics and distortion, and the light sheet as a plane in the
**camera frame**, in millimetres. Both come from a calibration; this library does not
calibrate.

```rust
use vision_metrology::{Error, Vec3f};
use vision_metrology::laser::LaserLine;
use vision_metrology::metric::{
    BrownConrady5, CameraModel, LaserPlane, LaserProfileConfig, PinholeIntrinsics,
    laser_line_to_profile,
};

fn print_profile(line: &LaserLine) -> Result<(), Error> {
    let camera = CameraModel {
        intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 47.5, cy: 31.5, skew: 0.0 },
        distortion: BrownConrady5::default(),
    };
    // The sheet 2x + z = 520, in the camera frame.
    let sheet = LaserPlane::new(Vec3f::new(2.0, 0.0, 1.0), -520.0)?;

    let cfg = LaserProfileConfig::default();
    let profile = laser_line_to_profile(&camera, &sheet, line, None, &cfg)?;
    for sample in profile.samples() {
        match sample.outcome {
            Ok(p) => println!("{}: {:?} mm, {:.3} mm/px", sample.scan_i, p.point, p.mm_per_px),
            Err(why) => println!("{}: {why:?}", sample.scan_i),
        }
    }
    Ok(())
}
```

In Python, `vm.laser_line_to_profile(camera, sheet, line, pose=None)` returns arrays with
one row per scan line: `xyz`, `mm_per_px`, `score`, `width` and `scan_i`. A rejected line
has NaN in `xyz` and its reason in `reject`.

- **Frame.** Points are in the camera frame. Pass a pose, camera from reference, to get
  them in the reference frame, such as a table. See [Metric measurement](metric.md#poses).
- **Rejections.** A scan line has no point when it has no stripe (`InvalidSample`), when
  its ray meets the sheet at less than `min_incidence_deg`, 5° by default (`GrazingRay`),
  when they meet behind the camera (`BehindCamera`), or when the lens model
  [cannot place the pixel](metric.md#measure-on-a-plane) (`OutsideLensView`).
- **Precision.** `mm_per_px` says how far the point moves for one pixel of error in the
  stripe centre. Multiply it by the centre error you expect. It grows quickly as the ray
  and the sheet become parallel, so compare it across the field before you fix the
  camera's position.

The `laser_profile` example measures the height of a 30 mm step this way. The accuracy on
synthetic scenes is in
[performance and accuracy](evidence/edges-and-calipers.md#laser-profiles).

## When it fails

| Symptom | Usual cause |
|---|---|
| Most lines are invalid | The stripe is outside `min_width` to `max_width`, or `axis` is wrong |
| The centre follows a reflection | The scan began on it: start where the stripe is alone, or mask it. Or it is nearer than `max_jump_px` |
| Few or no lines are found on an `f32` image in 0–1 | `min_score` is [meant for 8-bit values](#images-that-are-not-8-bit) |
| Lines are lost after a step | The step exceeds `max_jump_px` |
| The centre moves to a reflection far away | The reflection is more than about 30 times as strong as the stripe, or the stripe is as faint as the noise. Mask the reflection |
| A faint stripe has gaps | Its contrast is under about 7 times the noise. Raise the exposure, or [lower `noise_gate`](#noise-and-reflections) |
| A clear stripe is not found on a textured surface | [Fine texture](#noise-and-reflections) counts as noise: set `noise_gate` to 0 and `min_score` |
| Something is reported where there is no stripe | Texture or a reflection: raise `min_score`. Noise: raise `noise_gate` |
| Heights are off by a constant | The sheet is not in the camera frame, or its units are not millimetres |
