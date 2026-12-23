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
| `min_score` | 0 | Always set it [above the noise](#noise-and-reflections). Reflections or texture are taken for the stripe. The score is the sum of the two edge strengths, less the `prior_weight` penalty, so it scales with contrast |
| `prior_weight` | 0.2 | The image is not 8-bit, or the stripe is very faint. See [below](#images-that-are-not-8-bit) |
| `max_jump_px` | 8 px | The surface has steps that move the stripe further between neighbouring lines |
| `max_gap_scans` | 5 | After more than this many empty lines the whole line is searched afresh |
| `roi_half_width` | 32 px | A reflection is nearer than this: [set it below the distance](#noise-and-reflections). The stripe is wider, or moves quickly |
| `smoothing` | none | Single lines jump. The running median keeps corners and slopes. It does not reach the first and last line of a run |

In Rust `prior_weight` and the last four are in `LaserExtractConfig::tuning`.

Scanning columns copies each column first. If you already hold a transposed image,
`ColAccess::Transposed` avoids the copy. The samples are the same.

### Noise and reflections

While the extractor follows a stripe it looks only within `roi_half_width` of it. Two settings
decide what it can confuse with the stripe there:

- **`min_score` above the noise.** At 0, noise passes for a stripe on lines that have none.
  With the default `sigma`, a pair of edges made of noise scores up to about twice the noise's
  standard deviation, and a stripe of σ 1.5 px about half its contrast. For a noise of 2 grey
  levels, 5 rejects almost all noise and keeps stripes of contrast 15 and up.
- **`roi_half_width` below the distance of the nearest reflection.** A brighter reflection
  inside the window takes the place of the stripe. In a synthetic test with reflections 15 to
  28 px away, 55 lines of 200 were wrong with the default of 32 px, and 6 with 12 px. The
  stripe must still move by less than this between neighbouring lines.

A brighter reflection outside the window does no harm, up to about 30 times the strength of the
stripe. When a step moves the stripe out of the window, only noise is left in it. The extractor
sees that the pair it follows could be noise and that a stronger one is elsewhere on the line.
It then reports no stripe, and finds it again after `max_gap_scans` lines. This needs a contrast
of at least about 6 times the noise.

### Images that are not 8-bit

On each line the extractor first finds the bright spot, then scores every edge pair: the
sum of the two edge strengths, less `prior_weight` for each pixel between the pair's centre
and that spot. Edge strengths are in the image's intensity units, so `prior_weight` and
`min_score` are too. The default of 0.2 suits 8-bit values. On another range the same number
is far too strong or has no effect, so scale both settings with the intensity:

| Image | `prior_weight` |
|---|---|
| `u8`, or `f32` in 0–255 | 0.2 |
| `f32` in 0–1 | 0.0008 (0.2 / 255) |
| `u16` over its full range | 51 (0.2 × 257) |

A pair whose penalty exceeds its strengths has a negative score, so even `min_score = 0`
rejects it. This loses faint stripes first. Set `prior_weight` to 0 to turn the penalty off.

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
| The centre follows a reflection | `min_score` is too low, or `roi_half_width` includes the reflection |
| Few or no lines are found on an `f32` image in 0–1 | `prior_weight` is still 0.2. [Scale it](#images-that-are-not-8-bit) |
| Lines are lost after a step | The step exceeds `max_jump_px` |
| The centre moves to a reflection far away | The reflection is more than about 30 times as strong as the stripe, or the stripe is as faint as the noise. Mask the reflection |
| Noise is reported where there is no stripe | `min_score` is [too low](#noise-and-reflections) |
| Heights are off by a constant | The sheet is not in the camera frame, or its units are not millimetres |
