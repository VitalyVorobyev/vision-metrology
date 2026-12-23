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
| `noise_gate` | 4.3 | The stripe is very faint, or too many lines without one report one. See [below](#noise-and-reflections) |
| `max_jump_px` | 8 px | The surface has steps that move the stripe further between neighbouring lines, or a reflection is [nearer than this](#noise-and-reflections) |
| `prior_weight` | 0.02 | A brighter reflection lies within `max_jump_px`. A pair of edges `d` px from the expected centre has its score divided by `1 + prior_weight · d`. For a faint stripe that is being followed, `d` is the distance from the bright spot near that centre, and counts 8 times |
| `max_gap_scans` | 5 | After more than this many empty lines the whole line is searched afresh |
| `roi_half_width` | 32 px | The stripe is wider than about 20 px, or moves by more than this from its first line to the second |
| `smoothing` | none | Single lines jump. The running median keeps corners and slopes. It does not reach the first and last line of a run |

In Rust all but `axis`, the widths and `min_score` are in `LaserExtractConfig::tuning`.

Scanning columns copies each column first. If you already hold a transposed image,
`ColAccess::Transposed` avoids the copy. The samples are the same.

### Noise and reflections

Some pair of edges is found on every scan line, if only one made of noise. The extractor
therefore estimates the noise beside each pair, from about 64 px on either side, and drops the
pair unless both of its edges stand out by `noise_gate` standard deviations. The gate follows the
image, so one value serves every contrast and exposure. While a stripe is followed, 0.6 of the gate
is enough near where the last lines lead to expect it.

At the default of 4.3, at most 1 line of 100 without a stripe reports one. This was measured on
10,000 lines for each kind of background: even noise, noise that differs along the line, brightness
steps, slopes, wide bright bands, hot pixels, and backgrounds clipped to black or white. A stripe
4 px wide is then found as follows; the other lines are gaps, except for the wrong centres:

| Contrast over the noise | Right centres | Wrong centres |
|---|---|---|
| 4 | 83% | 2.1% |
| 5 | 97% | 0.7% |
| 6 | 99.5% | 0.2% |
| 8 and more | 100% | 0% |

A stripe with a Gaussian profile of σ 1.5 px has weaker edges, and is found on 70, 92, 98 and 100%.

**Reflections.** A pair further than `max_jump_px` from the expected centre does not take the place
of the stripe, however bright it is. The stripe itself may move faster than this from line to line,
as long as its *slope* changes by less. After a larger step the extractor reports no stripe, and finds it
again after `max_gap_scans` + 1 lines. When the scan begins, and after such a gap, the whole line is
searched, and the brighter of two stripes wins.

### What it gets wrong

- **A bright area narrower than about 50 px that is noisier than the rest**, as photon noise makes
  it. It is too narrow to show its own noise. Without a stripe, a band 110 grey levels brighter,
  with 2.2 times the noise, reports one on 1.4% of the lines when it is 50 px wide, on 9% at 30
  px and on 42% at 15 px. Set `min_score`.
- **A brightness step beside the stripe, 5 to 7 px from its centre and stronger than it.** Where
  the background gets darker there, the step's edge is taken for the stripe's. With a stripe of
  40 grey levels and a step of 60, the centre is then wrong by 1 to 2.5 px on more than 96% of
  the lines, *without a gap*; at 8 px on 4%. Where the background gets brighter 3 px from the
  centre, the stripe is not found.
- **A stripe that crosses such a step** has wrong centres, off by more than 1 px, on 3 to 6% of the
  lines in a test where it goes back and forth over the step. It has gaps on up to 25% where its
  contrast is 10 times the noise. Crossing a bright band 12 to 30 px wide costs such a stripe a
  third of its lines, and 5 to 10% are wrong.
- **Uneven or soft flanks.** With one flank 3.5 times as wide as the other the centre scatters by
  more than 1 px on 6 to 15% of the lines at 12 times the noise, and for a Gaussian stripe of σ
  3.5 px on 14% at 10 times. Raise the exposure, or `sigma`.
- **Speckle.** Where the brightness varies by 30% from grain to grain of 3 px, a stripe 8 px wide
  has wrong centres on 9% of the lines, and one 5 px wide on 1.3%. A narrower light sheet helps.
- **Brightness ripple counts as noise.** A stripe of 40 grey levels on a ripple of ±40 with a period
  of 60 px is not found. On fine texture of ±10 grey levels a stripe of 60 loses up to 4% of its
  lines.
- **Dense hot pixels on a background clipped to black.** One pixel alone is never taken for a
  stripe. But more than about 2 isolated ones in 1000 look like noise that the clipping hides,
  and the stripe gets gaps. With hot pixels of up to 200 grey levels, a stripe of 60 is found on
  97% of the lines at 2 in 1000, on 57% at 3 and on none at 5, on lines of 512 px. Replace the
  hot pixels first, or set `noise_gate` to 0 and `min_score`.
- **A stripe that lights one pixel per line** is taken for a hot pixel, and never found. Its
  brighter neighbour must have 0.3 of its height.
- **Noise that is smoothed along the line and half clipped to black.** With a background at 0 whose
  neighbouring pixels are correlated by 0.67, 9 to 16% of the lines without a stripe report one.
  Raise the camera's black level, or set `min_score`.
- **Quiet 8-bit values stored as `f32` or scaled to `u16`.** When the noise is under 0.4 of the
  original grey level, most of it is rounded away, and the extractor cannot know the size of the
  rounding step. Up to 25% of the lines without a stripe report one. Pass the `u8` image.
- **Single scan lines.** The noise that clipping hides, and that of lines shorter than 64 px, is
  taken from up to 16 lines of the range together. With one line of a clipped background at a
  time, up to 8% report a stripe where there is none.
- **A pair more than 32 times as strong as the stripe**, anywhere on the line, ends the track, and
  so does one more than twice as strong where the stripe is hardly above the noise. Mask such a
  reflection.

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
| A faint stripe has gaps | Its contrast is under about 6 times the noise. Raise the exposure, or [lower `noise_gate`](#noise-and-reflections) |
| Something is reported where there is no stripe | Texture or a reflection: raise `min_score`. Noise: raise `noise_gate`, and see [what it gets wrong](#what-it-gets-wrong) |
| Heights are off by a constant | The sheet is not in the camera frame, or its units are not millimetres |
