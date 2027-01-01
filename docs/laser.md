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
let points = line.points();
assert_eq!(points.len(), 64);
assert!((points[10].x - 40.3).abs() < 0.05);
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

- `line.samples` has one entry per scan line. Where no stripe was found, `stripe` is `None` in
  Rust. In Python `valid` is false, and `center` and the other values are `None`.
- `line.points()` gives the valid centres only, as image points.

Reuse one extractor over a sequence: it keeps its buffers.

## Choose the settings

| Setting | Default | Change it when |
|---|---|---|
| `axis` | rows | The stripe runs closer to horizontal: scan columns |
| `min_width`, `max_width` | 2–10 px | Always check these against your stripe. The width is the distance between its two edges, not its full extent: about 4.8 px for a Gaussian stripe of σ 2 px |
| `min_score` | 0 | Reflections or texture are taken for the stripe where it is missing. The score is twice the strength of the weaker edge, about half the contrast for a stripe of σ 1.5 px, so it scales with the image's intensity |
| `min_lines` | 12 | The shortest piece of stripe that counts, in scan lines. Shorter ones [are left out](#how-the-stripe-is-chosen): lower it when they matter, raise it when smooth bright bars or grooves are taken for the stripe |
| `max_gap_lines` | 5 | The stripe is broken by dark spots: a piece goes on over so many empty lines in a row |
| `smoothing` | none | Single lines jump. The running median keeps corners and slopes. It does not reach the first and last line of a run |

In Rust `max_gap_lines`, `smoothing` and the edge detector are in `LaserExtractConfig::tuning`.

Scanning columns copies each column first. If you already hold a transposed image,
`ColAccess::Transposed` avoids the copy. The samples are the same.

### How the stripe is chosen

Some pair of edges is found on nearly every scan line, if only one made of noise. So no line is judged alone.
The stripe is the best path over all lines together, and a line can also have none:

- each line that a piece of stripe covers counts for it, and it must cover `min_lines` or more;
- a deviation from its course, a change of width and, a little, a change of strength count against it. A step or a kink costs more
  the larger it is, up to what a new piece costs. A wide stripe may move further than a narrow one;
- on each line it counts less, the fainter it is than the brightest light there, and next to nothing beside light much brighter;
- a line passed over within a piece counts against it too, and more than `max_gap_lines` in a row end it;
- on a line with many edges as strong as the stripe's own, as in strong noise, a piece earns less, so there it must be longer, up to 4 times.

No noise is estimated, so the same settings serve every pixel type, contrast and exposure. **The scene must be dark apart from the
laser**: switch other light off.

**A piece shorter than `min_lines` is left out.** That is the price for empty lines that stay empty. If your stripe has shorter pieces, lower
`min_lines`: at 8 more dashes are found, and more false pieces. A piece that the first or the last line of the image cuts off
needs only about half, and in a scan of fewer than 2 × `min_lines` lines, half of its lines are enough. The shortest piece that is found on at least 90% of the
trials, with the default of 12 and a Gaussian stripe of σ 1.5 px:

| Scene | Lines |
|---|---:|
| Dark, contrast 10 times the noise or more | 12 |
| Dark, 6 times the noise | 14 |
| Dark, 4 times the noise | 29 |

**Noise.** On 512 px, with a stripe 4 px wide. The lines that are neither right nor wrong are gaps.

| Contrast over the noise | Right | Wrong |
|---|---:|---:|
| no stripe | | 0% |
| 4 | 98.0% | 1.6% |
| 5 | 99.4% | 0.5% |
| 6 and more | 99.9% | 0.1% |

**Reflections and second stripes.** The brighter light wins, unless it is there on a few lines only. It does not matter which
comes first. An image read from its last line gives the same stripe, but where the path changes from one light to another, or passes a dark stretch, a few lines differ.

- **A reflection fainter than the stripe** is followed on a dark stretch of the stripe, as nothing tells them apart there. Up to 90% of its brightness it does no harm to a straight stripe
  with a few dark lines or a step, and up to 85% to one that begins late, ends early or is dark for 15 to 60 lines.
- **Beside a stripe that turns, jumps or is broken all the time, an unbroken, straight reflection has to be fainter.** If not, the whole scan goes to the reflection:

  | Shape of the stripe | Lost beside a reflection of |
  |---|---:|
  | Bends whose slope changes by up to 0.2 px per line from one line to the next | 90% |
  | 0.4 to 0.8 px | 70 to 80% |
  | 1 px | 70% |
  | 1.25 to 1.5 px | 50 to 60% |
  | Ribs of 5 or 6 lines, 3 to 6 px high | 70 to 75% |
  | The same, 10 to 20 px high | 55 to 70% |
  | Ribs of 6 lines, 30 px high | 50% |
  | The same, 45 px high | 40% |
  | Ribs of 10 lines, 20 px high | 75% |
  | Every third line dark | 60% |
  | Every second line dark | 6 to 8% |

- **A reflection brighter than the stripe takes its place** for as long as it is there. Heights measured from these lines are wrong by the distance between
  the two lights, and **nothing in the result marks them**. Mask it, or pass only the lines without it as `scan`.
  0.5.0 kept the stripe there with its default settings, if the scan began before the reflection did.
- **A short glare does no harm**: up to about 25 lines at twice the brightness of the stripe, and 20 at 4 times. At the first or the last
  line of the scan it is 12 and 4.
- **Where the stripe is dim beside a brighter reflection, the reflection takes its place.** Beside one of 80% of the
  stripe's usual brightness, a patch that dims the stripe to 20% may be 11 lines long, and one that dims it to 40% 19 lines. Beside
  one of 30%, a patch of 20% may have 40 lines. If a part has longer dark patches, mask the reflection or leave it out of the image you pass.

These lengths are for light 50 px away. At 140 px they are up to 1.6 times as long, and nearer light takes over sooner. Each is where the
price of two jumps, there and back, is paid off.

**Steps.** The stripe is found again on the next line after a step, whatever its size, if both sides are long
enough. Sides of 5 lines are enough when the step is small, as in grooves and ribs. Where a line shows both sides at once, it may stay empty.

**A sequence of images.** Each call looks at its own image only, so the result does not depend on the
images before. Give it all lines of an image at once: pieces do not go on from one call to the next.

### What it gets wrong

- **Light brighter than the stripe** on more than a few lines, and a dim stretch beside a reflection. [See above](#how-the-stripe-is-chosen).
- **Short pieces.** [See above](#how-the-stripe-is-chosen). A stripe broken into dashes shorter than `min_lines`, with gaps longer
  than `max_gap_lines`, is lost, though the dashes lie on one line. This happens at the dim ends of a stripe, and where dark
  print breaks it: [on real images](evidence/edges-and-calipers.md#choosing-the-stripe) 2% of the columns that 0.5.0 found, and 1 to 11%
  with edge thresholds of 4 grey levels. Lower the thresholds first, then `min_lines`.
- **Bars and grooves as smooth as a stripe**, where there is no stripe. Ripples of 15 px across the lines, 10 grey levels high, give
  false lines on up to 98%. So does a brightness step on crops of 20 to 30 px, on 58 to 77%.
- **Noise in a gap.** A noisy pair of edges that happens to lie on the course is reported in a gap of a few lines.
- **A brightness step beside the stripe, 5 to 7 px from its centre and stronger than it.** Where
  the background gets darker there, the step's edge is taken for the stripe's. With a stripe of
  40 grey levels and a step of 60, the centre is then wrong by 1 to 2.5 px on more than 96% of
  the lines, *without a gap*; from 8 px on it is right. Where the background gets brighter 3 px from the
  centre, the stripe is not found.
- **A stripe that crosses such a step or a bright band** has wrong centres, off by more than 1 px, on
  1 to 7% of the lines at 10 times the noise, in a test where it goes back and forth over it.
- **A wide stripe on a steep slope.** Where the stripe moves by 8 to 16 px from line to line and is as much wider, 7 to 26% of the lines
  have wrong centres, up to 3 points more than with 0.5.0. Scan along the other axis.
- **Tight curves.** All lines are found while the slope changes by at most 1 px per line from one line to
  the next, and 97% and more up to 1.5 px. At 2 px it is 84 to 93% where the steepest part moves by 7.6 px a line
  and about 40% at 10 px. At 3 px whole scans are lost. 0.5.0 finds all lines up to 2 px and 63 to 100% above.
  Scan along the other axis, or with a finer step.
- **Uneven or soft flanks.** With one flank 3.5 times as wide as the other the centre scatters by
  more than 1 px on 2 to 12% of the lines at 12 times the noise. Raise the exposure, or `sigma`.
- **Speckle.** Where the brightness varies by 30% from grain to grain of 3 px, a stripe 8 px wide
  has wrong centres on 1.4% of the lines, and one 5 px wide on 1.1%. A narrower light sheet helps.
- **A faint stripe below the edge thresholds.** With thresholds of 4 grey levels, a stripe of 15 is above them on
  single lines only, and these are too scattered to count. With the default of 0 it is found on 95% and more at up to 4 grey levels of noise.

### Images that are not 8-bit

The settings are the same for `u8`, `u16` and `f32` images of any range. Only `min_score` is in
the image's intensity units: scale it with the range when you set it.

## From pixels to millimetres

You need the camera's intrinsics and distortion, and the light sheet as a plane in the
**camera frame**, in millimetres. Both come from a calibration; this library does not
calibrate. It [reads the export](#from-a-calibration-export) of `calibration-rs`.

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
  its ray meets the sheet at less than `min_incidence`, in radians and 5° by default (`GrazingRay`),
  when they meet behind the camera (`BehindCamera`), or when the lens model
  [cannot place the pixel](metric.md#measure-on-a-plane) (`OutsideLensView`).
- **Precision.** `mm_per_px` says how far the point moves for one pixel of error in the
  stripe centre. Multiply it by the centre error you expect. It grows quickly as the ray
  and the sheet become parallel, so compare it across the field before you fix the
  camera's position.

### From a calibration export

`import_laser_plane` reads the laser exports of `calibration-rs` 1.0 to 1.6, and
`laser_line_to_profile` does the rest. The file here is in this repository: run the code
from `crates/doc-snippets`, or give the path of your own export. Its laser meets the target, 500 mm away, at
`x` = 640 px.

```rust
use vision_metrology::Image;
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};
use vision_metrology::metric::{LaserProfileConfig, io::import_laser_plane, laser_line_to_profile};

let stripe = |x: usize| 10.0 + 200.0 * (-0.125 * (x as f32 - 640.0).powi(2)).exp();
let image = Image::from_fn(1280, 720, |x, _| stripe(x));

let export = std::fs::read("../vision-metrology/tests/fixtures/laserline_device.json")?;
let (camera, _pose, sheet) = import_laser_plane(&export)?[0];
let cfg = LaserExtractConfig::default();
let line = LaserExtractor::new().extract_line(image.as_view(), 0..720, &cfg, None)?;
let profile = laser_line_to_profile(&camera, &sheet, &line, None, &LaserProfileConfig::default())?;
assert_eq!(profile.points().len(), 720);
assert!((profile.points()[360].z - 499.8).abs() < 0.1); // mm
# Ok::<(), Box<dyn std::error::Error>>(())
```

```python
import numpy as np
import vision_metrology as vm

row = 10 + 200 * np.exp(-0.125 * (np.arange(1280) - 640.0) ** 2)
image = np.tile(row.astype(np.float32), (720, 1))

path = "../vision-metrology/tests/fixtures/laserline_device.json"
camera, pose, sheet = vm.load_laser_plane(path)[0]
line = vm.LaserExtractor().extract_line(image, vm.LaserExtractConfig(axis="rows"))
profile = vm.laser_line_to_profile(camera, sheet, line)
print(round(float(profile.xyz[360, 2]), 1))  # 499.8
```

- **One camera or a rig.** There is one entry per camera. Each plane is in the frame of its own camera. For
  a rig, pass the pose to `laser_line_to_profile`, and the points of all cameras are in the rig's
  frame.
- **What is checked.** The export is in metres and does not say so. A plane that is in another unit or frame,
  or has the wrong sign, is an error when it does not pass through the laser lines that the export holds. An
  export stripped of its `diagnostics` has no such lines: then only a plane more than 10 m away, and a rig's
  plane that differs between the camera and the rig frame, are refused.
- **A tilted (Scheimpflug) sensor is refused**, as in [every import](metric.md#load-a-calibration).

The `laser_profile` example measures the height of a 30 mm step this way. The accuracy on
synthetic scenes is in
[performance and accuracy](evidence/edges-and-calipers.md#laser-profiles).

To measure a step, a gap, a ribbon or a volume on such points, go on with
[measuring on laser profiles](profiles.md).

## When it fails

| Symptom | Usual cause |
|---|---|
| Most lines are invalid | The stripe is outside `min_width` to `max_width`, or `axis` is wrong |
| The centre follows a reflection | It is on more lines than the stripe, or as many and brighter. Mask it |
| Few or no lines are found on an `f32` image in 0–1 | `min_score` is [meant for 8-bit values](#images-that-are-not-8-bit) |
| Short pieces of the stripe are missing | They are shorter than [`min_lines`](#how-the-stripe-is-chosen) |
| A faint stripe has gaps | The contrast is under about 5 times the noise: raise the exposure. Or the edge thresholds are above 0 |
| Something is reported where there is no stripe | Other light than the laser: switch it off. Grooves or texture: raise `min_score` or `min_lines` |
| Heights are off by a constant | The sheet is not in the camera frame, or its units are not millimetres |
