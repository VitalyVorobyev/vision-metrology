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
| `min_lead` | 0 | Some lines have no stripe, and the surface has few reflections: set 3, so that they report none. See [below](#noise-and-reflections) |
| `max_jump_px` | 8 px | The surface has steps that move the stripe further between neighbouring lines: set the largest step. Or a reflection is [nearer than this](#noise-and-reflections) |
| `prior_weight` | 0.02 | A brighter reflection lies within `max_jump_px`. A pair of edges `d` px from the expected centre has its score divided by `1 + prior_weight · d`. For a faint stripe that is being followed, `d` is the distance from the bright spot near that centre, and counts 8 times |
| `coarse`: `NearBrightest`, in Python `search_half_width` | off | [A lit target or part is in view](#a-lit-target-in-view) and some lines have no stripe |
| `max_gap_scans` | 5 | After more than this many empty lines the whole line is searched afresh. 0 costs one line at each step that `max_jump_px` does not allow, and gives more false lines where there is no stripe |
| `roi_half_width` | 32 px | The stripe is wider than about 20 px, or moves by more than this from its first line to the second |
| `smoothing` | none | Single lines jump. The running median keeps corners and slopes. It does not reach the first and last line of a run |

In Rust all but `axis`, the widths and `min_score` are in `LaserExtractConfig::tuning`.

Scanning columns copies each column first. If you already hold a transposed image,
`ColAccess::Transposed` avoids the copy. The samples are the same.

### Noise and reflections

Some pair of edges is found on nearly every scan line, if only one made of noise. By default the
best one counts, so *a line without a stripe usually reports one*. With `min_lead` at 3 a stripe
must be 3 times as strong as the other pairs on its line, except for a few: on 640 px it is lost
when 12 others, or 3 within 32 px of it (2 near the end of the line), are stronger than a third of
it. `min_lead = 0` turns this off.

Pairs of one line are compared, and no noise is estimated, so one value serves every pixel type,
contrast and exposure. Noise makes many pairs of similar strength; a reflection or a hot pixel is
one. While a stripe is followed, 0.6 of the lead is enough. **Leave `min_lead` at 0 where the stripe has
several reflections close by, or on a grooved surface**: with 3 it is then missed on some or all of
the lines.

The table is from 10,000 lines of 512 px for each kind of scene, with a stripe 4 px wide. The lines
that are neither right nor wrong are gaps.

| Contrast over the noise | Right, wrong with `min_lead` 0 | Right, wrong with 3 |
|---|---|---|
| no stripe, noise of 0.5 grey levels or more | false on 69% | false on 0.3% or less |
| 4 | 96%, 3.6% | 78%, 1.8% |
| 5 | 99%, 0.9% | 96%, 0.8% |
| 6 | 99.8%, 0.3% | 99.5%, 0.2% |
| 8 and more | 100%, 0% | 100%, 0% |

A stripe with a Gaussian profile of σ 1.5 px has weaker edges. With a lead of 3 it is found on 63,
91, 98 and 100% of the lines.

**Reflections.** A pair further than `max_jump_px` from the expected centre does not take the place
of the stripe, however bright it is. The stripe itself may move faster than this from line to line,
as long as its *slope* changes by less. When the scan begins, and after a gap of more than
`max_gap_scans` lines, the whole line is searched, and the brighter of two stripes wins.

**Steps.** Set `max_jump_px` to the largest step of the part. After a larger one the extractor reports no
stripe, and finds it again after `max_gap_scans` + 1 lines: with a step every 50 lines, 91% of them.
It can also find a weaker reflection instead, and follow that. With a reflection of 0.6 of the stripe at
22 px, and steps of 12 to 25 px every 20 lines, the centre is wrong on 37% of the lines with
`max_jump_px` at 8, and on none with 80. Where a reflection near the stripe is *brighter* than the stripe, no
setting helps: mask it.

### A lit target in view

**By default a visible target, such as a calibration board in room light, is taken for a stripe** on lines
that have none. The corner of a bright square, or the gap between two dark rings, has a rising and a falling
edge just as a stripe does. `min_lead` does not help: such edges are strong, and there are few of them. Switch the
light off if you can, or [subtract an image without the laser](#subtract-an-image-without-the-laser).

Otherwise let only a stripe near the brightest spot count, here within 8 px of it:

```rust
use vision_metrology::laser::{CoarseMethod, LaserExtractConfig};

let mut cfg = LaserExtractConfig::default();
cfg.tuning.coarse = CoarseMethod::NearBrightest { search_half_width: 8 };
```

```python
import vision_metrology as vm

cfg = vm.LaserExtractConfig(axis="cols", search_half_width=8)
```

With no stripe to follow, that is the brightest spot of the whole line. While a stripe is followed, it is that
of the window about the expected centre. 8 suits a stripe up to 10 px wide; a wider one that saturates needs
half of its width. The table is for edges of 4 grey levels and more
(`edge_cfg.pos_thresh` and `neg_thresh`, in Rust only):

| | Whole line, the default | Near the brightest spot, 8 px |
|---|---|---|
| Chessboard, no stripe: false lines | 21% | 2.5% |
| Three scenes of dark rings, stripe on half of the lines: false on the others | 20 to 80% | 1 to 22% |
| 132 images of a real ring target, no stripe: false | 52% | 5% |
| Stripe of 60 grey levels on a chessboard of 30 and 120: right | **85%** | 49% |
| Stripe of 100 grey levels beside an area 140 brighter: right | **100%** | 0% |
| 132 real images of a stripe in the dark: points on the stripe | 70,902 | 70,902 |

**Choose the brightest spot when the stripe is the brightest thing on every line that has it, and the whole
line when it is not.** Near the brightest spot a stripe beside something brighter is lost. With thresholds
of 0, noise near the spot counts too, and 24% of the lines of the real target are false; with `min_lead` at 3
it is 13%.

**Rings that nearly touch stay hard.** Over 336 other ring scenes 17% of the lines without a stripe were false near
the brightest spot, and 71% in the worst.

More scenes are in the [evidence](evidence/edges-and-calipers.md#laser-stripes-and-a-lit-target).

#### Subtract an image without the laser

**This is the safest way where the target must stay lit.** Take one image with the laser and one without, and
extract the stripe from the difference. What is the same in both is gone, however bright it is. In Rust
`combine_images` is in the crate `vm-primitives`: add it in the same version.

```rust
use vision_metrology::Image;
use vision_metrology::laser::{LaserExtractConfig, LaserExtractor};
use vm_primitives::prep::{ImageOp, combine_images};

// A board of bright and dark squares, and a stripe on column 60.
let board = |x: usize, y: usize| if (x / 20 + y / 20) % 2 == 0 { 120u8 } else { 30 };
let stripe = |x: usize| if (58..63).contains(&x) { 60 } else { 0 };
let laser_off = Image::from_fn(200, 100, board);
let laser_on = Image::from_fn(200, 100, |x, y| board(x, y) + stripe(x));

let laser = combine_images(&laser_on, ImageOp::Subtract, &laser_off)?;
let mut cfg = LaserExtractConfig::default();
cfg.tuning.min_lead = 3.0; // lines without a stripe stay empty
let line = LaserExtractor::new().extract_line(&laser, 0..100, &cfg, None)?;
assert!(line.points().iter().all(|p| (p.x - 60.0).abs() < 0.01));
assert_eq!(line.points().len(), 100);
# Ok::<(), Box<dyn std::error::Error>>(())
```

```python
import numpy as np
import vision_metrology as vm

y, x = np.mgrid[:100, :200]
laser_off = np.where((x // 20 + y // 20) % 2 == 0, 120, 30).astype(np.uint8)
laser_on = laser_off.copy()
laser_on[:, 58:63] += 60

laser = vm.combine_images(laser_on, "subtract", laser_off)
line = vm.extract_laser_line(laser, vm.LaserExtractConfig(axis="rows", min_lead=3.0))
print(len(line.points()))  # 100
```

On a simulated chessboard of 30 and 120 grey levels with noise of 1, half of its 720 lines with a stripe of 60:

| Image | `min_lead` | Right | False, where there is no stripe |
|---|---:|---:|---:|
| Laser on | 3 | 87% | 24% |
| Difference | 0 | 98% | 57% |
| Difference | 3 | 100% | 0% |
| Difference, target moved by 0.5 px between the images | 3 | 99% | **80%** |

- **Nothing may move between the two images**, neither the part nor the camera. Half a pixel is too much: each
  edge of the target leaves a line as thin as a stripe.
- **Keep exposure, gain and room light the same**, and take the images close together. Lamps on mains current flicker, so
  expose for whole periods, 10 or 8.3 ms.
- **Neither image may saturate** where the stripe runs. White minus white is black, and the stripe is gone there.
- The noise of the difference is 1.4 times that of one image, so a faint stripe has more gaps. If the target need not be
  lit, switching the light off is better.

### What it gets wrong

- **Lines without a stripe, where the noise is uneven or sparse.** Even with `min_lead` at 3 some
  report one. A few noisy pairs have no rivals there. Set `min_score` as well:

  | Without a stripe, `min_lead` 3 | False lines |
  |---|---|
  | Even noise with brightness steps or bands, on 512 px | 0 to 0.3% |
  | 8-bit images with noise of 0.4 grey levels, and of 0.15 to 0.25 | up to 3%, up to 25% |
  | A slope of 0.2 and of 0.45 grey levels per px, noise 2 | 0.1%, 21% |
  | Ripple of ±40 grey levels with a period of 60 px | 81% |
  | A wide bright area, its noise 2 to 5 times that of the rest | up to 46% |
  | A noisy bright band 15, 30 and 50 px wide | 51, 42 and 24% |
  | Black that clips the noise at 1 and at 2 standard deviations | 16 to 29%, 26 to 35% |
  | One hot pixel per line on average | 18 to 21% |
  | Lines of 64, 40 and 20 px | 3, 26 and 71% |

- **Gaps in the stripe, with `min_lead` at 0.** Noise is reported in the gap and followed, and the
  stripe is found again only 6 lines or more after that is lost. A stripe with a contrast of
  10 times the noise that has gaps of 10 lines after every 20 is found on 52% of all lines, and 24%
  report something wrong. With `min_lead` at 3 these are 65% and 0.2%.
- **Crops under about 60 px with a brightness step**, without a stripe: 47 to 82% of the lines report
  one, even with `min_lead` at 3.
- **As many stripes as noise would make.** With `min_lead` at 3, a stripe among 12 comparable ones
  on 640 px, or 3 within 32 px, gives gaps, as with a projected grid, reflections or grooves. Leave
  `min_lead` at 0 there.
- **A brightness step beside the stripe, 5 to 7 px from its centre and stronger than it.** Where
  the background gets darker there, the step's edge is taken for the stripe's. With a stripe of
  40 grey levels and a step of 60, the centre is then wrong by 1 to 2.5 px on more than 96% of
  the lines, *without a gap*; at 8 px on 4%. Where the background gets brighter 3 px from the
  centre, the stripe is not found.
- **A stripe that crosses such a step or a bright band** has wrong centres, off by more than 1 px, on
  3 to 11% of the lines at 10 times the noise, in a test where it goes back and forth over it.
- **Uneven or soft flanks.** With one flank 3.5 times as wide as the other the centre scatters by
  more than 1 px on 6 to 15% of the lines at 12 times the noise. Raise the exposure, or `sigma`.
- **Speckle.** Where the brightness varies by 30% from grain to grain of 3 px, a stripe 8 px wide
  has wrong centres on 9% of the lines, and one 5 px wide on 1.3%. A narrower light sheet helps.
- **Hot pixels** as bright as the stripe are taken for it where the search begins, and cost up to
  6 lines each time. On 640 px of black with 2 of up to 200 grey levels per line, a stripe of
  60 is found on 86% of the lines and wrong on 4%. Replace the hot pixels first.
- **A pair more than 32 times as strong as the stripe**, anywhere on the line, ends the track, and
  so does one more than twice as strong where the stripe is hardly above the noise. Mask such a
  reflection.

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
  its ray meets the sheet at less than `min_incidence_deg`, 5° by default (`GrazingRay`),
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
| The centre follows a reflection | The scan began on it: start where the stripe is alone, or mask it. Or it is nearer than `max_jump_px` |
| Few or no lines are found on an `f32` image in 0–1 | `min_score` is [meant for 8-bit values](#images-that-are-not-8-bit) |
| Lines are lost after a step | The step exceeds `max_jump_px` |
| The centre moves to a reflection far away | The reflection is more than about 30 times as strong as the stripe, or the stripe is as faint as the noise. Mask the reflection |
| A faint stripe has gaps | `min_lead` is set, and the contrast is under about 6 times the noise. Raise the exposure, or [lower `min_lead`](#noise-and-reflections) |
| Something is reported where there is no stripe | `min_lead` is 0: [set 3](#noise-and-reflections). [A lit target](#a-lit-target-in-view): subtract an image without the laser, or search near the brightest spot. Texture or a reflection: raise `min_score` |
| Heights are off by a constant | The sheet is not in the camera frame, or its units are not millimetres |
