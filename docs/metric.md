# Metric measurement

The `metric` module turns pixels into millimetres on the plane that you measure. There are two ways, and
everything that reports millimetres takes either, as an `ImageToPlane`:

| You know | Use | Right for |
|---|---|---|
| The millimetres per pixel | [`ImageToPlane::scale`](#a-hole-diameter-from-millimetres-per-pixel) | A telecentric lens, or a camera square to a flat part, with little distortion |
| The camera, its pose and the plane | [`ImageToPlane::calibrated`](#measure-on-a-plane) | Any view, tilted or with lens distortion |

It uses a calibration and does not produce one. You supply the intrinsics, the lens
distortion and the camera's pose; [importers](#load-a-calibration) read three kinds of JSON file.

## A hole diameter from millimetres per pixel

From an image to a diameter with its standard deviation and a verdict. The hole is drawn 200.4 px wide, at 0.02 mm per
pixel 4.008 mm.

```rust
use vision_metrology::metric::fit_circle_on_plane;
use vision_metrology::prelude::*;
use vision_metrology::relate::Verdict;

let image = Image::from_fn(320, 240, |x, y| {
    let out = (x as f32 - 160.3).hypot(y as f32 - 119.6) - 100.2;
    (40.0 + 160.0 * (out + 0.5).clamp(0.0, 1.0)).round() as u8
});

// The edge points of the hole, in pixels, from calipers on a circle near it.
let mut model = MetrologyModel::new();
let center = Point2f::new(160.0, 120.0);
let near = MetrologyObject::new(MetrologyShape::Circle { center, radius: 99.0, arc: None });
let settings = near.fit;
model.add(near)?;
let found = model.apply(&image, &Similarity2f::identity()).remove(0)?;
let MetrologyFit::Circle(in_image) = &found.fit else { panic!("a circle") };
let rim: Vec<Point2f> = found.hits.iter().map(|hit| hit.p).collect();

// The same circle in millimetres, with the same settings.
let to_mm = ImageToPlane::scale(0.02)?;
let hole = fit_circle_on_plane(&to_mm, &rim, in_image, &settings)?;

// An allowance of 0.04 px for each of the two edges: 0.0016 mm.
let size = diameter(&hole).with_allowance(0.0016)?;
println!("{:.3} ± {:.4} mm", size.value, size.sigma.expect("a standard deviation"));
assert!((size.value - 4.008).abs() < 0.001);
let limits = Tolerance { lower: Some(3.98), upper: Some(4.02) };
assert_eq!(limits.check(size, 2.0)?, Verdict::Pass);
# Ok::<(), vision_metrology::Error>(())
```

```python
import numpy as np
import vision_metrology as vm

y, x = np.mgrid[:240, :320]
out = np.hypot(x - 160.3, y - 119.6) - 100.2
image = np.round(40 + 160 * np.clip(out + 0.5, 0, 1)).astype(np.uint8)

# The edge points of the hole, in pixels, from calipers on a circle near it.
model = vm.MetrologyModel()
near = vm.MetrologyObject(vm.MetrologyShape.circle((160, 120), 99))
model.add(near)
found = model.apply(image, x=0, y=0)[0]
rim = np.array([(hit.x, hit.y) for hit in found.hits])

# The same circle in millimetres, with the same settings.
to_mm = vm.ImageToPlane.scale(0.02)
hole = vm.fit_circle_on_plane(to_mm, rim, found.circle, near.fit)

# An allowance of 0.04 px for each of the two edges: 0.0016 mm.
size = vm.diameter(hole).with_allowance(0.0016)
print(round(size.value, 3))  # 4.008
print(vm.Tolerance(3.98, 4.02).check(size, k=2))  # pass
```

`to_mm.map(p)` converts a single point: `(x, y)` px lies at `(x, y) * mm_per_px`, with the axes of the image and the
origin at the centre of pixel (0, 0).

- **Give the fit in millimetres the settings of the object.** Both fits then weigh the points alike, and the diameter
  is the one in pixels times the scale. Without them a robust loss of the object is lost: a point that it held
  back pulls at full weight.
- **With a scale, a fit that is not `Converged` in pixels is not in millimetres either**, and the verdict is `Uncertain`
  or `Fail`. So it is when too few calipers saw the hole (`LowCoverage`), also with a calibration.

### Where to get the scale

**Measure a known length.** Put a gauge or a scale where the part will lie, at the height of the edges that you
measure. Measure it in pixels with the same calipers and divide: 25 mm over 1250.0 px are 0.02 mm per pixel. Take a length that
fills most of the image.

Here the length is the distance between two round marks, 25 mm apart:

```rust
use vision_metrology::fit::FitStatus;
use vision_metrology::prelude::*;

let marks = [Point2f::new(75.0, 60.0), Point2f::new(1325.0, 60.0)];
let image = Image::from_fn(1400, 120, |x, y| {
    let to = |cx: f32| (x as f32 - cx).hypot(y as f32 - 60.4) - 30.0;
    (40.0 + 160.0 * (to(75.3).min(to(1325.3)) + 0.5).clamp(0.0, 1.0)).round() as u8
});

let mut model = MetrologyModel::new();
for center in marks {
    model.add(MetrologyObject::new(MetrologyShape::Circle { center, radius: 30.0, arc: None }))?;
}
let found = model.apply(&image, &Similarity2f::identity());
let [Ok(a), Ok(b)] = &found[..] else { panic!("two marks") };
let (MetrologyFit::Circle(a), MetrologyFit::Circle(b)) = (&a.fit, &b.fit) else { panic!("circles") };

let pitch = point_point_distance(a, b);
assert_eq!(pitch.status, FitStatus::Converged);
let mm_per_px = 25.0 / pitch.value;
assert!((mm_per_px - 0.02).abs() < 1e-6);
let to_mm = ImageToPlane::scale(mm_per_px as f32)?;
# Ok::<(), vision_metrology::Error>(())
```

```python
import numpy as np
import vision_metrology as vm

y, x = np.mgrid[:120, :1400]
out = np.minimum(np.hypot(x - 75.3, y - 60.4), np.hypot(x - 1325.3, y - 60.4)) - 30
image = np.round(40 + 160 * np.clip(out + 0.5, 0, 1)).astype(np.uint8)

model = vm.MetrologyModel()
for center in [(75, 60), (1325, 60)]:
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle(center, 30)))
a, b = model.apply(image, x=0, y=0)

pitch = vm.point_point_distance(a.circle, b.circle)
assert pitch.status == "converged"
mm_per_px = 25 / pitch.value
print(round(mm_per_px, 6))  # 0.02
to_mm = vm.ImageToPlane.scale(mm_per_px)
```

**Is the view square to the part?** Measure the length along `x`, along `y` and along both diagonals. If the scales differ, it is not.
Equal scales along `x` and `y` are not enough: a tilt of 5° about a diagonal shortens both by 0.2%, and
only the other diagonal by 0.4%.

For a telecentric lens it is also the pixel size of the sensor over the magnification.

### What a single number leaves out

| | Error of a length | Example |
|---|---|---|
| The view is tilted by `θ`, with a telecentric lens | Too short by `1 − cos θ` along the tilt, and exact across it | 5°: 0.4% |
| The view is tilted by `θ`, with any other lens | `cos θ / (1 + q)² − 1` along the tilt and `1 / (1 + q) − 1` across it, where `q = y sin θ / Z`. `Z` is the distance from the camera to the part, and `y` that of the edge from the middle of the image along the tilt, positive where the part is farther away | 5° at 400 mm, 50 mm off the middle: −2.5% on the far side and +1.8% on the near side along the tilt, −1.1% and +1.1% across |
| The edge is nearer to the camera by `h` than the gauge was, and the lens is not telecentric | Too long by `h / (Z − h)`, where `Z` is the distance from the camera to the gauge | 5 mm at 400 mm: 1.3%, or 0.05 mm on a hole of 4 mm |
| Lens distortion | Differs from place to place | Compare the gauge in the middle and near a corner |

If one of them is too much for your tolerance, [calibrate](#measure-on-a-plane).

**An error of the scale is not in `sigma`.** It makes all lengths wrong by the same factor, so more points, more parts or a
mean do not reduce it. Its relative size is `√((u / L)² + (s / n)²)` for a gauge of `L` ± `u` mm that measures
`n` ± `s` px. With 25 ± 0.002 mm and 1250 ± 0.1 px that is 0.011%, or 0.0005 mm on 4 mm. Where it counts, add it to each
dimension: `size.with_allowance(0.00011 * size.value)`.

## Measure on a plane

```rust
use vision_metrology::{Point2f, Vec3f};
use vision_metrology::metric::{
    BrownConrady5, CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3, plane_to_pixel,
};

let camera = CameraModel {
    intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 319.5, cy: 239.5, skew: 0.0 },
    distortion: BrownConrady5 { k1: -0.1, ..Default::default() },
};
// Camera from reference: the table plane lies 400 mm in front of the camera.
let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::zeros());

let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
let a = to_mm.map(Point2f::new(319.5, 239.5)).expect("the ray meets the plane");
let b = to_mm.map(Point2f::new(400.0, 300.0)).expect("the ray meets the plane");
println!("{:.2} mm apart", (b - a).norm());

// And back.
let px = plane_to_pixel(&camera, &pose, b).expect("in front of the camera");
assert!((px - Point2f::new(400.0, 300.0)).norm() < 1e-2);
```

```python
import numpy as np
import vision_metrology as vm

camera = vm.CameraModel(
    vm.PinholeIntrinsics(800, 800, 319.5, 239.5), vm.BrownConrady5(k1=-0.1)
)
pose = np.eye(4)
pose[:3, 3] = [0, 0, 400]  # camera from reference, mm

to_mm = vm.ImageToPlane.calibrated(camera, pose, vm.Plane3.xy())
a, b = to_mm.map(np.array([[319.5, 239.5], [400.0, 300.0]], np.float32))
print(round(float(np.linalg.norm(b - a)), 2))  # 50.43

t = np.linspace(0, 2 * np.pi, 16, endpoint=False)  # edge points of a circle
rim = np.stack([319.5 + 100 * np.cos(t), 239.5 + 100 * np.sin(t)], axis=1)
circle = vm.fit_circle(to_mm.map(rim))
print(round(circle.r, 2))  # 50.08, in mm
```

With a calibration, `map` removes the lens distortion and intersects the pixel's ray with the plane.
It returns `None`, or a NaN row in Python, when the ray misses the plane or the lens model
cannot place the pixel.

**The lens model has an edge.** Strong distortion coefficients describe a lens only up to
some angle: past it, the model folds and sends directions from far outside the view back
into the image. Every function here stops at the first fold. `plane_to_pixel` returns `None`
for a point beyond it, the maps below leave it empty, and a pixel that no direction before
the fold reaches has no position. If that happens inside your image, the calibration does not cover the
whole field: calibrate again with targets near the border.

**The plane must be the surface you measure.** On a part of height `h`, measured with a
plane at its base, distances come out too long by about `h / Z`, where `Z` is the distance
from the camera to the base. For a part 5 mm high seen from 400 mm that is about 1.3%.

## A line or a circle in millimetres

**Convert points, then fit.** A circle seen at an angle is an ellipse in the image, and its
centre is not the image of the circle's centre. `fit_circle_on_plane` and `fit_line_on_plane` take the
edge points and the fit in pixels, map the points that this fit used, and fit them again on the plane.

```rust
use vision_metrology::fit::{FitConfig, RobustLoss, fit_circle};
use vision_metrology::metric::{
    CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3, fit_circle_on_plane, plane_to_pixel,
};
use vision_metrology::{Point2f, Vec3f};

let camera = CameraModel {
    intrinsics: PinholeIntrinsics { fx: 1500.0, fy: 1500.0, cx: 640.0, cy: 480.0, skew: 0.0 },
    ..Default::default()
};
// A plane 400 mm away, tilted by 40°, with a hole of 30 mm radius.
let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::new(0.7, 0.0, 0.0));
let rim: Vec<Point2f> = (0..36)
    .map(|i| {
        let (sin, cos) = (i as f32 * 10f32.to_radians()).sin_cos();
        let mm = Point2f::new(12.0 + 30.0 * cos, 30.0 * sin);
        plane_to_pixel(&camera, &pose, mm).expect("in view")
    })
    .collect();

// No loss in the image, where the rim is an ellipse. The loss is 0.5 px, on the plane too.
let in_image = fit_circle(&rim, &FitConfig::default())?;
let cfg = FitConfig { loss: RobustLoss::Tukey { c: 0.5 }, ..FitConfig::default() };
let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
let hole = fit_circle_on_plane(&to_mm, &rim, &in_image, &cfg)?;
assert!((hole.model.radius - 30.0).abs() < 1e-3);
assert!((hole.model.center - Point2f::new(12.0, 0.0)).norm() < 1e-3);
# Ok::<(), vision_metrology::Error>(())
```

```python
import numpy as np
import vision_metrology as vm

camera = vm.CameraModel(vm.PinholeIntrinsics(1500, 1500, 640, 480))
c, s = np.cos(0.7), np.sin(0.7)
pose = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 400], [0, 0, 0, 1.0]])  # tilted by 40°

t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
mm = np.stack([12 + 30 * np.cos(t), 30 * np.sin(t)], axis=1)
rim = vm.plane_to_pixel(camera, pose, mm)  # the edge points, in pixels

in_image = vm.fit_circle(rim)
tukey = vm.FitConfig(loss="tukey", loss_scale=0.5)
to_mm = vm.ImageToPlane.calibrated(camera, pose, vm.Plane3.xy())
hole = vm.fit_circle_on_plane(to_mm, rim, in_image, tukey)
print(round(hole.r, 3), round(in_image.r / 1500 * 400, 1))  # 30.0 26.6: the ellipse in the image misleads
```

- **The settings are in pixels**, and are converted with the size of a pixel on the plane. The result is in millimetres.
- **A robust loss in the image can drop good points** where the view is tilted or the lens bends an edge: the shape
  is not a circle or a line there. Then use it on the plane only, as here.
- **The fit on the plane decides whether it converged.** With a calibration the fit in the image only chooses the points, and may be
  `NotConverged` where the one on the plane is `Converged`. `LowCoverage` is kept.
- **The covariance is that of the fit on the plane**, from the residuals there. Nothing is carried over from
  the pixels. Equal noise in pixels is unequal on a tilted plane, so it is
  [approximate](evidence/dimensions.md#a-tilted-plane). An error of the calibration, of the scale or of the plane is not in it.
- **On real images `sigma` can be far too small**: for the pitch of a printed board it was
  [0.19 of the scatter](evidence/physical.md#table-set-lengths) of the same distance over repeated images. Add an
  [allowance](dimensions.md#what-the-standard-deviation-covers) before you check a tolerance.
- **Do not measure at a grazing view.** From about 80° of tilt the rays of many points can miss the plane, and a fit
  through the few that are left can be far off and still say `Converged`: compare `n_used` with the number of points.

[Dimensions and tolerances](dimensions.md) goes on from there.

## A traced curve in millimetres

`Curve::to_plane` maps a whole curve: a tracked edge, the centreline of a ribbon or an edge of a
contour graph. Lengths, curvature and offsets of the result are in millimetres.

```rust
use vision_metrology::curve::Curve;
use vision_metrology::measure::{EdgeTrackConfig, EdgeTracker, PolaritySelect};
use vision_metrology::metric::{CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, Pose3};
use vision_metrology::{Image, Point2f, Vec3f};

let camera = CameraModel {
    intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 99.5, cy: 79.5, skew: 0.0 },
    ..Default::default()
};
let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::zeros());

// A vertical edge, tracked over 120 px from a prior 4 px off.
let data = (0..200 * 160).map(|i| if i % 200 >= 100 { 200u8 } else { 40 }).collect();
let image = Image::from_vec(200, 160, data).unwrap();
let prior = Curve::open(vec![Point2f::new(96.0, 20.0), Point2f::new(96.0, 140.0)]).unwrap();
let mut tracker = EdgeTracker::new(EdgeTrackConfig::new(PolaritySelect::Falling)).unwrap();
let edge = tracker.track(&image, &prior, None).unwrap();

let to_mm = ImageToPlane::calibrated(&camera, &pose, &Plane3::xy());
let mm = edge.curve.to_plane(&to_mm).unwrap();
assert!((mm.length() - 60.0).abs() < 0.01); // 0.5 mm per px
```

```python
import numpy as np
import vision_metrology as vm

camera = vm.CameraModel(vm.PinholeIntrinsics(800, 800, 99.5, 79.5), vm.BrownConrady5())
pose = np.eye(4)
pose[:3, 3] = [0, 0, 400]

image = np.full((160, 200), 40, np.uint8)
image[:, 100:] = 200
prior = np.array([[96, 20], [96, 140]], np.float32)
edge = vm.EdgeTracker(vm.EdgeTrackConfig("falling")).track(image, prior)

to_mm = vm.ImageToPlane.calibrated(camera, pose, vm.Plane3.xy())
mm = vm.Curve(edge.curve, closed=edge.closed).to_plane(to_mm)
print(round(mm.length, 2))  # 60.0
```

**Take a perimeter from a tracked edge**, not from the boundary of a mask, which goes from pixel to pixel in steps. For a drawn
disc with a perimeter of 10.09 mm, at 0.02 mm per pixel, the boundary gave 12.84 mm, the edge tracked from it 10.15 mm, and
the edge [tracked twice](edge-tracker.md#closed-priors) 10.09 mm.

Track and measure in the image, and map the result: a distance along the normal in pixels is not
one in millimetres under perspective.

## Poses

The `Pose3` of a camera is always **camera from reference**: `pose * p` takes a point in the reference
frame to the camera frame. (`HeightMap::add` takes another pose: map from points.) Translations
are in millimetres. A pose in the opposite direction gives plausible but wrong numbers, so invert it first if
your calibration exports reference from camera.

In Rust, `pose_from_matrix` makes one from a 4×4 matrix of `f64`, as calibration files and
robots give it. In Python a pose is a `(4, 4)` array with the rotation at the top left and the translation
in the last column. Both take a matrix rounded to three decimals or more, and refuse anything
else but a finite rigid transform. In Python that is a `ValueError`, as is a camera
or a plane with a non-finite value, a zero focal length or a zero normal.

For `Plane3::xy()`, the plane `z = 0`, the result is the reference frame's own `(x, y)`. For
any other plane the axes lie in that plane, with the origin at its point nearest to the
reference origin. Distances are right either way. `Plane3::reference_from_plane` is the pose of these
axes. `plane_to_pixel` and the maps below know only `z = 0`: give them
`pose * plane.reference_from_plane()` to use another plane.

## Rectify an image

| Function | Result |
|---|---|
| `undistort_map` | The same view without lens distortion |
| `plane_grid_map` | The plane seen from above, at a fixed scale in millimetres per pixel |

Both return a `warp::Map`. Build it once and apply it to every frame. A result pixel that the
camera does not see takes the border value; `apply_with_mask` also marks it.

```rust
use vision_metrology::warp::Interp;
use vision_metrology::{BorderMode, Image, Point2f, Vec3f};
use vision_metrology::metric::{CameraModel, PinholeIntrinsics, PlaneGrid, Pose3, plane_grid_map};

let camera = CameraModel {
    intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 319.5, cy: 239.5, skew: 0.0 },
    ..Default::default()
};
let pose = Pose3::new(Vec3f::new(0.0, 0.0, 400.0), Vec3f::zeros());
// 80 × 60 mm at 0.25 mm per pixel.
let grid = PlaneGrid { origin_mm: Point2f::new(-40.0, -30.0), mm_per_px: 0.25, w: 320, h: 240 };
let map = plane_grid_map(&camera, &pose, &grid);

let frame = Image::new_fill(640, 480, 90u8);
let top_down = map.apply_image(&frame, Interp::Bilinear, BorderMode::Constant(0));
assert_eq!((top_down.width(), top_down.height()), (320, 240));
```

`origin_mm` is the position of the centre of grid pixel `(0, 0)`, so grid pixel `(c, r)`
lies at `origin_mm + mm_per_px * (c, r)`.

Measure in the original image and convert the points. A rectified image has been
interpolated, which blurs edges unevenly; it is for display, for mosaics, and for matching a
part whose perspective changes across the view.

## Several cameras on one plane

`mosaic` draws the images of several calibrated cameras on one grid. `PlaneGrid::covering` finds the grid.

```rust
use vision_metrology::Image;
use vision_metrology::corr::masked_zncc;
use vision_metrology::metric::{CameraModel, PinholeIntrinsics, PlaneGrid, Pose3, mosaic};

let camera = CameraModel {
    intrinsics: PinholeIntrinsics { fx: 800.0, fy: 800.0, cx: 319.5, cy: 239.5, skew: 0.0 },
    ..Default::default()
};
// Two cameras 200 mm apart and 400 mm above the plane. Each sees 320 × 240 mm of stripes.
let cameras = [-100.0, 100.0].map(|x| (camera, Pose3::translation(-x, 0.0, 400.0)));
let images = [-100.0, 100.0].map(|x| {
    Image::from_fn(640, 480, |u, _| {
        let mm = x + (u as f32 - 319.5) * 0.5;
        (128.0 + 100.0 * (0.2 * mm).sin()) as u8
    })
});

let grid = PlaneGrid::covering(&cameras, &[(640, 480); 2], 0.02, 1000)?;
let table = mosaic(&cameras, &images, &grid, 0)?;
// Left from camera 0, right from camera 1.
assert_eq!(table.source.as_view().row(200)[100], 0);
assert_eq!(table.source.as_view().row(200)[900], 1);

// Do the two views agree where both see the plane?
let (a, b) = (&table.views[0], &table.views[1]);
let same = masked_zncc(&a.image, &b.image, Some(a.mask.as_view()), Some(b.mask.as_view()))?;
assert!(same.zncc.expect("contrast") > 0.99);
# Ok::<(), vision_metrology::Error>(())
```

```python
import numpy as np
import vision_metrology as vm

camera = vm.CameraModel(vm.PinholeIntrinsics(800, 800, 319.5, 239.5))
cameras, images = [], []
for x in (-100, 100):  # two cameras, 200 mm apart
    pose = np.eye(4)
    pose[:3, 3] = [-x, 0, 400]
    mm = x + (np.arange(640) - 319.5) * 0.5
    stripes = (128 + 100 * np.sin(0.2 * mm)).astype(np.uint8)
    cameras.append((camera, pose))
    images.append(np.tile(stripes, (480, 1)))

grid = vm.PlaneGrid.covering(cameras, [(640, 480)] * 2, margin=0.02, w=1000)
table = vm.mosaic(cameras, images, grid)
print(table.source[200, 100], table.source[200, 900])  # 0 1

a, b = table.views
print(vm.masked_zncc(a.image, b.image, a.mask, b.mask).zncc > 0.99)  # True
```

- **Each pixel comes from one camera**, the one that reads it closest to its own principal point. `source` names it, and is 255
  where no camera sees the plane. Nothing is blended, so a difference in exposure shows as a seam.
- **The plane must be the surface.** Off it, each camera shows a point at another place. The ZNCC of the
  overlap is near 1 on the right plane and falls off it. A surface without texture has none.
- **Check `grid.h` and `grid.mm_per_px` before you use a fitted grid.** Nothing limits the height, and `mosaic` allocates
  what the grid asks for. It is huge where a camera looks along the plane, whose footprint has no end, and for an
  image one or two pixels wide.

## Load a calibration

| Rust (`metric::io`) | Python | Reads |
|---|---|---|
| `import_rig_extrinsics` | `load_rig_extrinsics` | The rig export of `calibration-rs` 0.7 to 1.6; poses are camera from rig |
| `import_laser_plane` | `load_laser_plane` | The laser exports of `calibration-rs` 1.0 to 1.6, for [stripes](laser.md#from-a-calibration-export): one camera, or a rig with poses as above |
| `import_table_calibration` | `load_table_calibration` | A `calibration.json` with one `sensor2camera` pose per camera; the reference is camera 0 |

Each returns one `(CameraModel, Pose3)` per camera, in millimetres; `import_laser_plane` adds the
`LaserPlane`. A camera that cannot be
used is an error that names it, for example `camera1`: a zero focal length, a rotation that is
not one, a transposed camera matrix, or a model that `CameraModel` does not represent: a tilted
(Scheimpflug) sensor, a fisheye projection, or a distortion other than Brown-Conrady with five
coefficients.

## Check the scale

Several cameras that agree do not prove the scale right. A plane height that is wrong for all of
them makes every length wrong by the same factor, and their residuals stay small. Compare a length
with one that you know from outside. For a single view that is a gauge on the plane. For a rig it
is the path of the part, from an encoder or a robot. `trajectory` is the result of
`RigPoseEstimator.estimate`, which is [experimental](../crates/vision-metrology/README.md#experimental):

```python
encoder = vm.Measured(1250.0, 0.6)  # mm, and its standard deviation
ratio = trajectory.scale_ratio((0.0, 0.0), encoder)  # a Measured, 1 where the scale is right
if ratio is None:
    print("not checked")  # too little of the path was measured
else:
    print(vm.Tolerance(0.995, 1.005).check(ratio, k=3.0))  # "uncertain" is not checked either
```

`RigTrajectory::scale_ratio` takes the point of the part that the encoder follows. At 1.01 the
lengths are 1% too long, as from a plane 4 mm nearer than calibrated at 400 mm.

- **It does not say which is wrong.** A focal length does the same as a height, and so does an
  encoder that slips.
- **Compare the ratio with 1 at 3 `sigma`.** `Tolerance.check` with `k=3` does that.
- **`None`, or a wide `sigma`, means "not checked".** It does not mean that the scale is right.
- **Use a straight stretch at speed, and lose no frame.** 1% shows where each step is 30 of its own
  standard deviations or longer, without stops and sharp turns. The covariance of a step is in
  `RigFrame::increment_covariance`, in Python for all frames at once. For a part that hardly turns:

  ```python
  step = np.hypot(*trajectory.increments[1:, :2].T)
  variance = trajectory.increment_covariances[1:, [0, 1], [0, 1]].mean(axis=1)
  print(np.median(step / np.sqrt(variance)))  # 30 or more
  ```
- **A step that was not measured widens `sigma`.** A bridged step carries on the motion before it, and a
  single view the rotation, and each may be wrong by a whole step. One lost frame in a hundred adds
  0.6% to `sigma`, which hides an error of 1%: repeat the scan. After more than three bridged steps in
  a row, or one step in ten that was not measured in full, there is no ratio. A rig with one view has
  none at all. A burst of up to three steps, much faster than all others and lost in full, makes the path too
  short, and nothing shows it.
- **Slow or winding motion makes `sigma` large.** Noise lengthens a path, so `scale_ratio` joins
  steps into chords until each is 20 times as long as its own standard deviation: about `800 / k²`
  steps of `k` standard deviations. A turn, a jitter or a way back within a chord is missing from the
  length. `sigma` holds what may be missing, and there is no ratio where that is over half.
- `path_length_ratio` adds up the single steps, noise and all, and has no `sigma`. Where a step is ten
  times its standard deviation it reads 0.6% too much.
- A bias of the measured shifts is in the ratio and not in `sigma`.

[Bias and standard deviation](evidence/pose-and-rig.md#scale-against-an-external-length).

## Laser profiles and rigs

- [`laser_line_to_profile`](laser.md#from-pixels-to-millimetres) turns a laser stripe into
  3-D points.
- `metric::rig` combines the motion that several fixed cameras see on one moving plane into
  a single pose per frame. Its accuracy is in
  [performance and accuracy](evidence/pose-and-rig.md#planar-rig-substrate-pose).
  `RigPoseEstimator::smooth` smooths the path. Its gate rejects a single wrong step, and two
  that disagree with each other, and marks them `gated`. Two that agree within ten steps, or
  three or more in a row, count as motion: they are used and their marks are cleared. Set
  `motion_noise` to the acceleration that the substrate really has. A strong steady one can
  still lose a step or two, and in a stop-and-go motion a move that comes back less often
  than every ten steps is lost each time.
