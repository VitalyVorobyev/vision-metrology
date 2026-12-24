# Run: python examples/python/part_dimensions.py
"""From an image to a pass or fail in millimetres, on a plate of known size.

The images are drawn from the plate's size through a tilted camera with lens distortion, so the
example checks its own numbers. The hole is drilled 0.1 mm too large, and has to fail."""

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import vision_metrology as vm

W, H = 640, 480
# What the standard deviation of a fit does not cover, for each edge in mm. A caliper
# reads an edge up to 0.07 px off, 0.014 mm at 0.2 mm per pixel, and any error up to that is as
# likely as another: 0.014 / sqrt(3). The random error of the points is about 0.001 mm.
ALLOWANCE = 0.008


@dataclass
class Plate:
    """A plate, in millimetres from its centre."""

    half_size: Tuple[float, float]
    hole: Tuple[float, float]
    hole_radius: float


DRAWING = Plate((35.0, 22.0), (-15.0, 5.0), 6.0)
MADE = Plate((35.01, 21.99), (-15.01, 5.0), 6.05)  # what is on the table

CAMERA = vm.CameraModel(
    vm.PinholeIntrinsics(2000, 2000, 320, 240), vm.BrownConrady5(k1=-0.2)
)
# Camera from table: 400 mm above it, tilted by 6 degrees.
TILT = 0.105
POSE = np.eye(4)
POSE[1:3, 1:3] = [[math.cos(TILT), -math.sin(TILT)], [math.sin(TILT), math.cos(TILT)]]
POSE[2, 3] = 400.0


def to_mm(pixels):
    return vm.pixel_to_plane(CAMERA, POSE, vm.Plane3.xy(), pixels)


def to_pixel(x, y):
    px = vm.plane_to_pixel(CAMERA, POSE, np.array([[x, y]], np.float64))[0]
    return float(px[0]), float(px[1])


def photograph(plate, at, angle, seed):
    """The image of a dark plate at `at` (mm) and `angle` on the bright table, with noise."""
    sub = 4
    offsets = (np.arange(sub) + 0.5) / sub - 0.5
    x = (np.arange(W)[:, None] + offsets).ravel()
    y = (np.arange(H)[:, None] + offsets).ravel()
    pixels = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    dx, dy = (to_mm(pixels) - at).T
    c, s = math.cos(angle), math.sin(angle)
    u, v = c * dx + s * dy, c * dy - s * dx
    hx, hy = plate.half_size
    solid = (abs(u) < hx) & (abs(v) < hy)
    solid &= np.hypot(u - plate.hole[0], v - plate.hole[1]) > plate.hole_radius
    covered = solid.reshape(H, sub, W, sub).mean(axis=(1, 3))
    noise = np.random.default_rng(seed).normal(0, 2, (H, W))
    return np.clip(np.round(190 - 150 * covered + noise), 0, 255).astype(np.uint8)


def nominal_features():
    """The four sides of the drawing and its hole, as calipers see them in the reference image."""
    hx, hy = DRAWING.half_size
    # Around the plate from +x to +y, 4 mm clear of the corners: the order `fit_rect` wants.
    sides = [
        ((hx, 4 - hy), (hx, hy - 4)),
        ((hx - 4, hy), (4 - hx, hy)),
        ((-hx, hy - 4), (-hx, 4 - hy)),
        ((4 - hx, -hy), (hx - 4, -hy)),
    ]
    model = vm.MetrologyModel()
    for a, b in sides:
        line = vm.MetrologyShape.line(to_pixel(*a), to_pixel(*b))
        # 13 px or more apart, and 10 px wide: the calipers share no pixels.
        model.add(vm.MetrologyObject(line, n_calipers=12))
    (x, y), r = DRAWING.hole, DRAWING.hole_radius
    radius = math.dist(to_pixel(x, y), to_pixel(x + r, y))
    circle = vm.MetrologyShape.circle(to_pixel(x, y), radius)
    model.add(vm.MetrologyObject(circle, n_calipers=16, caliper_half_width=3.0))
    return model


def main():
    # 1. Teach, once per part type.
    reference = photograph(DRAWING, (0.0, 0.0), 0.0, seed=1)
    (x0, y0), (x1, y1) = to_pixel(-40, -27), to_pixel(40, 27)
    shape = vm.ShapeModel(reference, (x0, y0, x1 - x0, y1 - y0))
    features = nominal_features()

    # 2. Locate the part that is on the table now.
    image = photograph(MADE, (3.0, -2.0), math.radians(8.0), seed=2)
    part = vm.ShapeMatcher(vm.ShapeSearchConfig()).find(image, shape)[0]
    print(
        f"found at ({part.x:.1f}, {part.y:.1f}) px, "
        f"turned by {math.degrees(part.angle):.2f} deg, score {part.score:.2f}"
    )

    # 3. Measure edge points in the image.
    measured = features.apply(
        image, part.x, part.y, part.angle, part.scale, origin=shape.origin
    )

    # 4. Convert them to millimetres, and fit there. The radius of the loss and `tol` are lengths too.
    points = []
    for m in measured:
        assert isinstance(m, vm.MetrologyResult), m
        points.append(to_mm(np.array([(e.x, e.y) for e in m.hits])))
    cfg = vm.FitConfig(loss="tukey", loss_scale=0.06, tol=2e-5)
    hole = vm.fit_circle(points[4], cfg)
    right, top, left, bottom = vm.fit_rect(points[:4], cfg).sides
    assert right and top and left and bottom, "every side has enough points"

    # 5. Relate, and check. The number says how far the dimension moves with its edges, where a gap
    # has two independent ones. `True` where the plate that was made is within the tolerance.
    GAP = math.sqrt(2)

    def width(a, b):
        found = vm.gap(a, b, "mean", 0.05).width
        assert found is not None, "opposite sides"
        return found.middle

    def within(nominal, by):
        return vm.Tolerance(nominal - by, nominal + by)

    flat = vm.Tolerance(upper=0.05)
    # The zone belongs to the whole side, and the calipers stop short of its corners.
    side = 2 * DRAWING.half_size[1]
    report = [
        ("length", width(right, left), 70.02, within(70.0, 0.05), GAP, True),
        ("height", width(top, bottom), 43.98, within(44.0, 0.05), GAP, True),
        ("hole diameter", vm.diameter(hole), 12.10, within(12.0, 0.05), 2, False),
        ("hole to left side", vm.point_line_distance(hole, left), 20.0, within(20.0, 0.05), 1, True),
        ("hole to top side", vm.point_line_distance(hole, top), 16.99, within(17.0, 0.05), 1, True),
        ("squareness", vm.perpendicularity(right, bottom, side).zone, 0.0, flat, GAP, True),
    ]
    print(f"\n{'':18} {'measured':>9} {'sigma':>8}  {'verdict':9} error, all in mm")
    for name, value, truth, tolerance, edges, good in report:
        assert value.sigma is not None, "enough points"
        value = vm.Measured(value.value, math.hypot(value.sigma, edges * ALLOWANCE))
        verdict = tolerance.check(value, k=2.0)
        error = value.value - truth
        print(f"{name:18} {value.value:9.4f} {value.sigma:8.4f}  {verdict:9} {error:+.4f}")
        assert abs(error) < 0.01, f"{name} is off by {error:.4f} mm"
        assert verdict == ("pass" if good else "fail"), name


if __name__ == "__main__":
    main()
