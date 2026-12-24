# Run: python examples/python/profile_dimensions.py
"""From the images of a laser scan to a gap, a step and a volume in millimetres, with a verdict.

The part is drawn: two sheets with a gap between them, one 0.3 mm higher than the other, and a weld
spot on the lower one. Its true sizes are known, so the example checks its own numbers."""

import math

import numpy as np
import vision_metrology as vm

W, H = 640, 200
MM_PER_PX = 0.05
GAP, FLUSH = 1.0, 0.3
SPOT_X, SPOT_Y, SPOT_RADIUS, SPOT_HEIGHT = -8.5, 5.0, 2.0, 0.8
FEED, IMAGES = 0.2, 50  # mm between two images, and their number

# The calibration. The light sheet stands upright on the table, over its x axis, and the camera
# looks at it from 300 mm away, 30 degrees off. z is up, and the part moves along y.
ANGLE, DISTANCE = math.radians(30), 300.0
CAMERA = vm.CameraModel(
    vm.PinholeIntrinsics(DISTANCE / MM_PER_PX, DISTANCE / MM_PER_PX, W / 2, H / 2),
    vm.BrownConrady5(),
)
AXES = np.array([[1, 0, 0], [0, -math.cos(ANGLE), -math.sin(ANGLE)],
                 [0, math.sin(ANGLE), -math.cos(ANGLE)]])
POSE = np.eye(4)  # camera from table
POSE[:3, :3], POSE[2, 3] = AXES, DISTANCE
_, NY, NZ = (float(v) for v in AXES @ [0.0, 1.0, 0.0])
SHEET = vm.LaserPlane((0.0, NY, NZ), -NZ * DISTANCE)

# What the standard deviation of a result does not hold: 0.04 px in height, and 0.02 mm along the
# profile. The calibration is exact here.
HEIGHT_ALLOWANCE = 0.04 * MM_PER_PX / math.sin(ANGLE)
EDGE_ALLOWANCE = 0.02


def draw(y: float, rng: np.random.Generator) -> np.ndarray:
    """The image of the light sheet on the part at the feed `y`."""
    stripe = np.zeros((H, W))
    rows = np.arange(H)[:, None]
    for x0, x1, level in [(-20.0, -GAP / 2, 0.0), (GAP / 2, 20.0, FLUSH)]:
        x = np.linspace(x0, x1, 4000)
        spot = 1 - ((x - SPOT_X) ** 2 + (y - SPOT_Y) ** 2) / SPOT_RADIUS**2
        z = SPOT_HEIGHT * np.clip(spot, 0, None) if x0 < 0 else np.full_like(x, level)
        seen = AXES @ np.stack([x, 0 * x, z]) + np.array([[0.0], [0.0], [DISTANCE]])
        u, v = seen[:2] / seen[2] * DISTANCE / MM_PER_PX + np.array([[W / 2], [H / 2]])
        centre = np.interp(np.arange(W), u, v)
        # The blur of the lens at the end of the sheet, 0.7 px.
        ends = [0.5 * (1 + math.erf((c - u[0]) / 0.99)) * 0.5 * (1 + math.erf((u[-1] - c) / 0.99))
                for c in range(W)]
        stripe += np.array(ends) * np.exp(-0.5 * ((rows - centre) / 1.9) ** 2)
    speckle = 1 + 0.1 * rng.normal(size=(H, W))
    grey = 12 + 160 * stripe * speckle + rng.normal(0, 1.5, (H, W))
    return np.clip(np.round(grey), 0, 255).astype(np.uint8)


def piece(profile: vm.Profile, start: float, end: float) -> vm.Line:
    found = profile.line((start, end))
    assert found.fit is not None, found.reject
    return found.fit


def measure_seam(profile: vm.Profile) -> vm.Seam:
    """Gap and flush of the two sheets. The ranges end 0.5 mm before the edges, and the lower one
    leaves out the spot."""
    lower, upper = piece(profile, -6.0, -1.0), piece(profile, 1.0, 13.0)
    ends = profile.end_of_face(lower, "right", 0.1), profile.end_of_face(upper, "left", 0.1)
    assert ends[0] is not None and ends[1] is not None
    return vm.seam(vm.Sheet(lower, ends[0]), vm.Sheet(upper, ends[1]), max_angle=0.05)


def check(name: str, unit: str, measured: vm.Measured, allowance: float,
          nominal: float, off: float) -> None:
    assert measured.sigma is not None, name
    total = vm.Measured(measured.value, math.hypot(measured.sigma, allowance))
    verdict = vm.Tolerance(nominal - off, nominal + off).check(total, k=2)
    print(f"{name:6} {total.value:.3f} ± {total.sigma:.3f} {unit}  "
          f"({nominal:.3f} ± {off})  {verdict}")
    assert verdict == "pass", name


def main() -> None:
    rng = np.random.default_rng(7)
    grid = vm.HeightGrid(origin=(-14.0, 0.0), step=(0.1, FEED), width=281, height=IMAGES)
    height_map = vm.HeightMap(grid)
    settings = vm.LaserExtractConfig(
        axis="cols", max_width=20.0, max_jump_px=60.0, max_gap_scans=2, min_lead=3.0)
    seams = []
    for k in range(IMAGES):
        line = vm.extract_laser_line(draw(FEED * k, rng), settings)
        lifted = vm.laser_line_to_profile(CAMERA, SHEET, line, pose=POSE)
        height_map.add_at(lifted.points(), feed=(0.0, FEED, 0.0), position=k)
        seams.append(measure_seam(vm.Profile.from_laser(lifted, vm.ProfileFrame.xz())))

    gaps = [s.gap for s in seams if s.gap is not None]
    steps = [s.flush.height for s in seams if s.flush.height is not None]
    assert len(gaps) == len(steps) == IMAGES
    print(f"worst of {IMAGES} profiles, and the map:")
    check("gap", "mm", max(gaps, key=lambda m: abs(m.value - GAP)), EDGE_ALLOWANCE, GAP, 0.15)
    check("flush", "mm", max(steps, key=lambda m: abs(m.value - FLUSH)), HEIGHT_ALLOWANCE,
          FLUSH, 0.1)

    # The spot, over the plane of the sheet around it.
    x = grid.origin[0] + grid.step[0] * np.arange(grid.width)
    y = grid.origin[1] + grid.step[1] * np.arange(grid.height)
    from_spot = np.hypot(x[None, :] - SPOT_X, y[:, None] - SPOT_Y)
    on_sheet = x[None, :] < -1.0
    around = (on_sheet & (from_spot > SPOT_RADIUS + 0.4)).astype(np.uint8)
    spot = (on_sheet & (from_spot < SPOT_RADIUS + 0.3)).astype(np.uint8)
    plate = height_map.plane(around)
    volume = height_map.volume(plate, spot)
    # A height error common to all cells counts over the whole area.
    check("spot", "mm3", volume.net, HEIGHT_ALLOWANCE * volume.area,
          math.pi / 2 * SPOT_RADIUS**2 * SPOT_HEIGHT, 0.4)
    print(f"{volume.missing_area:.2f} mm2 of the spot without a height; "
          f"the sheet is flat to {height_map.flatness(plate, around, 0.999).zone:.3f} mm")


if __name__ == "__main__":
    main()
