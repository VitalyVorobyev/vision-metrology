"""Cameras, poses and planes: what they map, which are refused, and the calibration files."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import mentions, parameters, pixels, stripe, stubbed

NAN, INF = float("nan"), float("inf")
FIXTURES = Path(__file__).resolve().parents[2] / "vision-metrology" / "tests" / "fixtures"


def camera(**changed):
    intrinsics = dict(fx=500.0, fy=520.0, cx=60.0, cy=40.0)
    distortion = {k: changed.pop(k) for k in list(changed) if k[0] in "kp"}
    return vm.CameraModel(vm.PinholeIntrinsics(**{**intrinsics, **changed}),
                          vm.BrownConrady5(**distortion))


def rotation(axis, angle):
    """Rodrigues' formula."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def pose(r=None, t=(4.0, -7.0, 300.0)):
    m = np.eye(4)
    m[:3, :3] = rotation((1, 2, 3), 0.3) if r is None else r
    m[:3, 3] = t
    return m


ABOVE = pose(np.eye(3), (0, 0, 1000))  # 1000 mm above the plane z = 0, looking down
XY = vm.Plane3.xy()


# ---------------------------------------------------------------------------
# What they map
# ---------------------------------------------------------------------------


def test_camera_types_keep_their_fields():
    k = vm.PinholeIntrinsics(800.0, 810.0, 320.0, 240.0, skew=1.5)
    assert (k.fx, k.fy, k.cx, k.cy, k.skew) == (800, 810, 320, 240, 1.5)
    d = vm.BrownConrady5(0.5, 0.25, 0.125, 2.0, 4.0)
    assert (d.k1, d.k2, d.k3, d.p1, d.p2) == (0.5, 0.25, 0.125, 2.0, 4.0)
    cam = vm.CameraModel(k, d)
    assert (cam.intrinsics.fy, cam.distortion.p1) == (810, 2.0)
    assert vm.CameraModel(k).distortion.k1 == 0.0
    assert (vm.Plane3((0, 0.6, 0.8), 7.0).n[1], vm.Plane3((0, 0.6, 0.8), 7.0).d) == pytest.approx((0.6, 7))
    grid = vm.PlaneGrid((-10.0, -20.0), 0.5, 100, 80)
    assert (grid.origin_mm, grid.mm_per_px, grid.w, grid.h) == ((-10, -20), 0.5, 100, 80)
    sheet = vm.LaserPlane((-4.0, 0.0, -2.0), 800.0)  # turned towards the camera, unit length
    assert sheet.normal == pytest.approx((-2 / 5**0.5, 0, -1 / 5**0.5))
    assert sheet.offset == sheet.as_plane3().d == pytest.approx(400 / 5**0.5)
    assert vm.LaserPlane.from_point_normal((0, 0, 400), (2, 0, 1)).offset == pytest.approx(sheet.offset)


def test_pixels_rays_and_the_plane():
    """The lens model by hand, one way, and the library's own inverse, the other way."""
    cam = camera(skew=2.0, k1=-0.1, k2=0.02, k3=0.01, p1=0.003, p2=-0.002)
    m, points = pose(), np.array([[10, 20], [-30, 5], [15, -25]], np.float32)
    x, y, z = m[:3, :3] @ np.column_stack([points, np.zeros(3)]).T + m[:3, 3:]
    x, y = x / z, y / z
    r2 = x * x + y * y
    radial = 1 - 0.1 * r2 + 0.02 * r2**2 + 0.01 * r2**3
    xd = x * radial + 2 * 0.003 * x * y - 0.002 * (r2 + 2 * x * x)
    yd = y * radial + 0.003 * (r2 + 2 * y * y) - 2 * 0.002 * x * y
    seen = np.stack([500 * xd + 2 * yd + 60, 520 * yd + 40], axis=1)
    got = vm.plane_to_pixel(cam, m, points)
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, seen, atol=1e-2)
    np.testing.assert_allclose(vm.ImageToPlane.calibrated(cam, m, XY).map(seen), points, atol=1e-2)
    rays = vm.pixel_to_ray(cam, seen)
    want = np.stack([x, y, np.ones(3)], axis=1) / np.sqrt(1 + r2)[:, None]
    np.testing.assert_allclose(rays, want, atol=1e-5)
    hits = vm.ray_plane_intersect((1.0, 2.0, 0.0), np.array([[0.1, 0.2, 1], [0, 0, -1], [1, 0, 0]]),
                                  vm.Plane3((0, 0, 1), -400.0))
    np.testing.assert_allclose(hits[0], [41, 82, 400], atol=1e-3)
    assert np.isnan(hits[1:]).all(), "behind, and parallel"
    assert np.isnan(vm.plane_to_pixel(cam, pose(np.eye(3), (0, 0, -9)), points)).all(), "behind"


def test_camera_maps():
    grid = vm.PlaneGrid((-50.0, -30.0), 2.0, 40, 30)
    m = vm.plane_grid_map(camera(), ABOVE, grid)
    assert (m.width, m.height) == (40, 30)
    columns, rows = np.meshgrid(np.arange(120, dtype=np.float32), np.arange(80, dtype=np.float32))
    # Cell (30, 25) is at (10, 20) mm.
    assert m.apply(columns)[25, 30] == pytest.approx(60 + 0.5 * 10, abs=1e-3)
    assert m.apply(rows)[25, 30] == pytest.approx(40 + 0.52 * 20, abs=1e-3)
    um = vm.undistort_map(camera(), 120, 80)
    assert (um.width, um.height) == (120, 80)
    np.testing.assert_allclose(um.apply(columns), columns, atol=1e-3)
    bent = vm.undistort_map(camera(k1=-0.5), 120, 80).apply(columns)
    assert bent[40, 119] < 119


def test_a_shape_is_fitted_on_a_tilted_plane():
    """A line and a circle of the plane, from points in the image of a tilted camera."""
    m = pose(rotation((1, 0, 0), 0.6), (4.0, -7.0, 300.0))
    plane = vm.Plane3((0.0, 0.6, 0.8), -20.0)
    on_plane = m @ plane.reference_from_plane()
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rim = np.stack([5 + 12 * np.cos(t), -3 + 12 * np.sin(t)], axis=1)
    edge = np.stack([t, 2 * t + 1], axis=1)
    cam = camera(k1=-0.1)
    to_mm = vm.ImageToPlane.calibrated(cam, m, plane)
    seen = vm.plane_to_pixel(cam, on_plane, rim)
    circle = vm.fit_circle_on_plane(to_mm, seen, vm.fit_circle(seen))
    assert (circle.cx, circle.cy, circle.r) == pytest.approx((5, -3, 12), abs=2e-3)
    assert circle.n_used == 40 and np.sqrt(np.diag(circle.covariance)).max() < 1e-3
    seen = vm.plane_to_pixel(cam, on_plane, edge)
    line = vm.fit_line_on_plane(to_mm, seen, vm.fit_line(seen))
    assert abs(line.dy / line.dx) == pytest.approx(2, abs=1e-3)
    with pytest.raises(vm.ConfigError):
        vm.fit_line_on_plane(to_mm, seen, vm.fit_line(seen), vm.FitConfig(tol=NAN))
    with pytest.raises(ValueError):
        vm.fit_line_on_plane(to_mm, seen[:5], vm.fit_line(seen))


def test_a_scale_takes_the_place_of_a_calibration():
    to_mm = vm.ImageToPlane.scale(0.25)
    mm = to_mm.map(np.array([[-8.0, 2000.5], [NAN, 1.0]]))
    assert mm.dtype == np.float64 and mm[0].tolist() == [-2.0, 500.125] and np.isnan(mm[1]).all()
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rim = np.stack([500 + 80 * np.cos(t), 300 + 80 * np.sin(t)], axis=1)
    hole = vm.fit_circle_on_plane(to_mm, rim, vm.fit_circle(rim))
    assert (hole.cx, hole.cy, hole.r) == pytest.approx((125, 75, 20), abs=1e-4)
    assert vm.Curve(rim, closed=True).to_plane(to_mm).length == pytest.approx(
        0.25 * vm.Curve(rim, closed=True).length)
    for bad in (0.0, -0.02, NAN, INF, 1e-60):
        with pytest.raises(vm.ConfigError, match="mm_per_px"):
            vm.ImageToPlane.scale(bad)
    assert repr(to_mm) == "ImageToPlane.scale(0.25)"
    text = repr(vm.ImageToPlane.calibrated(camera(), ABOVE, XY))
    assert text.startswith("ImageToPlane.calibrated(CameraModel(") and "Plane3(" in text


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_two_cameras_make_a_mosaic(dtype):
    """Cameras 100 mm apart that see 240 mm each, over a plane that is bright to the right."""
    cameras = [(camera(), pose(np.eye(3), (x, 0, 1000))) for x in (50, -50)]
    ramp = np.arange(120, dtype=dtype)[None].repeat(80, axis=0)
    # The right camera sees the same place 50 px further left.
    images = [ramp, ramp + dtype(50)]
    grid = vm.PlaneGrid.covering(cameras, [(120, 80)] * 2, 0.05, 340)
    assert grid.w == 340 and grid.origin_mm[0] == pytest.approx(-120 - 50 - 0.05 * 338, abs=1e-2)
    out = vm.mosaic(cameras, images, grid, fill=7)
    assert out.image.dtype == dtype and out.image.shape == out.source.shape == (grid.h, 340)
    row, x = grid.h // 2, grid.origin_mm[0] + grid.mm_per_px * np.arange(340)
    source = out.source[row]
    np.testing.assert_array_equal(source[np.abs(x) > 1] == 255,
                                  ((x < -170) | (x > 168))[np.abs(x) > 1])
    assert (source[(x > -169) & (x < -1)] == 0).all() and (source[(x > 1) & (x < 167)] == 1).all()
    covered = source < 255
    assert (out.image[row][~covered] == 7).all()
    np.testing.assert_allclose(out.image[row][covered], 85 + 0.5 * x[covered], atol=0.6)
    left, right = out.views
    np.testing.assert_allclose(left.off_axis[row], np.hypot(0.5 * (x + 50), left.off_axis[row].min()),
                               atol=0.1)
    same = vm.masked_zncc(left.image, right.image, left.mask, right.mask)
    assert same.pixels == ((left.mask > 0) & (right.mask > 0)).sum() and same.zncc > 0.999
    assert vm.masked_zncc(left.image, right.image, left.mask * 0).zncc is None
    with pytest.raises(ValueError, match="dtype"):
        vm.mosaic(cameras, [ramp, ramp.astype(np.uint8 if dtype == np.uint16 else np.uint16)], grid)
    with pytest.raises(ValueError):
        vm.mosaic(cameras, images[:1], grid)


def test_a_map_leaves_out_the_plane_behind_the_camera():
    r = rotation((1, 0, 0), math.radians(100.0))
    m = pose(r, -r @ [0.0, 0.0, 300.0])
    grid = vm.PlaneGrid((-2000.0, -4000.0), 50.0, 81, 161)
    _, mask = vm.plane_grid_map(camera(cx=320.0, cy=240.0), m, grid).apply_with_mask(
        np.full((480, 640), 200, np.uint8))
    x, y = np.meshgrid(-2000.0 + 50.0 * np.arange(81), -4000.0 + 50.0 * np.arange(161))
    behind = np.isnan(vm.plane_to_pixel(
        camera(), m, np.stack([x.ravel(), y.ravel()], axis=1))[:, 0]).reshape(161, 81)
    assert behind.sum() > 1000 and not mask[behind].any() and (mask == 255).sum() > 100


def test_a_folding_lens_has_no_answer_past_the_fold():
    # 1 - 1.05 r^2 is zero at r = 0.976, imaged 390 px from the centre.
    cam = camera(fx=600.0, fy=600.0, cx=639.5, cy=511.5, k1=-0.35)
    m = pose(np.eye(3), (0, 0, 500))
    past = np.array([[700.0, 511.5], [639.5 + 389.0, 511.5], [1200.0, 511.5]])
    points = np.array([[400.0, 0.0], [480.0, 0.0], [500.0, 0.0]])
    for out in (vm.ImageToPlane.calibrated(cam, m, XY).map(past), vm.pixel_to_ray(cam, past),
                vm.plane_to_pixel(cam, m, points)):
        assert np.isfinite(out[:2]).all() and np.isnan(out[2]).all()
    grid = vm.PlaneGrid((-800.0, 0.0), 100.0, 17, 1)
    _, mask = vm.plane_grid_map(cam, m, grid).apply_with_mask(np.full((1024, 1280), 200, np.uint8))
    assert np.array_equal(mask[0] == 255, np.abs(-800 + 100 * np.arange(17)) < 488)


def test_a_curve_and_a_laser_line_in_millimetres():
    turned = pose(rotation((0, 0, 1), 0.6), (0, 0, 1000))
    plane_mm = np.array([[5, -3], [60, 0], [40, 50], [-20, 30]], np.float32)
    seen = vm.plane_to_pixel(camera(), turned, plane_mm)
    curve = vm.Curve(seen, closed=True).to_plane(vm.ImageToPlane.calibrated(camera(), turned, XY))
    assert curve.closed
    np.testing.assert_allclose(curve.points, plane_mm, atol=2e-3)
    with pytest.raises(ValueError, match="does not map"):
        vm.Curve(seen).to_plane(
            vm.ImageToPlane.calibrated(camera(), np.eye(4), vm.Plane3((0.0, 0.0, 1.0), 500.0)))

    # The stripe y = 25 + 0.2 x on the sheet z = 400 - y.
    img = stripe()
    img[:, :10] = 0
    line = vm.extract_laser_line(img, vm.LaserExtractConfig(axis="cols", min_score=20.0))
    sheet = vm.LaserPlane((0.0, 1.0, 1.0), -400.0)
    profile = vm.laser_line_to_profile(camera(), sheet, line)
    assert len(profile) == 120 and profile.scan_i.tolist() == list(range(120))
    assert profile.reject[:10] == ["invalid_sample"] * 10 and profile.reject[10] is None
    assert np.isnan(profile.xyz[:10]).all() and np.isnan(profile.mm_per_px[:10]).all()
    u = np.arange(10, 120)
    tan_x, tan_y = (u - 60) / 500, (25 + 0.2 * u - 40) / 520
    z = 400 / (1 + tan_y)
    want = np.stack([tan_x * z, tan_y * z, z], axis=1)
    np.testing.assert_allclose(profile.points(), want, atol=0.2)
    np.testing.assert_allclose(profile.width[10:], [s.width for s in line.samples[10:]], rtol=1e-5)
    np.testing.assert_allclose(profile.score[10:], [s.score for s in line.samples[10:]], rtol=1e-5)
    m = pose()  # camera from reference
    moved = vm.laser_line_to_profile(camera(), sheet, line, pose=m).points()
    np.testing.assert_allclose(moved @ m[:3, :3].T + m[:3, 3], want, atol=0.2)

    grazing = vm.laser_line_to_profile(camera(), sheet, line, min_incidence=math.radians(60))
    assert set(grazing.reject[10:]) == {"grazing_ray"}
    outside = vm.laser_line_to_profile(camera(k1=-20000.0), sheet, line)
    assert "outside_lens_view" in outside.reject
    for call in (lambda: vm.LaserPlane((0.0, 0.0, 0.0), 1.0), lambda: vm.LaserPlane((0, 0, 1), 0.0),
                 lambda: vm.laser_line_to_profile(camera(), sheet, line, min_incidence=5.0)):
        with pytest.raises(ValueError):
            call()


# ---------------------------------------------------------------------------
# Which are refused
# ---------------------------------------------------------------------------


def changed(index, value):
    m = pose()
    m[index] = value
    return m


BAD_POSES = [
    changed((0, 0), NAN), changed((0, 3), NAN), changed((1, 2), INF), changed((2, 3), INF),
    changed((0, 3), 1e39), pose(-np.eye(3)), np.zeros((4, 4)), pose(2.0 * np.eye(3)),
    pose(1.01 * np.eye(3)), pose(np.array([[1, 0.01, 0], [0, 1, 0], [0, 0, 1.0]])),
    pose(np.diag([1.0, 1.0, -1.0])), changed((3, 0), 0.1), changed((3, 3), 2.0), pose().T,
]
GRID = vm.PlaneGrid((0.0, 0.0), 1.0, 8, 6)
IMAGE = np.zeros((80, 120), np.uint8)
LASER = vm.LaserPlane((0.0, 0.8, 0.6), -150.0)


def laser_line():
    return vm.extract_laser_line(stripe(), vm.LaserExtractConfig(axis="cols"))


# Every function with a pose, a camera or a plane argument, by name.
POSE_CALLS = {
    "ImageToPlane.calibrated": lambda m: vm.ImageToPlane.calibrated(camera(), m, XY),
    "plane_to_pixel": lambda m: vm.plane_to_pixel(camera(), m, pixels()),
    "plane_grid_map": lambda m: vm.plane_grid_map(camera(), m, GRID),
    "PlaneGrid.covering": lambda m: vm.PlaneGrid.covering([(camera(), m)], [(120, 80)], 0.0, 8),
    "mosaic": lambda m: vm.mosaic([(camera(), m)], [IMAGE], GRID),
    "laser_line_to_profile": lambda m: vm.laser_line_to_profile(
        camera(), LASER, laser_line(), pose=m),
    "HeightMap.add": lambda m: vm.HeightMap(vm.HeightGrid((0, 0), (1, 1), 8, 6)).add(
        np.ones((2, 3), np.float32), m),
}
CAMERA_CALLS = {
    "pixel_to_ray": lambda c: vm.pixel_to_ray(c, pixels()),
    "ImageToPlane.calibrated": lambda c: vm.ImageToPlane.calibrated(c, pose(), XY),
    "plane_to_pixel": lambda c: vm.plane_to_pixel(c, pose(), pixels()),
    "plane_grid_map": lambda c: vm.plane_grid_map(c, pose(), GRID),
    "PlaneGrid.covering": lambda c: vm.PlaneGrid.covering([(c, pose())], [(120, 80)], 0.0, 8),
    "mosaic": lambda c: vm.mosaic([(c, pose())], [IMAGE], GRID),
    "undistort_map": lambda c: vm.undistort_map(c, 8, 6),
    "laser_line_to_profile": lambda c: vm.laser_line_to_profile(c, LASER, laser_line()),
}
PLANE_CALLS = {
    "ImageToPlane.calibrated": lambda p: vm.ImageToPlane.calibrated(camera(), pose(), p),
    "ray_plane_intersect": lambda p: vm.ray_plane_intersect(
        (0.0, 0.0, 0.0), np.ones((2, 3), np.float32), p),
}
BAD_CAMERAS = [dict(fx=NAN), dict(fy=INF), dict(cx=NAN), dict(cy=INF), dict(skew=NAN), dict(fx=0.0),
               dict(fy=0.0), dict(k1=NAN), dict(p2=INF)]
BAD_PLANES = [((NAN, 0.0, 1.0), 0.0), ((0.0, INF, 1.0), 0.0), ((0.0, 0.0, 1.0), NAN),
              ((0.0, 0.0, 0.0), 1.0)]


def accepted(calls, values, word):
    """The calls that take a value, or refuse it without the word."""
    for name, call in calls.items():
        for value in values:
            try:
                call(value)
            except ValueError as error:
                if word in str(error):
                    continue
            yield f"{name}: {value!r}"


@pytest.mark.parametrize("annotation, calls", [
    ("Pose3", POSE_CALLS), ("CameraModel", CAMERA_CALLS), ("Plane3", PLANE_CALLS),
])
def test_every_function_that_takes_one_is_listed(annotation, calls):
    assert set(calls) == {
        name for name, fn, _ in stubbed()
        if not name.endswith(".__init__") and any(
            p.annotation is not None and mentions(p.annotation, {annotation})
            for p in parameters(fn))}


def test_a_camera_or_a_plane_that_cannot_be_used_is_refused():
    assert not list(accepted(CAMERA_CALLS, [camera(**bad) for bad in BAD_CAMERAS], "camera"))
    assert not list(accepted(PLANE_CALLS, [vm.Plane3(*bad) for bad in BAD_PLANES], "plane"))


def test_a_pose_that_is_not_a_rigid_transform_is_refused():
    # In a child process: a pose with a NaN once never returned.
    script = ("import sys; sys.path.insert(0, sys.argv[1]); import test_metric as t; "
              "sys.exit('; '.join(t.accepted(t.POSE_CALLS, t.BAD_POSES, 'pose')) or None)")
    run = subprocess.run([sys.executable, "-c", script, str(Path(__file__).parent)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("decimals", [3, 16])
def test_a_rotation_is_taken_as_it_is_written(decimals):
    """Half turns, where a quaternion is hard to find, and three decimals."""
    turns = [np.eye(3), rotation((1, 1, 0), math.pi), rotation((0.1, 1, 0.1), math.radians(179.9)),
             rotation((-2, 1, 0.5), 2.5), *(np.diag(d) for d in np.eye(3) * 2 - 1.0)]
    rng = np.random.default_rng(11)
    turns += [rotation(rng.normal(size=3), rng.uniform(0, math.pi)) for _ in range(200)]
    points = np.array([[10, 20], [-30, 5], [15, -25]], np.float32)
    for r in turns:
        m = np.round(pose(r), decimals)
        seen = np.column_stack([points, np.zeros(3), np.ones(3)]) @ pose(r)[:3].T
        want = [500, 520] * seen[:, :2] / seen[:, 2:] + [60, 40]
        np.testing.assert_allclose(vm.plane_to_pixel(camera(), m, points), want, atol=0.15)


# ---------------------------------------------------------------------------
# Calibration files
# ---------------------------------------------------------------------------


def document(name):
    return json.loads((FIXTURES / name).read_text())


def test_rig_and_table_calibrations_are_read_in_millimetres():
    path = FIXTURES / "rig_extrinsics.json"
    (cam0, pose0), (_, pose1) = vm.load_rig_extrinsics(str(path))
    assert cam0.intrinsics.fx == 800.0 and cam0.distortion.k1 == pytest.approx(-0.12)
    # 1.0 m and 0.1 m in the file.
    assert pose0.shape == (4, 4) and pose0[2, 3] == pytest.approx(1000.0, abs=1e-3)
    assert pose1[0, 3] == pytest.approx(100.0, abs=1e-2)
    assert len(vm.load_rig_extrinsics(path.read_bytes())) == 2

    _, (cam1, pose1) = vm.load_rig_extrinsics(str(FIXTURES / "rig_extrinsics_typed.json"))
    assert cam1.intrinsics.fx == pytest.approx(820.15426, abs=1e-3)
    assert pose1[0, 3] == pytest.approx(-59.87835, abs=1e-3)

    (cam0, pose0), (cam1, pose1) = vm.load_table_calibration(str(FIXTURES / "table_calibration.json"))
    assert (cam0.intrinsics.fx, cam0.intrinsics.cx) == pytest.approx((21440.34, 1023.5), abs=0.1)
    np.testing.assert_allclose(pose0, np.eye(4), atol=1e-6)
    assert cam1.intrinsics.fx == pytest.approx(21343.379, abs=0.1)
    assert pose1[0, 3] == pytest.approx(111.382927, abs=1e-2)


def test_a_laser_plane_is_read_in_millimetres():
    ((cam, m, sheet),) = vm.load_laser_plane(str(FIXTURES / "laserline_device.json"))
    assert cam.intrinsics.fx == pytest.approx(899.70256, abs=1e-3) and np.array_equal(m, np.eye(4))
    assert sheet.offset == pytest.approx(478.7301, abs=1e-3)
    assert sheet.normal == pytest.approx((-0.2872174, 0.0003231, -0.9578654), abs=1e-6)
    _, (_, m, sheet) = vm.load_laser_plane((FIXTURES / "rig_laserline_device.json").read_bytes())
    assert m[0, 3] == pytest.approx(-60.0, abs=1e-3)
    # The other sign in the file.
    assert (sheet.normal[2], sheet.offset) == pytest.approx((-0.9119065, 455.95606), abs=1e-3)


def test_a_calibration_file_that_cannot_be_used_is_refused():
    rig, laser = document("rig_extrinsics.json"), document("laserline_device.json")
    table = document("table_calibration.json")
    flat, tilt = {"tilt_x": 0.0, "tilt_y": 0.0}, {"tilt_x": 0.087, "tilt_y": 0.0}
    assert vm.load_rig_extrinsics(json.dumps({**rig, "sensors": [flat, flat]}).encode())
    turned = document("rig_extrinsics.json")
    turned["cam_se3_rig"][1]["rotation"] = [0.0, 0.0, 0.0, 0.0]
    matrix = table["intrinsic"]["camera1"]["matrix"]
    table["intrinsic"]["camera1"]["matrix"] = np.transpose(matrix).tolist()
    scheimpflug = {**laser["camera"], "sensor": {"type": "scheimpflug", **tilt}}
    plane = laser["laser_plane"]
    for load, text, match in [
        (vm.load_rig_extrinsics, b"not json", None), (vm.load_table_calibration, b"{}", None),
        (vm.load_rig_extrinsics, {**rig, "sensors": [flat, tilt]}, "camera1: .*tilted"),
        (vm.load_rig_extrinsics, turned, "camera1: .*quaternion"),
        (vm.load_table_calibration, table, "camera1: needs a matrix"),
        (vm.load_laser_plane, rig, None),
        (vm.load_laser_plane, {**laser, "kind": "rig_extrinsics"}, "kind"),
        (vm.load_laser_plane, {**laser, "camera": scheimpflug}, "camera0: .*tilted"),
        (vm.load_laser_plane, {**laser, "laser_plane": {**plane, "distance": 478.73}}, "metres"),
        (vm.load_laser_plane, {**laser, "laser_plane": {**plane, "distance": -0.47873}},
         "camera0: .*sign, unit or frame"),
    ]:
        with pytest.raises(ValueError, match=match):
            load(text if isinstance(text, bytes) else json.dumps(text).encode())
