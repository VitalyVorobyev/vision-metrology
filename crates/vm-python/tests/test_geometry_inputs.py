"""Poses, planes, cameras and matrices: a value that cannot be used is a `ValueError`,
and every valid pose is taken as it is."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import mentions, parameters, stripe, stubbed

NAN, INF = float("nan"), float("inf")
PIXELS = np.array([[10, 12], [80, 15], [70, 60]], np.float32)
FOCAL, CENTRE = 500.0, (60.0, 40.0)


def camera(**changed):
    intrinsics = dict(fx=FOCAL, fy=FOCAL, cx=CENTRE[0], cy=CENTRE[1])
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


def changed(index, value):
    m = pose()
    m[index] = value
    return m


BAD_POSES = {
    "nan_rotation": changed((0, 0), NAN),
    "nan_translation": changed((0, 3), NAN),
    "inf_rotation": changed((1, 2), INF),
    "inf_translation": changed((2, 3), INF),
    "translation_beyond_float32": changed((0, 3), 1e39),
    "point_reflection": pose(-np.eye(3)),
    "zero": np.zeros((4, 4)),
    "scaled": pose(2.0 * np.eye(3)),
    "slightly_scaled": pose(1.01 * np.eye(3)),
    "sheared": pose(np.array([[1, 0.01, 0], [0, 1, 0], [0, 0, 1.0]])),
    "reflected": pose(np.diag([1.0, 1.0, -1.0])),
    "projective_bottom_row": changed((3, 0), 0.1),
    "scaled_bottom_row": changed((3, 3), 2.0),
    "translation_in_bottom_row": pose(t=(0, 0, 0)).T + np.outer([0, 0, 0, 1], [4, -7, 300, 0]),
}


def laser_line():
    return vm.extract_laser_line(stripe(), vm.LaserExtractConfig(axis="cols"))


LASER_PLANE = ((0.0, 0.8, 0.6), -150.0)

# Every function with a pose, a camera or a plane argument, by name.
POSE_CALLS = {
    "pixel_to_plane": lambda m: vm.pixel_to_plane(camera(), m, vm.Plane3.xy(), PIXELS),
    "project_plane_points": lambda m: vm.project_plane_points(camera(), m, PIXELS),
    "plane_grid_map": lambda m: vm.plane_grid_map(
        camera(), m, vm.PlaneGrid((0.0, 0.0), 1.0, 8, 6)),
    "Curve.to_plane": lambda m: vm.Curve(PIXELS).to_plane(camera(), m, vm.Plane3.xy()),
    "laser_line_to_profile": lambda m: vm.laser_line_to_profile(
        camera(), vm.LaserPlane(*LASER_PLANE), laser_line(), pose=m),
    "HeightMap.add": lambda m: vm.HeightMap(vm.HeightGrid((0.0, 0.0), (1.0, 1.0), 8, 6)).add(
        np.ones((2, 3), np.float32), m),
}
CAMERA_CALLS = {
    "pixel_to_ray": lambda c: vm.pixel_to_ray(c, PIXELS),
    "pixel_to_plane": lambda c: vm.pixel_to_plane(c, pose(), vm.Plane3.xy(), PIXELS),
    "project_plane_points": lambda c: vm.project_plane_points(c, pose(), PIXELS),
    "plane_grid_map": lambda c: vm.plane_grid_map(
        c, pose(), vm.PlaneGrid((0.0, 0.0), 1.0, 8, 6)),
    "undistort_map": lambda c: vm.undistort_map(c, 8, 6),
    "Curve.to_plane": lambda c: vm.Curve(PIXELS).to_plane(c, pose(), vm.Plane3.xy()),
    "laser_line_to_profile": lambda c: vm.laser_line_to_profile(
        c, vm.LaserPlane(*LASER_PLANE), laser_line()),
}
PLANE_CALLS = {
    "pixel_to_plane": lambda p: vm.pixel_to_plane(camera(), pose(), p, PIXELS),
    "ray_plane_intersect": lambda p: vm.ray_plane_intersect(
        (0.0, 0.0, 0.0), np.ones((2, 3), np.float32), p),
    "Curve.to_plane": lambda p: vm.Curve(PIXELS).to_plane(camera(), pose(), p),
}

BAD_CAMERAS = {
    "nan_fx": dict(fx=NAN), "inf_fy": dict(fy=INF), "nan_cx": dict(cx=NAN),
    "inf_cy": dict(cy=INF), "nan_skew": dict(skew=NAN), "zero_fx": dict(fx=0.0),
    "zero_fy": dict(fy=0.0), "nan_k1": dict(k1=NAN), "inf_p2": dict(p2=INF),
}
BAD_PLANES = {
    "nan_normal": ((NAN, 0.0, 1.0), 0.0), "inf_normal": ((0.0, INF, 1.0), 0.0),
    "nan_offset": ((0.0, 0.0, 1.0), NAN), "zero_normal": ((0.0, 0.0, 0.0), 1.0),
}


@pytest.mark.parametrize("annotation, calls", [
    ("Pose3", POSE_CALLS), ("CameraModel", CAMERA_CALLS), ("Plane3", PLANE_CALLS),
])
def test_every_function_that_takes_one_is_listed(annotation, calls):
    taking = {
        name for _, name, fn, _ in stubbed()
        if not name.endswith(".__init__")
        and any(p.annotation is not None and mentions(p.annotation, {annotation})
                for p in parameters(fn))
    }
    assert taking == set(calls)


@pytest.mark.parametrize("bad", sorted(BAD_POSES))
def test_a_pose_that_is_not_a_rigid_transform_is_refused(bad):
    # In a child process: a pose with a NaN once never returned.
    script = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "import test_geometry_inputs as t\n"
        "for name, call in t.POSE_CALLS.items():\n"
        "    try:\n"
        "        call(t.BAD_POSES[sys.argv[2]])\n"
        "    except ValueError as e:\n"
        "        assert 'pose' in str(e), f'{name}: {e}'\n"
        "    else:\n"
        "        raise AssertionError(f'{name} accepted the pose')\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).parent), bad],
        capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr


ROTATIONS = {
    "identity": np.eye(3),
    "tilt": rotation((1, 2, 3), 0.3),
    "half_turn_x": np.diag([1.0, -1.0, -1.0]),
    "half_turn_y": np.diag([-1.0, 1.0, -1.0]),
    "half_turn_z": np.diag([-1.0, -1.0, 1.0]),
    "half_turn_diagonal": rotation((1, 1, 0), math.pi),
    "nearly_half_turn": rotation((0.1, 1, 0.1), math.radians(179.9)),
    "large": rotation((-2, 1, 0.5), 2.5),
}
STORED = {
    "float64": lambda m: m,
    "float32": lambda m: m.astype(np.float32).astype(np.float64),
    "four_decimals": lambda m: np.round(m, 4),
    "three_decimals": lambda m: np.round(m, 3),
}


@pytest.mark.parametrize("stored", sorted(STORED))
@pytest.mark.parametrize("turn", sorted(ROTATIONS))
def test_a_valid_pose_projects_as_its_matrix_does(turn, stored):
    matrix = pose(ROTATIONS[turn])
    points = np.array([[10, 20], [-30, 5], [15, -25]], np.float32)
    homogeneous = np.column_stack([points, np.zeros(3), np.ones(3)])
    seen = homogeneous @ matrix[:3].T
    expected = FOCAL * seen[:, :2] / seen[:, 2:] + CENTRE
    got = vm.project_plane_points(camera(), STORED[stored](matrix), points)
    np.testing.assert_allclose(got, expected, atol=0.1)


def test_every_rotation_written_with_three_decimals_is_accepted():
    rng = np.random.default_rng(11)
    for _ in range(3000):
        r = rotation(rng.normal(size=3), rng.uniform(0.0, math.pi))
        vm.project_plane_points(camera(), np.round(pose(r), 3), PIXELS)


@pytest.mark.parametrize("bad", sorted(BAD_CAMERAS))
def test_a_camera_that_cannot_be_used_is_refused(bad):
    for name, call in CAMERA_CALLS.items():
        with pytest.raises(ValueError, match="camera"):
            call(camera(**BAD_CAMERAS[bad]))
            pytest.fail(f"{name} accepted the camera")


@pytest.mark.parametrize("bad", sorted(BAD_PLANES))
def test_a_plane_that_cannot_be_used_is_refused(bad):
    for name, call in PLANE_CALLS.items():
        with pytest.raises(ValueError, match="plane"):
            call(vm.Plane3(*BAD_PLANES[bad]))
            pytest.fail(f"{name} accepted the plane")


@pytest.mark.parametrize("build", [vm.Map.affine, vm.Map.projective],
                         ids=["affine", "projective"])
@pytest.mark.parametrize("value", [NAN, INF])
def test_a_map_matrix_must_be_finite(build, value):
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 2] = value
    with pytest.raises(ValueError, match="finite"):
        build(8, 6, matrix)
