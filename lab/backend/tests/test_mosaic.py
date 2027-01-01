"""`/api/mosaic`. The numbers of one mosaic are in the contract fixture `mosaic.json`."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import vision_metrology as vm
from helpers import calibrate, ok, scenes, upload
from PIL import Image as PILImage

WIDTH, HEIGHT, STANDOFF_MM = 320, 240, 500.0
GRID = {"origin_mm": [-60.0, -40.0], "mm_per_px": 1.0, "width": 120, "height": 80}


def _pixels(response) -> np.ndarray:
    assert response.headers["content-type"] == "image/png"
    return np.asarray(PILImage.open(io.BytesIO(response.content)), dtype=np.float64)


@pytest.fixture
def tilted(client):
    """A request for the printed plane that two cameras see, tilted against both."""
    calibration, images, _ = scenes.upload_mosaic(client)
    cameras = [{"camera_index": i, "image_id": image} for i, image in enumerate(images)]
    return {"calibration_id": calibration, "cameras": cameras, "plane": scenes.mosaic_plane(), "grid": scenes.MOSAIC_GRID}


def test_a_mosaic_is_made_on_the_plane_of_the_request(client, tilted):
    """Its grid is in the plane's own coordinates, those of `ImageToPlane` and of Measure."""
    grid = scenes.MOSAIC_GRID
    x, y = (o + grid["mm_per_px"] * np.arange(n) for o, n in zip(grid["origin_mm"], (grid["width"], grid["height"]), strict=True))
    printed = scenes.mosaic_pattern(*np.meshgrid(x, y))
    for scale in (4.0, 0.01):  # of the normal and the offset together
        plane = {name: scale * value for name, value in tilted["plane"].items()}
        body = ok(client.post("/api/mosaic", json=tilted | {"plane": plane}))
        assert np.abs(_pixels(client.get(body["image_url"])) - printed).max() < 3.0

    fitted = ok(client.post("/api/mosaic", json=tilted | {"grid": {}}))
    assert fitted["union_coverage_fraction"] > 0.7
    off = tilted["plane"] | {"d": tilted["plane"]["d"] + 40.0}
    wrong = ok(client.post("/api/mosaic", json=tilted | {"plane": off}))
    assert wrong["overlaps"][0]["zncc"] < 0.95

    url = wrong["image_url"]
    picture = client.get(url)
    assert client.get(url, headers={"If-None-Match": picture.headers["etag"]}).status_code == 304
    # Where two views of a wrong plane overlap, blending them shows.
    assert np.abs(_pixels(client.get(url, params={"feather": "true"})) - _pixels(picture)).max() > 1.0
    assert _pixels(client.get(wrong["source_id_url"])).shape == (grid["height"], grid["width"], 3)


def test_a_mosaic_that_cannot_be_made_is_refused(client, tilted):
    first, second = tilted["cameras"]
    for own, status in (
        ({"calibration_id": "cal-999"}, 404),
        ({"cameras": [first, second | {"camera_index": 7}]}, 400),
        ({"cameras": [first]}, 422),
        ({"plane": {"nx": 0.0, "ny": 0.0, "nz": 0.0, "d": 1.0}}, 400),
    ):
        assert client.post("/api/mosaic", json=tilted | own).status_code == status, own
    for part in ("image", "source_id"):
        assert client.get(f"/api/mosaic/mosaic-9/{part}").status_code == 404


def _mosaic(client, grid: dict, f: float, k1: float = 0.0, pose=None, offsets=(-80.0, 80.0), size=(WIDTH, HEIGHT)):
    """Two cameras with this lens over blank images, side by side unless a pose is given."""
    rig = {"intrinsic": {}, "extrinsic": {}}
    for i, offset in enumerate(offsets):
        own = np.eye(4) if pose is None else pose
        if pose is None:
            own[0, 3], own[2, 3] = -offset, STANDOFF_MM
        rig["intrinsic"][f"camera{i}"] = {
            "matrix": [[f, 0.0, size[0] / 2], [0.0, f, size[1] / 2], [0.0, 0.0, 1.0]],
            "distortion": [k1, 0.0, 0.0, 0.0, 0.0], "frame_cols": size[0], "frame_rows": size[1]}
        rig["extrinsic"][f"camera{i}"] = {"sensor2camera": np.asarray(own).tolist()}
    image = upload(client, "raw.png", scenes.png(np.full(size[::-1], 160, np.uint8)))
    cameras = [{"camera_index": i, "image_id": image} for i in (0, 1)]
    calibration = calibrate(client, json.dumps(rig).encode())
    return client.post("/api/mosaic", json={"calibration_id": calibration, "cameras": cameras, "grid": grid})


def test_a_lens_that_sees_no_image_border(client):
    """The lens model ends 98 px from the centre, inside every border of the image."""
    explicit = ok(_mosaic(client, GRID, 150.0, -0.35))
    assert explicit["union_coverage_fraction"] == 1.0 and explicit["origin_mm"] == GRID["origin_mm"]
    fitted = ok(_mosaic(client, {}, 150.0, -0.35))
    # Each view is a disc of 488 mm radius, and the discs are 160 mm apart.
    assert fitted["width"] * fitted["mm_per_px"] == pytest.approx(1.04 * (2 * 487.95 + 160.0), abs=1.0)
    assert fitted["union_coverage_fraction"] > 0.6


@pytest.mark.parametrize("k1", [-0.15, -0.2, -0.25])
def test_the_fitted_grid_holds_all_that_a_wide_lens_sees(client, k1):
    """The lens model covers most of the image border, a few samples of it, or none."""
    fitted = ok(_mosaic(client, {}, 600.0, k1, offsets=(0.0, 0.0), size=(1280, 1024)))
    camera = vm.CameraModel(vm.PinholeIntrinsics(600.0, 600.0, 640.0, 512.0), vm.BrownConrady5(k1=k1))
    pose = np.eye(4)
    pose[2, 3] = STANDOFF_MM
    pixels = np.stack(np.meshgrid(np.arange(0.0, 1280, 4), np.arange(0.0, 1024, 4)), axis=2).reshape(-1, 2)
    mm = vm.ImageToPlane.calibrated(camera, pose, vm.Plane3.xy()).map(pixels)
    mm = mm[np.isfinite(mm).all(axis=1)]
    lo = np.array(fitted["origin_mm"])
    hi = lo + fitted["mm_per_px"] * np.array([fitted["width"], fitted["height"]])
    assert ((mm >= lo) & (mm <= hi)).all()
    # And little more: the margin is 2% on each side.
    assert (hi - lo < 1.06 * np.ptp(mm, axis=0)).all()


def test_a_view_across_the_horizon_is_fitted_by_its_border(client):
    """The plane ends at the horizon, not at the lens: a sample inside the image can lie
    arbitrarily far away and must not stretch the grid."""
    tilt, roll = np.radians([80.0, 85.0])
    ct, st, cr, sr = np.cos(tilt), np.sin(tilt), np.cos(roll), np.sin(roll)
    turn = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    pose = np.eye(4)
    pose[:3, :3], pose[2, 3] = turn, STANDOFF_MM
    fitted = ok(_mosaic(client, {}, 150.0, pose=pose))
    at, zero = np.linspace(0, 1, 40), np.zeros(40)
    border = np.concatenate([np.stack(e, axis=1) for e in ((at, zero), (at, zero + 1), (zero, at), (zero + 1, at))])
    pixels = border * [WIDTH - 1, HEIGHT - 1]
    rays = np.c_[(pixels - [WIDTH / 2, HEIGHT / 2]) / 150.0, np.ones(160)] @ turn
    centre = -turn.T @ [0.0, 0.0, STANDOFF_MM]
    t = -centre[2] / rays[:, 2]
    seen = centre[:2] + t[t > 0, None] * rays[t > 0, :2]
    assert 0 < (t > 0).sum() < len(t)
    assert fitted["width"] * fitted["mm_per_px"] == pytest.approx(1.04 * np.ptp(seen[:, 0]), rel=0.01)


def test_a_fitted_grid_is_at_most_2000_px_high(client):
    """As in the desktop app. An image of one column sees a line, which has no grid."""
    fitted = ok(_mosaic(client, {}, 450.0, offsets=(0.0, 0.0), size=(40, 400)))
    assert (fitted["width"], fitted["height"]) == (800, 2000)
    line = _mosaic(client, {}, 450.0, offsets=(0.0, 0.0), size=(1, 240))
    assert line.status_code == 422 and "pass a full grid" in line.json()["detail"]


def test_a_plane_that_no_camera_sees_needs_an_explicit_grid(client):
    behind = np.eye(4)
    behind[2, 3] = -STANDOFF_MM
    for grid in ({}, {k: v for k, v in GRID.items() if k != "height"}):
        response = _mosaic(client, grid, 450.0, pose=behind)
        assert response.status_code == 422 and "pass a full grid" in response.json()["detail"]
    assert ok(_mosaic(client, GRID, 450.0, pose=behind))["union_coverage_fraction"] == 0.0
