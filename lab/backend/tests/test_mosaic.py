"""`POST /api/mosaic` — composite two calibrated cameras' rectified views of the
calibration's `z = 0` plane, nearest-camera-centre priority, no blending by default.

Uses a **synthetic** 2-camera `table_calibration.json`-shaped fixture built in this file
rather than the real dataset's `tests/fixtures/table_calibration.json` deliberately:
that fixture's `camera0` sits at the identity pose, which places it exactly *on* the
default `z = 0` plane -- degenerate for `plane_grid_map` (see `test_smoke.py`'s own note
on this, and `crates/vision-metrology/examples/birdseye_mosaic.rs`'s module docs for the
full story). This fixture instead gives both cameras a non-identity pose standing off from
a proper `z = 0` plane -- same camera parameters and geometry
`crates/vision-metrology/tests/mosaic.rs` uses, so the two are cross-checked against each
other.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image as PILImage

from vm_lab.app import create_app
from vm_lab.store import store

import vision_metrology as vm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inspection_fixtures as scenes  # noqa: E402

RAW_W, RAW_H = 320, 240
FX = FY = 450.0
CX, CY = 160.0, 120.0
STANDOFF_MM = 500.0
CAM_OFFSETS_MM = (-80.0, 80.0)
DISTORTION = [-0.06, 0.008, 0.0004, -0.0002, 0.0]  # OpenCV order: k1,k2,p1,p2,k3
DARK, BRIGHT = 40.0, 220.0
FIDUCIAL_RADIUS_MM = 12.0


def _camera_json(offset_mm: float) -> dict:
    # pose(p) = p - (offset, 0, -STANDOFF): reference point (offset, 0, 0) lands
    # on this camera's own axis at depth STANDOFF -- same convention
    # `tests/mosaic.rs`'s `camera_pose` uses.
    return {
        "intrinsic": {
            "matrix": [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]],
            "distortion": DISTORTION,
            "frame_cols": RAW_W,
            "frame_rows": RAW_H,
        },
        "extrinsic": {
            "sensor2camera": [
                [1.0, 0.0, 0.0, -offset_mm],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, STANDOFF_MM],
                [0.0, 0.0, 0.0, 1.0],
            ]
        },
    }


def _table_calibration_bytes() -> bytes:
    intrinsic = {}
    extrinsic = {}
    for i, offset in enumerate(CAM_OFFSETS_MM):
        entry = _camera_json(offset)
        intrinsic[f"camera{i}"] = entry["intrinsic"]
        extrinsic[f"camera{i}"] = entry["extrinsic"]
    return json.dumps({"intrinsic": intrinsic, "extrinsic": extrinsic}).encode()


def _pattern_mm(x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """A single antialiased dark disc at the plane origin -- smooth, so seam
    disparity stays small (unlike a hard-edged checkerboard)."""
    d = np.hypot(x_mm, y_mm) - FIDUCIAL_RADIUS_MM
    t = np.clip((-d + 1.0) / 2.0, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    return BRIGHT + (DARK - BRIGHT) * t


def _render_raw_png(camera: vm.CameraModel, pose: np.ndarray) -> bytes:
    ys, xs = np.mgrid[0:RAW_H, 0:RAW_W].astype(np.float32)
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    mm = vm.pixel_to_plane(camera, pose, vm.Plane3.xy(), pixels)
    value = _pattern_mm(mm[:, 0], mm[:, 1])
    valid = np.isfinite(mm).all(axis=1)
    value = np.where(valid, value, BRIGHT)
    pixels_u8 = value.reshape(RAW_H, RAW_W).round().clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(pixels_u8, mode="L").save(buf, "PNG")
    return buf.getvalue()


def _isolate_store(tmp_path, monkeypatch) -> None:
    from vm_lab.config import Settings

    isolated = Settings(data_dir=tmp_path)
    monkeypatch.setattr("vm_lab.store.settings", isolated)
    monkeypatch.setattr("vm_lab.media.settings", isolated)
    store.images.clear()
    store.models.clear()
    store.calibrations.clear()


def _upload_calibration_and_images(client: TestClient) -> tuple[str, list[str]]:
    cal_bytes = _table_calibration_bytes()
    resp = client.post(
        "/api/calibration", files={"file": ("calibration.json", cal_bytes, "application/json")}
    )
    assert resp.status_code == 200, resp.text
    calibration_id = resp.json()["id"]
    assert resp.json()["n_cameras"] == 2

    cams = vm.load_table_calibration(cal_bytes)
    image_ids: list[str] = []
    for camera, pose in cams:
        png = _render_raw_png(camera, pose)
        resp = client.post("/api/images", files={"file": ("frame.png", png, "image/png")})
        assert resp.status_code == 200, resp.text
        image_ids.append(resp.json()["id"])
    return calibration_id, image_ids


def test_mosaic_composites_two_cameras_with_overlap(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    calibration_id, image_ids = _upload_calibration_and_images(client)

    resp = client.post(
        "/api/mosaic",
        json={
            "calibration_id": calibration_id,
            "cameras": [
                {"camera_index": 0, "image_id": image_ids[0]},
                {"camera_index": 1, "image_id": image_ids[1]},
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["width"] > 0 and body["height"] > 0
    assert body["mm_per_px"] > 0
    assert len(body["cameras"]) == 2
    for cam in body["cameras"]:
        assert cam["coverage_fraction"] > 0.0
    assert body["union_coverage_fraction"] > 0.0
    assert body["overlap_fraction"] > 0.0  # the plan's "produces nonzero overlap" bar
    assert body["seam_disparity_p50"] is not None
    assert body["seam_disparity_p95"] is not None
    assert body["seam_disparity_p50"] >= 0.0

    img_resp = client.get(body["image_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    mosaic_img = PILImage.open(io.BytesIO(img_resp.content))
    assert mosaic_img.size == (body["width"], body["height"])
    etag = img_resp.headers["etag"]
    cached = client.get(body["image_url"], headers={"If-None-Match": etag})
    assert cached.status_code == 304

    feather_resp = client.get(body["image_url"], params={"feather": "true"})
    assert feather_resp.status_code == 200
    feather_img = PILImage.open(io.BytesIO(feather_resp.content))
    assert feather_img.size == (body["width"], body["height"])
    # Feather is a genuinely different rendering from the priority composite
    # (display-only blend vs. no-blend priority) -- not required to differ
    # everywhere, but over a real overlap region it should differ somewhere.
    assert list(feather_resp.content) != list(img_resp.content)

    sid_resp = client.get(body["source_id_url"])
    assert sid_resp.status_code == 200
    assert sid_resp.headers["content-type"] == "image/png"
    sid_img = PILImage.open(io.BytesIO(sid_resp.content))
    assert sid_img.size == (body["width"], body["height"])
    assert sid_img.mode == "RGB"


def test_mosaic_explicit_grid_overrides_auto_fit(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    calibration_id, image_ids = _upload_calibration_and_images(client)

    resp = client.post(
        "/api/mosaic",
        json={
            "calibration_id": calibration_id,
            "cameras": [
                {"camera_index": 0, "image_id": image_ids[0]},
                {"camera_index": 1, "image_id": image_ids[1]},
            ],
            "grid": {"origin_mm": [-20.0, -20.0], "mm_per_px": 0.5, "width": 80, "height": 80},
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["width"], body["height"]) == (80, 80)
    assert body["mm_per_px"] == 0.5
    assert body["origin_mm"] == [-20.0, -20.0]


_GRID = {"origin_mm": [-60.0, -40.0], "mm_per_px": 1.0, "width": 120, "height": 80}


def _mosaic_of(client: TestClient, edit, grid: dict, size: tuple[int, int] = (RAW_W, RAW_H)):
    """A mosaic of two flat images under the synthetic rig, each camera changed by `edit`."""
    doc = json.loads(_table_calibration_bytes())
    for name in ("camera0", "camera1"):
        edit(doc["intrinsic"][name], doc["extrinsic"][name])
    files = {"file": ("calibration.json", json.dumps(doc).encode(), "application/json")}
    calibration = client.post("/api/calibration", files=files).json()["id"]
    buf = io.BytesIO()
    PILImage.fromarray(np.full(size[::-1], 160, np.uint8)).save(buf, "PNG")
    image = client.post("/api/images", files={"file": ("raw.png", buf.getvalue(), "image/png")}).json()["id"]
    cameras = [{"camera_index": i, "image_id": image} for i in (0, 1)]
    return client.post("/api/mosaic", json={"calibration_id": calibration, "cameras": cameras, "grid": grid})


def _strong_barrel(intrinsic: dict, _extrinsic: dict) -> None:
    """The lens model ends 98 px from the centre, inside every border of the image."""
    intrinsic["matrix"] = [[150.0, 0.0, CX], [0.0, 150.0, CY], [0.0, 0.0, 1.0]]
    intrinsic["distortion"] = [-0.35, 0.0, 0.0, 0.0, 0.0]


def _facing_away(_intrinsic: dict, extrinsic: dict) -> None:
    extrinsic["sensor2camera"][2][3] = -STANDOFF_MM


def test_mosaic_of_a_lens_that_sees_no_image_border(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    explicit = _mosaic_of(client, _strong_barrel, _GRID)
    assert explicit.status_code == 200, explicit.text
    assert explicit.json()["union_coverage_fraction"] == 1.0
    assert explicit.json()["origin_mm"] == _GRID["origin_mm"]

    fitted = _mosaic_of(client, _strong_barrel, {})
    assert fitted.status_code == 200, fitted.text
    # Each view is a disc of 488 mm radius, and the discs are 160 mm apart.
    span = fitted.json()["width"] * fitted.json()["mm_per_px"]
    assert abs(span - 1.04 * (2 * 487.95 + 160.0)) < 1.0
    assert fitted.json()["union_coverage_fraction"] > 0.6


@pytest.mark.parametrize("k1", [-0.15, -0.2, -0.25])
def test_the_fitted_grid_holds_all_that_a_wide_lens_sees(tmp_path, monkeypatch, k1) -> None:
    """The lens model covers most of the image border, a few samples of it, or none."""
    _isolate_store(tmp_path, monkeypatch)

    def edit(intrinsic: dict, extrinsic: dict) -> None:
        intrinsic["matrix"] = [[600.0, 0.0, 640.0], [0.0, 600.0, 512.0], [0.0, 0.0, 1.0]]
        intrinsic["distortion"] = [k1, 0.0, 0.0, 0.0, 0.0]
        extrinsic["sensor2camera"][0][3] = 0.0

    fitted = _mosaic_of(TestClient(create_app()), edit, {}, (1280, 1024)).json()
    camera = vm.CameraModel(
        vm.PinholeIntrinsics(600.0, 600.0, 640.0, 512.0), vm.BrownConrady5(k1=k1)
    )
    pose = np.eye(4)
    pose[2, 3] = STANDOFF_MM
    us, vs = np.meshgrid(np.arange(0, 1280, 4), np.arange(0, 1024, 4))
    pixels = np.stack([us.ravel(), vs.ravel()], axis=1).astype(np.float32)
    mm = vm.pixel_to_plane(camera, pose, vm.Plane3.xy(), pixels)
    mm = mm[np.isfinite(mm).all(axis=1)]
    lo = np.array(fitted["origin_mm"])
    hi = lo + fitted["mm_per_px"] * np.array([fitted["width"], fitted["height"]])
    assert ((mm >= lo) & (mm <= hi)).all(axis=1).mean() == 1.0
    # And little more: the margin is 2% on each side.
    assert (hi - lo < 1.06 * np.ptp(mm, axis=0)).all()


def test_a_view_across_the_horizon_is_fitted_by_its_border(tmp_path, monkeypatch) -> None:
    """The plane ends at the horizon, not at the lens: a sample inside the image can lie
    arbitrarily far away and must not stretch the grid."""
    _isolate_store(tmp_path, monkeypatch)
    tilt, roll = np.radians([80.0, 85.0])
    ct, st, cr, sr = np.cos(tilt), np.sin(tilt), np.cos(roll), np.sin(roll)
    turn = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])

    def edit(intrinsic: dict, extrinsic: dict) -> None:
        intrinsic["matrix"] = [[150.0, 0.0, CX], [0.0, 150.0, CY], [0.0, 0.0, 1.0]]
        intrinsic["distortion"] = [0.0] * 5
        pose = np.eye(4)
        pose[:3, :3], pose[2, 3] = turn, STANDOFF_MM
        extrinsic["sensor2camera"] = pose.tolist()

    fitted = _mosaic_of(TestClient(create_app()), edit, {}).json()
    at = np.linspace(0, 1, 40)
    s = np.concatenate([np.stack(e, axis=1) for e in ((at, 0 * at), (at, 0 * at + 1), (0 * at, at), (0 * at + 1, at))])
    rays = np.c_[(s * [RAW_W - 1, RAW_H - 1] - [CX, CY]) / 150.0, np.ones(len(s))] @ turn
    centre = -turn.T @ [0.0, 0.0, STANDOFF_MM]
    t = -centre[2] / rays[:, 2]
    seen = centre[:2] + t[t > 0, None] * rays[t > 0, :2]
    assert 0 < (t > 0).sum() < len(t)
    assert abs(fitted["width"] * fitted["mm_per_px"] / (1.04 * np.ptp(seen[:, 0])) - 1) < 0.01


def test_mosaic_that_no_camera_sees_needs_an_explicit_grid(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    for grid in ({}, {k: v for k, v in _GRID.items() if k != "height"}):
        response = _mosaic_of(client, _facing_away, grid)
        assert response.status_code == 422
        assert "pass a full grid" in response.json()["detail"]
    explicit = _mosaic_of(client, _facing_away, _GRID)
    assert explicit.status_code == 200, explicit.text
    assert explicit.json()["union_coverage_fraction"] == 0.0


def test_mosaic_rejects_unknown_calibration(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    resp = client.post(
        "/api/mosaic",
        json={
            "calibration_id": "cal-999",
            "cameras": [
                {"camera_index": 0, "image_id": "img-1"},
                {"camera_index": 1, "image_id": "img-2"},
            ],
        },
    )
    assert resp.status_code == 404


def test_mosaic_rejects_out_of_range_camera_index(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    calibration_id, image_ids = _upload_calibration_and_images(client)

    resp = client.post(
        "/api/mosaic",
        json={
            "calibration_id": calibration_id,
            "cameras": [
                {"camera_index": 0, "image_id": image_ids[0]},
                {"camera_index": 7, "image_id": image_ids[1]},
            ],
        },
    )
    assert resp.status_code == 400


def test_mosaic_requires_at_least_two_cameras(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    calibration_id, image_ids = _upload_calibration_and_images(client)

    resp = client.post(
        "/api/mosaic",
        json={
            "calibration_id": calibration_id,
            "cameras": [{"camera_index": 0, "image_id": image_ids[0]}],
        },
    )
    assert resp.status_code == 422


def test_mosaic_unknown_id_is_404(tmp_path, monkeypatch) -> None:
    _isolate_store(tmp_path, monkeypatch)
    client = TestClient(create_app())
    assert client.get("/api/mosaic/mosaic-does-not-exist/image").status_code == 404
    assert client.get("/api/mosaic/mosaic-does-not-exist/source_id").status_code == 404


def _mosaic_of_a_tilted_plane(tmp_path, monkeypatch, plane, grid):
    _isolate_store(tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        calibration, images, _ = scenes.upload_mosaic(client)
        body = {
            "calibration_id": calibration,
            "cameras": [{"camera_index": i, "image_id": image} for i, image in enumerate(images)],
            "grid": grid,
        }
        if plane is not None:
            body["plane"] = plane
        response = client.post("/api/mosaic", json=body)
        if response.status_code != 200:
            return response, None
        picture = client.get(response.json()["image_url"]).content
        return response, np.asarray(PILImage.open(io.BytesIO(picture)), dtype=np.float64)


@pytest.mark.parametrize("scale", [1.0, 4.0, 0.01])
def test_a_mosaic_is_made_on_the_plane_of_the_request(tmp_path, monkeypatch, scale):
    """Its grid is in the plane's own coordinates, those of `pixel_to_plane` and of Measure."""
    plane = {name: scale * value for name, value in scenes.mosaic_plane().items()}
    response, picture = _mosaic_of_a_tilted_plane(tmp_path, monkeypatch, plane, scenes.MOSAIC_GRID)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["union_coverage_fraction"] == 1.0
    (overlap,) = body["overlaps"]
    assert (overlap["camera_a"], overlap["camera_b"]) == (0, 1)
    assert overlap["pixels"] > 1000 and overlap["zncc"] > 0.999

    grid = scenes.MOSAIC_GRID
    x = grid["origin_mm"][0] + grid["mm_per_px"] * np.arange(grid["width"])
    y = grid["origin_mm"][1] + grid["mm_per_px"] * np.arange(grid["height"])
    printed = scenes.mosaic_pattern(*np.meshgrid(x, y))
    assert np.abs(picture - printed).max() < 3.0


def test_a_mosaic_is_fitted_to_the_plane_of_the_request(tmp_path, monkeypatch):
    response, _ = _mosaic_of_a_tilted_plane(tmp_path, monkeypatch, scenes.mosaic_plane(), {})
    assert response.status_code == 200, response.text
    assert response.json()["union_coverage_fraction"] > 0.7


def test_the_overlap_correlates_less_on_a_wrong_plane(tmp_path, monkeypatch):
    plane = scenes.mosaic_plane()
    plane["d"] += 40.0
    response, _ = _mosaic_of_a_tilted_plane(tmp_path, monkeypatch, plane, scenes.MOSAIC_GRID)
    assert response.status_code == 200, response.text
    assert response.json()["overlaps"][0]["zncc"] < 0.95


def test_a_mosaic_plane_without_a_direction_is_refused(tmp_path, monkeypatch):
    plane = {"nx": 0.0, "ny": 0.0, "nz": 0.0, "d": 1.0}
    response, _ = _mosaic_of_a_tilted_plane(tmp_path, monkeypatch, plane, {})
    assert response.status_code == 400, response.text
    assert "non-zero normal" in response.json()["detail"]
