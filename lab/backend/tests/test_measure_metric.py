"""Millimetre results of `/api/measure` under a tilted camera, against known geometry."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vision_metrology as vm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402
from vm_lab.routers.measure import _fit_on_plane  # noqa: E402

TRUE_X, TRUE_Y = gen.TILTED_CIRCLE_CENTER_MM
TRUE_R = gen.TILTED_CIRCLE_RADIUS_MM


def _two_point_radius(obj: dict) -> float:
    """The radius a projection of the pixel fit's two diametral points reports."""
    doc = gen._tilted_calibration_json()
    camera, pose = vm.load_rig_extrinsics(doc)[0]
    pixels = np.array(
        [[obj["circle_cx"] + s * obj["circle_r"], obj["circle_cy"]] for s in (1.0, -1.0)],
        dtype=np.float32,
    )
    a, b = vm.pixel_to_plane(camera, pose, vm.Plane3.xy(), pixels)
    return float(np.linalg.norm(a - b)) / 2.0


@pytest.mark.parametrize("loss", ["l2", "huber", "tukey"])
def test_a_plane_through_the_camera_centre_gives_no_millimetre_result(loss):
    """Camera 0 of the table rig sits on the default plane, so every pixel meets it at the
    camera centre. The measurement still comes back, in pixels only."""
    client, tmp = gen.isolated_client()
    fixtures = Path(gen._FIXTURES_DIR)
    with tmp:
        image = client.post(
            "/api/images", files={"file": ("disc.png", (fixtures / "disc.png").read_bytes(), "image/png")}
        ).json()
        cal = client.post(
            "/api/calibration",
            files={"file": ("calibration.json", (fixtures / "calibration.json").read_bytes(), "application/json")},
        ).json()
        model = client.post("/api/models", json={"image_id": image["id"], "roi": list(gen.ROI), "min_contrast": 0.15}).json()
        settings = {"n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0, "fit": {"loss": loss}}
        response = client.post(
            "/api/measure",
            json={
                "image_id": image["id"],
                "model_id": model["id"],
                "min_score": 0.5,
                "calibration_id": cal["id"],
                "camera_index": 0,
                "objects": [
                    {"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0, **settings},
                    {"kind": "line", "ax": 40.0, "ay": 52.0, "bx": 40.0, "by": 76.0, **settings},
                ],
            },
        )

    assert response.status_code == 200, response.text
    circle, line = response.json()["objects"]
    assert circle["circle_r"] == pytest.approx(24.0, abs=0.1)
    for obj in (circle, line):
        for field in ("circle_cx_mm", "circle_cy_mm", "circle_r_mm", "rms_mm", "n_used_mm"):
            assert obj[field] is None, (field, obj[field])


def test_tilted_circle_is_measured_in_millimetres_on_the_plane():
    client, tmp = gen.isolated_client()
    with tmp:
        run = gen.Run(client)

    obj = run.fixtures["measure_tilted"]["response"]["objects"][0]
    assert obj["n_used"] == obj["n_used_mm"] == 24, obj

    old_error = abs(_two_point_radius(obj) - TRUE_R)
    radius_error = abs(obj["circle_r_mm"] - TRUE_R)
    center_error = math.hypot(obj["circle_cx_mm"] - TRUE_X, obj["circle_cy_mm"] - TRUE_Y)
    print(f"two-point radius error {old_error:.3f} mm; reported radius error {radius_error:.3f} mm, "
          f"centre error {center_error:.3f} mm")
    assert old_error > 2.0, "the scene must be tilted enough to tell the two methods apart"
    assert radius_error < 0.05, f"radius {obj['circle_r_mm']} mm, {radius_error:.3f} mm off"
    assert center_error < 0.05, f"centre {center_error:.3f} mm off"


def _head_on(mm_per_px: float):
    """A camera looking straight at the plane, so millimetres are pixels times a constant."""
    camera = vm.CameraModel(vm.PinholeIntrinsics(800.0, 800.0, 200.0, 160.0))
    pose = np.eye(4)
    pose[2, 3] = 800.0 * mm_per_px
    return camera, pose, vm.Plane3.xy()


def _raw_circle(points: np.ndarray, inliers: list[int], fit: vm.Circle) -> SimpleNamespace:
    hits = [SimpleNamespace(x=float(x), y=float(y)) for x, y in points]
    return SimpleNamespace(kind="circle", circle=fit, hits=hits, inliers=inliers)


def _bumpy_circle() -> np.ndarray:
    """40 px of radius at (230, 180), every fifth point 3 px out and every seventh 1.5 px in."""
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    radius = np.full(36, 40.0)
    radius[::5] += 3.0
    radius[3::7] -= 1.5
    return np.stack([230.0 + radius * np.cos(angles), 180.0 + radius * np.sin(angles)], 1).astype(np.float32)


@pytest.mark.parametrize("mm_per_px", [5.0, 0.0002])
@pytest.mark.parametrize("loss", ["none", "huber", "tukey"])
def test_the_lengths_of_the_fit_settings_are_converted_to_the_plane(loss, mm_per_px):
    """Head on, the fit on the plane is the pixel fit times the scale, so the robust loss
    must down-weight the same points and the refinement stop at the same place, whatever
    the millimetres per pixel. Errors are compared in pixels."""
    points = _bumpy_circle()
    config = vm.FitConfig(loss=loss, loss_scale=2.0 if loss == "huber" else 4.0)
    pixel = vm.fit_circle(points, config=config)
    on_plane = _fit_on_plane(_head_on(mm_per_px), _raw_circle(points, list(range(36)), pixel), config)

    assert on_plane.cx / mm_per_px == pytest.approx(pixel.cx - 200.0, abs=0.002)
    assert on_plane.cy / mm_per_px == pytest.approx(pixel.cy - 160.0, abs=0.002)
    assert on_plane.r / mm_per_px == pytest.approx(pixel.r, abs=0.002)
    assert on_plane.rms / mm_per_px == pytest.approx(pixel.rms, abs=0.002)


def test_only_the_edges_the_pixel_fit_used_are_fitted_on_the_plane():
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    points = np.stack([230.0 + 40.0 * np.cos(angles), 180.0 + 40.0 * np.sin(angles)], 1).astype(np.float32)
    points[4] += (25.0, 0.0)
    used = [i for i in range(12) if i != 4]
    pixel = vm.fit_circle(points[used])

    on_plane = _fit_on_plane(_head_on(0.5), _raw_circle(points, used, pixel), vm.FitConfig())

    assert on_plane.r == pytest.approx(20.0, abs=1e-3)
    assert on_plane.rms < 1e-3
