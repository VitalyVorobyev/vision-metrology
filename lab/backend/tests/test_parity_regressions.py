"""Regression tests for FastAPI / Tauri transport parity."""

from __future__ import annotations

import io
import math

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image as PILImage

from vm_lab.app import create_app
from vm_lab.store import store


def _rotated_bar_png(angle_rad: float, size: int = 128) -> bytes:
    """Bright bar rotated by `angle_rad` around image centre."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = xs - size / 2.0
    dy = ys - size / 2.0
    c, s = math.cos(-angle_rad), math.sin(-angle_rad)
    u = c * dx - s * dy
    v = s * dx + c * dy
    inside = (np.abs(u) <= 28.0) & (np.abs(v) <= 10.0)
    pixels = np.where(inside, 220, 20).astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(pixels, mode="L").save(buf, "PNG")
    return buf.getvalue()


def _disc_png(size: int = 128, r: float = 28.0) -> bytes:
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    cover = np.clip(r + 0.5 - np.hypot(xs - size / 2.0, ys - size / 2.0), 0.0, 1.0)
    pixels = (20.0 + 180.0 * cover).round().astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(pixels, mode="L").save(buf, "PNG")
    return buf.getvalue()


def _client(tmp_path, monkeypatch) -> TestClient:
    from vm_lab.config import Settings

    isolated = Settings(data_dir=tmp_path)
    monkeypatch.setattr("vm_lab.store.settings", isolated)
    monkeypatch.setattr("vm_lab.media.settings", isolated)
    store.images.clear()
    store.models.clear()
    store.calibrations.clear()
    return TestClient(create_app())


def test_find_angle_range_is_radians(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)

    ref = client.post("/api/images", files={"file": ("ref.png", _rotated_bar_png(0.0), "image/png")})
    assert ref.status_code == 200
    ref_id = ref.json()["id"]

    # Scene bar is rotated by +1.0 rad (~57.3 deg).
    scene = client.post("/api/images", files={"file": ("scene.png", _rotated_bar_png(1.0), "image/png")})
    assert scene.status_code == 200
    scene_id = scene.json()["id"]

    model = client.post(
        "/api/models",
        json={"image_id": ref_id, "roi": [20.0, 20.0, 88.0, 88.0], "min_contrast": 0.1},
    )
    assert model.status_code == 200
    model_id = model.json()["id"]

    # Wide search in radians finds the match (if treated as degrees, [0.5, 1.5] deg would miss 57.3 deg).
    hit = client.post(
        "/api/find",
        json={
            "image_id": scene_id,
            "model_id": model_id,
            "min_score": 0.6,
            "angle_range": [0.5, 1.5],
        },
    )
    assert hit.status_code == 200, hit.text
    assert len(hit.json()["matches"]) >= 1

    # Narrow radian window around 0 excludes +1.0 rad.
    miss = client.post(
        "/api/find",
        json={
            "image_id": scene_id,
            "model_id": model_id,
            "min_score": 0.6,
            "angle_range": [-0.2, 0.2],
        },
    )
    assert miss.status_code == 200, miss.text
    assert miss.json()["matches"] == []


def test_measure_fit_losses_and_inlier_tol(tmp_path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)

    img = client.post("/api/images", files={"file": ("disc.png", _disc_png(), "image/png")})
    assert img.status_code == 200
    image_id = img.json()["id"]

    model = client.post(
        "/api/models",
        json={"image_id": image_id, "roi": [24.0, 24.0, 80.0, 80.0], "min_contrast": 0.1},
    )
    assert model.status_code == 200
    model_id = model.json()["id"]

    for loss, tol in [("l2", 2.0), ("huber", 1.5), ("tukey", 2.5)]:
        resp = client.post(
            "/api/measure",
            json={
                "image_id": image_id,
                "model_id": model_id,
                "fixture": {"x": 64.0, "y": 64.0, "angle": 0.0, "scale": 1.0},
                "objects": [
                    {
                        "kind": "circle",
                        "cx": 64.0,
                        "cy": 64.0,
                        "r": 28.0,
                        "n_calipers": 12,
                        "caliper_half_len": 10.0,
                        "caliper_half_width": 4.0,
                        "fit": {"loss": loss, "inlier_tol": tol},
                    }
                ],
            },
        )
        assert resp.status_code == 200, f"{loss} failed: {resp.text}"
        (obj,) = resp.json()["objects"]
        assert obj["kind"] == "circle", f"{loss} unexpected result: {obj}"
        assert abs(obj["circle_r"] - 28.0) < 0.5
