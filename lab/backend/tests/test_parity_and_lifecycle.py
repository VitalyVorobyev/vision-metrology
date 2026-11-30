"""Lifecycle, image formats, samples, curated teach, geometry, crop, and batch find tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image as PILImage

from vm_lab.app import create_app
from vm_lab.config import Settings
from vm_lab.store import store

_CAL_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "crates"
    / "vision-metrology"
    / "tests"
    / "fixtures"
    / "table_calibration.json"
)


def _isolated_client(tmp_path: Path, monkeypatch) -> TestClient:
    isolated = Settings(data_dir=tmp_path)
    monkeypatch.setattr("vm_lab.store.settings", isolated)
    monkeypatch.setattr("vm_lab.media.settings", isolated)
    store.images.clear()
    store.models.clear()
    store.calibrations.clear()
    store._model_objs.clear()
    store._calibration_objs.clear()
    return TestClient(create_app())


def _sample_disc_bytes(fmt: str) -> bytes:
    ys, xs = np.mgrid[0:64, 0:64].astype(np.float32)
    cover = np.clip(18.5 - np.hypot(xs - 32.0, ys - 32.0), 0.0, 1.0)
    pixels = (20.0 + 180.0 * cover).round().astype(np.uint8)
    buf = io.BytesIO()
    PILImage.fromarray(pixels, mode="L").save(buf, fmt)
    return buf.getvalue()


def test_image_formats_and_delete_lifecycle(tmp_path, monkeypatch) -> None:
    client = _isolated_client(tmp_path, monkeypatch)

    for ext, fmt in [
        ("png", "PNG"),
        ("jpg", "JPEG"),
        ("bmp", "BMP"),
        ("webp", "WEBP"),
        ("tif", "TIFF"),
        ("pgm", "PPM"),
    ]:
        payload = _sample_disc_bytes(fmt)
        resp = client.post("/api/images", files={"file": (f"disc.{ext}", payload, "application/octet-stream")})
        assert resp.status_code == 200, (ext, resp.text)
        body = resp.json()
        assert body["width"] == 64 and body["height"] == 64

        del_resp = client.delete(f"/api/images/{body['id']}")
        assert del_resp.status_code == 200
        assert client.delete(f"/api/images/{body['id']}").status_code == 404

    bad = client.post("/api/images", files={"file": ("not_an_image.txt", b"hello world", "text/plain")})
    assert bad.status_code == 415


def test_samples_preview_curated_teach_geometry_crop_batch_and_deletes(tmp_path, monkeypatch) -> None:
    client = _isolated_client(tmp_path, monkeypatch)

    # Samples are deterministic and idempotent.
    s1 = client.post("/api/samples")
    assert s1.status_code == 200, s1.text
    samples = s1.json()
    assert len(samples) == 8
    names = [s["filename"] for s in samples]
    assert "sample_flange_ref.png" in names and "sample_flange_scene.png" in names
    assert "sample_bead_ribbon.png" in names and "sample_flange_scaled.png" in names

    s2 = client.post("/api/samples")
    assert s2.status_code == 200
    assert [s["id"] for s in s2.json()] == [s["id"] for s in samples]

    ref = next(s for s in samples if s["filename"] == "sample_flange_ref.png")
    scene = next(s for s in samples if s["filename"] == "sample_flange_scene.png")
    roi = [40.0, 40.0, 176.0, 176.0]

    # Teach preview offers curated contours in image coordinates.
    preview = client.post(
        "/api/models/preview",
        json={"image_id": ref["id"], "roi": roi, "min_contrast": 0.12},
    )
    assert preview.status_code == 200, preview.text
    contours = preview.json()["contours"]
    assert len(contours) >= 2
    keep = [c["id"] for c in sorted(contours, key=lambda c: c["length"], reverse=True)[:3]]

    teach = client.post(
        "/api/models",
        json={
            "image_id": ref["id"],
            "roi": roi,
            "min_contrast": 0.12,
            "keep_contours": keep,
            "origin": [128.0, 128.0],
            "reference_angle": 0.25,
        },
    )
    assert teach.status_code == 200, teach.text
    model = teach.json()
    assert abs(model["reference_angle"] - 0.25) < 1e-6

    geom_ref = client.get(f"/api/models/{model['id']}/geometry", params={"level": 0, "frame": "reference"})
    geom_mod = client.get(f"/api/models/{model['id']}/geometry", params={"level": 0, "frame": "model"})
    assert geom_ref.status_code == 200 and geom_mod.status_code == 200
    assert geom_ref.json()["points"] != geom_mod.json()["points"]

    crop = client.post(
        f"/api/models/{model['id']}/crop",
        json={"rect": roi, "px_per_unit": 0.5},
    )
    assert crop.status_code == 200
    assert crop.headers["content-type"] == "image/png"
    crop_img = PILImage.open(io.BytesIO(crop.content))
    assert crop_img.size == (88, 88)

    # Batch find across ref, scene, and one nonexistent id (error isolated per item).
    batch = client.post(
        "/api/find/batch",
        json={
            "model_id": model["id"],
            "image_ids": [ref["id"], scene["id"], "img-9999"],
            "min_score": 0.45,
            "max_matches": 1,
            "tuning": {"greediness": 0.85},
        },
    )
    assert batch.status_code == 200, batch.text
    items = batch.json()["items"]
    assert len(items) == 3
    assert len(items[0]["matches"]) == 1 and items[0]["error"] is None
    assert items[2]["matches"] == [] and items[2]["error"] is not None

    # Calibration delete and model delete.
    cal_resp = client.post(
        "/api/calibration",
        files={"file": ("calibration.json", _CAL_FIXTURE.read_bytes(), "application/json")},
    )
    assert cal_resp.status_code == 200
    cal_id = cal_resp.json()["id"]
    assert client.delete(f"/api/calibration/{cal_id}").status_code == 200
    assert client.delete(f"/api/calibration/{cal_id}").status_code == 404

    assert client.delete(f"/api/models/{model['id']}").status_code == 200
    assert client.delete(f"/api/models/{model['id']}").status_code == 404
