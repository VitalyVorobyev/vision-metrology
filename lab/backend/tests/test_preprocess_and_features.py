"""Tests for preprocess and features FastAPI routes on deterministic sample images."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from vm_lab.app import create_app
from vm_lab.config import Settings
from vm_lab.store import store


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


def test_preprocess_ops_and_save_to_library(tmp_path, monkeypatch) -> None:
    client = _isolated_client(tmp_path, monkeypatch)
    samples = client.post("/api/samples").json()
    shapes_id = next(s["id"] for s in samples if s["filename"] == "sample_shapes.png")

    for payload in [
        {"image_id": shapes_id, "op": "box_mean", "radius": 2},
        {"image_id": shapes_id, "op": "binomial", "order": 4},
        {"image_id": shapes_id, "op": "gaussian", "sigma": 1.2, "border": "reflect101"},
        {"image_id": shapes_id, "op": "median", "radius": 1},
        {"image_id": shapes_id, "op": "top_hat", "radius": 3},
        {
            "image_id": shapes_id,
            "op": "erode_binary",
            "radius": 1,
            "structuring_element": "disk",
        },
        {"image_id": shapes_id, "op": "chamfer_distance"},
    ]:
        r = client.post("/api/preprocess", json=payload)
        assert r.status_code == 200, (payload["op"], r.text)
        body = r.json()
        assert body["width"] == 256
        assert body["height"] == 256
        assert body["elapsed_ms"] >= 0.0
        img_resp = client.get(body["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/png"
        assert len(img_resp.content) > 100

    # Save last result into the Library.
    saved = client.post(f"/api/preprocess/{body['result_id']}/save", json={})
    assert saved.status_code == 200, saved.text
    assert saved.json()["filename"].endswith(".png")
    listed = client.get("/api/images").json()
    assert len(listed) == len(samples) + 1


def test_preprocess_rejects_odd_binomial_order(tmp_path, monkeypatch) -> None:
    client = _isolated_client(tmp_path, monkeypatch)
    samples = client.post("/api/samples").json()
    shapes_id = samples[0]["id"]
    r = client.post("/api/preprocess", json={"image_id": shapes_id, "op": "binomial", "order": 3})
    assert r.status_code == 400


def test_features_edges_lsd_segment_and_laser(tmp_path, monkeypatch) -> None:
    client = _isolated_client(tmp_path, monkeypatch)
    samples = client.post("/api/samples").json()
    by_name = {s["filename"]: s["id"] for s in samples}
    shapes_id = by_name["sample_shapes.png"]
    laser_id = by_name["sample_laser_stripe.png"]

    # Edges & contours + primitives
    edges = client.post(
        "/api/features/edges",
        json={"image_id": shapes_id, "build_contours": True, "segment_primitives": True},
    )
    assert edges.status_code == 200, edges.text
    eb = edges.json()
    assert eb["edgel_count"] > 100
    assert eb["contour_count"] >= 4
    assert eb["line_count"] + eb["arc_count"] >= 4
    assert len(eb["overlay"]) > 0

    refused = client.post(
        "/api/features/edges", json={"image_id": shapes_id, "low_thresh": -1.0}
    )
    assert refused.status_code == 422, refused.text

    # LSD lines
    lsd = client.post(
        "/api/features/lsd",
        json={"image_id": shapes_id, "downscale_levels": 0, "density_th": 0.5, "min_length": 15.0},
    )
    assert lsd.status_code == 200, lsd.text
    lb = lsd.json()
    assert lb["segment_count"] >= 4
    assert len(lb["overlay"]) == lb["segment_count"]

    # Blobs & segmentation (Otsu + region_grow)
    seg = client.post(
        "/api/features/segment",
        json={"image_id": shapes_id, "mode": "otsu", "min_area": 50},
    )
    assert seg.status_code == 200, seg.text
    sb = seg.json()
    assert sb["blob_count"] >= 4
    assert sb["threshold_used"] is not None
    mask_resp = client.get(sb["mask_url"])
    assert mask_resp.status_code == 200
    assert mask_resp.headers["content-type"] == "image/png"

    rg = client.post(
        "/api/features/segment",
        json={"image_id": shapes_id, "mode": "region_grow", "min_area": 50},
    )
    assert rg.status_code == 200, rg.text
    assert rg.json()["blob_count"] >= 4

    # Laser extraction on synthetic sinusoidal stripe (scan cols)
    laser = client.post(
        "/api/features/laser",
        json={"image_id": laser_id, "axis": "cols", "sigma": 1.5, "min_score": 5.0},
    )
    assert laser.status_code == 200, laser.text
    las = laser.json()
    assert las["sample_count"] > 150
    assert las["coverage"] > 0.6
    assert las["mean_width"] is not None
    assert len(las["overlay"]) > 50
