"""End-to-end backend tests for BeadTracker, scale-invariant Find, and TranslationEstimator."""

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


def test_bead_scale_and_masked_registration_end_to_end(tmp_path, monkeypatch) -> None:
    client = _isolated_client(tmp_path, monkeypatch)
    samples = client.post("/api/samples").json()
    by_name = {s["filename"]: s["id"] for s in samples}

    # 1. BeadTracker on sample_bead_ribbon.png with straight horizontal prior across the center
    bead = client.post(
        "/api/features/bead",
        json={
            "image_id": by_name["sample_bead_ribbon.png"],
            "prior": [[16.0, 96.0], [240.0, 96.0]],
            "polarity": "light",
            "min_width": 6.0,
            "max_width": 36.0,
            "spacing": 4.0,
            "max_offset": 28.0,
            "coupled": True,
        },
    )
    assert bead.status_code == 200, bead.text
    b = bead.json()
    assert b["station_count"] >= 50
    assert b["n_used"] >= 35
    assert b["support"] > 0.7
    assert b["path_evidence"] > 0.4
    assert b["width_mean"] is not None
    assert abs(b["width_mean"] - 18.0) < 2.0
    assert len(b["overlay"]) > 50

    # 2. Teach flange_ref and find scaled flange via moments and logpolar
    model = client.post(
        "/api/models",
        json={"image_id": by_name["sample_flange_ref.png"], "roi": [40.0, 40.0, 176.0, 176.0]},
    )
    assert model.status_code == 200, model.text
    model_id = model.json()["id"]

    scaled_id = by_name["sample_flange_scaled.png"]
    moments_res = client.post(
        "/api/find/scale",
        json={
            "image_id": scaled_id,
            "model_id": model_id,
            "method": "moments",
            "polarity": "bright_on_dark",
            "roi": [24.0, 16.0, 208.0, 216.0],
            "verify": True,
            "min_score": 0.5,
        },
    )
    assert moments_res.status_code == 200, moments_res.text
    mr = moments_res.json()
    assert abs(mr["scale"] - 1.25) < 0.15
    assert len(mr["matches"]) >= 1
    assert abs(mr["matches"][0]["scale"] - 1.25) < 0.12

    logpolar_res = client.post(
        "/api/find/scale",
        json={
            "image_id": scaled_id,
            "model_id": model_id,
            "method": "logpolar",
            "center": [132.0, 124.0],
            "angle_margin_deg": 45.0,
            "verify": True,
            "min_score": 0.5,
        },
    )
    assert logpolar_res.status_code == 200, logpolar_res.text
    lr = logpolar_res.json()
    assert abs(lr["scale"] - 1.25) < 0.18
    assert len(lr["matches"]) >= 1

    # 3. Masked TranslationEstimator on sample_motion_a / sample_motion_b
    reg = client.post(
        "/api/displacement/masked",
        json={
            "image_ids": [by_name["sample_motion_a.png"], by_name["sample_motion_b.png"]],
            "search_radius": 16,
            "min_support": 200,
            "exclude_roi": [10.0, 10.0, 24.0, 24.0],
            "region_check": True,
        },
    )
    assert reg.status_code == 200, reg.text
    rj = reg.json()
    assert len(rj["pairs"]) == 1
    pair = rj["pairs"][0]
    assert pair["status"] == "accepted"
    assert abs(pair["dx"] - 4.5) < 0.35
    assert abs(pair["dy"] - (-2.75)) < 0.35
    assert abs(rj["cumulative_x"][-1] - pair["dx"]) < 1e-6
