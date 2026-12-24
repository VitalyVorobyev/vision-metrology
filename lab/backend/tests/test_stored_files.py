"""A restart and an upload never overwrite a stored file, and a calibration that cannot be
used stays listed. The desktop side is `lab/frontend/src-tauri/tests/stored_files.rs`."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from helpers import CIRCLE, FIXTURES, calibrate, gen, ok, teach, upload

import vm_lab.store as store_mod
from vm_lab.app import create_app


def _restart() -> TestClient:
    store_mod.store.__init__()
    return TestClient(create_app())  # entering it runs the startup reload


def _damage(path, how: str) -> None:
    if how == "truncated":
        path.write_bytes(path.read_bytes()[:17])
    elif how == "unreadable":
        path.chmod(0o000)
    else:
        path.unlink()


# kind -> (id prefix, suffixes of the data and of its sidecar)
KINDS = {"images": ("img", ".png", ".json"), "models": ("model", ".bin", ".json"),
         "calibrations": ("cal", ".json", ".meta.json")}


@pytest.mark.parametrize("damage", ["truncated", "unreadable", "missing"])
@pytest.mark.parametrize("which", [1, 2], ids=["data", "sidecar"])
@pytest.mark.parametrize("kind", list(KINDS))
def test_a_restart_and_an_upload_overwrite_no_stored_file(client, kind, which, damage):
    image = upload(client)

    def store_one(client, second: bool) -> str:
        if kind == "images":
            return upload(client, "frame_a.png") if second else image
        if kind == "models":
            return teach(client, image, min_contrast=0.2 if second else 0.15)
        return calibrate(client, gen._tilted_calibration_json() if second else None)

    first = store_one(client, False)
    directory = store_mod.settings.data_dir / kind
    target = directory / f"{first}{KINDS[kind][which]}"
    if damage != "unreadable":
        _damage(target, damage)
    kept = {p: p.read_bytes() for p in directory.iterdir()}
    if damage == "unreadable":
        _damage(target, damage)
    with _restart() as again:
        second = store_one(again, True)
    if damage == "unreadable":
        target.chmod(0o644)
    assert second != first and second.startswith(KINDS[kind][0])
    assert {p: p.read_bytes() for p in kept} == kept


def _measure(client, image: str, model: str, calibration: str, camera: int):
    return client.post("/api/measure", json={
        "image_id": image, "model_id": model, "min_score": 0.5, "calibration_id": calibration,
        "camera_index": camera, "objects": [CIRCLE],
        "plane": {"d": -100.0},  # camera 0 of the table rig sits on z = 0
    })


def test_a_rig_with_one_bad_camera_is_usable_through_the_others(client):
    table = json.loads((FIXTURES / "calibration.json").read_text())
    table["intrinsic"]["camera0"]["matrix"][0][0] = 0.0
    exported = FIXTURES.parents[2] / "crates/vision-metrology/tests/fixtures/rig_extrinsics.json"
    tilted = json.loads(exported.read_text())
    tilted["sensors"] = [{"tilt_x": 0.0, "tilt_y": 0.0}, {"tilt_x": 0.1, "tilt_y": 0.0}]
    image = upload(client)
    model = teach(client, image)
    rigs = [calibrate(client, json.dumps(rig).encode()) for rig in (table, tilted)]
    with _restart() as again:
        assert [(c["id"], c["n_cameras"]) for c in ok(again.get("/api/calibration"))] == [(r, 2) for r in rigs]
        for rig, good, bad, says in ((rigs[0], 1, 0, "calibration camera 0"),
                                     (rigs[1], 0, 1, "calibration camera 1: has a tilted")):
            (circle,) = ok(_measure(again, image, model, rig, good))["objects"]
            assert circle["circle_r"] == pytest.approx(24.0, abs=0.1)
            cameras = [{"camera_index": i, "image_id": image} for i in (0, 1)]
            mosaic = again.post("/api/mosaic", json={"calibration_id": rig, "cameras": cameras})
            for refused in (_measure(again, image, model, rig, bad), mosaic):
                assert refused.status_code == 400 and says in refused.json()["detail"], refused.text


@pytest.mark.parametrize("damage", ["truncated", "unreadable"])
def test_a_calibration_that_cannot_be_read_stays_listed_and_says_why_when_used(client, damage):
    image = upload(client)
    model, calibration = teach(client, image), calibrate(client)
    _damage(store_mod.settings.data_dir / "calibrations" / f"{calibration}.json", damage)
    with _restart() as again:
        assert [c["id"] for c in ok(again.get("/api/calibration"))] == [calibration]
        refused = _measure(again, image, model, calibration, 0)
        assert refused.status_code == 400 and refused.json()["detail"], refused.text
        ok(again.delete(f"/api/calibration/{calibration}"))


def test_a_model_stored_by_version_0_4_is_still_listed(client):
    model = teach(client, upload(client))
    sidecar = store_mod.settings.data_dir / "models" / f"{model}.json"
    old = json.loads(sidecar.read_text())
    del old["max_levels"]
    sidecar.write_text(json.dumps({**old, "num_levels": 3}))
    with _restart() as again:
        assert [(m["id"], m["max_levels"]) for m in ok(again.get("/api/models"))] == [(model, 3)]


def test_an_old_or_unknown_name_is_refused_by_name(client):
    image = upload(client)
    search = {"image_id": image, "model_id": teach(client, image)}
    circle = {"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0}
    lesson = {"image_id": image, "roi": list(gen.ROI)}
    for url, body, says in (
        ("measure", search | {"objects": [circle | {"caliper_len": 8.0}]}, "`caliper_len` is now called `caliper_half_len`"),
        ("measure", search | {"objects": [circle | {"caliper_width": 8.0}]}, "`caliper_width` is now called `caliper_half_width`"),
        ("measure", search | {"objects": [circle | {"caliper_hlaf_len": 8.0}]}, "caliper_hlaf_len"),
        ("measure", search | {"objects": [circle | {"measure": {"offest": 1.0}}]}, "offest"),
        ("measure", search | {"objects": [circle | {"fit": {"offest": 1.0}}]}, "offest"),
        ("measure", search | {"objects": [circle], "plane": {"offest": 1.0}}, "offest"),
        ("find", search | {"tuning": {"offest": 1.0}}, "offest"),
        ("find", search | {"refinement": "interpolate"}, "single_fit"),
        ("models", lesson | {"num_levels": 3}, "`num_levels` is now called `max_levels`"),
    ):
        response = client.post(f"/api/{url}", json=body)
        assert response.status_code == 422 and says in response.text, (body, response.text)
