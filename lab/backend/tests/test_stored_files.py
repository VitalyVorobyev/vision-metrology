"""A restart and an upload never overwrite a stored file, and a calibration that cannot be
used stays listed. The desktop side is `lab/frontend/src-tauri/tests/stored_files.rs`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402

from vm_lab.app import create_app  # noqa: E402
from vm_lab.store import store  # noqa: E402

_FIXTURES = Path(gen._FIXTURES_DIR)
_CIRCLE = {"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0, "n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0}
# kind -> (id prefix, data suffix, sidecar suffix)
_KINDS = {
    "images": ("img", ".png", ".json"),
    "models": ("model", ".bin", ".json"),
    "calibrations": ("cal", ".json", ".meta.json"),
}


def _upload_image(client: TestClient, name: str = "disc.png") -> str:
    return client.post("/api/images", files={"file": (name, (_FIXTURES / name).read_bytes(), "image/png")}).json()["id"]


def _upload_calibration(client: TestClient, payload: bytes) -> str:
    response = client.post("/api/calibration", files={"file": ("rig.json", payload, "application/json")})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _teach(client: TestClient, image_id: str, min_contrast: float = 0.15) -> str:
    body = {"image_id": image_id, "roi": list(gen.ROI), "min_contrast": min_contrast}
    return client.post("/api/models", json=body).json()["id"]


def _rig_with_a_bad_camera() -> bytes:
    doc = json.loads((_FIXTURES / "calibration.json").read_text())
    doc["intrinsic"]["camera0"]["matrix"][0][0] = 0.0
    return json.dumps(doc).encode()


def _restart() -> TestClient:
    store.__init__()
    return TestClient(create_app())  # entering it runs the startup reload


@pytest.mark.parametrize("damage", ["truncated", "unreadable", "missing"])
@pytest.mark.parametrize("which", ["data", "sidecar"])
@pytest.mark.parametrize("kind", list(_KINDS))
def test_a_restart_and_an_upload_overwrite_no_stored_file(kind, which, damage):
    prefix, data_suffix, sidecar_suffix = _KINDS[kind]
    client, tmp = gen.isolated_client()
    with tmp:
        image = _upload_image(client)
        first = {
            "images": lambda: image,
            "models": lambda: _teach(client, image),
            "calibrations": lambda: _upload_calibration(client, (_FIXTURES / "calibration.json").read_bytes()),
        }[kind]()
        directory = Path(tmp.name) / kind
        target = directory / f"{first}{data_suffix if which == 'data' else sidecar_suffix}"
        if damage == "truncated":
            target.write_bytes(target.read_bytes()[:17])
        kept = {p: p.read_bytes() for p in directory.iterdir() if not (damage == "missing" and p == target)}
        if damage == "unreadable":
            target.chmod(0o000)
        elif damage == "missing":
            target.unlink()

        try:
            with _restart() as client:
                if kind == "images":
                    second = _upload_image(client, "frame_a.png")
                elif kind == "models":
                    second = _teach(client, image, 0.2)
                else:
                    second = _upload_calibration(client, gen._tilted_calibration_json())
        finally:
            if damage == "unreadable":
                target.chmod(0o644)

        assert second != first and second.startswith(prefix)
        assert {p: p.read_bytes() for p in kept} == kept


def _measure(client: TestClient, image: str, model: str, calibration: str, camera: int):
    body = {
        "image_id": image,
        "model_id": model,
        "min_score": 0.5,
        "calibration_id": calibration,
        "camera_index": camera,
        "plane": {"d": -100.0},  # camera 0 of this rig sits on z = 0
        "objects": [_CIRCLE],
    }
    return client.post("/api/measure", json=body)


def test_a_rig_with_one_bad_camera_is_usable_through_the_others():
    client, tmp = gen.isolated_client()
    with tmp:
        image = _upload_image(client)
        model = _teach(client, image)
        calibration = _upload_calibration(client, _rig_with_a_bad_camera())
        with _restart() as client:
            listed = client.get("/api/calibration").json()
            good = _measure(client, image, model, calibration, 1)
            bad = _measure(client, image, model, calibration, 0)
            cameras = [{"camera_index": i, "image_id": image} for i in (0, 1)]
            mosaic = client.post("/api/mosaic", json={"calibration_id": calibration, "cameras": cameras})

    assert [(c["id"], c["n_cameras"]) for c in listed] == [(calibration, 2)]
    assert good.status_code == 200, good.text
    assert good.json()["objects"][0]["circle_r_mm"] is not None
    for response in (bad, mosaic):
        assert response.status_code == 400, response.text
        assert "calibration camera 0" in response.json()["detail"]


def test_a_rig_export_with_a_tilted_second_camera_is_usable_through_the_first():
    fixture = _FIXTURES.parents[2] / "crates/vision-metrology/tests/fixtures/rig_extrinsics.json"
    doc = json.loads(fixture.read_text())
    doc["sensors"] = [{"tilt_x": 0.0, "tilt_y": 0.0}, {"tilt_x": 0.1, "tilt_y": 0.0}]
    client, tmp = gen.isolated_client()
    with tmp:
        image = _upload_image(client)
        model = _teach(client, image)
        calibration = _upload_calibration(client, json.dumps(doc).encode())
        good = _measure(client, image, model, calibration, 0)
        bad = _measure(client, image, model, calibration, 1)

    assert good.status_code == 200, good.text
    assert bad.status_code == 400, bad.text
    assert "calibration camera 1: has a tilted" in bad.json()["detail"]


@pytest.mark.parametrize("damage", ["truncated", "unreadable"])
def test_a_calibration_that_cannot_be_read_stays_listed_and_says_why_when_used(damage):
    client, tmp = gen.isolated_client()
    with tmp:
        image = _upload_image(client)
        model = _teach(client, image)
        calibration = _upload_calibration(client, (_FIXTURES / "calibration.json").read_bytes())
        path = Path(tmp.name) / "calibrations" / f"{calibration}.json"
        if damage == "truncated":
            path.write_bytes(path.read_bytes()[:17])
        else:
            path.chmod(0o000)
        try:
            with _restart() as client:
                listed = client.get("/api/calibration").json()
                response = _measure(client, image, model, calibration, 0)
                deleted = client.delete(f"/api/calibration/{calibration}")
        finally:
            if damage == "unreadable" and path.exists():
                path.chmod(0o644)

    assert [c["id"] for c in listed] == [calibration]
    assert response.status_code == 400, response.text
    assert response.json()["detail"]
    assert deleted.status_code == 200, deleted.text


def test_a_model_stored_by_version_0_4_is_still_listed():
    client, tmp = gen.isolated_client()
    with tmp:
        model = _teach(client, _upload_image(client))
        sidecar = Path(tmp.name) / "models" / f"{model}.json"
        old = json.loads(sidecar.read_text())
        del old["max_levels"]
        sidecar.write_text(json.dumps({**old, "num_levels": 3}))
        with _restart() as client:
            listed = client.get("/api/models").json()

    assert [(m["id"], m["max_levels"]) for m in listed] == [(model, 3)]


def test_a_stored_request_with_an_old_or_unknown_name_is_refused_by_name():
    client, tmp = gen.isolated_client()
    with tmp:
        image = _upload_image(client)
        model = _teach(client, image)
        circle = {k: v for k, v in _CIRCLE.items() if not k.startswith("caliper_")}

        def measure(**extra):
            body = {"image_id": image, "model_id": model, "min_score": 0.5, "objects": [{**circle, **extra}]}
            return client.post("/api/measure", json=body)

        now = measure(caliper_half_len=8.0, caliper_half_width=4.0)
        assert now.status_code == 200, now.text
        for old, new in (("caliper_len", "caliper_half_len"), ("caliper_width", "caliper_half_width")):
            response = measure(**{old: 8.0})
            assert response.status_code == 422, response.text
            assert f"`{old}` is now called `{new}`" in response.text
        assert measure(caliper_hlaf_len=8.0).status_code == 422

        teach = {"image_id": image, "roi": list(gen.ROI), "min_contrast": 0.15}
        response = client.post("/api/models", json={**teach, "num_levels": 3})
        assert response.status_code == 422 and "`num_levels` is now called `max_levels`" in response.text
        response = client.post("/api/find", json={"image_id": image, "model_id": model, "refinement": "interpolate"})
        assert response.status_code == 422 and "single_fit" in response.text


def test_a_search_no_image_can_answer_is_refused():
    client, tmp = gen.isolated_client()
    with tmp:
        image = _upload_image(client)
        body = {"image_id": image, "model_id": _teach(client, image), "angle_range": [1.0, -1.0]}
        one = client.post("/api/find", json=body)
        batch = client.post("/api/find/batch", json={**body, "image_ids": [image]})

    assert one.status_code == 422, one.text
    assert batch.json()["items"][0]["error"] == one.json()["detail"]
