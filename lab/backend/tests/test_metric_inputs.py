"""Planes and calibrations that cannot be measured with are refused with a 400."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402

_INF, _NAN = float("inf"), float("nan")
_CIRCLE = {"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0, "n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0}

# Deeper than the JSON reader of any supported Python follows.
DEEP = 1_000_000


@pytest.mark.parametrize(
    "plane",
    [
        {"nx": 0.0, "ny": 0.0, "nz": 0.0, "d": 0.0},
        {"nx": _NAN, "ny": 0.0, "nz": 1.0, "d": 0.0},
        {"nx": 0.0, "ny": 0.0, "nz": _INF, "d": 0.0},
        {"nx": 0.0, "ny": 0.0, "nz": 1.0, "d": _NAN},
        # Outside float32: the normal would arrive as zero, the offset as infinite.
        {"nx": 0.0, "ny": 0.0, "nz": 1e-50, "d": 0.0},
        {"nx": 0.0, "ny": 0.0, "nz": 1.0, "d": 1e39},
    ],
    ids=["zero-normal", "nan-normal", "infinite-normal", "nan-offset", "tiny-normal", "huge-offset"],
)
def test_a_plane_without_a_direction_or_an_offset_is_refused(plane):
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
        body = {
            "image_id": image["id"],
            "model_id": model["id"],
            "min_score": 0.5,
            "calibration_id": cal["id"],
            "camera_index": 1,
            "plane": plane,
            "objects": [_CIRCLE],
        }
        # `json.dumps` writes NaN and Infinity, which the server's parser accepts.
        response = client.post("/api/measure", content=json.dumps(body), headers={"content-type": "application/json"})

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == "plane needs a finite, non-zero normal and a finite offset"


def test_a_plane_measures_the_same_whatever_the_length_of_its_normal():
    client, tmp = gen.isolated_client()
    fixtures = Path(gen._FIXTURES_DIR)
    request = json.loads((fixtures / "measure_tilted.json").read_text())["request"]
    with tmp:
        image = client.post(
            "/api/images",
            files={"file": ("c.png", (fixtures / "tilted_circle.png").read_bytes(), "image/png")},
        ).json()
        cal = client.post(
            "/api/calibration",
            files={"file": ("c.json", (fixtures / "tilted_calibration.json").read_bytes(), "application/json")},
        ).json()
        model = client.post("/api/models", json={"image_id": image["id"], "roi": [150, 90, 180, 180], "min_contrast": 0.15}).json()
        request |= {"image_id": image["id"], "calibration_id": cal["id"], "model_id": model["id"]}
        request["fixture"] = {"x": model["origin"][0], "y": model["origin"][1]}
        radii = []
        for length in (1.0, 2.0, 0.1):
            request["plane"] = {"nx": 0.0, "ny": 0.0, "nz": length, "d": 0.0}
            response = client.post("/api/measure", json=request)
            assert response.status_code == 200, response.text
            radii.append(response.json()["objects"][0]["circle_r_mm"])

    assert radii == pytest.approx([gen.TILTED_CIRCLE_RADIUS_MM] * 3, abs=0.05)


def _with(path: tuple, value) -> bytes:
    doc = json.loads(gen._tilted_calibration_json())
    node = doc
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return json.dumps(doc).encode()


@pytest.mark.parametrize(
    "payload",
    [
        _with(("cameras", 0, "k", "fx"), 0.0),
        _with(("cameras", 0, "k", "fy"), 0.0),
        _with(("cameras", 0, "k", "cx"), 1e39),
        _with(("cam_se3_rig", 0, "translation"), [0.0, 0.0, 1e39]),
        _with(("cam_se3_rig", 0, "rotation"), [0.0, 0.0, 0.0, 0.0]),
    ],
    ids=["zero-fx", "zero-fy", "huge-cx", "huge-translation", "zero-quaternion"],
)
def test_a_calibration_no_camera_can_be_built_from_is_refused(payload):
    client, tmp = gen.isolated_client()
    with tmp:
        response = client.post("/api/calibration", files={"file": ("bad.json", payload, "application/json")})
        listed = client.get("/api/calibration").json()

    assert response.status_code == 400, response.text
    assert "calibration" in response.json()["detail"]
    assert listed == []


def _table(edit) -> bytes:
    doc = json.loads((Path(gen._FIXTURES_DIR) / "calibration.json").read_text())
    doc["intrinsic"]["camera0"]["matrix"][0][0] = 0.0
    edit(doc)
    return json.dumps(doc).encode()


def _rename(part: str, camera: str):
    return lambda doc: doc[part].update({"camera2": doc[part].pop(camera)})


@pytest.mark.parametrize(
    "payload",
    [
        _table(_rename("extrinsic", "camera1")),
        _table(_rename("intrinsic", "camera1")),
        _table(_rename("extrinsic", "camera0")),
        _table(lambda doc: doc["extrinsic"].pop("camera1")),
        _table(lambda doc: doc["extrinsic"].clear()),
        _table(lambda doc: doc["extrinsic"].update(camera1=None)),
        _table(lambda doc: doc["intrinsic"].update(left=doc["intrinsic"].pop("camera1"))),
        _table(lambda doc: doc.update(extrinsic=[])),
        b"[]",
        b"\"kind\"",
        b"\xff\xfe\xfa",
        b"[" * DEEP + b"]" * DEEP,
        b'{"kind": "rig_extrinsics", "cameras": ' + b"[" * DEEP + b"]" * DEEP + b"}",
    ],
    ids=["extrinsic-1-is-2", "intrinsic-1-is-2", "extrinsic-0-is-2", "extrinsic-1-gone", "no-extrinsic",
         "null-extrinsic", "unnumbered", "list", "array-document", "string-document", "not-text", "deep-array", "deep-cameras"],
)
def test_a_calibration_with_a_missing_and_an_unusable_camera_is_refused(payload):
    client, tmp = gen.isolated_client()
    with tmp:
        response = client.post("/api/calibration", files={"file": ("bad.json", payload, "application/json")})
        listed = client.get("/api/calibration").json()

    assert response.status_code == 400, response.text
    assert response.json()["detail"]
    assert listed == []


def test_a_stored_calibration_no_camera_can_be_built_from_is_refused_when_used():
    """A calibration saved before uploads were checked is read again from disk."""
    from vm_lab.store import store

    client, tmp = gen.isolated_client()
    fixtures = Path(gen._FIXTURES_DIR)
    with tmp:
        image = client.post(
            "/api/images", files={"file": ("disc.png", (fixtures / "disc.png").read_bytes(), "image/png")}
        ).json()
        cal = client.post(
            "/api/calibration",
            files={"file": ("calibration.json", gen._tilted_calibration_json(), "application/json")},
        ).json()
        store.calibrations[cal["id"]].path.write_bytes(_with(("cameras", 0, "k", "fx"), 0.0))
        store._calibration_objs.clear()  # what a restart does
        model = client.post("/api/models", json={"image_id": image["id"], "roi": list(gen.ROI), "min_contrast": 0.15}).json()
        measure = client.post(
            "/api/measure",
            json={"image_id": image["id"], "model_id": model["id"], "min_score": 0.5, "calibration_id": cal["id"], "objects": [_CIRCLE]},
        )
        mosaic = client.post(
            "/api/mosaic",
            json={"calibration_id": cal["id"], "cameras": [{"camera_index": i, "image_id": image["id"]} for i in (0, 1)]},
        )

    for response in (measure, mosaic):
        assert response.status_code == 400, response.text
        assert "calibration camera 0" in response.json()["detail"]
