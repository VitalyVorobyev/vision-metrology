"""Images, samples, models and calibrations: what is accepted, served and deleted."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from helpers import FIXTURES, calibrate, gen, ok, samples, scenes, teach, upload
from PIL import Image as PILImage

import vm_lab.store as store_mod

# Deeper than the JSON reader of any supported Python follows.
DEEP = 1_000_000

# The same values as in the desktop app's `images.rs`.
DEPTHS, SCALED = [0, 128, 129, 256, 4095, 65535], [0, 0, 1, 1, 16, 255]
COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (10, 200, 90), (255, 255, 255), (77, 77, 77)]
GREY = [76, 150, 29, 131, 255, 77]


def _file(image: PILImage.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


def _deep(fmt: str, big_endian: bool = False) -> bytes:
    data = np.array([DEPTHS], dtype=">u2" if big_endian else "<u2").tobytes()
    return _file(PILImage.frombytes("I;16B" if big_endian else "I;16", (len(DEPTHS), 1), data), fmt)


def _coloured(fmt: str, mode: str = "RGB") -> bytes:
    image = PILImage.fromarray(np.array([COLOURS], dtype=np.uint8), mode="RGB")
    return _file(image.quantize(colors=len(COLOURS)) if mode == "P" else image.convert(mode), fmt)


@pytest.mark.parametrize(("name", "payload", "stored"), [
    ("deep.png", _deep("PNG"), SCALED),
    ("deep.tiff", _deep("TIFF"), SCALED),
    ("big-endian.tiff", _deep("TIFF", big_endian=True), SCALED),
    ("deep.pgm", _deep("PPM"), SCALED),
    ("rgb.png", _coloured("PNG"), GREY),
    ("rgba.png", _coloured("PNG", "RGBA"), GREY),
    ("palette.png", _coloured("PNG", "P"), GREY),
    ("rgb.tiff", _coloured("TIFF"), GREY),
    ("rgb.bmp", _coloured("BMP"), GREY),
    ("rgb.ppm", _coloured("PPM"), GREY),
], ids=lambda value: value if isinstance(value, str) else "")
def test_an_upload_becomes_8_bit_grey(client, name, payload, stored):
    """16 bits are scaled, and colours weighted as the library does (BT.601)."""
    assert store_mod.store.load_array(upload(client, name, payload)).tolist() == [stored]


def test_an_upload_that_is_no_supported_image_is_refused(client):
    deep = _file(PILImage.fromarray(np.array([[0, 100, 256, 65536]], dtype=np.int32)), "TIFF")
    for name, payload, says in (("deep.tif", deep, "32-bit"), ("a.txt", b"hello world", "")):
        answer = client.post("/api/images", files={"file": (name, payload, "image/tiff")})
        assert answer.status_code == 415 and says in answer.json()["detail"], answer.text


def test_an_image_is_served_and_deleted(client):
    for fmt in ("JPEG", "WEBP"):  # lossy: only the size is certain
        payload = _file(PILImage.new("L", (64, 48), 90), fmt)
        image = ok(client.post("/api/images", files={"file": ("a", payload, "application/octet-stream")}))
        assert (image["width"], image["height"]) == (64, 48)
    url = f"/api/images/{image['id']}"
    thumb = client.get(url + "/thumb")
    assert (thumb.status_code, thumb.headers["content-type"]) == (200, "image/webp")
    assert client.get(url + "/thumb", headers={"If-None-Match": thumb.headers["etag"]}).status_code == 304
    assert [client.delete(url).status_code for _ in range(2)] == [200, 404]


def test_the_samples_are_added_once(client):
    first = samples(client)
    assert samples(client) == first and len(first) == len(ok(client.get("/api/images"))) == 8


def test_a_model_of_chosen_contours(client):
    ids = samples(client)
    reference, roi = ids["sample_flange_ref.png"], [40.0, 40.0, 176.0, 176.0]
    request = {"image_id": reference, "roi": roi, "min_contrast": 0.12}
    contours = ok(client.post("/api/models/preview", json=request))["contours"]
    assert len(contours) > 3
    keep = [c["id"] for c in sorted(contours, key=lambda c: -c["length"])[:3]]
    own = {"keep_contours": keep, "origin": [128.0, 120.0], "reference_angle": 0.25}
    whole, model = (ok(client.post("/api/models", json=request | more)) for more in ({}, own))
    assert model["point_counts"][0] < whole["point_counts"][0]
    assert (model["origin"], model["reference_angle"]) == ([128.0, 120.0], 0.25)
    assert ok(client.get("/api/models"))[-1]["constraint"] == model["constraint"]

    url = f"/api/models/{model['id']}"
    placed, own_frame = (
        np.reshape(ok(client.get(url + "/geometry", params={"frame": frame}))["points"], (-1, 4))[:, :2]
        for frame in ("reference", "model"))
    c, s = np.cos(0.25), np.sin(0.25)
    np.testing.assert_allclose(placed - [128.0, 120.0], (own_frame - [128.0, 120.0]) @ [[c, s], [-s, c]], atol=1e-2)
    crop = client.post(url + "/crop", json={"rect": [40.0, 40.0, 176.0, 120.0], "px_per_unit": 0.5})
    assert PILImage.open(io.BytesIO(crop.content)).size == (88, 60)

    # An image that cannot be searched fails alone.
    batch = {"model_id": model["id"], "image_ids": [reference, "img-9999"], "min_score": 0.45}
    found, missing = ok(client.post("/api/find/batch", json=batch))["items"]
    assert len(found["matches"]) == 1 and found["error"] is None
    assert missing["matches"] == [] and missing["error"]
    assert [client.delete(url).status_code for _ in range(2)] == [200, 404]


def test_the_angle_range_of_a_search_is_in_radians(client):
    plate, turned = (upload(client, "plate.png", scenes.png(scenes.plates_px([(*scenes.PLATE_CENTRE, degrees)])))
                     for degrees in (0.0, 60.0))
    model = teach(client, plate, roi=scenes.PLATE_ROI)
    search = {"image_id": turned, "model_id": model, "min_score": 0.6}
    assert ok(client.post("/api/find", json=search | {"angle_range": [-0.5, 0.5]}))["matches"] == []
    (match,) = ok(client.post("/api/find", json=search | {"angle_range": [0.8, 1.3]}))["matches"]
    assert match["angle"] == pytest.approx(np.radians(60.0), abs=0.01)


def test_a_rectified_crop_is_served(client):
    image = upload(client)
    model = teach(client, image)
    request = {"image_id": image, "model_id": model, "min_score": 0.5, "crop": {"rect": list(gen.ROI)}}
    url = ok(client.post("/api/rectify", json=request))["matches"][0]["crop_url"]
    crop = client.get(url)
    assert crop.headers["content-type"] == "image/png"
    assert client.get(url, headers={"If-None-Match": crop.headers["etag"]}).status_code == 304
    assert client.get(f"/api/rectify/{image}/{model}/999").status_code == 404


# ---------------------------------------------------------------------------
# Calibrations
# ---------------------------------------------------------------------------


def _with(document: dict, *path, value) -> bytes:
    node = document = json.loads(json.dumps(document))
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return json.dumps(document).encode()


def _refused_calibrations():
    """Files that hold no usable camera, or not the same cameras in both of their parts."""
    rig = json.loads(gen._tilted_calibration_json())
    yield "zero fx", _with(rig, "cameras", 0, "k", "fx", value=0.0)
    yield "zero fy", _with(rig, "cameras", 0, "k", "fy", value=0.0)
    yield "huge cx", _with(rig, "cameras", 0, "k", "cx", value=1e39)
    yield "huge translation", _with(rig, "cam_se3_rig", 0, "translation", value=[0.0, 0.0, 1e39])
    yield "zero quaternion", _with(rig, "cam_se3_rig", 0, "rotation", value=[0.0] * 4)

    def table(edit) -> bytes:
        doc = json.loads((FIXTURES / "calibration.json").read_text())
        doc["intrinsic"]["camera0"]["matrix"][0][0] = 0.0
        edit(doc)
        return json.dumps(doc).encode()

    def rename(part: str, camera: str, to: str = "camera2"):
        return table(lambda doc: doc[part].update({to: doc[part].pop(camera)}))

    yield "extrinsic 1 is 2", rename("extrinsic", "camera1")
    yield "intrinsic 1 is 2", rename("intrinsic", "camera1")
    yield "extrinsic 0 is 2", rename("extrinsic", "camera0")
    yield "unnumbered", rename("intrinsic", "camera1", "left")
    yield "extrinsic 1 gone", table(lambda doc: doc["extrinsic"].pop("camera1"))
    yield "no extrinsic", table(lambda doc: doc["extrinsic"].clear())
    yield "null extrinsic", table(lambda doc: doc["extrinsic"].update(camera1=None))
    yield "a list", table(lambda doc: doc.update(extrinsic=[]))
    yield "not JSON", b"not json"
    yield "an array", b"[]"
    yield "a string", b'"kind"'
    yield "not text", b"\xff\xfe\xfa"
    yield "deep", b"[" * DEEP + b"]" * DEEP
    yield "deep cameras", b'{"kind": "rig_extrinsics", "cameras": ' + b"[" * DEEP + b"]" * DEEP + b"}"


def test_a_calibration_is_listed_and_deleted_and_a_bad_one_refused(client):
    for name, payload in _refused_calibrations():
        answer = client.post("/api/calibration", files={"file": ("bad.json", payload, "application/json")})
        assert answer.status_code == 400 and answer.json()["detail"], (name, answer.text)
    assert ok(client.get("/api/calibration")) == []
    calibration = calibrate(client)
    (listed,) = ok(client.get("/api/calibration"))
    assert (listed["id"], listed["format"], listed["n_cameras"]) == (calibration, "table_calibration", 2)
    assert [client.delete(f"/api/calibration/{calibration}").status_code for _ in range(2)] == [200, 404]
