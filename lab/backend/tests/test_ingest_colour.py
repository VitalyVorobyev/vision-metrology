"""A colour upload becomes grey with the library's BT.601 weights, as in the desktop app
(`lab/frontend/src-tauri/tests/ingest_colour.rs` pins the same values)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402
import vm_lab.store as store_mod  # noqa: E402

COLOURS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (10, 200, 90), (255, 255, 255), (77, 77, 77)]
GREY = [76, 150, 29, 131, 255, 77]


def _file(fmt: str, mode: str = "RGB") -> bytes:
    image = PILImage.fromarray(np.array([COLOURS], dtype=np.uint8), mode="RGB")
    if mode == "P":
        image = image.quantize(colors=len(COLOURS))
    elif mode != "RGB":
        image = image.convert(mode)
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("rgb.png", _file("PNG")),
        ("rgba.png", _file("PNG", "RGBA")),
        ("palette.png", _file("PNG", "P")),
        ("rgb.tiff", _file("TIFF")),
        ("rgb.bmp", _file("BMP")),
        ("rgb.ppm", _file("PPM")),
    ],
)
def test_a_colour_upload_becomes_grey_with_the_weights_of_the_library(name, payload):
    client, tmp = gen.isolated_client()
    with tmp:
        response = client.post("/api/images", files={"file": (name, payload, "application/octet-stream")})
        assert response.status_code == 200, response.text
        stored = store_mod.store.load_array(response.json()["id"])

    assert stored.tolist() == [GREY]
