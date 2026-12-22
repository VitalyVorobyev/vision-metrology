"""A 16-bit grayscale upload is scaled to 8 bits, as the desktop app does
(`lab/frontend/src-tauri/tests/ingest_16bit.rs` pins the same values)."""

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

VALUES = [0, 128, 129, 256, 4095, 65535]
SCALED = [0, 0, 1, 1, 16, 255]


def _file(fmt: str, big_endian: bool = False) -> bytes:
    data = np.array([VALUES], dtype=">u2" if big_endian else "<u2")
    image = PILImage.frombytes("I;16B" if big_endian else "I;16", (len(VALUES), 1), data.tobytes())
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("ramp.png", _file("PNG")),
        ("ramp.tiff", _file("TIFF")),
        ("big-endian.tiff", _file("TIFF", big_endian=True)),
        ("ramp.pgm", _file("PPM")),
    ],
    ids=["png", "tiff", "tiff-big-endian", "pgm"],
)
def test_a_16_bit_grayscale_upload_is_scaled_to_8_bits(name, payload):
    client, tmp = gen.isolated_client()
    with tmp:
        response = client.post("/api/images", files={"file": (name, payload, "application/octet-stream")})
        assert response.status_code == 200, response.text
        stored = store_mod.store.load_array(response.json()["id"])

    assert stored.tolist() == [SCALED]


def test_a_32_bit_integer_tiff_is_refused():
    buffer = io.BytesIO()
    PILImage.fromarray(np.array([[0, 100, 256, 65536]], dtype=np.int32)).save(buffer, "TIFF")
    client, tmp = gen.isolated_client()
    with tmp:
        response = client.post("/api/images", files={"file": ("deep.tif", buffer.getvalue(), "image/tiff")})

    assert response.status_code == 415, response.text
    assert "32-bit" in response.json()["detail"]
