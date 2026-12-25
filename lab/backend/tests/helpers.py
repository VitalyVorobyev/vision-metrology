"""What several tests upload and teach, over the generators of the contract fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402
import inspection_fixtures as scenes  # noqa: E402, F401

FIXTURES = Path(gen._FIXTURES_DIR)
CIRCLE = {"kind": "circle", "cx": 64.0, "cy": 64.0, "r": 24.0, "n_calipers": 12, "caliper_half_len": 8.0, "caliper_half_width": 4.0}


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def upload(client, name: str = "disc.png", payload: bytes | None = None) -> str:
    """The id of an uploaded image: these bytes, or a contract fixture."""
    payload = payload or (FIXTURES / name).read_bytes()
    return ok(client.post("/api/images", files={"file": (name, payload, "image/png")}))["id"]


def calibrate(client, payload: bytes | None = None) -> str:
    payload = payload or (FIXTURES / "calibration.json").read_bytes()
    return ok(client.post("/api/calibration", files={"file": ("c.json", payload, "application/json")}))["id"]


def teach(client, image: str, **own) -> str:
    body = {"image_id": image, "roi": list(gen.ROI), "min_contrast": 0.15}
    return ok(client.post("/api/models", json=body | own))["id"]


def samples(client) -> dict[str, str]:
    return {s["filename"]: s["id"] for s in ok(client.post("/api/samples"))}
