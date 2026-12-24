"""Replays `lab/contract/fixtures/*.json` against a fresh FastAPI backend and asserts
the response matches the committed golden within a float tolerance.

This is the browser-path half of the anti-drift gate (docs/dev/adr/0015-the-lab.md) — the Tauri
side is `lab/frontend/src-tauri/tests/contract_parity.rs`, replaying the same fixtures
through the native command handlers. Both exist so a change to `vm_lab`'s response
shape *or* to the Rust command layer is caught here rather than discovered as a UI bug
in only one of the two shells.

Uses `export_contract_fixtures.Run` — the exact same operation sequence that captured
the goldens — so this test is "does the current backend still agree with what
generation captured", not a hand-maintained parallel implementation that could itself
drift from the generator. See `lab/contract/README.md` for the normalization rules.
"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402

_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "contract" / "fixtures"

REL_TOL = 1e-3
ABS_TOL = 1e-3
# A length in millimetres can be far smaller than 1e-3, so it gets a floor of its own,
# as in `contract_parity.rs`.
MM_ABS_TOL = 1e-5


def _assert_close(actual: Any, expected: Any, path: str = "$") -> None:
    if isinstance(expected, bool) or isinstance(actual, bool):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
    elif isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        abs_tol = MM_ABS_TOL if path.endswith("_mm") else ABS_TOL
        assert math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=abs_tol), f"{path}: {actual} != {expected}"
    elif isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dict, got {type(actual)}"
        assert actual.keys() == expected.keys(), f"{path}: key mismatch: {sorted(actual)} vs {sorted(expected)}"
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected a list, got {type(actual)}"
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_close(a, e, f"{path}[{i}]")
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _golden(name: str) -> dict[str, Any]:
    return json.loads((_FIXTURES_DIR / f"{name}.json").read_text())


def test_committed_synthetic_images_match_the_generator():
    """The PNGs under `lab/contract/fixtures/` must be exactly what
    `export_contract_fixtures` would render today — otherwise a golden JSON response
    would silently describe a different input than what ships in the repo."""
    disc = gen._png_bytes(gen._disc_array(gen.IMG_SIZE, gen.IMG_SIZE, *gen.DISC_CENTER, gen.DISC_RADIUS))
    frame_a = gen._png_bytes(gen._texture_frame(gen.TEXTURE_SIZE, 0.0, 0.0))
    frame_b = gen._png_bytes(gen._texture_frame(gen.TEXTURE_SIZE, gen.SHIFT_DX, gen.SHIFT_DY))

    committed_disc = np.asarray(PILImage.open(_FIXTURES_DIR / "disc.png"))
    committed_a = np.asarray(PILImage.open(_FIXTURES_DIR / "frame_a.png"))
    committed_b = np.asarray(PILImage.open(_FIXTURES_DIR / "frame_b.png"))

    with PILImage.open(_FIXTURES_DIR / "multi_disc.png") as committed_multi:
        assert np.array_equal(np.asarray(PILImage.open(io.BytesIO(gen._multi_disc_png()))), committed_multi)
    assert np.array_equal(np.asarray(PILImage.open(io.BytesIO(disc))), committed_disc)
    with PILImage.open(_FIXTURES_DIR / "tilted_circle.png") as committed_tilted:
        assert np.array_equal(gen._tilted_circle_array(), committed_tilted)
    assert (_FIXTURES_DIR / "tilted_calibration.json").read_bytes() == gen._tilted_calibration_json()
    assert np.array_equal(np.asarray(PILImage.open(io.BytesIO(frame_a))), committed_a)
    assert np.array_equal(np.asarray(PILImage.open(io.BytesIO(frame_b))), committed_b)


def test_contract_fixtures_replay_within_tolerance():
    client, tmp = gen.isolated_client()
    with tmp:
        run = gen.Run(client)

    for name, actual_fixture in run.fixtures.items():
        golden = _golden(name)
        assert actual_fixture["operation"] == golden["operation"] == name
        _assert_close(actual_fixture["request"], golden["request"], f"{name}.request")
        _assert_close(actual_fixture["response"], golden["response"], f"{name}.response")


def test_the_committed_inputs_are_those_of_the_generator():
    client, tmp = gen.isolated_client()
    with tmp:
        run = gen.Run(client)

    for name, payload in run.images.items():
        committed = (_FIXTURES_DIR / name).read_bytes()
        if name.endswith(".json"):
            assert payload == committed, name
            continue
        actual, golden = (np.asarray(PILImage.open(io.BytesIO(b)), dtype=np.int16) for b in (payload, committed))
        assert actual.shape == golden.shape, name
        # `mosaic.png` is a result: resampling may round the other way.
        assert np.abs(actual - golden).max() <= (1 if name == "mosaic.png" else 0), name


def test_rectify_crop_pixels_match_the_golden_within_tolerance():
    """The crop PNG's *decoded pixels*, not its compressed bytes — re-encoding the
    same array is not guaranteed byte-identical across PIL/zlib versions, but the
    geometry the crop encodes is what this fixture actually gates."""
    client, tmp = gen.isolated_client()
    with tmp:
        run = gen.Run(client)

    actual = np.asarray(PILImage.open(io.BytesIO(run.crop_png)))
    golden = np.asarray(PILImage.open(_FIXTURES_DIR / "rectify_crop.png"))
    assert actual.shape == golden.shape
    diff = np.abs(actual.astype(np.int16) - golden.astype(np.int16))
    assert diff.mean() < 0.5, f"mean abs diff {diff.mean()} too high"
    assert diff.max() <= 2, f"max abs diff {diff.max()} too high"


def test_calibration_fixture_matches_the_upstream_vision_metrology_fixture():
    """`lab/contract/fixtures/calibration.json` is a copy of
    `crates/vision-metrology/tests/fixtures/table_calibration.json` — catches the copy
    silently going stale if the upstream fixture is ever regenerated."""
    committed = (_FIXTURES_DIR / "calibration.json").read_bytes()
    assert committed == gen._CAL_SRC.read_bytes()


def test_match_limits():
    fixture = _golden("match_limits")
    client, tmp = gen.isolated_client()
    with tmp:
        disc = client.post(
            "/api/images", files={"file": ("disc.png", (_FIXTURES_DIR / "disc.png").read_bytes(), "image/png")}
        ).json()
        scene = client.post(
            "/api/images", files={"file": ("multi_disc.png", (_FIXTURES_DIR / "multi_disc.png").read_bytes(), "image/png")}
        ).json()
        taught = client.post("/api/models", json=_golden("teach")["request"] | {"image_id": disc["id"]})
        assert taught.status_code == 200, taught.text
        ids = {"$IMAGE_ID": disc["id"], "$SCENE": scene["id"], "$MODEL_ID": taught.json()["id"]}
        routes = {"find": "/api/find", "batch": "/api/find/batch", "rectify": "/api/rectify", "scale": "/api/find/scale"}

        for operation, request in fixture["requests"].items():
            for case in fixture["cases"]:
                count = case["scale_count" if operation == "scale" else "count"]
                response = client.post(routes[operation], json=gen._normalize(request, ids) | case["fields"])
                context = f"{operation}.{case['name']}"
                if count is None:
                    assert response.status_code == 422, (context, response.text)
                    assert response.json()["detail"][0]["loc"] == ["body", "max_matches"]
                    continue
                assert response.status_code == 200, (context, response.text)
                body = response.json()
                if operation == "batch":
                    first, second = body["items"]
                    assert first["error"] is None and second["error"] is None, (context, body)
                    _assert_match_centers(second["matches"], fixture["centers"][:1], 1, context)
                    body = first
                _assert_match_centers(body["matches"], fixture["centers"], count, context)


def _assert_match_centers(matches, centers, count, context):
    assert len(matches) == count, (context, matches)
    seen = set()
    for match in matches:
        nearby = [
            (x, y) for x, y in centers
            if math.hypot(match["x"] - x, match["y"] - y) < 1.0
        ]
        assert len(nearby) == 1 and nearby[0] not in seen, (context, match)
        seen.add(nearby[0])
