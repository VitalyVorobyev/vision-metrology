"""Replays `lab/contract/fixtures/*.json` against a fresh backend: the browser's half of the
gate against drift (docs/dev/adr/0015-the-lab.md). The desktop's half is
`lab/frontend/src-tauri/tests/contract_parity.rs`; see `lab/contract/README.md`."""

from __future__ import annotations

import io
import json
import math
from typing import Any

import numpy as np
import pytest
from helpers import FIXTURES, gen, ok, scenes, teach, upload
from PIL import Image as PILImage

REL_TOL = 1e-3
ABS_TOL = 1e-3
# A length in millimetres can be far smaller than 1e-3, so it gets a floor of its own,
# as in `contract_parity.rs`.
MM_ABS_TOL = 1e-5


def _assert_close(actual: Any, expected: Any, path: str = "$") -> None:
    number = (int, float)
    if isinstance(expected, number) and isinstance(actual, number) and not isinstance(expected, bool):
        abs_tol = MM_ABS_TOL if path.endswith("_mm") else ABS_TOL
        assert math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=abs_tol), f"{path}: {actual} != {expected}"
    elif isinstance(expected, dict) and isinstance(actual, dict):
        assert actual.keys() == expected.keys(), f"{path}: key mismatch: {sorted(actual)} vs {sorted(expected)}"
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _assert_close(a, e, f"{path}[{i}]")
    else:
        assert actual == expected and type(actual) is type(expected), f"{path}: {actual!r} != {expected!r}"


def _golden(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def run():
    client, tmp = gen.isolated_client()
    with tmp:
        return gen.Run(client)


def test_contract_fixtures_replay_within_tolerance(run):
    for name, fixture in run.fixtures.items():
        golden = _golden(name)
        assert fixture["operation"] == golden["operation"] == name
        _assert_close(fixture["request"], golden["request"], f"{name}.request")
        _assert_close(fixture["response"], golden["response"], f"{name}.response")


def test_the_committed_files_are_those_of_the_generator(run, client):
    files = run.images | {"multi_disc.png": gen._multi_disc_png(), "rectify_crop.png": run.crop_png}
    # These two are results: resampling may round the other way.
    tolerance = {"mosaic.png": 1, "rectify_crop.png": 2}
    for name, payload in files.items():
        committed = (FIXTURES / name).read_bytes()
        if name.endswith(".json"):
            assert payload == committed, name
            continue
        actual, golden = (np.asarray(PILImage.open(io.BytesIO(b)), dtype=np.int16) for b in (payload, committed))
        assert actual.shape == golden.shape, name
        assert np.abs(actual - golden).max() <= tolerance.get(name, 0), name
    assert scenes.recipe_document(client) == _golden("recipe_document")


def test_the_golden_millimetres_are_those_of_the_true_circle():
    """A radius from two projected points of the pixel fit is 2 mm off in this scene."""
    (circle,) = _golden("measure_tilted")["response"]["objects"]
    centre = pytest.approx(gen.TILTED_CIRCLE_CENTER_MM, abs=0.05)
    assert (circle["circle_cx_mm"], circle["circle_cy_mm"]) == centre
    assert circle["circle_r_mm"] == pytest.approx(gen.TILTED_CIRCLE_RADIUS_MM, abs=0.05)
    assert circle["n_used"] == circle["n_used_mm"] == 24


def test_match_limits(client):
    fixture = _golden("match_limits")
    disc, scene = upload(client), upload(client, "multi_disc.png")
    ids = {"$IMAGE_ID": disc, "$SCENE": scene, "$MODEL_ID": teach(client, disc)}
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
            body = ok(response)
            if operation == "batch":
                body, second = body["items"]
                assert body["error"] is None and second["error"] is None, context
                _assert_match_centers(second["matches"], fixture["centers"][:1], 1, context)
            _assert_match_centers(body["matches"], fixture["centers"], count, context)


def _assert_match_centers(matches, centers, count, context):
    assert len(matches) == count, (context, matches)
    seen = set()
    for match in matches:
        nearby = [(x, y) for x, y in centers if math.hypot(match["x"] - x, match["y"] - y) < 1.0]
        assert len(nearby) == 1 and nearby[0] not in seen, (context, match)
        seen.add(nearby[0])
