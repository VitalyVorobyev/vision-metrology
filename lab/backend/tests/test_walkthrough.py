"""The inspection that lab/README.md leads through, with the values it names."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_contract_fixtures as gen  # noqa: E402


@pytest.fixture
def client():
    test_client, tmp = gen.isolated_client()
    with tmp:
        yield test_client


def test_the_inspection_of_the_readme(client):
    images = {image["filename"]: image["id"] for image in client.post("/api/samples").json()}
    teach = {"image_id": images["sample_flange_ref.png"], "roi": [46.0, 46.0, 164.0, 164.0]}
    model = client.post("/api/models", json=teach).json()

    # Boxes drawn by hand around the holes, some pixels too large and off the centre.
    def around(label, cx, cy, r):
        calipers = {"n_calipers": 16, "caliper_half_len": r / 3, "caliper_half_width": 2.0}
        return {"kind": "circle", "label": label, "cx": cx, "cy": cy, "r": r, **calipers}

    def dimension(name, kind, a, b, nominal, lower, upper):
        return {"name": name, "kind": kind, "a": a, "b": b, "nominal": nominal, "lower": lower, "upper": upper}

    recipe = {
        "name": "Flange",
        "model": {"id": model["id"]},
        "unit": "px",
        "objects": [
            around("bore", 129.0, 127.5, 28.0),
            around("left hole", 78.5, 128.5, 11.5),
            around("right hole", 177.5, 128.0, 11.0),
        ],
        "dimensions": [
            dimension("bore diameter", "diameter", "bore", None, 52.0, 51.8, 52.2),
            dimension("hole distance", "point_point_distance", "left hole", "right hole", 100.0, 99.8, 100.2),
        ],
    }
    stored = client.post("/api/recipes", json=recipe).json()

    def verdicts():
        run = client.post(f"/api/recipes/{stored['id']}/run", json={"image_ids": list(images.values())}).json()
        return {frame["filename"]: [part["verdict"] for part in frame["parts"]] for frame in run["frames"]}

    flanges = {"sample_flange_ref.png", "sample_flange_scene.png"}
    assert len(images) == 8
    assert verdicts() == {name: ["pass" if name in flanges else "not_found"] for name in images}

    recipe["dimensions"][0]["upper"] = 51.9
    assert client.put(f"/api/recipes/{stored['id']}", json=recipe).json()["recipe"]["version"] == 2
    assert verdicts() == {name: ["fail" if name in flanges else "not_found"] for name in images}
