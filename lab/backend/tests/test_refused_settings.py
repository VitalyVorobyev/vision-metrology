"""A setting the library refuses is answered with 422 and the library's reason, not a 500."""

from __future__ import annotations

import copy
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from vm_lab.app import create_app
from vm_lab.store import store


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> Iterator[TestClient]:
    from vm_lab.config import Settings

    isolated = Settings(data_dir=tmp_path_factory.mktemp("lab"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("vm_lab.store.settings", isolated)
        patch.setattr("vm_lab.media.settings", isolated)
        for records in (store.images, store.models, store.calibrations):
            records.clear()
        yield TestClient(create_app(), raise_server_exceptions=False)


@pytest.fixture(scope="module")
def requests_that_work(client: TestClient) -> dict[str, tuple[str, dict]]:
    ids = {s["filename"]: s["id"] for s in client.post("/api/samples").json()}
    shapes, flange = ids["sample_shapes.png"], next(i for n, i in ids.items() if "flange" in n)
    size = next(i for i in client.get("/api/images").json() if i["id"] == flange)
    roi = [0.15 * size["width"], 0.15 * size["height"], 0.7 * size["width"], 0.7 * size["height"]]
    teach = {
        "image_id": flange, "roi": roi, "min_contrast": 0.1, "max_levels": 3, "reference_angle": 0.0,
    }
    model = client.post("/api/models", json=teach).json()["id"]
    search = {
        "min_score": 0.6, "max_matches": 1, "roi": roi, "angle_range": [-0.1, 0.1],
        "scale_range": [0.95, 1.05], "min_contrast": 0.1,
        "tuning": {
            "greediness": 0.9, "angle_step": 0.02, "scale_step": 0.02, "last_level": 0,
            "max_candidates": 20, "coarse_score_factor": 0.8, "proposal_min_score": 0.5,
        },
    }
    find = {"image_id": flange, "model_id": model, **search}
    circle = {
        "kind": "circle", "label": "c", "cx": 160.0, "cy": 120.0, "r": 40.0, "arc": [0.0, 90.0],
        "n_calipers": 6, "caliper_half_len": 10.0, "caliper_half_width": 2.0,
        "measure": {"sigma": 1.0, "threshold": 2.0, "max_obliquity_deg": 30.0},
        "fit": {"loss": "tukey", "inlier_tol": 1.0},
    }
    line = {**circle, "kind": "line", "ax": 40.0, "ay": 40.0, "bx": 90.0, "by": 40.0}
    fixture = {"x": 160.0, "y": 120.0, "angle": 0.0, "scale": 1.0}
    pair = [shapes, shapes]
    return {
        "teach": ("/api/models", teach),
        "crop": (f"/api/models/{model}/crop", {"rect": [-20.0, -20.0, 40.0, 40.0], "px_per_unit": 1.0}),
        "find": ("/api/find", find),
        "scale": ("/api/find/scale", {
            "image_id": flange, "model_id": model, "roi": roi, "angle_margin_deg": 45.0,
            "min_score": 0.5, "max_matches": 1,
        }),
        "logpolar": ("/api/find/scale", {
            "image_id": flange, "model_id": model, "method": "logpolar", "verify": False,
            "center": [160.0, 120.0], "angle_margin_deg": 45.0,
        }),
        "measure": ("/api/measure", {
            "image_id": flange, "model_id": model, "fixture": fixture, "objects": [circle, line],
        }),
        "rectify": ("/api/rectify", {
            "image_id": flange, "model_id": model, "min_score": 0.5, "max_matches": 1,
            "crop": {"rect": [-20.0, -20.0, 40.0, 40.0], "px_per_unit": 1.0},
        }),
        "displacement": ("/api/displacement", {
            "image_ids": pair, "window": [40.0, 40.0, 60.0, 60.0], "search_x": 4, "search_y": 4,
            "lk_iters": 3, "min_score": 0.5,
        }),
        "masked": ("/api/displacement/masked", {
            "image_ids": pair, "search_radius": 4, "min_support": 200, "min_score": 0.5,
            "min_margin": 0.0, "exclude_roi": [0.0, 0.0, 10.0, 10.0],
        }),
        "edges": ("/api/features/edges", {
            "image_id": shapes, "low_thresh": 10.0, "high_thresh": 20.0, "min_component_size": 8,
            "max_line_dev": 1.0, "max_arc_dev": 1.0, "min_segment_points": 8,
        }),
        "lsd": ("/api/features/lsd", {
            "image_id": shapes, "downscale_levels": 0, "ang_th": 22.5, "density_th": 0.5,
            "min_length": 15.0,
        }),
        "adaptive": ("/api/features/segment", {
            "image_id": shapes, "mode": "adaptive", "radius": 5, "offset": 5.0, "min_area": 50,
        }),
        "region_grow": ("/api/features/segment", {
            "image_id": shapes, "mode": "region_grow", "max_gap": 2.0, "min_area": 50,
        }),
        "laser": ("/api/features/laser", {
            "image_id": ids["sample_laser_stripe.png"], "sigma": 1.5, "min_score": 5.0,
            "min_width": 1.5, "max_width": 25.0,
        }),
        "bead": ("/api/features/bead", {
            "image_id": shapes, "prior": [[20.0, 60.0], [120.0, 60.0]], "min_width": 6.0,
            "max_width": 40.0, "spacing": 4.0, "max_offset": 24.0, "half_width": 2.0,
            "threshold": 12.0, "passes": 2,
        }),
    }


def _numbers(value, path=()) -> Iterator[tuple[tuple, float]]:
    """Every number of a request, with the keys that lead to it."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield path, value
    elif isinstance(value, dict | list):
        for key, inner in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _numbers(inner, (*path, key))


ROUTES = [
    "teach", "crop", "find", "scale", "logpolar", "measure", "rectify", "displacement", "masked",
    "edges", "lsd", "adaptive", "region_grow", "laser", "bead",
]


@pytest.mark.parametrize("name", ROUTES)
def test_no_number_in_a_request_is_a_server_error(client, requests_that_work, name) -> None:
    url, body = requests_that_work[name]
    assert client.post(url, json=body).status_code == 200, name
    failed = []
    for path, number in _numbers(body):
        # 1e300 is a finite JSON number that the library's `f32` takes as infinite.
        for bad in (-1, 0, 2**70) if isinstance(number, int) else (-1.0, 0.0, 1e300, -1e300):
            changed = copy.deepcopy(body)
            inner = changed
            for key in path[:-1]:
                inner = inner[key]
            inner[path[-1]] = bad
            answer = client.post(url, json=changed)
            if answer.status_code >= 500:
                failed.append((path, bad))
    assert not failed


def test_the_reason_is_the_librarys(client, requests_that_work) -> None:
    url, body = requests_that_work["find"]
    answer = client.post(url, json={**body, "tuning": {"proposal_min_score": 0.9}})
    assert answer.status_code == 422
    assert "proposal_min_score must be in [0, min_score]" in answer.json()["detail"]


@pytest.mark.parametrize("px_per_unit", [300.0, 2000.0, 1e300])
def test_a_crop_too_large_to_render_says_so(client, requests_that_work, px_per_unit) -> None:
    # 40 x 40 units: over the lab's limit, over the library's, and infinite as `f32`.
    url, body = requests_that_work["crop"]
    answer = client.post(url, json={**body, "px_per_unit": px_per_unit})
    assert answer.status_code == 422
    assert "crop" in answer.json()["detail"]


@pytest.mark.parametrize("where", ["plane", "tuning", "measure", "fit"])
def test_a_misspelled_setting_inside_a_request_is_refused(where):
    """It was ignored, and the default used."""
    from vm_lab.schemas import FindRequest, MeasureRequest

    circle = {"kind": "circle", "cx": 1.0, "cy": 1.0, "r": 5.0}
    ids = {"image_id": "img-1", "model_id": "model-1"}
    misspelled = {where: {"offest": 1.0}}
    with pytest.raises(ValueError, match="offest"):
        if where == "tuning":
            FindRequest.model_validate(ids | misspelled)
        elif where == "plane":
            MeasureRequest.model_validate(ids | {"objects": [circle]} | misspelled)
        else:
            MeasureRequest.model_validate(ids | {"objects": [circle | misspelled]})
