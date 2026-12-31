"""Filters, features, ribbons, scale and displacements over the lab's samples."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import gen, ok, samples, teach, upload


@pytest.fixture
def ids(client) -> dict[str, str]:
    return samples(client)


def test_filters_and_saving_a_result(client, ids):
    shapes = ids["sample_shapes.png"]
    for own in (
        {"op": "box_mean", "radius": 2}, {"op": "binomial", "order": 4}, {"op": "median", "radius": 1},
        {"op": "gaussian", "sigma": 1.2, "border": "reflect101"}, {"op": "top_hat", "radius": 3},
        {"op": "erode_binary", "radius": 1, "structuring_element": "disk"}, {"op": "chamfer_distance"},
    ):
        result = ok(client.post("/api/preprocess", json={"image_id": shapes} | own))
        assert (result["width"], result["height"]) == (256, 256)
        image = client.get(result["image_url"])
        assert (image.status_code, image.headers["content-type"]) == (200, "image/png"), own
    saved = ok(client.post(f"/api/preprocess/{result['result_id']}/save", json={}))
    assert saved["filename"].endswith(".png")
    assert len(ok(client.get("/api/images"))) == len(ids) + 1
    odd = {"image_id": shapes, "op": "binomial", "order": 3}
    assert client.post("/api/preprocess", json=odd).status_code == 400


def test_features(client, ids):
    def features(kind: str, image: str = "sample_shapes.png", **own) -> dict:
        return ok(client.post(f"/api/features/{kind}", json={"image_id": ids[image]} | own))

    shapes = {"build_contours": True, "segment_primitives": True}
    edges = features("edges", **shapes)
    assert edges["edgel_count"] > 100 and edges["contour_count"] >= 4 and edges["overlay"]
    assert edges["line_count"] + edges["arc_count"] >= 4 and edges["node_count"] > edges["junction_count"] == 0
    assert features("edges", max_line_dev=5.0, **shapes)["line_count"] > edges["line_count"]
    lines = features("lsd", downscale_levels=0, density_th=0.5, min_length=15.0)
    assert len(lines["overlay"]) == lines["segment_count"] >= 4
    blobs = features("segment", mode="otsu", min_area=50)
    assert blobs["blob_count"] >= 4 and blobs["threshold_used"] is not None
    assert client.get(blobs["mask_url"]).headers["content-type"] == "image/png"
    assert features("segment", mode="region_grow", min_area=50)["blob_count"] >= 4
    laser = features("laser", "sample_laser_stripe.png", axis="cols", sigma=1.5, min_score=5.0)
    assert laser["sample_count"] > 150 and laser["coverage"] > 0.6
    assert laser["mean_width"] is not None and len(laser["overlay"]) > 50
    ribbon = features("ribbon", "sample_ribbon.png", prior=[[16.0, 96.0], [240.0, 96.0]], polarity="light",
                    min_width=6.0, max_width=36.0, spacing=4.0, max_offset=28.0, coupled=True)
    assert ribbon["station_count"] >= 50 and ribbon["n_used"] >= 35 and ribbon["support"] > 0.7
    assert ribbon["path_evidence"] > 0.4 and ribbon["width_mean"] == pytest.approx(18.0, abs=2.0)
    assert len(ribbon["overlay"]) > 50


def test_the_scale_of_a_part(client, ids):
    model = teach(client, ids["sample_flange_ref.png"], roi=[40.0, 40.0, 176.0, 176.0])
    for own in (
        {"method": "moments", "polarity": "bright_on_dark", "roi": [24.0, 16.0, 208.0, 216.0]},
        {"method": "logpolar", "center": [132.0, 124.0], "angle_margin_deg": 45.0},
    ):
        request = {"image_id": ids["sample_flange_scaled.png"], "model_id": model, "min_score": 0.5}
        found = ok(client.post("/api/find/scale", json=request | own))
        assert found["scale"] == pytest.approx(1.25, abs=0.15), own
        assert found["matches"][0]["scale"] == pytest.approx(1.25, abs=0.12)


def test_displacements_over_a_sequence(client):
    size = gen.TEXTURE_SIZE
    first = gen._texture_frame(size, 0.0, 0.0)
    frames = [first, gen._texture_frame(size, 2.0, -1.0), gen._texture_frame(size, 5.0, -1.5),
              first[::-1, ::-1], np.full((size, size), 90, np.uint8)]
    ids = [upload(client, "frame.png", gen._png_bytes(np.ascontiguousarray(f))) for f in frames]
    request = {"image_ids": ids, "window": list(gen.DISPLACEMENT_WINDOW), "search_x": 8, "search_y": 2, "min_score": 0.8}
    body = ok(client.post("/api/displacement", json=request))
    one, two, other, flat = body["pairs"]
    assert [p["status"] for p in body["pairs"]] == ["accepted", "accepted", "low_score", "low_texture"]
    assert (one["dx"], one["dy"], two["dx"], two["dy"]) == pytest.approx((2.0, -1.0, 3.0, -0.5), abs=0.1)
    assert other["dx"] is not None and other["score"] < 0.8
    assert (flat["dx"], flat["dy"], flat["score"]) == (None, None, None)
    # The trajectory holds over the pairs that measured nothing.
    assert body["cumulative_x"] == pytest.approx([0.0, 2.0, 5.0, 5.0, 5.0], abs=0.2)
    assert body["cumulative_y"] == pytest.approx([0.0, -1.0, -1.5, -1.5, -1.5], abs=0.2)
    assert client.post("/api/displacement", json=request | {"image_ids": ["img-8", "img-9"]}).status_code == 404
    assert client.post("/api/displacement", json=request | {"image_ids": ids[:1]}).status_code == 422


def test_a_displacement_behind_a_mask(client, ids):
    request = {"image_ids": [ids["sample_motion_a.png"], ids["sample_motion_b.png"]], "search_radius": 16,
               "min_support": 200, "region_check": True}
    (whole,) = ok(client.post("/api/displacement/masked", json=request))["pairs"]
    result = ok(client.post("/api/displacement/masked", json=request | {"exclude_roi": [10.0, 10.0, 24.0, 24.0]}))
    (pair,) = result["pairs"]
    # The region is left out of both images, which have moved: that is more than its area.
    assert whole["support"] - pair["support"] > 1.2 * 24 * 24
    assert pair["status"] == "accepted" and (pair["dx"], pair["dy"]) == pytest.approx((4.5, -2.75), abs=0.35)
    assert result["cumulative_x"] == [0.0, pair["dx"]]
