"""`/api/measure`: the caliper list, the settings, and millimetres on a plane."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import vision_metrology as vm
from helpers import CIRCLE, FIXTURES, calibrate, gen, ok, teach, upload

from vm_lab.routers.measure import _caliper_results, _measure_config, fit_on_plane
from vm_lab.schemas import MeasureConfigIn, MeasureObjectIn


@pytest.fixture
def disc(client) -> dict:
    """A request without objects over the taught disc."""
    image = upload(client)
    return {"image_id": image, "model_id": teach(client, image), "min_score": 0.5}


def test_the_caliper_list_and_its_overlay():
    """As in the Tauri crate's unit test of `commands::measure`."""
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(shape=vm.MetrologyShape.circle((64.0, 64.0), 24.0), n_calipers=8))
    line = vm.MetrologyShape.line((8.0, 10.0), (8.0, 40.0))
    model.add(vm.MetrologyObject(shape=line, n_calipers=3, caliper_half_len=4.0))
    rim, flat = model.explain(gen._disc_array(128, 128, 64.0, 64.0, 24.0), x=0.0, y=0.0)

    calipers, overlay = _caliper_results(rim, 0)
    assert [c.status for c in calipers] == ["hit"] * 8
    for i, (c, hit) in enumerate(zip(calipers, rim.result.hits, strict=True)):
        (edge,) = c.profile.edges
        assert (edge.pos_px, edge.amplitude) == (hit.t, hit.amplitude)
        assert c.residual is not None and abs(c.residual) <= rim.result.max_dev + 1e-5
        # The default caliper reaches 10 px either side of the rim, where `t` is 0.
        assert (c.profile.start_px, c.profile.end_px) == (-10.0, 10.0)
        box, mark = overlay[2 * i], overlay[2 * i + 1]
        assert (box.kind, mark.kind) == ("caliper", "point")
        assert box.id == mark.id == f"caliper-0-{i}"
        # Not at the circle's centre: a radial placement's `center` is the circle's.
        assert math.hypot(box.cx - 64.0, box.cy - 64.0) == pytest.approx(24.0, abs=1e-3)

    calipers, overlay = _caliper_results(flat, 1)
    assert [(c.index, c.status, c.reason, c.residual) for c in calipers] == [
        (i, "rejected", "no_edge", None) for i in range(3)]
    assert [(o.id, o.tone) for o in overlay] == [(f"caliper-1-{i}", "defect") for i in range(3)]


def test_the_polarity_of_the_lab_is_that_of_the_library(client, disc):
    for name, native in {"bright_to_dark": "falling", "dark_to_bright": "rising", "either": "any", None: "any"}.items():
        obj = MeasureObjectIn(kind="circle", measure=MeasureConfigIn(polarity=name))
        assert _measure_config(obj).polarity == native
    objects = [CIRCLE | {"measure": {"polarity": p}} for p in ("bright_to_dark", "dark_to_bright")]
    good, wrong = ok(client.post("/api/measure", json=disc | {"objects": objects}))["objects"]
    assert [c["status"] for c in good["calipers"]] == ["hit"] * 12
    assert wrong["kind"] == "error" and wrong["message"]
    assert {(c["status"], c["reason"]) for c in wrong["calipers"]} == {("rejected", "wrong_polarity")}


def test_a_plane_through_the_camera_gives_pixels_only(client, disc):
    """Camera 0 of the table rig sits on the default plane, where every pixel meets it."""
    line = {"kind": "line", "ax": 40.0, "ay": 52.0, "bx": 40.0, "by": 76.0, "n_calipers": 12}
    objects = [shape | {"fit": {"loss": loss}} for shape in (CIRCLE, line) for loss in ("l2", "huber", "tukey")]
    request = disc | {"calibration_id": calibrate(client), "camera_index": 0, "objects": objects}
    results = ok(client.post("/api/measure", json=request))["objects"]
    assert [r["circle_r"] for r in results[:3]] == pytest.approx([24.0] * 3, abs=0.1)
    for obj in results:
        assert obj["kind"] != "error", obj
        for field in ("circle_cx_mm", "circle_cy_mm", "circle_r_mm", "rms_mm", "n_used_mm"):
            assert obj[field] is None, field


def test_a_camera_or_a_plane_that_cannot_be_used_is_refused(client, disc):
    calibration = calibrate(client)

    def measure(**own):
        body = disc | {"calibration_id": calibration, "camera_index": 1, "objects": [CIRCLE]} | own
        # `json.dumps` writes NaN and Infinity, which the server's parser accepts.
        return client.post("/api/measure", content=json.dumps(body), headers={"content-type": "application/json"})

    assert measure(camera_index=7).status_code == 400
    assert measure(calibration_id="cal-999").status_code == 404
    for plane in (
        {"nz": 0.0}, {"nx": math.nan, "nz": 1.0}, {"nz": math.inf}, {"nz": 1.0, "d": math.nan},
        # Outside float32: the normal would arrive as zero, the offset as infinite.
        {"nz": 1e-50}, {"nz": 1.0, "d": 1e39},
    ):
        answer = measure(plane={"nx": 0.0, "ny": 0.0, "d": 0.0} | plane)
        assert answer.status_code == 400, (plane, answer.text)
        assert answer.json()["detail"] == "plane needs a finite, non-zero normal and a finite offset"


def test_the_length_of_a_normal_does_not_matter(client, disc):
    request = json.loads((FIXTURES / "measure_tilted.json").read_text())["request"] | {
        "image_id": upload(client, "tilted_circle.png"), "model_id": disc["model_id"],
        "calibration_id": calibrate(client, gen._tilted_calibration_json())}
    for length in (2.0, 0.1):
        request["plane"] = {"nx": 0.0, "ny": 0.0, "nz": length, "d": 0.0}
        (circle,) = ok(client.post("/api/measure", json=request))["objects"]
        assert circle["circle_r_mm"] == pytest.approx(gen.TILTED_CIRCLE_RADIUS_MM, abs=0.05)


def _on_a_plane_ahead(points: np.ndarray, used: list[int], config: vm.FitConfig, mm_per_px: float):
    """The pixel fit, and the fit on the plane of a camera that looks straight at it."""
    pixel = vm.fit_circle(points[used], config=config)
    pose = np.eye(4)
    pose[2, 3] = 800.0 * mm_per_px
    camera = vm.CameraModel(vm.PinholeIntrinsics(800.0, 800.0, 200.0, 160.0))
    hits = [SimpleNamespace(x=float(x), y=float(y)) for x, y in points]
    raw = SimpleNamespace(kind="circle", circle=pixel, hits=hits, inliers=used)
    return pixel, fit_on_plane((camera, pose, vm.Plane3.xy()), raw, config)


@pytest.mark.parametrize("mm_per_px", [5.0, 0.0002])
@pytest.mark.parametrize("loss", ["none", "huber", "tukey"])
def test_the_lengths_of_the_fit_settings_are_converted_to_the_plane(loss, mm_per_px):
    """The robust loss must down-weight the same points, and the refinement stop at the same
    place, whatever the millimetres per pixel."""
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    radius = np.full(36, 40.0)
    radius[::5] += 3.0
    radius[3::7] -= 1.5
    points = np.stack([230.0 + radius * np.cos(angles), 180.0 + radius * np.sin(angles)], 1).astype(np.float32)
    config = vm.FitConfig(loss=loss, loss_scale=2.0 if loss == "huber" else 4.0)
    pixel, plane = _on_a_plane_ahead(points, list(range(36)), config, mm_per_px)
    on_plane = [v / mm_per_px for v in (plane.cx, plane.cy, plane.r, plane.rms)]
    assert on_plane == pytest.approx([pixel.cx - 200.0, pixel.cy - 160.0, pixel.r, pixel.rms], abs=0.002)

    if loss == "none":  # an edge that the pixel fit did not use
        points[4] += (25.0, 0.0)
        used = [i for i in range(36) if i != 4]
        pixel, plane = _on_a_plane_ahead(points, used, config, mm_per_px)
        assert plane.rms / mm_per_px == pytest.approx(pixel.rms, abs=0.002)
