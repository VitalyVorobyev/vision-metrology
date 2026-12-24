"""`/api/recipes`: what is stored, what is refused, and what a verdict is made of. The numbers
of a run are in the contract fixtures; `lab/frontend/src-tauri/tests/recipes.rs` checks the
desktop app against the same rules (`lab/contract/fixtures/recipe_rules.json`)."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import FIXTURES, calibrate, ok, scenes, teach, upload

import vm_lab.store as store_mod
from vm_lab.inspection import NotMeasured, _feature
from vm_lab.schemas import MeasureObjectIn

RULES = json.loads((FIXTURES / "recipe_rules.json").read_text())


def _upload(client, name: str, pixels) -> str:
    return upload(client, name, scenes.png(pixels))


def _teach(client, image: str, **own) -> str:
    return teach(client, image, **{"roi": scenes.PLATE_ROI, "min_contrast": 0.2, "origin": list(scenes.PLATE_CENTRE)} | own)


@pytest.fixture
def recipe(client):
    """A valid recipe over the taught plate, not stored yet."""
    image = _upload(client, "plate.png", scenes.plates_px([(*scenes.PLATE_CENTRE, 0.0)]))
    return RULES["recipe"] | {"model": {"id": _teach(client, image)}}


def _create(client, recipe) -> dict:
    return ok(client.post("/api/recipes", json=recipe))


def _edited(document: dict, path: str, value) -> dict:
    """`document` with `value` at the dotted `path`; a value of `"$remove"` takes it out."""
    document = copy.deepcopy(document)
    *way, last = [int(p) if p.isdigit() else p for p in path.split(".")]
    node = document
    for key in way:
        node = node[key]
    if value == "$remove":
        del node[last]
    else:
        node[last] = value
    return document


def test_a_recipe_is_stored_changed_and_deleted(client, recipe):
    made = _create(client, recipe)
    assert made["problems"] == []
    assert (made["recipe"]["format"], made["recipe"]["format_version"], made["recipe"]["version"]) == ("vm-lab-recipe", 1, 1)
    url = f"/api/recipes/{made['id']}"

    same = client.put(url, json=recipe).json()
    assert same == made, "saving without a change is not a new version"
    changed = client.put(url, json=recipe | {"parts_per_frame": 2}).json()
    assert changed["recipe"]["version"] == 2
    renamed = client.post(url + "/rename", json={"name": "  other "}).json()
    assert (renamed["recipe"]["name"], renamed["recipe"]["version"]) == ("other", 2)
    copied = client.post(url + "/duplicate").json()
    assert (copied["recipe"]["name"], copied["recipe"]["version"]) == ("other copy", 1)
    assert client.post(url + "/duplicate").json()["recipe"]["name"] == "other copy 2"

    for request in (lambda: client.post("/api/recipes", json=recipe | {"name": "other"}),
                    lambda: client.post(f"/api/recipes/{copied['id']}/rename", json={"name": "other"})):
        assert request().status_code == 409

    listed = client.get("/api/recipes").json()
    assert [r["recipe"]["name"] for r in listed["recipes"]] == ["other", "other copy", "other copy 2"]
    assert client.delete(url).status_code == 200
    assert client.delete(url).status_code == 404
    assert client.put(url, json=recipe).status_code == 404
    assert len(client.get("/api/recipes").json()["recipes"]) == 2


def test_an_exported_recipe_is_imported_again(client, recipe):
    made = _create(client, recipe)
    text = json.dumps(made["recipe"])
    again = client.post("/api/recipes/import", json={"text": text}).json()
    assert again["problems"] == []
    assert again["recipe"] == made["recipe"] | {"name": made["recipe"]["name"] + " 2"}

    # In another lab the same model may have another id, and another model may have this one.
    other_id = _edited(made["recipe"], "model.id", "model-77")
    assert client.post("/api/recipes/import", json={"text": json.dumps(other_id)}).json()["recipe"]["model"] == made["recipe"]["model"]
    other_file = _edited(made["recipe"], "model.sha256", "0" * 64)
    imported = client.post("/api/recipes/import", json={"text": json.dumps(other_file)}).json()
    assert imported["problems"] == ["model model-1 is not the one the recipe was made with"]
    run = client.post(f"/api/recipes/{imported['id']}/run", json={"image_ids": ["img-1"]})
    assert run.status_code == 409 and "not the one" in run.json()["detail"]


def test_a_recipe_says_what_it_is_missing(client, recipe):
    calibration = calibrate(client, scenes.plate_calibration_json())
    recipe |= {"unit": "mm", "calibration": {"id": calibration}}
    made = _create(client, recipe)
    client.delete(f"/api/models/{recipe['model']['id']}")
    client.delete(f"/api/calibration/{calibration}")
    (listed,) = client.get("/api/recipes").json()["recipes"]
    assert listed["problems"] == ["model model-1 is missing", "calibration cal-1 is missing"]
    assert client.post(f"/api/recipes/{made['id']}/run", json={"image_ids": ["img-1"]}).status_code == 409
    assert client.post("/api/recipes", json=recipe | {"name": "new"}).status_code == 404


def test_a_draft_made_with_another_model_or_calibration_is_refused(client, recipe):
    """Both files are replaced behind their ids. What the user chooses again has no hash."""
    calibration = calibrate(client, scenes.plate_calibration_json())
    recipe |= {"unit": "mm", "calibration": {"id": calibration}}
    made = _create(client, recipe)
    url = f"/api/recipes/{made['id']}"
    draft = {key: made["recipe"][key] for key in recipe} | {"parts_per_frame": 2}
    chosen = {"model": recipe["model"], "calibration": recipe["calibration"]}
    for kind, path in (("model", store_mod.store.models["model-1"].path),
                       ("calibration", store_mod.store.calibrations["cal-1"].path)):
        path.write_bytes(path.read_bytes() + b" ")
        rest = {other: chosen[other] for other in chosen if other != kind}
        for response in (client.put(url, json=draft | rest),
                         client.post("/api/recipes", json=draft | rest | {"name": "new"})):
            assert response.status_code == 409, response.text
            assert f"{kind} {recipe[kind]['id']} is not the one the recipe was made with" in response.json()["detail"]
    assert client.get("/api/recipes").json()["recipes"][0]["recipe"] == made["recipe"]
    saved = client.put(url, json=draft | chosen).json()
    assert (saved["problems"], saved["recipe"]["version"]) == ([], 2)


def test_the_id_of_a_deleted_recipe_is_not_given_again(client, recipe):
    """A run in several requests would go on with the other recipe."""
    text = json.dumps(_create(client, recipe)["recipe"])
    ways = (
        lambda: client.post("/api/recipes", json=recipe),
        lambda: client.post("/api/recipes/import", json={"text": text}),
        lambda: client.post("/api/recipes", json=recipe),
    )
    for n, way in enumerate(ways, start=1):
        assert client.delete(f"/api/recipes/recipe-{n}").status_code == 200
        store_mod.store.rehydrate()  # as after a restart
        assert client.get("/api/recipes").json() == {"recipes": [], "unreadable": []}
        assert way().json()["id"] == f"recipe-{n + 1}"
        assert client.post(f"/api/recipes/recipe-{n}/run", json={"image_ids": ["img-1"]}).status_code == 404


def test_a_document_that_breaks_a_rule_is_refused(client, recipe):
    document = _create(client, recipe)["recipe"]
    for rule in RULES["refused"]:
        text = json.dumps(_edited(document, rule["at"], rule["value"]))
        response = client.post("/api/recipes/import", json={"text": text})
        assert response.status_code == 422, (rule, response.text)
        assert rule["says"] in response.json()["detail"], rule
    for text in RULES["not_recipes"]:
        assert client.post("/api/recipes/import", json={"text": text}).status_code == 422, text
    assert len(client.get("/api/recipes").json()["recipes"]) == 1


def _nested(depth: int, before: str) -> str:
    return before + "[" * depth + "]" * depth + "}"


@pytest.mark.parametrize("depth", [200, 990, 1_000_000])
def test_deeply_nested_json_is_refused(client, recipe, depth):
    text = _nested(depth, '{"format": "vm-lab-recipe", "format_version": 1, "name": ')
    url = f"/api/recipes/{_create(client, recipe)['id']}"
    answers = [client.post("/api/recipes/import", json={"text": text})]
    for method, to in (("POST", "/api/recipes"), ("PUT", url), ("POST", url + "/rename"), ("POST", url + "/run")):
        answers.append(client.request(method, to, content=_nested(depth, '{"name": '), headers={"content-type": "application/json"}))
    for answer in answers:
        assert answer.status_code in (400, 422) and isinstance(answer.json()["detail"], str), answer.text[:200]
    assert "nested too deeply" in answers[0].json()["detail"]


def test_text_that_is_not_unicode_is_refused(client, recipe):
    """Half of a surrogate pair is JSON, and cannot be written to a file or sent."""
    made = _create(client, recipe)
    url, half = f"/api/recipes/{made['id']}", "\ud800"
    draft = recipe | {"name": "new"}
    for method, to, body in (
        ("POST", "/api/recipes", draft | {"name": half}),
        ("POST", "/api/recipes", draft | {"model": {"id": half}}),
        ("POST", "/api/recipes", _edited(draft, "objects.0.label", half)),
        ("POST", "/api/recipes", _edited(draft, "dimensions.0.a", half)),
        ("POST", "/api/recipes", draft | {half: 1}),
        ("PUT", url, draft | {"name": half}),
        ("POST", url + "/rename", {"name": half}),
        ("POST", url + "/run", {"image_ids": [half]}),
        ("POST", "/api/recipes/import", {"text": half}),
        ("POST", "/api/recipes/import", {"text": json.dumps(made["recipe"] | {"name": half})}),
        ("POST", "/api/recipes/import", {"text": json.dumps(_edited(made["recipe"], "model.id", half))}),
    ):
        response = client.request(method, to, content=json.dumps(body), headers={"content-type": "application/json"})
        assert response.status_code == 422, (to, body)
        assert "not valid Unicode" in response.json()["detail"]
    assert client.get("/api/recipes").json()["recipes"] == [made]


def test_a_stored_recipe_of_another_version_is_listed_and_kept(client, recipe):
    made = _create(client, recipe)
    path = store_mod.settings.recipes_dir / f"{made['id']}.json"
    newer = path.read_text().replace('"format_version": 1', '"format_version": 2')
    path.write_text(newer)
    listed = client.get("/api/recipes").json()
    assert listed["recipes"] == []
    assert listed["unreadable"] == [{"id": made["id"], "reason": "recipe format 2 is not known; this lab reads format 1"}]
    assert client.post(f"/api/recipes/{made['id']}/run", json={"image_ids": ["img-1"]}).status_code == 422
    assert _create(client, recipe)["id"] == "recipe-2"
    assert path.read_text() == newer


def test_only_recipes_are_reached_by_their_id(client, recipe):
    _create(client, recipe)
    for other in ("recipe-9", "..%2Fmodels%2Fmodel-1", "model-1", "recipe-1.json"):
        assert client.delete(f"/api/recipes/{other}").status_code == 404, other


def _run(client, recipe, pixels, **own) -> dict:
    made = _create(client, recipe)
    image = _upload(client, "frame.png", pixels)
    return ok(client.post(f"/api/recipes/{made['id']}/run", json={"image_ids": [image], **own}))["frames"][0]


def _two(recipe, first: dict, second: dict) -> dict:
    """The recipe with two dimensions of the left hole, 24 px across, with these limits."""
    base = {"kind": "diameter", "a": "left hole", "nominal": 24.0}
    return recipe | {"dimensions": [base | {"name": "one"} | first, base | {"name": "two"} | second]}


PASS, FAIL = {"lower": 23.0, "upper": 25.0}, {"lower": 25.0}
UNCERTAIN = {"lower": 23.0, "upper": 25.0, "k": 1000.0}
UNMEASURED = {"a": "nothing there", "lower": 1.0}


@pytest.mark.parametrize(
    ("first", "second", "verdict"),
    [
        (PASS, PASS, "pass"),
        (PASS, UNCERTAIN, "uncertain"),
        (PASS, UNMEASURED, "uncertain"),
        (UNCERTAIN, FAIL, "fail"),
        (UNMEASURED, FAIL, "fail"),
    ],
)
def test_a_part_is_as_good_as_its_worst_dimension(client, recipe, first, second, verdict):
    nothing = {"kind": "circle", "label": "nothing there", "cx": 160.0, "cy": 120.0, "r": 8.0,
               "caliper_half_len": 3.0, "caliper_half_width": 1.0}
    recipe = _two(recipe | {"objects": [*recipe["objects"], nothing]}, first, second)
    frame = _run(client, recipe, scenes.plates_px([scenes.GOOD_POSE]))
    assert frame["parts"][0]["verdict"] == verdict, frame


def test_parts_are_numbered_from_left_to_right_and_more_than_expected_are_named(client, recipe):
    small = recipe | {"model": {"id": _teach(client, "img-1", roi=[110.0, 100.0, 36.0, 40.0], origin=[128.0, 120.0])}, "parts_per_frame": 2}
    hole = {"kind": "circle", "label": "left hole", "cx": 128.0, "cy": 120.0, "r": 12.0, "caliper_half_len": 5.0, "caliper_half_width": 1.0}
    small = _two(small | {"objects": [hole]}, PASS, PASS)
    poses = [(230.0, 170.0, 0.0), (90.0, 60.0, 0.0)]
    frame = _run(client, small, scenes.plates_px(poses[1:]))
    assert [p["pose"]["x"] for p in frame["parts"]] == pytest.approx([58.0, 122.0], abs=0.2)
    assert frame["warnings"] == []
    # The left one is lower in the image, and with a part of its rim covered it scores less.
    pixels = scenes.plates_px([(90.0, 60.0, -20.0)])
    first, second = _run(client, small | {"name": "turned"}, pixels)["parts"]
    x, y = first["pose"]["x"], first["pose"]["y"]
    assert x < second["pose"]["x"] and y > second["pose"]["y"]
    pixels[int(y) - 14 : int(y) - 6, int(x) - 6 : int(x) + 6] = 128
    first, second = _run(client, small | {"name": "covered"}, pixels)["parts"]
    assert first["pose"]["x"] < second["pose"]["x"]
    frame = _run(client, small | {"name": "crowded"}, scenes.plates_px(poses))
    assert len(frame["parts"]) == 2 and frame["warnings"] == ["more_parts"]
    # Which two of the three were measured is not certain, so neither of them passes.
    assert [d["verdict"] for part in frame["parts"] for d in part["dimensions"]] == ["pass"] * 4
    assert [p["verdict"] for p in frame["parts"]] == ["uncertain", "uncertain"]
    assert {p["reason"] for p in frame["parts"]} == {"the frame holds more parts than the recipe expects"}
    frame = _run(client, _two(small, PASS, FAIL) | {"name": "crowded and bad"}, scenes.plates_px(poses))
    assert [(p["verdict"], p["reason"]) for p in frame["parts"]] == [("fail", None)] * 2
    # A part that is uncertain anyway has the reason too: its other dimensions do not pass either.
    frame = _run(client, _two(small, PASS, UNCERTAIN) | {"name": "crowded and close"}, scenes.plates_px(poses))
    assert {(p["verdict"], p["reason"]) for p in frame["parts"]} == {("uncertain", "the frame holds more parts than the recipe expects")}


def test_an_allowance_widens_the_band_of_uncertain_values(client, recipe):
    """The bore is 24 px and its limit 24.3. At k = 2, an allowance of 0.1 leaves it inside by
    more than twice that, and one of 0.2 does not."""
    limits = {"lower": 23.0, "upper": 24.3}
    recipe = _two(recipe, limits | {"allowance": 0.1}, limits | {"allowance": 0.2})
    pixels = scenes.plates_px([scenes.GOOD_POSE])
    (part,) = _run(client, recipe, pixels)["parts"]
    small, large = part["dimensions"]
    assert [small["verdict"], large["verdict"], part["verdict"]] == ["pass", "uncertain", "uncertain"]
    assert (small["allowance"], large["allowance"]) == (0.1, 0.2)
    assert small["sigma"] == large["sigma"] < 0.05, "the reported deviation is that of the edges alone"

    # Beyond a limit it takes as much to fail.
    above = {"upper": 23.7}
    recipe = _two(recipe, above | {"allowance": 0.1}, above | {"allowance": 0.2}) | {"name": "above"}
    (part,) = _run(client, recipe, pixels)["parts"]
    assert [d["verdict"] for d in part["dimensions"]] == ["fail", "uncertain"]


def test_an_allowance_adds_in_quadrature(client, recipe):
    """As large as the deviation, it widens the band from 2 to 2.8 deviations, not to 4."""
    pixels = scenes.plates_px([scenes.GOOD_POSE])
    bore = _run(client, _two(recipe, PASS, PASS), pixels)["parts"][0]["dimensions"][0]
    limit = {"lower": 23.0, "allowance": bore["sigma"], "k": 2.0}
    near, far = ({"upper": bore["value"] + n * bore["sigma"]} | limit for n in (2.6, 3.0))
    (part,) = _run(client, _two(recipe, near, far) | {"name": "close"}, pixels)["parts"]
    assert [d["verdict"] for d in part["dimensions"]] == ["uncertain", "pass"]


def test_a_fit_that_did_not_converge_is_not_measured():
    obj = MeasureObjectIn(kind="circle", label="bore", n_calipers=12)
    fit = SimpleNamespace(n_used=12, status="converged")
    trace = SimpleNamespace(result=SimpleNamespace(kind="circle", circle=fit))
    assert _feature(obj, trace, None, 0.5) is fit
    fit.status = "not_converged"
    with pytest.raises(NotMeasured, match="bore: the fit did not converge"):
        _feature(obj, trace, None, 0.5)


def test_a_recipe_measures_with_its_own_camera(client):
    """The first camera of the rig sees half the scale of the second, which took the picture."""
    rig = json.loads(scenes.plate_calibration_json())
    one, both = json.dumps(rig), copy.deepcopy(rig)
    for part in ("intrinsic", "extrinsic"):
        both[part] = {"camera0": copy.deepcopy(rig[part]["camera0"]), "camera1": rig[part]["camera0"]}
    for axis in (0, 1):
        both["intrinsic"]["camera0"]["matrix"][axis][axis] *= 2
    recipe = json.loads((FIXTURES / "recipe_mm.json").read_text())["request"]["recipe"]
    pixels = scenes.plate_mm((0.0, 0.0, 0.0))
    recipe |= {"model": {"id": _teach(client, _upload(client, "plate.png", pixels))}}

    def value(calibration: str, camera: int) -> float:
        cal = recipe["calibration"] | {"id": calibrate(client, calibration.encode()), "camera_index": camera}
        frame = _run(client, recipe | {"name": f"{len(calibration)} {camera}", "calibration": cal}, pixels)
        return frame["parts"][0]["dimensions"][0]["value"]

    want = value(one, 0)
    assert value(json.dumps(both), 1) == pytest.approx(want)
    assert value(json.dumps(both), 0) < 0.6 * want


def test_a_recipe_without_an_allowance_is_read_as_one_of_zero(client, recipe):
    """As version 0.5.0 wrote it."""
    made = _create(client, recipe)
    path = store_mod.settings.recipes_dir / f"{made['id']}.json"
    old = json.loads(path.read_text())
    for dimension in old["dimensions"]:
        del dimension["allowance"]
    path.write_text(json.dumps(old))
    assert client.get("/api/recipes").json() == {"recipes": [made], "unreadable": []}
    assert {d["allowance"] for d in made["recipe"]["dimensions"]} == {0.0}


def test_a_result_says_what_each_fit_used(client, recipe):
    frame = _run(client, recipe, scenes.plates_px([scenes.GOOD_POSE]))
    fits = {d["name"]: d["fits"] for d in frame["parts"][0]["dimensions"]}
    assert [f["object"] for f in fits["left bore"]] == ["left hole"]
    assert [f["object"] for f in fits["height"]] == ["top", "bottom"]
    for fit in sum(fits.values(), []):
        assert 0.75 * fit["n_calipers"] <= fit["n_used"] <= fit["n_calipers"] in (12, 16)
        assert 0.0 <= fit["rms"] < 0.1


def test_a_frame_that_cannot_be_read_fails_alone(client, recipe):
    made = _create(client, recipe)
    good = _upload(client, "good.png", scenes.plates_px([scenes.GOOD_POSE]))
    broken = _upload(client, "broken.png", scenes.plates_px([scenes.GOOD_POSE]))
    (store_mod.settings.images_dir / f"{broken}.png").write_bytes(b"no longer a PNG")
    frames = client.post(f"/api/recipes/{made['id']}/run", json={"image_ids": [broken, "img-99", good]}).json()["frames"]
    assert [f["parts"][0]["verdict"] for f in frames] == ["error", "error", "pass"]
    assert frames[1]["error"] == "no such image: img-99"
    assert frames[0]["parts"][0]["dimensions"][0]["reason"] == frames[0]["error"]


@pytest.mark.parametrize(("share", "used"), [(0.55, 11), (0.6, 12), (0.85, 17)])
def test_a_fit_that_uses_exactly_the_least_share_of_calipers_counts(client, recipe, share, used):
    """Of 20 calipers around the hole, all but `used` look at a covered part of its edge."""
    pixels = scenes.plates_px([(*scenes.PLATE_CENTRE, 0.0)])
    y, x = np.mgrid[: pixels.shape[0], : pixels.shape[1]]
    x, y = x - 128.0, y - 120.0
    turn = np.degrees(np.arctan2(y, x)) % 360.0
    covered = (turn > 9.0) & (turn < 9.0 + 18.0 * (20 - used)) & (np.hypot(x, y) < 20.0)
    pixels[covered] = 200
    hole = recipe["objects"][0] | {"n_calipers": 20}
    recipe = _two(recipe | {"objects": [hole, *recipe["objects"][1:]]}, PASS, PASS)
    (part,) = _run(client, recipe | {"min_used": 1.0}, pixels)["parts"]
    assert part["dimensions"][0]["reason"] == f"left hole: the fit used {used} of 20 calipers"
    (part,) = _run(client, recipe | {"name": "exactly", "min_used": share}, pixels)["parts"]
    assert part["verdict"] == "pass", part["dimensions"][0]["reason"]
    (part,) = _run(client, recipe | {"name": "more", "min_used": share + 0.001}, pixels)["parts"]
    assert part["verdict"] == "uncertain"


def test_a_run_of_another_version_is_refused(client, recipe):
    made = _create(client, recipe)
    url = f"/api/recipes/{made['id']}"
    client.put(url, json=recipe | {"min_used": 0.5})
    response = client.post(url + "/run", json={"image_ids": ["img-1"], "version": 1})
    assert response.status_code == 409 and "now version 2" in response.json()["detail"]


def test_a_plane_the_part_does_not_lie_on_gives_no_value(client, recipe):
    """The plane passes through the camera, so no pixel has a place on it."""
    cal = calibrate(client, scenes.plate_calibration_json())
    s, c = scenes.math.sin(scenes.math.radians(12.0)), scenes.math.cos(scenes.math.radians(12.0))
    centre = (0.0, -s * scenes.PLATE_DISTANCE_MM, -c * scenes.PLATE_DISTANCE_MM)
    recipe |= {"unit": "mm", "calibration": {"id": cal, "plane": {"nz": 1.0, "d": -centre[2]}}}
    (part,) = _run(client, recipe, scenes.plates_px([scenes.GOOD_POSE]))["parts"]
    assert part["verdict"] == "uncertain"
    assert {d["verdict"] for d in part["dimensions"]} == {"not_measured"}


def test_a_positive_d_moves_the_plane_against_its_normal(client):
    """`n . X + d = 0`: with the normal along z, d = 5 is z = -5, nearer to this camera."""
    fixture = json.loads((FIXTURES / "recipe_mm.json").read_text())
    image = _upload(client, "plate.png", scenes.plate_mm((0.0, 0.0, 0.0)))
    calibration = calibrate(client, scenes.plate_calibration_json())
    recipe = fixture["request"]["recipe"] | {"model": {"id": _teach(client, image)}}

    def value(d: float) -> float:
        plane = {"nz": 1.0, "d": d}
        made = _create(client, recipe | {"name": f"d {d}", "calibration": {"id": calibration, "plane": plane}})
        run = client.post(f"/api/recipes/{made['id']}/run", json={"image_ids": [image]}).json()
        return run["frames"][0]["parts"][0]["dimensions"][0]["value"]

    assert value(5.0) < value(0.0) < value(-5.0)


def test_the_image_check_of_a_frame(client):
    image = _upload(client, "plate.png", scenes.plates_px([(*scenes.PLATE_CENTRE, 0.0)]))
    check = client.get(f"/api/images/{image}/check").json()
    assert (check["percentile_1"], check["percentile_99"]) == (40.0, 200.0)
    assert client.get("/api/images/img-9/check").status_code == 404
