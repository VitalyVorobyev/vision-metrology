"""The review tool on a drawn image: `pytest tools/review -q`."""

import hashlib
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

import cases as store
import operators
import run
import server
import summarize

REMARK = {"id": "r1", "kind": "box", "x": 20.0, "y": 20.0, "width": 8.0, "height": 6.0,
          "category": "missing", "comment": "a corner", "nearest": {"id": "blob:0", "distance": 0.5},
          "run": "first", "at": "2026-01-01T00:00:00Z"}
SAID = {"verdict": "wrong", "verdict_run": "first", "comment": "", "remarks": [REMARK]}
NOTHING = {"verdict": None, "verdict_run": None, "comment": "", "remarks": []}


def private_case(folder: Path, name: str = "square") -> store.Case:
    """A bright square, 20 to 39 px, in a private folder."""
    img = np.full((60, 80), 20, np.uint8)
    img[20:40, 20:40] = 200
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "square.png"
    Image.fromarray(img).save(file)
    raw = {"schema": store.CASE, "id": name, "operator": "blobs", "title": "Square", "image": str(file),
           "sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "region": [10, 10, 50, 50],
           "settings": {"min_area": 30}, "licence": "none", "source": "drawn", "area": [0, 0, 80, 60],
           "question": "Is it one region?"}
    root = store.Root(folder, True)
    root.write(raw, "cases", f"{name}.json")
    return store.parse_case(raw, root, folder)


@pytest.fixture
def case(tmp_path):
    made = private_case(tmp_path / "private")
    assert run.make_run("first", [made], {}, run.library()) == 0
    return made


@pytest.fixture
def site(case):
    """A running server with one private case."""
    review = server.Review([store.Root(store.HERE, False), case.root], {case.id: case})
    s = server.Server(review)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}"
    s.shutdown()
    s.server_close()


def ask(url: str, body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def say(site: str, feedback: dict, base: str | None = None) -> tuple[int, dict]:
    status, body = ask(f"{site}/api/feedback", {"case": "square", "feedback": feedback, "base": base})
    return status, json.loads(body)


def tracked_state() -> set[Path]:
    return {p for d in ("cases", "runs", "feedback") for p in (store.HERE / d).rglob("*")}


def test_result_is_in_the_coordinates_of_the_whole_image(case):
    result = case.root.read("runs", "first", "square.json")
    outline = np.reshape(result["layers"][0]["items"][0], (-1, 2))
    assert outline.min(0).tolist() == [19.5, 19.5] and outline.max(0).tolist() == [39.5, 39.5]
    assert result["settings"]["min_area"] == 30 and result["summary"] == {"blobs": 1}


def test_a_failing_operator_is_kept_as_a_result(case):
    assert run.make_run("bad", [case], {"foreground": "bright", "method": "fixed", "level": -5}, run.library()) == 1
    assert "error" in case.root.read("runs", "bad", "square.json")


def test_a_run_name_belongs_to_one_build(case):
    lib = {"version": "first", "commit": None, "sha256": "0"}
    with pytest.raises(store.ReviewError, match="another build"):
        run.make_run("first", [case], {}, lib)
    assert run.default_name([case], {}, lib) == "first-2"


def test_a_stored_run_never_changes(case, monkeypatch):
    lib = run.library()
    name = run.default_name([case], {}, lib)
    monkeypatch.setattr(sys, "argv", ["run.py", "--private", str(case.root.dir), "--case", "square"])
    assert run.main() == 0
    before = case.root.read("runs", name, "square.json")
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--settings", '{"min_area": 500}'])
    assert run.main() == 0
    assert case.root.read("runs", f"{name}-2", "square.json")["summary"] == {"blobs": 0}
    with pytest.raises(store.ReviewError, match="another result"):
        run.make_run(name, [case], {"min_area": 500}, lib)
    assert run.make_run(name, [case], {}, lib) == 0  # the same again is kept, not made again
    assert case.root.read("runs", name, "square.json") == before


def test_feedback_survives_a_restart_and_is_summarized(case, site):
    before = tracked_state()
    status, saved = say(site, SAID)
    assert status == 200
    again = server.Review([case.root], {case.id: case}).state()["feedback"]["square"]
    assert {k: again[k] for k in SAID} == SAID
    assert again["runs"]["first"]["settings"]["min_area"] == 30
    text = summarize.summary({case.id: case})
    assert "missing at (20.0, 20.0) 8.0 x 6.0, nearest blob:0 at 0.5 px: a corner" in text
    assert "1 wrong" in text
    assert say(site, NOTHING, saved["version"]) == (200, {"version": None})
    assert case.root.read("feedback", "square.json") is None
    assert tracked_state() == before


def test_a_stale_save_changes_nothing(case, site):
    old = say(site, SAID)[1]["version"]
    second = {**SAID, "remarks": [REMARK, {**REMARK, "id": "r2"}]}
    new = say(site, second, old)[1]["version"]
    for sent, base in ((SAID, old), (NOTHING, old), (NOTHING, None)):
        status, body = say(site, sent, base)
        assert status == 409 and body["version"] == new
        assert body["feedback"]["remarks"] == second["remarks"]
    assert case.root.read("feedback", "square.json")["remarks"] == second["remarks"]


def test_a_remark_keeps_the_facts_of_its_run(case):
    """A run that is gone, an image that changed and the first form of the file lose nothing."""
    store.save_feedback(case, SAID, None)
    made = case.root.read("feedback", "square.json")
    first = made["runs"]["first"]
    first_image = first.pop("image_sha256")
    first.pop("recipe")
    case.root.write({**made, "image_sha256": first_image}, "feedback", "square.json")  # the first form
    (case.root.dir / "runs/first/square.json").unlink()
    later = store.Case(case.root, {**case.data, "sha256": "0" * 64}, case.image, ())
    store.save_feedback(later, {**SAID, "comment": "more"}, store.load_feedback(case)[1])
    assert case.root.read("feedback", "square.json")["runs"]["first"] == {**first, "image_sha256": first_image}
    assert "made on another image" in summarize.summary({case.id: later})
    with pytest.raises(store.ReviewError, match="another result"):
        run.make_run("first", [case], {"min_area": 500}, run.library())


def test_a_later_save_does_not_rewrite_the_facts_of_a_run(case):
    version = store.save_feedback(case, SAID, None)
    before = case.root.read("feedback", "square.json")["runs"]
    result = case.root.read("runs", "first", "square.json")
    case.root.write({**result, "date": "2030-01-01T00:00:00+00:00"}, "runs", "first", "square.json")
    store.save_feedback(case, {**SAID, "comment": "more"}, version)
    assert case.root.read("feedback", "square.json")["runs"] == before


def test_run_again_makes_a_new_run_in_the_folder_of_the_case(case, site):
    before = tracked_state()
    status, body = ask(f"{site}/api/rerun", {"case": "square", "settings": {"min_area": 500}})
    name = json.loads(body)["run"]
    assert status == 200 and name.startswith("try-")
    assert case.root.read("runs", name, "square.json")["summary"] == {"blobs": 0}
    said = {**SAID, "verdict_run": name, "remarks": []}
    store.save_feedback(case, said, None)
    assert """--settings '{"min_area": 500}'""" in summarize.summary({case.id: case})
    assert tracked_state() == before


@pytest.mark.parametrize("change", [
    {"verdict": "fine"}, {"path": "/x"}, {"verdict_run": "nobody"}, {"remarks": [{**REMARK, "category": "ugly"}]},
    {"remarks": [{**REMARK, "run": "../../elsewhere"}]}, {"remarks": [{**REMARK, "width": 0}]}])
def test_bad_feedback_is_refused(case, change):
    with pytest.raises(store.ReviewError):
        store.save_feedback(case, {**SAID, **change}, None)
    assert not (case.root.dir / "feedback").exists()


def test_private_files_stay_in_their_folder(case, tmp_path):
    for name in ("../square.json", "..", "a/b.json", ""):
        with pytest.raises(store.ReviewError):
            case.root.write({}, "feedback", name)
    # A link that leads out is refused as well.
    (case.root.dir / "feedback").symlink_to(tmp_path)
    with pytest.raises(store.ReviewError, match="outside"):
        store.save_feedback(case, SAID, None)


@pytest.mark.parametrize("folder", ["cases", "runs", "feedback"])
def test_each_private_folder_must_be_ignored_by_git(tmp_path, folder):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    root = store.Root(tmp_path / "secret", True)
    (tmp_path / ".gitignore").write_text("".join(
        f"secret/{d}/\n" for d in ("cases", "runs", "feedback") if d != folder))
    parts = (folder, "try", "a.json") if folder == "runs" else (folder, "a.json")
    with pytest.raises(store.ReviewError, match="does not ignore"):
        root.write({}, *parts)
    with pytest.raises(store.ReviewError, match="does not ignore"):
        store.check_private_folder(root.dir)
    assert not root.dir.exists()
    (tmp_path / ".gitignore").write_text("secret/\n")
    root.write({}, *parts)
    # Git keeps following a file that was added by force, whatever it ignores.
    subprocess.run(["git", "-C", tmp_path, "add", "-f", root.dir.joinpath(*parts)], check=True)
    with pytest.raises(store.ReviewError, match="git tracks"):
        root.write({}, *parts)


def test_a_failed_write_leaves_the_old_file(case, monkeypatch):
    def fail(*_):
        raise OSError("no space")

    before = case.root.read("cases", "square.json")
    monkeypatch.setattr(store.os, "replace", fail)
    with pytest.raises(OSError, match="no space"):
        case.root.write({"half": 1}, "cases", "square.json")
    assert case.root.read("cases", "square.json") == before
    assert [p.name for p in (case.root.dir / "cases").iterdir()] == ["square.json"]


def test_a_case_id_is_used_once(case, tmp_path):
    other = private_case(tmp_path / "other")
    with pytest.raises(store.ReviewError, match="another case with this id"):
        store.load_cases([case.root, other.root], tmp_path)


def test_a_changed_image_is_refused(case, site):
    Image.fromarray(np.zeros((60, 80), np.uint8)).save(case.image)
    status, body = ask(f"{site}/api/rerun", {"case": "square", "settings": {}})
    assert status == 400 and "the image has changed" in json.loads(body)["error"]
    assert ask(f"{site}/api/case/square/image")[0] == 400
    assert "has changed" in json.loads(ask(f"{site}/api/state")[1])["cases"][0]["problem"]


def test_an_old_library_without_an_operator_fails_for_its_case_only(case, monkeypatch, capsys):
    ribbon = store.Case(case.root, {**case.data, "id": "band", "operator": "ribbon", "settings": {},
                                    "inputs": {"prior": [[0, 0], [9, 9]]}}, case.image, ())
    for n in operators.RIBBON_NAMES:
        monkeypatch.delattr(operators.vm, f"{n}Tracker", raising=False)
    assert run.make_run("old", [ribbon, case], {}, run.library()) == 1
    assert "Tracker" in case.root.read("runs", "old", "band.json")["error"]
    assert case.root.read("runs", "old", "square.json")["summary"] == {"blobs": 1}


def test_every_station_of_a_ribbon_is_drawn():
    """Dark band 20 px wide, cut so that only single stations and one pair have both edges."""
    img = np.full((80, 200), 200, np.uint8)
    img[30:50] = 40
    for x in (30, 60, 120, 150):
        img[:, x - 8:x + 8] = 200
    layers, _ = operators.ribbon(img, {**operators.OPERATORS["ribbon"].defaults, "min_width": 15.0,
                                       "max_width": 25.0, "spacing": 12.0},
                                 {"prior": [[10, 40], [190, 40]], "origin": (0, 0)})
    by = {v.id: v.items for v in layers}
    drawn = sum(len(p) // 2 for k in ("first", "second", "single") for p in by[k])
    assert by["single"] and by["first"] and drawn == 2 * len(by["middle"])


def test_the_command_of_a_remark_names_its_environment(case, tmp_path):
    made = {"settings": case.data["settings"], "library": {"version": "0.5.0", "commit": None}}
    released = summarize.command(case, made, {"--private": "/p", "--data": "/d"})
    assert released == ("uv run --no-project --with vision-metrology==0.5.0 --with pillow python "
                        "tools/review/run.py --case square --private /p")
    made["library"]["commit"] = "abc"
    assert summarize.command(case, made, {}).startswith("uv run --project lab/backend python tools/review/run.py")


def test_a_public_case_cannot_name_other_images():
    for name in ("/tmp/a.png", "docs/assets/sources/../../../a.png", "data/other/a.png", "data/table-set/a.png",
                 "data/dagm-2007/class2/Class2/Test/9999.PNG"):
        with pytest.raises(store.ReviewError):
            store.public_image(name, Path("/data"))


def test_the_tracked_cases_are_valid_and_ask_one_question():
    found = store.load_cases([store.Root(store.HERE, False)], Path("/data"))
    assert found
    for c in found.values():
        run.settings_of(c, {})
        if c.data["image"].startswith("docs/"):
            assert c.image.is_file()


def test_only_this_machine_may_ask(site):
    with pytest.raises(store.ReviewError, match="not this machine only"):
        server.Server(None, host="0.0.0.0")
    assert ask(f"{site}/api/state")[0] == 200
    assert ask(f"{site}/api/state", Host="evil.example")[0] == 403
    assert ask(f"{site}/api/feedback", {"case": "square", "feedback": SAID, "base": None}, Origin="http://evil.example")[0] == 403


def test_the_page_serves_only_its_own_files(tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "secret.js").write_text("")
    (tmp_path / "dist/a.js").write_text("")
    assert server.static_file(tmp_path / "dist", ["a.js"])
    assert server.static_file(tmp_path / "dist", ["..", "secret.js"]) is None
