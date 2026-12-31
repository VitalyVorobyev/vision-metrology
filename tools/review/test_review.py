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
import run
import server
import summarize

REMARK = {"id": "r1", "kind": "box", "x": 20.0, "y": 20.0, "width": 8.0, "height": 6.0,
          "category": "missing", "comment": "a corner", "nearest": {"id": "blob:0", "distance": 0.5},
          "run": "first", "at": "2026-01-01T00:00:00Z"}
SAID = {"verdict": "wrong", "verdict_run": "first", "comment": "", "remarks": [REMARK]}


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
    assert run.default_name([case.root], lib) == "first-2"


def test_feedback_survives_a_restart_and_is_summarized(case, site):
    before = tracked_state()
    assert ask(f"{site}/api/feedback", {"case": "square", "feedback": SAID})[0] == 200
    again = server.Review([case.root], {case.id: case}).state()["feedback"]["square"]
    assert {k: again[k] for k in SAID} == SAID
    assert again["runs"]["first"]["settings"]["min_area"] == 30
    text = summarize.summary({case.id: case})
    assert "missing at (20.0, 20.0) 8.0 x 6.0, nearest blob:0 at 0.5 px: a corner" in text
    assert "run.py --case square --name repro" in text and "1 wrong" in text
    empty = {"verdict": None, "verdict_run": None, "comment": "", "remarks": []}
    assert ask(f"{site}/api/feedback", {"case": "square", "feedback": empty})[0] == 200
    assert case.root.read("feedback", "square.json") is None
    assert tracked_state() == before


def test_run_again_makes_a_new_run_in_the_folder_of_the_case(case, site):
    before = tracked_state()
    status, body = ask(f"{site}/api/rerun", {"case": "square", "settings": {"min_area": 500}})
    name = json.loads(body)["run"]
    assert status == 200 and name.startswith("try-")
    assert case.root.read("runs", name, "square.json")["summary"] == {"blobs": 0}
    said = {**SAID, "verdict_run": name, "remarks": []}
    store.save_feedback(case, said)
    assert """--settings '{"min_area": 500}'""" in summarize.summary({case.id: case})
    assert tracked_state() == before


@pytest.mark.parametrize("change", [
    {"verdict": "fine"}, {"path": "/x"}, {"verdict_run": "nobody"}, {"remarks": [{**REMARK, "category": "ugly"}]},
    {"remarks": [{**REMARK, "run": "../../elsewhere"}]}, {"remarks": [{**REMARK, "width": 0}]}])
def test_bad_feedback_is_refused(case, change):
    with pytest.raises(store.ReviewError):
        store.save_feedback(case, {**SAID, **change})
    assert not (case.root.dir / "feedback").exists()


def test_private_files_stay_in_their_folder(case, tmp_path):
    for name in ("../square.json", "..", "a/b.json", ""):
        with pytest.raises(store.ReviewError):
            case.root.write({}, "feedback", name)
    # A link that leads out is refused as well.
    (case.root.dir / "feedback").symlink_to(tmp_path)
    with pytest.raises(store.ReviewError, match="outside"):
        store.save_feedback(case, SAID)


def test_private_folder_must_be_ignored_by_git(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    root = store.Root(tmp_path / "secret", True)
    with pytest.raises(store.ReviewError, match="not ignored"):
        root.write({}, "cases", "a.json")
    assert not root.dir.exists()
    (tmp_path / ".gitignore").write_text("secret/\n")
    root.write({}, "cases", "a.json")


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
    assert ask(f"{site}/api/feedback", {"case": "square", "feedback": SAID}, Origin="http://evil.example")[0] == 403


def test_the_page_serves_only_its_own_files(tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "secret.js").write_text("")
    (tmp_path / "dist/a.js").write_text("")
    assert server.static_file(tmp_path / "dist", ["a.js"])
    assert server.static_file(tmp_path / "dist", ["..", "secret.js"]) is None
