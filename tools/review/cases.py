"""Cases, runs and feedback on disk: where they live, what they may hold, who may write where.

There are two roots with the same layout, `cases/`, `runs/` and `feedback/`. This folder holds the
public cases. A second one, git-ignored, holds the private cases; nothing about a private case is
written anywhere else.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASE, RESULT, FEEDBACK = ("vm.review.case.v1", "vm.review.result.v1", "vm.review.feedback.v1")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
VERDICTS = ("good", "acceptable", "wrong")
CATEGORIES = ("missing", "false", "wrong place", "broken", "merged", "wrong size or angle",
              "unclear picture")


class ReviewError(ValueError):
    """A case, a result or a remark that this tool must not take."""


def need(condition, message: str) -> None:
    if not condition:
        raise ReviewError(message)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git(*args: str, cwd: Path = REPO) -> str | None:
    out = subprocess.run(["git", "-C", str(cwd), *args], check=False, capture_output=True, text=True,
                         timeout=20)
    return out.stdout.strip() if out.returncode == 0 else None


def main_checkout() -> Path:
    """The checkout that holds `data/` and `tools/private/`, also when this is a worktree."""
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent if common else REPO


def number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def box(v) -> bool:
    return isinstance(v, list) and len(v) == 4 and all(map(number, v)) and v[2] > 0 and v[3] > 0


# ---------------------------------------------------------------------------- roots


@dataclass(frozen=True)
class Root:
    """A folder with `cases/`, `runs/` and `feedback/`."""

    dir: Path
    private: bool

    def path(self, *parts: str) -> Path:
        for p in parts:
            need(NAME.match(p), f"bad file name {p!r}")
        path = self.dir.joinpath(*parts).resolve()
        need(path.is_relative_to(self.dir.resolve()), "refused: the file is outside the case's own folder")
        return path

    def write(self, data: dict, *parts: str) -> None:
        """Replace a JSON file in one step, so that a crash leaves the old one."""
        path = self.path(*parts)
        if self.private:
            check_ignored(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".write.", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, allow_nan=False,
                          indent=None if parts[0] == "runs" and parts[-1] != "manifest.json" else 1)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def read(self, *parts: str) -> dict | None:
        path = self.path(*parts)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def check_ignored(path: Path) -> None:
    """Private files may only go where git cannot pick them up. The temporary file of a write lies
    beside the file, so git must ignore that as well."""
    path = path.resolve()
    if not any((p / ".git").exists() for p in path.parents):
        return
    there = next(p for p in path.parents if p.is_dir())
    for p in (path, path.with_name(".write.probe")):
        need(git("check-ignore", "--no-index", str(p), cwd=there) is not None,
             f"refused: git does not ignore {path.parent.name}/ in the private folder")
    need(git("ls-files", "--", str(path), cwd=there) == "", f"refused: git tracks the private file {path.name}")


def check_private_folder(folder: Path) -> None:
    for parts in (("cases",), ("runs", "probe"), ("feedback",)):
        check_ignored(folder.joinpath(*parts, "probe.json"))


# ---------------------------------------------------------------------------- cases


@dataclass(frozen=True)
class Case:
    root: Root
    data: dict
    image: Path
    good: tuple[Path, ...]

    @property
    def id(self) -> str:
        return self.data["id"]


KEYS = {"schema", "id", "operator", "title", "image", "sha256", "region", "settings", "inputs",
        "licence", "source", "area", "question", "show", "gain"}
OPTIONAL = {"region", "inputs", "show", "gain"}


def in_split(parts: list[str], ids: list[str]) -> bool:
    """Whether an image is one of `ids`, which name it by its file and some of its folders."""
    return any(set(i.split("/")) <= set(parts) for i in ids if i.split("/")[-1] == parts[-1])


def public_image(name: str, data: Path) -> Path:
    """An image that a tracked case may name: a committed source, or a development image of a
    registered data set."""
    parts = Path(name).parts
    need(".." not in parts and not Path(name).is_absolute(), "a public case needs a relative image path")
    if parts[:3] == ("docs", "assets", "sources"):
        return REPO / name
    need(parts[0] == "data" and len(parts) > 2,
         "a public case may only use docs/assets/sources or a registered data set")
    registry = json.loads((REPO / "tools/datasets/registry.json").read_text())["datasets"]
    entry = next((d for d in registry if d["id"] == parts[1] and d["status"] == "verified" and d["split"]), None)
    need(entry, "a public case may only use docs/assets/sources or a registered data set")
    dev = json.loads((REPO / "tools/datasets" / entry["split"]).read_text())["dev"]
    need(in_split([*parts[2:-1], Path(name).stem], dev), f"{name} is not a development image")
    return data.joinpath(*parts[1:])


def parse_case(raw: dict, root: Root, data: Path) -> Case:
    where = f"case {raw.get('id')!r}"
    need(raw.get("schema") == CASE, f"{where}: schema must be {CASE}")
    need(set(raw) <= KEYS and KEYS - OPTIONAL <= set(raw), f"{where}: wrong keys {sorted(KEYS ^ set(raw))}")
    need(isinstance(raw["id"], str) and NAME.match(raw["id"]), f"{where}: bad id")
    for key in ("operator", "title", "image", "sha256", "licence", "source", "question"):
        need(isinstance(raw[key], str) and raw[key].strip(), f"{where}: {key} must be a text")
    need(raw["question"].count("?") == 1, f"{where}: ask one question")
    need(box(raw["area"]), f"{where}: area must be [x, y, width, height]")
    region = raw.get("region")
    need(region is None or box(region) and all(isinstance(v, int) and v >= 0 for v in region),
         f"{where}: region must be whole pixels [x, y, width, height]")
    need(isinstance(raw["settings"], dict), f"{where}: settings must be an object")
    need(number(raw.get("gain", 1)) and raw.get("gain", 1) > 0, f"{where}: gain must be above zero")
    names = [raw["image"], *raw.get("inputs", {}).get("good", [])]
    if root.private:
        paths = [Path(n).expanduser() for n in names]
    else:
        paths = [public_image(n, data) for n in names]
    return Case(root, raw, paths[0], tuple(paths[1:]))


def load_cases(roots: list[Root], data: Path) -> dict[str, Case]:
    cases: dict[str, Case] = {}
    for root in roots:
        for file in sorted((root.dir / "cases").glob("*.json")):
            case = parse_case(json.loads(file.read_text(encoding="utf-8")), root, data)
            need(file.stem == case.id, f"{file.name}: the file name must be the id")
            need(case.id not in cases, f"{file.name}: there is another case with this id")
            cases[case.id] = case
    return cases


def grey(path: Path) -> np.ndarray:
    """The image as the operators get it: one channel, 8 or 16 bits."""
    from PIL import Image

    with Image.open(path) as im:
        if im.mode in ("L", "I;16"):
            return np.array(im)
        need(im.mode in ("RGB", "RGBA", "P", "1"), f"unsupported image mode {im.mode}")
        rgb = np.array(im.convert("RGB"))
    import vision_metrology as vm

    return vm.to_luma(rgb)


def check_image(case: Case) -> None:
    need(all(p.is_file() for p in (case.image, *case.good)), f"{case.id}: an image is not on this machine")
    digest = hashlib.sha256(case.image.read_bytes()).hexdigest()
    need(digest == case.data["sha256"], f"{case.id}: the image has changed since the case was made")


def image_size(path: Path) -> list[int]:
    from PIL import Image

    with Image.open(path) as im:
        return list(im.size)


def png(img: np.ndarray) -> bytes:
    from PIL import Image

    if img.dtype != np.uint8:
        img = (img / max(1, int(img.max())) * 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(img).save(out, "PNG", compress_level=1)
    return out.getvalue()


# ------------------------------------------------------------------------- feedback


def only(obj, keys: set[str], where: str) -> None:
    need(isinstance(obj, dict) and set(obj) <= keys, f"{where}: unknown or missing fields")


def text(v, where: str) -> None:
    need(isinstance(v, str) and len(v) <= 10000, f"{where}: must be a text")


def check_feedback(f: dict) -> None:
    """What the page may send for one case."""
    only(f, {"verdict", "verdict_run", "comment", "remarks"}, "feedback")
    need(f.get("verdict") in (None, *VERDICTS), "verdict: unknown")
    text(f.get("comment", ""), "comment")
    runs = [f["verdict_run"]] if f.get("verdict") else []
    need(isinstance(f.get("remarks"), list) and len(f["remarks"]) <= 2000, "remarks: must be a list")
    seen = set()
    for r in f["remarks"]:
        only(r, {"id", "kind", "x", "y", "width", "height", "category", "comment", "nearest", "run", "at"},
             "remark")
        need(isinstance(r.get("id"), str) and NAME.match(r["id"]) and r["id"] not in seen, "remark: bad id")
        seen.add(r["id"])
        need(number(r.get("x")) and number(r.get("y")), "remark: x and y must be numbers")
        need(r.get("kind") in ("pin", "box"), "remark: must be a pin or a box")
        if r["kind"] == "box":
            need(box([r["x"], r["y"], r.get("width"), r.get("height")]), "remark: a box needs a size")
        need(r.get("category") in (None, *CATEGORIES), "remark: unknown category")
        text(r.get("comment", ""), "remark's comment")
        text(r.get("at", ""), "remark's time")
        near = r.get("nearest")
        if near is not None:
            only(near, {"id", "distance"}, "nearest")
            text(near.get("id"), "nearest")
            need(number(near.get("distance")), "nearest: distance must be a number")
        runs.append(r.get("run"))
    need(all(isinstance(r, str) and NAME.match(r) for r in runs), "a verdict and a remark need their run")


class Stale(ReviewError):
    """The feedback changed since the sender read it."""


def load_feedback(case: Case) -> tuple[dict | None, str | None]:
    """The stored feedback and its version, which another save changes. Both are None without a file."""
    path = case.root.path("feedback", f"{case.id}.json")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, None
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def run_facts(result: dict) -> dict:
    """What feedback keeps of a run, so that the run can be made again after its files are gone."""
    return {**{k: result[k] for k in ("library", "settings", "date")}, "image_sha256": result["image"]["sha256"],
            **({"recipe": result["recipe"]} if "recipe" in result else {})}


def kept_runs(case: Case, old: dict) -> dict:
    """The runs that stored feedback is about. A file of the first form has the image's hash once
    for all runs; it moves to each run, and nothing else of an entry ever changes."""
    out = {}
    for name, facts in old.get("runs", {}).items():
        if "image_sha256" not in facts:
            result = case.root.read("runs", name, f"{case.id}.json")
            same = result is not None and result["date"] == facts["date"]
            facts = {**facts, "image_sha256": result["image"]["sha256"] if same else old["image_sha256"]}
        out[name] = facts
    return out


def save_feedback(case: Case, sent: dict, base: str | None) -> str | None:
    """Store the feedback of one case and return its version. `base` is the version that the sender
    changed; when there is a newer one, nothing is written. Feedback that says nothing removes the file."""
    check_feedback(sent)
    old, version = load_feedback(case)
    if base != version:
        raise Stale("this case was changed in another window")
    if not (sent.get("verdict") or sent.get("comment") or sent["remarks"]):
        case.root.path("feedback", f"{case.id}.json").unlink(missing_ok=True)
        return None
    named = {r["run"] for r in sent["remarks"]} | ({sent["verdict_run"]} if sent.get("verdict") else set())
    known, runs = kept_runs(case, old or {}), {}
    for name in sorted(named):
        result = case.root.read("runs", name, f"{case.id}.json")
        if name in known:
            runs[name] = known[name]
            need(result is None or same_run(runs[name], run_facts(result)),
                 f"the run {name!r} is not the one that the earlier remarks are about")
        else:
            need(result is not None, f"unknown run {name!r}")
            runs[name] = run_facts(result)
    case.root.write({"schema": FEEDBACK, "case": case.id, "operator": case.data["operator"], "saved": now(),
                     "verdict": sent.get("verdict"),
                     "verdict_run": sent["verdict_run"] if sent.get("verdict") else None,
                     "comment": sent.get("comment", ""), "remarks": sent["remarks"], "runs": runs},
                    "feedback", f"{case.id}.json")
    return load_feedback(case)[1]


def same_run(a: dict, b: dict) -> bool:
    """Whether two entries of `run_facts` are one run. Runs without a recipe are from before it was kept."""
    return (a["library"]["sha256"] == b["library"]["sha256"]
            and all(a.get(k) == b.get(k) for k in ("settings", "image_sha256", "recipe")))
