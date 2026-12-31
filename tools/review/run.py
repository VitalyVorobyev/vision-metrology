#!/usr/bin/env python3
"""Run review cases with the installed `vision_metrology` and keep the full results.

    python tools/review/run.py                              # every case, named after the version
    python tools/review/run.py --case ID --settings '{"high_thresh": 200}'

A stored result never changes: other settings get another name. To compare two versions, run it
from two environments.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

import cases as store
from operators import OPERATORS


def library() -> dict:
    """Which build of the library this is. The version alone does not tell a local build apart, so
    a build of this checkout also has the last commit of the Rust code."""
    import vision_metrology as vm

    binary = next(Path(vm.__file__).parent.glob("vision_metrology*.so"), None) or next(
        Path(vm.__file__).parent.glob("*.pyd"))
    local = metadata.distribution("vision-metrology").read_text("direct_url.json") is not None
    commit, when = (store.git("log", "-1", "--format=%h %ct", "--", "crates") or "none 0").split()
    if not local:
        commit = None
    elif binary.stat().st_mtime < int(when):
        print("the installed library is older than the code of this checkout: build it again", file=sys.stderr)
        commit = "old-build"
    elif store.git("status", "--porcelain", "--", "crates"):
        commit += "-modified"
    return {"version": metadata.version("vision-metrology"), "commit": commit,
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}


def settings_of(case: store.Case, changed: dict) -> dict:
    defaults = OPERATORS[case.data["operator"]].defaults
    unknown = (set(case.data["settings"]) | set(changed)) - set(defaults)
    store.need(not unknown, f"{case.id}: no such setting: {', '.join(sorted(unknown))}")
    return {**defaults, **case.data["settings"], **changed}


def recipe(case: store.Case, settings: dict) -> str:
    """What a result depends on besides the library: the case's inputs and the code that draws it."""
    parts = [case.data["operator"], settings, case.data["sha256"], case.data.get("region"), case.data.get("inputs"),
             (store.HERE / "operators.py").read_text(encoding="utf-8")]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def compute(case: store.Case, settings: dict) -> dict:
    """The operator on the case's image, with coordinates of the whole image."""
    img = store.grey(case.image)
    x, y, w, h = case.data.get("region") or (0, 0, img.shape[1], img.shape[0])
    inputs = {**case.data.get("inputs", {}), "origin": (x, y), "good": [store.grey(p) for p in case.good]}
    start = time.perf_counter()
    layers, summary = OPERATORS[case.data["operator"]].run(
        np.ascontiguousarray(img[y:y + h, x:x + w]), settings, inputs)
    took = round((time.perf_counter() - start) * 1000, 1)
    for layer in layers:
        need = {len(v) for v in layer.facts.values()} | {len(layer.items)}
        store.need(len(need) == 1, f"{layer.id}: one fact per item")
        store.need(all(len(p) >= (4 if layer.shape == "lines" else 2) for p in layer.items),
                   f"{layer.id}: a line needs two points, or the page cannot show it")
        if (x, y) != (0, 0):
            layer.items = [(np.reshape(p, (-1, 2)) + (x, y)).round(4).ravel().tolist() for p in layer.items]
    out = {"ms": took, "layers": [asdict(v) for v in layers], "summary": summary}
    json.dumps(out, allow_nan=False)
    return out


def run_case(name: str, case: store.Case, changed: dict, lib: dict) -> dict:
    """Run one case and keep the result. A failure of the operator, for instance because an older
    library lacks it, is a result to look at; a wrong case or a changed image is refused."""
    settings = settings_of(case, changed)
    store.check_image(case)
    width, height = store.image_size(case.image)
    result = {"schema": store.RESULT, "case": case.id, "operator": case.data["operator"], "library": lib,
              "date": store.now(), "settings": settings, "recipe": recipe(case, settings),
              "image": {"sha256": case.data["sha256"], "width": width, "height": height}}
    try:
        result |= compute(case, settings)
    except Exception as e:
        result |= {"error": f"{type(e).__name__}: {e}", "layers": [], "summary": {}}
    manifest = case.root.read("runs", name, "manifest.json") or {"run": name, "library": lib, "cases": {}}
    manifest["cases"][case.id] = {k: result[k] for k in ("settings", "date")}
    case.root.write(result, "runs", name, f"{case.id}.json")
    case.root.write({**manifest, "date": result["date"]}, "runs", name, "manifest.json")
    return result


def recorded(name: str, case: store.Case) -> list[dict]:
    """What is known of a run of this case: its result, and what feedback has kept of it."""
    result = case.root.read("runs", name, f"{case.id}.json")
    feedback, _ = store.load_feedback(case)
    kept = store.kept_runs(case, feedback or {}).get(name)
    return ([store.run_facts(result)] if result else []) + ([kept] if kept else [])


def conflict(name: str, chosen: list[store.Case], changed: dict, lib: dict) -> str | None:
    """Why these cases cannot join a run of this name. A stored run never changes."""
    for case in chosen:
        manifest = case.root.read("runs", name, "manifest.json")
        if manifest and manifest["library"]["sha256"] != lib["sha256"]:
            return f"the run {name!r} was made with another build of the library"
        settings = settings_of(case, changed)
        new = {"library": lib, "settings": settings, "image_sha256": case.data["sha256"],
               "recipe": recipe(case, settings)}
        if not all(store.same_run(new, old) for old in recorded(name, case)):
            return f"the run {name!r} has another result for {case.id}"
    return None


def default_name(chosen: list[store.Case], changed: dict, lib: dict) -> str:
    """The version and commit, with a number when that name is taken by something else."""
    base = "-".join(filter(None, (lib["version"], lib["commit"])))
    names = itertools.chain([base], (f"{base}-{i}" for i in itertools.count(2)))
    return next(n for n in names if conflict(n, chosen, changed, lib) is None)


def make_run(name: str, chosen: list[store.Case], changed: dict, lib: dict) -> int:
    """Run the cases that the run does not have yet. Returns how many failed."""
    problem = conflict(name, chosen, changed, lib)
    store.need(problem is None, f"{problem}: choose another --name, or leave it out")
    failed = 0
    for case in chosen:
        result = case.root.read("runs", name, f"{case.id}.json")
        note = " (kept from before)" if result else ""
        try:
            result = result or run_case(name, case, changed, lib)
        except store.ReviewError as e:
            print(f"  not run: {e}", file=sys.stderr)
            failed += 1
            continue
        failed += "error" in result
        print(f"  {case.id}: {result.get('error') or result['summary']}{note}")
    return failed


def add_places(parser: argparse.ArgumentParser) -> None:
    main = store.main_checkout()
    parser.add_argument("--private", type=Path, default=main / "tools/private/review-cases", metavar="DIR",
                        help="folder of the private cases, their runs and their feedback")
    parser.add_argument("--data", type=Path, default=main / "data", metavar="DIR",
                        help="folder of the public data sets")


def places(args) -> tuple[list[store.Root], dict[str, store.Case]]:
    roots = [store.Root(store.HERE, False)]
    if args.private.is_dir():
        store.check_private_folder(args.private)
        roots.append(store.Root(args.private.resolve(), True))
    return roots, store.load_cases(roots, args.data.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_places(parser)
    parser.add_argument("--case", action="append", metavar="ID", help="only this case; may be repeated")
    parser.add_argument("--name", help="name of the run (default: the library's version and commit)")
    parser.add_argument("--settings", type=json.loads, default={}, metavar="JSON", help="settings to change")
    args = parser.parse_args()
    lib = library()
    try:
        _, cases = places(args)
        for case_id in args.case or []:
            store.need(case_id in cases, f"no case {case_id!r}")
        chosen = [c for c in cases.values() if not args.case or c.id in args.case]
        name = args.name or default_name(chosen, args.settings, lib)
        failed = make_run(name, chosen, args.settings, lib)
    except store.ReviewError as e:
        sys.exit(str(e))
    print(f"run {name}: {len(chosen)} cases")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
