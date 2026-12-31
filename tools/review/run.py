#!/usr/bin/env python3
"""Run review cases with the installed `vision_metrology` and keep the full results.

    python tools/review/run.py                              # every case, named after the version
    python tools/review/run.py --case ID --settings '{"high_thresh": 200}' --name try

To compare two versions, run it from two environments, each with its own `--name`.
"""

from __future__ import annotations

import argparse
import hashlib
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


def compute(case: store.Case, changed: dict, lib: dict) -> dict:
    img = store.checked_image(case)
    settings = settings_of(case, changed)
    x, y, w, h = case.data.get("region") or (0, 0, img.shape[1], img.shape[0])
    inputs = {**case.data.get("inputs", {}), "origin": (x, y),
              "good": [store.grey(p) for p in case.good]}
    result = {"schema": store.RESULT, "case": case.id, "operator": case.data["operator"],
              "library": lib, "date": store.now(), "settings": settings,
              "image": {"sha256": case.data["sha256"], "width": img.shape[1], "height": img.shape[0]}}
    start = time.perf_counter()
    try:
        layers, summary = OPERATORS[case.data["operator"]].run(
            np.ascontiguousarray(img[y:y + h, x:x + w]), settings, inputs)
    except Exception as e:  # a failure of the operator is a result to look at
        return {**result, "error": f"{type(e).__name__}: {e}", "layers": [], "summary": {}}
    took = round((time.perf_counter() - start) * 1000, 1)
    for layer in layers:
        need = {len(v) for v in layer.facts.values()} | {len(layer.items)}
        assert len(need) == 1, f"{layer.id}: one fact per item"
        if (x, y) != (0, 0):
            layer.items = [(np.reshape(p, (-1, 2)) + (x, y)).round(4).ravel().tolist() for p in layer.items]
    return {**result, "ms": took, "layers": [asdict(v) for v in layers], "summary": summary}


def default_name(roots: list[store.Root], lib: dict) -> str:
    """The version and commit, with a number when another build has taken that name."""
    base = "-".join(filter(None, (lib["version"], lib["commit"])))
    for name in (base, *(f"{base}-{i}" for i in range(2, 1000))):
        taken = [m["library"]["sha256"] for r in roots if (m := r.read("runs", name, "manifest.json"))]
        if set(taken) <= {lib["sha256"]}:
            return name
    raise store.ReviewError("too many runs of this version: delete some in runs/")


def make_run(name: str, chosen: list[store.Case], changed: dict, lib: dict) -> int:
    """Run the cases and keep each result in the case's own root. Returns how many failed."""
    failed = 0
    for root in {c.root: None for c in chosen}:
        manifest = root.read("runs", name, "manifest.json") or {"run": name, "library": lib, "cases": {}}
        store.need(manifest["library"]["sha256"] == lib["sha256"],
                   f"the run {name!r} was made with another build of the library: choose another --name")
        for case in (c for c in chosen if c.root == root):
            try:
                result = compute(case, changed, lib)
            except store.ReviewError as e:
                print(f"  not run: {e}", file=sys.stderr)
                failed += 1
                continue
            root.write(result, "runs", name, f"{case.id}.json")
            manifest["cases"][case.id] = {k: result[k] for k in ("settings", "date")}
            failed += "error" in result
            print(f"  {case.id}: {result.get('error') or result['summary']}")
        root.write({**manifest, "date": store.now()}, "runs", name, "manifest.json")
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
        roots, cases = places(args)
        name = args.name or default_name(roots, lib)
        for case_id in args.case or []:
            store.need(case_id in cases, f"no case {case_id!r}")
        chosen = [c for c in cases.values() if not args.case or c.id in args.case]
        failed = make_run(name, chosen, args.settings, lib)
    except store.ReviewError as e:
        sys.exit(str(e))
    print(f"run {name}: {len(chosen)} cases")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
