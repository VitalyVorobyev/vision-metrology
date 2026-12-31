#!/usr/bin/env python3
"""Print the feedback: every remark, where it is, and the command that makes the result again.

    python tools/review/summarize.py [--case ID] [--public]
"""

from __future__ import annotations

import argparse
import json
import shlex
from collections import Counter

import cases as store
import run
from operators import OPERATORS


def command(case: store.Case, settings: dict) -> str:
    """The run of a remark again: the case's settings, and those the reviewer had changed."""
    now = {**OPERATORS[case.data["operator"]].defaults, **case.data["settings"]}
    changed = {k: v for k, v in settings.items() if now.get(k, ...) != v}
    parts = ["python", "tools/review/run.py", "--case", case.id, "--name", "repro"]
    return shlex.join(parts + (["--settings", json.dumps(changed)] if changed else []))


def place(remark: dict) -> str:
    at = f"({remark['x']:.1f}, {remark['y']:.1f})"
    return at if remark["kind"] == "pin" else f"{at} {remark['width']:.1f} x {remark['height']:.1f}"


def describe(case: store.Case, f: dict) -> list[str]:
    out = [f"{case.id}  [{f['operator']}]{'  private' if case.root.private else ''}",
           f"  verdict: {f['verdict'] or 'none'}" + (f" (run {f['verdict_run']})" if f["verdict"] else "")]
    if f["image_sha256"] != case.data["sha256"]:
        out.append("  the case has another image now")
    if f["comment"]:
        out.append(f"  comment: {f['comment']}")
    for name, made in f["runs"].items():
        lib = made["library"]
        out.append(f"  run {name}: vision-metrology {lib['version']}{' at ' + lib['commit'] if lib['commit'] else ''}")
        for r in (r for r in f["remarks"] if r["run"] == name):
            near = r.get("nearest")
            out.append(f"    {r.get('category') or '(no category)'} at {place(r)}"
                       + (f", nearest {near['id']} at {near['distance']:.1f} px" if near else "")
                       + (f": {r['comment']}" if r.get("comment") else ""))
        out.append(f"    {command(case, made['settings'])}")
    return out


def summary(cases: dict[str, store.Case]) -> str:
    found = [(c, f) for c in cases.values() if (f := c.root.read("feedback", f"{c.id}.json"))]
    verdicts = Counter(f["verdict"] for _, f in found if f["verdict"])
    kinds = Counter(r.get("category") or "(no category)" for _, f in found for r in f["remarks"])

    def count(c: Counter) -> str:
        return ", ".join(f"{n} {k}" for k, n in c.most_common()) or "none"

    head = [f"{sum(verdicts.values())} of {len(cases)} cases have a verdict: {count(verdicts)}",
            f"{sum(kinds.values())} remarks: {count(kinds)}"]
    return "\n".join(head + [line for c, f in found for line in ("", *describe(c, f))])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    run.add_places(parser)
    parser.add_argument("--case", metavar="ID")
    parser.add_argument("--public", action="store_true", help="leave out the private cases")
    args = parser.parse_args()
    _, cases = run.places(args)
    print(summary({k: c for k, c in cases.items()
                   if args.case in (None, k) and not (args.public and c.root.private)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
