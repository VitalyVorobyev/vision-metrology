#!/usr/bin/env python3
"""Write a dataset's dev/test split file, `splits/<id>.json`, from its fetched data.

    python3 tools/datasets/make_split.py damsegment
    python3 tools/datasets/make_split.py hpatches --check   # recompute, compare, write nothing

A split holds IDs only, never data. The rule is fixed and stated in the file, so anyone
with the data reproduces it:
- the IDs are grouped into strata (DamSegment: its difficulty; HPatches: illumination
  or viewpoint; HRF: the subject group; Commons parts: parts or structures; DAGM 2007: the
  class, and good or defective; SpecuRend: the paint tone);
- within a stratum, IDs are ranked by `sha256("<seed>|<id>")`, and the first
  `round(dev_fraction * n)` are dev, the rest test. The fraction is 0.3, and 0 for a dataset
  that only confirms what was chosen on another.

A split is frozen once committed: settings are chosen on dev before test is ever run.
This script therefore refuses to overwrite an existing split file. `--check` recomputes
it from the data and fails on any difference.

Standard library only (Python 3.9+).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
SEED = "vision-metrology-split-v1"
DEV_FRACTION = 0.3


def natural(s: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def damsegment_ids(folder: pathlib.Path) -> dict[str, list[str]]:
    """Images, as `<difficulty>/<stem>`, per difficulty. One image holds several crack
    paths, so the split is by image: paths of one image never straddle dev and test."""
    root = folder / "extracted" / "Damage Segmentaion"
    out = {}
    for diff in ("Easy", "Medium", "Hard"):
        stems = sorted((p.stem for p in (root / diff / "Images").glob("*.jpg")), key=natural)
        out[diff] = [f"{diff}/{s}" for s in stems]
    return out


def hpatches_ids(folder: pathlib.Path) -> dict[str, list[str]]:
    """Sequences, by their folder names, per kind: `i_` illumination, `v_` viewpoint.
    Every pair is drawn within one sequence, so the split is by sequence."""
    root = folder / "extracted" / "hpatches-sequences-release"
    names = sorted(p.name for p in root.iterdir() if p.is_dir())
    return {
        "illumination": [n for n in names if n.startswith("i_")],
        "viewpoint": [n for n in names if n.startswith("v_")],
    }


def hrf_ids(folder: pathlib.Path) -> dict[str, list[str]]:
    """Images, by stem (`01_h`), per group: healthy `_h`, diabetic retinopathy `_dr` and
    glaucoma `_g`. One image yields many cross-sections, so the split is by image."""
    root = folder / "extracted" / "images"
    stems = sorted((p.stem for p in root.iterdir() if p.suffix.lower() == ".jpg"), key=natural)
    return {
        group: [s for s in stems if s.endswith(f"_{suffix}")]
        for group, suffix in (("healthy", "h"), ("diabetic_retinopathy", "dr"), ("glaucoma", "g"))
    }


def commons_ids(folder: pathlib.Path) -> dict[str, list[str]]:
    """Photographs, by stem, per the group that the registry gives each. Every place measured
    in one photograph stays on one side."""
    entries = json.loads((HERE / "registry.json").read_text(encoding="utf-8"))["datasets"]
    files = next(e for e in entries if e["id"] == folder.name)["files"]
    groups = [g for g in ("parts", "structures") if any(f["group"] == g for f in files)]
    return {
        group: sorted(pathlib.Path(f["name"]).stem for f in files if f["group"] == group)
        for group in groups
    }


def dagm_ids(folder: pathlib.Path) -> dict[str, list[str]]:
    """Images, as `Class2/Test/0001`, per class and label. A defective image is one with a file
    in its `Label` folder."""
    out = {}
    for c in (2, 4, 6):
        good, bad = [], []
        for part in ("Train", "Test"):
            root = folder / f"class{c}" / f"Class{c}" / part
            for p in sorted(root.glob("*.PNG")):
                labelled = (root / "Label" / f"{p.stem}_label.PNG").is_file()
                (bad if labelled else good).append(f"Class{c}/{part}/{p.stem}")
        out[f"class{c}_good"], out[f"class{c}_defective"] = good, bad
    return out


def specurend_ids(folder: pathlib.Path) -> dict[str, list[str]]:
    """The images that the patches were cut from, as `dark_0005`, per paint tone. A scratch can
    cross into the next patch of its image, so the split is by image."""
    out: dict[str, set[str]] = {}
    for p in (folder / "extracted" / "scratch" / "images").glob("*.png"):
        _, _, tone, image, _ = p.stem.split("_")
        out.setdefault(tone, set()).add(f"{tone}_{image}")
    return {tone: sorted(out[tone]) for tone in ("deep", "dark", "medium", "soft", "light")}


# How each dataset is listed, its unit, and its dev fraction.
LISTERS = {
    "commons-parts": (commons_ids, "image", DEV_FRACTION),
    "commons-parts-2": (commons_ids, "image", 0.0),
    "dagm-2007": (dagm_ids, "image", DEV_FRACTION),
    "damsegment": (damsegment_ids, "image", DEV_FRACTION),
    "hrf": (hrf_ids, "image", DEV_FRACTION),
    "hpatches": (hpatches_ids, "sequence", DEV_FRACTION),
    "specurend": (specurend_ids, "image", DEV_FRACTION),
}


def rank(ids: list[str]) -> list[str]:
    return sorted(ids, key=lambda i: hashlib.sha256(f"{SEED}|{i}".encode("utf-8")).hexdigest())


def build(dataset: str, strata: dict[str, list[str]], unit: str, dev_fraction: float) -> dict:
    dev: list[str] = []
    test: list[str] = []
    counts = {}
    for name, ids in strata.items():
        if not ids:
            sys.exit(f"{dataset}: stratum '{name}' is empty; is the data extracted?")
        ranked = rank(ids)
        k = round(dev_fraction * len(ranked))
        dev.extend(sorted(ranked[:k], key=natural))
        test.extend(sorted(ranked[k:], key=natural))
        counts[name] = {"dev": k, "test": len(ranked) - k}
    return {
        "dataset": dataset,
        "unit": unit,
        "rule": (
            f"per stratum, rank IDs by sha256('{SEED}|<id>'); the first "
            f"round({dev_fraction} * n) are dev, the rest test"
        ),
        "strata": counts,
        "dev": dev,
        "test": test,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("id", choices=sorted(LISTERS))
    parser.add_argument("--check", action="store_true", help="recompute and compare; write nothing")
    parser.add_argument(
        "--data-root",
        type=pathlib.Path,
        default=REPO / "data",
        help="the folder that holds data/<id>/ (default: data/ in this checkout)",
    )
    args = parser.parse_args()
    lister, unit, dev_fraction = LISTERS[args.id]
    split = build(args.id, lister(args.data_root / args.id), unit, dev_fraction)
    path = HERE / "splits" / f"{args.id}.json"
    text = json.dumps(split, indent=1) + "\n"
    if args.check:
        if not path.is_file():
            sys.exit(f"{path.name}: missing")
        if path.read_text(encoding="utf-8") != text:
            print(f"{path.name}: differs from the split recomputed from the data", file=sys.stderr)
            return 1
        print(f"{path.name}: reproduces ({len(split['dev'])} dev, {len(split['test'])} test)")
        return 0
    if path.exists():
        sys.exit(f"{path.name} exists and is frozen; use --check to compare")
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path.name}: {len(split['dev'])} dev, {len(split['test'])} test, {split['strata']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
