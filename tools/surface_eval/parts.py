#!/usr/bin/env python3
"""Good and defective parts under several lights: does a reference learned from good parts beat
the difference to one good part, averaged over every choice of that part?

    python -I tools/surface_eval/parts.py --manifest M --out-dir O --split dev
    python -I tools/surface_eval/parts.py --manifest M --out-dir O --split test    # once

The README says what the manifest holds, what is measured and how it was fixed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import vision_metrology as vm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import FOLDS, auc, has_region, score, split, wilson  # noqa: E402

# The settings chosen on the development parts.
AREA_ONE = 4  # pixels of the smallest region, difference to one part
AREA_LEARNED = 16  # the same, learned reference
FLOOR = 2.0  # grey levels: absolute limit over relative limit
FEW = (3, 5, 10)
BOOTSTRAP = 4000
# The brightness of the whole part tells good from defective better than this in a condition
# whose good and defective parts were recorded differently.
LEVEL_ALONE = 0.8


class Condition:
    """One product under one light, its images laid on the first good development part."""

    def __init__(self, spec: dict, which: str):
        self.name = f"{spec['product']} {spec['light']}"
        self.product = spec["product"]
        self.path = {(p["label"], p["part"]): p["path"] for p in spec["parts"]}
        parts = {label: split(spec["product"], label, [p for k, p in self.path if k == label])
                 for label in ("good", "defective")}
        self.learn = parts["good"][0]
        self.names = {label: parts[label][which == "test"] for label in parts}
        # Teach one rigid body: the disk without what turns against it.
        cx, cy = spec["centre"]
        taught = self.read("good", self.learn[0])
        h, w = taught.shape
        ys, xs = np.mgrid[:h, :w]
        body = np.zeros((h, w), np.uint8)
        cv2.fillPoly(body, [np.array(spec["exclude"], np.int32)], 1)
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        free = cv2.dilate(body, grow) == 0
        distance = np.hypot(xs - cx, ys - cy)
        r = spec["teach_radius"]
        roi = (float(int(cx - r)), float(int(cy - r)), 2.0 * r, 2.0 * r)
        config = vm.ShapeModelConfig(min_contrast=vm.Contrast.raw(spec["contrast"]))
        self.model = vm.ShapeModel(taught, roi, config,
                                   ((distance < r) & free).astype(np.uint8))
        self.matcher = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.3))
        # Everything is compared in a square around the part.
        half = spec["inspect_radius"] + 32
        x0, y0 = round(cx) - half, round(cy) - half
        self.crop = vm.CropSpec((float(x0), float(y0), 2.0 * half, 2.0 * half), 1.0)
        inside = (distance < spec["inspect_radius"]) & free
        self.region = np.zeros((2 * half, 2 * half), np.uint8)
        top, left = max(0, -y0), max(0, -x0)
        cut = inside[max(0, y0): y0 + 2 * half, max(0, x0): x0 + 2 * half]
        self.region[top: top + cut.shape[0], left: left + cut.shape[1]] = cut
        self.cache: dict = {}

    def read(self, label: str, part: str) -> np.ndarray:
        img = cv2.imread(self.path[label, part], cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit("an image of the manifest cannot be read")
        return img

    def aligned(self, label: str, part: str):
        """`(image, mask)` in the taught part's place, or None when the part is not found."""
        if (label, part) not in self.cache:
            img = self.read(label, part)
            found = self.matcher.find(img, self.model)
            out = None
            if found:
                cut, valid = found[0].model_frame_map(self.crop).apply_with_mask(
                    img.astype(np.float32), border_mode="constant")
                out = cut, ((valid > 0) & (self.region > 0)).astype(np.uint8)
            self.cache[label, part] = out
        return self.cache[label, part]

    def reference(self, parts: list[str]) -> vm.ReferenceModel:
        side = self.region.shape[0]
        model = vm.ReferenceModel(side, side)
        for part in parts:
            image = self.aligned("good", part)
            if image is not None:
                model.add(*image)
        return model


def learned_score(reference: vm.ReferenceModel, aligned, fit_light: bool = False) -> float:
    if aligned is None:
        return np.inf
    everything = vm.Limit(0.0, 0.0)
    inspector = vm.SurfaceInspector(reference, vm.InspectConfig(
        bright=everything, dark=everything, min_images=2, fit_light=fit_light))
    image, mask = aligned
    found = inspector.inspect(image, mask)
    unit = np.maximum(FLOOR, np.nan_to_num(reference.spread(), nan=np.inf))
    return score(np.abs(found.deviation) / unit, AREA_LEARNED)


def difference_score(taught, aligned) -> float:
    if aligned is None:
        return np.inf
    (a, ma), (b, mb) = taught, aligned
    return score(np.abs(a - b) * ((ma > 0) & (mb > 0)), AREA_ONE)


def level_score(reference: vm.ReferenceModel, aligned) -> float:
    """How far the whole part is from the reference in brightness: no defect detector."""
    if aligned is None:
        return np.inf
    image, mask = aligned
    return abs(float(np.median((image - reference.mean())[mask > 0])))


def check_inspector(reference, aligned, value: float) -> None:
    """The library's own marks alarm just below the score and not just above it."""
    if aligned is None or not np.isfinite(value) or value <= 0:
        return
    for factor, alarm in ((0.999, True), (1.001, False)):
        limit = vm.Limit(FLOOR * value * factor, value * factor)
        config = vm.InspectConfig(bright=limit, dark=limit, min_images=2)
        mask = vm.SurfaceInspector(reference, config).inspect(*aligned).mask
        assert has_region(mask, AREA_LEARNED) == alarm


def threshold(scores: np.ndarray) -> float:
    """The score that at most one of the good development parts exceeds."""
    return float(np.sort(drop_nan(scores))[-2])


def evaluate(c: Condition, which: str) -> dict:
    """Scores per method, one per part. The baseline `one` has a row per good development part that
    the others were compared with, NaN where that is the part itself."""
    taught = [c.aligned("good", p) for p in c.learn]
    if any(a is None for a in taught):
        sys.exit("a part to compare with was not found")

    def one(images: list) -> np.ndarray:
        with ThreadPoolExecutor(4) as pool:
            rows = pool.map(lambda t: [np.nan if t is a else difference_score(t, a)
                                       for a in images], taught)
            return np.array(list(rows))

    refused = {}

    def light_fitted(reference, aligned) -> float:
        """An image whose light cannot be told is an alarm."""
        try:
            return learned_score(reference, aligned, fit_light=True)
        except ValueError:
            return np.inf

    against = {"learned": learned_score, "level": level_score, "light fitted": light_fitted}
    folded = {m: np.zeros(len(c.learn)) for m in against}
    for f in range(FOLDS):
        rest = c.reference([p for i, p in enumerate(c.learn) if i % FOLDS != f])
        for i, part in enumerate(c.learn):
            if i % FOLDS == f:
                for m, method in against.items():
                    folded[m][i] = method(rest, c.aligned("good", part))
    one_dev = one(taught)
    limits = {"one": np.array([threshold(row) for row in one_dev]),
              **{m: threshold(v) for m, v in folded.items()}}
    full = c.reference(c.learn)
    scores: dict = {}
    for label, names in c.names.items():
        images = [c.aligned(label, p) for p in names]
        s = {m: [method(full, a) for a in images] for m, method in against.items()}
        check_inspector(full, images[0], s["learned"][0])
        for n in FEW:
            few = c.reference(c.learn[:n])
            s[f"first {n}"] = [learned_score(few, a) for a in images]
        scores[label] = {"one": one(images), **{k: np.array(v) for k, v in s.items()}}
        found = np.array([a is not None for a in images])
        scores[label]["found"] = found
        refused[label] = int((np.isinf(scores[label]["light fitted"]) & found).sum())
    if which == "dev":  # a good part is never scored against a reference that saw it
        scores["good"].update(folded)
        refused["good"] = int(np.isinf(folded["light fitted"]).sum())
        for n in FEW:
            scores["good"][f"first {n}"][:n] = np.nan
    return {"name": c.name, "product": c.product, "limits": limits, "scores": scores,
            "refused": refused}


def drop_nan(v: np.ndarray) -> np.ndarray:
    return v[~np.isnan(v)]


class Auc:
    """The AUC of a method in one condition, for any weights of the parts; the mean over the
    rows of the baseline."""

    def __init__(self, result: dict, method: str):
        g, d = (np.atleast_2d(result["scores"][k][method]) for k in ("good", "defective"))
        self.known = (~np.isnan(g)).astype(float)
        with np.errstate(invalid="ignore"):
            self.wins = (d[:, None] > g[:, :, None]) + 0.5 * (d[:, None] == g[:, :, None])

    def rows(self, good: np.ndarray, bad: np.ndarray) -> np.ndarray:
        weight = self.known * good
        return ((self.wins @ bad) * weight).sum(1) / (weight.sum(1) * bad.sum())

    def mean(self, good: np.ndarray, bad: np.ndarray, taught: np.ndarray) -> float:
        rows = self.rows(good, bad)
        return float(rows[0] if len(rows) == 1 else rows @ taught / taught.sum())


def resampled(results: list[dict], value) -> tuple[float, float, float]:
    """`value(weights)` and its 95% interval over good parts, defective parts and the parts of the
    baseline, drawn per product, so that a part's lights stay together."""
    sizes = {r["product"]: (*(len(r["scores"][k]["learned"]) for k in ("good", "defective")),
                            len(r["limits"]["one"])) for r in results}
    rng = np.random.default_rng(0)

    def draw(n: int) -> np.ndarray:
        return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)

    whole = value({p: [np.ones(n) for n in s] for p, s in sizes.items()})
    draws = [value({p: [draw(n) for n in s] for p, s in sizes.items()})
             for _ in range(BOOTSTRAP)]
    return whole, *np.percentile(draws, [2.5, 97.5])


def difference(results: list[dict], a: str, b: str = "one") -> tuple[float, float, float]:
    """The difference in AUC, averaged over the conditions, and its interval."""
    pairs = [(r["product"], Auc(r, a), Auc(r, b)) for r in results]
    return resampled(results, lambda w: float(np.mean(
        [x.mean(*w[p]) - y.mean(*w[p]) for p, x, y in pairs])))


def rate(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"{k}/{n} ({100 * low:.0f}–{100 * high:.0f}%)"


def spread(counts: np.ndarray, n: int) -> str:
    return f"{counts.mean():.1f}/{n} ({counts.min()} to {counts.max()})"


def alarms(r: dict, label: str, method: str) -> np.ndarray:
    """Alarm per part; for the baseline a row per part compared with, False for the part itself."""
    limit = r["limits"][method]
    return r["scores"][label][method] > (limit[:, None] if method == "one" else limit)


def report(results: list[dict], which: str, confounded: set[str]) -> str:
    alike = [r for r in results if r["name"] not in confounded]
    results = alike + [r for r in results if r["name"] in confounded]
    lines = [f"# Surface inspection of parts: {which}", "",
             "Brightness alone tells good from defective development parts in: "
             f"{', '.join(sorted(confounded)) or 'none'}. AUC less that of the difference to one "
             "good part, the mean over every good development part as that one.", "",
             "| Conditions | Method | Difference |", "|---|---|---|"]
    for text, group, methods in [
            ("the others", alike, ["learned", "light fitted", *(f"first {n}" for n in FEW)]),
            ("all", results, ["learned", "light fitted"])]:
        for m in methods:
            d, low, high = difference(group, m)
            lines.append(f"| {text} | {m} | {d:+.3f} ({low:+.3f} to {high:+.3f}) |")
    for r in results:
        for m in ("learned", "light fitted"):
            d, low, high = difference([r], m)
            lines.append(f"| {r['name']} | {m} | {d:+.3f} ({low:+.3f} to {high:+.3f}) |")
    lines += ["", "| Condition | Method | Missed | False alarms | AUC | Limit |", "|---" * 6 + "|"]
    for method in ("one", "learned", "light fitted", "level"):
        for r in results:
            bad, good = (alarms(r, k, method) for k in ("defective", "good"))
            score_of = Auc(r, method)
            if method == "one":
                each = score_of.rows(*(np.ones(b.shape[1]) for b in (good, bad)))
                cells = [spread((~bad).sum(1), bad.shape[1]), spread(good.sum(1), good.shape[1]),
                         f"{each.mean():.3f} ({each.min():.3f} to {each.max():.3f})",
                         f"{np.median(r['limits'][method]):.1f}"]
            else:
                a, low, high = resampled([r], lambda w, r=r, q=score_of: q.mean(*w[r["product"]]))
                cells = [rate(int((~bad).sum()), len(bad)), rate(int(good.sum()), len(good)),
                         f"{a:.3f} ({low:.3f}–{high:.3f})", f"{r['limits'][method]:.1f}"]
            lines.append(f"| {r['name']} | {method} | " + " | ".join(cells) + " |")
    lines += ["", "An alarm under any light of the product:", "",
              "| Product | Method | Missed | False alarms |", "|---|---|---|---|"]
    for product in sorted({r["product"] for r in results}):
        group = [r for r in results if r["product"] == product]
        for method in ("one", "learned", "light fitted"):
            bad, good = (np.any([alarms(r, k, method) for r in group], 0)
                         for k in ("defective", "good"))
            cells = ([spread((~bad).sum(1), bad.shape[1]), spread(good.sum(1), good.shape[1])]
                     if method == "one" else
                     [rate(int((~bad).sum()), len(bad)), rate(int(good.sum()), len(good))])
            lines.append(f"| {product} | {method} | " + " | ".join(cells) + " |")
    lost = sum(int((~r["scores"][k]["found"]).sum()) for r in results for k in r["scores"])
    refused = ", ".join(f"{r['name']} {r['refused']['good']} good and "
                        f"{r['refused']['defective']} defective" for r in results)
    lines += ["", f"Images in which the part was not found: {lost}.",
              f"Images without one light that fits them: {refused}."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / f"parts_{args.split}.md"
    if args.split == "test" and target.exists():
        sys.exit(f"{target} exists: the test parts are scored once")
    results = []
    for spec in json.loads(args.manifest.read_text())["conditions"]:
        results.append(evaluate(Condition(spec, args.split), args.split))
        print("done", results[-1]["name"], flush=True)
    # Which conditions are confounded is decided on development parts, also for the test run.
    kept = args.out_dir / "confounded.json"
    if args.split == "dev":
        kept.write_text(json.dumps([r["name"] for r in results if auc(
            r["scores"]["good"]["level"], r["scores"]["defective"]["level"]) > LEVEL_ALONE]))
    text = report(results, args.split, set(json.loads(kept.read_text())))
    target.write_text(text)
    dump = [{**r, "scores": {k: {m: v.tolist() for m, v in s.items()}
                             for k, s in r["scores"].items()},
             "limits": {m: np.asarray(v).tolist() for m, v in r["limits"].items()}}
            for r in results]
    (args.out_dir / f"parts_{args.split}.json").write_text(json.dumps(dump))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
