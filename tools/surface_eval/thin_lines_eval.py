#!/usr/bin/env python3
"""Does a detector of thin lines find what the library's operators miss?

    python -I tools/surface_eval/thin_lines_eval.py tune --data-root data              # about 1 h
    python -I tools/surface_eval/thin_lines_eval.py score --split dev --data-root data
    python -I tools/surface_eval/thin_lines_eval.py score --split test --data-root data    # once

`tune` scores every setting on the development images and prints the best ones. Those that `score`
uses are in `CHOSEN`. The rule is in docs/evidence/surface.md.
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import thin_lines as tl  # noqa: E402
from common import auc  # noqa: E402

AREAS = [("area", a) for a in (8, 16, 32, 64, 128, 256, 512)]
LENGTHS = [("length", n) for n in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)]
GOOD_WITH_A_FIND = 0.05
PIXELS_PER_FALSE_FIND = 400_000
DRAWS = 4000


def strength(image: np.ndarray, method: tuple[str, dict]) -> np.ndarray:
    name, settings = method
    return tl.inner(getattr(tl, name)(image, **settings))


def _scores(job) -> list[float]:
    item, method, selects = job
    return tl.image_scores(strength(tl.load(item)[0], method), selects)


def _finds(job) -> np.ndarray:
    """[threshold, selection, (hit, false finds, share)]"""
    item, method, selects, thresholds = job
    image, mark, ignore = tl.load(item)
    s = strength(image, method)
    line = tl.centre_line(mark) if thresholds is not None and not item.good else np.empty((0, 2), int)
    wide = tl.widen(mark)
    return np.array([tl.finds(s, t, wide, ignore, line, selects) for t in thresholds], np.float32)


def _sample(job) -> np.ndarray:
    item, method = job
    s = strength(tl.load(item)[0], method).ravel()
    return np.sort(s)[:: -max(1, s.size // 4000)]


# --- DAGM: good and defective images ------------------------------------------------------------


def alarm_threshold(good_scores: np.ndarray) -> np.ndarray:
    """The threshold that 5% of the good images exceed; the images are the last axis."""
    s = np.sort(good_scores, axis=-1)[..., ::-1]
    return s[..., int(GOOD_WITH_A_FIND * s.shape[-1])]


def score_images(pool, items, method, selects) -> tuple[np.ndarray, np.ndarray]:
    good, bad = [i for i in items if i.good], [i for i in items if not i.good]
    s = np.array(pool.map(_scores, [(i, method, selects) for i in good + bad], chunksize=4))
    return s[: len(good)], s[len(good) :]


def hits_at(pool, items, method, select, thresholds) -> np.ndarray:
    """[defective image, threshold]"""
    jobs = [(i, method, [select], thresholds) for i in items if not i.good]
    return np.array(pool.map(_finds, jobs, chunksize=2))[:, :, 0, 0]


# --- The other sets: every image has a defect ------------------------------------------------------


def curves(pool, items, method, selects, levels=32):
    """False finds and shares, [unit, threshold, selection], summed over the images of a unit; the
    number of images per unit; and the thresholds."""
    picked = items[:: max(1, len(items) // 60)]
    values = np.sort(np.concatenate(pool.map(_sample, [(i, method) for i in picked])))[::-1]
    values = values[: np.count_nonzero(values > 0)]
    ranks = np.geomspace(max(1, 2e-5 * values.size), 0.25 * values.size, levels).astype(int)
    thresholds = values[np.unique(np.minimum(ranks, values.size - 1))]
    r = np.array(pool.map(_finds, [(i, method, selects, thresholds) for i in items], chunksize=4))
    units = sorted({i.unit for i in items})
    at = np.array([units.index(i.unit) for i in items])
    total = np.zeros((len(units), *r.shape[1:]))
    np.add.at(total, at, r)
    return total[..., 1], total[..., 2], np.bincount(at), thresholds


def share_at_rate(false, share, count, per_image, weights=None) -> np.ndarray:
    """The mean share at the first threshold, from the highest down, with `per_image` false finds per
    image, interpolated. `false` and `share` are [unit, threshold]; `weights` is [draw, unit]."""
    w = np.ones((1, len(count))) if weights is None else weights
    n = w @ count
    f, s = (w @ false) / n[:, None], (w @ share) / n[:, None]
    out = np.empty(len(w))
    for k, (a, b) in enumerate(zip(f, s)):
        over = np.flatnonzero(a > per_image)
        i = over[0] if len(over) else len(a)
        if i == 0:
            out[k] = b[0] * per_image / a[0]
        elif i == len(a):
            out[k] = b[-1]
        else:
            u = (per_image - a[i - 1]) / (a[i] - a[i - 1])
            out[k] = b[i - 1] + u * (b[i] - b[i - 1])
    return out


def share_leads(a, b, count, per_image, rng):
    """The shares of two methods, and the 95% interval of the first less the second. `a` and `b` are
    (false finds, shares), each [unit, threshold]."""
    n = len(count)
    w = rng.multinomial(n, np.full(n, 1 / n), DRAWS).astype(float)
    d = share_at_rate(*a, count, per_image, w) - share_at_rate(*b, count, per_image, w)
    points = [share_at_rate(*m, count, per_image)[0] for m in (a, b)]
    return *points, np.percentile(d, [2.5, 97.5])


def auc_leads(a, b, rng):
    """The same for the AUC. `a` and `b` are (scores of good images, of defective ones)."""
    g, d = len(a[0]), len(a[1])
    wg = rng.multinomial(g, np.full(g, 1 / g), DRAWS) / g
    wd = rng.multinomial(d, np.full(d, 1 / d), DRAWS) / d

    def draws(s):
        m = (s[1][None] > s[0][:, None]) + 0.5 * (s[1][None] == s[0][:, None])
        return np.einsum("ki,ij,kj->k", wg, m, wd, optimize=True)

    return auc(*a), auc(*b), np.percentile(draws(a) - draws(b), [2.5, 97.5])


def hit_leads(a, b, rng):
    """The same for the share of defective images with a hit. `a` and `b` are (scores of good images,
    hits [defective image, k]), at the k-th highest score as the threshold."""
    g, d = len(a[0]), len(a[1])
    wd = rng.multinomial(d, np.full(d, 1 / d), DRAWS) / d
    pick = rng.integers(0, g, (DRAWS, g))

    def draws(scores, hits):
        order = np.sort(scores)[::-1]
        t = alarm_threshold(scores[pick])
        k = np.minimum(np.searchsorted(-order, -t), hits.shape[1] - 1)
        return (wd * hits[:, k].T).sum(1), hits[:, int(GOOD_WITH_A_FIND * g)].mean()

    (da, pa), (db, pb) = draws(*a), draws(*b)
    return pa, pb, np.percentile(da - db, [2.5, 97.5])


def compare(pool, root, dataset, side, chosen, out=None) -> list[str]:
    """Table rows. `chosen` maps a method's label to its settings per metric, the candidate first.
    `out` is a folder for the results per image."""
    data = tl.items(root, dataset, side)
    rows, rng = [], np.random.default_rng(0)
    if dataset.startswith("dagm"):
        bad = [i for i in data if not i.good]
        aucs, hits, limits = {}, {}, {}
        for label, by_metric in chosen.items():
            method, select = by_metric["auc"]
            g, d = score_images(pool, data, method, [select])
            aucs[label] = g[:, 0], d[:, 0]
            method, select = by_metric["found"]
            g, _ = score_images(pool, data, method, [select])
            top = np.sort(g[:, 0])[::-1][: int(0.15 * len(g))]
            hits[label] = g[:, 0], hits_at(pool, bad, method, select, top)
            limits[label] = alarm_threshold(g[:, 0])
        raw = {f"{lab} {m} {k}": x for m, v in (("auc", aucs), ("found", hits))
               for lab, pair in v.items() for k, x in enumerate(pair)}
        metrics = [("AUC", aucs, auc_leads), ("found", hits, hit_leads)]
        results = [(m, lab, fn(v[first], v[lab], rng)) for m, v, fn in metrics
                   for first in [next(iter(v))] for lab in v]
    else:
        per_image = tl.load(data[0])[0].size / PIXELS_PER_FALSE_FIND
        c, limits = {}, {}
        for label, by_metric in chosen.items():
            method, select = by_metric["found"]
            false, share, count, thresholds = curves(pool, data, method, [select])
            c[label] = false[..., 0], share[..., 0]
            over = np.flatnonzero(false[..., 0].sum(0) > per_image * len(data))
            limits[label] = thresholds[over[0] if len(over) else -1]
        raw = {f"{lab} {k}": x for lab, pair in c.items() for k, x in enumerate(pair)}
        first = next(iter(c))
        results = [("found", lab, share_leads(c[first], c[lab], count, per_image, rng)) for lab in c]
    if out is not None:
        np.savez_compressed(out / f"{dataset}_{side}.npz", **raw)
    for metric, label, (a, b, (low, high)) in results:
        limit = f"{limits[label]:.3g}" if metric == "found" else ""
        if label == next(iter(chosen)):
            rows.append(f"| {dataset} | {metric} | {label} | {a:.3f} | | {limit} |")
        else:
            rows.append(f"| {dataset} | {metric} | {label} | {b:.3f} | "
                        f"{a - b:+.3f} ({low:+.3f} to {high:+.3f}) | {limit} |")
    return rows


def grid(name: str, **axes) -> list[tuple[str, dict]]:
    return [(name, dict(zip(axes, v))) for v in itertools.product(*axes.values())]


# What the candidate's user states is its width and the shortest length; the rest is fixed.
FIXED = {"reach": 5, "window": 40, "steps": 8}
GRIDS = {
    "path": (grid("path", width=(4, 6, 8), **{k: (v,) for k, v in FIXED.items()}), LENGTHS),
    "oriented": (grid("oriented", width=(4, 6, 8), reach=(5, 12), window=(40,)), LENGTHS),
    "ridge": (grid("ridge", width=(3, 4, 6, 8, 12)), LENGTHS),
    "local": (
        grid("local", radius=(3, 7, 15, 31, 63), sigma=(0, 1, 2, 3), relative=(False, True)),
        AREAS + LENGTHS,
    ),
    "black_hat": (
        grid("black_hat", radius=(2, 4, 8, 15, 31, 63, 127), sigma=(0, 1, 2, 3, 4)),
        AREAS + LENGTHS,
    ),
}
DATASETS = ("dagm2", "dagm4", "dagm6", "damsegment")


def shares(pool, items, method, selects) -> list[tuple[float, tuple, tuple]]:
    false, share, count, _ = curves(pool, items, method, selects)
    rate = tl.load(items[0])[0].size / PIXELS_PER_FALSE_FIND
    return [(share_at_rate(false[..., k], share[..., k], count, rate)[0], method, s)
            for k, s in enumerate(selects)]


def tune(pool, root, datasets, methods) -> None:
    """DamSegment has many large images: every fourth one picks five settings of a method for the
    rest."""
    for dataset, label in itertools.product(datasets, methods):
        data = tl.items(root, dataset, "dev")
        settings, selects = GRIDS[label]
        found, alarms = {"auc": [], "found": []}, []
        if dataset == "damsegment" and len(settings) > 5:
            best = {i: max(shares(pool, data[::4], m, selects), key=lambda r: r[0])[0]
                    for i, m in enumerate(settings)}
            settings = [settings[i] for i in sorted(best, key=lambda i: -best[i])[:5]]
        for method in settings:
            if dataset == "damsegment":
                found["found"] += shares(pool, data, method, selects)
            else:
                g, d = score_images(pool, data, method, selects)
                limits = alarm_threshold(g.T)
                found["auc"] += [(auc(g[:, k], d[:, k]), method, s) for k, s in enumerate(selects)]
                alarms += [((d[:, k] > limits[k]).mean(), limits[k], method, s)
                           for k, s in enumerate(selects)]
        # An alarm on a defective image need not lie in the mark, so alarms bound hits from above.
        best = 0.0
        for alarm, limit, method, select in sorted(alarms, key=lambda a: -a[0]):
            if alarm < best:
                break
            hit = hits_at(pool, data, method, select, [limit]).mean()
            best = max(best, hit)
            found["found"].append((hit, method, select))
        for metric, results in found.items():
            for value, method, select in sorted(results, key=lambda r: -r[0])[:3]:
                print(f"{dataset} {label} {metric} {value:.3f} {method} {select}", flush=True)


def both(method, select) -> dict:
    return {"auc": (method, select), "found": (method, select)}


def candidate(width: float, length: int) -> dict:
    return both(("path", {"width": width, **FIXED}), ("length", length))


def local(radius, sigma, relative, select) -> dict:
    return both(("local", {"radius": radius, "sigma": sigma, "relative": relative}), select)


def black_hat(radius, sigma, select) -> dict:
    return both(("black_hat", {"radius": radius, "sigma": sigma}), select)


# From `tune`, on development images: one configuration of the candidate for a set, and the best
# setting of each baseline for each metric.
CHOSEN = {
    "dagm2": {
        "candidate": candidate(6, 16),
        "local mean": local(63, 1, False, ("area", 8)),
        "black-hat": black_hat(63, 0, ("area", 16)),
    },
    "dagm4": {
        "candidate": candidate(6, 48),
        "local mean": local(31, 2, True, ("area", 8)),
        "black-hat": {"auc": black_hat(2, 2, ("length", 256))["auc"],
                      "found": black_hat(8, 3, ("length", 256))["found"]},
    },
    "dagm6": {
        "candidate": candidate(8, 96),
        "local mean": local(63, 1, True, ("length", 128)),
        "black-hat": black_hat(127, 0, ("area", 8)),
    },
    "damsegment": {
        "candidate": candidate(8, 128),
        "local mean": local(31, 1, True, ("length", 96)),
        "black-hat": black_hat(4, 3, ("length", 96)),
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("tune", "score"))
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=list(GRIDS), default=list(GRIDS))
    parser.add_argument("--out-dir", type=pathlib.Path, help="keep the results per image here")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        if args.command == "tune":
            tune(pool, args.data_root, args.datasets, args.methods)
            return 0
        print("| Set | Metric | Method | Value | Candidate less this | Threshold |"
              "\n|---|---|---|---|---|---|")
        for dataset in args.datasets:
            print("\n".join(compare(pool, args.data_root, dataset, args.split, CHOSEN[dataset],
                                    args.out_dir)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
