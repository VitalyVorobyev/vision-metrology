r"""When should the ribbon tracker's loop stop, and does stopping early cost anything?

The rule under test ends the loop as `Converged` after the first pass that applied its
step in full and whose rms correction is below `max(tol_px, tol_rel * residual rms)`, both
of that pass. This script compares values of both on DamSegment cracks.

A run capped at `k` passes is the first `k` passes of a longer one, so every rule is read
from the same calls: each prior is tracked with 1, 2, ... `--passes` passes and no early
stop, and a rule's result is the curve after the pass at which it holds.

Per call, for the pass at which a rule stops:
- **difference**: rms, over the stations, of their distance to the curve the same call
  has after all passes;
- **scatter**: the stopping pass's residual rms, the spread of the stations' observed
  centres about the solved curve;
- **locked**: `report.py`'s test, at least 90% of the stations on the crack.

The decision rule, for the priors within the reach and for each pairing on its own:
1. of the calls that stop as `Converged` before the last pass, at least 95% have a
   difference below a quarter of their scatter. A call that stops at the last pass is its
   own reference, so it is left out;
2. over all calls, the lock rate is at most one point below that of running all passes;
3. the largest `tol_rel` that passes both with both pairings is taken, with the largest
   `tol_px` it passes with. Larger ones stop no later, so they run the fewest passes.

Intervals are 90% bootstrap intervals over images. `Converged` against a correct lock is
reported for the same calls, and for the priors beyond the reach.

    python -I tools/ribbon_eval/stop_rule.py --data-dir data/damsegment/extracted --split dev \
        --tol-px 0.01 0.02 0.03 0.05

It needs `paths.py`'s and `priors.py`'s outputs, and writes `<name>_<pairing>.npz`,
`<name>.md` and `<name>.json` to the output directory (`stop_rule` by default).
`--report-only` rebuilds the report from the arrays.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import pathlib
import sys
import time

# Isolated mode (-I) leaves the script's own directory off sys.path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import common  # noqa: E402

PAIRINGS = ("per_station", "coupled")
TOL_PX = 0.05
TOL_RELS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
#: The decision rule.
SCATTER_FRACTION = 0.25
WITHIN_SHARE = 0.95
LOCK_LOSS = 0.01

LOCK_FRACTION = 0.9
DRAWS = 1000


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
def trackers(lo: float, hi: float, pairing: str, args: argparse.Namespace) -> list:
    """One tracker per pass count, `run_tracker.py`'s config, never stopping early."""
    import vision_metrology as vm

    out = []
    for k in range(1, args.passes + 1):
        cfg = common.ribbon_config("dark", lo, hi, args)
        tuning = cfg.tuning
        tuning.passes = k
        tuning.tol = 1e-30
        cfg.tuning = tuning
        if pairing == "coupled":
            cfg.pairing = vm.RibbonCoupling()
        out.append(vm.RibbonTracker(cfg))
    return out


def on_crack(points: np.ndarray, ref: np.ndarray, ref_w: np.ndarray, slack: float) -> float:
    """The fraction of `points` on the crack, `report.py`'s test."""
    d, s, _ = common.project(points, ref)
    on = d <= 0.5 * np.interp(s, common.arc_length(ref), ref_w) + slack
    return float(np.mean(on)) if on.size >= 3 else 0.0


def track_image(job: tuple) -> dict[str, list]:
    """Every call of one image: per-call labels, and per-pass arrays."""
    import priors as priors_mod
    import report as report_mod
    import run_tracker

    root, out_dir, rel, group, specs, pairing, args = job
    doc = common.read_json(out_dir / "paths" / rel)
    refs = {p["id"]: p for p in doc["paths"]}
    img = common.load_gray(root / doc["image"])
    n = args.passes
    out: dict[str, list] = {k: [] for k in FIELDS}
    for e in group:
        ref = np.asarray(refs[e["id"]]["points"], dtype=np.float64)
        ref_w = np.asarray(refs[e["id"]]["width"], dtype=np.float64)
        tr = trackers(*run_tracker.width_range(e["width_median"], args), pairing, args)
        for spec in specs[e["id"]]:
            if spec["kind"] == "none":
                continue
            prior = priors_mod.build_prior(ref, spec)
            ribbons = [t.track(img, prior) for t in tr]
            curves = [np.asarray(b.centerline, dtype=np.float64) for b in ribbons]
            solves = [p.solve for p in ribbons[-1].passes]
            solves += [None] * (n - len(solves))

            def per_pass(key: str) -> list[float]:
                return [np.nan if s is None else float(getattr(s, key)) for s in solves]

            out["image"].append(f"{e['difficulty']}/{e['stem']}")
            out["difficulty"].append(e["difficulty"])
            out["prior"].append(f"{spec['kind']} {spec['magnitude']:g}")
            out["in_reach"].append(report_mod.in_reach(spec, args.reach))
            out["correction_rms"].append(per_pass("correction_rms"))
            out["correction_max"].append(per_pass("correction_max"))
            out["residual_rms"].append(per_pass("residual_rms"))
            out["step_scale"].append(per_pass("step_scale"))
            out["on"].append([on_crack(c, ref, ref_w, report_mod.ON_SLACK_PX) for c in curves])
            out["difference"].append(
                [float(np.sqrt(np.mean(common.project(c, curves[-1])[0] ** 2))) for c in curves]
            )
            out["support"].append([float(b.support) for b in ribbons])
    return out


FIELDS = (
    "image", "difficulty", "prior", "in_reach", "correction_rms", "correction_max", "residual_rms",
    "step_scale", "on", "difference", "support",
)  # fmt: skip


def run(args: argparse.Namespace, out_dir: pathlib.Path, pairing: str) -> dict[str, np.ndarray]:
    root = common.dataset_root(args.data_dir)
    index = common.read_json(out_dir / "paths" / "index.json")
    keep = common.split_stems(args.split)
    if keep is not None:
        index = dict(index, paths=[e for e in index["paths"] if f"{e['difficulty']}/{e['stem']}" in keep])
    specs = common.read_json(out_dir / "priors.json")["priors"]
    entries = common.select_paths(index, args.max_paths)
    jobs = [
        (root, out_dir, rel, g, {e["id"]: specs[e["id"]] for e in g}, pairing, args)
        for rel, g in common.by_image(entries).items()
    ]
    t0 = time.perf_counter()
    rows: dict[str, list] = {k: [] for k in FIELDS}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for got in pool.imap(track_image, jobs):
            for k in FIELDS:
                rows[k].extend(got[k])
    print(f"{pairing}: {len(entries)} paths, {len(rows['image'])} calls, {time.perf_counter() - t0:.0f} s", flush=True)
    return {k: np.array(v) for k, v in rows.items()}


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------
def holds(d: dict, tol_px: float, tol_rel: float | None) -> np.ndarray:
    """Per call and pass, whether the rule holds. `tol_rel` `None` is the largest
    correction below `tol_px`."""
    full = d["step_scale"] >= 1.0  # False at an unsolved pass, NaN
    if tol_rel is None:
        return full & (d["correction_max"] < tol_px)
    return full & (d["correction_rms"] < np.maximum(tol_px, tol_rel * d["residual_rms"]))


def bootstrap(image: np.ndarray, num: np.ndarray, den: np.ndarray, key: str) -> list[float]:
    """A 90% interval of `sum(num) / sum(den)`, resampling images."""
    _, at = np.unique(image, return_inverse=True)
    a, b = np.bincount(at, num.astype(float)), np.bincount(at, den.astype(float))
    draws = common.rng_for("stop-rule", key).integers(len(a), size=(DRAWS, len(a)))
    den_s = b[draws].sum(axis=1)
    v = a[draws].sum(axis=1)[den_s > 0] / den_s[den_s > 0]
    return [float(x) for x in np.quantile(v, [0.05, 0.95])] if len(v) else [float("nan")] * 2


def gap(image: np.ndarray, x: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """The share of `a` where `x` holds minus that of `b`, with its 90% interval."""
    if not a.any() or not b.any():
        return {"n": 0, "value": float("nan"), "interval": [float("nan")] * 2}
    _, at = np.unique(image, return_inverse=True)
    xa, na, xb, nb = (np.bincount(at, m.astype(float)) for m in (x & a, a, x & b, b))
    draws = common.rng_for("stop-rule", "gap").integers(len(xa), size=(DRAWS, len(xa)))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = xa[draws].sum(1) / na[draws].sum(1) - xb[draws].sum(1) / nb[draws].sum(1)
    return {
        "n": int(a.sum() + b.sum()),
        "value": float(x[a].mean() - x[b].mean()),
        "interval": [float(q) for q in np.nanquantile(v, [0.05, 0.95])],
    }


def rate(image: np.ndarray, x: np.ndarray, of: np.ndarray, key: str) -> dict:
    """The share of the calls `of` where `x` holds, with its interval."""
    n = int(of.sum())
    return {
        "n": n,
        "value": float(x[of].mean()) if n else float("nan"),
        "interval": bootstrap(image, x & of, of, key),
    }


def evaluate(d: dict, budget: int, tol_px: float, tol_rel: float | None) -> dict:
    """One rule with at most `budget` passes, over the calls of `d`."""
    n = len(d["image"])
    h = holds(d, tol_px, tol_rel)[:, :budget]
    converged = h.any(axis=1)
    # An unsolved pass ends the loop with the curve where it was, so a later pass's record
    # is that same curve.
    stop = np.where(converged, h.argmax(axis=1), budget - 1)
    row = np.arange(n)
    locked = d["on"] >= LOCK_FRACTION
    lock, lock_all = locked[row, stop], locked[:, budget - 1]
    ratio = d["difference"][row, stop] / d["residual_rms"][row, stop]
    early = converged & (stop < d["on"].shape[1] - 1)
    img = d["image"]
    solved = np.isfinite(d["residual_rms"][:, :budget])
    limit = ~converged & solved.all(axis=1)
    delta = lock.astype(float) - lock_all.astype(float)
    return {
        "tol_px": tol_px,
        "tol_rel": tol_rel,
        "budget": budget,
        "calls": n,
        "images": int(len(np.unique(img))),
        "converged": rate(img, converged, np.ones(n, bool), "converged"),
        "too_few_valid": float(np.mean(~converged & ~limit)),
        "passes_mean": float(np.mean(np.where(converged, stop + 1, solved.sum(axis=1)))),
        "within": rate(img, ratio < SCATTER_FRACTION, early, "within"),
        "ratio_median": float(np.median(ratio[early])) if early.any() else float("nan"),
        "ratio_p95": float(np.quantile(ratio[early], 0.95)) if early.any() else float("nan"),
        "difference_px_p95": float(np.quantile(d["difference"][row, stop][early], 0.95)) if early.any() else float("nan"),
        "locked": float(lock.mean()),
        "locked_all_passes": float(lock_all.mean()),
        "lock_change": float(delta.mean()),
        "lock_change_interval": bootstrap(img, delta, np.ones(n), "lock"),
        "lock_if_converged": rate(img, lock, converged, "lock|converged"),
        "lock_if_limit": rate(img, lock, limit, "lock|limit"),
        "lock_gap": gap(img, lock, converged, limit),
        "converged_if_not_locked": rate(img, converged, ~lock, "converged|bad"),
        "converged_if_locked": rate(img, converged, lock, "converged|good"),
        "silent": rate(
            img, d["support"][row, stop] >= 0.5, converged & ~lock, "support|converged, bad"
        ),
    }


def passes_ok(r: dict) -> bool:
    return r["within"]["value"] >= WITHIN_SHARE and r["lock_change"] >= -LOCK_LOSS


def subset(d: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in d.items()}


def analyse(data: dict[str, dict], args: argparse.Namespace) -> dict:
    rep: dict = {"split": args.split, "passes": args.passes, "pairings": {}}
    rules = [(TOL_PX, None), *((px, rel) for px in args.tol_px for rel in args.tol_rel)]
    for pairing, d in data.items():
        near, far = subset(d, d["in_reach"]), subset(d, ~d["in_reach"])
        rep["pairings"][pairing] = {
            "in_reach": [evaluate(near, args.passes, *r) for r in rules],
            "default_budget": [evaluate(near, min(3, args.passes), *r) for r in rules],
            "beyond_reach": [evaluate(far, args.passes, *r) for r in rules],
            "by_difficulty": {
                s: [evaluate(subset(near, near["difficulty"] == s), args.passes, *r) for r in rules]
                for s in common.DIFFICULTIES
            },
            "by_pass": [
                {
                    "correction_rms": float(np.nanmedian(near["correction_rms"][:, k])),
                    "residual_rms": float(np.nanmedian(near["residual_rms"][:, k])),
                    "difference": float(np.median(near["difference"][:, k])),
                    "within": float(np.mean(near["difference"][:, k] < SCATTER_FRACTION * near["residual_rms"][:, k])),
                    "locked": float(np.mean(near["on"][:, k] >= LOCK_FRACTION)),
                }
                for k in range(args.passes)
            ],
        }
    ok = [
        (rel, px) for i, (px, rel) in enumerate(rules)
        if rel is not None and all(passes_ok(p["in_reach"][i]) for p in rep["pairings"].values())
    ]  # fmt: skip
    rep["choice"] = dict(zip(("tol_rel", "tol_px"), max(ok))) if ok else None
    return rep


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
def pct(r: dict) -> str:
    if not r["n"]:
        return "–"
    return f"{100 * r['value']:.1f}% ({100 * r['interval'][0]:.1f}–{100 * r['interval'][1]:.1f})"


def points(r: dict) -> str:
    if not r["n"]:
        return "–"
    return f"{100 * r['value']:+.1f} ({100 * r['interval'][0]:+.1f} to {100 * r['interval'][1]:+.1f}) points"


def name(r: dict) -> str:
    if r["tol_rel"] is None:
        return f"largest correction < {r['tol_px']:g} px"
    return f"{r['tol_px']:g} px, tol_rel {r['tol_rel']:g}"


def table(rs: list[dict]) -> list[str]:
    out = [
        "| Rule | Converged | Mean passes | Within a quarter of the scatter | Difference / scatter, median / p95 | "
        "Locked | Change against all passes, points | Passes the decision rule |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rs:
        lo, hi = (100 * v for v in r["lock_change_interval"])
        out.append(
            f"| {name(r)} | {pct(r['converged'])} | {r['passes_mean']:.2f} | {pct(r['within'])}, n {r['within']['n']} | "
            f"{r['ratio_median']:.3f} / {r['ratio_p95']:.3f} | {100 * r['locked']:.1f}% | "
            f"{100 * r['lock_change']:+.2f} ({lo:+.2f} to {hi:+.2f}) | {'yes' if passes_ok(r) else 'no'} |"
        )
    return [*out, ""]


def lock_table(rs: list[dict]) -> list[str]:
    out = [
        "| Rule | Locked, of Converged | Locked, of PassLimit | The first minus the second | Converged, of locked | Converged, of not locked | "
        "Support ≥ 0.5, of Converged and not locked |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rs:
        keys = ("lock_if_converged", "lock_if_limit", "lock_gap", "converged_if_locked", "converged_if_not_locked", "silent")
        out.append(f"| {name(r)} | " + " | ".join(points(r[k]) if k == "lock_gap" else f"{pct(r[k])}, n {r[k]['n']}" for k in keys) + " |")
    return [*out, ""]


def markdown(rep: dict) -> str:
    out = ["# When the tracking loop stops, on DamSegment cracks", "", f"Split: {rep['split']}. "
           f"The rule that passes with every pairing: {rep['choice'] or 'none'}.", ""]  # fmt: skip
    for pairing, p in rep["pairings"].items():
        r = p["in_reach"][0]
        out += [f"## {pairing}", "", f"{r['calls']} calls within the reach, on {r['images']} images.", ""]
        out += [f"### Up to {rep['passes']} passes", "", *table(p["in_reach"])]
        out += ["### Up to 3 passes", "", *table(p["default_budget"])]
        for s, rs in p["by_difficulty"].items():
            out += [f"### {s}, up to {rep['passes']} passes", "", *table(rs)]
        out += ["### After each pass", "", "| Pass | Median correction rms, px | Median residual rms, px | "
                "Median difference, px | Within a quarter of the scatter | Locked |", "|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        out += [
            f"| {k + 1} | {b['correction_rms']:.3f} | {b['residual_rms']:.3f} | {b['difference']:.3f} | "
            f"{b['within']:.0%} | {b['locked']:.1%} |"
            for k, b in enumerate(p["by_pass"])
        ]
        out += ["", f"### Converged and locked, up to {rep['passes']} passes", "", *lock_table(p["in_reach"])]
        out += ["### Converged and locked, up to 3 passes", "", *lock_table(p["default_budget"])]
        out += [f"### Converged and locked, priors beyond the reach ({p['beyond_reach'][0]['calls']} calls)", ""]
        out += lock_table(p["beyond_reach"])
    return "\n".join(out)


def main() -> None:
    parser = common.add_tracker_args(
        common.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    )
    parser.add_argument("--split", choices=("all", "dev", "test"), default="dev", help="registered split (default dev)")
    parser.add_argument("--max-paths", type=int, default=300, help="seeded subset per difficulty (default 300)")
    parser.add_argument("--passes", type=int, default=10, help="passes run in full (default 10)")
    parser.add_argument("--pairing", nargs="+", choices=PAIRINGS, default=list(PAIRINGS), help="default both")
    parser.add_argument(
        "--tol-px", type=float, nargs="+", default=[TOL_PX], help=f"the absolute tolerances compared (default {TOL_PX:g})"
    )
    parser.add_argument("--tol-rel", type=float, nargs="+", default=list(TOL_RELS), help="the fractions compared")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="stop_rule", help="report file name (default stop_rule)")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the saved arrays")
    parser.add_argument("--width-lo", type=float, default=0.25, help="as run_tracker.py (default 0.25)")
    parser.add_argument("--width-hi", type=float, default=2.0, help="as run_tracker.py (default 2)")
    parser.add_argument("--width-floor", type=float, default=2.0, help="as run_tracker.py (default 2)")
    args = parser.parse_args()
    out_dir = common.resolve_out_dir(args)

    data = {}
    for pairing in args.pairing:
        npz = out_dir / f"{args.name}_{pairing}.npz"
        if not args.report_only:
            np.savez_compressed(npz, **run(args, out_dir, pairing))
        with np.load(npz, allow_pickle=False) as z:
            data[pairing] = {k: z[k] for k in z.files}
    rep = analyse(data, args)
    common.write_json(out_dir / f"{args.name}.json", rep)
    (out_dir / f"{args.name}.md").write_text(markdown(rep), encoding="utf-8")
    print(f"wrote {out_dir / f'{args.name}.md'}; the choice: {rep['choice']}")


if __name__ == "__main__":
    main()
