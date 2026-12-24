"""Tables from the rows of `measure.py`: measurement error, variation of the parts, stated sigma.

    python analyse.py dev.jsonl --manifest manifest.json --freeze frozen.json    # nominal values
    python analyse.py test.jsonl --manifest manifest.json --frozen frozen.json

The model and the metrics are in the README.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
import vision_metrology as vm

BASE = "as photographed"
DRAWS = 2000
USED = 0.75       # the least share of calipers that a fit has to use
WRONG = 1.0       # px or degrees from the other lights: a wrong edge
REACH = 5.0       # nominal value +- this many robust spreads of the dev parts, at least 1
ALLOWANCE = 0.04  # px for each edge: the 0.07 px of the guide over the root of 3
# How far one edge that is read 1 px off moves the dimension, both edges independent.
GAIN = {"diameter": 2, "slot length": 2, "gap": math.sqrt(2),
        "point to line": 1}


def robust(x):
    x = np.asarray(x, float)
    return 1.4826*np.median(np.abs(x - np.median(x)))


def read(paths):
    rows = [json.loads(line) for p in paths for line in open(p)]
    table = defaultdict(dict)       # (light, variant) -> part -> row
    for r in rows:
        table[r["light"], r["variant"]][r["part"]] = r
    return table


def freeze(table, manifest):
    """The nominal value of every dimension under every light, and how far off it a part can be."""
    out = {}
    for d in manifest["dimensions"]:
        for light in manifest["lights"]:
            v = [r["values"][d][0] for r in table[light, BASE].values() if r["values"][d]]
            reach = max(REACH*robust(v), 1.0)
            out.setdefault(d, {})[light] = [float(np.median(v)), float(reach)]
    return out


def failed_check(row, d, manifest, frozen):
    """The first check of the guide that rejects this dimension, or None."""
    features = [row["features"][n] for n in manifest["dimensions"][d][1:]]
    if any(f.get("error") == "not located" for f in features):
        return "not located"
    if row["values"][d] is None:
        return "no fit"
    value, sigma = row["values"][d]
    if sigma is None or any(f["status"] != "converged" for f in features):
        return "status"
    if any(f["used"] < USED*f["n"] for f in features):
        return "calipers used"
    nominal, reach = frozen[d][row["light"]]
    if abs(value - nominal) > reach:
        return "nominal value"
    return None


def lights_model(y):
    """`y` is (parts, lights): y = light + part + error. Returns the pooled variance of the error,
    that of the parts, and the variance of the error under each light (with 3 lights or more, from
    the covariances: Grubbs' estimator). They can come out negative."""
    c = np.cov(y.T)
    k = len(c)
    off = (c.sum() - np.trace(c))/(k*(k - 1))
    if k < 3:
        return np.trace(c)/k - off, off, np.full(k, np.nan)
    own = np.empty(k)
    for i in range(k):
        rest = [j for j in range(k) if j != i]
        cross = np.mean([c[a, b] for a in rest for b in rest if a != b])
        own[i] = c[i, i] - 2*c[i, rest].mean() + cross
    return np.trace(c)/k - off, off, own


def within(table, light, names, d, parts):
    """part -> values of `d` over the variants in `names`, which are at least 4."""
    out = {}
    for p in parts:
        v = [table[light, n][p]["values"][d] for n in names if p in table[light, n]]
        v = [x[0] for x in v if x]
        if len(v) >= 4:
            out[p] = np.array(v)
    return out


def pooled(groups):
    """The variance within groups, after leaving out values over 1 off the group's median."""
    ss, dof, off = 0.0, 0, 0
    for v in groups:
        good = v[np.abs(v - np.median(v)) <= WRONG]
        off += len(v) - len(good)
        if len(good) < 2:
            continue
        ss += ((good - good.mean())**2).sum()
        dof += len(good) - 1
    return (ss/dof if dof else math.nan), off


def interval(n, f):
    rng = np.random.default_rng(0)
    draws = np.array([f(rng.integers(0, n, n)) for _ in range(DRAWS)])
    return np.nanpercentile(draws, [2.5, 97.5], axis=0)


root = lambda v: math.sqrt(max(v, 0.0))


class Dimension:
    """One dimension over the parts that pass every check under every light."""

    def __init__(self, table, d, manifest, frozen):
        self.name, self.lights = d, list(manifest["lights"])
        self.kind = manifest["dimensions"][d][0]
        self.table = table
        parts = sorted(set.intersection(*(set(table[lt, BASE]) for lt in self.lights)))
        self.checks = {(p, lt): failed_check(table[lt, BASE][p], d, manifest, frozen)
                       for p in parts for lt in self.lights}
        self.all_parts = parts
        self.parts = [p for p in parts if not any(self.checks[p, lt] for lt in self.lights)]
        get = lambda k: np.array([[table[lt, BASE][p]["values"][d][k] for lt in self.lights]
                                  for p in self.parts], float)
        self.y, self.sigma = get(0), get(1)
        error, part, own = lights_model(self.y)
        self.error, self.part, self.own = root(error), root(part), [root(v) for v in own]
        self.stated = float(np.sqrt((self.sigma**2).mean()))
        n = len(self.parts)

        def draw(i):
            e, p, own = lights_model(self.y[i])
            s = np.sqrt((self.sigma[i]**2).mean())
            return [root(e), root(p), s/max(root(e), 1e-9), *(root(v) for v in own)]
        pairs = [robust(self.y[:, a] - self.y[:, b]) for a in range(len(self.lights))
                 for b in range(a)]
        self.typical = float(np.sqrt(np.mean(np.square(pairs))/2))
        low, high = interval(n, draw)
        self.error_ci, self.part_ci = (low[0], high[0]), (low[1], high[1])
        self.ratio_ci = low[2], high[2]
        self.own_ci = list(zip(low[3:], high[3:]))

    def spread(self, prefix):
        """The scatter over motions or over added noise: pooled, per light, and gross ones."""
        names = sorted({v for _, v in self.table if v.startswith(prefix)})
        per, gross, every = [], 0, []
        for lt in self.lights:
            groups = list(within(self.table, lt, names, self.name, self.parts).values())
            var, off = pooled(groups)
            per.append(math.sqrt(var))
            gross += off
            every += groups
        return math.sqrt(pooled(every)[0]), per, gross, sum(map(len, every))

    def allowed(self, allowance):
        return np.hypot(self.sigma, GAIN.get(self.kind, 0)*allowance)

    def beyond(self, sigma, k=2.0):
        """The share of pairs of lights that differ by over `k` of their combined sigma, once the
        median difference of the two lights is taken off."""
        out = []
        for a in range(len(self.lights)):
            for b in range(a):
                diff = self.y[:, a] - self.y[:, b]
                s = np.hypot(sigma[:, a], sigma[:, b])
                out.append(np.abs(diff - np.median(diff)) > k*s)
        return float(np.mean(out))

    def tolerance(self, sigma):
        """The narrowest +- tolerance about the median above which `check` with k = 2 always
        decides 95% of the parts, over all lights: a pass or a fail, not "uncertain"."""
        off = np.abs(self.y - np.median(self.y, axis=0)).ravel()
        sigma = np.broadcast_to(sigma, self.y.shape).ravel()
        step = 0.01
        t = step*math.ceil((off + 2*sigma).max()/step + 1)
        while t > step:
            limits = vm.Tolerance(-(t - step), t - step)
            verdicts = [limits.check(vm.Measured(o, s), 2.0) for o, s in zip(off, sigma)]
            if np.mean([v == "uncertain" for v in verdicts]) > 0.05:
                break
            t -= step
        return t

    def contradictions(self, sigma):
        """With limits one spread of the parts from the median: the share of pairs of lights that
        call the same part a pass and a fail."""
        off = self.y - np.median(self.y, axis=0)
        sigma = np.broadcast_to(sigma, off.shape)
        limits = vm.Tolerance(-self.part, self.part)
        v = np.array([[limits.check(vm.Measured(o, s), 2.0) for o, s in zip(r, t)]
                      for r, t in zip(off, sigma)])
        k = len(self.lights)
        return float(np.mean([{x, y} == {"pass", "fail"} for r in v
                              for a, x in enumerate(r) for y in r[:a]])) if k > 1 else math.nan


def form(table, features, lights):
    """Of the variance of the calipers' distances from the fit, the share that is the same on
    every part, by feature and light: the shape of the edge, and not noise."""
    rows = []
    for n in features:
        row = [n]
        for lt in lights:
            off = [r["features"][n].get("off") for r in table[lt, BASE].values()]
            off = np.array([v for v in off if v])
            off[np.abs(off) > WRONG] = np.nan
            off = off[:, np.isfinite(off).mean(0) > 0.5]
            total = np.nanmean(off**2)
            chance = np.mean(np.nanvar(off, axis=0, ddof=1)/np.isfinite(off).sum(0))
            common = np.mean(np.nanmean(off, axis=0)**2) - chance
            row.append(f"{100*max(common, 0)/total:.0f}% of ({math.sqrt(total):.2f} px)²")
        rows.append(row)
    return rows


def failures(table, d, dim):
    """light -> counts: measured, rejected by which check, wrong, and wrong but accepted."""
    centre = {}
    for lt in dim.lights:
        ok = [table[lt, BASE][p]["values"][d][0] for p in dim.all_parts if not dim.checks[p, lt]]
        centre[lt] = np.median(ok) if ok else math.nan
    out = {lt: defaultdict(int) for lt in dim.lights}
    for p in dim.all_parts:
        off = {lt: table[lt, BASE][p]["values"][d][0] - centre[lt] for lt in dim.lights
               if table[lt, BASE][p]["values"][d]}
        for lt in dim.lights:
            check = dim.checks[p, lt]
            out[lt]["parts"] += 1
            if check:
                out[lt][check] += 1
            others = [v for k, v in off.items() if k != lt]
            if lt in off and len(others) >= 2 and max(others) - min(others) <= WRONG:
                wrong = abs(off[lt] - np.mean(others)) > WRONG
                out[lt]["wrong"] += wrong
                out[lt]["wrong, accepted"] += wrong and not check
                out[lt]["right, rejected"] += bool(check) and not wrong
    return out


def fmt(v, ci=None, digits=3):
    text = f"{v:.{digits}f}"
    return text if ci is None else f"{text} ({ci[0]:.{digits}f}–{ci[1]:.{digits}f})"


def show(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---|" + "---:|"*(len(header) - 1))
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    print()


def report(table, manifest, frozen):
    dims = [Dimension(table, d, manifest, frozen) for d in manifest["dimensions"]]
    lights = list(manifest["lights"])
    print("### Error, parts, stated sigma\n")
    show(["Dimension", "Median", "Parts", "Error between lights", "Robust",
          "Parts differ by", "Stated",
          "Stated / error", "Motion", "Noise"],
         [[x.name, fmt(np.median(x.y), None, 1), len(x.parts), fmt(x.error, x.error_ci), fmt(x.typical),
           fmt(x.part, x.part_ci), fmt(x.stated), fmt(x.stated/x.error, x.ratio_ci, 2),
           fmt(x.spread("motion")[0]), fmt(x.spread("noise")[0], None, 4)] for x in dims])
    print("### By light: offset, error, stated, motion\n")
    show(["Dimension", *(f"{lt}: {c}" for lt in lights for c in
                         ("offset", "error", "stated", "motion"))],
         [[x.name, *(v for i in range(len(lights)) for v in (
             f"{x.y.mean(0)[i] - x.y.mean():+.2f}", fmt(x.own[i], x.own_ci[i], 2),
             fmt(np.sqrt((x.sigma[:, i]**2).mean())), fmt(x.spread("motion")[1][i])))]
          for x in dims])
    print("### Is sigma honest: pairs of lights beyond 2 sigma (5% expected), and allowances\n")
    rows = []
    for x in dims:
        gain = GAIN.get(x.kind)
        need = root(x.error**2 - x.stated**2)
        motion = x.spread("motion")[0]
        rows.append([x.name, f"{100*x.beyond(x.sigma):.0f}%",
                     f"{100*x.beyond(x.allowed(ALLOWANCE)):.0f}%" if gain else "",
                     fmt(need), fmt(need/gain) if gain else "",
                     fmt(motion/gain) if gain else "",
                     f"{100*x.contradictions(x.sigma):.0f}%",
                     f"{100*x.contradictions(np.hypot(x.sigma, need)):.0f}%"])
    show(["Dimension", "Stated", "With 0.04 px for each edge", "Allowance needed",
          "The same for each edge", "Motion for each edge", "Contradicting verdicts, stated",
          "with the allowance"], rows)
    print("### Tolerance above which a check with k = 2 decides 95% of the parts\n")
    show(["Dimension", "Stated sigma", "Error between lights", "2 errors",
          "95% of the parts are within"],
         [[x.name, fmt(x.tolerance(x.sigma), None, 2), fmt(x.tolerance(x.error), None, 2),
           fmt(2*x.error, None, 2),
           fmt(np.percentile(np.abs(x.y - np.median(x.y, axis=0)), 95), None, 2)] for x in dims])
    settings = [v for lt, v in table if lt == lights[0] and v != BASE
                and not v.startswith(("motion", "noise", "whole"))]
    if settings:
        print("### Settings: spread over parts of the change (mean change), all lights\n")
        show(["Dimension", *settings], [[x.name, *(change(table, x, s) for s in settings)]
                                        for x in dims])
    print("### Residuals of the calipers: the share that every part has in common\n")
    show(["Feature", *lights], form(table, manifest["features"], lights))
    print("### What fails\n")
    names = ["not located", "no fit", "status", "calipers used", "nominal value", "wrong",
             "wrong, accepted", "right, rejected"]
    rows = []
    for x in dims:
        f = failures(table, x.name, x)
        rows += [[f"{x.name}, {lt}", c["parts"], *(c[n] or "" for n in names)]
                 for lt, c in f.items()]
    show(["Dimension, light", "Parts", *names], rows)
    whole = [abs(r["values"][d][0] - table[lt, BASE][p]["values"][d][0]) for lt in lights
             for p, r in table[lt, "whole pixels"].items() for d in r["values"]
             if r["values"][d] and table[lt, BASE][p]["values"][d]]
    if whole:
        print(f"Shift by whole pixels: median change {np.median(whole):.5f}, 99th percentile "
              f"{np.percentile(whole, 99):.4f}, over 1: {np.sum(np.array(whole) > 1)} of "
              f"{len(whole)}.")
    gross = [x.spread("motion")[2:] for x in dims]
    print(f"Motions over {WRONG:g} off: {sum(g for g, _ in gross)} of {sum(n for _, n in gross)}.")
    noise = {lt: np.median([r["noise"] for r in table[lt, BASE].values() if "noise" in r] or
                           [math.nan]) for lt in lights}
    print("Pixel noise, grey levels:", ", ".join(f"{k} {v:.2f}" for k, v in noise.items()))


def change(table, x, setting):
    diff = []
    for lt in x.lights:
        d = [table[lt, setting][p]["values"][x.name] for p in x.parts]
        b = [table[lt, BASE][p]["values"][x.name][0] for p in x.parts]
        own = np.array([v[0] - w for v, w in zip(d, b) if v and abs(v[0] - w) <= WRONG])
        if len(own) > 1:
            diff.append((own.var(ddof=1), own.mean()))
    if not diff:
        return ""
    var, mean = np.mean(diff, axis=0)
    return f"{math.sqrt(var):.3f} ({mean:+.3f})"


def scatter(table, manifest):
    """Per feature and light, what the settings are chosen from."""
    rows = []
    for n in manifest["features"]:
        for lt in manifest["lights"]:
            f = [r["features"][n] for r in table[lt, BASE].values()]
            ok = [r for r in f if "scatter" in r]
            s = np.median([r["scatter"] for r in ok])
            rows.append([n, lt, len(f) - len(ok), fmt(s), fmt(5*s, None, 2),
                         fmt(np.mean([r["used"]/r["n"] for r in ok]), None, 2)])
    show(["Feature", "Light", "Lost", "Scatter, px", "5 x scatter", "Used"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--freeze", help="write the nominal values of these parts here")
    ap.add_argument("--frozen", help="the nominal values that --freeze wrote")
    args = ap.parse_args()
    manifest = json.load(open(args.manifest))
    table = read(args.rows)
    if args.freeze:
        scatter(table, manifest)
        json.dump(freeze(table, manifest), open(args.freeze, "w"), indent=1)
        return
    report(table, manifest, json.load(open(args.frozen)))


if __name__ == "__main__":
    main()
