#!/usr/bin/env python3
"""Tables from the rows of `examples/pose_truth`, for one or several versions of the library.

    python3 tools/pose_truth/analyse.py old=old.tsv new=new.tsv \
        --bodies new.tsv --truth dark:rest@bright --truth dome:outline@bright

The first version is the baseline that the others are compared with. `--truth dark:rest@bright`
compares the poses found under `dark` with the body `rest` as it was measured under `bright`, from
a run with `--outline`. The other rules were fixed before the first run, and this one was added
when the first tables showed that two lights can follow two bodies:

- **Known motion.** The error of a pose is its distance from the mean of all poses of the same
  frame. The table gives the rms over frames, with n - 1 in each frame. The taught part is left
  out.
- **Another light.** The error is the difference between the poses of one part under two lights.
  Nothing is subtracted, and the taught part is left out. A part may shift a little between the
  exposures, so the position is an upper bound.
- Two poses more than 10 px or 5 degrees apart are not one part found twice with an error, but a
  wrong place. They are counted as `wrong` and leave the rms.
- Intervals are 95%, from 10,000 bootstrap draws of whole parts.
- A version is worse than the baseline if the interval of the ratio of the two rms values, drawn
  over the same parts, lies above 1.

Standard library only.
"""

import argparse
import collections
import itertools
import math
import random

DRAWS = 10_000


def read(path):
    """{(light, method): {part: {warp: (x, y, deg)}}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(path) as f:
        next(f)
        for line in f:
            light, part, warp, method, x, y, deg, _scale, _score = line.split("\t")
            out[light, method][int(part)][int(warp)] = (float(x), float(y), float(deg))
    return out


def turn(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def wrong(px, deg):
    return px > 10.0 or abs(deg) > 5.0


def scatter(parts):
    """Per part, the variances (px^2, deg^2) of the poses carried back into its frame.

    `None` for a part that was found in a wrong place.
    """
    out = {}
    for part, poses in parts.items():
        p = [v for k, v in poses.items() if k >= 0]
        if part == 0 or len(p) < 2:
            continue
        n = len(p)
        mx, my = (sum(v[i] for v in p) / n for i in (0, 1))
        rel = [turn(v[2], p[0][2]) for v in p]
        ma = sum(rel) / n
        if any(wrong(math.hypot(v[0] - mx, v[1] - my), r - ma) for v, r in zip(p, rel)):
            out[part] = None
            continue
        out[part] = (
            sum((v[0] - mx) ** 2 + (v[1] - my) ** 2 for v in p) / (n - 1),
            sum((r - ma) ** 2 for r in rel) / (n - 1),
        )
    return out


def between(a, b):
    """Per part, the squared differences (px^2, deg^2) of its poses under two lights.

    `None` for a part that was found in a wrong place.
    """
    out = {}
    for part in a.keys() & b.keys():
        if part == 0 or -1 not in a[part] or -1 not in b[part]:
            continue
        p, q = a[part][-1], b[part][-1]
        px, deg = math.hypot(p[0] - q[0], p[1] - q[1]), turn(p[2], q[2])
        out[part] = None if wrong(px, deg) else (px**2, deg**2)
    return out


def quantiles(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def rms(values):
    return math.sqrt(sum(values) / len(values))


def draws(parts):
    rng = random.Random(20261223)
    return [rng.choices(parts, k=len(parts)) for _ in range(DRAWS)]


def right(errors):
    return {part: e for part, e in errors.items() if e is not None}


def table(title, versions, errors):
    """`errors[version][method]`: {part: (px^2, deg^2)}"""
    print(f"\n{title}")
    base = versions[0]
    rows = [(v, m) for m in sorted({m for v in versions for m in errors[v]}) for v in versions]
    for version, method in rows:
        every = errors[version].get(method, {})
        e = right(every)
        if not e:
            continue
        cells = [f"{version:>12} {method:<14} n={len(e):<3} wrong={len(every) - len(e)}"]
        sample = draws(sorted(e))
        ref = right(errors[base].get(method, {}))
        shared = sorted(e.keys() & ref.keys()) if version != base else []
        for i, unit in enumerate(("px", "deg")):
            lo, hi = quantiles([rms([e[p][i] for p in d]) for d in sample])
            v = sorted(math.sqrt(x[i]) for x in e.values())
            cells.append(
                f"{unit}: rms {rms([x[i] for x in e.values()]):.3f} [{lo:.3f}, {hi:.3f}]"
                f" median {v[len(v) // 2]:.3f} max {v[-1]:.2f}"
            )
            if shared:
                def ratio(ps):
                    return rms([e[p][i] for p in ps]) / rms([ref[p][i] for p in ps])

                lo, hi = quantiles([ratio(d) for d in draws(shared)])
                cells.append(f"ratio {ratio(shared):.2f} [{lo:.2f}, {hi:.2f}]")
        print("  ".join(cells))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("runs", nargs="+", help="label=file.tsv; the first one is the baseline")
    ap.add_argument("--bodies", help="rows of a run with --outline")
    ap.add_argument("--truth", action="append", default=[], help="light:body@light, repeatable")
    args = ap.parse_args()
    data = {label: read(path) for label, path in (r.split("=", 1) for r in args.runs)}
    versions = list(data)
    lights = sorted({light for d in data.values() for light, _ in d})

    for light in lights:
        errors = {
            v: {m: scatter(p) for (l, m), p in d.items() if l == light and m != "rim"}
            for v, d in data.items()
        }
        if any(e for m in errors.values() for e in m.values()):
            table(f"Known motion, {light}", versions, errors)
    for a, b in itertools.combinations(lights, 2):
        errors = {
            v: {m: between(d[a, m], d[b, m]) for (l, m) in list(d) if l == a and (b, m) in d}
            for v, d in data.items()
        }
        table(f"Another light, {a} against {b}", versions, errors)
    if args.truth and not args.bodies:
        ap.error("--truth needs --bodies")
    bodies = read(args.bodies) if args.bodies else {}
    for spec in args.truth:
        light, body, under = spec.replace("@", ":").split(":")
        errors = {
            v: {m: between(p, bodies[under, body]) for (l, m), p in list(d.items()) if l == light}
            for v, d in data.items()
        }
        table(f"Poses under {light} against the {body} measured under {under}", versions, errors)


if __name__ == "__main__":
    main()
