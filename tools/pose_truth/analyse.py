#!/usr/bin/env python3
"""Tables from the rows of `examples/pose_truth`, one file per group of parts.

    python3 tools/pose_truth/analyse.py main=main.tsv second=second.tsv \
        --truth dark:rest@bright --truth dome:outline@bright

`--truth dark:rest@bright` compares the poses found under `dark` with the body `rest` as the edge
fit measured it under `bright`.

- **Pairs.** One error belongs to a taught part and another part that is found with its model.
- **Known motion.** The error of a pose is its distance from the mean of all poses of the same
  frame, with n - 1 in each frame.
- **Truth.** The error is the difference in angle and place between the pose and the body. Nothing
  is subtracted. A part may shift between the exposures, so the position is an upper bound.
- Two poses more than 10 px or 10 degrees apart are a wrong place. They count as off, and leave the
  rms. A tab is turned by up to 8 degrees against its panel, so a smaller angle is not one.
- Each row gives the rms per taught part as median and range, and the share of pairs over
  1 degree. Intervals are 95%, from 2,000 bootstrap draws of taught parts and of found parts, each
  drawn as a whole.
- **Turn taken up.** The slope of the error over the angle between the two bodies, with a constant,
  per taught part. Then, over the pairs whose bodies are turned by over 1 degree, how many poses are
  within a quarter of that angle of the one body, of the other, and of neither.
- **Signs of doubt.** A pair is off if either refinement is over 1 degree from the truth. The two
  signs are: the refinements differ by over 0.5 degrees; the `SingleFit` score is over 0.05 below
  the median for that taught part.

Standard library only.
"""

import argparse
import collections
import math
import random
import statistics

DRAWS = 2_000
OFF = 1.0
REFINEMENTS = ("single-fit", "least-squares")


def read(path):
    """The poses, `{(light, model, method): {(taught, part): {warp: (x, y, deg, score)}}}`, and what
    each model holds, `{(light, taught): {body: (points, of, contrast, levers)}}`."""
    poses = collections.defaultdict(lambda: collections.defaultdict(dict))
    models = collections.defaultdict(dict)
    with open(path) as f:
        next(f)
        for line in f:
            cells = line.rstrip("\n").split("\t")
            if line.startswith("#"):
                taught, light, body = cells[:3]
                models[light, int(taught[1:])][body] = tuple(map(float, cells[3:]))
                continue
            taught, light, part, warp, model, method, x, y, deg, _scale, score = cells
            pose = (float(x), float(y), float(deg), float(score))
            poses[light, model, method][int(taught), int(part)][int(warp)] = pose
    return poses, models


def turn(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def wrong(px, deg):
    return px > 10.0 or abs(deg) > 10.0


def rms(values):
    return math.sqrt(sum(v * v for v in values) / len(values))


def scatter(pairs):
    """`{(taught, part): (px, deg)}`, the scatter of the poses of moved frames; `None` if wrong."""
    out = {}
    for pair, poses in pairs.items():
        p = [v for k, v in poses.items() if k >= 0]
        if pair[0] == pair[1] or len(p) < 2:
            continue
        n = len(p)
        mx, my = (sum(v[i] for v in p) / n for i in (0, 1))
        rel = [turn(v[2], p[0][2]) for v in p]
        ma = sum(rel) / n
        px = [math.hypot(v[0] - mx, v[1] - my) for v in p]
        if any(wrong(d, r - ma) for d, r in zip(px, rel)):
            out[pair] = None
        else:
            out[pair] = (rms(px) * math.sqrt(n / (n - 1)), statistics.stdev(rel))
    return out


def between(a, b):
    """`{(taught, part): (px, signed deg)}` of the still frames; `None` if wrong."""
    out = {}
    for pair in a.keys() & b.keys():
        if pair[0] == pair[1] or -1 not in a[pair] or -1 not in b[pair]:
            continue
        p, q = a[pair][-1], b[pair][-1]
        px, deg = math.hypot(p[0] - q[0], p[1] - q[1]), turn(p[2], q[2])
        out[pair] = None if wrong(px, deg) else (px, deg)
    return out


def off(error):
    return error is None or abs(error[1]) > OFF


def bootstrap(pairs, statistic):
    """The interval of `statistic([(taught, [pair, ...]), ...])` over taught and found parts."""
    rng = random.Random(20261223)
    pairs = set(pairs)
    taught = sorted({t for t, _ in pairs})
    parts = sorted({p for _, p in pairs})
    values = []
    for _ in range(DRAWS):
        drawn = rng.choices(parts, k=len(parts))
        rows = rng.choices(taught, k=len(taught))
        values.append(statistic([(t, [(t, p) for p in drawn if (t, p) in pairs]) for t in rows]))
    values.sort()
    return values[int(0.025 * DRAWS)], values[int(0.975 * DRAWS) - 1]


def per_taught(errors, i):
    """The rms of each taught part."""
    rows = collections.defaultdict(list)
    for (t, _), e in errors.items():
        if e is not None:
            rows[t].append(e[i])
    return {t: rms(v) for t, v in rows.items()}


def median_and_range(values, digits=3):
    values = sorted(values)
    low, middle, high = values[0], statistics.median(values), values[-1]
    return f"{middle:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


def share(pairs):
    def of(rows):
        drawn = [p for _, ps in rows for p in ps]
        return sum(off(pairs[p]) for p in drawn) / max(len(drawn), 1)

    return of


def table(title, rows, expected, with_share):
    print(f"\n{title}")
    for name, errors in rows:
        if not errors:
            continue
        n = sum(e is None for e in errors.values())
        cells = [f"  {name:<22} pairs={len(errors)}, wrong={n}"]
        if expected:
            cells[0] += f", not found {expected - len(errors)}"
        for i, unit in enumerate(("px", "deg")):
            def median(draw):
                each = [rms(v) for _, ps in draw if (v := [errors[p][i] for p in ps if errors[p]])]
                return statistics.median(each)

            lo, hi = bootstrap(errors, median)
            each = median_and_range(per_taught(errors, i).values())
            cells.append(f"{unit} {each} [{lo:.3f}, {hi:.3f}]")
        if with_share:
            n = sum(map(off, errors.values()))
            lo, hi = bootstrap(errors, share(errors))
            each = collections.defaultdict(list)
            for (t, _), e in errors.items():
                each[t].append(off(e))
            most = max(statistics.mean(v) for v in each.values())
            cells.append(
                f"over 1 deg {n} = {100 * n / len(errors):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}],"
                f" {sum(any(v) for v in each.values())} of {len(each)} taught, at most {100 * most:.0f}%"
            )
        print("  ".join(cells))


def line(points):
    """Slope and constant of the least-squares line."""
    mx, my = (statistics.mean(v) for v in zip(*points))
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    return slope, my - slope * mx


def ranks(values):
    order = sorted(values)
    return [order.index(v) + 0.5 * (order.count(v) - 1) for v in values]


def spearman(x, y):
    x, y = ranks(x), ranks(y)
    return statistics.correlation(x, y) if len(set(x)) > 1 and len(set(y)) > 1 else float("nan")


def truths(name, poses, models, spec):
    """All tables of one `light:body@light`; the rows of the taught models."""
    light, body, under = spec.replace("@", ":").split(":")
    truth = poses[under, body, "edge-fit"]
    other = poses[under, "rest" if body == "outline" else "outline", "edge-fit"]
    methods = [(m, k) for l, m, k in sorted(poses) if l == light]
    errors = {key: between(poses[(light, *key)], truth) for key in methods}
    expected = len([p for p in poses[light, "all", "corrmatch"] if p[0] != p[1]])
    rows = [(f"{m} {k}", errors[m, k]) for m, k in methods if k != "edge-fit" or m == body]
    table(f"{name}: poses under {light} against the {body} under {under}", rows, expected, True)

    # Which body does the pose follow?
    angle = {
        p: turn(other[p][-1][2], truth[p][-1][2])
        for p in other.keys() & truth.keys()
        if p[0] != p[1]
    }
    each = collections.defaultdict(list)
    for (t, _), v in angle.items():
        each[t].append(v)
    print(f"  the other body is turned by {min(angle.values()):.1f} to {max(angle.values()):.1f} deg")
    for method in (*REFINEMENTS, "corrmatch"):
        found = {p: e[1] for p, e in errors["all", method].items() if e and p in angle}
        fits = [line([(angle[p], e) for p, e in found.items() if p[0] == t]) for t in each]
        bad = [p for p, e in found.items() if abs(e) > OFF]
        nearer = sum(abs(found[p] - angle[p]) < abs(found[p]) for p in bad)
        ratios = [e / angle[p] for p, e in found.items() if abs(angle[p]) > 1.0]
        mine, its = sum(abs(v) < 0.25 for v in ratios), sum(abs(v - 1.0) < 0.25 for v in ratios)
        print(
            f"  all {method:<14} turn taken up {median_and_range([s for s, _ in fits], 2)},"
            f" constant {median_and_range([c for _, c in fits], 2)};"
            f" of {len(bad)} pairs over 1 deg, {nearer} are nearer the other body;"
            f" of {len(ratios)} pairs turned by over 1 deg, {mine} poses on the {body},"
            f" {its} on the other body, {len(ratios) - mine - its} on neither"
        )

    # Does teaching the body alone help? The same pairs under both models.
    for method in REFINEMENTS:
        a, b = errors["all", method], errors.get((body, method), {})
        both = a.keys() & b.keys()
        if not both:
            continue

        def gain(draw):
            return share({p: a[p] for p in both})(draw) - share({p: b[p] for p in both})(draw)

        lo, hi = bootstrap(both, gain)
        n, m = (sum(off(e[p]) for p in both) for e in (a, b))
        print(
            f"  {body} alone, {method}: {n} -> {m} of {len(both)} over 1 deg,"
            f" difference {100 * (n - m) / len(both):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
        )

    # The signs of doubt.
    single, square = (poses[light, "all", m] for m in REFINEMENTS)
    middle = {
        t: statistics.median(v[-1][3] for (u, p), v in single.items() if u == t != p and -1 in v)
        for t in {t for t, _ in single}
    }
    a, b = (errors["all", m] for m in REFINEMENTS)
    signs = [
        (
            off(a[p]) or off(b[p]),
            abs(turn(single[p][-1][2], square[p][-1][2])) > 0.5,
            single[p][-1][3] < middle[p[0]] - 0.05,
        )
        for p in a.keys() & b.keys()
    ]
    print(f"  signs of doubt: {sum(s[0] for s in signs)} of {len(signs)} pairs are off")
    for i, sign in ((1, "refinements differ"), (2, "low score")):
        n, right = sum(s[i] for s in signs), sum(s[0] and s[i] for s in signs)
        print(f"    {sign}: {n} pairs, {right} of those off")

    # What the models hold.
    out = []
    for (l, t), held in sorted(models.items()):
        if l != light:
            continue
        mine, its = held[body], held["rest" if body == "outline" else "outline"]
        pairs = [p for p in a.keys() & b.keys() if p[0] == t]
        bad = [off(a[p]) or off(b[p]) for p in pairs]
        out.append(
            (
                name,
                t,
                sum(bad),
                len(bad),
                mine[0] / mine[1],
                mine[3] / (mine[3] + its[3]),
                mine[2] / its[2] if its[2] else float("inf"),
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("runs", nargs="+", help="label=file.tsv, one per group of parts")
    ap.add_argument("--truth", action="append", default=[], help="light:body@light, repeatable")
    args = ap.parse_args()
    held = collections.defaultdict(list)
    moved = collections.defaultdict(lambda: collections.defaultdict(dict))
    for name, path in (r.split("=", 1) for r in args.runs):
        poses, models = read(path)
        lights = sorted({light for light, _, _ in poses})
        for light, model, method in sorted(poses):
            errors = scatter(poses[light, model, method])
            moved[light][f"{model} {method}"] |= {
                ((name, t), (name, p)): e for (t, p), e in errors.items()
            }
        for body in ("outline", "rest"):
            for i, a in enumerate(lights):
                for b in lights[i + 1 :]:
                    e = between(poses[a, body, "edge-fit"], poses[b, body, "edge-fit"])
                    if e:
                        table(f"{name}: edge fits, {a} against {b}", [(body, e)], len(e), True)
        for spec in args.truth:
            held[spec] += truths(name, poses, models, spec)
    for light, rows in moved.items():
        if any(rows.values()):
            table(f"Known motion, {light}, all groups", rows.items(), None, False)
    for spec, rows in held.items():
        body = spec.split(":")[1].split("@")[0]
        print(f"\nTaught models, {spec}: the {body}'s share of the points and of their squared")
        print("lever arms, and its contrast over the other body's")
        if not any(r[2] for r in rows):
            print("  no pair is off")
            continue
        rows.sort(key=lambda r: r[5])
        for name, t, bad, n, *shares in rows:
            print(f"  {name} {t:>3}: {bad:>3} of {n} off;  " + "  ".join(f"{v:.2f}" for v in shares))
        third = [len(rows) * i // 3 for i in range(4)]
        for lo, hi in zip(third, third[1:]):
            n, of = (sum(r[i] for r in rows[lo:hi]) for i in (2, 3))
            arms = f"{rows[lo][5]:.2f} to {rows[hi - 1][5]:.2f}"
            most = max(r[2] / r[3] for r in rows[lo:hi])
            least = min(r[2] / r[3] for r in rows[lo:hi])
            print(
                f"  lever arms {arms}: {hi - lo} taught, {n} of {of} off = {100 * n / of:.0f}%,"
                f" {100 * least:.0f} to {100 * most:.0f}% per taught part"
            )
        bad = [r[2] / r[3] for r in rows]
        for i, what in ((4, "points"), (5, "lever arms"), (6, "contrast")):
            print(f"  Spearman of the share off with {what}: {spearman([r[i] for r in rows], bad):.2f}")


if __name__ == "__main__":
    main()
