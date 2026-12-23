#!/usr/bin/env python3
"""Choose a value per unit on dev, and score the frozen values on test.

    report.py choose --parts dev-parts.json --hpatches dev-hp.json --out frozen.json
    report.py score  --parts test-parts.json --hpatches test-hp.json --frozen frozen.json

The rules are in README.md. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

UNITS = ['raw', 'range', 'p99.9-p0.1', 'p99-p1', 'grad_p90', 'grad_p95', 'grad_p99',
         'noise_median', 'noise_mean']
FAMILIES = {'raw': ['raw'], 'a range': ['range'], 'b percentile range': ['p99.9-p0.1', 'p99-p1'],
            'c gradient percentile': ['grad_p90', 'grad_p95', 'grad_p99'],
            'd noise': ['noise_median', 'noise_mean']}
# The value grid of each unit, as in src/hpatches.rs.
FIRST = [3.0, 0.0007, 0.0007, 0.0007, 0.01, 0.01, 0.01, 0.1, 0.1]
STEPS, RATIO = 90, 1.1

MIN_SCORE, MIN_POINTS = 0.9, 64          # parts
KEEP, MIN_REPEAT_POINTS = 0.9, 128       # HPatches
TRANSFERS = 0.9


def grid(unit):
    return [FIRST[UNITS.index(unit)] * RATIO**s for s in range(STEPS)]


def at(row, working, threshold):
    """Whether `threshold` works, by the nearest swept one."""
    g = row['grid']
    if threshold > g[-1] * 1.1:
        return False
    if threshold < g[1] / 1.1:
        return working[0]
    return working[min(range(1, len(g)), key=lambda i: abs(math.log(g[i] / threshold)))]


def teach_working(row, score=MIN_SCORE):
    return [r == row['probes'] and s >= score and n >= MIN_POINTS
            for r, s, n in zip(row['teach_right'], row['teach_score'], row['points'])]


def find_working(row, score=MIN_SCORE):
    return [r and s >= score for r, s in zip(row['find_right'], row['find_score'])]


class Image:
    """One image: for each unit, whether a value works."""

    def __init__(self, group, cluster, works):
        self.group, self.cluster, self.works = group, cluster, works


def part_images(rows, task, score=MIN_SCORE):
    out, empty = [], 0
    for r in rows:
        working = (teach_working if task == 'teach' else find_working)(r, score)
        if not any(working):
            empty += 1
            continue
        measured = r['unit_teach' if task == 'teach' else 'unit_scene']
        def works(unit, value, r=r, working=working, measured=measured):
            return at(r, working, value * measured[UNITS.index(unit)])
        out.append(Image(r['set'] + r['light'], r['set'] + r['light'], works))
    return out, empty


def hpatches_images(rows, keep=KEEP):
    by = defaultdict(dict)
    for r in rows:
        by[r['sequence']][r['unit']] = r
    out, empty = [], 0
    for name, units in by.items():
        usable = [v for r in units.values() for v, n in zip(r['repeat'], r['points'])
                  if n >= MIN_REPEAT_POINTS]
        if not usable or max(usable) <= 0:
            empty += 1
            continue
        best = max(usable)
        def works(unit, value, units=units, best=best):
            r = units[unit]
            s = max(0, round(math.log(max(value, 1e-9) / r['first']) / math.log(RATIO)))
            return (s < STEPS and r['points'][s] >= MIN_REPEAT_POINTS
                    and r['repeat'][s] >= keep * best)
        out.append(Image(name[0], name, works))
    return out, empty


def share(images, unit, value):
    return sum(i.works(unit, value) for i in images) / len(images) if images else float('nan')


def best_value(unit, *groups):
    """The value with the highest mean share over `groups`: the middle of the best run."""
    g = grid(unit)
    s = [sum(share(x, unit, v) for x in groups) / len(groups) for v in g]
    top = max(s)
    runs, start = [], None
    for i, v in enumerate(s + [-1]):
        if v >= top - 1e-9:
            start = i if start is None else start
        elif start is not None:
            runs.append((start, i - 1))
            start = None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return g[(a + b) // 2], top


def interval(images, unit, value, n=2000):
    """95% bootstrap interval of the share, resampling conditions or sequences."""
    rng = random.Random(1)
    by = defaultdict(list)
    for i in images:
        by[i.cluster].append(i.works(unit, value))
    w = [(sum(v), len(v)) for v in by.values()]
    s = []
    for _ in range(n):
        drawn = rng.choices(w, k=len(w))
        s.append(sum(d[0] for d in drawn) / sum(d[1] for d in drawn))
    s.sort()
    return s[int(0.025 * n)], s[int(0.975 * n)]


def span(images, unit):
    """The widest run of values that work on at least 90% of `images`."""
    g, best = grid(unit), None
    start = None
    for i, v in enumerate([share(images, unit, x) for x in g] + [-1]):
        if v >= TRANSFERS:
            start = i if start is None else start
        elif start is not None:
            if best is None or i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return f'{g[best[0]]:.3g} to {g[best[1]]:.3g}' if best else 'none'


def pct(v):
    return f'{100 * v:.0f}%'


def load(paths):
    return [r for p in paths for r in json.loads(Path(p).read_text())]


def table(head, rows):
    print('\n| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
    for r in rows:
        print('| ' + ' | '.join(str(c) for c in r) + ' |')


def choose(a):
    teach, no_teach = part_images(load(a.parts), 'teach')
    find, no_find = part_images(load(a.parts), 'find')
    hp, no_hp = hpatches_images(load(a.hpatches))
    print(f'dev: teach {len(teach)} images ({no_teach} without a working threshold), '
          f'find {len(find)} ({no_find}), HPatches {len(hp)} ({no_hp})')
    frozen, rows = {}, []
    for family, units in FAMILIES.items():
        scored = [(best_value(u, teach, hp), u) for u in units]
        (value, _), unit = max(scored, key=lambda x: x[0][1])
        own_t, own_h, own_f = (best_value(unit, x) for x in (teach, hp, find))
        frozen[family] = {'unit': unit, 'shared': value, 'parts': own_t[0], 'hpatches': own_h[0],
                          'find': own_f[0]}
        for (v, _), u in scored:
            t, h, f = (best_value(u, x) for x in (teach, hp, find))
            rows.append([family, u + (' *' if u == unit else ''), f'{v:.4g}',
                         pct(share(teach, u, v)), pct(share(hp, u, v)), f'{t[0]:.4g}', pct(t[1]),
                         f'{h[0]:.4g}', pct(h[1]), f'{f[0]:.4g}', pct(f[1])])
    table(['candidate', 'unit (* frozen)', 'shared value', 'parts, teach', 'HPatches',
           'parts-only value', 'share', 'HPatches-only value', 'share', 'find value', 'share'], rows)
    Path(a.out).write_text(json.dumps(frozen, indent=1) + '\n')


def score(a):
    frozen = json.loads(Path(a.frozen).read_text())
    parts = load(a.parts) if a.parts else []
    hrows = load(a.hpatches) if a.hpatches else []
    tasks = {}
    if parts:
        for t in ('teach', 'find'):
            tasks[t], none = part_images(parts, t)
            print(f'{t}: {len(tasks[t])} images, {none} without a working threshold')
    if hrows:
        tasks['hpatches'], none = hpatches_images(hrows)
        print(f'HPatches: {len(tasks["hpatches"])} sequences, {none} without a working threshold')
    key = {'teach': 'shared', 'hpatches': 'shared', 'find': 'find'}
    own = {'teach': 'parts', 'hpatches': 'hpatches', 'find': 'find'}
    for t, images in tasks.items():
        rows = []
        for family, z in frozen.items():
            u, v = z['unit'], z[key[t]]
            lo, hi = interval(images, u, v)
            groups = defaultdict(list)
            for i in images:
                groups[i.group].append(i)
            worst = min(share(g, u, v) for g in groups.values())
            good = sum(share(g, u, v) >= TRANSFERS for g in groups.values())
            top, best = best_value(u, images)
            rows.append([family, u, f'{v:.4g}', f'{pct(share(images, u, v))} ({pct(lo)}-{pct(hi)})',
                         f'{good} of {len(groups)}', pct(worst),
                         f'{pct(share(images, u, z[own[t]]))} at {z[own[t]]:.4g}',
                         f'{pct(best)} at {top:.4g}', span(images, u)])
        for text in a.also:
            u, v = text.split('=')
            lo, hi = interval(images, u, float(v))
            rows.append(['also', u, v, f'{pct(share(images, u, float(v)))} ({pct(lo)}-{pct(hi)})',
                         *[''] * 5])
        print(f'\n{t}')
        table(['candidate', 'unit', 'frozen value', 'share that works (95%)', 'groups at 90%',
               'worst group', 'value of this data alone', 'best on this split (not a result)',
               'values at 90% on this split'], rows)
    if a.dev_parts and parts:
        leave_out(a, frozen, parts)
    if a.sensitivity:
        sensitivity(frozen, parts, hrows)
    if a.ranges and parts:
        ranges(parts)


def leave_out(a, frozen, parts):
    """Choose on the dev parts of the other sets, score on the set left out."""
    dev = load(a.dev_parts)
    merged = {s: g for g in (a.merge or '').split(',') if g for s in g}
    key = lambda s: merged.get(s, s)
    sets = sorted({key(r['set']) for r in parts})
    rows = []
    for family, z in frozen.items():
        u, cells, total = z['unit'], [], []
        for s in sets:
            train, _ = part_images([r for r in dev if key(r['set']) != s], 'teach')
            held, _ = part_images([r for r in parts if key(r['set']) == s], 'teach')
            if not held:
                cells.append('-')
                continue
            v, _ = best_value(u, train)
            cells.append(f'{pct(share(held, u, v))}')
            total += [i.works(u, v) for i in held]
        rows.append([family, u, *cells, pct(sum(total) / len(total))])
    print('\nteach, value chosen without the set it is scored on')
    table(['candidate', 'unit', *sets, 'all'], rows)


def sensitivity(frozen, parts, hrows):
    rows = []
    for s in (0.8, 0.85, 0.9, 0.95):
        t, none = part_images(parts, 'teach', s) if parts else ([], 0)
        f, _ = part_images(parts, 'find', s) if parts else ([], 0)
        rows.append([f'parts, score {s}', len(t),
                     *(f'{pct(share(t, z["unit"], z["shared"]))} / {pct(share(f, z["unit"], z["find"]))}'
                       for z in frozen.values())])
    for k in (0.7, 0.8, 0.9, 0.95):
        h, _ = hpatches_images(hrows, k) if hrows else ([], 0)
        rows.append([f'HPatches, {k} of the best', len(h),
                     *(pct(share(h, z['unit'], z['shared'])) for z in frozen.values())])
    print('\nother definitions of "works" (parts: teach / find)')
    table(['definition', 'images', *frozen], rows)


def ranges(parts):
    """Median working range of teaching per condition, in Scharr units."""
    by = defaultdict(list)
    for r in parts:
        ok = [g for g, w in zip(r['grid'], teach_working(r)) if w]
        by[r['set'] + r['light']].append((ok[0], ok[-1]) if ok else None)
    rows = []
    for c, v in sorted(by.items()):
        k = [x for x in v if x]
        mid = lambda i: f'{sorted(x[i] for x in k)[len(k) // 2]:.0f}' if k else '-'
        rows.append([c, len(v), len(k), mid(0), mid(1)])
    print('\nworking range of teaching, median per condition')
    table(['condition', 'images', 'with a range', 'lowest', 'highest'], rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('command', choices=['choose', 'score'])
    p.add_argument('--parts', nargs='*', default=[])
    p.add_argument('--hpatches', nargs='*', default=[])
    p.add_argument('--out')
    p.add_argument('--frozen')
    p.add_argument('--dev-parts', nargs='*', default=[])
    p.add_argument('--merge', help='sets that share a product, such as AB,CD')
    p.add_argument('--also', nargs='*', default=[], help='more values to score, such as range=0.1')
    p.add_argument('--sensitivity', action='store_true')
    p.add_argument('--ranges', action='store_true')
    a = p.parse_args()
    (choose if a.command == 'choose' else score)(a)


if __name__ == '__main__':
    main()
