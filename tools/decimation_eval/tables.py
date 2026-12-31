#!/usr/bin/env python3
"""Aggregate the reports of `run.py` over photographs and print tables as Markdown.

    python tools/decimation_eval/tables.py /tmp/test.json /tmp/synthetic.json   # as published
    python tools/decimation_eval/run.py --tables /tmp/test.json                 # everything
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

import stats

FIELDS = ('amplitude', 'scatter', 'rms')


def middle(values):
    values = np.asarray(values)[np.isfinite(values)]
    return float(np.median(values)) if len(values) else np.nan


def summarise(photographs):
    """{(dataset, n, psf, noise, group, operator, value): numbers with 95% intervals}.

    A photograph gives the median of its places; the numbers are medians over photographs and
    the shares of lost and grossly wrong measurements are pooled, both with intervals that
    resample photographs."""
    groups = defaultdict(list)
    for p in photographs:
        for row in p['rows']:
            groups[(p['dataset'], *row['key'])].append(np.array(row['places'], float))
    return {key: (turned if key[-1] == 'raw' else repeated)(values)
            for key, values in groups.items()}


def repeated(values):
    """The places of each photograph: (measurements, lost, gross, amplitude, scatter, rms)."""
    out = {'photographs': len(values), 'places': int(sum(map(len, values))),
           'usable': int(sum(np.isfinite(v[:, 3]).sum() for v in values))}
    whole = [v[:, 0].sum() for v in values]
    for name, column in (('lost', 1), ('gross', 2)):
        out[name] = stats.share([v[:, column].sum() for v in values], whole)
    for k, name in enumerate(FIELDS):
        out[name] = stats.median([middle(v[:, 3 + k]) for v in values])
    pooled = np.concatenate([v[:, 3] for v in values])
    pooled = pooled[np.isfinite(pooled)]
    out['amplitude_p90'] = float(np.percentile(pooled, 90)) if len(pooled) else np.nan
    return out


def turned(values):
    """Single errors (x, y, degrees) on turned scenes; gross is over 0.5 px or 1 degree."""
    lost, gross, distance, angle = [], [], [], []
    for v in values:
        d = np.hypot(v[:, 0], v[:, 1])
        off = (d > stats.GROSS) | (np.abs(v[:, 2]) > 1)
        lost.append(np.isnan(d).sum())
        gross.append(off.sum())
        good = np.isfinite(d) & ~off
        distance.append(middle(d[good]))
        angle.append(middle(np.abs(v[good, 2])))
    whole = [len(v) for v in values]
    return {'photographs': len(values), 'places': sum(whole),
            'lost': stats.share(lost, whole), 'gross': stats.share(gross, whole),
            'distance': stats.median(distance), 'angle': stats.median(angle)}


def cell(v, digits):
    value, lo, hi = v
    if not np.isfinite(value):
        return '–'
    if not np.isfinite(lo):
        return f'{value:.{digits}f}'
    return f'{value:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})'


def table(summary, dataset, n, psf, noise):
    rows = [(k[4:], v) for k, v in summary.items() if k[:4] == (dataset, n, psf, noise)]
    repeated_rows = [r for r in rows if r[0][2] != 'raw']
    lines = [f'### {dataset}, 1/{n}, {psf}, noise {noise}', '',
             '| Group | Operator | Value | Photos / places | Amplitude | p90 | Scatter | RMS | Gross % | Lost % |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for (group, name, value), v in repeated_rows:
        lines.append(f"| {group} | {name} | {value} | {v['photographs']} / {v['places']} | "
                     f"{cell(v['amplitude'], 3)} | {v['amplitude_p90']:.3f} | {cell(v['scatter'], 3)} | "
                     f"{cell(v['rms'], 3)} | {cell(v['gross'], 1)} | {cell(v['lost'], 1)} |")
    raw = [r for r in rows if r[0][2] == 'raw']
    if raw:
        lines += ['', '| Turned scenes | Photos / searches | Distance px | Angle, degrees | Gross % | Lost % |',
                  '|---|---:|---:|---:|---:|---:|']
        lines += [f"| {name} | {v['photographs']} / {v['places']} | {cell(v['distance'], 3)} | "
                  f"{cell(v['angle'], 3)} | {cell(v['gross'], 1)} | {cell(v['lost'], 1)} |"
                  for (_, name, _), v in raw]
    return '\n'.join(lines) + '\n'


def render(report):
    summary = summarise(report['photographs'])
    order = sorted({k[:4] for k in summary})
    return f"Split: {report['split']}\n\n" + '\n'.join(table(summary, *k) for k in order)


# The tables of docs/evidence/reduced-photographs.md.

PARTS, FUNDUS, DRAWN = 'commons-parts', 'hrf', 'synthetic'
LIMIT_PX, LIMIT_GROSS = .02, 1.     # the decision rule, at `lens` and a noise of 1


def rows_of(summary, turned_scenes):
    """(group, operator, value) in the order of the harness."""
    seen = dict.fromkeys(k[4:] for k in summary if (k[-1] == 'raw') == turned_scenes)
    groups = ['edge, clean', 'edge, crowded', 'bar', 'line', 'circle', 'edge tracker', 'ribbon', 'shift', 'turned']
    return sorted(seen, key=lambda r: groups.index(r[0]))


def label(row):
    group, name, value = row
    head = {'edge, clean': 'clean edge: ', 'edge, crowded': 'crowded edge: '}.get(group, '')
    tail = '' if value in ('position', 'raw') else f', {value}'
    return head + name + tail


def markdown(title, head, rows):
    return '\n'.join([f'**{title}**', '', '| ' + ' | '.join(head) + ' |',
                      '|---|' + '---:|'*(len(head) - 1), *('| ' + ' | '.join(r) + ' |' for r in rows), ''])


def pick(summary, dataset, n, psf, noise, row, name, digits, plain=False):
    v = summary.get((dataset, n, psf, noise, *row))
    if v is None:
        return '–'
    x = v[name]
    if isinstance(x, tuple):
        return cell((x[0], np.nan, np.nan) if plain else x, digits)
    return f'{x:.{digits}f}' if np.isfinite(x) else '–'


def finding(summary, row):
    """What the decision rule says of one row: `bias` and `gross` where the interval is above the
    limit in either reduction, with a question mark where only the estimate is."""
    out = []
    for dataset, name in ((PARTS, 'parts'), (FUNDUS, 'fundus')):
        marks = []
        for number, word, limit in (('amplitude', 'bias', LIMIT_PX), ('gross', 'gross', LIMIT_GROSS)):
            if number == 'amplitude' and ('angle' in row[2] or row[2] == 'raw'):
                continue
            seen = [summary[k][number] for n in (4, 8) if (k := (dataset, n, 'lens', 1, *row)) in summary]
            if any(low > limit for _, low, _ in seen):
                marks.append(word)
            elif any(x > limit for x, _, _ in seen):
                marks.append(word + '?')
        if marks:
            out.append(f'{name}: {", ".join(marks)}')
    return '; '.join(out)


def published(summary):
    rows, turns = rows_of(summary, False), rows_of(summary, True)

    def table_rows(rows, columns, *more):
        return [[label(r), *(pick(summary, d, n, psf, noise, r, name, digits, plain)
                             for d, n, psf, noise, name, digits, plain in columns), *(f(summary, r) for f in more)]
                for r in rows]

    main = [(d, 4, 'lens', 1, name, digits, d == DRAWN) for d, names in (
        (PARTS, ('amplitude', 'amplitude_p90', 'gross')), (FUNDUS, ('amplitude', 'gross')),
        (DRAWN, ('amplitude', 'gross'))) for name in names for digits in (1 if name == 'gross' else 3,)]
    other = [(PARTS, 4, 'box', 0, 'amplitude', 3, True), (DRAWN, 4, 'box', 0, 'amplitude', 3, True),
             (PARTS, 8, 'lens', 1, 'amplitude', 3, True), (FUNDUS, 8, 'lens', 1, 'amplitude', 3, True),
             *((PARTS, 4, 'lens', noise, 'scatter', 3, True) for noise in (0, 1, 3)),
             *((d, 4, 'lens', 1, 'lost', 1, True) for d in (PARTS, FUNDUS))]
    turned_columns = [(d, 4, 'lens', 1, name, 1 if name == 'gross' else 3, d == DRAWN)
                      for d in (PARTS, FUNDUS, DRAWN) for name in ('distance', 'angle', 'gross')]
    names = ('distance', 'angle', 'gross %')
    return '\n'.join([
        markdown('Reduced 4 times, lens, noise of 1 grey level',
                 ['Operator', 'Parts: amplitude', 'p90', 'gross %', 'Fundus: amplitude', 'gross %',
                  'Drawn: amplitude', 'gross %', 'Finding'], table_rows(rows, main, finding)),
        markdown('Other conditions',
                 ['Operator', 'Box, no noise: parts', 'drawn', '1/8: parts', 'fundus',
                  'Scatter, parts: noise 0', '1', '3', 'Lost %: parts', 'fundus'], table_rows(rows, other)),
        markdown('Turned scenes, reduced 4 times, lens, noise of 1 grey level',
                 ['Operator', *(f'{d}: {x}' for d in ('Parts', 'Fundus', 'Drawn') for x in names), 'Finding'],
                 table_rows(turns, turned_columns, finding))])


if __name__ == '__main__':
    photographs = [p for path in sys.argv[1:] for p in json.loads(open(path).read())['photographs']]
    print(published(summarise(photographs)))
