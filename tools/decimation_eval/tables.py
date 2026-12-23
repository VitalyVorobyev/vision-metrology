"""Aggregate a report of `run.py` over photographs and print its tables as Markdown."""
from __future__ import annotations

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
