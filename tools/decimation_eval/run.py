#!/usr/bin/env python3
"""Phase bias, repeatability and gross errors of the operators on reduced photographs.

    python tools/decimation_eval/run.py --dataset synthetic --out /tmp/synthetic.json
    python tools/decimation_eval/run.py --split dev --out /tmp/dev.json
    python tools/decimation_eval/run.py --split test --out /tmp/test.json
    python tools/decimation_eval/run.py --tables /tmp/test.json

The output holds one record per photograph, condition and operator, and no pixels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

import operators as op
import places
import stats
import synthetic
from reduce import average, blur, offsets, quantize, to_output, to_source

REPO = Path(__file__).resolve().parents[2]
DATASETS = REPO / 'tools' / 'datasets'
COMMONS = 'commons-parts'
REDUCTIONS = (4, 8)
PSFS = ('box', 'lens')
NOISES = (0, 1, 3)
JITTER = 1.5            # px, how far a prior may miss its edge
ANGLES = (-7.3, -2.1, 3.4, 9.6)     # degrees, of the turned scenes
VESSEL_WIDTH = (4., 10.)            # px
VESSEL_REACH = 80.                  # px along the vessel, either side of its middle


def photographs(dataset, split, data_root):
    """[(dataset, id)] of a split."""
    if dataset == 'synthetic':
        return [(dataset, str(k)) for k in range(6)]
    ids = json.loads((DATASETS / 'splits' / f'{dataset}.json').read_text())
    return [(dataset, i) for i in ids[split]]


def circles_of(photo):
    doc = json.loads((DATASETS / 'annotations' / COMMONS / 'annotations.json').read_text())
    return [(c['x'], c['y'], c['r']) for c in doc['annotations'] if c['image'] == photo]


def load(dataset, photo, data_root):
    """(grey image as float32, circles, vessels). HRF is read from its green channel, where
    the vessels have their contrast; the others as luma."""
    if dataset == 'synthetic':
        return (*synthetic.scene(int(photo)), [])
    root = Path(data_root) / dataset
    if dataset == 'hrf':
        import vessels
        path = next((root / 'extracted' / 'images').glob(f'{photo}.[jJ]*'))
        image = np.asarray(Image.open(path).convert('RGB'))[..., 1].astype(np.float32)
        return image, [], vessels.centrelines(root / 'extracted' / 'manual1' / f'{photo}.tif')
    rgb = np.asarray(Image.open(root / f'{photo}.jpg').convert('RGB'), np.float32)
    return rgb @ np.array([.299, .587, .114], np.float32), circles_of(photo), []


class Record:
    """Collects the places of one photograph: {(n, psf, noise, group, operator, value): [...]}."""

    def __init__(self):
        self.rows = defaultdict(list)

    def add(self, key, errors, ij, n, known):
        counts, values = stats.place(errors, ij, n, known)
        self.rows[key].append((*counts, *values))


def vessel_priors(vessels, n, shape):
    """Up to four stretches of vessel at a width the tracker is set for, as source polylines."""
    out = []
    for points, width in vessels:
        if not VESSEL_WIDTH[0] <= np.median(width)/n <= VESSEL_WIDTH[1]:
            continue
        reach = int(VESSEL_REACH*n)
        mid = len(points)//2
        p = points[max(mid - reach, 0):mid + reach]
        inside = ((p > 20*n) & (p < np.array(shape[::-1]) - 20*n)).all()
        if len(p) >= 40*n and inside:
            out.append(p[::max(1, n//2)])
    return out[:4]


def at_stations(prior, centres, widths, n):
    """The tracked centre line where it crosses the normals of the prior, every 4 px: offset
    and width in output pixels, NaN where no two tracked stations bracket the normal."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(prior, axis=0).T))]
    at = np.arange(12*n, s[-1] - 12*n, 4*n)
    p = np.c_[np.interp(at, s, prior[:, 0]), np.interp(at, s, prior[:, 1])]
    ahead = np.c_[np.interp(at + 5*n, s, prior[:, 0]), np.interp(at + 5*n, s, prior[:, 1])]
    behind = np.c_[np.interp(at - 5*n, s, prior[:, 0]), np.interp(at - 5*n, s, prior[:, 1])]
    t = (ahead - behind)/np.hypot(*(ahead - behind).T)[:, None]
    out = np.full((len(p), 2), np.nan)
    for k in range(len(p)):
        d = (centres - p[k])/n
        u, v = d @ t[k], d @ np.array([-t[k][1], t[k][0]])
        near = np.flatnonzero(np.isfinite(u) & (np.abs(u) < 6) & (np.abs(v) < 8))
        lo, hi = near[u[near] <= 0], near[u[near] > 0]
        if len(lo) and len(hi):
            a, b = lo[np.argmax(u[lo])], hi[np.argmin(u[hi])]
            w = -u[a]/(u[b] - u[a])
            out[k] = v[a] + w*(v[b] - v[a]), widths[a] + w*(widths[b] - widths[a])
    return out


def positions(rec, key, images, ij, n, chosen, circles, vessels):
    """Every operator that measures in one image."""
    noise = key[2]
    for group in ('clean', 'crowded'):
        for k, (point, normal, _, _) in enumerate(chosen[group]):
            start = chosen['jitter'][group][k]*n*normal + point
            got = defaultdict(list)
            for (i, j), image in zip(ij, images):
                for name, p in op.edge(image, to_output(start, n, i, j), normal).items():
                    got[name].append((to_source(p, n, i, j) - point) @ normal/n)
            for name, e in got.items():
                rec.add((*key, f'edge, {group}', name, 'position'), e, ij, n, False)
    for middle, width, normal in chosen['bars']:
        e = np.array([op.bar(im, to_output(middle, n, i, j), normal, width)
                      for (i, j), im in zip(ij, images)])
        rec.add((*key, 'bar', 'Caliper pair (default)', 'centre'), e[:, 0], ij, n, False)
        rec.add((*key, 'bar', 'Caliper pair (default)', 'width'), e[:, 1], ij, n, False)
    for point, normal in chosen['lines']:
        e = np.array([op.line(im, to_output(point, n, i, j), normal, places.LINE_HALF)
                      for (i, j), im in zip(ij, images)])
        rec.add((*key, 'line', '10 calipers and fit_line', 'position'), e[:, 0], ij, n, False)
        rec.add((*key, 'line', '10 calipers and fit_line', 'angle, degrees'), e[:, 1], ij, n, False)
    if noise == 3:
        return      # the trackers and circles take two noise levels
    for point, normal in chosen['lines']:
        tangent = np.array([-normal[1], normal[0]])
        u = np.linspace(-places.LINE_HALF, places.LINE_HALF, 15)
        prior = point + n*(JITTER*normal + u[:, None]*tangent)
        stations(rec, key, 'EdgeTracker, straight edge', images, ij, n, prior, False)
    for x, y, r in circles:
        if not 10 <= r/n <= 150:
            continue
        e = np.array([op.circle(im, to_output((x, y), n, i, j), r/n) for (i, j), im in zip(ij, images)])
        e[:, :2] = [to_source(c, n, i, j)/n for c, (i, j) in zip(e[:, :2], ij)]
        rec.add((*key, 'circle', '32 calipers and fit_circle', 'centre'), e[:, :2], ij, n, False)
        rec.add((*key, 'circle', '32 calipers and fit_circle', 'radius'), e[:, 2], ij, n, False)
        a = np.arange(128)*2*np.pi/128
        prior = np.c_[x + (r + JITTER*n)*np.cos(a), y + (r + JITTER*n)*np.sin(a)]
        stations(rec, key, 'EdgeTracker, circle', images, ij, n, prior, True)
    for prior in vessel_priors(vessels, n, chosen['shape']):
        got = []
        for (i, j), image in zip(ij, images):
            centre, width = op.track_ribbon(image, to_output(prior, n, i, j))
            got.append(at_stations(prior, to_source(centre, n, i, j), width, n))
        for k, value in enumerate(('centre', 'width')):
            for e in np.array(got)[:, :, k].T:
                rec.add((*key, 'ribbon', 'RibbonTracker', value), e, ij, n, False)


def stations(rec, key, name, images, ij, n, prior, closed):
    got = [op.track_edge(im, to_output(prior, n, i, j), closed) for (i, j), im in zip(ij, images)]
    count = min(map(len, got))
    for e in np.array([g[:count] for g in got]).T:
        rec.add((*key, 'edge tracker', name, 'position'), e, ij, n, False)


def shifts(rec, key, images, ij, n, chosen):
    """Every operator that compares two images: the reference is the reduction at (0, 0)."""
    step = -np.asarray(ij, float)/n
    for corner in chosen['corners']:
        window = op.Shifts(images[0], corner)
        got = defaultdict(list)
        turn = defaultdict(list)
        for k in range(1, len(ij)):
            found, angles = window.run(images[k])
            for name, d in found.items():
                got[name].append(d - step[k])
            for name, a in angles.items():
                turn[name].append(a)
        for name, e in got.items():
            rec.add((*key, 'shift', name, 'position'), e, ij[1:], n, True)
        for name, a in turn.items():
            rec.add((*key, 'shift', name, 'angle, degrees'), a, ij[1:], n, True)


def turned(rec, key, source, reference, n, chosen, rng):
    """The template searches on scenes turned about the template's centre. The source is
    resampled once with cubic splines at full resolution, then reduced."""
    size = (op.TEMPLATE + 2*(op.SEARCH + 4))*n
    half = (size - 1)/2
    y, x = np.mgrid[:size, :size].astype(float)
    pad = op.SEARCH + 4
    for corner in chosen['corners']:
        centre = to_source(np.asarray(corner) + (op.TEMPLATE - 1)/2, n)
        lo = np.floor(centre).astype(int) - int(half*1.25) - 8
        crop = source[lo[1]:lo[1] + 2*int(half*1.25) + 18, lo[0]:lo[0] + 2*int(half*1.25) + 18]
        window = op.Shifts(reference, corner)
        template = op.vm.CorrTemplate(window.region, (pad, pad, op.TEMPLATE, op.TEMPLATE))
        for degrees in ANGLES:
            a = np.radians(degrees)
            delta = rng.uniform(-.5, .5, 2)*n
            u, v = x - half - delta[0], y - half - delta[1]
            sx = centre[0] - lo[0] + u*np.cos(a) + v*np.sin(a)
            sy = centre[1] - lo[1] - u*np.sin(a) + v*np.cos(a)
            scene = map_coordinates(crop, [sy, sx], order=3, mode='nearest')
            scene = quantize(average(scene, n, 0, 0), key[2], rng)
            truth = to_output(half + delta, n)
            middle = np.full(2, pad + (op.TEMPLATE - 1)/2)
            m = op.vm.find(template, scene, op.vm.CorrConfig(rotation=True))
            found = {'corr.find, with rotation': None if m is None else (m.x, m.y, m.angle)}
            for name, matcher in window.matchers.items():
                m = window.match(matcher, scene)
                if m is not None:
                    q = np.array(m.matrix(window.model.origin)) @ [*middle, 1]
                    m = (*q, m.angle)
                found[name] = m
            for name, m in found.items():
                e = [np.nan]*3 if m is None else [*(np.array(m[:2]) - truth), np.degrees(m[2]) - degrees]
                rec.rows[(*key, 'turned', name, 'raw')].append(e)


def photograph(job):
    """All records of one photograph, as {key: [per place]}."""
    index, dataset, photo, data_root, reductions = job
    began = time.time()
    source, circles, vessels = load(dataset, photo, data_root)
    rec = Record()
    for n in reductions:
        rng = np.random.default_rng((1, index, n))
        chosen = places.choose(source, n, rng)
        chosen['shape'] = source.shape
        chosen['jitter'] = {g: rng.uniform(-JITTER, JITTER, len(chosen[g])) for g in ('clean', 'crowded')}
        chosen['corners'] = [tuple(np.rint(to_output(c, n) - (op.TEMPLATE - 1)/2).astype(int))
                             for c in chosen['patches']]
        ij = offsets(n)
        for psf in PSFS:
            behind = blur(source, n, psf)
            exact = [average(behind, n, i, j) for i, j in ij]
            for noise in NOISES:
                rng = np.random.default_rng((2, index, n, PSFS.index(psf), noise))
                images = [quantize(a, noise, rng) for a in exact]
                key = (n, psf, noise)
                positions(rec, key, images, ij, n, chosen, circles, vessels)
                shifts(rec, key, images, ij, n, chosen)
                if noise < 3:
                    turned(rec, key, behind, images[0], n, chosen, rng)
    rows = [{'key': list(k), 'places': np.round(np.array(v, float), 6).tolist()}
            for k, v in rec.rows.items()]
    return {'dataset': dataset, 'photo': photo, 'seconds': round(time.time() - began, 1), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dataset', action='append', help=f"default: {COMMONS} and hrf; or 'synthetic'")
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--data-root', default=str(REPO / 'data'))
    parser.add_argument('--reduction', type=int, action='append', choices=REDUCTIONS)
    parser.add_argument('--limit', type=int, help='the first photographs of each dataset only')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--tables', type=Path, help='print the tables of an earlier run')
    args = parser.parse_args()
    if args.tables:
        import tables
        print(tables.render(json.loads(args.tables.read_text())))
        return
    if args.out is None:
        parser.error('give --out')
    jobs = [p for d in args.dataset or (COMMONS, 'hrf')
            for p in photographs(d, args.split, args.data_root)[:args.limit]]
    jobs = [(k, d, p, args.data_root, tuple(args.reduction or REDUCTIONS)) for k, (d, p) in enumerate(jobs)]
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(photograph, jobs):
            print(f"{r['dataset']}/{r['photo']}: {r['seconds']} s", file=sys.stderr, flush=True)
            results.append(r)
    args.out.write_text(json.dumps({'split': args.split, 'photographs': results}).replace('NaN', 'null'))


if __name__ == '__main__':
    main()
