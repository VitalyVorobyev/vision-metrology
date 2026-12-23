#!/usr/bin/env python3
"""Why the shape matcher errs and the translation estimator refuses, on the development split.

    python tools/decimation_eval/failures.py [--data-root DIR]

Reduced 4 times, `lens`, a noise of 1 grey level. For the matcher (`LeastSquares`)
the gross errors by the number of model points, by how far the points' edge directions agree
(0 = every direction, 1 = one direction), and with the score. A patch gives 15 matches,
so the intervals resample photographs. For the estimator the statuses.
"""
from __future__ import annotations

import argparse
from collections import Counter
from multiprocessing import Pool

import numpy as np

import places
import run
import stats
from operators import MOVE, TEMPLATE, Shifts, cut, vm
from reduce import average, blur, offsets, quantize, to_output

N = 4
MATCHER = 'ShapeMatcher, LeastSquares'


def photograph(job):
    k, dataset, photo, data_root = job
    source = run.load(dataset, photo, data_root)[0]
    chosen = places.choose(source, N, np.random.default_rng((1, k, N)))['patches']
    blurred, rng = blur(source, N, 'lens'), np.random.default_rng((2, k))
    ij = offsets(N)
    images = [quantize(average(blurred, N, i, j), 1, rng) for i, j in ij]
    matches, statuses = [], Counter()
    for patch, centre in enumerate(chosen):
        corner = np.rint(to_output(centre, N) - (TEMPLATE - 1)/2).astype(int)
        window = Shifts(images[0], corner)
        for (i, j), image in list(zip(ij, images))[1:]:
            scene = np.ascontiguousarray(cut(image, corner, TEMPLATE, window.pad, MOVE))
            statuses[vm.TranslationEstimator().estimate(window.region, scene).status] += 1
            m = window.match(window.matchers[MATCHER], scene)
            if m is None:
                continue
            normal = np.array(window.model.reference_geometry(0))[:, 2:]
            axis = 2*np.arctan2(normal[:, 1], normal[:, 0])
            error = np.array([m.x, m.y]) - window.model.origin + MOVE + np.array([i, j])/N
            matches.append((k, patch, window.model.point_counts[0], np.hypot(np.cos(axis).mean(), np.sin(axis).mean()),
                            m.score, np.hypot(*error)))
    return dataset, matches, statuses


def shares(title, values, edges, photo, patch, gross):
    print(f'\n{title:24} matches  patches  gross % (95%)')
    for low, high in zip(edges, edges[1:]):
        inside = (values >= low) & (values < high)
        if inside.any():
            photos = np.unique(photo[inside])
            counts = [(gross[at].sum(), at.sum()) for at in (inside & (photo == k) for k in photos)]
            percent, least, most = stats.share(*zip(*counts))
            patches = len(np.unique(np.c_[photo, patch][inside], axis=0))
            print(f'{low:>10} to {high:<10} {inside.sum():7}  {patches:7}  {percent:.0f} ({least:.0f}-{most:.0f})')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', default=str(run.REPO / 'data'))
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    jobs = [(k, *p, args.data_root) for d in ('hrf', run.COMMONS)
            for k, p in enumerate(run.photographs(d, 'dev', args.data_root))]
    with Pool(args.jobs) as pool:
        results = pool.map(photograph, jobs, chunksize=1)
    for d in ('hrf', run.COMMONS):
        photo, patch, points, agreement, score, error = np.array(
            [m for name, ms, _ in results if name == d for m in ms]).T
        gross = error > stats.GROSS
        print(f'\nShapeMatcher, {d}')
        shares('model points', points, (0, 40, 80, 160, 10000), photo, patch, gross)
        few = points < 160
        shares('agreement, under 160', agreement[few], (0, .5, .8, 1.01), photo[few], patch[few], gross[few])
        print(f'\nmedian score: {np.median(score[gross]):.3f} where wrong, {np.median(score[~gross]):.3f} elsewhere')
    for d in ('hrf', run.COMMONS):
        total = sum((s for name, _, s in results if name == d), Counter())
        print(f'\nTranslationEstimator, {d}:', ', '.join(
            f'{name} {100*c/total.total():.0f}%' for name, c in total.most_common()))


if __name__ == '__main__':
    main()
