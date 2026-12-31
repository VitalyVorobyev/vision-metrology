"""Aggregate regional disagreement against forward/backward closure.

Reads `report.json` files that `run.py` wrote with `--region-check off`, so every pair that
reached the regional check is accepted and its statistics are kept. Prints aggregates only:
`region_error` percentiles, the share above a px limit, the Spearman correlation with the
closure, and closure p95 on each side of the limit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def percentiles(values, qs=(50, 90, 95)):
    return {f'p{q}': float(np.percentile(values, q)) for q in qs} if len(values) else None


def rank_correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[keep], y[keep]).statistic) if keep.sum() >= 5 else None


def pairs_summary(pairs, limit):
    stats = [p for p in pairs if p.get('region_error') is not None]
    error = np.array([p['region_error'] for p in stats])
    closure = np.array([np.nan if p.get('closure_px') is None else p['closure_px'] for p in stats])
    chi2 = [p['region_chi2'] for p in stats if p.get('region_chi2') is not None]
    below, above = closure[error <= limit], closure[error > limit]
    return {
        'pairs_with_regional_statistics': len(stats),
        'region_error_px': percentiles(error),
        'region_chi2': percentiles(chi2),
        'share_above_limit': float((error > limit).mean()) if len(error) else None,
        'spearman_region_error_closure': rank_correlation(error, closure),
        'closure_p95_px_at_or_below_limit': percentiles(below[np.isfinite(below)], (95,)),
        'closure_p95_px_above_limit': percentiles(above[np.isfinite(above)], (95,)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--translation', type=Path, nargs='*', default=[],
                        help='run.py reports')
    parser.add_argument('--limit', type=float, default=.5, help='px limit for the split')
    args = parser.parse_args()
    out = {'limit_px': args.limit, 'translation': {}}
    for path in args.translation:
        report = json.loads(path.read_text())
        for name, sequence in report['sequences'].items():
            out['translation'][name] = pairs_summary(sequence['pairs'], args.limit)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
