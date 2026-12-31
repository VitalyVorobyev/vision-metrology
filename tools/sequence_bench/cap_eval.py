"""Measure the generated cap presets with exact wall endpoints and a known heading."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene import ray_hit


def errors(label, rim, evidence, inset):
    """Signed errors on observed interior rays. Positive is past the true end."""
    a, b = np.asarray(label['chord'], dtype=float)
    start, end = np.array([a, b]) - [inset, 0.]
    center = (start + end) / 2
    along = (b - a) / np.linalg.norm(b - a)
    outward = np.array([along[1], -along[0]])
    delta = np.asarray(rim, dtype=float)[1:-1] - center
    observed = np.isfinite(evidence[1:-1])
    points = delta[observed]
    if not np.isfinite(points).all():
        raise ValueError('non-finite measured point')
    if not inset and label['kind'] in ('flat', 'skewed'):
        # The chord itself is the entire rim. Every interior ray hits it at
        # radius zero, so radial distance exaggerates errors near the walls.
        return 'normal', points @ outward
    if label['kind'] not in ('flat', 'skewed', 'half_disc'):
        raise ValueError(f"unsupported cap {label['kind']}")
    angles = np.linspace(0, np.pi, len(rim))[1:-1][observed]
    directions = np.outer(np.sin(angles), outward) - np.outer(np.cos(angles), along)
    outline = [start, *label['rim'], end]
    truth = [ray_hit(outline, center, d) for d in directions]
    if None in truth:
        raise ValueError('missing intersection with labelled rim')
    return 'radial', np.linalg.norm(points, axis=1) - truth


def evaluate(directory, inset=0.):
    """One row per generated end. Preserve typed rejections and missing evidence."""
    import vision_metrology as vm

    if not np.isfinite(inset) or inset < 0:
        raise ValueError('inset must be finite and nonnegative')
    doc = json.loads((directory / 'sequence.json').read_text())
    if not doc['provenance']['preset'].startswith('cap-'):
        raise ValueError('expected a straight cap preset')
    truth = json.loads((directory / doc['truth']['file']).read_text())
    polarity = {'bright': 'light', 'dark': 'dark'}[truth['ribbon']['polarity']]
    capper = vm.RibbonCapper()
    total = capper.config.tuning.rays - 2
    rows = []
    for frame, labels in zip(doc['frames'], doc['truth']['caps'], strict=True):
        for label in labels:
            if label['which'] != 'end':
                continue
            with Image.open(directory / frame['image']) as image, Image.open(directory / frame['visibility']) as mask:
                walls = tuple(map(tuple, np.array(label['chord']) - [inset, 0.]))
                row = dict(inset_px=inset, name=doc['name'], seed=doc['provenance']['seed'], time=frame['time'],
                           view=frame['view'], rays=total, missing=total, reject=None,
                           metric=None, bias_px=None, sigma_px=None, max_abs_px=None)
                rows.append(row)
                try:
                    cap = capper.measure(np.asarray(image), walls, (1., 0.), polarity=polarity,
                                         mask=np.asarray(mask, dtype=np.uint8))
                except vm.RibbonCapRejected as exc:
                    row['reject'] = exc.args[0]
                    continue
            metric, err = errors(label, cap.rim, cap.rim_evidence, inset)
            row.update(metric=metric, missing=total - len(err))
            if len(err):
                row.update(bias_px=float(err.mean()), sigma_px=float(err.std()),
                           max_abs_px=float(np.abs(err).max()))
    if not rows:
        raise ValueError('no end labels')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    parser.add_argument('--inset', type=float, default=0., help='move both anchors back along the walls in px')
    args = parser.parse_args()
    print(json.dumps([row for d in args.directories for row in evaluate(d, args.inset)], indent=2, allow_nan=False))
