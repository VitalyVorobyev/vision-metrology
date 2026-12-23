"""A drawn "photograph" that goes through the same harness: straight edges, bars, discs and
smooth texture, with sharp edges of known shape. It shows what the operators do on ideal
content under exactly the settings used on photographs."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import erf

TILE = 1000         # source pixels
SOFT = .8           # sigma of every drawn edge, source pixels


def step(d):
    return .5*(1 + erf(d/(SOFT*np.sqrt(2))))


def scene(seed, rows=4, columns=6):
    """(image, circles): float32, and the discs' `(x, y, r)` in source pixels."""
    rng = np.random.default_rng((8642, seed))
    image = np.empty((rows*TILE, columns*TILE), np.float32)
    circles = []
    y, x = np.mgrid[:TILE, :TILE].astype(np.float32)
    kinds = np.resize(['edge', 'bar', 'disc', 'texture'], rows*columns)
    rng.shuffle(kinds)
    for k, kind in enumerate(kinds):
        r, c = divmod(k, columns)
        low, contrast = rng.uniform(40, 100), rng.uniform(40, 110)
        a = rng.uniform(0, 2*np.pi)
        cx, cy = TILE/2 + rng.uniform(-40, 40, 2)
        d = (x - cx)*np.cos(a) + (y - cy)*np.sin(a)
        if kind == 'edge':
            tile = low + contrast*step(d)
        elif kind == 'bar':
            half = rng.uniform(20, 50)
            tile = low + contrast*(step(d + half) - step(d - half))
        elif kind == 'disc':
            radius = rng.uniform(180, 330)
            tile = low + contrast*step(radius - np.hypot(x - cx, y - cy))
            circles.append((c*TILE + cx, r*TILE + cy, radius))
        else:
            t = gaussian_filter(rng.normal(size=(TILE, TILE)), rng.uniform(10, 24), mode='wrap')
            tile = 120 + 22*t/t.std()
        image[r*TILE:(r + 1)*TILE, c*TILE:(c + 1)*TILE] = tile
    return image, circles
