"""Where to measure, chosen once per photograph and reduction, on the full-resolution image.

Nothing here calls the library, so no operator chooses its own places. All lengths are in
output pixels of the reduction by `n`, and all returned positions in source pixels.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

CONTRAST = 15.      # least step across an edge, grey levels
REACH = 8.          # half the scan of a caliper
MARGIN = 40.        # kept free along the frame
EDGES = 12          # per class and photograph
BARS = 12
LINES = 8
PATCHES = 6
PATCH = 64
LINE_HALF = 27.


class Field:
    """The image smoothed by one output pixel, on a grid of a quarter of one, with its gradient."""

    def __init__(self, source, n):
        self.n, self.step = n, max(1, n // 4)
        smooth = gaussian_filter(np.asarray(source, np.float32), float(n), mode='nearest')
        self.image = smooth[::self.step, ::self.step]
        gy, gx = np.gradient(self.image)
        self.gx, self.gy = gx*n/self.step, gy*n/self.step  # per output pixel
        self.per_px = n / self.step
        self.shape = source.shape

    def at(self, array, points):
        p = np.asarray(points, float) / self.step
        return map_coordinates(array, [p[..., 1], p[..., 0]], order=1, mode='nearest')

    def along(self, center, normal, t, across=3.):
        """The mean image and the mean gradient along `normal`, at `t` output pixels from
        `center`, averaged over `across` output pixels either side."""
        normal = np.asarray(normal)
        tangent = np.array([-normal[1], normal[0]])
        u = np.linspace(-across, across, 7)
        pts = (np.asarray(center) + self.n*(t[:, None, None]*normal + u[None, :, None]*tangent))
        g = self.at(self.gx, pts)*normal[0] + self.at(self.gy, pts)*normal[1]
        return self.at(self.image, pts).mean(1), g.mean(1)


def peaks(g, t):
    """Local extrema of |g|, as (position, signed response), strongest first."""
    a = np.abs(g)
    k = np.flatnonzero((a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:])) + 1
    return sorted(((float(t[i]), float(g[i])) for i in k), key=lambda p: -abs(p[1]))


def edge_candidates(field, rng):
    """One edge per cell of 24 output pixels: straight over the caliper's width, with a step of
    at least `CONTRAST`. Each is (point, normal, contrast, rival), `rival` being the strongest
    other response within the scan as a share of the edge's own."""
    f, cell = field, int(24*field.per_px)
    mag = np.hypot(f.gx, f.gy)
    border = int(MARGIN*f.per_px)
    out = []
    s = 3*f.per_px
    jxx, jyy, jxy = (gaussian_filter(a, s) for a in (f.gx*f.gx, f.gy*f.gy, f.gx*f.gy))
    coherence = np.hypot(jxx - jyy, 2*jxy) / (jxx + jyy + 1e-6)
    t = np.arange(-REACH - 2, REACH + 2.01, .25)
    for y0 in range(border, mag.shape[0] - border - cell, cell):
        for x0 in range(border, mag.shape[1] - border - cell, cell):
            k = np.argmax(mag[y0:y0 + cell, x0:x0 + cell])
            y, x = y0 + k // cell, x0 + k % cell
            if coherence[y, x] < .9 or mag[y, x] < 2:
                continue
            angle = .5*np.arctan2(2*jxy[y, x], jxx[y, x] - jyy[y, x])
            normal = np.array([np.cos(angle), np.sin(angle)])
            if normal @ (f.gx[y, x], f.gy[y, x]) < 0:
                normal = -normal
            point = np.array([x, y], float)*f.step
            image, g = f.along(point, normal, t)
            found = peaks(g, t)
            main = [p for p in found if abs(p[0]) < 1.5]
            if not main or main[0] is not found[0]:
                continue
            t0 = main[0][0]
            contrast = np.interp(t0 + 3, t, image) - np.interp(t0 - 3, t, image)
            if contrast < CONTRAST:
                continue
            rival = max([abs(p[1])/abs(main[0][1]) for p in found if p is not main[0]], default=0.)
            out.append((point + field.n*t0*normal, normal, float(contrast), rival))
    rng.shuffle(out)
    return out


def straight(field, point, normal):
    """Whether the edge stays straight over `LINE_HALF` either way: the normal of its line, or
    None. Judged on the smoothed image by the peak of its gradient."""
    f, tangent = field, np.array([-normal[1], normal[0]])
    t = np.arange(-4, 4.01, .125)
    u = np.arange(-LINE_HALF - 3, LINE_HALF + 3.1, 3.)
    pts = point + f.n*(u[:, None, None]*tangent + t[None, :, None]*normal)
    g = f.at(f.gx, pts)*normal[0] + f.at(f.gy, pts)*normal[1]
    k = g.argmax(1)
    if (k == 0).any() or (k == len(t) - 1).any() or g.max(1).min() < .5*g.max(1).max():
        return None
    slope, shift = np.polyfit(u, t[k], 1)
    if np.abs(t[k] - slope*u - shift).max() > .2:
        return None
    d = normal - slope*tangent
    return point + f.n*shift*normal, d / np.hypot(*d)


def bar(field, point, normal):
    """The bar or gap that starts at this edge, 5 to 14 output pixels wide: its two walls, of
    opposite sign, parallel and straight over the caliper's width."""
    f, t = field, np.arange(0, 16.01, .25)
    _, g = f.along(point, normal, t)
    falls = [p for p in peaks(g, t) if p[1] < 0 and 5 <= p[0] <= 14]
    if not falls or abs(falls[0][1]) < .6*g[0]:
        return None
    width = falls[0][0]
    other = point + f.n*width*normal
    (gx,), (gy,) = f.at(f.gx, other[None]), f.at(f.gy, other[None])
    if -(gx*normal[0] + gy*normal[1]) < np.cos(np.radians(10))*np.hypot(gx, gy):
        return None
    return point + f.n*width/2*normal, width


def patches(field, rng):
    """Squares of `PATCH` output pixels with contrast and with structure in both directions."""
    f, size = field, int(PATCH*field.per_px)
    border = int(MARGIN*f.per_px)
    out = []
    for y in range(border, f.image.shape[0] - border - size, size):
        for x in range(border, f.image.shape[1] - border - size, size):
            w = (slice(y, y + size), slice(x, x + size))
            gx, gy = f.gx[w], f.gy[w]
            j = np.cov(np.stack([gx.ravel(), gy.ravel()]))
            low, high = np.linalg.eigvalsh(j)
            if f.image[w].std() >= 8 and low >= .1*high:
                out.append(np.array([x + size/2, y + size/2])*f.step)
    rng.shuffle(out)
    return out[:PATCHES]


def choose(source, n, rng):
    """All places of one photograph at the reduction `n`."""
    field = Field(source, n)
    edges = edge_candidates(field, rng)
    clean = [e for e in edges if e[3] < .3][:EDGES]
    crowded = [e for e in edges if e[3] >= .3][:EDGES]
    bars, lines = [], []
    for point, normal, _, _ in edges:
        if len(bars) < BARS and (b := bar(field, point, normal)):
            bars.append((*b, normal))
        if len(lines) < LINES and (line := straight(field, point, normal)):
            lines.append(line)
    return {'clean': clean, 'crowded': crowded, 'bars': bars, 'lines': lines,
            'patches': patches(field, rng)}
