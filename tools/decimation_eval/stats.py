"""From the errors of one place over the offset grid to the numbers of a table."""
from __future__ import annotations

import numpy as np

GROSS = .5          # px
LEAST = 12          # offsets out of 16 that a place needs for its phase curve


def harmonic(e, ij, n):
    """(amplitude squared, residual variance) of the first harmonic of `e` over the phase
    along both axes. The share of the amplitude that the scatter alone would give is taken off,
    so the square can be negative."""
    phase = 2*np.pi*np.asarray(ij, float)/n
    design = np.c_[np.ones(len(e)), np.cos(phase), np.sin(phase)]
    coef, *_ = np.linalg.lstsq(design, e, rcond=None)
    variance = ((e - design @ coef)**2).sum()/(len(e) - design.shape[1])
    unit = np.linalg.pinv(design.T @ design).diagonal()[1:].sum()
    return (coef[1:]**2).sum() - variance*unit, variance


def place(errors, ij, n, known):
    """One place. `errors` is (offsets, components); a lost measurement is NaN. With `known`
    the errors are against the true shift, otherwise about the place's own median.

    Returns (counts of measurements, lost, gross; amplitude px, scatter px, rms px), the last
    three NaN when fewer than `LEAST` measurements are good."""
    e = np.asarray(errors, float).reshape(len(ij), -1)
    ok = np.isfinite(e).all(1)
    if not known and ok.any():
        e = e - np.median(e[ok], axis=0)
    gross = ok & (np.hypot.reduce(e, axis=1) > GROSS)
    good = ok & ~gross
    values = (np.nan,)*3
    if good.sum() >= LEAST:
        g = e[good]
        fits = [harmonic(c, np.asarray(ij)[good], n) for c in g.T]
        square, variance = np.mean(fits, axis=0)
        centred = g if known else g - g.mean(0)
        rms = np.sqrt((centred**2).sum()/(centred.size - (0 if known else g.shape[1])))
        values = (np.sqrt(max(square, 0.)), np.sqrt(variance), rms)
    return (len(e), int((~ok).sum()), int(gross.sum())), values


LEAST_PHOTOGRAPHS = 3
DRAWS = 2000


def _interval(count, statistic):
    if count < LEAST_PHOTOGRAPHS:
        return np.nan, np.nan
    drawn = np.random.default_rng(0).integers(0, count, (DRAWS, count))
    return tuple(np.nanpercentile(statistic(drawn), [2.5, 97.5]))


def median(per_photograph):
    """(median, low, high) of one value per photograph; the 95% interval resamples them."""
    v = np.array([x for x in per_photograph if np.isfinite(x)])
    if not len(v):
        return (np.nan,)*3
    return (float(np.median(v)), *_interval(len(v), lambda k: np.median(v[k], axis=1)))


def share(part, whole):
    """(percentage, low, high) of the counts `part` in `whole`, one of each per photograph."""
    p, w = np.asarray(part, float), np.asarray(whole, float)
    return (100*p.sum()/w.sum(), *_interval(len(p), lambda k: 100*p[k].sum(1)/w[k].sum(1)))
