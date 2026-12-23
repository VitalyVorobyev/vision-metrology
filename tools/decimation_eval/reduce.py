"""Reduce a high-resolution photograph by area averaging, at a known subpixel offset.

Pixel-centre convention: source pixel `X` has its centre at `X`. Output pixel `x` of the
reduction by `n` at offset `i` averages the source pixels `i + n x` to `i + n x + n - 1`, so
a source position `X` lies at `x = (X - i - (n - 1) / 2) / n`. Raising the offset by one
source pixel moves the content by exactly `-1/n` output pixels.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

PSF_SIGMA = 0.6  # output pixels


def blur(source, n, psf):
    """`source` as float32, behind a Gaussian of `PSF_SIGMA` output pixels if `psf` is 'lens'."""
    source = np.asarray(source, np.float32)
    return gaussian_filter(source, PSF_SIGMA * n, mode='nearest') if psf == 'lens' else source


def average(source, n, i, j):
    """Area average `n` x `n` at the offset `(i, j)` in x and y, 0 <= i, j < n. The size does
    not depend on the offset."""
    h, w = ((s - n + 1) // n for s in source.shape)
    return source[j:j + n*h, i:i + n*w].reshape(h, n, w, n).mean(axis=(1, 3), dtype=np.float64)


def quantize(image, noise=0., rng=None):
    """Add Gaussian noise of `noise` grey levels, round and clip to `uint8`."""
    if noise:
        image = image + rng.normal(0., noise, image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def to_output(points, n, i=0, j=0):
    """Source positions `(..., 2)` in the pixels of the reduction."""
    return (np.asarray(points, float) - (i, j) - (n - 1)/2) / n


def to_source(points, n, i=0, j=0):
    return np.asarray(points, float)*n + (i, j) + (n - 1)/2


def offsets(n, per_axis=4):
    """The offsets `(i, j)` of the grid: `per_axis` equal steps of a pixel along each axis."""
    assert n % per_axis == 0
    step = n // per_axis
    return [(i, j) for j in range(0, n, step) for i in range(0, n, step)]
