#!/usr/bin/env python3
"""Thin lines: what is scored, and the detectors. `thin_lines_eval.py` runs them.

Prototypes in numpy, scipy and OpenCV, not library code. A strength is larger where a dark line is
more likely.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import pathlib

import cv2
import numpy as np
import scipy.fft

SPLITS = pathlib.Path(__file__).resolve().parent.parent / "datasets" / "splits"
MARGIN = 3  # a mark is widened by this many pixels
BORDER = 4
NEAR = [(y, x) for y in range(-3, 4) for x in range(-3, 4) if x * x + y * y <= MARGIN**2]


# --- Data ---------------------------------------------------------------------------------------


@dataclasses.dataclass
class Item:
    """One image: where it is, what it was cut from, and whether it holds a defect."""

    name: str
    unit: str
    good: bool
    image: pathlib.Path
    mark: pathlib.Path | None


def items(root: pathlib.Path, dataset: str, side: str) -> list[Item]:
    """`dataset` is dagm2, dagm4, dagm6, damsegment or specurend; `side` is dev or test."""
    key = "dagm-2007" if dataset.startswith("dagm") else dataset
    names = json.loads((SPLITS / f"{key}.json").read_text(encoding="utf-8"))[side]
    out = []
    if key == "dagm-2007":
        c = dataset[-1]
        for n in (n for n in names if n.startswith(f"Class{c}/")):
            image = root / key / f"class{c}" / f"{n}.PNG"
            mark = image.parent / "Label" / f"{image.stem}_label.PNG"
            bad = mark.is_file()
            out.append(Item(n, n, not bad, image, mark if bad else None))
    elif key == "damsegment":
        base = root / key / "extracted" / "Damage Segmentaion"
        for n in names:
            d, stem = n.split("/")
            mark = base / d / "Labels" / "Mask" / f"{stem}_mask.png"
            out.append(Item(n, n, False, base / d / "Images" / f"{stem}.jpg", mark))
    else:
        base = root / key / "extracted" / "scratch"
        for unit in names:
            for p in sorted((base / "images").glob(f"specurend_scratch_{unit}_*.png")):
                out.append(Item(p.stem, unit, False, p, base / "masks" / p.name))
    return out


def load(item: Item) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The grey image, the mark, and the pixels where a find counts neither way."""
    image = cv2.imread(str(item.image), cv2.IMREAD_GRAYSCALE)
    none = np.zeros(image.shape, bool)
    if item.mark is None:
        return image, none, none
    if "damsegment" in item.image.parts:
        blue, green, red = np.moveaxis(cv2.imread(str(item.mark)) > 127, 2, 0)
        return image, red & ~green & ~blue, blue & ~green & ~red
    return image, cv2.imread(str(item.mark), cv2.IMREAD_GRAYSCALE) > 0, none


def widen(mask: np.ndarray) -> np.ndarray:
    disk = np.zeros((2 * MARGIN + 1,) * 2, np.uint8)
    for y, x in NEAR:
        disk[y + MARGIN, x + MARGIN] = 1
    return cv2.dilate(mask.astype(np.uint8), disk) > 0


def centre_line(mark: np.ndarray) -> np.ndarray:
    """Points (y, x) of the skeleton of the mark."""
    from skimage.morphology import skeletonize

    return np.argwhere(skeletonize(mark))


def inner(strength: np.ndarray) -> np.ndarray:
    """0 in the outer `BORDER` pixels: some images have a dark frame of one pixel."""
    out = np.zeros_like(strength)
    b = BORDER
    out[b:-b, b:-b] = strength[b:-b, b:-b]
    return out


# --- Finds --------------------------------------------------------------------------------------


def regions(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels of the 8-connected regions, and the area and the length of each; label 0 has none.
    The length is the diagonal of the bounding box."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), None, None, None, 8)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    length = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    area[0], length[0] = 0, 0
    return labels, area, length


def kept(area: np.ndarray, length: np.ndarray, select: tuple[str, int]) -> np.ndarray:
    return (area if select[0] == "area" else length) >= select[1]


def image_scores(strength: np.ndarray, selects: list[tuple[str, int]]) -> list[float]:
    """Per selection, the largest threshold at which `strength >= threshold` holds a find, to 1% of
    the number of pixels above it; 0 when none does."""
    values = np.sort(strength[strength > 0])[::-1]

    @functools.lru_cache(maxsize=None)
    def largest(rank: int) -> tuple[int, float]:
        _, area, length = regions(strength >= values[rank])
        return int(area.max()), float(length.max())

    out = []
    for select in selects:
        k, high = 0 if select[0] == "area" else 1, 16
        while high < values.size and largest(high)[k] < select[1]:
            high *= 2
        low, high = -1 if high == 16 else high // 2, min(high, values.size - 1)
        if values.size == 0 or largest(high)[k] < select[1]:
            out.append(0.0)
            continue
        while high - low > max(1, low // 100):
            mid = (low + high) // 2
            low, high = (low, mid) if largest(mid)[k] >= select[1] else (mid, high)
        out.append(float(values[high]))
    return out


def finds(strength, threshold, mark, ignore, line, selects) -> list[tuple[bool, int, float]]:
    """Per selection: whether a find hits the mark, the number of false finds, and the share of the
    centre line `line` near a hit. `mark` is widened already."""
    labels, area, length = regions(strength > threshold)
    n = area.size
    inside = np.bincount(labels[mark], minlength=n)
    hit = 2 * inside >= np.maximum(area, 1)
    skip = 2 * (inside + np.bincount(labels[ignore & ~mark], minlength=n)) >= np.maximum(area, 1)
    if len(line):
        h, w = labels.shape
        y, x = line[:, :1] + [[p[0] for p in NEAR]], line[:, 1:] + [[p[1] for p in NEAR]]
        near = labels[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    out = []
    for select in selects:
        keep = kept(area, length, select)
        good = keep & hit
        share = float(good[near].any(1).mean()) if len(line) else 0.0
        out.append((bool(good.any()), int((keep & ~hit & ~skip).sum()), share))
    return out


# --- Baselines: what the library has --------------------------------------------------------------


def smoothed(image: np.ndarray, sigma: float) -> np.ndarray:
    image = image.astype(np.float32)
    if sigma == 0:
        return image
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def local(image: np.ndarray, radius: int, sigma: float, relative: bool) -> np.ndarray:
    """The local mean less the smoothed image, in grey levels or in local standard deviations."""
    size = (2 * radius + 1,) * 2
    f = image.astype(np.float64)
    mean = cv2.boxFilter(f, -1, size, borderType=cv2.BORDER_REPLICATE)
    d = mean - smoothed(image, sigma)
    if relative:
        square = cv2.boxFilter(f * f, -1, size, borderType=cv2.BORDER_REPLICATE)
        d = d / np.sqrt(np.maximum(square - mean * mean, 1.0))
    return np.maximum(d, 0).astype(np.float32)


def black_hat(image: np.ndarray, radius: int, sigma: float) -> np.ndarray:
    box = np.ones((2 * radius + 1,) * 2, np.uint8)
    return cv2.morphologyEx(smoothed(image, sigma), cv2.MORPH_BLACKHAT, box,
                            borderType=cv2.BORDER_REPLICATE)


# --- Candidates -----------------------------------------------------------------------------------


def ridge(image: np.ndarray, width: float) -> np.ndarray:
    """Steger's ridge strength: the largest second derivative of the smoothed image."""
    s = max(width / np.sqrt(12), 0.7)
    r = int(np.ceil(4 * s))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x * x / (2 * s * s))
    g /= g.sum()
    first = x * g / (x * x * g).sum()
    second = (x * x / s**2 - 1) * g
    second -= second.mean()
    second *= 2 / (second * x * x).sum()
    f = image.astype(np.float64)

    def d(kx, ky):
        return cv2.sepFilter2D(f, cv2.CV_64F, kx, ky, borderType=cv2.BORDER_REPLICATE)

    xx, yy, xy = d(second, g), d(g, second), d(first, first)
    return np.maximum((xx + yy) / 2 + np.hypot((xx - yy) / 2, xy), 0).astype(np.float32)


@functools.lru_cache(maxsize=8)
def bank(shape: tuple[int, int], width: float, reach: float, angles: int) -> np.ndarray:
    """Fourier transforms of kernels that are a negative second derivative of a Gaussian across the
    line and a Gaussian along it, one per direction, each of unit energy."""
    s = max(width / np.sqrt(12), 0.7)
    fy = 2 * np.pi * scipy.fft.fftfreq(shape[0])[:, None]
    fx = 2 * np.pi * scipy.fft.rfftfreq(shape[1])[None]
    out = []
    for t in np.pi * np.arange(angles) / angles:  # t: direction of the line
        along, across = fx * np.cos(t) + fy * np.sin(t), -fx * np.sin(t) + fy * np.cos(t)
        k = across**2 * np.exp(-((s * across) ** 2 + (reach * along) ** 2) / 2)
        out.append(k / np.sqrt((k * k).mean()))
    return np.array(out, np.float32)


def oriented_stack(image, width, reach, angles) -> np.ndarray:
    pad = int(np.ceil(3 * max(reach, width)))
    f = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT_101).astype(np.float32)
    shape = tuple(scipy.fft.next_fast_len(n, real=True) for n in f.shape)
    f = scipy.fft.rfft2(f - f.mean(), shape)
    # A dark line lowers the image; across**2 is minus a second derivative, so the sign is turned.
    k = bank(shape, width, reach, angles)
    r = scipy.fft.irfft2(-f * k, shape)
    return r[:, pad : pad + image.shape[0], pad : pad + image.shape[1]]


def normalised(image, width, reach, angles, window, floor) -> np.ndarray:
    """The response in each direction, in units of its own spread: the root mean square of the same
    direction in a square of radius `window`, or in the whole image for 0. `floor`, the response to
    white noise in grey levels, bounds the spread from below."""
    r = oriented_stack(image, width, reach, angles)
    if window is None:
        return r
    for one in r:
        if window:
            size = (2 * window + 1,) * 2
            v = cv2.boxFilter(one * one, -1, size, borderType=cv2.BORDER_REFLECT_101)
        else:
            v = float((one * one).mean())
        one /= np.sqrt(v + floor * floor)
    return r


def oriented(image, width, reach, angles=24, window=0, floor=1.0) -> np.ndarray:
    """The largest response over the directions."""
    return np.maximum(normalised(image, width, reach, angles, window, floor).max(0), 0)


def path(image, width, reach, angles=24, window=0, floor=1.0, step=4, steps=4, decay=0.8):
    """The largest mean response along a path that turns by at most one direction per step."""
    z = np.maximum(normalised(image, width, reach, angles, window, floor), 0)
    z = np.concatenate([z, z])  # a line in direction a, and the same run the other way
    f, n = z, 2 * angles
    for _ in range(steps):
        g = np.empty_like(z)
        for a in range(n):
            dx, dy = step * np.cos(np.pi * a / angles), step * np.sin(np.pi * a / angles)
            best = np.maximum(np.maximum(f[a - 1], f[a]), f[(a + 1) % n])
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            g[a] = z[a] + decay * cv2.warpAffine(best, m, best.shape[::-1])
        f = g
    total = (f[:angles] + f[angles:] - z[:angles]).max(0)
    return total / (1 + 2 * sum(decay**k for k in range(1, steps + 1)))
