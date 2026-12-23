"""What the scripts here share: the split, the score of an image, and the statistics."""

from __future__ import annotations

import hashlib

import numpy as np
import vision_metrology as vm

FOLDS = 5


def split(product: str, label: str, parts: list[str]) -> tuple[list[str], list[str]]:
    """The development and the test parts, each in the order of their rank."""

    def rank(part: str) -> str:
        return hashlib.sha256(f"surface-v1|{product}|{label}|{part}".encode()).hexdigest()

    order = sorted(parts, key=rank)
    k = 26 if label == "good" else round(len(order) / 3)
    return order[:k], order[k:]


def has_region(mask: np.ndarray, area: int) -> bool:
    labels, n = vm.label_components(mask.astype(np.uint8), 8)
    return n > 0 and any(s.pixel_count >= area for s in vm.component_stats(labels, n))


def score(strength: np.ndarray, area: int) -> float:
    """The largest threshold at which `strength >= threshold` still holds a region of `area` or
    more pixels, 8-connected; 0 when none does."""
    values = np.sort(strength[strength > 0])[::-1]
    if values.size < area or not has_region(strength > 0, area):
        return 0.0
    # More pixels only join regions, so the first rank that holds one is found by halving.
    low, high = area - 1, area - 1
    while not has_region(strength >= values[high], area):
        low, high = high + 1, min(2 * high + 1, values.size - 1)
    while low < high:
        mid = (low + high) // 2
        if has_region(strength >= values[mid], area):
            high = mid
        else:
            low = mid + 1
    return float(values[low])


def auc(good: np.ndarray, bad: np.ndarray) -> float:
    """The chance that a defective image scores higher than a good one; a tie counts half."""
    g, b = np.asarray(good)[:, None], np.asarray(bad)[None]
    return float((b > g).mean() + 0.5 * (b == g).mean())


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% interval of a rate of `k` in `n`."""
    z, p = 1.959964, k / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    d = 1 + z * z / n
    return max(0.0, (centre - half) / d), min(1.0, (centre + half) / d)
