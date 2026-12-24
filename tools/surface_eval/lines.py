#!/usr/bin/env python3
"""Line-like defects on textures: does a ridge detector beat a local threshold?

    python -I tools/surface_eval/lines.py --data-root data

DAGM 2007, development images of the committed split only. The ridge detector is a prototype in
numpy, after Steger (1998): a point is on a line where the second derivative across it, of the
image smoothed by a Gaussian, has its extreme within the pixel.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import vision_metrology as vm

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import auc, score  # noqa: E402

SIGMAS = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
LENGTHS = (10, 20, 40)
RADII = (7, 15, 31)
SMOOTH = (0.0, 2.0, 4.0)
AREAS = (16, 64, 256)


def kernels(sigma: float) -> list[np.ndarray]:
    """Gaussian and its first two derivatives, exact on constants, ramps and parabolas."""
    r = int(np.ceil(4 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-x * x / (2 * sigma * sigma))
    g /= g.sum()
    first = x * g / (x * x * g).sum()
    second = (x * x / sigma**2 - 1) * g
    second -= second.mean()
    second *= 2 / (second * x * x).sum()
    return [g, first, second]


def ridge(image: np.ndarray, sigma: float, polarity: str) -> np.ndarray:
    """The second derivative across the line at its centre pixels, 0 elsewhere."""
    k = kernels(sigma)
    img = image.astype(np.float64) * (1 if polarity == "dark" else -1)

    def d(i: int, j: int) -> np.ndarray:
        return cv2.sepFilter2D(img, cv2.CV_64F, k[i], k[j], borderType=cv2.BORDER_REPLICATE)

    xx, yy, xy, gx, gy = d(2, 0), d(0, 2), d(1, 1), d(1, 0), d(0, 1)
    strength = (xx + yy) / 2 + np.hypot((xx - yy) / 2, xy)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)  # across the line
    nx, ny = np.cos(angle), np.sin(angle)
    t = -(gx * nx + gy * ny) / np.maximum(strength, 1e-9)
    on = (strength > 0) & (np.abs(t * nx) <= 0.6) & (np.abs(t * ny) <= 0.6)
    return np.where(on, strength, 0)


def local(image: np.ndarray, radius: int, sigma: float, polarity: str) -> np.ndarray:
    smooth = vm.gaussian(image, sigma) if sigma else image.astype(np.float32)
    d = smooth - vm.local_stats(image, radius).mean
    return {"absolute": np.abs(d), "dark": np.maximum(-d, 0), "bright": np.maximum(d, 0)}[polarity]


def bootstrap(a, b) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(2000):
        i, j = (rng.integers(0, len(v), len(v)) for v in a)
        draws.append(auc(a[0][i], a[1][j]) - auc(b[0][i], b[1][j]))
    return tuple(np.percentile(draws, [2.5, 97.5]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    root = parser.parse_args().data_root / "dagm-2007"
    dev = json.loads((HERE.parent / "datasets/splits/dagm-2007.json").read_text())["dev"]
    print("| Class | Method | AUC | Settings | Ridge minus this |\n|---|---|---|---|---|")
    for c in (2, 4, 6):
        good, bad = [], []
        for name in (n for n in dev if n.startswith(f"Class{c}/")):
            path = root / f"class{c}" / f"{name}.PNG"
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            labelled = (path.parent / "Label" / f"{path.stem}_label.PNG").exists()
            (bad if labelled else good).append(image)
        families = {
            "ridge": (ridge, SIGMAS, ("dark", "bright"), LENGTHS),
            "local, absolute": (local, RADII, SMOOTH, ("absolute",), AREAS),
            "local, one side": (local, RADII, SMOOTH, ("dark", "bright"), AREAS),
        }
        best = {}
        with ThreadPoolExecutor(4) as pool:
            for name, (method, *grid, sizes) in families.items():
                for setting in itertools.product(*grid):
                    def scores(image, method=method, setting=setting, sizes=sizes):
                        strength = method(image, *setting)
                        return [score(strength, size) for size in sizes]

                    g, b = (np.array(list(pool.map(scores, v))) for v in (good, bad))
                    for k, size in enumerate(sizes):
                        value = auc(g[:, k], b[:, k])
                        if name not in best or value > best[name][0]:
                            best[name] = (value, (*setting, size), (g[:, k], b[:, k]))
        for name, (value, setting, s) in best.items():
            low, high = bootstrap(best["ridge"][2], s)
            text = "" if name == "ridge" else (
                f"{best['ridge'][0] - value:+.3f} ({low:+.3f} to {high:+.3f})")
            print(f"| {c} | {name} | {value:.3f} | {setting} | {text} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
