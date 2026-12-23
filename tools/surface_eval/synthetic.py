#!/usr/bin/env python3
"""A synthetic part with known defects: what is found, by contrast, size, shift and light.

    python -I tools/surface_eval/synthetic.py
"""

from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np
import vision_metrology as vm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import score  # noqa: E402

SIDE, NOISE, FINE = 256, 3.0, 4  # pixels, grey levels, and how much finer the part is drawn
PAD = 8  # pixels drawn around the image, for shifts
CONTRASTS, SIZES = (1, 2, 3, 5, 10), (2, 5, 10, 20, 40)
AREA, REPEATS, GOOD = 4, 24, 100


def draw() -> np.ndarray:
    """Texture, bars and disks with edges about 1 px wide, `FINE` times too large."""
    rng = np.random.default_rng(7)
    n = FINE * (SIDE + 2 * PAD)
    img = cv2.GaussianBlur(rng.normal(size=(n, n)).astype(np.float32), (0, 0), 14)
    img = 110 + 8 * img / img.std()
    for i in range(5):
        cv2.rectangle(img, (60 + 200 * i, 120), (140 + 200 * i, 420), 170.0 if i % 2 else 60.0, -1)
        cv2.circle(img, (110 + 210 * i, 750), 50 + 8 * i, 175.0 if i % 2 else 55.0, -1)
    return cv2.GaussianBlur(img, (0, 0), 3.2)


PART = draw()


def photograph(rng, shift: float, defect=None, gain=1.0, offset=0.0) -> np.ndarray:
    """The part moved by up to `shift` px along x and y, with noise, as uint8. A defect is
    `(contrast in units of the noise, diameter in px)`, at a random place."""
    part = PART
    if defect is not None:
        contrast, size = defect
        x, y = rng.uniform(30, SIDE - 30, 2)
        ys, xs = np.mgrid[:PART.shape[0], :PART.shape[1]]
        r = np.hypot(xs / FINE - PAD - x, ys / FINE - PAD - y)
        part = PART + rng.choice([-1, 1]) * contrast * NOISE * np.clip(
            (size / 2 - r) * FINE + 0.5, 0, 1).astype(np.float32)
    dx, dy = rng.uniform(-shift, shift, 2)
    half = (FINE - 1) / 2
    to_fine = np.float32([[FINE, 0, FINE * (PAD - dx) + half], [0, FINE, FINE * (PAD - dy) + half]])
    img = cv2.warpAffine(cv2.blur(part, (FINE, FINE)), to_fine, (SIDE, SIDE),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    noisy = gain * (img + rng.normal(0, NOISE, img.shape)) + offset
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def table(title: str, learn_shift: float, test_shift: float, tolerance: float,
          images: int = 20, fit_light: bool = False, relit: bool = False) -> None:
    rng = np.random.default_rng(1)
    reference = vm.ReferenceModel(SIDE, SIDE)
    for _ in range(images):
        reference.add(photograph(rng, learn_shift))
    any_ = vm.Limit(0.0, 0.0)
    inspector = vm.SurfaceInspector(reference, vm.InspectConfig(
        bright=any_, dark=any_, shift_tolerance=tolerance, fit_light=fit_light))
    unit = np.maximum(2.0, reference.spread())

    def measure(defect=None) -> float:
        light = (rng.uniform(0.85, 1.15), rng.uniform(-10, 10)) if relit else (1.0, 0.0)
        found = inspector.inspect(photograph(rng, test_shift, defect, *light))
        return score(np.abs(found.deviation) / unit, AREA)

    good = np.sort([measure() for _ in range(GOOD)])
    limit = good[-6]  # 5 of 100 good images raise an alarm
    print(f"\n{title}. Limit {limit:.1f} times the spread.\n")
    print("| Contrast / noise | " + " | ".join(f"{s} px" for s in SIZES) + " |")
    print("|---" * (len(SIZES) + 1) + "|")
    for c in CONTRASTS:
        cells = [sum(measure((c, s)) > limit for _ in range(REPEATS)) / REPEATS for s in SIZES]
        print(f"| {c} | " + " | ".join(f"{100 * v:.0f}%" for v in cells) + " |", flush=True)


def main() -> int:
    table("Good and inspected images within 0.25 px", 0.25, 0.25, 0.0)
    table("Good and inspected images within 1 px", 1.0, 1.0, 0.0)
    table("Good images within 0.25 px, inspected ones within 1 px", 0.25, 1.0, 0.0)
    table("The same, with a shift tolerance of 1 px", 0.25, 1.0, 1.0)
    table("Light changing by 15% and 10 levels", 0.25, 0.25, 0.0, relit=True)
    table("The same, with the light fitted", 0.25, 0.25, 0.0, relit=True, fit_light=True)
    table("5 good images within 0.25 px", 0.25, 0.25, 0.0, images=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
