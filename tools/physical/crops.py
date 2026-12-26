"""Cuts the three crops of the test in CI and prints the constants that it holds.

    python tools/physical/crops.py DATA --cache DIR --out docs/assets/sources

Camera 1 at the heights 0 (teach), -5 and +5 mm (measure). None of the three calibrated, and the
plane of each comes from corners that OpenCV found, triangulated from both cameras.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import table as B
import targets as T

NAMES = {0: "checker_teach.png", -5: "checker_low.png", 5: "checker_high.png"}
MARGIN = 45
# More of the image on the left and at the top, so that the square lies elsewhere in each crop.
SHIFT = {0: (0, 0), -5: (64, 28), 5: (22, 71)}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data")
    args.add_argument("--cache", required=True)
    args.add_argument("--out", required=True)
    args = args.parse_args()
    found = B.detections(args.data, args.cache)
    rig = B.Rig(found, B.DEV)
    views = {z: B.square_corners(found[(0, 0, 0, z)], B.SIZE) for z in NAMES}
    # The square nearest to the middle that has the next but one along both axes, at all heights.
    fit = [s for s in views[0] if all(q in v for v in views.values() for q in (s, (s[0] + 2, s[1]), (s[0], s[1] + 2)))]
    first = min(fit, key=lambda s: sum(np.linalg.norm(v[s].mean(0) - [1024, 768]) for v in views.values()))
    print(f"// square {first}")
    k, d = rig.solved[0]
    print(f"// fx {k[0, 0]:.3f} fy {k[1, 1]:.3f} cx {k[0, 2]:.3f} cy {k[1, 2]:.3f} k1 k2 p1 p2 k3 {[float(f'{v:.6g}') for v in d[:5]]}")
    for z, name in NAMES.items():
        corners = [views[z][s] for s in (first, (first[0] + 2, first[1]), (first[0], first[1] + 2))]
        lo = (np.min([c.min(0) for c in corners], 0) - MARGIN - SHIFT[z]).astype(int)
        hi = (np.max([c.max(0) for c in corners], 0) + MARGIN).astype(int)
        image = cv2.imread(str(T.table_frames(args.data)[(0, 0, 0, z)]), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(Path(args.out) / name), image[lo[1] : hi[1], lo[0] : hi[0]], [cv2.IMWRITE_PNG_COMPRESSION, 9])
        pose = rig.plane(found, (0, 0, z))[0]
        turn = cv2.Rodrigues(pose[:3, :3])[0].ravel()
        print(f"// {name}: at {tuple(int(v) for v in lo)}, pose t {np.round(pose[:3, 3], 4).tolist()} r {np.round(turn, 6).tolist()}")
        for label, c in list(zip(("first", "along x", "along y"), corners))[: 3 if z == 0 else 1]:
            print(f"//   {label}: {np.round(c - lo, 1).tolist()}")


if __name__ == "__main__":
    main()
