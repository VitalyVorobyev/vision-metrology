# Run: python examples/python/laser_and_edge1d.py
"""Compare 1-D Edge1DDetector / LevelCrossing1D and extract a saturated laser stripe."""

import numpy as np
import vision_metrology as vm


def main() -> None:
    # 1. Asymmetric blurred step profile in 1-D.
    x = np.arange(128, dtype=np.float32)
    step = (180.0 / (1.0 + np.exp(-(x - 63.4) / 1.4)) + 30.0).astype(np.float32)

    det1d = vm.Edge1DDetector(sigma=1.2)
    peaks = det1d.detect(step, vm.Edge1DConfig(sigma=1.2, pos_thresh=8.0, neg_thresh=8.0))
    assert len(peaks) == 1
    assert abs(peaks[0].x - 63.4) < 0.05

    lc = vm.LevelCrossing1D()
    left_lvl, right_lvl = lc.end_levels(step, count=8)
    cross = lc.half_contrast(step, seed=63.0)
    assert cross is not None
    print(
        f"1-D step: peak={peaks[0].x:.4f}, half-contrast={cross.x:.4f} "
        f"(levels {left_lvl:.1f} -> {right_lvl:.1f})"
    )
    assert abs(cross.x - 63.4) < 0.08

    # 2. Clipped bright Gaussian laser stripe in 2-D.
    h, w = 120, 200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    true_cx = 100.0 + 18.0 * np.sin(yy * 0.04)
    img = np.clip(28.0 + 310.0 * np.exp(-0.5 * ((xx - true_cx) / 2.2) ** 2), 0, 255).astype(np.uint8)

    cfg = vm.LaserExtractConfig(min_width=2.0, max_width=12.0, sigma=1.1)
    line = vm.extract_laser_line(img, config=cfg)
    pts = line.points()
    mean_err = np.mean([abs(p[0] - (100.0 + 18.0 * np.sin(p[1] * 0.04))) for p in pts])
    print(f"Laser line: {len(pts)}/{h} valid scan lines, mean centerline error {mean_err:.4f} px")
    assert len(pts) == h and mean_err < 0.12
    print("All assertions passed.")


if __name__ == "__main__":
    main()
