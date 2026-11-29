# Run: python examples/python/masked_registration.py
"""Masked subpixel translation registration excluding foreground occluders."""

import numpy as np
import vision_metrology as vm


def analytic_texture(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Rich multi-frequency texture with sharp correlation peak."""
    tex = (
        100.0
        + 25.0 * np.sin(0.17 * xx + 0.13 * yy)
        + 20.0 * np.cos(0.08 * xx - 0.21 * yy)
        + 15.0 * np.sin(0.31 * xx + 0.07 * yy)
        + 10.0 * np.cos(0.03 * xx + 0.39 * yy)
    )
    return tex.astype(np.float32)


def main() -> None:
    h, w = 192, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx_true, dy_true = 3.45, -2.18

    prev = analytic_texture(xx, yy)
    # Content at `p` in previous moves to `p + (dx_true, dy_true)` in current:
    curr = analytic_texture(xx - dx_true, yy - dy_true) * 1.15 + 12.0

    # Place a bogus static foreground block in the center that does NOT move!
    prev[64:128, 96:160] = 240.0
    curr[64:128, 96:160] = 240.0

    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[60:132, 92:164] = 0

    est = vm.TranslationEstimator()
    res = est.estimate(prev, curr, previous_mask=mask, current_mask=mask)
    print(f"Status: {res.status}, shift={res.shift}, residual_rms={res.residual_rms}")
    assert res.status == "accepted" and res.shift is not None
    err_x = abs(res.shift[0] - dx_true)
    err_y = abs(res.shift[1] - dy_true)
    assert err_x < 0.05 and err_y < 0.05, f"unexpected error: ({err_x}, {err_y})"
    print(f"Subpixel error: ({err_x:.4f}, {err_y:.4f}) px — all assertions passed.")


if __name__ == "__main__":
    main()
