"""`MetrologyResult.inliers` names the edges the fit used."""

from __future__ import annotations

import numpy as np

import vision_metrology as vm


def _disc_with_a_bump() -> np.ndarray:
    """A disc of radius 30 at (64, 64) with a bright square on its right side, so the
    caliper there finds an edge 8 px outside the rim."""
    ys, xs = np.mgrid[0:128, 0:128].astype(np.float32)
    cover = np.clip(30.5 - np.hypot(xs - 64.0, ys - 64.0), 0.0, 1.0)
    img = (20.0 + 180.0 * cover).round().astype(np.uint8)
    img[58:71, 88:103] = 200
    return img


def _measure(fit: vm.FitConfig) -> vm.MetrologyResult:
    model = vm.MetrologyModel()
    model.add(
        vm.MetrologyObject(
            shape=vm.MetrologyShape.circle((64.0, 64.0), 30.0),
            n_calipers=16,
            caliper_half_len=12.0,
            caliper_half_width=2.0,
            measure=vm.MeasureConfig(select="strongest"),
            fit=fit,
        )
    )
    return model.apply(_disc_with_a_bump(), x=0.0, y=0.0)[0]


def test_inliers_list_every_hit_without_a_robust_loss():
    result = _measure(vm.FitConfig())
    assert result.inliers == list(range(len(result.hits)))
    assert len(result.inliers) == result.n_used


def test_inliers_leave_out_what_the_robust_loss_rejected():
    result = _measure(vm.FitConfig(loss="tukey", loss_scale=2.0))
    assert len(result.hits) == 16
    assert result.inliers == list(range(1, 16)), "the first caliper looks at the bump"
    assert len(result.inliers) == result.n_used
