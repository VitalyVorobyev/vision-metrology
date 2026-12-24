"""The score, the AUC, the intervals and the split, against their definitions."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import auc, score, split, wilson  # noqa: E402


def largest_region(mask):
    """Pixels of the largest 8-connected region, by flooding."""
    left, best = {tuple(p) for p in np.argwhere(mask)}, 0
    while left:
        stack, size = [left.pop()], 0
        while stack:
            y, x = stack.pop()
            size += 1
            near = {(y + j, x + i) for j in (-1, 0, 1) for i in (-1, 0, 1)} & left
            left -= near
            stack += near
        best = max(best, size)
    return best


@pytest.mark.parametrize("area", [1, 2, 5, 11])
def test_score_is_the_largest_threshold_that_still_alarms(area):
    rng = np.random.default_rng(area)
    for _ in range(40):
        strength = np.maximum(rng.normal(0, 1, (11, 14)), 0).round(1).astype(np.float32)
        levels = np.unique(strength[strength > 0])
        alarms = [v for v in levels if largest_region(strength >= v) >= area]
        assert score(strength, area) == pytest.approx(max(alarms, default=0.0))


def test_score_without_a_region():
    assert score(np.zeros((5, 5), np.float32), 1) == 0
    assert score(np.eye(2, dtype=np.float32), 3) == 0


def test_auc_counts_pairs():
    assert auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1
    assert auc(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == 0.5
    assert auc(np.array([1.0]), np.array([np.inf])) == 1


def test_wilson_interval():
    # Newcombe (1998), table I: 81 of 263 and 0 of 20.
    assert wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)


def test_split_depends_on_names_only():
    names = [f"part{k}" for k in range(50)]
    dev, test = split("X", "good", names)
    assert (dev, test) == split("X", "good", names[::-1])
    assert len(dev) == 26 and sorted(dev + test) == sorted(names)
    assert len(split("X", "defective", names)[0]) == 17
