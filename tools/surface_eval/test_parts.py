"""The statistics of `parts.py`: weights are repetitions, and the baseline is a mean over its rows."""

import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import auc  # noqa: E402
from parts import Auc, threshold  # noqa: E402


def test_weights_are_repetitions_and_rows_are_averaged():
    rng = np.random.default_rng(0)
    good, bad = rng.integers(0, 9, (3, 7)).astype(float), rng.integers(3, 12, (3, 5)).astype(float)
    good[1, 2] = np.nan  # the part that row 1 was compared with
    q = Auc({"scores": {"good": {"one": good}, "defective": {"one": bad}}}, "one")
    wg, wb, wt = rng.integers(0, 3, 7), rng.integers(1, 3, 5), np.array([2, 0, 1])
    each = []
    for g, b in zip(good, bad):
        g = np.repeat(g, wg)
        each.append(auc(g[~np.isnan(g)], np.repeat(b, wb)))
    assert q.rows(wg, wb) == pytest.approx(each)
    assert q.mean(wg, wb, wt) == pytest.approx((2 * each[0] + each[2]) / 3)
    one = Auc({"scores": {"good": {"m": good[0]}, "defective": {"m": bad[0]}}}, "m")
    assert one.mean(wg, wb, wt) == pytest.approx(each[0])


def test_threshold_lets_one_good_part_alarm():
    assert threshold(np.array([3.0, np.nan, 1.0, 2.0])) == 2.0
