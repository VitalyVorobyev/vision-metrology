"""Desired API contracts. Strict XPASS forces removal of each marker on repair."""

import numpy as np
import pytest

import vision_metrology as vm


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="constructor collapses None into omitted")
def test_explicit_none_means_unlimited():
    assert vm.ShapeSearchConfig().max_matches == 1
    assert vm.ShapeSearchConfig(max_matches=None).max_matches is None


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="pair path ignores strict bounds")
def test_pairs_honor_off_image_rejection():
    image = np.full((48, 64), 20, dtype=np.uint8)
    image[:, 20:41] = 200
    cfg = vm.MeasureConfig(off_image="reject")
    cal = vm.Caliper.strip((-5.0, 24.0), (58.0, 24.0), half_width=4.0, config=cfg)
    with pytest.raises(vm.MeasureRejected, match="off_image"):
        cal.measure(image)
    assert not cal.measure_pairs(image)
