"""Strict paired-caliper bounds and reusable-result regressions."""

import numpy as np
import pytest

import vision_metrology as vm


def bar_image():
    image = np.full((48, 64), 20, dtype=np.uint8)
    image[:, 20:41] = 200
    return image


def config(derivative="dog", off_image="reject"):
    return vm.MeasureConfig(
        threshold=0.01,
        derivative=derivative,
        off_image=off_image,
    )


@pytest.mark.parametrize("derivative", ["dog", "smooth_central", "continuous"])
def test_pairs_clear_on_clipped_scan_and_reuse(derivative):
    image = bar_image()
    cal = vm.Caliper.strip(
        (10.0, 24.0), (53.0, 24.0), samples=44, across=1,
        config=config(derivative),
    )

    assert len(cal.measure_pairs(image)) == 1
    if derivative == "continuous":
        # Endpoints are inside but the derivative kernel crosses the border.
        cal.move_to_strip((0.0, 24.0), (63.0, 24.0), samples=64, across=1)
        assert not cal.measure_pairs(image)
    cal.move_to_strip((-5.0, 24.0), (58.0, 24.0), samples=64, across=1)
    assert cal.measure_pairs(image) == []
    with pytest.raises(vm.MeasureRejected, match="off_image"):
        cal.measure(image)
    assert cal.explain(image).reject == "off_image"

    cal.move_to_strip((10.0, 24.0), (53.0, 24.0), samples=44, across=1)
    assert len(cal.measure_pairs(image)) == 1


def test_pairs_reject_when_only_across_width_is_clipped():
    image = bar_image()
    cal = vm.Caliper.strip(
        (0.0, 2.0), (63.0, 2.0), half_width=3.0, samples=64, across=7,
        config=config(),
    )
    assert cal.measure_pairs(image) == []
    assert cal.explain(image).reject == "off_image"


def test_pairs_fill_mode_measures_clipped_profile():
    image = bar_image()
    cal = vm.Caliper.strip(
        (-5.0, 24.0), (58.0, 24.0), samples=64, across=1,
        config=config(off_image="fill"),
    )
    assert len(cal.measure_pairs(image)) == 1
