"""Strict paired-caliper bounds and reusable-result regressions."""

import numpy as np
import pytest

import vision_metrology as vm


def bar_image():
    image = np.full((48, 64), 20, dtype=np.uint8)
    image[:, 20:41] = 200
    return image


def config(derivative="derivative_of_gaussian", off_image="reject"):
    return vm.MeasureConfig(
        threshold=0.01,
        derivative=derivative,
        off_image=off_image,
    )


def off_image(cal, image):
    with pytest.raises(vm.MeasureRejected, match="off_image"):
        cal.measure_pairs(image)


@pytest.mark.parametrize("derivative", ["derivative_of_gaussian", "smooth_then_central", "continuous"])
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
        off_image(cal, image)
    cal.move_to_strip((-5.0, 24.0), (58.0, 24.0), samples=64, across=1)
    off_image(cal, image)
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
    off_image(cal, image)
    assert cal.explain(image).reject == "off_image"


def test_pairs_fill_mode_measures_clipped_profile():
    image = bar_image()
    cal = vm.Caliper.strip(
        (-5.0, 24.0), (58.0, 24.0), samples=64, across=1,
        config=config(off_image="fill"),
    )
    assert len(cal.measure_pairs(image)) == 1


@pytest.mark.parametrize("degrees", [15, 30, 45])
@pytest.mark.parametrize("mode", ["reject", "fill"])
def test_oblique_bar_width_across_clipped_strip_reuse(degrees, mode):
    # Independent smooth bar with half-height crossings ten pixels apart.
    theta = np.deg2rad(degrees)
    normal = np.array([np.cos(theta), np.sin(theta)])
    y, x = np.indices((65, 65))
    distance = (x - 32) * normal[0] + (y - 32) * normal[1]
    image = (0.5 + 0.4 * np.tanh(5.0 - np.abs(distance))).astype(np.float32)
    start, end = tuple(32 - 19.7 * normal), tuple(32 + 20.3 * normal)
    config = vm.MeasureConfig(
        sigma=0.5, threshold=0.01, derivative="smooth_then_central",
        kernel_radius_px=1.5, off_image=mode,
    )
    cal = vm.Caliper.strip(
        start, end, samples=81, half_width=1, across=3, config=config
    )
    (original,) = cal.measure_pairs(image)
    assert original.width == pytest.approx(10, abs=0.11)
    cal.move_to_strip(tuple(32 - 49.7 * normal), end, samples=141, half_width=1, across=3)
    if mode == "reject":
        off_image(cal, image)
        assert cal.explain(image).reject == "off_image"
    else:
        (filled,) = cal.measure_pairs(image)
        assert filled.width == pytest.approx(original.width, abs=0.001)
    cal.move_to_strip(start, end, samples=81, half_width=1, across=3)
    (reused,) = cal.measure_pairs(image)
    assert reused.width == original.width
