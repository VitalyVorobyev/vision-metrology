"""Region operators through the bindings: watershed reliefs, morphology at the border and
the documented scale of distances and edge strengths."""

import numpy as np
import pytest

import vision_metrology as vm


def test_negated_distance_splits_touching_discs():
    y, x = np.mgrid[0:40, 0:64]
    left = (x - 20) ** 2 + (y - 20) ** 2 <= 144
    right = (x - 40) ** 2 + (y - 20) ** 2 <= 144
    background = np.where(left | right, 0, 255).astype(np.uint8)
    labels, n = vm.watershed(-vm.chamfer_distance(background), [(20, 20), (40, 20)])
    assert n == 2
    assert (labels[left & (x < 29)] == 1).all()
    assert (labels[right & (x > 31)] == 2).all()
    assert labels[20, 30] == 0


@pytest.mark.parametrize("shape", ["square", "disk"])
@pytest.mark.parametrize("size", [(5, 5), (1, 9), (9, 1)])
def test_close_keeps_and_open_does_not_add_at_the_border(shape, size):
    full = np.full(size, 255, np.uint8)
    mask = (np.random.default_rng(3).random(size) < 0.5).astype(np.uint8)
    for radius in (1, 2, 3):
        np.testing.assert_array_equal(vm.close_binary(full, shape, radius), full)
        assert (vm.close_binary(mask, shape, radius)[mask > 0] == 255).all()
        assert (vm.open_binary(mask, shape, radius)[mask == 0] == 0).all()


def test_documented_scales():
    seed = np.zeros((101, 101), np.uint8)
    seed[0, 0] = 1
    distance = vm.chamfer_distance(seed)
    assert distance[100, 100] == pytest.approx(400 / 3)
    assert distance[0, 100] == 100

    step = np.zeros((24, 32), np.uint8)
    step[:, 16:] = 100
    for smooth_kind, gain in [("binomial3", 12), ("none", 16)]:
        edgels = vm.detect_edges(step, vm.Edge2DConfig(smooth_kind=smooth_kind))
        assert edgels and all(e.strength == gain * 100 for e in edgels)
