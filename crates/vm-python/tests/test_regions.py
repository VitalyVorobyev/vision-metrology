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


def test_distance_is_exact():
    rng = np.random.default_rng(5)
    seeds = (rng.random((23, 31)) < 0.02).astype(np.uint8)
    ys, xs = np.nonzero(seeds)
    y, x = np.mgrid[0:23, 0:31]
    want = np.sqrt(((y[..., None] - ys) ** 2 + (x[..., None] - xs) ** 2).min(axis=2))
    np.testing.assert_array_equal(vm.euclidean_distance(seeds), want.astype(np.float32))
    assert np.isinf(vm.euclidean_distance(np.zeros((3, 4), np.uint8))).all()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_thresholds_take_every_dtype(dtype):
    img = np.array([[40, 90, 200, 80, 10, 90, 10]], dtype)
    assert vm.threshold_band(img, 80, 90).tolist() == [[0, 255, 0, 255, 0, 255, 0]]
    assert vm.threshold_hysteresis(img, 50, 150).tolist() == [[0, 255, 255, 255, 0, 0, 0]]
    assert vm.threshold_local_contrast(img, 2).dtype == np.uint8
    for call in (
        lambda: vm.threshold_band(img, 2, 1),
        lambda: vm.threshold_hysteresis(img, float("nan"), 1),
        lambda: vm.threshold_hysteresis(img, 1, 2, connectivity=6),
        lambda: vm.threshold_local_contrast(img, 0),
        lambda: vm.threshold_local_contrast(img, foreground="grey"),
    ):
        with pytest.raises(vm.ConfigError):
            call()


@pytest.mark.parametrize("dtype, scale", [(np.uint8, 1), (np.uint16, 257), (np.float32, 0.25)])
def test_otsu_at_every_depth(dtype, scale):
    img = np.random.default_rng(2).integers(0, 40, (20, 30))
    img[:, 12:] += 150
    level = int(img[:, :12].max())
    img = (img * scale).astype(dtype)
    threshold = vm.otsu_threshold(img)
    assert type(threshold) is (float if dtype is np.float32 else int)
    assert threshold == level * scale
    mask = vm.threshold_binary(img, threshold)
    np.testing.assert_array_equal(mask, np.where(img > threshold, 255, 0))
    if dtype is not np.float32:
        with pytest.raises(OverflowError):
            vm.threshold_binary(img, 70_000)


def test_print_on_unevenly_lit_paper():
    x = np.arange(60, dtype=np.float32)
    row = 220 - 2 * x - np.float32(30) * (x // 3 % 10 == 4)
    mask = vm.threshold_local_contrast(np.tile(row, (9, 1)), 6, foreground="dark")
    assert np.nonzero(mask[4])[0].tolist() == [12, 13, 14, 42, 43, 44]


def test_masks_and_selection():
    y, x = np.mgrid[0:40, 0:60]
    ring = (np.hypot(x - 20, y - 20) < 12) & (np.hypot(x - 20, y - 20) > 6)
    edge = x > 52
    mask = (ring | edge).astype(np.uint8)
    filled = vm.fill_holes(mask)
    hole = vm.combine_masks(filled, "subtract", mask)
    assert np.count_nonzero(hole) == np.count_nonzero(np.hypot(x - 20, y - 20) <= 6)
    assert np.count_nonzero(vm.fill_holes(mask, max_area=20)) == np.count_nonzero(mask)
    np.testing.assert_array_equal(vm.invert_mask(mask) > 0, mask == 0)
    with pytest.raises(vm.ConfigError, match="'xor'"):
        vm.combine_masks(mask, "and", mask)

    labels, n = vm.label_components(filled)
    assert n == 2
    inner, count = vm.remove_border_regions(labels)
    assert (count, inner.dtype) == (1, np.int32)
    np.testing.assert_array_equal(inner == 1, np.hypot(x - 20, y - 20) < 12)
    # Any labels, with gaps, from any measurement.
    sparse, count = vm.keep_regions(labels * 1_000_000, [2_000_000, 2_000_000, 5])
    assert (count, sparse.max()) == (1, 1)
    assert vm.keep_regions(labels, np.unique(labels).tolist())[1] == 2

    (circle,) = vm.inscribed_circles(inner, 1)
    assert (circle.cx, circle.cy) == (20, 20)
    assert circle.r == pytest.approx(12, abs=1)


def test_gray_features_of_a_spot():
    y, x = np.mgrid[0:30, 0:40]
    img = np.full((30, 40), 40, np.uint16)
    img[10:14, 20:26] = 1000
    img[10:14, 25] = 2000
    labels, n = vm.label_components((img > 500).astype(np.uint8))
    (spot,) = vm.gray_features(labels, n, img)
    values = img[labels > 0].astype(float)
    assert (spot.label, spot.pixel_count, spot.min, spot.max) == (1, 24, 1000, 2000)
    assert spot.mean == pytest.approx(values.mean())
    assert spot.deviation == pytest.approx(values.std())
    assert spot.contrast == pytest.approx(values.mean() - 40)
    want = (values * x[labels > 0]).sum() / values.sum()
    assert spot.weighted_centroid == pytest.approx((want, 11.5))
    assert vm.gray_features(labels, n, img, ring_width=0)[0].contrast is None
    with pytest.raises(ValueError):
        vm.gray_features(labels, n, img[:-1])
