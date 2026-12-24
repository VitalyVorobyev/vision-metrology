"""Images, masks and regions: each argument reaches the library, and each result comes back
in its field, dtype and unit."""

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest
import vision_metrology as vm
from numpy.lib.stride_tricks import sliding_window_view
from test_array_inputs import AFFINE, noise

DTYPES = pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

BORDERS = [("clamp", {"mode": "edge"}), ("reflect101", {"mode": "reflect"}),
           ("constant", {"constant_values": 77})]
GRAY = ["erode_gray", "dilate_gray", "open_gray", "close_gray", "morph_gradient", "top_hat",
        "black_hat"]
FILTERS = {**dict.fromkeys(["box_mean", "median", *GRAY], 2), "binomial": 4, "gaussian": 1.5}


@pytest.mark.parametrize("border, pad", BORDERS, ids=[b for b, _ in BORDERS])
def test_a_filter_takes_its_size_and_its_border(border, pad):
    img = noise()
    around = np.pad(img, 10, **pad)
    inside = (slice(10, -10),) * 2
    workspace = vm.FilterWorkspace()
    for name, size in FILTERS.items():
        got = getattr(vm, name)(img, size, border, 77)
        assert np.array_equal(getattr(workspace, name)(img, size, border=border, value=77), got)
        # Two passes read what the first left outside, which only a constant defines.
        if border == "constant" or name not in GRAY[2:]:
            want = getattr(vm, name)(around, size)[inside]
            np.testing.assert_allclose(got, want, atol=1e-4, err_msg=name)
        assert got.dtype == (np.float32 if name == "gaussian" else np.uint8)
        with pytest.raises(vm.ConfigError):
            getattr(vm, name)(img, size, "bogus")


def test_each_filter_is_the_one_its_name_says():
    img = noise()
    windows = sliding_window_view(np.pad(img, 2, mode="edge"), (5, 5))
    low, high = windows.min(axis=(2, 3)), windows.max(axis=(2, 3))
    opened, closed = vm.dilate_gray(low, 2), vm.erode_gray(high, 2)
    for name, want in {
        "erode_gray": low, "dilate_gray": high, "median": np.median(windows, axis=(2, 3)),
        "box_mean": np.floor(windows.mean(axis=(2, 3)) + 0.5), "morph_gradient": high - low,
        "open_gray": opened, "close_gray": closed, "top_hat": img - opened,
        "black_hat": closed - img,
    }.items():
        np.testing.assert_array_equal(getattr(vm, name)(img, 2), want, name)
    dot = np.zeros((9, 9), np.uint8)
    dot[4, 4] = 160
    assert vm.binomial(dot, 2)[3:6, 3:6].tolist() == [[10, 20, 10], [20, 40, 20], [10, 20, 10]]
    blurred = vm.gaussian(dot, 1.5)
    assert blurred[4, 6] / blurred[4, 4] == pytest.approx(np.exp(-4 / (2 * 1.5**2)), abs=1e-4)
    for call in (lambda: vm.binomial(img, 3), lambda: vm.gaussian(img, 0.0),
                 lambda: vm.median(img, 32768), lambda: vm.top_hat(img, 32768)):
        with pytest.raises(vm.ConfigError):
            call()


@DTYPES
def test_local_stats(dtype):
    img = np.arange(63).reshape(7, 9).astype(dtype)
    mask = np.ones(img.shape, np.uint8)
    mask[2, 3] = 0
    out = vm.local_stats(img, 1, mask, "constant", 100)
    values = np.delete(img[1:4, 3:6].astype(float), 3)
    assert out.count[2, 4] == 8
    assert (out.mean[2, 4], out.std[2, 4]) == pytest.approx((values.mean(), values.std()))
    assert vm.local_stats(img, 1, border="constant", value=100).mean[0, 0] == pytest.approx(
        (5 * 100 + 0 + 1 + 9 + 10) / 9)
    empty = vm.FilterWorkspace().local_stats(img, 1, np.zeros_like(mask))
    assert np.isnan(empty.mean).all() and np.isnan(empty.std).all() and not empty.count.any()
    for bad in (dict(radius=1024), dict(radius=1, border="constant", value=np.nan)):
        with pytest.raises(vm.ConfigError):
            vm.local_stats(img, **bad)
    with pytest.raises(ValueError):
        vm.local_stats(img, 1, mask[1:])


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


@DTYPES
def test_arithmetic_keeps_the_dtype_and_saturates(dtype):
    a = np.array([[10, 200], [0, 255]], dtype)
    b = np.array([[20, 100], [0, 1]], dtype)
    top, low = (np.inf, -np.inf) if dtype == np.float32 else (np.iinfo(dtype).max, 0)
    wide = a.astype(float)
    for op, want in {"add": wide + b, "subtract": wide - b, "abs_diff": abs(wide - b),
                     "multiply": wide * b, "min": np.minimum(a, b),
                     "max": np.maximum(a, b)}.items():
        got = vm.combine_images(a, op, b)
        assert got.dtype == dtype
        np.testing.assert_array_equal(got, np.clip(want, low, top).astype(dtype), op)
        np.testing.assert_array_equal(vm.combine_images(a, op, 20),
                                      vm.combine_images(a, op, np.full_like(a, 20)), op)


def test_what_does_not_combine_is_refused():
    a = np.zeros((2, 3), np.uint8)
    # An array of one pixel is an image, not a number.
    for other, error, match in [
        (a.astype(np.uint16), ValueError, "same dtype"), (a.T, ValueError, None),
        (np.ones((1, 1), np.uint8), ValueError, None), ("one", TypeError, None),
    ]:
        with pytest.raises(error, match=match):
            vm.combine_images(a, "add", other)
    with pytest.raises(vm.ConfigError, match="'abs_diff'"):
        vm.combine_images(a, "divide", a)
    with pytest.raises(vm.ConfigError, match="'xor'"):
        vm.combine_masks(a, "and", a)


def test_linear_map_and_stretch():
    raw = np.array([[0, 8, 4095]], np.uint16)
    assert vm.linear_map(raw, 1 / 16).dtype == np.uint16
    for dtype in (np.uint8, "uint8", np.dtype("u1")):
        out = vm.linear_map(raw, 1 / 16, dtype=dtype)
        assert (out.dtype, out.tolist()) == (np.uint8, [[0, 1, 255]])
    assert vm.linear_map(raw, 0.5, -1, np.float32).tolist() == [[-1, 3, 2046.5]]
    with pytest.raises(vm.ConfigError, match="float64"):
        vm.linear_map(raw, 1.0, dtype=float)

    ramp = np.arange(1000, dtype=np.float32).reshape(10, 100)
    ramp[-1, -1] = 1e6
    got = vm.stretch_contrast(ramp, 0, 99.9)
    assert got[-1, -2] == 255 and got[5, 0] == round(500 * 255 / 998)


def test_a_check_reads_only_the_mask():
    img = np.tile(np.array([0, 50, 100, 255], np.uint8), (8, 2))
    img[0, 0] = 1
    check = vm.check_image(img, (0, 255))
    assert (check.pixels, check.clipped_dark, check.clipped_bright) == (64, 15 / 64, 0.25)
    assert (check.percentile_1, check.median, check.percentile_99) == (0, 50, 255)
    assert check.mean == pytest.approx(img.mean()) and check.sharpness > 0
    inside = vm.check_image(img, (0, 255), (img == 50).astype(np.uint8))
    assert (inside.pixels, inside.clipped_dark, inside.mean) == (16, 0, 50)
    assert inside.sharpness is None
    with pytest.raises(ValueError):
        vm.check_image(img, (0, 255), np.zeros_like(img))


def test_shading():
    y, x = np.mgrid[0:60, 0:80]
    light = 100 + 60 * (x / 80) - 30 * (y / 60) ** 2
    dark = np.full((60, 80), 8, np.float32)
    correction = vm.ShadingCorrection.from_flat((light + 8).astype(np.float32), dark)
    part = np.where((x > 30) & (x < 50), 0.5, 1.0)
    out = correction.apply((light * part + 8).astype(np.float32))
    np.testing.assert_allclose(out, light.mean() * part, rtol=1e-4)
    assert correction.level == pytest.approx(light.mean())
    assert (correction.limited, correction.gain.shape) == (0, (60, 80))
    assert vm.ShadingCorrection.from_flat(light.astype(np.float32), max_gain=1.1).limited > 0

    # The mask keeps the part out of the light that the image itself tells.
    img = (light * part).astype(np.float32)
    outside = (part == 1).astype(np.uint8)
    itself = vm.ShadingCorrection.from_image(img, "quadric", mask=outside).apply(img)
    np.testing.assert_allclose(itself, itself[0, 0] * part, rtol=1e-3)
    assert vm.ShadingCorrection.from_image(img, "gaussian", sigma=20.0).gain.shape == img.shape
    for name, sigma in [("gaussian", None), ("sphere", None), ("plane", 3.0)]:
        with pytest.raises(vm.ConfigError):
            vm.ShadingCorrection.from_image(img, name, sigma=sigma)


def test_luma_follows_the_channel_order():
    rgb = np.random.default_rng(4).integers(0, 256, (9, 11, 3), np.uint8)
    got = vm.to_luma(rgb)
    assert got.dtype == np.uint8
    assert np.abs(got - rgb @ np.array([0.299, 0.587, 0.114])).max() <= 0.5 + 1e-4
    np.testing.assert_array_equal(vm.to_luma(rgb[..., ::-1], "bgr"), got)
    np.testing.assert_array_equal(vm.to_luma(rgb, weights=(0, 1, 0)), rgb[..., 1])
    for bad in (rgb[..., :2], rgb[..., 0], rgb.astype(float)):
        with pytest.raises(ValueError, match="H, W, 3"):
            vm.to_luma(bad)


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------


def test_an_affine_map_goes_from_the_output_to_the_source():
    src = (10.0 * np.arange(8)[:, None] + np.arange(8) ** 2).astype(np.float32)
    shift = np.array([[1, 0, -2.5], [0, 1, 1], [0, 0, 1]], np.float32)
    m = vm.Map.affine(9, 5, shift)
    assert (m.width, m.height) == (9, 5)
    got = {}
    for interp in ("nearest", "bilinear", "bicubic"):
        out, mask = m.apply_with_mask(src, interp, "constant", 7.0)
        assert out.shape == mask.shape == (5, 9) and mask.dtype == np.uint8
        assert np.array_equal(m.apply(src, interp=interp, border_mode="constant",
                                      border_constant=7.0), out)
        assert set(np.unique(mask)) == {0, 255} and (out[:, 0] == 7).all()
        got[interp] = out[0, 6]  # the source at (3.5, 1)
    assert got["bilinear"] == 10 + (9 + 16) / 2 and got["bicubic"] == 10 + 3.5**2
    assert got["nearest"] in (19, 26)
    with pytest.raises(vm.ConfigError, match="interp"):
        m.apply(src, interp="cubic")


def test_a_matrix_that_is_not_a_map_is_refused():
    horizon = np.array([[1, 0, 0], [0, 1, 0], [0.01, 0, 1]], np.float32)
    assert vm.Map.projective(4, 3, horizon).height == 3
    nan = np.eye(3, dtype=np.float32)
    nan[0, 2] = np.nan
    for build, matrix in [(vm.Map.affine, horizon), (vm.Map.affine, np.eye(2, dtype=np.float32)),
                          (vm.Map.affine, nan), (vm.Map.projective, nan)]:
        with pytest.raises(ValueError):
            build(4, 3, matrix)


def test_a_projective_map_shows_one_side_of_the_horizon():
    # The divisor is 1 - x / 4: positive on columns 0 to 3.
    matrix = np.array([[1, 0, 1], [0, 1, 1], [-0.25, 0, 1]], np.float32)
    _, mask = vm.Map.projective(9, 3, matrix).apply_with_mask(np.full((64, 64), 7, np.uint8))
    assert np.flatnonzero(mask.any(axis=0)).tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("build, row", [
    (vm.Map.polar, lambda r: (r - 5) / 55), (vm.Map.log_polar, lambda r: np.log(r / 5) / np.log(12)),
], ids=["polar", "log_polar"])
def test_a_polar_map_has_the_angle_along_x(build, row):
    r, phi = 40.0, 1.2
    y, x = np.mgrid[0:150, 0:160]
    spot = (x - 80 - r * np.cos(phi)) ** 2 + (y - 70 - r * np.sin(phi)) ** 2
    src = np.exp(-spot / 4.5).astype(np.float32)
    strip = build((80.0, 70.0), (5.0, 60.0), (0.5, 3.5), 360, 160).apply(src)
    v, u = np.unravel_index(np.argmax(strip), strip.shape)
    assert strip.shape == (160, 360)
    assert (u, v) == pytest.approx(((phi - 0.5) / 3 * 360 - 0.5, row(r) * 160 - 0.5), abs=2)


@pytest.mark.parametrize("shape", [(0, 5), (5, 0)])
def test_a_map_needs_a_source_pixel_unless_the_border_is_constant(shape):
    img, m = np.zeros(shape, np.uint8), vm.Map.affine(4, 3, AFFINE)
    for apply in (m.apply, m.apply_with_mask):
        for border_mode in ["clamp", "reflect101"]:
            with pytest.raises(ValueError, match=rf"shape \({shape[0]}, {shape[1]}\)"):
                apply(img, border_mode=border_mode)
    out = m.apply(img, border_mode="constant", border_constant=7.0)
    assert out.shape == (3, 4) and (out == 7).all()


# ---------------------------------------------------------------------------
# Thresholds and masks
# ---------------------------------------------------------------------------


@DTYPES
def test_thresholds(dtype):
    img = np.array([[40, 90, 200, 80, 10, 90, 10]], dtype)
    assert vm.threshold_band(img, 80, 90).tolist() == [[0, 255, 0, 255, 0, 255, 0]]
    assert vm.threshold_hysteresis(img, 50, 150).tolist() == [[0, 255, 255, 255, 0, 0, 0]]
    level = vm.otsu_threshold(np.repeat(img, 2, axis=0))
    assert type(level) is (float if dtype is np.float32 else int) and level == 90
    assert vm.threshold_binary(img, level).tolist() == [[0, 0, 255, 0, 0, 0, 0]]
    for call in (
        lambda: vm.threshold_band(img, 2, 1),
        lambda: vm.threshold_hysteresis(img, np.nan, 1),
        lambda: vm.threshold_hysteresis(img, 1, 2, connectivity=6),
        lambda: vm.threshold_local_contrast(img, 0),
        lambda: vm.threshold_local_contrast(img, foreground="grey"),
        lambda: vm.adaptive_threshold(img.astype(np.uint8), offset=np.nan),
    ):
        with pytest.raises(vm.ConfigError):
            call()
    if dtype is not np.float32:
        with pytest.raises(OverflowError):
            vm.threshold_binary(img, 70_000)


def test_local_thresholds():
    x = np.arange(60, dtype=np.float32)
    row = 220 - 2 * x - np.float32(30) * (x // 3 % 10 == 4)
    mask = vm.threshold_local_contrast(np.tile(row, (9, 1)), 6, foreground="dark")
    assert np.nonzero(mask[4])[0].tolist() == [12, 13, 14, 42, 43, 44]
    # Above the mean of the 5 x 5 around it, less the offset.
    dot = np.zeros((9, 9), np.uint8)
    dot[4, 4] = 250
    assert np.count_nonzero(vm.adaptive_threshold(dot, radius=2, offset=-5.0)) == 1
    assert np.count_nonzero(vm.adaptive_threshold(dot, radius=2, offset=20.0)) == 81
    assert np.count_nonzero(vm.adaptive_threshold(dot, radius=2, offset=5.0)) == 81 - 24


@pytest.mark.parametrize("shape", ["square", "disk"])
def test_binary_morphology(shape):
    dot = np.zeros((9, 11), np.uint8)
    dot[4, 5] = 1
    grown = vm.dilate_binary(dot, shape, 2)
    assert (grown.dtype, np.count_nonzero(grown)) == (np.uint8, {"square": 25, "disk": 13}[shape])
    assert np.array_equal(vm.erode_binary(grown, shape, 2) > 0, dot > 0)
    assert not vm.open_binary(dot, shape, 1).any()
    dot[4, 7] = 1
    closed = {"square": [5, 6, 7], "disk": [5, 7]}[shape]
    assert vm.close_binary(dot, shape, 1)[4].nonzero()[0].tolist() == closed
    assert vm.thin_binary(np.ones((3, 12), np.uint8))[1].any()
    with pytest.raises(vm.ConfigError, match="shape"):
        vm.erode_binary(dot, "ring", 1)


def test_distances_and_edge_strengths_have_the_documented_scale():
    seed = np.zeros((101, 91), np.uint8)
    seed[0, 0] = 1
    assert vm.chamfer_distance(seed)[90, 90] == pytest.approx(120)
    assert vm.euclidean_distance(seed)[40, 30] == 50
    assert np.isinf(vm.euclidean_distance(np.zeros((3, 4), np.uint8))).all()
    step = np.zeros((24, 32), np.uint8)
    step[:, 16:] = 100
    for smooth_kind, gain in [("binomial3", 12), ("none", 16)]:
        edgels = vm.detect_edges(step, vm.Edge2DConfig(smooth_kind=smooth_kind))
        assert edgels and all(e.strength == gain * 100 for e in edgels)


def test_masks_and_selection():
    y, x = np.mgrid[0:40, 0:60]
    distance = np.hypot(x - 20, y - 18)
    mask = ((distance < 12) & (distance > 6) | (x > 52)).astype(np.uint8)
    filled = vm.fill_holes(mask)
    assert np.array_equal(vm.combine_masks(filled, "subtract", mask) > 0, distance <= 6)
    assert np.array_equal(vm.fill_holes(mask, max_area=20) > 0, mask > 0)
    assert np.array_equal(vm.invert_mask(mask) > 0, mask == 0)

    labels, n = vm.label_components(filled)
    assert (labels.dtype, n) == (np.int32, 2)
    inner, count = vm.remove_border_regions(labels)
    assert (count, inner.dtype) == (1, np.int32) and np.array_equal(inner == 1, distance < 12)
    # Any labels, with gaps, from any measurement.
    sparse, count = vm.keep_regions(labels * 1_000_000, [2_000_000, 2_000_000, 5])
    assert (count, sparse.max()) == (1, 1)
    (circle,) = vm.inscribed_circles(inner, 1)
    assert (circle.label, circle.cx, circle.cy) == (1, 20, 18)
    assert circle.r == pytest.approx(12, abs=1)


# ---------------------------------------------------------------------------
# Labels and what is measured on them
# ---------------------------------------------------------------------------


def test_watershed_and_grown_regions():
    ridge = np.zeros((32, 40), np.float32)
    ridge[:, 16] = 100.0
    labels, n = vm.watershed(ridge, [(28, 6), (4, 20)])  # (x, y)
    assert n == 2 and labels[6, 28] == 1 and labels[20, 4] == 2 and not labels[:, 16].any()
    for markers in ([(99, 0)], [(3, 3), (3, 3)]):
        with pytest.raises(ValueError, match="marker"):
            vm.watershed(ridge, markers)

    box = np.zeros((64, 70), np.uint8)
    box[16:49, 16:49] = 200
    graph = vm.build_contour_graph(box)
    regions, n = vm.grow_regions(graph, max_gap=2.0, min_area=20)
    assert regions.shape == box.shape and n == regions.max() == 2
    assert vm.grow_regions(graph, min_area=2000)[1] == 1
    with pytest.raises(vm.ConfigError):
        vm.grow_regions(graph, max_gap=-1.0)


def test_region_features_land_in_their_fields():
    y, x = np.mgrid[:90, :160]
    turn = np.radians(33)
    u = (x - 70) * np.cos(turn) + (y - 40) * np.sin(turn)
    v = (y - 40) * np.cos(turn) - (x - 70) * np.sin(turn)
    mask = ((abs(u) <= 30) & (abs(v) <= 10)).astype(np.uint8)
    mask[80:83, 150:155] = 1
    labels, n = vm.label_components(mask)
    big, small = vm.component_stats(labels, n)
    assert (small.label, small.pixel_count, small.cx, small.cy) == (2, 15, 152, 81)
    assert (small.bbox_x, small.bbox_y, small.bbox_w, small.bbox_h) == (150, 80, 5, 3)
    assert [s.label for s in vm.component_stats(labels, n, min_area=16)] == [1]
    (blob,) = vm.blob_features(labels, n, min_area=16)
    for field in ("label", "pixel_count", "cx", "cy", "bbox_x", "bbox_y", "bbox_w", "bbox_h"):
        assert getattr(blob, field) == pytest.approx(getattr(big, field)), field
    ys, xs = np.nonzero(labels == 1)
    moments = np.cov(xs, ys, bias=True)
    assert (blob.mu20, blob.mu11, blob.mu02) == pytest.approx(
        (moments[0, 0], moments[0, 1], moments[1, 1]), rel=0.01)
    assert blob.orientation == pytest.approx(turn, abs=0.02)
    assert blob.semi_major > 2.5 * blob.semi_minor
    assert blob.elongation == pytest.approx(blob.semi_major / blob.semi_minor)
    rect = blob.min_area_rect
    assert (rect.cx, rect.cy, rect.width, rect.height) == pytest.approx((70, 40, 60, 20), abs=1)
    assert rect.angle == pytest.approx(turn, abs=0.05) and len(rect.corners) == 4
    assert blob.circularity == pytest.approx(4 * np.pi * blob.pixel_count / blob.perimeter**2, rel=0.1)
    assert blob.rectangularity > 0.94 and blob.solidity > 0.94
    assert blob.convex_area >= 1100 and len(blob.convex_hull) >= 4


def test_gray_features_of_a_spot():
    y, x = np.mgrid[0:30, 0:40]
    img = np.full((30, 40), 40, np.uint16)
    img[10:14, 20:26] = 1000
    img[10:14, 25] = 2000
    labels, n = vm.label_components((img > 500).astype(np.uint8))
    (spot,) = vm.gray_features(labels, n, img)
    values = img[labels > 0].astype(float)
    assert (spot.label, spot.pixel_count, spot.min, spot.max) == (1, 24, 1000, 2000)
    assert (spot.mean, spot.std) == pytest.approx((values.mean(), values.std()))
    assert spot.contrast == pytest.approx(values.mean() - 40)
    want = (values * x[labels > 0]).sum() / values.sum()
    assert spot.weighted_centroid == pytest.approx((want, 11.5))
    assert vm.gray_features(labels, n, img, ring_width=0)[0].contrast is None
    with pytest.raises(ValueError):
        vm.gray_features(labels, n, img[:-1])


# ---------------------------------------------------------------------------
# Surface inspection
# ---------------------------------------------------------------------------


def part(seed):
    ys, xs = np.mgrid[:48, :64]
    return (90 + 70 * (xs > 30) + 0.5 * ys
            + np.random.default_rng(seed).normal(0, 1.5, (48, 64))).astype(np.float32)


@pytest.fixture
def model():
    m = vm.ReferenceModel(64, 48)
    for seed in range(12):
        m.add(part(seed))
    return m


def test_a_defect_is_marked_and_a_good_part_is_not(model):
    config = vm.InspectConfig(bright=vm.Limit(30, 5), dark=vm.Limit(10, 5))
    inspector = vm.SurfaceInspector(model, config)
    assert (inspector.config.bright.absolute, inspector.config.dark.absolute) == (30, 10)
    assert inspector.region().shape == (48, 64)
    good = inspector.inspect(part(100))
    assert not good.mask.any() and good.judged == 64 * 48
    bad = part(100)
    bad[20:23, 10:18] -= 25
    bad[5, 50] += 60
    bad[7, 50] += 25  # under the limit for bright, over the one for dark
    found = inspector.inspect(bad)
    assert ((found.dark > 0).sum(), (found.bright > 0).sum()) == (24, 1)
    assert np.array_equal(found.mask, found.dark | found.bright)
    assert found.deviation[21, 12] < 0 < found.deviation[5, 50]
    only = np.zeros((48, 64), np.uint8)
    only[:10] = 1
    assert inspector.inspect(bad, only).judged == 640
    assert not vm.SurfaceInspector(model, vm.InspectConfig(dark=None)).inspect(bad).dark.any()


def test_a_reference_is_merged_and_saved(model, tmp_path):
    stack = np.stack([part(s) for s in range(12)]).astype(np.float64)
    assert np.allclose(model.mean(), stack.mean(0), atol=1e-4)
    assert np.allclose(model.spread(), stack.std(0, ddof=1), atol=1e-4)
    assert (model.width, model.height, model.images) == (64, 48, 12)
    path = tmp_path / "reference.vmref"
    model.save(path)
    back = vm.ReferenceModel.load(str(path))
    assert np.array_equal(back.spread(), model.spread())
    back.merge(model)
    back.merge(back)  # with itself: no deadlock
    assert back.images == 48 and (back.count() == 48).all()
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(vm.ConfigError):
        vm.ReferenceModel.load(path)
    for bad in (lambda: vm.ReferenceModel(0, 5),
                lambda: vm.SurfaceInspector(model, vm.InspectConfig(bright=vm.Limit(np.nan)))):
        with pytest.raises(vm.ConfigError):
            bad()


def photo(seed, x0, y0, angle, defects=False):
    """A plate with a hole and a slot, at `(x0, y0)` and turned."""
    ys, xs = np.mgrid[:260, :320].astype(np.float64)
    c, s = np.cos(angle), np.sin(angle)
    u, v = c * (xs - x0) + s * (ys - y0), c * (ys - y0) - s * (xs - x0)

    def within(d):
        return np.clip(d + 0.5, 0, 1)

    level = 40 + 130 * within(90 - abs(u)) * within(60 - abs(v))
    level -= 90 * within(18 - np.hypot(u - 50, v - 20))
    level -= 90 * within(30 - abs(u + 35)) * within(5 - abs(v + 30))
    if defects:
        level -= 45 * within(20 - abs(u + 30)) * within(1 - abs(v - 15))
        level += 30 * within(6 - np.hypot(u - 45, v + 30))
    return np.round(level + np.random.default_rng(seed).uniform(-4, 4, level.shape)).astype(np.uint8)


def test_the_functions_of_the_surface_guide_find_the_defects():
    guide = Path(__file__).resolve().parents[3] / "docs" / "surface.md"
    flow, choose, uneven, lines = re.findall(
        r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), re.S)
    names: dict = {"np": np, "vm": vm}
    for block in (flow, choose, lines):
        exec(block, names)
    rng = np.random.default_rng(1)

    def pose():
        return rng.uniform(150, 170), rng.uniform(122, 138), rng.uniform(-0.2, 0.2)

    good = [photo(0, 160, 130, 0.0)] + [photo(k, *pose()) for k in range(1, 20)]
    learned = names["learn"](good, (60, 60, 200, 140))
    assert names["defects"](photo(50, *pose()), *learned) == []
    found = names["defects"](photo(51, *pose(), defects=True), *learned)
    # The scratch and the stain, where they were drawn.
    places = np.array(sorted((d.cx, d.cy) for d in found))
    assert np.abs(places - [(70, 85), (145, 40)]).max() < 2
    limit = names["choose_limit"]([photo(k, *pose()) for k in range(60, 70)], *learned)
    assert limit.relative < 5 and limit.absolute == 2 * limit.relative
    assert len(names["defects"](photo(51, *pose(), defects=True), *learned, limit)) == 2
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(uneven, {})
    assert printed.getvalue() == "12\n"

    texture = vm.gaussian(np.random.default_rng(0).normal(0, 40, (200, 300)).astype(np.float32), 1.0)
    surface = np.clip(texture + 128, 0, 255).astype(np.uint8)
    assert names["dark_lines"](surface) == []
    surface[100:104, 80:180] -= np.minimum(surface[100:104, 80:180], 70)
    found = names["dark_lines"](surface)
    assert found and all(80 <= d.cx <= 180 and 98 <= d.cy <= 105 for d in found)
