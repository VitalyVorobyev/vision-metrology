"""Preparing an image through the bindings: arithmetic, contrast, shading, luma and checks."""

import numpy as np
import pytest

import vision_metrology as vm


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_arithmetic_keeps_the_dtype_and_saturates(dtype):
    a = np.array([[10, 200], [0, 255]], dtype)
    b = np.array([[20, 100], [0, 1]], dtype)
    top = np.iinfo(dtype).max if dtype != np.float32 else np.inf
    low = 0 if dtype != np.float32 else -np.inf
    exact = {
        "add": a.astype(float) + b,
        "subtract": a.astype(float) - b,
        "abs_diff": np.abs(a.astype(float) - b),
        "multiply": a.astype(float) * b,
        "min": np.minimum(a, b),
        "max": np.maximum(a, b),
    }
    for op, want in exact.items():
        got = vm.combine_images(a, op, b)
        assert got.dtype == dtype
        np.testing.assert_array_equal(got, np.clip(want, low, top).astype(dtype), op)
        one = vm.combine_images(a, op, b[0, 0].item())
        np.testing.assert_array_equal(one, vm.combine_images(a, op, np.full_like(a, 20)), op)


def test_what_does_not_combine_is_refused():
    a = np.zeros((2, 3), np.uint8)
    with pytest.raises(ValueError, match="same dtype"):
        vm.combine_images(a, "add", a.astype(np.uint16))
    with pytest.raises(ValueError):
        vm.combine_images(a, "add", a.T)
    with pytest.raises(vm.ConfigError, match="'abs_diff'"):
        vm.combine_images(a, "divide", a)
    # An array of one pixel is an image, not a number.
    with pytest.raises(ValueError):
        vm.combine_images(a, "add", np.ones((1, 1), np.uint8))
    with pytest.raises(TypeError):
        vm.combine_images(a, "add", "one")


def test_linear_map_changes_the_dtype():
    raw = np.array([[0, 8, 4095]], np.uint16)
    assert vm.linear_map(raw, 1 / 16).dtype == np.uint16
    for dtype in (np.uint8, "uint8", np.dtype("u1")):
        out = vm.linear_map(raw, 1 / 16, dtype=dtype)
        # 0.5 rounds away from zero, and 255.9 is kept in the range.
        assert (out.dtype, out.tolist()) == (np.uint8, [[0, 1, 255]])
    assert vm.linear_map(raw, 0.5, -1, np.float32).tolist() == [[-1, 3, 2046.5]]
    with pytest.raises(vm.ConfigError, match="float64"):
        vm.linear_map(raw, 1.0, dtype=float)


def test_parts_have_to_be_masked_out():
    y, x = np.mgrid[0:120, 0:160]
    part = np.hypot(x - 80, y - 60) < 38
    img = np.where(part, 160, 40).astype(np.uint8)
    with pytest.raises(ValueError, match="mask"):
        vm.ShadingCorrection.from_image(img, "quadric")
    for model in ("plane", "quadric"):
        c = vm.ShadingCorrection.from_image(img, model, mask=(~part).astype(np.uint8))
        np.testing.assert_array_equal(c.apply(img), img)


def test_a_decimal_percentage_leaves_out_the_hot_pixel():
    ramp = np.arange(1000, dtype=np.float32).reshape(10, 100)
    ramp[-1, -1] = 1e6
    got = vm.stretch_contrast(ramp, 0, 99.9)
    assert got[-1, -2] == 255 and got[5, 0] == round(500 * 255 / 998)


def test_percentiles_are_those_of_numpy():
    img = np.random.default_rng(2).integers(0, 4096, (31, 47), np.uint16)
    check = vm.check_image(img, (0, 4095))
    for got, p in [(check.percentile_1, 1), (check.median, 50), (check.percentile_99, 99)]:
        assert got == np.percentile(img, p, method="inverted_cdf")
    assert check.mean == pytest.approx(img.mean())
    low, high = np.percentile(img, [1, 99], method="inverted_cdf").astype(float)
    want = np.clip((img.astype(float) - low) * (255 / (high - low)), 0, 255)
    assert np.abs(vm.stretch_contrast(img) - want).max() <= 0.5 + 1e-3


def test_a_check_reads_only_the_mask():
    img = np.tile(np.array([0, 50, 100, 255], np.uint8), (8, 2))
    check = vm.check_image(img, (0, 255))
    assert (check.pixels, check.clipped_dark, check.clipped_bright) == (64, 0.25, 0.25)
    mask = (img == 50).astype(np.uint8)
    inside = vm.check_image(img, (0, 255), mask)
    assert (inside.pixels, inside.clipped_dark, inside.mean) == (16, 0, 50)
    assert inside.sharpness is None
    with pytest.raises(ValueError):
        vm.check_image(img, (0, 255), np.zeros_like(mask))


def test_shading_keeps_the_mean_level():
    y, x = np.mgrid[0:60, 0:80]
    light = 100 + 60 * (x / 80) - 30 * (y / 60) ** 2
    dark = np.full((60, 80), 8, np.float32)
    correction = vm.ShadingCorrection.from_flat((light + 8).astype(np.float32), dark)
    part = np.where((x > 30) & (x < 50), 0.5, 1.0)
    out = correction.apply((light * part + 8).astype(np.float32))
    np.testing.assert_allclose(out, light.mean() * part, rtol=1e-4)
    assert correction.level == pytest.approx(light.mean())
    assert (correction.limited, correction.gain.shape) == (0, (60, 80))

    # A quadric holds this light exactly, and the mask keeps the part out of it.
    img = (light * part).astype(np.float32)
    outside = (part == 1).astype(np.uint8)
    itself = vm.ShadingCorrection.from_image(img, "quadric", mask=outside).apply(img)
    np.testing.assert_allclose(itself[part == 1], itself[0, 0], rtol=1e-3)
    np.testing.assert_allclose(itself[part < 1], itself[0, 0] / 2, rtol=1e-3)

    for arguments in [("gaussian",), ("sphere",)]:
        with pytest.raises(vm.ConfigError):
            vm.ShadingCorrection.from_image(img, *arguments)
    with pytest.raises(vm.ConfigError):
        vm.ShadingCorrection.from_image(img, "plane", sigma=3.0)


def test_luma_follows_the_channel_order():
    rgb = np.random.default_rng(4).integers(0, 256, (9, 11, 3), np.uint8)
    want = rgb @ np.array([0.299, 0.587, 0.114])
    got = vm.to_luma(rgb)
    assert got.dtype == np.uint8 and np.abs(got - want).max() <= 0.5 + 1e-4
    np.testing.assert_array_equal(vm.to_luma(rgb[..., ::-1], "bgr"), got)
    np.testing.assert_array_equal(vm.to_luma(rgb, weights=(0, 1, 0)), rgb[..., 1])
    for bad in (rgb[..., :2], rgb[..., 0], rgb.astype(float)):
        with pytest.raises(ValueError, match="H, W, 3"):
            vm.to_luma(bad)


def test_bicubic_is_exact_on_a_cubic():
    x = np.arange(12, dtype=np.float32)
    img = np.tile(x**3, (8, 1))
    shift = np.array([[1, 0, 0.5], [0, 1, 0], [0, 0, 1]], np.float32)
    out, valid = vm.Map.affine(12, 8, shift).apply_with_mask(img, interp="bicubic")
    inside = valid > 0
    assert inside.any()
    np.testing.assert_allclose(out[inside], np.tile((x + 0.5) ** 3, (8, 1))[inside], rtol=1e-5)
