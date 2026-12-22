"""Linear filters (ADR-0023): box and binomial are exact in integers; Gaussian is checked
against a direct f64 convolution."""

import numpy as np
import pytest

import vision_metrology as vm


def naive_box(a, r):
    h, w = a.shape
    p = np.pad(a.astype(np.int64), r, mode="edge")
    d = (2 * r + 1) ** 2
    out = np.zeros((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            s = p[y : y + 2 * r + 1, x : x + 2 * r + 1].sum()
            out[y, x] = (2 * s + d) // (2 * d)
    return out


def naive_separable(a, k, border="edge"):
    """Separable 1-D kernel `k` (odd length) applied in both directions, in f64."""
    r = len(k) // 2
    p = np.pad(a.astype(np.float64), r, mode=border)
    h, w = a.shape
    tmp = sum(k[j] * p[:, j : j + w] for j in range(len(k)))
    return sum(k[i] * tmp[i : i + h, :] for i in range(len(k)))


@pytest.fixture
def img():
    return np.random.default_rng(0).integers(0, 256, (30, 40), dtype=np.uint8)


@pytest.mark.parametrize("radius", [0, 1, 3])
def test_box_mean_is_exact(img, radius):
    assert np.array_equal(vm.box_mean(img, radius), naive_box(img, radius))


def test_binomial_order2_is_exact(img):
    k = np.array([1, 2, 1], dtype=np.int64)
    p = np.pad(img.astype(np.int64), 1, mode="edge")
    ref = sum(k[dy] * k[dx] * p[dy : dy + 30, dx : dx + 40] for dy in range(3) for dx in range(3))
    assert np.array_equal(vm.binomial(img, 2), ((ref + 8) // 16).astype(np.uint8))


def test_gaussian_matches_a_direct_convolution():
    rng = np.random.default_rng(1)
    f = (rng.random((30, 40)) * 255).astype(np.float32)
    sigma = 1.5
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x**2) / (2 * sigma**2))
    k /= k.sum()
    got = vm.gaussian(f, sigma)
    assert got.dtype == np.float32
    assert np.max(np.abs(got - naive_separable(f, k))) < 1e-3


def test_gaussian_accepts_uint8_and_uint16(img):
    u16 = (img.astype(np.uint16) * 200).astype(np.uint16)
    ref_u8 = vm.gaussian(img.astype(np.float32), 1.4, "reflect101")
    ref_u16 = vm.gaussian(u16.astype(np.float32), 1.4, "reflect101")
    assert np.array_equal(vm.gaussian(img, 1.4, "reflect101"), ref_u8)
    assert np.array_equal(vm.gaussian(u16, 1.4, "reflect101"), ref_u16)
    flt = vm.FilterWorkspace()
    assert np.array_equal(flt.gaussian(img, 1.4, "reflect101"), ref_u8)
    assert np.array_equal(flt.gaussian(u16, 1.4, "reflect101"), ref_u16)


def test_gaussian_large_sigma_is_within_the_stated_budget():
    # ADR-0023, Phase 3: the cascade is within 5 grey levels of the Gaussian on this fixture.
    rng = np.random.default_rng(2)
    f = (rng.random((48, 40)) * 255).astype(np.float32)
    sigma = 8.0
    r = int(np.ceil(8 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-(x**2) / (2 * sigma**2))
    k /= k.sum()
    got = vm.gaussian(f, sigma)
    assert np.max(np.abs(got - naive_separable(f, k))) < 5.0


def test_invalid_parameters_raise_value_error(img):
    with pytest.raises(ValueError):
        vm.binomial(img, 3)
    with pytest.raises(ValueError):
        vm.gaussian(img.astype(np.float32), 0.0)
    with pytest.raises(ValueError):
        vm.box_mean(img, 1, "bogus")


def test_constant_border_fills_the_outside(img):
    flat = np.full((5, 6), 9, dtype=np.uint8)
    assert np.array_equal(vm.box_mean(flat, 2, "constant", 9), flat)


def naive_median(a, r, border="edge", value=0):
    h, w = a.shape
    if border == "edge":
        p = np.pad(a, r, mode="edge")
    elif border == "reflect101":
        p = np.pad(a, r, mode="reflect")
    else:
        p = np.pad(a, r, mode="constant", constant_values=value)
    out = np.zeros((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = np.median(p[y : y + 2 * r + 1, x : x + 2 * r + 1])
    return out


@pytest.mark.parametrize("radius", [0, 1, 3, 5])
@pytest.mark.parametrize(
    ("border", "np_border", "val"),
    [("clamp", "edge", 0), ("reflect101", "reflect101", 0), ("constant", "constant", 77)],
)
def test_median_is_exact(img, radius, border, np_border, val):
    assert np.array_equal(
        vm.median(img, radius, border, val),
        naive_median(img, radius, np_border, val),
    )


def test_median_invalid_radius_or_border_raises(img):
    with pytest.raises(ValueError):
        vm.median(img, 32768)
    with pytest.raises(ValueError):
        vm.median(img, 1, "bogus")


def _naive_morph(a, r, mode_fn, border="edge", val=0):
    h, w = a.shape
    if border == "edge":
        p = np.pad(a, r, mode="edge")
    elif border == "reflect101":
        p = np.pad(a, r, mode="reflect")
    else:
        p = np.pad(a, r, mode="constant", constant_values=val)
    out = np.zeros((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            out[y, x] = mode_fn(p[y : y + 2 * r + 1, x : x + 2 * r + 1])
    return out


def _naive_composite(a, r, first, second, border, val):
    """`second` over `first`. A constant border is a plane of `val` around the image, so
    both run on the image padded with it."""
    p = 2 * r if border == "constant" else 0
    h, w = a.shape
    plane = np.pad(a, p, constant_values=val)
    out = _naive_morph(_naive_morph(plane, r, first, border, val), r, second, border, val)
    return out[p : p + h, p : p + w]


@pytest.mark.parametrize("radius", [0, 1, 4])
@pytest.mark.parametrize(
    ("border", "np_border", "val"),
    [("clamp", "edge", 0), ("reflect101", "reflect101", 0), ("constant", "constant", 128)],
)
def test_gray_morphology_is_exact(img, radius, border, np_border, val):
    e = _naive_morph(img, radius, np.min, np_border, val)
    d = _naive_morph(img, radius, np.max, np_border, val)
    o = _naive_composite(img, radius, np.min, np.max, np_border, val)
    c = _naive_composite(img, radius, np.max, np.min, np_border, val)
    assert np.array_equal(vm.erode_gray(img, radius, border, val), e)
    assert np.array_equal(vm.dilate_gray(img, radius, border, val), d)
    assert np.array_equal(vm.open_gray(img, radius, border, val), o)
    assert np.array_equal(vm.close_gray(img, radius, border, val), c)
    assert np.array_equal(vm.morph_gradient(img, radius, border, val), d - e)
    assert np.array_equal(
        vm.top_hat(img, radius, border, val),
        np.maximum(img.astype(np.int16) - o.astype(np.int16), 0).astype(np.uint8),
    )
    assert np.array_equal(
        vm.black_hat(img, radius, border, val),
        np.maximum(c.astype(np.int16) - img.astype(np.int16), 0).astype(np.uint8),
    )


def test_gray_morphology_invalid_radius_raises(img):
    with pytest.raises(ValueError):
        vm.erode_gray(img, 32768)
    with pytest.raises(ValueError):
        vm.top_hat(img, 32768)


@pytest.mark.parametrize("value", [0, 90, 255])
def test_constant_border_puts_open_and_close_on_a_plane(img, value):
    r = 4
    plane = np.pad(img, 2 * r, constant_values=value)
    inside = (slice(2 * r, -2 * r),) * 2
    filters = vm.FilterWorkspace()
    for name in ["open_gray", "close_gray", "top_hat", "black_hat"]:
        want = getattr(vm, name)(plane, r, "constant", value)[inside]
        np.testing.assert_array_equal(getattr(vm, name)(img, r, "constant", value), want)
        np.testing.assert_array_equal(getattr(filters, name)(img, r, "constant", value), want)
    assert (vm.close_gray(img, r, "constant", value) >= img).all()
    assert (vm.open_gray(img, r, "constant", value) <= img).all()
