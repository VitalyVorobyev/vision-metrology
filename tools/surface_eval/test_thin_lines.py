"""The metrics of the thin-line study against their definitions, and its baselines against the library."""

import pathlib
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import thin_lines as tl  # noqa: E402
import thin_lines_eval as ev  # noqa: E402

vm = pytest.importorskip("vision_metrology")


def texture(seed=0, shape=(120, 150)):
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 1, shape), (0, 0), 1.5)
    return np.clip(128 + 60 * noise, 0, 255).astype(np.uint8)


def with_line(image, degrees, contrast, width=3, half=40):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    y, x = np.indices(image.shape, float)
    y, x = y - image.shape[0] / 2, x - image.shape[1] / 2
    mark = (np.abs(y * c - x * s) <= width / 2) & (np.abs(x * c + y * s) <= half)
    return np.clip(image - contrast * mark, 0, 255).astype(np.uint8), mark


@pytest.mark.parametrize("radius", [3, 15])
def test_the_local_baseline_is_local_stats(radius):
    image = texture()
    stats = vm.local_stats(image, radius=radius)
    d = np.asarray(stats.mean) - image.astype(np.float32)
    assert tl.local(image, radius, 0, False) == pytest.approx(np.maximum(d, 0), abs=1e-3)
    relative = np.maximum(d / np.maximum(np.asarray(stats.std), 1), 0)
    assert tl.local(image, radius, 0, True) == pytest.approx(relative, abs=1e-3)


def test_the_black_hat_baseline_is_the_library_s():
    image = texture()
    assert np.array_equal(tl.black_hat(image, 4, 0), vm.black_hat(image, radius=4))


@pytest.mark.parametrize("select", [("area", 6), ("area", 40), ("length", 12)])
def test_the_score_is_the_largest_threshold_with_a_find(select):
    s = tl.smoothed(texture(3), 1)
    (value,) = tl.image_scores(s, [select])

    def has(t):
        _, area, length = tl.regions(s >= t)
        return tl.kept(area, length, select).any()

    values = np.sort(s.ravel())[::-1]
    rank = np.searchsorted(-values, -value)
    assert has(value) and not has(values[max(0, int(rank * 0.98) - 2)])


def test_a_find_of_one_pixel_scores_the_maximum():
    s = tl.smoothed(texture(3), 1)
    assert tl.image_scores(s, [("area", 1)]) == [s.max()]


def test_no_score_without_a_find():
    assert tl.image_scores(np.zeros((9, 9), np.float32), [("area", 1), ("length", 3)]) == [0, 0]


def test_finds_hits_false_finds_and_share():
    strength = np.zeros((60, 80), np.float32)
    strength[30, 10:31] = 1  # on the mark, half of its length
    strength[5, 5:25] = 1  # off it
    strength[50, 5:25] = 1  # on what counts neither way
    strength[10, 60] = 1  # too short
    mark, ignore = np.zeros((2, 60, 80), bool)
    mark[29:32, 10:51] = True
    ignore[45:55] = True
    line = np.array([(30, x) for x in range(10, 51)])
    ((hit, false, share),) = tl.finds(
        strength, 0.5, tl.widen(mark), ignore, line, [("length", 10)])
    assert (hit, false) == (True, 1)
    assert share == pytest.approx(24 / 41)  # 10 to 30, and 3 px more


def test_the_threshold_that_5_percent_exceed():
    scores = np.arange(100.0)
    assert (scores > ev.alarm_threshold(scores)).sum() == 5


def test_share_at_a_rate_of_false_finds():
    false = np.array([[0.0, 1, 4], [0, 1, 4]])
    share = np.array([[0.2, 0.4, 0.8], [0, 0.2, 0.4]])
    count = np.array([1, 1])
    assert ev.share_at_rate(false, share, count, 1) == pytest.approx([0.3])
    assert ev.share_at_rate(false, share, count, 2.5) == pytest.approx([0.45])
    assert ev.share_at_rate(false, share, count, 9) == pytest.approx([0.6])
    assert ev.share_at_rate(false, share, count, 1, np.array([[2, 0]])) == pytest.approx([0.4])


def test_leads_of_equal_methods_are_zero():
    rng = np.random.default_rng(1)
    good, bad = rng.normal(0, 1, 50), rng.normal(1, 1, 30)
    a, b, (low, high) = ev.auc_leads((good, bad), (good, bad), rng)
    assert a == b and low == high == 0
    hits = rng.random((30, 7)) < 0.5
    a, b, (low, high) = ev.hit_leads((good, hits), (good, hits), rng)
    assert a == b and low == high == 0


@pytest.mark.parametrize("degrees", [0, 33, 90, 171])
def test_a_line_across_a_texture_of_lines(degrees):
    """The strength in units of the spread of each direction peaks on the one line that is unlike
    the others, where a black-hat does not."""
    rng = np.random.default_rng(degrees)
    noise = rng.normal(0, 1, (200, 200))
    stretch = cv2.getRotationMatrix2D((99.5, 99.5), -degrees - 60, 1)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=12, sigmaY=1)
    noise = cv2.warpAffine(noise, stretch, (200, 200), borderMode=cv2.BORDER_REFLECT_101)
    image = np.clip(128 + 35 * noise / noise.std(), 0, 255).astype(np.uint8)
    image, mark = with_line(image, degrees, 60)
    for name in ("oriented", "path"):
        s = ev.strength(image, (name, {"width": 3, "reach": 5, "window": 40}))
        y, x = np.unravel_index(np.argmax(s), s.shape)
        assert tl.widen(mark)[y, x], name
