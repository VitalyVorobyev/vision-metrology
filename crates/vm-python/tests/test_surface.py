"""Local statistics, and the comparison with a reference learned from good parts."""

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest
import vision_metrology as vm

GUIDE = Path(__file__).resolve().parents[3] / "docs" / "surface.md"


def part(seed, shape=(48, 64)):
    ys, xs = np.mgrid[: shape[0], : shape[1]]
    noise = np.random.default_rng(seed).normal(0, 1.5, shape)
    return (90 + 70 * (xs > 30) + 0.5 * ys + noise).astype(np.float32)


@pytest.fixture
def model():
    m = vm.ReferenceModel(64, 48)
    for seed in range(12):
        m.add(part(seed))
    return m


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("border", ["clamp", "reflect101"])
def test_local_stats_against_the_definition(dtype, border):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (17, 23)).astype(dtype)
    mask = (rng.random(img.shape) > 0.4).astype(np.uint8)
    r = 3
    mode = {"clamp": "edge", "reflect101": "reflect"}[border]
    p, q = np.pad(img.astype(np.float64), r, mode=mode), np.pad(mask, r, mode=mode) > 0
    out = vm.local_stats(img, r, mask, border=border)
    again = vm.FilterWorkspace().local_stats(img, r, mask, border=border)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            v = p[y : y + 2 * r + 1, x : x + 2 * r + 1][q[y : y + 2 * r + 1, x : x + 2 * r + 1]]
            assert out.count[y, x] == v.size
            assert out.mean[y, x] == pytest.approx(v.mean(), abs=1e-4)
            assert out.std[y, x] == pytest.approx(v.std(), abs=1e-4)
    for name in ("mean", "std", "count"):
        assert np.array_equal(getattr(out, name), getattr(again, name))


def test_local_stats_arguments():
    img = np.full((9, 9), 7, np.uint8)
    out = vm.local_stats(img, 1, border="constant", value=16)
    assert out.mean[0, 0] == np.float32((4 * 7 + 5 * 16) / 9)
    empty = vm.local_stats(img, 1, np.zeros_like(img))
    assert np.isnan(empty.mean).all() and np.isnan(empty.std).all() and not empty.count.any()
    for value in (256, -1, 0.5, float("nan")):
        with pytest.raises(vm.ConfigError):
            vm.local_stats(img, 1, border="constant", value=value)
    with pytest.raises(vm.ConfigError):
        vm.local_stats(img, 1024)
    with pytest.raises(ValueError):
        vm.local_stats(img, 1, np.ones((9, 8), np.uint8))


def test_a_defect_is_marked_and_a_good_part_is_not(model):
    cfg = vm.InspectConfig(bright=vm.Limit(10, 5), dark=vm.Limit(10, 5))
    inspector = vm.SurfaceInspector(model, cfg)
    good = inspector.inspect(part(100))
    assert not good.mask.any() and good.judged == 64 * 48
    bad = part(100)
    bad[20:23, 10:18] -= 25
    bad[5, 50] += 40
    found = inspector.inspect(bad)
    assert (found.dark > 0).sum() == 24 and (found.bright > 0).sum() == 1
    assert np.array_equal(found.mask, found.dark | found.bright)
    labels, n = vm.label_components(found.mask)
    assert sorted(b.pixel_count for b in vm.blob_features(labels, n)) == [1, 24]


def test_the_reference_is_the_mean_and_the_sample_spread(model):
    stack = np.stack([part(s) for s in range(12)]).astype(np.float64)
    assert np.allclose(model.mean(), stack.mean(0), atol=1e-4)
    assert np.allclose(model.spread(), stack.std(0, ddof=1), atol=1e-4)
    assert (model.width, model.height, model.images) == (64, 48, 12)
    halves = [vm.ReferenceModel(64, 48), vm.ReferenceModel(64, 48)]
    for seed in range(12):
        halves[seed % 2].add(part(seed))
    halves[0].merge(halves[1])
    assert np.allclose(halves[0].spread(), model.spread(), atol=1e-4)
    halves[0].merge(halves[0])  # with itself: no deadlock
    assert halves[0].images == 24


def test_a_model_survives_a_file(model, tmp_path):
    path = tmp_path / "reference.vmref"
    model.save(path)
    back = vm.ReferenceModel.load(str(path))
    assert np.array_equal(back.spread(), model.spread()) and back.images == 12
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(vm.ConfigError):
        vm.ReferenceModel.load(path)


def test_configs(model):
    cfg = vm.InspectConfig()
    assert cfg.bright == cfg.dark == vm.Limit(0.0, 5.0)
    assert repr(cfg) == (
        "InspectConfig(bright=Limit(absolute=0.0, relative=5.0), "
        "dark=Limit(absolute=0.0, relative=5.0), shift_tolerance=0.0, "
        "min_images=10)"
    )
    kept = vm.SurfaceInspector(model, vm.InspectConfig(dark=None, shift_tolerance=1.0)).config
    assert kept.dark is None and kept.shift_tolerance == 1.0
    for bad in (vm.InspectConfig(shift_tolerance=5), vm.InspectConfig(min_images=1),
                vm.InspectConfig(bright=vm.Limit(float("nan")))):
        with pytest.raises(vm.ConfigError):
            vm.SurfaceInspector(model, bad)
    with pytest.raises(vm.ConfigError):
        vm.ReferenceModel(0, 5)
    nan = part(0)
    nan[3, 3] = np.nan
    for call in (model.add, vm.SurfaceInspector(model).inspect):
        with pytest.raises(ValueError) as e:
            call(nan)
        assert not isinstance(e.value, vm.ConfigError)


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
    noise = np.random.default_rng(seed).uniform(-4, 4, level.shape)
    return np.round(level + noise).astype(np.uint8)


def guide_blocks():
    return re.findall(r"```python\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S)


def test_the_guide_finds_a_dark_line():
    names: dict = {"np": np, "vm": vm}
    exec(guide_blocks()[3], names)
    texture = vm.gaussian(np.random.default_rng(0).normal(0, 40, (200, 300)).astype(np.float32), 1.0)
    surface = np.clip(texture + 128, 0, 255).astype(np.uint8)
    assert names["dark_lines"](surface) == []
    surface[100:104, 80:180] -= np.minimum(surface[100:104, 80:180], 70)
    found = names["dark_lines"](surface)
    assert found and all(80 <= d.cx <= 180 and 98 <= d.cy <= 105 for d in found)


def test_the_guide_finds_the_defects_of_a_bad_part():
    flow, choose, uneven, _ = guide_blocks()
    names: dict = {}
    exec(flow, names)
    exec(choose, names)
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
    # The lowest limit that new good parts allow finds a fainter defect than the example's.
    limit = names["choose_limit"]([photo(k, *pose()) for k in range(60, 70)], *learned)
    assert limit.relative < 5 and limit.absolute == 2 * limit.relative
    assert len(names["defects"](photo(51, *pose(), defects=True), *learned, limit)) == 2
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(uneven, {})
    assert printed.getvalue() == "12\n"
