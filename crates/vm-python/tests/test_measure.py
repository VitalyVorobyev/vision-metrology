"""Calipers, metrology models and the ribbon and edge trackers through the bindings."""

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import ribbon_image, canon, capsule, disc, step_image

DTYPES = pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])


def bar(dtype=np.uint8, first=30, last=60):
    """A bright bar over the rows: edges at x = 29.5 and x = 59.5."""
    img = np.zeros((90, 100), dtype)
    img[:, first:last] = 200
    return img


def rejection(call, *args):
    """Why nothing was found, from a result without anything in it."""
    found = call(*args)
    assert len(found) == 0 and not found and list(found) == []
    with pytest.raises(IndexError, match=found.reject or "0 of 0"):
        found[0]
    return found.reject


def across(**config):
    return vm.Caliper.rect((45.0, 40.0), 0.0, 30.0, 6.0, config=vm.MeasureConfig(**config))


# ---------------------------------------------------------------------------
# Calipers
# ---------------------------------------------------------------------------


@DTYPES
def test_a_caliper_and_its_trace(dtype):
    img = bar(dtype)
    caliper = across()
    found = caliper.measure(img)
    up, down = found
    assert (canon(found.edges), canon(found[-1]), found.reject) == (canon([up, down]), canon(down), None)
    assert (up.x, up.y, up.t, up.polarity) == (pytest.approx(29.5, abs=0.01), 40, up.x - 45, "rising")
    assert (down.x, down.polarity) == (pytest.approx(59.5, abs=0.01), "falling")
    assert up.amplitude > 0
    (pair,) = caliper.measure_pairs(img)
    assert canon([pair.first, pair.second]) == canon([up, down])
    assert (pair.cx, pair.cy, pair.width) == pytest.approx((44.5, 40, 30), abs=0.01)

    trace = caliper.explain(img)
    assert (trace.samples, trace.across, trace.spacing, trace.reject) == (61, 13, 1.0, None)
    assert trace.spacing == caliper.spacing() and canon(trace.edges) == canon([up, down])
    for array in (trace.profile, trace.smoothed, trace.response):
        assert array.dtype == np.float32 and array.shape == (61,)
    assert np.array_equal(caliper.profile(), trace.profile)
    assert (trace.profile[0], trace.profile[30]) == (0, 200) and 0 < trace.smoothed[14] < 200
    assert np.argmax(trace.response) in (14, 15) and len(trace.candidates) == 2
    assert trace.threshold == vm.MeasureConfig().threshold.resolve_slope_for(img) == 5.0

    flat = np.full((90, 100), 128, dtype)
    assert rejection(caliper.measure, flat) == rejection(caliper.measure_pairs, flat) == "no_edge"
    assert (caliper.explain(flat).reject, caliper.explain(flat).edges) == ("no_edge", [])
    assert rejection(caliper.measure_pairs, bar(dtype, last=100)) is None, "one edge makes no pair"


def test_caliper_shapes_and_their_moves():
    """Each shape at one place, and the same shape moved there from another."""
    ring = disc(40.0)  # around (70, 90)
    shapes = {
        "rect": (((60.0, 90.0), 0.0, 60.0, 4.0), [30, 110]),
        "radial": (((70.0, 90.0), 40.0, np.pi, 8.0, 3.0), [30]),
        "strip": (((85.0, 110.0), (106.0, 138.0), 1.0, 60, 3), None),
        "arc": (((110.0, 90.0), 20.0, -2.0, -2.5, 1.0), None),
    }
    elsewhere = {"rect": ((9.0, 9.0), 1.0, 5.0, 2.0), "radial": ((9.0, 9.0), 5.0, 1.0, 2.0, 1.0),
                 "strip": ((9.0, 9.0), (20.0, 9.0)), "arc": ((9.0, 9.0), 5.0, 0.0, 1.0, 1.0)}
    config = vm.MeasureConfig(sigma=1.5, threshold=vm.Contrast.raw(3.0))
    for name, (place, xs) in shapes.items():
        there = getattr(vm.Caliper, name)(*place, config=config)
        moved = getattr(vm.Caliper, name)(*elsewhere[name], config=config)
        getattr(moved, f"move_to_{name}")(*place)
        edges = there.measure(ring)
        assert canon(moved.explain(ring)) == canon(there.explain(ring)), name
        radii = [np.hypot(e.x - 70, e.y - 90) for e in edges]
        assert radii == pytest.approx([40] * len(edges), abs=0.15) and edges, name
        if xs is not None:
            assert [e.x for e in edges] == pytest.approx(xs, abs=0.1)
        # A refused move leaves it where it was.
        with pytest.raises(vm.ConfigError):
            getattr(moved, f"move_to_{name}")(*place[:-1], -1.0 if name != "strip" else 0)
        assert canon(moved.explain(ring)) == canon(there.explain(ring)), name
    # `t` grows from the start, whichever way an arc runs.
    ahead, back = (vm.Caliper.arc((40.0, 60.0), 40.0, *a, 1.0).measure_pairs(bar().T.copy())
                   for a in ((-1.0, 1.0), (0.0, -1.0)))
    assert ahead[0].width == pytest.approx(back[0].width, abs=0.01)
    assert 0 < back[0].first.t < back[0].second.t < 40


def strip(start, end, **config):
    defaults = dict(sigma=1.0, threshold=vm.Contrast.raw(0.01), derivative="smooth_then_central", kernel_radius_px=3.0)
    return vm.Caliper.strip(start, end, samples=64, config=vm.MeasureConfig(**{**defaults, **config}))


def test_a_strip_and_the_image_border():
    img = bar(np.float32, first=16, last=48)
    for start, end in [((0, 40), (63, 40)), ((63, 40), (0, 40))]:
        caliper = strip(start, end)
        edges = caliper.measure(img)
        assert [(e.t, e.polarity) for e in edges] == [
            (pytest.approx(15.5, abs=1e-3), "rising"), (pytest.approx(47.5, abs=1e-3), "falling")]
        assert len(caliper.profile()) == 64
    img[36:45:2] = img.min()  # five of the nine rows about the axis
    averaged = vm.Caliper.strip((0, 40), (63, 40), half_width=4.0, samples=64, across=9)
    averaged.explain(img)
    assert max(averaged.profile()) == pytest.approx((4 * img.max() + 5 * img.min()) / 9, rel=0.01)
    img = bar(np.float32, first=16, last=48)
    over = (-5.0, 40.0), (58.0, 40.0)
    assert len(strip(*over, off_image="fill").measure_pairs(img)) == 1
    caliper = strip(*over, off_image="reject")
    assert rejection(caliper.measure, img) == rejection(caliper.measure_pairs, img) == "off_image"
    assert caliper.explain(img).reject == "off_image"
    caliper.move_to_strip((0, 40), (63, 40), samples=64)
    assert len(caliper.measure_pairs(img)) == 1, "a rejection leaves nothing behind"
    with pytest.raises(vm.ConfigError):
        vm.Caliper.strip(*over, samples=0)


def test_a_config_selects_the_edges():
    img = bar()

    def found(**config):
        return [round(e.x, 1) for e in across(**config).measure(img)]

    assert found(select="first") == [29.5] and found(select="last") == [59.5]
    assert found(polarity="falling") == [59.5]
    assert found(select="in_order", sequence=["rising", "falling"]) == [29.5, 59.5]
    assert len(found(select="in_order", sequence=["either"])) == 1
    for derivative in ("derivative_of_gaussian", "smooth_then_central", "continuous"):
        assert found(derivative=derivative, kernel_radius_px=3.0) == [29.5, 59.5]
    assert rejection(across(select="in_order", sequence=["falling", "rising"]).measure,
                     img) == "incomplete_sequence"
    assert rejection(across(select="in_order", sequence=["rising"], polarity="falling").measure,
                     img) == "wrong_polarity"
    for bad in (dict(select="in_order", sequence=[]), dict(sequence=["rising"]),
                dict(select="in_order", sequence=["rising", "falling", "rising"])):
        with pytest.raises(vm.ConfigError):
            vm.MeasureConfig(**bad)



def test_a_result_compares_as_a_list():
    caliper = across()
    for found, flat in ((caliper.measure(bar()), caliper.measure(0 * bar())),
                        (caliper.measure_pairs(bar()), caliper.measure_pairs(0 * bar()))):
        assert flat == [] and [] == flat and found != [] and flat != ()
        assert found == list(found) and found != list(found)[:-1] and found != flat


def test_where_a_caliper_locates_the_edge():
    img = bar(last=100)
    mid = across(locate=vm.Locate.midpoint_crossing(endpoint_samples=4, min_contrast=10.0))
    (edge,) = mid.measure(img)
    (level,) = mid.levels()
    assert isinstance(level, vm.LevelEdge) and (level.before, level.after) == (0, 200)
    assert (edge.x, edge.amplitude, level.level) == pytest.approx((29.5, 200, 100), abs=1e-3)
    assert rejection(mid.measure, bar()) == "low_contrast", "the bar returns to its start level"

    half = across(locate=vm.Locate.half_contrast(flank_px=(3.0, 8.0), tol_px=0.01, max_iter=5))
    assert [e.x for e in half.measure(bar())] == pytest.approx([29.5, 59.5], abs=1e-3)
    up, down = half.levels()
    assert up.after > up.before and down.after < down.before and up.iterations >= 1
    strict = across(locate=vm.Locate.half_contrast(min_contrast=500.0))
    assert rejection(strict.measure, bar()) == "low_contrast"
    plain = across(locate=vm.Locate.gradient_peak("centroid", 3))
    assert len(plain.measure(bar())) == 2 and plain.levels() == []

    # 21 samples over 20.6 px: a level counts samples, an edge pixels.
    caliper = vm.Caliper.rect((31.3, 40.0), 0.0, 10.3, 4.0, vm.MeasureConfig(
        locate=vm.Locate.midpoint_crossing(min_contrast=10.0)))
    trace = caliper.explain(img)
    assert (trace.samples, caliper.spacing()) == (21, pytest.approx(1.03))
    assert trace.levels[0].x * trace.spacing - 10.3 == pytest.approx(trace.edges[0].t, abs=1e-4)

    loc = vm.Locate.half_contrast((2.0, 7.0), 0.02, 6, 1.5)
    assert (loc.kind, loc.flank_px, loc.tol_px, loc.max_iter, loc.min_contrast) == (
        "half_contrast", (2.0, 7.0), pytest.approx(0.02), 6, 1.5)
    for bad in (lambda: vm.Locate.half_contrast(max_iter=0), lambda: vm.Locate.gradient_peak("cubic"),
                lambda: vm.Locate.half_contrast(flank_px=(8.0, 3.0)),
                lambda: vm.Locate.midpoint_crossing(endpoint_samples=0)):
        with pytest.raises(vm.ConfigError):
            bad()


@DTYPES
def test_a_profile_sampler(dtype):
    ys, xs = np.mgrid[0:40, 0:50]
    ramp = (3 * xs - 2 * ys + 100).astype(dtype)
    points = np.array([[20, 20], [10, 25], [1, 20]], np.float32)
    normals = np.array([[2, 0], [0, 1], [1, 0]], np.float32)
    offsets = np.array([-1.0, 0.0, 1.5], np.float32)
    sampler = vm.ProfileSampler(sigma=1.0)
    value, derivative, valid = sampler.sample(ramp, points, normals, offsets)
    np.testing.assert_allclose(value[0], 120 + 3 * offsets, atol=1e-3)
    np.testing.assert_allclose(derivative[:2], [[3] * 3, [-2] * 3], atol=1e-4)
    assert valid.tolist() == [[True] * 3, [True] * 3, [False] * 3]
    assert np.isnan(value[2]).all() and np.isnan(derivative[2]).all()
    mask = np.full(ramp.shape, 255, np.uint8)
    mask[20, 22] = 0
    assert sampler.sample(ramp, points, normals, offsets, mask)[2].any(axis=1).tolist() == [
        False, True, False]
    with pytest.raises(vm.ConfigError):
        vm.ProfileSampler(sigma=0.0)
    for bad in (normals[:2], 0 * normals):
        with pytest.raises(ValueError):
            sampler.sample(ramp, points, bad, offsets)


# ---------------------------------------------------------------------------
# Metrology models
# ---------------------------------------------------------------------------


def model_of(*objects):
    model = vm.MetrologyModel()
    for shape, settings in objects:
        model.add(vm.MetrologyObject(shape, **settings))
    return model


def test_a_fit_of_a_few_calipers_says_so():
    """A bore with two thirds of its rim under a cover."""
    img = disc(40.0)  # around (70, 90)
    y, x = np.mgrid[:160, :160]
    img[np.degrees(np.arctan2(y - 90, x - 70)) % 360 < 235] = 110
    bore = vm.MetrologyShape.circle((70.0, 90.0), 40.0)
    for settings, status in (({}, "low_coverage"), (dict(min_share=0.0), "converged")):
        (r,) = model_of((bore, settings)).apply(img, 0.0, 0.0)
        assert r.n_used < 16 and r.n_placed == 32
        assert (r.status, r.circle.status) == (status, status)
        size = vm.diameter(r.circle)
        verdict = vm.Tolerance(70, 90).check(size.with_allowance(0.1), k=0)
        assert (size.status, verdict) == (status, "pass" if status == "converged" else "uncertain")
        assert vm.Tolerance(upper=70).check(size, k=0) == "fail"


def test_a_model_on_a_moved_part():
    """The part's circle, off the model's origin, on a disc around (70, 90)."""
    circle = vm.MetrologyShape.circle((35.0, 10.0), 20.0)
    flat = vm.MetrologyShape.line((60.0, 40.0), (60.0, 45.0))
    model = model_of((circle, dict(n_calipers=16)),
                     (flat, dict(n_calipers=2, caliper_half_len=3.0)))
    assert model.num_objects == 2
    # Turned by -90 degrees and doubled, (15, 0) from the origin becomes (0, -30).
    where = dict(x=70.0, y=120.0, angle=-np.pi / 2, scale=2.0, origin=(20.0, 10.0))
    rim, failed = model.apply(disc(40.0), **where)
    c = rim.circle
    assert (c.cx, c.cy, c.r) == pytest.approx((70, 90, 40), abs=0.05)
    assert (rim.kind, rim.status, rim.n_used) == ("circle", "converged", 16)
    assert rim.rms <= rim.max_dev < 0.1 and rim.inliers == list(range(16))
    assert (rim.line, rim.ellipse, rim.rectangle, rim.slot) == (None,) * 4
    assert isinstance(failed, vm.MetrologyError) and failed.message

    placed, _ = model.layout(**where)
    assert [(p.object_index, p.caliper_index) for p in placed] == [(0, i) for i in range(16)]
    first = placed[1]
    assert (first.kind, first.radius) == ("radial", pytest.approx(40))
    assert first.center == pytest.approx((70, 90), abs=1e-3)
    assert first.angle == pytest.approx(2 * np.pi / 16 - np.pi / 2, abs=1e-4)
    hit = rim.hits[1]
    assert (hit.x, hit.y) == pytest.approx(
        (70 + 40 * np.cos(first.angle), 90 + 40 * np.sin(first.angle)), abs=0.1)

    traced, lost = model.explain(disc(40.0), **where)
    assert (traced.object_index, canon(traced.result)) == (0, canon(rim))
    assert canon([d.placement for d in traced.calipers]) == canon(placed)
    assert canon([d.trace.edges[0] for d in traced.calipers]) == canon(rim.hits)
    assert lost.result.message == failed.message
    assert [d.trace.reject for d in lost.calipers] == ["no_edge"] * 2
    for scale in (0.0, -1.0, np.nan):
        for call in (model.apply, model.explain):
            with pytest.raises(vm.ConfigError, match="scale"):
                call(disc(40.0), 0.0, 0.0, scale=scale)
        with pytest.raises(vm.ConfigError, match="scale"):
            model.layout(0.0, 0.0, scale=scale)


def test_a_match_is_a_place():
    """Teach a bracket and its bore, find the turned bracket elsewhere, and measure the bore
    there: a match brings its origin, and a pose without one says what is missing."""
    def part(cx, cy, turn):
        y, x = np.mgrid[:320, :420].astype(float)
        c, s = np.cos(turn), np.sin(turn)
        u, v = c * (x - cx) + s * (y - cy), c * (y - cy) - s * (x - cx)
        plate = np.minimum(np.minimum(50 - abs(u), 36 - abs(v)), 60 - abs(u + v))
        inside = np.minimum(plate, np.hypot(u - 18, v + 6) - 15)
        return (40 + 160 * np.clip(inside + 0.5, 0, 1)).round().astype(np.uint8)

    shapes = vm.ShapeModel(part(100, 90, 0.0), (44, 48, 112, 84))
    scene = part(262.3, 171.6, 0.4)
    (match,) = vm.ShapeMatcher().find(scene, shapes)
    model = model_of((vm.MetrologyShape.circle((118.0, 84.0), 15.0), dict(caliper_half_len=5.0)))
    (bore,) = model.apply(scene, match)
    assert bore.status == "converged" and 2 * bore.circle.r == pytest.approx(30.0, abs=0.05)
    (traced,) = model.explain(scene, match)
    assert canon(traced.result) == canon(bore)
    assert canon(model.layout(match)[0]) == canon([c.placement for c in traced.calipers])

    # The hole is where the image it was drawn in says, whatever the frame of the model.
    c, s = np.cos(0.4), np.sin(0.4)
    hole = (262.3 + 18 * c + 6 * s, 171.6 + 18 * s - 6 * c)
    turned = vm.ShapeModel(part(100, 90, 0.0), (44, 48, 112, 84), vm.ShapeModelConfig(reference_angle=1.0))
    for other in (shapes, turned, turned.resample_at(1.0)):
        (found,) = vm.ShapeMatcher().find(scene, other)
        placed = np.array(found.reference_matrix()) @ (118.0, 84.0, 1.0)
        assert tuple(placed) == pytest.approx(hole, abs=0.1)
        (bore,) = model.apply(scene, found)
        assert (bore.status, bore.circle.cx, bore.circle.cy) == ("converged", *(pytest.approx(v, abs=0.03) for v in hole))

    pose = (match.x, match.y, match.angle, match.scale)
    (same,) = model.apply(scene, *pose, origin=shapes.origin)
    assert same.circle.r == pytest.approx(bore.circle.r, abs=1e-3)
    calls = [lambda *a, **k: model.apply(scene, *a, **k), model.layout, lambda *a, **k: model.explain(scene, *a, **k)]
    for call in calls:
        with pytest.raises(vm.ConfigError, match="origin is missing"):
            call(*pose)
        for args, more in ((([match],), {}), ((None,), {}), ((3.0,), {}), ((match, 1.0), {}),
                           ((match,), dict(origin=(0.0, 0.0)))):
            with pytest.raises(TypeError, match="ShapeMatch"):
                call(*args, **more)


def test_an_object_uses_its_own_settings():
    img = disc(30.0)
    img[84:97, 94:109] = 200  # the first caliper finds an edge 8 px outside the rim
    settings = dict(n_calipers=16, caliper_half_len=12.0, caliper_half_width=2.0,
                    measure=vm.MeasureConfig(select="strongest"))
    shape = vm.MetrologyShape.circle((70.0, 90.0), 30.0)
    plain, robust = (model_of((shape, dict(settings, fit=fit))).apply(img, 0.0, 0.0)[0]
                     for fit in (vm.FitConfig(), vm.FitConfig("tukey", 2.0)))
    assert (plain.inliers, plain.n_used) == (list(range(16)), 16)
    assert (len(robust.hits), robust.inliers, robust.n_used) == (16, list(range(1, 16)), 15)
    line = vm.MetrologyShape.line((30.0, 20.0), (30.0, 90.0))
    for placed in model_of((shape, settings), (line, settings)).layout(0.0, 0.0):
        assert (placed[0].half_len, placed[0].half_width) == (12, 2)
    half = model_of((vm.MetrologyShape.circle((70.0, 90.0), 30.0, (0.0, 1.0)), settings))
    assert max(p.angle for p in half.layout(0.0, 0.0)[0]) <= 1.0
    with pytest.raises(vm.ConfigError, match="radius"):
        model_of((vm.MetrologyShape.circle((0.0, 0.0), 0.0), {}))
    (good,) = model_of((vm.MetrologyShape.line((0.0, 5.0), (10.0, 5.0)), dict(n_calipers=3))
                       ).layout(1.0, 2.0, origin=(0.0, 0.0))
    assert [(p.kind, p.center, p.radius) for p in good] == [
        ("rect", pytest.approx((x, 7), abs=1e-4), None) for x in (1, 6, 11)]


def test_rectangles_ellipses_and_slots():
    y, x = np.mgrid[:192, :256]
    inside = np.minimum(60 - abs(x - 128), 40 - abs(y - 96))
    img = (20 + 180 * np.clip(inside + 0.5, 0, 1)).astype(np.float32)
    model = model_of((vm.MetrologyShape.rectangle((0.0, 0.0), (60.0, 40.0)),
                      dict(n_calipers=16, caliper_half_width=3.0)))
    (r,) = model.apply(img, 128.0, 96.0)
    assert (r.kind, r.status, r.line, list(r.inliers)) == ("rectangle", "converged", None, list(range(16)))
    assert (r.rectangle.rect.hx, r.rectangle.rect.hy) == pytest.approx((60, 40), abs=0.02)
    img[:, 150:] = 20.0
    (r,) = model.apply(img, 128.0, 96.0)
    assert (r.status, r.rectangle.rect, list(r.inliers)) == ("incomplete", None, [])
    assert r.rectangle.sides[0] is None and r.rectangle.sides[2] is not None

    oval = (20 + 180 * (((x - 128) / 60) ** 2 + ((y - 96) / 40) ** 2 < 1)).astype(np.uint8)
    slot = (20 + 180 * (np.hypot(np.maximum(abs(x - 128) - 30, 0), y - 96) < 20)).astype(np.uint8)
    shapes = [vm.MetrologyShape.ellipse((0.0, 0.0), (60.0, 40.0), angle=0.0),
              vm.MetrologyShape.slot((0.0, 0.0), 30.0, 20.0)]
    (e,), (s,) = (model_of((shape, {})).apply(i, 128.0, 96.0) for shape, i in zip(shapes, (oval, slot)))
    assert (e.kind, s.kind) == ("ellipse", "slot")
    assert (e.ellipse.a, e.ellipse.b) == pytest.approx((60, 40), abs=0.5)
    assert (s.slot.slot.half_length, s.slot.slot.radius) == pytest.approx((30, 20), abs=0.5)


# ---------------------------------------------------------------------------
# Ribbons
# ---------------------------------------------------------------------------

ALONG = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
NORMAL = np.array([-ALONG[1], ALONG[0]])
MIDDLE = np.array([120.0, 100.0])


def test_a_ribbon_and_its_trace():
    image, prior = ribbon_image()  # 40 px wide, the prior 6 px off along +n
    image[:, 150:170] = 40  # a break: those stations find no edge
    tracker = vm.RibbonTracker()
    ribbon = tracker.track(image, prior)
    n = len(ribbon.reject)
    seen = np.array([r is None for r in ribbon.reject])
    assert "no_edge" in ribbon.reject and ribbon.rejects["no_edge"] >= 2
    assert (ribbon.n_used, ribbon.support) == (seen.sum(), pytest.approx(seen.mean()))
    assert ribbon.longest_gap >= 16 and ribbon.stop in ("converged", "pass_limit")
    assert ribbon.spacing == pytest.approx(4, abs=0.1)
    for array in (ribbon.centerline, ribbon.normals, ribbon.center, ribbon.first, ribbon.second):
        assert array.shape == (n, 2) and array.dtype == np.float32
    # Before the break; its slanted ends pull the last stations.
    np.testing.assert_allclose((ribbon.centerline - MIDDLE)[:20] @ NORMAL, 0, atol=0.05)
    np.testing.assert_allclose(ribbon.normals[:20], np.tile(NORMAL, (20, 1)), atol=0.02)
    assert np.array_equal(np.isnan(ribbon.width), ~seen) and np.array_equal(np.isnan(ribbon.offset), ~seen)
    np.testing.assert_allclose(ribbon.width[:20], 40, atol=0.1)
    # The first edge is on the -n side.
    np.testing.assert_allclose((ribbon.first - MIDDLE)[:20] @ NORMAL, -20, atol=0.1)
    np.testing.assert_allclose((ribbon.second - MIDDLE)[:20] @ NORMAL, 20, atol=0.1)
    widths = ribbon.width[seen]
    assert (ribbon.width_min, ribbon.width_max, ribbon.width_mean) == pytest.approx(
        (widths.min(), widths.max(), widths.mean()), abs=1e-4)
    offsets = ribbon.offset[seen]
    assert (ribbon.width_std, ribbon.center_rms, ribbon.center_max_dev) == pytest.approx(
        (widths.std(), np.sqrt(np.mean(offsets**2)), np.abs(offsets).max()), abs=1e-3)
    assert ribbon.center_max_dev > 2 * ribbon.center_rms
    assert ribbon.passes[0].solve.correction_max > 5 > ribbon.passes[-1].solve.correction_max
    last = ribbon.passes[-1]
    assert ribbon.n_used <= last.n_valid < n and last.solve.step_scale == 1.0 < last.solve.irls_iters
    assert ribbon.ends is None and ribbon.path_margin is None and np.isnan(ribbon.margin).all()

    trace = tracker.explain(image, prior)
    assert canon(trace.result) == canon(ribbon)
    assert len(trace.passes) == len(ribbon.passes) > 1
    for p in trace.passes:
        lost = np.array([r is not None for r in p.reject])
        assert lost.any() and np.array_equal(np.isnan(p.observed), lost) and not p.weights[lost].any()
        np.testing.assert_array_equal(p.normals[:, 0], -p.tangents[:, 1])
        np.testing.assert_allclose((p.strip_starts + p.strip_ends) / 2, p.points, atol=1e-3)
        assert (p.windows[:, 0] < 0).all() and (p.windows[:, 1] > 0).all()
        assert len(p.calipers) == n and isinstance(p.calipers[0], vm.CaliperTrace)
    assert np.abs(trace.passes[0].corrections).max() == ribbon.passes[0].solve.correction_max
    assert (trace.start_cap, trace.end_cap, len(trace.measure)) == (None, None, n)
    for i, st in enumerate(trace.measure):
        assert (st.point, st.reject) == (tuple(ribbon.centerline[i]), ribbon.reject[i])
        if seen[i]:
            assert (st.pair.width, st.offset, st.confidence) == (
                ribbon.width[i], ribbon.offset[i], ribbon.confidence[i])
        else:
            assert (st.pair, st.offset, st.confidence) == (None, None, None)
            assert st.caliper.reject == (None if st.reject == "no_pair" else st.reject)


def test_a_ribbon_that_is_not_there():
    image, prior = ribbon_image()
    dark = 220 - image
    assert vm.RibbonTracker(vm.RibbonConfig("dark")).track(dark, prior).support == 1.0
    for tracker, img in [(vm.RibbonTracker(), dark), (vm.RibbonTracker(), np.full_like(image, 100))]:
        trace = tracker.explain(img, prior)
        ribbon = trace.result
        assert (ribbon.stop, ribbon.n_used, ribbon.width_mean, ribbon.center_rms) == (
            "too_few_valid", 0, None, None)
        assert ribbon.passes[0].solve is None and np.isnan(ribbon.width).all()
        assert not trace.passes[0].weights.any() and np.isnan(trace.passes[0].observed).all()
    tracker = vm.RibbonTracker()
    for bad in (prior[:1], prior[:, :1], np.array([[1, 1], [np.nan, 2]]), np.ones((2, 2)),
                prior.astype(np.int32), prior.tolist()):
        with pytest.raises((ValueError, TypeError)):
            tracker.track(image, bad)


def test_a_coupled_ribbon_and_a_mask():
    image, prior = ribbon_image()
    stage = vm.RibbonCaliper(derivative="continuous")
    tracker = vm.RibbonTracker(vm.RibbonConfig(track=stage, measure=stage, pairing=vm.RibbonCoupling()))
    trace = tracker.explain(image, prior)
    ribbon = trace.result
    assert ribbon.support == 1.0 and abs(ribbon.width_mean - 40) < 0.1
    assert np.isfinite(ribbon.margin).all() and np.isnan(ribbon.wall).all() and set(ribbon.wall_side) == {None}
    assert ribbon.path_margin > 1 and ribbon.passes[0].path_margin > 1 and ribbon.passes[0].path_evidence > 0
    assert np.isfinite(trace.passes[0].margins).all() and trace.measure[0].margin == ribbon.margin[0]
    mask = np.ones_like(image)
    assert canon(tracker.track(image, prior, mask)) == canon(ribbon)
    assert tracker.track(image, prior, 0 * mask).support == 0
    with pytest.raises(ValueError):
        tracker.explain(image, prior, mask[1:])
    with pytest.raises(vm.ConfigError, match="continuous"):
        vm.RibbonTracker().track(image, prior, mask)
    for bad in (dict(min_margin=0.2), dict(pairing=None, min_width=90.0)):
        with pytest.raises(vm.ConfigError):
            vm.RibbonTracker(vm.RibbonConfig(**{"pairing": vm.RibbonCoupling(), **bad}))


def test_the_ends_of_a_ribbon():
    """A capsule 30 px wide, its end discs 60 px from the middle on both sides."""
    image, walls, heading = capsule()

    def off_rim(points):
        q = points - MIDDLE
        s = np.clip(q @ ALONG, -60, 60)
        return np.abs(np.linalg.norm(q - np.outer(s, ALONG), axis=1) - 15).max()

    prior = MIDDLE + np.outer(np.arange(-72, 72.1, 4), ALONG) + 2 * NORMAL
    config = vm.RibbonConfig(min_width=20.0, max_width=45.0, ends=vm.RibbonCapConfig())
    trace = vm.RibbonTracker(config).explain(image, prior)
    ends = trace.result.ends
    for end, traced, way in [(ends.start, trace.start_cap, -1), (ends.end, trace.end_cap, 1)]:
        cap = end.cap
        assert end.reject is None and trace.result.reject[end.station] is None
        assert cap.rim.shape == (61, 2) and cap.rim_evidence.shape == (61,) and off_rim(cap.rim) < 0.5
        assert (cap.coverage, np.dot(cap.outward, ALONG)) == (1, pytest.approx(way, abs=0.01))
        assert (traced.station, traced.rays, canon(traced.cap)) == (end.station, 61, canon(cap))
        assert traced.response.shape == traced.evidence.shape == (61, len(traced.radii))
        assert traced.evidence.dtype == np.bool_

    capper = vm.RibbonCapper()
    end = capper.measure(image, walls, heading)
    cap = end.cap
    assert (end.station, end.reject) == (None, None)
    assert off_rim(cap.rim) < 0.3 and cap.evidence > 0.6
    assert (cap.extent, cap.half_chord) == pytest.approx((15, 15), abs=0.3)
    assert cap.center == pytest.approx(MIDDLE + 60 * ALONG, abs=0.01)
    np.testing.assert_allclose(cap.rim[[0, -1]], walls, atol=1e-4)
    keep = np.ones_like(image)
    assert canon(capper.measure(image, walls, heading, mask=keep).cap) == canon(cap)
    middle = tuple(tuple(np.array(w) - 60 * ALONG) for w in walls)
    for want, args in [("weak", (np.full_like(image, 40), walls, heading)),
                       ("weak", (image, walls, heading, "dark")),
                       ("geometry", (image, (walls[0], walls[0]), heading)),
                       ("open", (image, middle, heading))]:
        end = capper.measure(*args)
        assert (end.cap, end.reject) == (None, want)
    with pytest.raises(vm.ConfigError):
        capper.measure(image, walls, heading, polarity="grey")


def test_a_threshold_takes_the_full_scale():
    """5 grey levels of an 8-bit image, in each of them; a plain number has no unit. One that
    nothing can pass says so."""
    img = bar(np.uint8)
    rect = ((44.5, 40.0), 0.0, 30.0, 6.0)
    want = [e.x for e in vm.Caliper.rect(*rect).measure(img)]
    small = img.astype(np.float32) / 255
    for other, full_scale in ((img.astype(np.uint16) * 257, 65535), (small, 1)):
        config = vm.MeasureConfig(threshold=vm.Contrast.gray_levels(5, full_scale=full_scale))
        assert [e.x for e in vm.Caliper.rect(*rect, config).measure(other)] == pytest.approx(want, abs=1e-3)
    assert repr(config.threshold) == "Contrast.gray_levels(5.0, full_scale=1.0)"
    with pytest.raises(vm.ConfigError, match="full_scale"):
        vm.Caliper.rect(*rect, vm.MeasureConfig(threshold=vm.Contrast.gray_levels(5, full_scale=0)))

    lost = vm.Caliper.rect(*rect).measure(small)
    trace = vm.Caliper.rect(*rect).explain(small)
    model = model_of((vm.MetrologyShape.circle((44.0, 40.0), 15.0), {}))
    (failed,), (traced,) = model.apply(small, 0.0, 0.0), model.explain(small, 0.0, 0.0)
    prior = np.array([[31, 20], [31, 70]], np.float32)
    edge = vm.EdgeTracker(vm.EdgeTrackConfig("any")).track(small, prior)
    ribbon = vm.RibbonTracker().track(small, prior)
    assert lost.reject == "no_edge" and "full_scale" in repr(lost)
    for hint in (lost.hint, trace.hint, failed.message, traced.result.message, edge.hint, ribbon.hint):
        assert "full_scale" in hint
    with pytest.raises(IndexError, match="full_scale"):
        lost[0]
    assert vm.Caliper.rect(*rect).measure(img).hint is None
    with pytest.raises(TypeError, match="threshold"):
        vm.MeasureConfig(threshold=5.0)


def test_a_ribbon_caliper_as_a_measure_config():
    m = vm.RibbonCaliper(threshold=vm.Contrast.raw(7.0), sigma=1.5, step=0.5, off_image="reject").to_measure_config()
    assert (m.select, m.polarity, m.threshold, m.sigma, m.step, m.off_image) == (
        "all", "any", vm.Contrast.raw(7.0), 1.5, 0.5, "reject")


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


def test_an_edge_and_its_trace():
    """The prior runs down the image, 3.5 px right of the edge, so +n points to -x and the
    scan goes from the dark side to the bright one."""
    image = step_image()
    prior = np.array([[103, 20], [103, 140]], np.float32)
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig("rising"))
    edge = tracker.track(image, prior)
    n = len(edge.station_reject)
    assert (n, edge.n_observed, edge.support, edge.reject, edge.rejects) == (31, 31, 1, None, {})
    assert not edge.closed and edge.curve.shape == (n, 2) and edge.curve.dtype == np.float32
    for points in (edge.curve, edge.edge):
        np.testing.assert_allclose(points[:, 0], 99.5, atol=0.05)
    np.testing.assert_allclose(edge.points[:, 0], 103, atol=1e-3)
    np.testing.assert_allclose(edge.offset, 3.5, atol=0.05)
    np.testing.assert_allclose(edge.normals, [[-1, 0]] * n, atol=1e-6)
    np.testing.assert_allclose(edge.tangents, [[0, 1]] * n, atol=1e-6)
    assert (edge.strength > 0).all()
    noise = np.random.default_rng(0).integers(0, 20, image.shape, np.uint8)
    noisy = tracker.track(image + noise, prior)
    off = np.hypot(*(noisy.edge - noisy.curve).T)
    assert (noisy.residual_rms, noisy.residual_max) == pytest.approx(
        (np.sqrt(np.mean(off**2)), off.max()), abs=1e-5)
    assert noisy.residual_max > 1.5 * noisy.residual_rms

    def strength(radius):
        caliper = vm.EdgeCaliper(derivative="smooth_then_central", kernel_radius_px=radius)
        return vm.EdgeTracker(vm.EdgeTrackConfig("rising", caliper=caliper)).track(image, prior).strength[9]
    assert strength(1.0) > 1.01 * strength(4.0)

    trace = tracker.explain(image, prior)
    assert canon(trace.result) == canon(edge) and len(trace.calipers) == n
    np.testing.assert_allclose(trace.windows, [[-10, 10]] * n)
    assert trace.strip_starts[0, 0] >= trace.strip_ends[0, 0] + 20 and trace.calipers[0].edges

    missing = vm.EdgeTracker(vm.EdgeTrackConfig("falling")).track(image, prior)
    assert missing.reject == "too_few_observed" and not missing.observed.any()
    assert np.isnan(missing.offset).all() and missing.margin is None
    for call in (vm.EdgeTrackConfig, vm.EdgeTracker):
        with pytest.raises(TypeError):
            call()  # the polarity has no default


@pytest.mark.parametrize("selection", ["coupled", "independent"])
def test_an_edge_behind_a_mask(selection):
    image, prior = step_image(), np.array([[103, 20], [103, 140]], np.float32)
    mask = np.full(image.shape, 255, np.uint8)
    mask[60:100] = 0
    edge = vm.EdgeTracker(vm.EdgeTrackConfig("rising", selection=selection)).track(image, prior, mask)
    hidden = np.array([r == "masked" for r in edge.station_reject])
    inside = (edge.points[:, 1] > 64) & (edge.points[:, 1] < 96)
    assert hidden[inside].all() and np.array_equal(edge.observed, ~hidden)
    assert edge.rejects["masked"] == hidden.sum() and edge.longest_gap >= 28
    np.testing.assert_allclose(edge.curve[:, 0], 99.5, atol=0.05)  # bridged
    assert np.isnan(edge.edge[inside]).all()
    limited = vm.EdgeTrackConfig("rising", selection=selection, tuning=vm.EdgeTrackTuning(max_gap=10.0))
    assert vm.EdgeTracker(limited).track(image, prior, mask).reject == "gap_too_long"


def test_a_closed_edge():
    a = 2 * np.pi * np.arange(96) / 96
    prior = np.stack([70 + 43 * np.cos(a), 90 + 43 * np.sin(a)], axis=1)
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig("rising"))
    trace = tracker.explain(disc(40.0), prior, closed=True)
    edge = trace.result
    assert canon(tracker.track(disc(40.0), prior, None, True)) == canon(edge)
    assert edge.closed and edge.observed.all() and edge.longest_gap == 0
    radius = np.hypot(edge.curve[:, 0] - 70, edge.curve[:, 1] - 90)
    np.testing.assert_allclose(radius, 40, atol=0.1)
    # One station per interval, none repeated at the seam.
    assert np.linalg.norm(edge.points[0] - edge.points[-1]) == pytest.approx(4, abs=0.1)
    assert not tracker.track(disc(40.0), prior).closed
    for call in (lambda: tracker.track(disc(40.0), prior[:2], closed=True),
                 lambda: tracker.track(disc(40.0), prior, np.zeros((10, 10), np.uint8))):
        with pytest.raises(ValueError):
            call()
