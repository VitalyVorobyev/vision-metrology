"""Covariance of a fit, fits of several parts, `relate` and the metrology objects for them."""

import math

import numpy as np
import pytest

import vision_metrology as vm


def edge(y, n=20, noise=0.05):
    x = 10.0 * np.arange(n)
    off = np.where(np.arange(n) % 4 < 2, noise, -noise)
    return np.stack([x, y + off], axis=1)


def ring(cx, cy, r, n=24, noise=0.05):
    a = 2 * np.pi * np.arange(n) / n
    rr = r + np.where(np.arange(n) % 4 < 2, noise, -noise)
    return np.stack([cx + rr * np.cos(a), cy + rr * np.sin(a)], axis=1)


def test_a_line_states_its_covariance_and_extent():
    line = vm.fit_line(edge(100.0))
    assert line.covariance.shape == (2, 2) and line.covariance.dtype == np.float64
    # 20 points and 2 parameters.
    assert line.point_sigma == pytest.approx(line.rms * math.sqrt(20 / 18), rel=1e-5)
    assert line.covariance[1, 1] == pytest.approx(line.point_sigma**2 / 20, rel=1e-6)
    assert line.extent == pytest.approx((-95.0, 95.0), abs=1e-3)

    known = line.with_point_sigma(0.1)
    assert known.point_sigma == pytest.approx(0.1)
    assert known.covariance[1, 1] == pytest.approx(0.01 / 20)
    assert known.rms == line.rms and known.status == line.status
    with pytest.raises(vm.ConfigError):
        line.with_point_sigma(-1.0)


def test_circle_and_ellipse_state_their_covariance():
    circle = vm.fit_circle(ring(50.0, 40.0, 20.0))
    assert circle.covariance.shape == (3, 3)
    assert circle.covariance[2, 2] == pytest.approx(circle.point_sigma**2 / 24, rel=0.01)
    pts = ring(0.0, 0.0, 1.0, noise=0.0) * [40.0, 20.0]
    pts[::3] += 0.02
    assert vm.fit_ellipse(pts).covariance.shape == (5, 5)
    # Three points leave no residual, unless the caller knows their noise.
    three = vm.fit_circle(ring(0.0, 0.0, 10.0, n=3, noise=0.0))
    assert three.covariance is None and three.point_sigma is None
    assert three.with_point_sigma(0.1).covariance is not None


def test_a_part_of_a_contour_states_no_covariance_but_keeps_its_extent():
    pts = np.stack([np.linspace(0, 60, 61), np.zeros(61)], axis=1).astype(np.float32)
    (part,) = vm.segment_polyline(pts)
    assert part.line.status is None and part.line.covariance is None
    lo, hi = part.line.extent
    assert hi - lo == pytest.approx(60.0, abs=1e-3)
    assert vm.gap(part.line, vm.fit_line(edge(5.0)), "first", 0.1).width.middle.sigma is None


def test_known_datums():
    line = vm.Line.known((0.0, 0.0), (2.0, 0.0), (0.0, 50.0), np.zeros((2, 2)))
    assert (line.dx, line.dy, line.n_used, line.status) == (1.0, 0.0, 0, "converged")
    assert np.array_equal(line.covariance, np.zeros((2, 2)))
    circle = vm.Circle.known((3.0, 4.0), 5.0)
    assert circle.covariance is None
    assert vm.diameter(circle).value == 10.0 and vm.diameter(circle).sigma is None
    with pytest.raises(ValueError):
        vm.Line.known((0.0, 0.0), (0.0, 0.0), (0.0, 1.0))
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        vm.Circle.known((0.0, 0.0), 1.0, np.zeros((2, 3)))


def test_gap():
    a, b = vm.fit_line(edge(100.0)), vm.fit_line(edge(140.0))
    g = vm.gap(a, b, "mean", 0.05)
    assert g.reject is None
    assert g.width.middle.value == pytest.approx(40.0, abs=1e-3)
    assert g.width.length == pytest.approx(190.0, abs=1e-2)
    assert g.width.middle.sigma == pytest.approx(
        math.sqrt(a.covariance[1, 1] + b.covariance[1, 1]), rel=0.01
    )
    across = vm.fit_line(edge(0.0)[:, ::-1].copy())
    crossed = vm.gap(a, across, "mean", 0.05)
    assert crossed.width is None and crossed.reject == "too_oblique"
    assert crossed.angle.value == pytest.approx(math.pi / 2, abs=1e-3)
    far = vm.fit_line(edge(140.0) + [1000.0, 0.0])
    assert vm.gap(a, far, "first", 0.05).reject == "no_common_extent"
    with pytest.raises(vm.ConfigError):
        vm.gap(a, b, "third", 0.05)
    with pytest.raises(vm.ConfigError):
        vm.gap(a, b, "mean", 2.0)


def test_distances_and_angles():
    big = vm.fit_circle(ring(100.0, 80.0, 40.0))
    small = vm.fit_circle(ring(103.0, 84.0, 10.0))
    c = vm.concentricity(small, big)
    assert c.distance.value == pytest.approx(5.0, abs=1e-3)
    assert c.zone_diameter.value == 2 * c.distance.value
    assert c.zone_diameter.sigma == 2 * c.distance.sigma
    assert vm.circle_circle_distance(big, small).value == pytest.approx(25.0, abs=1e-3)

    base, side = vm.fit_line(edge(0.0)), vm.fit_line(edge(0.0)[:, ::-1].copy())
    assert vm.line_line_angle(base, side).value == pytest.approx(math.pi / 2, abs=1e-3)
    corner = vm.line_line_intersection(base, side)
    assert (corner.x, corner.y) == pytest.approx((0.0, 0.0), abs=0.05)
    assert corner.covariance.shape == (2, 2)
    assert vm.line_line_intersection(base, base) is None
    assert vm.line_circle_distance(base, big).value == pytest.approx(40.0, abs=0.05)
    square = vm.perpendicularity(side, base, length=200.0)
    assert square.zone.value == pytest.approx(200 * math.sin(abs(square.angle.value)), rel=1e-5)
    flat = vm.parallelism(vm.fit_line(edge(9.0)), base, 200.0)
    assert flat.zone.value == pytest.approx(0, abs=1e-3)
    for bad in (0.0, -1.0, math.nan, math.inf):
        for of in (vm.parallelism, vm.perpendicularity):
            with pytest.raises(vm.ConfigError):
                of(side, base, bad)


def test_every_shape_with_a_centre_is_a_point():
    circle = vm.fit_circle(ring(3.0, 4.0, 10.0))
    ellipse = vm.fit_ellipse(ring(0.0, 0.0, 1.0, noise=0.0) * [40.0, 20.0] + [3.0, 4.0])
    rect = vm.fit_rect(rect_sides((3.0, 4.0), 20.0, 10.0)).rect
    slot = vm.fit_slot(*slot_parts((3.0, 4.0), 20.0, 10.0)).slot
    point = vm.MeasuredPoint(3.0, 4.0, np.eye(2))
    for p in (circle, ellipse, rect, slot, point, (3.0, 4.0)):
        assert vm.point_point_distance(p, (0.0, 0.0)).value == pytest.approx(5.0, abs=1e-3)
    assert vm.point_point_distance(point, vm.MeasuredPoint(0, 0, np.zeros((2, 2)))).sigma == 1.0
    assert vm.point_point_distance(point, (0.0, 0.0)).sigma is None
    base = vm.Line.known((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), np.zeros((2, 2)))
    assert vm.point_line_distance(point, base).value == 4.0
    with pytest.raises(TypeError):
        vm.point_line_distance("origin", base)


def test_tolerance():
    limits = vm.Tolerance(lower=9.9, upper=10.1)
    assert limits.check(vm.Measured(10.0, 0.02), k=2.0) == "pass"
    assert limits.check(vm.Measured(10.08, 0.02), k=2.0) == "uncertain"
    assert limits.check(vm.Measured(10.2, 0.02), k=2.0) == "fail"
    assert limits.check(vm.Measured(10.08), k=0.0) == "pass"
    assert vm.Tolerance(upper=0.05).check(vm.Measured(0.01, 0.001), k=2.0) == "pass"
    for measured in (vm.Measured(10.0), vm.Measured(math.nan, 0.01)):
        with pytest.raises(ValueError) as refused:
            limits.check(measured, k=2.0)
        assert not isinstance(refused.value, vm.ConfigError)
    for bad in (vm.Tolerance(), vm.Tolerance(2.0, 1.0)):
        with pytest.raises(vm.ConfigError):
            bad.check(vm.Measured(1.0), k=0.0)
    with pytest.raises(vm.ConfigError):
        limits.check(vm.Measured(10.0, 0.1), k=-1.0)


def rect_sides(center, hx, hy):
    t = np.linspace(-0.7, 0.7, 6)[:, None]
    c = np.array(center)
    ex, ey = np.array([hx, 0.0]), np.array([0.0, hy])
    return [c + ex + t * ey, c + ey - t * ex, c - ex - t * ey, c - ey + t * ex]


def slot_parts(center, half_length, r):
    c = np.array(center)
    t = np.linspace(-0.8, 0.8, 6)[:, None] * [half_length, 0.0]
    a = np.linspace(-1.2, 1.2, 7)
    end = np.stack([half_length + r * np.cos(a), r * np.sin(a)], axis=1)
    return [c + t + [0.0, r], c - t - [0.0, r]], [c + end, c - end]


def test_fit_rect_and_slot():
    found = vm.fit_rect(rect_sides((100.0, 80.0), 40.0, 15.0))
    r = found.rect
    assert (r.cx, r.cy, r.hx, r.hy, r.angle) == pytest.approx((100, 80, 40, 15, 0), abs=1e-3)
    assert (r.status, r.n_used, len(r.corners)) == ("converged", 24, 4)
    assert r.with_point_sigma(0.1).covariance.shape == (5, 5)

    sides = rect_sides((100.0, 80.0), 40.0, 15.0)
    assert vm.fit_rect(np.array(sides)).rect.hx == r.hx
    sides[2] = np.empty((0, 2))
    missing = vm.fit_rect(sides)
    assert missing.rect is None and missing.rect_error == missing.side_errors[2]
    assert [s is None for s in missing.sides] == [False, False, True, False]
    assert f"side_errors=[None, None, {missing.side_errors[2]!r}, None]" in repr(missing)
    with pytest.raises(ValueError, match="expected 4 arrays of points, got 3"):
        vm.fit_rect(sides[:3])

    slot = vm.fit_slot(*slot_parts((100.0, 80.0), 40.0, 15.0)).slot
    assert (slot.cx, slot.cy, slot.half_length, slot.radius) == pytest.approx(
        (100, 80, 40, 15), abs=1e-3
    )
    assert slot.end_centers[0] == pytest.approx((140.0, 80.0), abs=1e-3)


def rect_image(hx, hy, center=(128.0, 96.0)):
    y, x = np.mgrid[:192, :256].astype(np.float32)
    inside = np.minimum(hx - abs(x - center[0]), hy - abs(y - center[1]))
    return (20 + 180 * np.clip(inside + 0.5, 0, 1)).astype(np.float32)


def test_metrology_objects():
    model = vm.MetrologyModel()
    shape = vm.MetrologyShape.rectangle((0.0, 0.0), (60.0, 40.0))
    model.add(vm.MetrologyObject(shape, n_calipers=16, caliper_half_width=3.0))
    img = rect_image(60.0, 40.0)
    (r,) = model.apply(img, 128.0, 96.0)
    assert (r.kind, r.status, r.line, r.slot) == ("rectangle", "converged", None, None)
    assert (r.rectangle.rect.hx, r.rectangle.rect.hy) == pytest.approx((60, 40), abs=0.02)
    assert list(r.inliers) == list(range(16))

    img[:, 150:] = 20.0
    (r,) = model.apply(img, 128.0, 96.0)
    assert (r.status, r.rectangle.rect, list(r.inliers)) == ("incomplete", None, [])
    assert r.rectangle.sides[0] is None and r.rectangle.sides[2] is not None
    trace = model.explain(img, 128.0, 96.0)[0]
    assert [c.trace.reject for c in trace.calipers[:4]] == ["no_edge"] * 4

    shapes = [
        vm.MetrologyShape.ellipse((0.0, 0.0), (60.0, 40.0), angle=0.5),
        vm.MetrologyShape.slot((0.0, 0.0), 30.0, 20.0),
    ]
    for shape, kind in zip(shapes, ("ellipse", "slot")):
        assert shape.kind == kind
        model = vm.MetrologyModel()
        obj = vm.MetrologyObject(shape, corner_margin=5.0)
        assert obj.corner_margin == 5.0
        model.add(obj)
        assert {p.kind for p in model.layout(128.0, 96.0)[-1]} >= {"radial"}


def test_reprs_are_python():
    from vision_metrology import Measured, MeasuredPoint, MetrologyShape, Tolerance  # noqa: F401
    from numpy import array  # noqa: F401

    for value in (
        Measured(1.5, 0.25),
        Tolerance(None, 2.0),
        MetrologyShape.rectangle((1.0, 2.0), (3.0, 4.0), 0.5),
        MetrologyShape.slot((1.0, 2.0), 3.0, 4.0),
        MetrologyShape.ellipse((1.0, 2.0), (3.0, 4.0)),
        MeasuredPoint(1.0, 2.0, np.eye(2)),
    ):
        assert repr(eval(repr(value))) == repr(value)
    line = vm.fit_line(edge(1.0))
    assert repr(vm.gap(line, line, "mean", 0.1)).startswith("Gap(angle=Measured(value=0.0")
