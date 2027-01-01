"""Fits, dimensions between them, profiles and height maps through the bindings."""

import math

import numpy as np
import pytest
import vision_metrology as vm

NAN = math.nan


def edge(y, n=20):
    """Points 10 px apart along y, off it by 0.05 in runs of two."""
    off = np.where(np.arange(n) % 4 < 2, 0.05, -0.05)
    return np.stack([10.0 * np.arange(n), y + off], axis=1)


def ring(cx, cy, r, n=24, noise=0.05):
    a = 2 * np.pi * np.arange(n) / n
    rr = r + np.where(np.arange(n) % 4 < 2, noise, -noise)
    return np.stack([cx + rr * np.cos(a), cy + rr * np.sin(a)], axis=1)


def oval(turn=0.3):
    x, y = (ring(0, 0, 1, n=40, noise=0) * [40, 25]).T
    c, s = math.cos(turn), math.sin(turn)
    return np.stack([100 + c * x - s * y, 80 + s * x + c * y], axis=1)


# ---------------------------------------------------------------------------
# Lines, circles, ellipses
# ---------------------------------------------------------------------------


def test_a_fit_and_its_quality():
    line = vm.fit_line(edge(100.0))
    assert (line.px, line.py, line.dx, line.dy) == pytest.approx((95, 100, 1, 0), abs=1e-3)
    assert line.extent == pytest.approx((-95.0, 95.0), abs=1e-3)
    assert line.rms == pytest.approx(0.05, abs=1e-3) and 0.055 < line.max_dev < 0.07
    assert (line.n_used, line.status) == (20, "converged")
    # 20 points and 2 parameters.
    assert line.point_sigma == pytest.approx(line.rms * math.sqrt(20 / 18), rel=1e-5)
    assert line.covariance.shape == (2, 2) and line.covariance.dtype == np.float64
    assert line.covariance[1, 1] == pytest.approx(line.point_sigma**2 / 20, rel=1e-6)
    known = line.with_point_sigma(0.1)
    assert (known.point_sigma, known.rms) == (pytest.approx(0.1), line.rms)
    assert known.covariance[1, 1] == pytest.approx(0.01 / 20)
    with pytest.raises(vm.ConfigError):
        line.with_point_sigma(-1.0)

    circle = vm.fit_circle(ring(50.0, 40.0, 20.0))
    assert (circle.cx, circle.cy, circle.r) == pytest.approx((50, 40, 20), abs=1e-3)
    assert (circle.n_used, circle.covariance.shape) == (24, (3, 3))
    three = vm.fit_circle(ring(0.0, 0.0, 10.0, n=3, noise=0.0))
    assert three.covariance is None and three.point_sigma is None
    assert three.with_point_sigma(0.1).covariance is not None

    ellipse = vm.fit_ellipse(oval())
    assert (ellipse.cx, ellipse.cy, ellipse.a, ellipse.b, ellipse.angle % math.pi) == pytest.approx(
        (100, 80, 40, 25, 0.3), abs=1e-3)
    assert ellipse.covariance.shape == (5, 5) and ellipse.n_used == 40


def test_a_fit_config_reaches_the_fit():
    pts = np.vstack([ring(50.0, 40.0, 20.0, n=40), [[120.0, 120.0]]])
    robust = vm.FitConfig(loss="tukey", loss_scale=2.0, ransac_iters=300, inlier_tol=1.0)
    fitter = vm.Fitter()
    assert fitter.fit_circle(pts).n_used == 41
    fitter.set_config(robust)
    assert (fitter.config().loss, fitter.fit_circle(pts).n_used) == ("tukey", 40)
    for name, points in [("fit_circle", pts), ("fit_ellipse", oval()), ("fit_line", edge(3.0))]:
        assert repr(getattr(vm.Fitter(robust), name)(points)) == repr(getattr(vm, name)(points, robust))
    wavy = oval() + 0.4 * np.sin(np.arange(40))[:, None]
    assert vm.fit_ellipse(wavy, vm.FitConfig(max_iters=1, tol=0.0)).status == "not_converged"
    with pytest.raises(ValueError):
        vm.fit_circle(pts, vm.FitConfig(ransac_iters=50, inlier_tol=1.0, min_inliers=41))
    with pytest.raises(vm.ConfigError, match="loss_scale"):
        vm.fit_circle(pts, vm.FitConfig(loss="huber", loss_scale=0.0))


def test_known_shapes():
    line = vm.Line.known((3.0, 4.0), (2.0, 0.0), (0.0, 50.0), np.diag([0.1, 0.2]))
    assert (line.px, line.py, line.dx, line.dy, line.extent) == (3, 4, 1, 0, (0, 50))
    assert (line.n_used, line.status) == (0, "converged")
    assert np.array_equal(line.covariance, np.diag([0.1, 0.2]))
    circle = vm.Circle.known((3.0, 4.0), 5.0)
    assert (circle.cx, circle.cy, circle.r, circle.covariance) == (3, 4, 5, None)
    with pytest.raises(ValueError):
        vm.Line.known((0.0, 0.0), (0.0, 0.0), (0.0, 1.0))
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        vm.Circle.known((0.0, 0.0), 1.0, np.zeros((2, 3)))


def rect_sides(center, hx, hy):
    t = np.linspace(-0.7, 0.7, 6)[:, None]
    c, ex, ey = np.array(center), np.array([hx, 0.0]), np.array([0.0, hy])
    return [c + ex + t * ey, c + ey - t * ex, c - ex - t * ey, c - ey + t * ex]


def slot_parts(center, half_length, r):
    c = np.array(center)
    t = np.linspace(-0.8, 0.8, 6)[:, None] * [half_length, 0.0]
    a = np.linspace(-1.2, 1.2, 7)
    end = np.stack([half_length + r * np.cos(a), r * np.sin(a)], axis=1)
    return [c + t + [0.0, r], c - t - [0.0, r]], [c + end, c - end]


def test_rectangles_and_slots():
    sides = rect_sides((100.0, 80.0), 40.0, 15.0)
    r = vm.fit_rect(sides).rect
    assert (r.cx, r.cy, r.hx, r.hy, r.angle) == pytest.approx((100, 80, 40, 15, 0), abs=1e-3)
    assert (r.status, r.n_used, len(r.corners)) == ("converged", 24, 4)
    assert r.with_point_sigma(0.1).covariance.shape == (5, 5)
    assert vm.fit_rect(np.array(sides)).rect.hx == r.hx
    sides[2] = np.empty((0, 2))
    missing = vm.fit_rect(sides)
    assert missing.rect is None and missing.rect_error == missing.side_errors[2]
    assert [s is None for s in missing.sides] == [False, False, True, False]
    with pytest.raises(ValueError, match="expected 4 arrays of points, got 3"):
        vm.fit_rect(sides[:3])

    found = vm.fit_slot(*slot_parts((100.0, 80.0), 40.0, 15.0))
    s = found.slot
    assert (s.cx, s.cy, s.half_length, s.radius) == pytest.approx((100, 80, 40, 15), abs=1e-3)
    assert s.end_centers[0] == pytest.approx((140.0, 80.0), abs=1e-3)
    assert (len(found.sides), len(found.ends), found.slot_error) == (2, 2, None)


# ---------------------------------------------------------------------------
# Poses of point pairs
# ---------------------------------------------------------------------------


def pairs(angle, scale, t, n=40):
    src = np.random.default_rng(0).random((n, 2)) * [100.0, 80.0]
    c, s = np.cos(angle), np.sin(angle)
    return src, scale * src @ np.array([[c, s], [-s, c]]) + t


def test_a_pose_of_point_pairs():
    src, dst = pairs(0.4, 1.0, [12.0, -7.0])
    dst += np.random.default_rng(1).normal(0.0, 0.02, dst.shape)
    pose = vm.fit_rigid(src, dst)
    assert (pose.angle, pose.scale) == (pytest.approx(0.4, abs=1e-3), 1.0)
    assert (pose.tx, pose.ty) == pytest.approx((12, -7), abs=0.05)
    assert 0 < pose.rms < pose.max_dev < 0.1 and (pose.n_used, pose.status) == (40, "converged")
    assert pose.inliers.dtype == np.uint32 and pose.inliers.tolist() == list(range(40))
    mapped = np.column_stack([src, np.ones(40)]) @ np.array(pose.matrix())[:2].T
    np.testing.assert_allclose(mapped, dst, atol=0.1)
    assert pose.covariance.shape == (3, 3) and pose.covariance.dtype == np.float64
    at_centre = pose.point_covariance(*src.mean(axis=0))
    assert at_centre.shape == (2, 2)
    assert np.trace(at_centre) < pose.covariance[1, 1] + pose.covariance[2, 2]
    stopped = vm.fit_rigid(src, dst, config=vm.FitConfig("huber", 0.005, max_iters=1))
    assert stopped.status == "not_converged"
    assert stopped.covariance is None and stopped.point_covariance(0.0, 0.0) is None


def test_a_similarity_with_weights_and_consensus():
    src, dst = pairs(-0.9, 1.5, [3.0, 40.0])
    dst[::4] = np.random.default_rng(3).random((10, 2)) * 150.0
    config = vm.FitConfig("tukey", 0.5, ransac_iters=300, inlier_tol=0.3, min_inliers=15)
    weights = np.ones(40, np.float32)
    weights[::4] = 0.0
    for pose in (vm.fit_similarity(src, dst, config=config), vm.fit_similarity(src, dst, weights)):
        assert (pose.scale, pose.angle, pose.n_used) == pytest.approx((1.5, -0.9, 30), abs=1e-3)
    assert pose.covariance.shape == (4, 4)
    assert vm.fit_similarity(src[1:3], dst[1:3]).covariance is None
    dst = pairs(-0.9, 1.0, [3.0, 40.0])[1] + 50 * (weights == 0)[:, None]
    assert vm.fit_rigid(src, dst, weights).ty == pytest.approx(40, abs=1e-3)

    for bad, match in [((src, dst[:7]), "size mismatch"), ((src[:1], dst[:1]), "insufficient data"),
                       ((np.ones((8, 2)), dst[:8]), "coincident"),
                       ((src, dst, -weights), "weights"),
                       ((src, dst[::-1].copy(), None, config), "no consensus")]:
        with pytest.raises(ValueError, match=match):
            vm.fit_similarity(*bad)


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------


def test_a_gap():
    a, b = vm.fit_line(edge(100.0)), vm.fit_line(edge(0.0) @ [[1, 0.02], [0, 1]] + [0, 138.1])
    widths = {w: vm.gap(a, b, w, 0.05) for w in ("first", "second", "mean")}
    g = widths["mean"]
    assert (g.reject, g.angle.value) == (None, pytest.approx(0.02, abs=1e-3))
    assert (g.width.smallest.value, g.width.middle.value, g.width.largest.value) == pytest.approx(
        (38.1, 40.0, 41.9), abs=0.05)
    assert g.width.length == pytest.approx(190.0, abs=1.0) and g.width.middle.sigma > 0
    crossed = vm.gap(a, vm.fit_line(edge(0.0)[:, ::-1].copy()), "mean", 0.05)
    assert (crossed.width, crossed.reject) == (None, "too_oblique")
    assert vm.gap(a, vm.fit_line(edge(140.0) + [1000, 0]), "first", 0.05).reject == "no_common_extent"
    for bad in (("third", 0.05), ("mean", 2.0)):
        with pytest.raises(vm.ConfigError):
            vm.gap(a, b, *bad)


def test_distances_and_angles():
    big, small = vm.fit_circle(ring(100.0, 80.0, 40.0)), vm.fit_circle(ring(103.0, 84.0, 10.0))
    c = vm.concentricity(small, big)
    assert c.distance.value == pytest.approx(5.0, abs=1e-3)
    assert (c.zone_diameter.value, c.zone_diameter.sigma) == (2 * c.distance.value, 2 * c.distance.sigma)
    assert vm.circle_circle_distance(big, small).value == pytest.approx(25.0, abs=1e-3)
    assert vm.diameter(big).value == pytest.approx(80.0, abs=1e-3) and vm.diameter(big).sigma > 0

    base, side = vm.fit_line(edge(0.0)), vm.fit_line(edge(30.0)[:, ::-1].copy())
    assert vm.line_line_angle(base, side).value == pytest.approx(math.pi / 2, abs=1e-3)
    corner = vm.line_line_intersection(base, side)
    assert (corner.x, corner.y) == pytest.approx((30.0, 0.0), abs=0.05)
    assert corner.covariance.shape == (2, 2) and vm.line_line_intersection(base, base) is None
    assert vm.line_circle_distance(base, big).value == pytest.approx(40.0, abs=0.05)
    turned = vm.fit_line(edge(9.0) @ [[1, 0.01], [0, 1]])
    zone = vm.parallelism(turned, base, 200.0)
    assert (zone.zone.value, abs(zone.angle.value)) == pytest.approx((2.0, 0.01), abs=1e-3)
    assert vm.perpendicularity(side, turned, length=200.0).zone.value == pytest.approx(2.0, abs=0.1)
    for of in (vm.parallelism, vm.perpendicularity):
        for bad in (0.0, NAN, math.inf):
            with pytest.raises(vm.ConfigError):
                of(side, base, bad)


def test_every_shape_with_a_centre_is_a_point():
    point = vm.MeasuredPoint(3.0, 4.0, np.eye(2))
    for p in (vm.fit_circle(ring(3.0, 4.0, 10.0)), vm.fit_ellipse(oval() - [97.0, 76.0]),
              vm.fit_rect(rect_sides((3.0, 4.0), 20.0, 10.0)).rect,
              vm.fit_slot(*slot_parts((3.0, 4.0), 20.0, 10.0)).slot, point, (3.0, 4.0)):
        assert vm.point_point_distance(p, (0.0, 0.0)).value == pytest.approx(5.0, abs=1e-3)
    assert vm.point_point_distance(point, vm.MeasuredPoint(0, 0, np.zeros((2, 2)))).sigma == 1.0
    assert vm.point_point_distance(point, (0.0, 0.0)).sigma is None
    base = vm.Line.known((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), np.zeros((2, 2)))
    assert vm.point_line_distance(point, base).value == 4.0
    with pytest.raises(TypeError):
        vm.point_line_distance("origin", base)


def test_a_tolerance():
    limits = vm.Tolerance(lower=9.9, upper=10.1)
    assert (limits.lower, limits.upper) == (9.9, 10.1)
    for value, want in [(10.0, "pass"), (10.08, "uncertain"), (10.2, "fail")]:
        assert limits.check(vm.Measured(value, 0.02), k=2.0) == want
    assert vm.Tolerance(upper=0.05).check(vm.Measured(0.01), k=0.0) == "pass"
    wider = vm.Measured(10.0, 0.03).with_allowance(0.04)
    assert (wider.value, wider.sigma) == (10.0, pytest.approx(0.05))
    assert vm.Measured(10.0).with_allowance(0.04).sigma is None
    loose = vm.Measured(10.0, 0.01, status="not_converged")
    assert repr(loose) == "Measured(value=10.0, sigma=0.01, status='not_converged')"
    assert limits.check(loose, k=2.0) == "uncertain"
    with pytest.raises(vm.ConfigError):
        vm.Measured(10.0, status="fine")
    with pytest.raises(vm.ConfigError):
        wider.with_allowance(-0.1)
    for measured in (vm.Measured(10.0), vm.Measured(NAN, 0.01)):
        with pytest.raises(ValueError) as refused:
            limits.check(measured, k=2.0)
        assert not isinstance(refused.value, vm.ConfigError)
    for bad, k in ((vm.Tolerance(), 0.0), (vm.Tolerance(2.0, 1.0), 0.0), (limits, -1.0)):
        with pytest.raises(vm.ConfigError):
            bad.check(vm.Measured(1.0, 0.1), k=k)


def test_contour_deviation():
    plate = np.array([(0, 0), (60, 0), (60, 40), (0, 40)], float)
    nominal = vm.Curve(plate, closed=True)
    stations = nominal.resample(2.0).points
    edges = stations.copy()
    edges[10:13, 1] = -0.5  # a bump on the first side, out of the part
    found = vm.contour_deviation(nominal, stations, edges, max_unseen=5.0, point_sigma=0.01)
    limits = vm.Tolerance(-0.2, 0.2)
    (bump,) = found.outside(limits)
    assert (bump.s_start, bump.s_end, bump.peak) == (20.0, 24.0, -0.5)
    assert found.check(limits, k=2.0) == "fail"
    assert (found.smallest.value, found.smallest.sigma, found.zone.value) == (-0.5, 0.01, 1.0)
    assert -found.smallest.value * np.sign(nominal.signed_area()) > 0  # too much material
    assert found.s[10] == 20.0 and found.deviation[10] == -0.5 and found.motion is None

    edges[9:14] = NAN
    hidden = vm.contour_deviation(nominal, stations, edges, max_unseen=5.0, point_sigma=0.01)
    assert (hidden.longest_unseen, hidden.seen) == (12.0, pytest.approx(0.95))
    assert np.isnan(hidden.deviation[9:14]).all() and hidden.outside(limits) == []
    assert hidden.check(limits, k=2.0) == "uncertain"

    moved = (stations + (0.3, -0.4)).astype(np.float32)
    fitted = vm.contour_deviation(nominal, stations, moved, 5.0, alignment="best_fit")
    assert fitted.zone.value < 1e-3
    assert fitted.motion.shift == pytest.approx((-0.3, 0.4), abs=1e-4)
    assert fitted.motion.largest == pytest.approx(0.5, abs=1e-4)
    assert fitted.motion.matrix()[:2, 2] == pytest.approx((-0.3, 0.4), abs=1e-3)

    with pytest.raises(vm.ConfigError, match="max_unseen"):
        vm.contour_deviation(nominal, stations, moved, 0.0)
    with pytest.raises(vm.ConfigError, match="alignment"):
        vm.contour_deviation(nominal, stations, moved, 5.0, alignment="best")
    with pytest.raises(ValueError, match="measured"):
        vm.contour_deviation(nominal, stations, moved[1:], 5.0)
    with pytest.raises(ValueError, match="no station saw an edge.*polarity"):
        vm.contour_deviation(nominal, stations, np.full_like(stations, NAN), 5.0)
    moved[3, 0] = np.inf
    with pytest.raises(ValueError, match="measured"):
        vm.contour_deviation(nominal, stations, moved, 5.0)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


def sheet(x, level):
    """Points on a level, off by 0.01 in runs of two."""
    off = np.where(np.arange(len(x)) // 2 % 2 == 0, 0.01, -0.01)
    return np.stack([x, level + off], axis=1)


X = 0.05 * np.arange(-200, 201)


def joint(gap=1.0):
    """Two sheets around x = 0, the right one 0.3 higher, with NaN rows between them."""
    points = sheet(X, np.where(X < 0, 0.0, 0.3))
    points[np.abs(X) < gap / 2] = NAN
    return vm.Profile(points)


def test_a_step_and_a_seam():
    p = joint()
    assert len(p) == 401 and p.points.shape == (401, 2) and p.points.dtype == np.float32
    left, right = p.line((-9.0, -1.0)), p.line((1.0, 9.0))
    assert left.reject is None and left.n_points in (160, 161) and left.correlation >= 1
    assert left.longest_hole == pytest.approx(0.05, abs=0.01)
    s = vm.step(left.fit, right.fit, 0.05)
    assert s.reject is None and s.angle.value == pytest.approx(0, abs=0.01)
    assert s.height.value == pytest.approx(0.3, abs=0.003) and 0 < s.height.sigma < 0.01
    assert vm.step(right.fit, left.fit, 0.05).height.value == pytest.approx(-0.3, abs=0.003)
    ends = p.end_of_face(left.fit, "right", 0.1), p.end_of_face(right.fit, "left", 0.1)
    seam = vm.seam(vm.Sheet(left.fit, ends[0]), vm.Sheet(right.fit, ends[1]), 0.05)
    # Half a sample past the last one on both sides.
    assert seam.reject is None and seam.gap.value == pytest.approx(0.95, abs=0.051)
    assert seam.gap.sigma > 0 and seam.flush.height.value == pytest.approx(0.3, abs=0.003)
    round_edge = vm.Circle.known((-1.5, -1.0), 1.0, np.eye(3) * 1e-6)
    assert vm.seam(vm.Sheet(left.fit, round_edge), vm.Sheet(right.fit, ends[1]),
                   0.05).gap.value == pytest.approx(0.975, abs=0.03)
    for call in (lambda: p.end_of_face(left.fit, "top", 0.1), lambda: p.line((1.0, 0.0)),
                 lambda: vm.step(left.fit, right.fit, -1.0)):
        with pytest.raises(vm.ConfigError):
            call()


def test_a_piece_says_why_it_has_no_fit():
    p = joint()
    assert (p.line((20.0, 30.0)).fit, p.line((20.0, 30.0)).reject) == (None, "too_few_points")
    assert p.line((-1.5, 1.5)).reject == "hole"
    robust = vm.PieceConfig(vm.FitConfig("tukey", 0.05), max_hole=0.5)
    assert p.line((-1.5, 2.0), robust).reject == "other_shape"
    assert p.line((-9.0, -1.0), vm.PieceConfig(min_points=500)).reject == "too_few_points"


def test_a_bend_and_a_bump():
    r = 1 / math.sqrt(2)
    bend = np.where(abs(X) < r, np.sqrt(np.clip(1 - X**2, 0, None)) - 2 * r, -abs(X))
    p = vm.Profile(sheet(X, bend))
    c = vm.corner(p.line((-7.0, -1.0)).fit, p.line((1.0, 7.0)).fit)
    assert c.angle.value == pytest.approx(math.pi / 2, abs=0.01)
    assert (c.point.x, c.point.y) == pytest.approx((0.0, 0.0), abs=0.02)
    assert p.circle((-0.7, 0.7)).fit.r == pytest.approx(1.0, abs=0.05)

    p = vm.Profile(sheet(X, np.clip(1.0 - ((X - 1) / 2) ** 2, 0, None)))
    base = p.line((-9.0, -2.5)).fit
    assert vm.corner(base, base) is None
    area = p.area((-1.2, 3.2), base, max_gap=0.2)
    assert area.net.value == pytest.approx(4 / 3 * 2, abs=0.03)
    assert area.net.value == pytest.approx(area.above.value - area.below.value)
    assert (area.missing, area.length) == (0, pytest.approx(4.4, abs=0.01))
    top = p.extremum((-1.0, 3.0), "highest", 1.0, base)
    assert top.reject is None and top.height.value == pytest.approx(1.0, abs=0.01)
    assert top.point == pytest.approx((1.0, 1.0), abs=0.1)
    missed = p.extremum((-0.8, 0.2), "highest", 0.5, base)
    assert (missed.point, missed.height, missed.reject) == (None, None, "at_end")
    with pytest.raises(vm.ConfigError):
        p.extremum((-2.0, 2.0), "biggest", 1.0)


def test_profile_frames():
    f = vm.ProfileFrame((0, 0, 5), (2, 0, 1), (0, 0, 3))
    assert (f.origin, f.across, f.up) == ((0, 0, 5), (1, 0, 0), (0, 0, 1))
    points = np.array([[1, 9, 7], [NAN] * 3], np.float32)
    got = vm.Profile.from_points(points, f).points
    assert got[0].tolist() == [1.0, 2.0] and np.isnan(got[1]).all()
    assert vm.ProfileFrame.xz().origin == (0.0, 0.0, 0.0)
    # A camera looks along its z axis, so a rise towards it lowers z.
    assert vm.ProfileFrame.of_sheet(vm.LaserPlane((0.0, 1.0, 0.0), -10.0)).up[2] == -1.0
    with pytest.raises(ValueError):
        vm.ProfileFrame((0, 0, 0), (0, 0, 1), (0, 0, 1))
    grid = vm.HeightGrid((0.0, 0.0), (1.0, 1.0), 4, 4)
    for call in (vm.Profile.from_points, vm.Profile.from_laser, vm.HeightMap(grid).add):
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            call(points)


# ---------------------------------------------------------------------------
# Height maps and planes
# ---------------------------------------------------------------------------


def pad_map():
    """A pad 0.8 high, 20 x 20 cells of 0.1 x 0.5, on a plate that rises along x."""
    grid = vm.HeightGrid((0.0, 0.0), (0.1, 0.5), 80, 40)
    row, col = np.mgrid[:40, :80]
    pad = (col >= 30) & (col < 50) & (row >= 10) & (row < 30)
    noise = np.random.default_rng(4).normal(0, 0.005, pad.shape)
    return grid, pad, (0.8 * pad + 0.001 * col + noise).astype(np.float32)


def test_a_map_of_points():
    grid, _, z = pad_map()
    m = vm.HeightMap(grid)
    x = 0.1 * np.arange(80)
    for k in (0, 1, 3):
        points = np.stack([x, np.zeros(80), z[k]], axis=1)
        assert m.add_at(points, (0.0, 0.5, 0.0), k) == 80
    assert np.isnan(m.image[2]).all() and not m.mask[2].any() and m.counts.sum() == 3 * 80
    np.testing.assert_array_equal(m.image[[0, 1, 3]], z[[0, 1, 3]])
    assert m.get(3, 2) is None and m.get(5, 3) == z[3, 5] and m.get(80, 0) is None
    assert m.center(3, 6) == pytest.approx((0.3, 3.0)) and repr(m.grid) == repr(grid)
    pose = np.eye(4)
    pose[:3, 3] = 0.3, 1.0, 5.0
    assert m.add(np.array([[0, 0, 0], [1e6, 0, 0]]), pose) == 1 and m.get(3, 2) == 5.0
    with pytest.raises(vm.ConfigError, match="2\\^28"):
        vm.HeightMap(vm.HeightGrid((0.0, 0.0), (1.0, 1.0), 1 << 16, 1 << 16))


def test_planes_volume_and_step():
    grid, pad, z = pad_map()
    m = vm.HeightMap.from_image(grid, z)
    around, on = (~pad).astype(np.uint8), pad.astype(np.uint8)
    plate, top = m.plane(around), m.plane(on)
    assert plate.slope == pytest.approx((0.01, 0.0), abs=1e-3) and plate.status == "converged"
    assert plate.covariance.shape == (3, 3) and plate.n_used == around.sum()
    assert plate.at(*plate.center) == plate.height
    assert plate.sigma_at(*plate.center) == pytest.approx(math.sqrt(plate.covariance[0, 0]))
    s = vm.plane_step(plate, top)
    assert abs(s.height.value - 0.8) < 5 * s.height.sigma and s.angle < 0.01
    v = m.volume(plate, on)
    assert abs(v.net.value - 16.0) < 5 * v.net.sigma and v.missing_area == 0
    f = m.flatness(plate, around)
    assert f.zone == pytest.approx(f.highest - f.lowest) and 0.02 < f.zone < 0.06
    assert (f.n_cells, f.n_missing) == (around.sum(), 0)
    assert m.flatness(plate, around, 0.99).zone < f.zone
    assert np.array_equal(m.over(plate).between(0.4, 1.0) > 0, pad)
    with pytest.raises(ValueError):
        m.plane(around[1:])
    with pytest.raises(vm.ConfigError):
        m.flatness(plate, None, 0.0)


def test_holes_stay_until_they_are_filled():
    grid, _, z = pad_map()
    z[20, 40] = z[3, 60] = z[3, 61] = NAN
    m = vm.HeightMap.from_image(grid, z)
    filled = m.fill_holes(1)
    assert filled.get(40, 20) == pytest.approx(0.84, abs=0.02)
    assert filled.counts[20, 40] == 0 and filled.get(60, 3) is None and m.get(40, 20) is None


def test_a_plane_through_points():
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 100, (200, 2))
    pts = np.column_stack([xy, 5 + 0.1 * xy[:, 0] - 0.2 * xy[:, 1] + rng.normal(0, 0.1, 200)])
    p = vm.fit_plane(pts)
    assert p.slope == pytest.approx((0.1, -0.2), abs=1e-3)
    assert p.normal == pytest.approx(np.array([-0.1, 0.2, 1]) / math.sqrt(1.05), abs=1e-3)
    assert p.point_sigma == pytest.approx(0.1, rel=0.2)
    with pytest.raises(vm.ConfigError):
        vm.fit_plane(pts, vm.FitConfig(ransac_iters=10))
    with pytest.raises(ValueError):
        vm.fit_plane(pts[:2])
