"""Features of laser profiles, and height maps."""

import math

import numpy as np
import pytest

import vision_metrology as vm


def sheet(x, level, seed=0):
    """Points every 0.05 mm on a level, off by 0.01 mm in runs of two."""
    off = np.where((np.arange(len(x)) + seed) // 2 % 2 == 0, 0.01, -0.01)
    return np.stack([x, level + off], axis=1)


def joint(gap=1.0, flush=0.3):
    """Two sheets around x = 0, with NaN rows between them."""
    x = 0.05 * np.arange(-200, 201)
    z = np.where(x < 0, 0.0, flush)
    points = sheet(x, z)
    points[np.abs(x) < gap / 2] = np.nan
    return vm.Profile(points)


def test_a_step():
    p = joint()
    assert len(p) == 401 and p.points.shape == (401, 2) and p.points.dtype == np.float32
    left, right = p.line((-9.0, -1.0)), p.line((1.0, 9.0))
    assert left.reject is None and left.n_points in (160, 161)
    assert left.longest_hole == pytest.approx(0.05, abs=0.01) and left.correlation >= 1
    s = vm.step(left.fit, right.fit, 0.05)
    assert s.reject is None
    assert s.height.value == pytest.approx(0.3, abs=0.003) and 0 < s.height.sigma < 0.01
    assert vm.step(right.fit, left.fit, 0.05).height.value == pytest.approx(-0.3, abs=0.003)
    assert vm.Tolerance(0.2, 0.4).check(s.height, 3.0) == "pass"
    with pytest.raises(vm.ConfigError):
        vm.step(left.fit, right.fit, -1.0)


def test_a_piece_says_why_it_has_no_fit():
    p = joint()
    assert p.line((20.0, 30.0)).reject == "too_few_points"
    assert p.line((20.0, 30.0)).fit is None
    assert p.line((-1.5, 1.5)).reject == "hole"
    robust = vm.PieceConfig(fit=vm.FitConfig(loss="tukey", loss_scale=0.05), max_hole=0.5)
    assert p.line((-1.5, 2.0), robust).reject == "other_shape"
    with pytest.raises(vm.ConfigError):
        p.line((1.0, 0.0))
    with pytest.raises(vm.ConfigError):
        p.line((0.0, 1.0), vm.PieceConfig(correlation=0.5))
    assert repr(vm.PieceConfig(min_points=7)).startswith("PieceConfig(fit=FitConfig(")


def test_a_seam_of_sharp_edges():
    p = joint(gap=1.0)
    faces = p.line((-9.0, -1.0)).fit, p.line((1.0, 9.0)).fit
    ends = p.end_of_face(faces[0], "right", 0.1), p.end_of_face(faces[1], "left", 0.1)
    s = vm.seam(vm.Sheet(faces[0], ends[0]), vm.Sheet(faces[1], ends[1]), 0.05)
    assert s.reject is None
    # Half a sample past the last one on both sides.
    assert s.gap.value == pytest.approx(0.95, abs=0.051) and s.gap.sigma > 0
    assert s.flush.height.value == pytest.approx(0.3, abs=0.003)
    assert "point" in repr(vm.Sheet(faces[0], ends[0]))
    with pytest.raises(vm.ConfigError):
        p.end_of_face(faces[0], "top", 0.1)


def test_a_seam_of_round_edges():
    a = np.linspace(math.pi / 2, math.pi / 2 + 1.2, 80)
    face = vm.Profile(sheet(0.05 * np.arange(200) + 3.0, 1.0)).line((3.0, 13.0)).fit
    other = vm.Profile(sheet(0.05 * np.arange(200) - 13.0, 1.0)).line((-13.0, -3.0)).fit

    def edge(x, sign):
        arc = np.stack([x + sign * np.cos(a), np.sin(a)], axis=1)
        arc[::2] *= 1.0005
        found = vm.Profile(arc).circle((min(arc[:, 0]) - 0.01, max(arc[:, 0]) + 0.01))
        return found.fit.with_point_sigma(face.point_sigma)

    s = vm.seam(vm.Sheet(other, edge(-3.0, -1)), vm.Sheet(face, edge(3.0, 1)), 0.05)
    # Centres 6 mm apart and two radii of 1 mm.
    assert s.gap.value == pytest.approx(4.0, abs=0.01)
    assert s.gap.sigma > 0


def test_a_bend_and_its_radius():
    x = 0.05 * np.arange(-160, 161)
    half = 1 / math.sqrt(2)
    y = np.where(np.abs(x) < half, np.sqrt(np.clip(1 - x**2, 0, None)) - 2 * half + 0.0,
                 -np.abs(x))
    p = vm.Profile(sheet(x, y))
    c = vm.corner(p.line((-7.0, -1.0)).fit, p.line((1.0, 7.0)).fit)
    assert c.angle.value == pytest.approx(math.pi / 2, abs=0.01)
    assert (c.point.x, c.point.y) == pytest.approx((0.0, 0.0), abs=0.02)
    assert p.circle((-0.7, 0.7)).fit.r == pytest.approx(1.0, abs=0.05)
    level = joint(flush=0.0).line((-9.0, -1.0)).fit
    assert vm.corner(level, level) is None


def test_a_bead():
    x = 0.05 * np.arange(-200, 201)
    bump = np.clip(1.0 - (x / 2) ** 2, 0, None)
    p = vm.Profile(sheet(x, bump))
    base = p.line((-9.0, -2.5)).fit
    area = p.area((-2.2, 2.2), base, max_gap=0.2)
    assert area.net.value == pytest.approx(4 / 3 * 2, abs=0.03)
    assert area.missing == 0 and area.length == pytest.approx(4.4, abs=0.01)
    assert area.net.value == pytest.approx(area.above.value - area.below.value)
    top = p.extremum((-2.0, 2.0), "highest", 1.0, base)
    assert top.height.value == pytest.approx(1.0, abs=0.01)
    assert top.point[0] == pytest.approx(0.0, abs=0.1) and top.reject is None
    missed = p.extremum((-1.8, -0.8), "highest", 0.5, base)
    assert (missed.point, missed.height, missed.reject) == (None, None, "at_end")
    with pytest.raises(vm.ConfigError):
        p.extremum((-2.0, 2.0), "biggest", 1.0)


def test_frames():
    f = vm.ProfileFrame((0, 0, 5), (2, 0, 1), (0, 0, 3))
    assert f.across == (1.0, 0.0, 0.0) and f.up == (0.0, 0.0, 1.0)
    points = np.array([[1, 9, 7], [np.nan] * 3], np.float32)
    got = vm.Profile.from_points(points, f).points
    assert got[0].tolist() == [1.0, 2.0] and np.isnan(got[1]).all()
    assert vm.ProfileFrame.xz().origin == (0.0, 0.0, 0.0)
    sheet_frame = vm.ProfileFrame.of_sheet(vm.LaserPlane((0.0, 0.8, 0.6), -150.0))
    assert sheet_frame.up[2] < 0
    with pytest.raises(ValueError):
        vm.ProfileFrame((0, 0, 0), (0, 0, 1), (0, 0, 1))


def test_the_frame_has_no_default():
    points = np.zeros((3, 3), np.float32)
    grid = vm.HeightGrid((0.0, 0.0), (1.0, 1.0), 4, 4)
    for call in (vm.Profile.from_points, vm.Profile.from_laser, vm.HeightMap(grid).add):
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            call(points)
    # A camera looks along its z axis, so a rise towards it lowers z.
    assert vm.ProfileFrame.of_sheet(vm.LaserPlane((0.0, 1.0, 0.0), -10.0)).up[2] == -1.0


def test_what_has_no_crown():
    x = 0.05 * np.arange(-200, 201)
    y = np.clip(1.0 - (x / 2) ** 2, 0, None)
    y[np.abs(x) < 0.6] = np.nan
    crown = lambda y: vm.Profile(sheet(x, y)).extremum((-3.0, 3.0), "highest", 1.0)  # noqa: E731
    assert crown(y).reject == "hole"
    assert crown(np.where(np.abs(x) < 2, 1.0, 0.0)).reject == "other_shape"
    with pytest.raises(vm.ConfigError, match="2\\^28"):
        vm.HeightMap(vm.HeightGrid((0.0, 0.0), (1.0, 1.0), 1 << 16, 1 << 16))


def pad_map():
    grid = vm.HeightGrid((0.0, 0.0), (0.1, 0.5), 80, 40)
    row, col = np.mgrid[:40, :80]
    pad = (col >= 30) & (col < 50) & (row >= 10) & (row < 30)
    noise = np.random.default_rng(4).normal(0, 0.005, pad.shape)
    return grid, pad, (0.8 * pad + 0.01 * col * 0.1 + noise).astype(np.float32)


def test_a_map_from_profiles_with_a_feed():
    grid, _, z = pad_map()
    m = vm.HeightMap(grid)
    x = 0.1 * np.arange(80)
    for k in range(40):
        if k == 5:
            continue
        points = np.stack([x, np.zeros(80), z[k]], axis=1)
        assert m.add_at(points, (0.0, 0.5, 0.0), k) == 80
    assert np.isnan(m.image[5]).all() and (m.mask[5] == 0).all() and m.counts.sum() == 39 * 80
    assert np.array_equal(np.delete(m.image, 5, 0), np.delete(z, 5, 0))
    assert m.get(3, 5) is None and m.get(3, 6) == z[6, 3] and m.get(80, 0) is None
    assert m.center(3, 6) == pytest.approx((0.3, 3.0))
    assert m.add(np.array([[1e6, 0, 0]]), np.eye(4)) == 0
    pose = np.eye(4)
    pose[:3, 3] = 0.3, 2.5, 1.0
    assert m.add(np.zeros((1, 3)), pose) == 1 and m.get(3, 5) == 1.0
    assert repr(m.grid) == repr(grid)


def test_planes_volume_and_step():
    grid, pad, z = pad_map()
    m = vm.HeightMap.from_image(grid, z)
    around, on = (~pad).astype(np.uint8), pad.astype(np.uint8)
    plate, top = m.plane(around), m.plane(on)
    assert plate.slope[0] == pytest.approx(0.01, abs=1e-3) and plate.status == "converged"
    assert plate.covariance.shape == (3, 3) and plate.n_used == around.sum()
    assert plate.at(*plate.center) == plate.height
    assert plate.sigma_at(*plate.center) == pytest.approx(math.sqrt(plate.covariance[0, 0]))
    s = vm.plane_step(plate, top)
    assert abs(s.height.value - 0.8) < 5 * s.height.sigma and s.angle < 0.01
    v = m.volume(plate, on)
    assert abs(v.net.value - 16.0) < 5 * v.net.sigma and v.missing_area == 0
    f = m.flatness(plate, around)
    assert f.zone == pytest.approx(f.highest - f.lowest) and 0.02 < f.zone < 0.06
    assert m.flatness(plate, around, 0.99).zone < f.zone
    over = m.over(plate).between(0.4, 1.0)
    assert np.array_equal(over > 0, pad)
    with pytest.raises(ValueError):
        m.plane(around[1:])
    with pytest.raises(vm.ConfigError):
        m.flatness(plate, None, 0.0)


def test_holes_stay_until_they_are_filled():
    grid, _, z = pad_map()
    z[20, 40] = z[3, 60] = z[3, 61] = np.nan
    m = vm.HeightMap.from_image(grid, z)
    with pytest.raises(ValueError):
        vm.CorrTemplate(m.image, (35, 15, 10, 10))
    filled = m.fill_holes(1)
    assert filled.get(40, 20) == pytest.approx(0.84, abs=0.02)
    assert filled.counts[20, 40] == 0 and filled.get(60, 3) is None
    assert np.isnan(m.image[20, 40])


def test_a_plane_through_points():
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, 100, (200, 2))
    pts = np.column_stack([xy, 5 + 0.1 * xy[:, 0] - 0.2 * xy[:, 1] + rng.normal(0, 0.1, 200)])
    p = vm.fit_plane(pts)
    assert p.slope == pytest.approx((0.1, -0.2), abs=1e-3)
    assert p.normal[2] == pytest.approx(1 / math.sqrt(1.05), abs=1e-3)
    assert p.point_sigma == pytest.approx(0.1, rel=0.2)
    with pytest.raises(vm.ConfigError):
        vm.fit_plane(pts, vm.FitConfig(ransac_iters=10))
    with pytest.raises(ValueError):
        vm.fit_plane(pts[:2])
