"""Edges, lines, contours, curves and laser stripes through the bindings."""

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import bracket, disc, stripe

NAN = float("nan")


def circle_points(cx, cy, r, n):
    a = 2.0 * np.pi * np.arange(n) / n
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


# ---------------------------------------------------------------------------
# Edges and lines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_edges_and_segments_of_a_step(dtype):
    """A step at x = 31.5 that rises to the right, on an image wider than high."""
    img = np.zeros((48, 80), dtype)
    img[:, 32:] = 200
    edgels = vm.detect_edges(img)
    assert {e.y for e in edgels} == set(range(1, 47))
    e = edgels[5]
    assert (e.x, e.nx, e.ny) == pytest.approx((31.5, 1.0, 0.0), abs=1e-3) and e.strength > 0
    detector = vm.Edge2DDetector(vm.Edge2DConfig(low_thresh=5.0))
    assert detector.config().low_thresh == 5.0
    detector.set_config(vm.Edge2DConfig(high_thresh=1e6))
    assert detector.detect(img) == []

    (s,) = vm.detect_line_segments(img, vm.LsdConfig(downscale_levels=0))
    assert (s.x1, s.x2) == pytest.approx((31.5, 31.5), abs=0.6)
    assert abs(s.y2 - s.y1) == pytest.approx(48, abs=4)
    assert s.length == pytest.approx(np.hypot(s.x2 - s.x1, s.y2 - s.y1), abs=1e-3)
    assert abs(np.sin(s.angle)) == pytest.approx(1, abs=0.01) and s.width == 2 and s.nfa < 0
    lines = vm.LsdDetector()
    assert lines.detect(img)
    lines.set_config(vm.LsdConfig(min_length=70.0))
    assert lines.config().min_length == 70.0 and lines.detect(img) == []

    # Degrees, as the third position of 0.5.0 took them.
    named = vm.LsdConfig()
    named.angle_tolerance = 22.5
    for degrees in (vm.LsdConfig(1, "binomial121", 22.5), vm.LsdConfig(angle_tolerance=2.0), named):
        with pytest.raises(vm.ConfigError, match="angle_tolerance .* radians"):
            vm.detect_line_segments(img, degrees)
    assert vm.detect_line_segments(img, vm.LsdConfig(angle_tolerance=np.pi / 2))


def test_presmooth_modes():
    for mode in ("none", "binomial121", "binomial5", "binomial7", "binomial_order:8"):
        assert vm.detect_line_segments(bracket(), vm.LsdConfig(pre_smooth=mode))
    for bad in ("binomial_order:3", "binomial_order:x", "unknown"):
        with pytest.raises(vm.ConfigError):
            vm.detect_line_segments(bracket(), vm.LsdConfig(pre_smooth=bad))


# ---------------------------------------------------------------------------
# The contour graph
# ---------------------------------------------------------------------------


def test_a_contour_graph_and_its_edges():
    img = disc(30.0)
    level = vm.Contrast.fraction_of_range(0.1).resolve_for(img)
    assert level > 0 and vm.Contrast.raw(7.0).resolve_for(img) == 7.0
    edgels = [e for e in vm.detect_edges(img) if e.strength >= level]
    assert vm.build_graph_from_edgels(160, 160, edgels, min_component_size=10_000).num_edges == 0
    graph = vm.build_graph_from_edgels(160, 160, edgels, record_strengths=True)
    assert (graph.num_edges, graph.num_junctions, graph.edge_is_loops()) == (1, 0, [True])
    (line,), (length,), (score,) = graph.polylines(), graph.edge_lengths(), graph.edge_scores()
    assert line.dtype == np.float32 and line.shape[1] == 2
    assert np.abs(np.hypot(line[:, 0] - 70, line[:, 1] - 90) - 30).max() < 0.2
    assert length == pytest.approx(2 * np.pi * 30, rel=0.05) and score > level
    curve = graph.edge_curve(0)
    assert curve.closed and curve.length == pytest.approx(length, abs=1e-3)
    with pytest.raises(IndexError):
        graph.edge_curve(1)
    (found,) = graph.segment_primitives(vm.ContourSegmentConfig(max_arc_dev=1.5))
    assert [p.kind for p in found.primitives] == ["arc"] and not found.unexplained
    assert abs(found.primitives[0].circle.r - 30) < 0.1
    assert vm.build_contour_graph(img, min_component_size=10_000).num_edges == 0

    for connectivity in (4, 8):
        assert vm.build_contour_graph(0 * img, connectivity=connectivity).num_nodes == 0
    for call in (lambda c: vm.build_contour_graph(img, connectivity=c),
                 lambda c: vm.build_graph_from_edgels(16, 16, [], connectivity=c),
                 lambda c: vm.label_components(img, c), lambda c: vm.boundaries_of_mask(img, c)):
        with pytest.raises(vm.ConfigError, match="4 or 8"):
            call(6)


def test_chains_close_a_broken_rim():
    img = 160 - disc(24.0)
    gaps = [(70 + 24 * np.cos(a), 90 + 24 * np.sin(a)) for a in (0.0, 4.0)]
    graph = vm.build_graph_from_edgels(160, 160, [
        e for e in vm.detect_edges(img) if all(np.hypot(e.x - x, e.y - y) >= 2 for x, y in gaps)])
    assert not any(graph.edge_is_loops())
    rim = max(graph.chains(), key=lambda c: len(c.points))
    assert rim.closed and len(rim.edges) == len(rim.gaps) == len(rim.reversed) > 1
    assert rim.starts[0] == 0 and rim.starts == sorted(rim.starts)
    lines = graph.polylines()
    for i, back, start in zip(rim.edges, rim.reversed, rim.starts):
        line = lines[i][::-1] if back else lines[i]
        np.testing.assert_array_equal(rim.points[start:start + len(line) - 1], line[:-1])
    curve = rim.to_curve()
    assert curve.closed and curve.length == pytest.approx(2 * np.pi * 24, rel=0.03)
    assert len(graph.chains(max_gap=0.0)) > len(graph.chains())
    assert sorted(i for c in graph.chains() for i in c.edges) == list(range(graph.num_edges))
    for bad in [dict(max_gap=-1.0), dict(max_gap=NAN), dict(min_radius=0.0)]:
        with pytest.raises(vm.ConfigError):
            graph.chains(**bad)


def test_polylines_are_smoothed_simplified_and_segmented():
    corner = np.array([[x, 0] for x in range(21)] + [[20, y] for y in range(1, 13)], np.float32)
    assert vm.simplify_polyline_rdp(corner, 0.1) == [0, 20, 32]
    assert vm.simplify_polyline_rdp(corner, 30.0) == [0, 32]
    corner[4, 1] = NAN
    assert vm.simplify_polyline_rdp(corner, 0.5)[:4] == [0, 3, 4, 5]

    zigzag = np.array([[0, 0], [1, 3], [2, -3], [3, 0]], np.float32)
    assert 0 < np.abs(vm.smooth_polyline(zigzag, 5.0)[:, 1]).max() < 3
    assert np.abs(vm.smooth_polyline(zigzag, np.inf)[:, 1]).max() < 1e-5
    for call in (vm.smooth_polyline, vm.simplify_polyline_rdp):
        for bad in (0.0, -1.0, NAN):
            with pytest.raises(vm.ConfigError, match=call.__name__):
                call(zigzag, bad)


@pytest.mark.parametrize("repeat", [False, True])
def test_a_closed_polyline_counts_each_point_once(repeat):
    corners = np.array([[0, 0], [12, 0], [12, 12], [0, 12]], np.float32)
    pts = np.linspace(corners, np.roll(corners, -1, axis=0), 12, endpoint=False, axis=1)
    pts = np.roll(pts.reshape(-1, 2), 5, axis=0)
    if repeat:
        pts = np.vstack([pts, pts[0]])
    sides = vm.segment_polyline(pts, is_closed=True, config=vm.ContourSegmentConfig(min_segment_points=11))
    assert len(sides.primitives) == 4 and not sides.unexplained
    assert sum(s.line.n_used for s in sides.primitives) == 48
    assert any(s.range[0] > s.range[1] for s in sides.primitives)
    starts, ends = ({p for p in map(lambda s: getattr(s, end), sides.primitives)} for end in ("start", "end"))
    assert starts == ends


def test_what_no_piece_describes_says_why():
    line = np.stack([np.arange(40), np.zeros(40)], axis=1).astype(np.float32)
    line[20, 1] = NAN
    found = vm.segment_polyline(line[:24])
    assert [p.range for p in found.primitives] == [(0, 19)]
    assert [(u.range, u.reason) for u in found.unexplained] == [((20, 20), "not_finite"), ((21, 23), "too_few_points")]
    scribble = np.random.default_rng(3).uniform(0, 40, (12, 2)).astype(np.float32)
    config = vm.ContourSegmentConfig(min_segment_points=12)
    (left,) = vm.segment_polyline(scribble, config=config).unexplained
    assert (left.range, left.reason) == ((0, 11), "no_fit")


def test_primitives_say_what_they_are():
    t = np.linspace(0.0, 1.5, 40)
    arc = np.stack([100 + 25 * np.sin(t), 75 - 25 * np.cos(t)], axis=1)
    line = np.stack([np.linspace(40, 99, 60), np.full(60, 50.0)], axis=1)
    first, second = vm.segment_polyline(np.vstack([line, arc]).astype(np.float32)).primitives
    assert first.end == second.start
    assert (first.kind, first.circle, second.kind, second.line) == ("line", None, "arc", None)
    assert first.start == pytest.approx((40, 50)) and first.end == pytest.approx((100, 50), abs=6)
    assert first.range[0] == 0 and second.range[1] == 99
    c = second.circle
    assert (c.cx, c.cy, c.r) == pytest.approx((100, 75, 25), abs=0.5)
    assert abs(second.sweep_angle) == pytest.approx(1.5, abs=0.25)
    assert second.start_angle == pytest.approx(-np.pi / 2, abs=0.25)
    assert 0 <= second.rms <= second.max_dev < 1


def test_boundaries_ring_island_and_clipping():
    mask = np.zeros((9, 12), np.uint8)
    mask[1:8, 1:8] = 255  # a 7x7 block ...
    mask[2:7, 2:7] = 0  # ... hollowed into a ring ...
    mask[4, 4] = 255  # ... with an island in the hole
    mask[3:6, 10:12] = 255  # and a block cut by the right border
    loops = vm.boundaries_of_mask(mask, 8)
    assert [(b.label, b.kind, b.parent, b.signed_area, b.is_clipped) for b in loops] == [
        (1, "outer", None, 49, False), (1, "hole", 0, -25, False),
        (2, "outer", None, 6, True), (3, "outer", None, 1, False)]
    # Half-pixel corners, clockwise on screen from the top-left one.
    assert loops[0].points.dtype == np.float32
    assert loops[0].points.tolist() == [[0.5, 0.5], [7.5, 0.5], [7.5, 7.5], [0.5, 7.5]]
    assert loops[2].on_border.tolist() == [False, True, False, False]
    assert loops[2].points[1].tolist() == [11.5, 2.5]
    assert "parent=None" in repr(loops[0]) and "is_clipped=False" in repr(loops[0])
    again = vm.boundaries(*vm.label_components(mask, 8), 8)
    assert repr(again) == repr(loops)
    diagonal = np.eye(2, dtype=np.uint8)
    assert (len(vm.boundaries_of_mask(diagonal)), len(vm.boundaries_of_mask(diagonal, 4))) == (1, 2)


def test_iso_contours():
    step = np.zeros((4, 6), np.uint8)
    step[:, 3:] = 200
    (chain,) = vm.iso_contours(step, 50.0)
    assert not chain.closed and chain.points.dtype == np.float32
    assert chain.points.tolist() == [[2.25, 3], [2.25, 2], [2.25, 1], [2.25, 0]]
    assert [c.closed for c in vm.iso_contours(disc(30.0), 100.0)] == [True]
    with pytest.raises(ValueError):
        vm.iso_contours(np.full((3, 3), NAN, np.float32), 0.5)


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------


def test_a_curve_measures_a_closed_polygon():
    box = np.array([[0, 0], [40, 0], [40, 20], [0, 20], [0, 0]], np.float32)
    curve = vm.Curve(box, closed=True)
    assert curve.closed and len(curve) == 4, "the closing repeat is dropped"
    assert (curve.length, curve.signed_area()) == (120.0, 800.0)
    assert curve.arc_lengths().tolist() == [0, 40, 60, 100]
    mid = curve.at(50.0)
    assert (mid.s, mid.point, mid.tangent, mid.normal) == (50, (40, 10), (0, 1), (-1, 0))
    assert curve.at(170.0).point == mid.point, "a closed curve wraps"
    assert curve.reversed().signed_area() == -800.0
    opened = vm.Curve(box)
    assert not opened.closed and len(opened) == 5 and opened.signed_area() is None
    assert opened.at(-1.0) is None and opened.at(121.0) is None
    for bad, match in [(np.zeros((1, 2)), "insufficient data"), (np.ones((4, 2)), "zero length"),
                       (np.array([[0, 0], [NAN, 1]]), "non-finite")]:
        with pytest.raises(ValueError, match=match):
            vm.Curve(bad)


def test_a_curve_on_a_circle():
    curve = vm.Curve(circle_points(100.0, 80.0, 50.0, 360), closed=True)
    frames = curve.frames(4.0)
    inward = (np.array([100.0, 80.0]) - curve.points) / 50.0
    np.testing.assert_allclose(frames.normals, inward, atol=1e-3)
    np.testing.assert_allclose(frames.tangents, np.stack([inward[:, 1], -inward[:, 0]], 1), atol=1e-3)
    np.testing.assert_allclose(frames.curvature, 1.0 / 50.0, atol=2e-5)
    assert (len(curve.resample_count(40)), len(curve.resample(curve.length / 25.0))) == (40, 25)

    inside = curve.nearest((120.0, 80.0), 1.0)
    assert (inside.side, inside.ambiguous) == ("positive", False)
    assert inside.distance == inside.signed_distance == pytest.approx(30.0, abs=0.01)
    assert inside.point == pytest.approx((150.0, 80.0), abs=0.3)
    outside = curve.nearest((100.0, 135.0), 1.0)
    assert (outside.side, outside.signed_distance) == ("negative", pytest.approx(-5.0, abs=0.01))
    assert curve.nearest((100.0, 80.0), 0.01).ambiguous, "the centre is as near to every point"
    for call, match in [(lambda: curve.frames(0.0), "window"),
                        (lambda: curve.resample(-1.0), "spacing"),
                        (lambda: curve.nearest((1.0, 1.0), -1.0), "tolerance")]:
        with pytest.raises(vm.ConfigError, match=match):
            call()


def test_a_curve_offset():
    ell = np.array([[0, 0], [40, 0], [40, 20], [20, 20], [20, 40], [0, 40]], np.float32)
    curve = vm.Curve(ell, closed=True)
    inner = curve.offset(2.0, join="miter", miter_limit=2.0)
    assert inner.closed and inner.is_valid() and inner.defects == []
    assert inner.points.tolist() == [[2, 2], [38, 2], [38, 18], [18, 18], [18, 38], [2, 38]]
    assert inner.source_s.tolist() == [0, 40, 60, 80, 100, 120]
    assert inner.valid.dtype == np.bool_ and inner.valid.all()
    outer = curve.offset(-2.0, join="round", max_angle=np.radians(10.0))
    assert np.count_nonzero(outer.source_s == 0.0) == 10, "a right angle in 10-degree chords"
    for bad, match in [((1.0, "bevel"), "join"), ((1.0, "miter", 0.5), "miter limit"),
                       ((NAN,), "finite")]:
        with pytest.raises(vm.ConfigError, match=match):
            curve.offset(**dict(zip(["distance", "join", "miter_limit"], bad)))

    gone = curve.offset(60.0)
    (collapse,) = gone.defects
    assert collapse.kind == "collapse" and collapse.s_end == pytest.approx(curve.length)
    assert (collapse.start, collapse.end) == (0, 0) and gone.valid_pieces() == []
    # A 4-wide slot offset outwards by 3: its bottom folds.
    slot = np.array([[0, 0], [60, 0], [60, 60], [32, 60], [32, 40], [28, 40], [28, 60], [0, 60]], np.float32)
    folded = vm.Curve(slot, closed=True).offset(-3.0)
    (fold,) = folded.defects
    assert (fold.kind, fold.s_start, fold.s_end) == ("fold", 148.0, 192.0)
    (piece,) = folded.valid_pieces()
    assert not piece.closed and piece.is_valid() and "defects=1" in repr(folded)


# ---------------------------------------------------------------------------
# Laser stripes and 1-D signals
# ---------------------------------------------------------------------------


def test_a_laser_line():
    img = stripe()  # y = 25 + 0.2 x, over columns
    line = vm.extract_laser_line(img, vm.LaserExtractConfig(axis="cols"))
    assert (line.axis, len(line.samples)) == ("cols", 120)
    points = line.points()
    assert points.dtype == np.float32
    np.testing.assert_allclose(points[:, 1], 25 + 0.2 * points[:, 0], atol=0.1)
    s = line.samples[10]
    assert (s.scan_i, s.valid) == (10, True) and s.center == pytest.approx(27, abs=0.1)
    assert s.left < s.center < s.right and s.width == pytest.approx(s.right - s.left) and s.score > 0
    # The rows of the turned image, and only some of them.
    rows = vm.LaserExtractor().extract_line(img.T.copy(), vm.LaserExtractConfig(), (20, 50))
    assert (rows.axis, len(rows.samples), rows.samples[0].scan_i) == ("rows", 30, 20)
    np.testing.assert_allclose(rows.points(), points[20:50, ::-1], atol=1e-4)
    with pytest.raises(ValueError):
        vm.extract_laser_line(img, scan_range=(10, 999))

    missing = vm.extract_laser_line(np.zeros((2, 64), np.uint8)).samples[1]
    assert not missing.valid and missing.scan_i == 1
    assert [missing.center, missing.width, missing.score, missing.left, missing.right] == [None] * 5
    assert repr(missing) == "LaserSample(scan_i=1, valid=False)"


def test_every_laser_setting_changes_the_line():
    noise = np.random.default_rng(3).normal(60, 8, (80, 120))
    faint = (0.1 * stripe() + noise).astype(np.uint8)
    # A second, brighter stripe that ends, and a gap.
    double = stripe()
    double[60:63, :70] = 255
    double[:, 90:94] = 10
    for img, settings in [(faint, dict(
        roi_half_width=4, max_jump_px=1.0, prior_weight=0.5, min_score=9.0, sigma=2.0,
        smoothing_half_window=9, min_lead=3.0, coarse="max", min_width=5.0, max_width=5.0,
    )), (double, dict(max_gap_scans=0, search_half_width=0))]:
        base = repr(vm.extract_laser_line(img, vm.LaserExtractConfig("cols")).samples)
        for name, value in settings.items():
            config = vm.LaserExtractConfig("cols", **{name: value})
            assert repr(vm.extract_laser_line(img, config).samples) != base, name


def test_a_window_without_an_end_does_not_panic():
    big = 2**64 - 1
    config = vm.LaserExtractConfig(axis="cols", roi_half_width=big, smoothing_half_window=big,
                                   search_half_width=big)
    assert len(vm.extract_laser_line(stripe(), config).points()) == 120
    with pytest.raises(vm.ConfigError, match="search_half_width"):
        vm.LaserExtractConfig(coarse="max", search_half_width=8)
    signal = np.where(np.arange(64) >= 30, 200.0, 0.0).astype(np.float32)
    config = vm.Edge1DConfig(refine="centroid", centroid_radius=big, pos_thresh=5.0)
    assert len(vm.Edge1DDetector().detect(signal, config)) == 1
    with pytest.raises(vm.ConfigError):
        vm.Edge1DConfig(smooth_radius=big)


def test_1d_edges_and_levels():
    signal = np.where((np.arange(48) >= 15) & (np.arange(48) < 33), 200.0, 20.0).astype(np.float32)
    detector = vm.Edge1DDetector()
    up, down = detector.detect(signal, vm.Edge1DConfig(refine="gaussian"))
    assert (up.polarity, down.polarity, up.idx in (14, 15)) == ("rising", "falling", True)
    assert (up.x, down.x) == pytest.approx((14.5, 32.5), abs=0.05)
    assert up.value > 0 > down.value and up.strength == pytest.approx(up.value)
    assert len(detector.response()) == len(detector.smooth(signal)) == 48
    for limits, left in [(dict(pos_thresh=1e3), "falling"), (dict(neg_thresh=1e3), "rising")]:
        assert [p.polarity for p in detector.detect(signal, vm.Edge1DConfig(**limits))] == [left]
    for bad in (dict(sigma=0.0), dict(pos_thresh=NAN), dict(neg_thresh=NAN)):
        with pytest.raises(vm.ConfigError):
            vm.Edge1DConfig(**bad)
    bad = vm.Edge1DConfig()
    bad.sigma = 1e30
    with pytest.raises(vm.ConfigError, match="edge s"):
        detector.smooth(signal, bad)

    levels = vm.LevelCrossing1D()
    assert levels.end_levels(np.append(signal, 35.0)[4:].astype(np.float32), 5) == (20.0, 20.0)
    assert levels.end_levels(signal[:24], 5) == (20.0, 200.0)
    assert levels.crossings(signal, 65.0, "rising") == pytest.approx([14.25])
    assert levels.crossings(signal, 65.0, "falling") == pytest.approx([32.75])
    edge = levels.half_contrast(signal, 14.0, vm.HalfContrastConfig(flank_near=2.0, flank_far=6.0))
    assert (edge.x, edge.before, edge.after, edge.level) == pytest.approx((14.5, 20, 200, 110))
    assert edge.iterations >= 1
    assert levels.half_contrast(signal, 14.0, vm.HalfContrastConfig(min_contrast=500.0)) is None
    with pytest.raises(ValueError, match="empty"):
        levels.end_levels(np.zeros(0, np.float32), 3)
    with pytest.raises(vm.ConfigError, match="polarity"):
        levels.crossings(signal, 65.0, "up")
