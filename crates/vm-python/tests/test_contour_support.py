"""Segment support and deviations must agree with the source polyline."""

import numpy as np
import pytest

import vision_metrology as vm


def test_short_and_out_of_tolerance_lines_are_omitted():
    cfg = vm.ContourSegmentConfig(min_segment_points=8, max_line_dev=0.1)
    pts = np.array([[0, 0], [5, 5], [10, 0]], dtype=np.float32)
    assert vm.segment_polyline(pts, config=cfg) == []

    cfg.min_segment_points = 3
    cfg.max_line_dev = 0.01
    pts[1, 1] = 0.1
    assert vm.segment_polyline(pts, config=cfg) == []


@pytest.mark.parametrize("repeat", [False, True])
def test_closed_square_counts_wrapped_support_once(repeat):
    corners = np.array([[0, 0], [12, 0], [12, 12], [0, 12]], dtype=np.float32)
    pts = np.linspace(corners, np.roll(corners, -1, axis=0), 12, endpoint=False, axis=1)
    pts = np.roll(pts.reshape(-1, 2), 5, axis=0)
    if repeat:
        pts = np.vstack([pts, pts[0]])
    cfg = vm.ContourSegmentConfig(min_segment_points=13)
    sides = vm.segment_polyline(pts, is_closed=True, config=cfg)
    assert len(sides) == 4
    assert any(s.range[0] > s.range[1] for s in sides)
    assert all(s.line.n_used == 13 for s in sides)


def broken_rim(gap=4.0):
    """The graph of a dark disc of radius 24, without the edgels within `gap / 2` of two points
    of its rim."""
    y, x = np.mgrid[0:96, 0:96].astype(np.float32)
    img = 40 + 120 * np.clip(np.hypot(x - 47.7, y - 48.2) - 23.5, 0, 1)
    gaps = [(47.7 + 24 * np.cos(a), 48.2 + 24 * np.sin(a)) for a in (0.0, 4.0)]
    edgels = [
        e
        for e in vm.detect_edges(img.round().astype(np.uint8))
        if all(np.hypot(e.x - gx, e.y - gy) >= gap / 2 for gx, gy in gaps)
    ]
    return vm.build_graph_from_edgels(96, 96, edgels)


def test_chains_close_a_broken_rim():
    graph = broken_rim()
    assert not any(graph.edge_is_loops())
    rim = max(graph.chains(), key=lambda c: len(c.points))
    assert rim.closed and len(rim.edges) == len(rim.gaps) == len(rim.reversed) > 1
    assert rim.starts[0] == 0 and rim.starts == sorted(rim.starts)
    lines = graph.polylines()
    for i, back, start in zip(rim.edges, rim.reversed, rim.starts, strict=True):
        line = lines[i][::-1] if back else lines[i]
        np.testing.assert_array_equal(rim.points[start:start + len(line) - 1], line[:-1])
    curve = rim.to_curve()
    assert curve.closed
    assert abs(curve.length / (2 * np.pi * 24) - 1) < 0.03

    # Without gaps, only what meets in a node is joined.
    assert len(graph.chains(max_gap=0.0)) > len(graph.chains())
    everything = sorted(i for c in graph.chains() for i in c.edges)
    assert everything == list(range(graph.num_edges))
    for bad in [dict(max_gap=-1.0), dict(max_gap=float("nan")), dict(min_radius=0.0)]:
        with pytest.raises(vm.ConfigError):
            graph.chains(**bad)


def test_an_edge_as_a_curve():
    y, x = np.mgrid[0:64, 0:64].astype(np.float32)
    img = (40 + 120 * np.clip(np.hypot(x - 31.3, y - 32.1) - 19.5, 0, 1)).round().astype(np.uint8)
    graph = vm.build_contour_graph(img)
    assert graph.num_edges == 1
    curve = graph.edge_curve(0)
    assert curve.closed
    assert abs(curve.length - graph.edge_lengths()[0]) < 1e-3
    with pytest.raises(IndexError):
        graph.edge_curve(1)
