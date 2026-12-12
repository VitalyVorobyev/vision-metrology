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
