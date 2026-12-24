"""
Smoke tests for the vision_metrology PyO3 extension module.

These tests require the module to be built with maturin:
    maturin develop --manifest-path crates/vm-python/Cargo.toml

Run with:
    python -m pytest crates/vm-python/tests/test_bindings.py -v
"""

import ast
import inspect
import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import vision_metrology as vm


def make_step_image(w: int = 64, h: int = 64, edge_x: int = 32) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint8)
    img[:, edge_x:] = 200
    return img


def test_hard_break_namespace():
    assert hasattr(vm, "Edge2DDetector")
    assert hasattr(vm, "detect_edges")
    assert not hasattr(vm, "detect_edges_u8"), "the _u8 suffix is gone: detect dispatches on dtype"
    assert not hasattr(vm, "PyEdgeDetector")
    assert not hasattr(vm, "PyEdgel")
    assert hasattr(vm, "ShapeModel")
    assert hasattr(vm, "ShapeMatcher")
    assert hasattr(vm, "find_shape_model")
    # The chamfer matcher is gone, not deprecated.
    assert not hasattr(vm, "RigidMatcher")
    assert not hasattr(vm, "match_rigid_model")


def test_edge_detector_object_and_function_parity():
    img = make_step_image()
    cfg = vm.Edge2DConfig()

    det = vm.Edge2DDetector(cfg)
    edgels_obj = det.detect(img)
    edgels_fn = vm.detect_edges(img, cfg)

    assert len(edgels_obj) > 0
    assert len(edgels_obj) == len(edgels_fn)

    e = edgels_obj[0]
    for attr in ("x", "y", "nx", "ny", "strength"):
        assert hasattr(e, attr)


def test_edge_detector_no_edges_on_blank():
    img = np.full((64, 64), 128, dtype=np.uint8)
    edgels = vm.detect_edges(img, vm.Edge2DConfig())
    assert len(edgels) == 0


def test_edge_detector_dtype_dispatch_agrees_on_a_synthetic_edge():
    """u8, u16 and f32 views of the same edge must agree to the bit."""
    img8 = make_step_image()
    img16 = img8.astype(np.uint16)
    img32 = img8.astype(np.float32)

    results = [vm.Edge2DDetector().detect(im) for im in (img8, img16, img32)]
    counts = [len(r) for r in results]
    assert counts[0] == counts[1] == counts[2] > 0
    assert results[0][0].x == results[1][0].x == results[2][0].x


def test_edge_detector_unsupported_dtype_names_the_supported_ones():
    bad = np.zeros((16, 16), dtype=np.int32)
    with pytest.raises(ValueError, match="uint8|uint16|float32"):
        vm.Edge2DDetector().detect(bad)


def test_line_detector_object_and_function():
    h, w = 64, 64
    img = np.zeros((h, w), dtype=np.uint8)
    img[32:, :] = 255

    cfg = vm.LsdConfig()
    det = vm.LsdDetector(cfg)
    segs_obj = det.detect(img)
    segs_fn = vm.detect_line_segments(img, cfg)

    assert isinstance(segs_obj, list)
    assert isinstance(segs_fn, list)
    assert len(segs_obj) == len(segs_fn)

    if segs_fn:
        s = segs_fn[0]
        for attr in ("x1", "y1", "x2", "y2", "width", "nfa", "angle", "length"):
            assert hasattr(s, attr)


def test_line_detector_dtype_dispatch_agrees():
    h, w = 64, 64
    img8 = np.zeros((h, w), dtype=np.uint8)
    img8[32:, :] = 255
    img16 = img8.astype(np.uint16)
    img32 = img8.astype(np.float32)

    counts = [len(vm.LsdDetector().detect(im)) for im in (img8, img16, img32)]
    assert counts[0] == counts[1] == counts[2] > 0


def test_conic_fitter_object_and_function():
    n = 40
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([32.0 + 10.0 * np.cos(t), 32.0 + 5.0 * np.sin(t)]).astype(
        np.float32
    )

    cfg = vm.FitConfig(ransac_iters=200, inlier_tol=1.5)
    obj_fit = vm.Fitter(cfg).fit_ellipse(pts)
    fn_fit = vm.fit_ellipse(pts, cfg)

    assert obj_fit is not None
    assert fn_fit is not None
    assert abs(obj_fit.cx - fn_fit.cx) < 1e-3
    assert abs(obj_fit.cy - fn_fit.cy) < 1e-3
    # Every fit reports what qualifies it.
    assert obj_fit.rms < 0.05
    assert obj_fit.max_dev < 0.1
    assert obj_fit.n_used == n


def test_conic_fitter_refuses_too_few_points():
    pts = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    cfg = vm.FitConfig(ransac_iters=10, inlier_tol=1.0)
    for fit in (vm.fit_ellipse, vm.Fitter(cfg).fit_ellipse):
        with pytest.raises(ValueError):
            fit(pts)


def test_every_fit_says_how_it_ended():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.column_stack([70 + 25 * np.cos(t), 55 + 18 * np.sin(t)]).astype(np.float32)
    assert vm.fit_ellipse(ring).status == "converged"
    short = vm.fit_ellipse(ring + np.float32(0.4) * np.sin(7 * t)[:, None].astype(np.float32),
                           vm.FitConfig(max_iters=1, tol=0.0))
    assert short.status == "not_converged" and "not_converged" in repr(short)
    line = np.column_stack([np.arange(30), np.full(30, 5)]).astype(np.float32)
    assert vm.fit_line(line).status == "converged"
    assert vm.fit_rigid(ring, ring).status == "converged"


@pytest.mark.parametrize("ransac_iters", [0, 100])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_primitive_fits_refuse_a_non_finite_point(bad, ransac_iters):
    t = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    ring = np.column_stack([8000 + 20 * np.cos(t), 6000 + 20 * np.sin(t)])
    line = np.column_stack([np.arange(30), np.full(30, 5)])
    cfg = vm.FitConfig(ransac_iters=ransac_iters)
    for fit, pts in ((vm.fit_line, line), (vm.fit_circle, ring), (vm.fit_ellipse, ring)):
        pts = pts.astype(np.float32)
        assert fit(pts, cfg).max_dev < 0.01
        pts[7, 1] = bad
        with pytest.raises(ValueError):
            fit(pts, cfg)


def test_circle_fit_reports_residuals():
    """The circle fit the library had no implementation of until now."""
    n = 60
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([70.0 + 25.0 * np.cos(t), 55.0 + 25.0 * np.sin(t)]).astype(
        np.float32
    )

    fit = vm.Fitter().fit_circle(pts)
    assert fit is not None
    assert abs(fit.cx - 70.0) < 1e-2
    assert abs(fit.cy - 55.0) < 1e-2
    assert abs(fit.r - 25.0) < 1e-2
    assert fit.rms < 1e-2
    assert fit.n_used == n


def test_robust_loss_rejects_an_outlier():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    pts = np.column_stack([50.0 + 20.0 * np.cos(t), 50.0 + 20.0 * np.sin(t)])
    pts = np.vstack([pts, [[120.0, 120.0]]]).astype(np.float32)

    plain = vm.Fitter(vm.FitConfig()).fit_circle(pts)
    robust = vm.Fitter(
        vm.FitConfig(loss="tukey", loss_scale=2.0, ransac_iters=300, inlier_tol=1.0)
    ).fit_circle(pts)
    assert plain is not None and robust is not None
    assert robust.n_used == 40, "the outlier should be dropped"
    assert robust.rms < plain.rms


def test_fit_config_validates_the_loss_name():
    import pytest

    with pytest.raises(ValueError):
        vm.Fitter(vm.FitConfig(loss="nonsense")).fit_circle(
            np.zeros((10, 2), dtype=np.float32)
        )


def _pose_pairs(angle, scale, t, n=30, seed=0):
    rng = np.random.default_rng(seed)
    src = (rng.random((n, 2)) * [100.0, 80.0]).astype(np.float32)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    dst = (scale * src.astype(np.float64) @ rot.T + t).astype(np.float32)
    return src, dst


def test_fit_rigid_recovers_a_pose_and_reports_its_covariance():
    src, dst = _pose_pairs(0.4, 1.0, [12.0, -7.0])
    dst = dst + np.random.default_rng(1).normal(0.0, 0.02, dst.shape).astype(np.float32)

    pose = vm.fit_rigid(src, dst)
    assert abs(pose.angle - 0.4) < 1e-3
    assert pose.scale == 1.0
    assert abs(pose.tx - 12.0) < 0.05 and abs(pose.ty + 7.0) < 0.05
    assert 0.0 < pose.rms < 0.06
    assert pose.n_used == 30
    assert pose.inliers.dtype == np.uint32 and list(pose.inliers) == list(range(30))

    # dst = T · src.
    m = np.array(pose.matrix())
    mapped = (m @ np.column_stack([src, np.ones(30)]).T).T[:, :2]
    assert np.abs(mapped - dst).max() < 0.1

    cov = pose.covariance
    assert cov.shape == (3, 3) and cov.dtype == np.float64
    assert np.allclose(cov, cov.T) and np.all(np.diag(cov) > 0)
    centre = src.mean(axis=0)
    at_centre = pose.point_covariance(float(centre[0]), float(centre[1]))
    assert at_centre.shape == (2, 2)
    # The support's centre is better known than the far-away origin.
    assert np.trace(at_centre) < cov[1, 1] + cov[2, 2]


def test_a_pose_fit_that_did_not_converge_has_no_covariance():
    src, dst = _pose_pairs(0.4, 1.0, [12.0, -7.0])
    dst = dst + np.random.default_rng(1).normal(0.0, 0.1, dst.shape).astype(np.float32)
    cfg = vm.FitConfig(loss="huber", loss_scale=0.05, max_iters=1)
    for fit in (vm.fit_rigid, vm.fit_similarity):
        pose = fit(src, dst, config=cfg)
        assert pose.status == "not_converged"
        assert pose.covariance is None and pose.point_covariance(0.0, 0.0) is None


def test_fit_similarity_with_weights_and_ransac():
    src, dst = _pose_pairs(-0.9, 1.5, [3.0, 40.0], n=40, seed=2)
    dst[::4] = (np.random.default_rng(3).random((10, 2)) * 150.0).astype(np.float32)

    cfg = vm.FitConfig(
        loss="tukey", loss_scale=0.5, ransac_iters=300, inlier_tol=0.3, min_inliers=15
    )
    pose = vm.fit_similarity(src, dst, config=cfg)
    assert abs(pose.scale - 1.5) < 1e-3
    assert abs(pose.angle + 0.9) < 1e-3
    assert pose.n_used == 30
    assert not set(pose.inliers) & set(range(0, 40, 4))
    assert pose.covariance.shape == (4, 4)

    # Weight zero takes a pair out without RANSAC.
    w = np.ones(40, dtype=np.float32)
    w[::4] = 0.0
    weighted = vm.fit_similarity(src, dst, weights=w)
    assert weighted.n_used == 30 and weighted.rms < 1e-3

    # Two pairs fix a similarity exactly: there is no covariance to report.
    two = vm.fit_similarity(src[1:3], dst[1:3])
    assert two.covariance is None and two.point_covariance(0.0, 0.0) is None


def test_pose_fit_errors_are_value_errors():
    import pytest

    src, dst = _pose_pairs(0.1, 1.0, [0.0, 0.0], n=8)
    with pytest.raises(ValueError, match="size mismatch"):
        vm.fit_rigid(src, dst[:7])
    with pytest.raises(ValueError, match="insufficient data"):
        vm.fit_rigid(src[:1], dst[:1])
    with pytest.raises(ValueError, match="coincident"):
        vm.fit_similarity(np.ones((8, 2), dtype=np.float32), dst)
    with pytest.raises(ValueError, match="weights"):
        vm.fit_rigid(src, dst, weights=-np.ones(8, dtype=np.float32))
    with pytest.raises(ValueError, match="no consensus"):
        vm.fit_rigid(
            src, dst[::-1].copy(), config=vm.FitConfig(ransac_iters=100, min_inliers=6)
        )


def test_segmentation_free_functions():
    img = np.full((64, 64), 30, dtype=np.uint8)
    img[10:21, 10:21] = 200
    img[40:56, 40:56] = 200

    threshold = vm.otsu_threshold(img)
    binary = vm.threshold_binary(img, threshold)
    labels, n_labels = vm.label_components(binary, connectivity=8)
    stats = vm.component_stats(labels, n_labels, min_area=10)

    assert n_labels >= 2
    assert len(stats) >= 2
    for s in stats:
        for attr in ("label", "pixel_count", "cx", "cy", "bbox_x", "bbox_y", "bbox_w", "bbox_h"):
            assert hasattr(s, attr)


def make_bracket(w: int = 200, h: int = 160, cx: float = 100.0, cy: float = 80.0,
                 angle: float = 0.0) -> np.ndarray:
    """Anti-aliased L-bracket, rendered from its signed distance function."""
    import math

    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = xs - cx, ys - cy
    cs, sn = math.cos(angle), math.sin(angle)
    mx, my = cs * dx + sn * dy, -sn * dx + cs * dy

    def sdf_box(px, py, hx, hy):
        ax, ay = np.abs(px) - hx, np.abs(py) - hy
        outside = np.sqrt(np.maximum(ax, 0) ** 2 + np.maximum(ay, 0) ** 2)
        return outside + np.minimum(np.maximum(ax, ay), 0)

    sdf = np.minimum(sdf_box(mx, my + 22, 30, 8), sdf_box(mx + 22, my, 8, 30))
    t = np.clip((1.0 - sdf) / 2.0, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    return (40 + 170 * t).astype(np.uint8)


BRACKET_ROI = (58.0, 38.0, 84.0, 84.0)


def test_shape_model_reports_its_structure():
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)
    assert model.num_levels >= 2
    assert len(model.point_counts) == model.num_levels
    assert model.point_counts[0] > 20
    infos = [model.level_info(i) for i in range(model.num_levels)]
    assert [i.points for i in infos] == model.point_counts
    assert all(isinstance(i, vm.LevelInfo) and i.radius > 0 and i.angle_step > 0 for i in infos)
    assert infos[1].radius < infos[0].radius
    assert model.level_info(model.num_levels) is None
    assert "LevelInfo(points=" in repr(infos[0])
    ox, oy = model.origin
    # The reference point is the level-0 centroid, so it sits inside the ROI.
    assert BRACKET_ROI[0] <= ox <= BRACKET_ROI[0] + BRACKET_ROI[2]
    assert BRACKET_ROI[1] <= oy <= BRACKET_ROI[1] + BRACKET_ROI[3]
    pts = model.reference_points()
    assert len(pts) == model.point_counts[0]
    assert all(len(p) == 2 for p in pts)


def test_shape_pose_constraint_of_a_model_and_a_match():
    image = make_bracket()
    model = vm.ShapeModel(image, BRACKET_ROI)
    held = model.constraint
    assert isinstance(held, vm.PoseConstraint)
    assert 20 < held.position <= model.point_counts[0]
    assert abs(held.weakest_direction) <= np.pi / 2
    assert held.angle > 4 and held.scale > 4
    assert "PoseConstraint(position=" in repr(held)
    (match,) = vm.ShapeMatcher().find(image, model)
    assert match.constraint.position == pytest.approx(held.position, rel=0.1)


def test_shape_model_of_edges_in_one_direction_is_loose():
    edge = np.full((120, 160), 60, np.uint8)
    edge[:, 80:] = 180
    held = vm.ShapeModel(edge, (30.0, 20.0, 100.0, 80.0)).constraint
    assert held.position < 0.1
    assert abs(held.weakest_direction) == pytest.approx(np.pi / 2, abs=0.02)


def test_shape_model_mask_restricts_extraction_to_the_region_drawn():
    """A rectangular ROI on an L-shaped part drags in whatever else the
    rectangle covers. The mask is how a caller says which of it is the part."""
    reference = make_bracket()
    h, w = reference.shape
    # Keep only the ROI's lower-left quadrant -- one arm of the bracket.
    mask = np.zeros((h, w), dtype=np.uint8)
    x, y, rw, rh = BRACKET_ROI
    mask[int(y + rh / 2) : int(y + rh), int(x) : int(x + rw / 2)] = 255

    full = vm.ShapeModel(reference, BRACKET_ROI, vm.ShapeModelConfig(max_points=None))
    masked = vm.ShapeModel(
        reference, BRACKET_ROI, vm.ShapeModelConfig(max_points=None), mask
    )

    assert masked.point_counts[0] < full.point_counts[0]
    for px, py in masked.reference_points():
        assert mask[int(round(py)), int(round(px))] != 0


def test_shape_model_mask_must_match_the_image_size():
    reference = make_bracket()
    bad = np.ones((reference.shape[0] // 2, reference.shape[1]), dtype=np.uint8)
    with pytest.raises(ValueError):
        vm.ShapeModel(reference, BRACKET_ROI, None, bad)


def test_reference_angle_rotates_the_model_frame_only():
    """`reference_angle` says which direction in the reference image is the
    part's natural 0 degrees. It re-expresses the model's frame; it does not
    change which edge points were extracted."""
    import math

    theta = 0.6
    reference = make_bracket()
    plain = vm.ShapeModel(reference, BRACKET_ROI)
    turned = vm.ShapeModel(
        reference, BRACKET_ROI, vm.ShapeModelConfig(reference_angle=theta)
    )

    assert plain.reference_angle == 0.0
    assert turned.reference_angle == pytest.approx(theta)
    assert plain.point_counts == turned.point_counts

    # Identical in the reference-image frame...
    for a, b in zip(plain.reference_geometry(0), turned.reference_geometry(0)):
        assert a == pytest.approx(b, abs=1e-3)

    # ...and rotated by -theta about the origin in the model frame.
    ox, oy = plain.origin
    cs, sn = math.cos(-theta), math.sin(-theta)
    for a, b in zip(plain.model_geometry(0), turned.model_geometry(0)):
        dx, dy = a[0] - ox, a[1] - oy
        assert b[0] == pytest.approx(ox + cs * dx - sn * dy, abs=1e-3)
        assert b[1] == pytest.approx(oy + sn * dx + cs * dy, abs=1e-3)


def test_reference_frame_map_rectifies_the_model_s_own_image():
    """The untouched half of a side-by-side: the model's own reference image
    through the same CropSpec a found match is rectified with."""
    reference = make_bracket()
    model = vm.ShapeModel(reference, BRACKET_ROI)
    spec = vm.CropSpec(BRACKET_ROI, 1.0)
    crop, valid = model.reference_frame_map(spec).apply_with_mask(
        reference, border_mode="constant", border_constant=0.0
    )
    assert crop.shape == (spec.output_size[1], spec.output_size[0])
    assert valid.mean() > 0.9
    # An identity-oriented model samples the ROI straight through.
    assert crop[10, 10] == pytest.approx(float(reference[int(BRACKET_ROI[1]) + 10, int(BRACKET_ROI[0]) + 10]), abs=1.5)


@pytest.mark.parametrize(
    "ranges",
    [{"angle_range": (-0.2, -0.1)}, {"scale_range": (0.8, 0.9)}],
)
def test_disjoint_grid_cannot_match_reference(ranges):
    image = make_bracket()
    config = vm.ShapeModelConfig(angle_min=0.0, angle_max=0.1)
    model = vm.ShapeModel(image, BRACKET_ROI, config)
    assert vm.ShapeMatcher(vm.ShapeSearchConfig()).find(image, model)
    assert vm.ShapeMatcher(vm.ShapeSearchConfig(**ranges)).find(image, model) == []


@pytest.mark.parametrize("degrees", [-4.0, -2.0, 0.0, 2.0, 4.0])
def test_fixed_angle_grid_seeds_local_pose_refinement(degrees):
    """The search grid controls proposals. It cannot certify fixture tolerances."""
    config = vm.ShapeModelConfig(angle_min=0.0, angle_max=0.0)
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI, config)
    scene = make_bracket(cx=115.0, cy=70.0, angle=np.deg2rad(degrees))

    for mode in ("none", "single_fit", "least_squares"):
        matcher = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.6, refinement=mode))
        (match,) = matcher.find(scene, model)
        assert not matcher.truncated
        assert match.score > 0.9
        if mode == "none":
            assert match.angle == pytest.approx(0.0)
            assert match.scale == pytest.approx(1.0)
        elif mode == "least_squares":
            assert np.rad2deg(match.angle) == pytest.approx(degrees, abs=0.1)
            assert match.scale == pytest.approx(1.0, abs=0.005)
            center = np.array(match.matrix(model.origin)) @ [100.0, 80.0, 1.0]
            np.testing.assert_allclose(center[:2], [115.0, 70.0], atol=0.1)


def test_shape_matcher_recovers_a_rotated_instance():
    import math

    reference = make_bracket()
    model = vm.ShapeModel(reference, BRACKET_ROI, vm.ShapeModelConfig(max_points=400))

    truth = math.radians(35.0)
    scene = make_bracket(cx=115.0, cy=70.0, angle=truth)
    matcher = vm.ShapeMatcher(
        vm.ShapeSearchConfig(min_score=0.6, refinement="least_squares")
    )
    matches = matcher.find(scene, model)

    assert len(matches) == 1
    m = matches[0]
    assert m.score > 0.9
    assert abs(math.degrees(m.angle) - 35.0) < 1.5
    assert abs(m.scale - 1.0) < 0.02
    assert m.support > 0
    assert isinstance(matcher.truncated, bool)

    # `matrix` bakes in the model origin, so a reference point maps straight in.
    mat = np.array(m.matrix(model.origin))
    mapped = mat @ np.array([100.0, 80.0, 1.0])
    assert abs(mapped[0] - 115.0) < 2.0
    assert abs(mapped[1] - 70.0) < 2.0


def test_shape_match_rectifies_to_a_canonical_crop():
    """teach -> find -> model_frame_map -> apply_with_mask round-trip."""
    import math

    reference = make_bracket()
    model = vm.ShapeModel(reference, BRACKET_ROI, vm.ShapeModelConfig(max_points=400))

    scene = make_bracket(cx=115.0, cy=70.0, angle=math.radians(10.0))
    matcher = vm.ShapeMatcher(
        vm.ShapeSearchConfig(min_score=0.6, refinement="least_squares")
    )
    matches = matcher.find(scene, model)
    assert len(matches) == 1
    m = matches[0]

    spec = vm.CropSpec(BRACKET_ROI, 1.0)
    assert spec.normalize_scale is True
    assert spec.output_size == (int(BRACKET_ROI[2]), int(BRACKET_ROI[3]))

    crop_map = m.model_frame_map(spec)
    assert (crop_map.width, crop_map.height) == spec.output_size

    rectified, mask = crop_map.apply_with_mask(scene, border_mode="constant")
    assert rectified.dtype == np.uint8
    assert mask.dtype == np.uint8
    assert rectified.shape == (spec.output_size[1], spec.output_size[0])
    assert mask.shape == rectified.shape

    # Most of the crop should land inside the scene.
    valid = mask == 255
    assert valid.mean() > 0.8

    # normalize_scale=True renders at model scale, so the rectified crop
    # should closely match a direct crop of the untouched reference image
    # (identity pose, no search) even though the found scene instance is
    # rotated.
    x0, y0, w0, h0 = (int(v) for v in BRACKET_ROI)
    reference_crop = reference[y0 : y0 + h0, x0 : x0 + w0]
    diff = np.abs(rectified.astype(np.float32) - reference_crop.astype(np.float32))
    assert diff[valid].mean() < 5.0


def test_model_frame_pose_normalize_scale_flag():
    reference = make_bracket()
    model = vm.ShapeModel(reference, BRACKET_ROI, vm.ShapeModelConfig(max_points=400))
    scene = make_bracket(cx=112.0, cy=76.0)
    matcher = vm.ShapeMatcher(
        vm.ShapeSearchConfig(min_score=0.6, refinement="least_squares")
    )
    m = matcher.find(scene, model)[0]

    spec_norm = vm.CropSpec(BRACKET_ROI, 1.0)
    spec_found = vm.CropSpec(BRACKET_ROI, 1.0, normalize_scale=False)

    pose_norm = np.array(m.model_frame_pose(spec_norm))
    pose_found = np.array(m.model_frame_pose(spec_found))

    # normalize_scale=True forces the linear block's scale to 1 regardless of
    # the found scale; normalize_scale=False keeps the found scale, so its
    # determinant equals `m.scale ** 2`.
    det_norm = np.linalg.det(pose_norm[:, :2])
    det_found = np.linalg.det(pose_found[:, :2])
    assert abs(det_norm - 1.0) < 1e-5
    assert abs(det_found - m.scale**2) < 1e-3

    # normalize_scale=False must reproduce this match's full pose exactly —
    # same matrix `matrix(model.origin)` reconstructs.
    full_pose = np.array(m.matrix(model.origin))
    assert np.allclose(pose_found, full_pose, atol=1e-4)


def test_shape_matcher_dtype_dispatch_agrees_with_u8():
    """ShapeModel.build and ShapeMatcher.find both dispatch on dtype."""
    reference = make_bracket()
    scene = make_bracket(cx=115.0, cy=70.0)

    model8 = vm.ShapeModel(reference, BRACKET_ROI)
    model16 = vm.ShapeModel(reference.astype(np.uint16), BRACKET_ROI)
    model32 = vm.ShapeModel(reference.astype(np.float32), BRACKET_ROI)
    assert model8.point_counts == model16.point_counts == model32.point_counts

    matcher = vm.ShapeMatcher()
    m8 = matcher.find(scene, model8)
    m16 = matcher.find(scene.astype(np.uint16), model16)
    m32 = matcher.find(scene.astype(np.float32), model32)
    assert len(m8) == len(m16) == len(m32) == 1
    assert abs(m8[0].x - m16[0].x) < 1e-3
    assert abs(m8[0].x - m32[0].x) < 1e-3


def test_shape_matcher_finds_the_same_on_any_number_of_threads():
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)
    scene = make_bracket(cx=115.0, cy=70.0, angle=0.6)
    config = vm.ShapeSearchConfig(max_matches=None, min_score=0.3)

    def found(matcher):
        matches = matcher.find(scene, model)
        return [(m.x, m.y, m.angle, m.scale, m.score) for m in matches], matcher.truncated

    expected = found(vm.ShapeMatcher(config))
    assert expected[0]
    for threads in [1, 2, 3, 8]:
        assert found(vm.ShapeMatcher(config, threads=threads)) == expected

    for threads in [0, 257]:
        with pytest.raises(vm.ConfigError, match="threads"):
            vm.ShapeMatcher(threads=threads)


def ends_in_a_fork(call, seconds):
    """Whether `call` returns in a forked child, which is stopped after `seconds`."""
    child = os.fork()
    if child == 0:
        status = 1
        try:
            call()
            status = 0
        finally:
            os._exit(status)
    deadline = time.monotonic() + seconds
    while True:
        done, status = os.waitpid(child, os.WNOHANG)
        if done:
            return status == 0
        if time.monotonic() > deadline:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            return False
        time.sleep(0.0005)


def needs_fork(test):
    test = pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")(test)
    return pytest.mark.skipif(not hasattr(os, "fork"), reason="this system does not fork")(test)


@needs_fork
def test_a_matcher_with_threads_searches_after_a_fork():
    """A fork copies no threads, and a search in the child must not wait for them."""
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)
    scene = make_bracket(cx=115.0, cy=70.0)
    matcher = vm.ShapeMatcher(threads=2)
    expected = matcher.find(scene, model)[0].x

    def search():
        assert matcher.find(scene, model)[0].x == expected

    assert ends_in_a_fork(search, 30.0)


@needs_fork
def test_a_matcher_with_threads_can_be_dropped_in_a_fork():
    """The fork may catch a thread on its way to sleep, about once in 250 times."""
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)
    scene = make_bracket(cx=115.0, cy=70.0)
    for _ in range(400):
        matchers = [vm.ShapeMatcher(threads=8)]
        matchers[0].find(scene, model)
        assert ends_in_a_fork(matchers.clear, 10.0)


def test_shape_model_unsupported_dtype_names_the_supported_ones():
    bad = np.zeros((16, 16), dtype=np.int32)
    with pytest.raises(ValueError, match="uint8|uint16|float32"):
        vm.ShapeModel(bad, BRACKET_ROI)


def test_find_shape_model_free_function_matches_the_object_api():
    import math

    reference = make_bracket()
    scene = make_bracket(cx=115.0, cy=70.0, angle=math.radians(35.0))
    search = vm.ShapeSearchConfig(min_score=0.6)

    out = vm.find_shape_model(reference, BRACKET_ROI, scene, None, search)
    assert len(out) == 1

    model = vm.ShapeModel(reference, BRACKET_ROI)
    obj = vm.ShapeMatcher(search).find(scene, model)
    assert len(obj) == 1
    assert abs(out[0].x - obj[0].x) < 1e-3
    assert abs(out[0].angle - obj[0].angle) < 1e-4


def test_polarity_match_rejects_inverted_contrast():
    reference = make_bracket()
    inverted = 250 - make_bracket()

    strict = vm.ShapeModel(reference, BRACKET_ROI)
    lenient = vm.ShapeModel(
        reference, BRACKET_ROI, vm.ShapeModelConfig(polarity="ignore_global")
    )
    matcher = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.6))

    assert matcher.find(inverted, strict) == []
    found = matcher.find(inverted, lenient)
    assert len(found) == 1 and found[0].score > 0.85


def test_config_validation_errors():
    img = make_step_image()

    with pytest.raises(ValueError):
        vm.detect_edges(img, vm.Edge2DConfig(smooth_kind="bad"))

    # A zero-extent ROI is invalid config, not an empty result.
    with pytest.raises(ValueError):
        vm.ShapeModel(img, (0.0, 0.0, 0.0, 10.0))

    # ...and so is an ROI outside the image.
    with pytest.raises(ValueError):
        vm.ShapeModel(img, (1000.0, 1000.0, 20.0, 20.0))

    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)
    with pytest.raises(ValueError):
        vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=1.5)).find(img, model)
    with pytest.raises(ValueError):
        vm.ShapeMatcher(vm.ShapeSearchConfig(refinement="magic")).find(img, model)
    with pytest.raises(ValueError):
        vm.ShapeModel(
            make_bracket(), BRACKET_ROI, vm.ShapeModelConfig(polarity="sideways")
        )
    nan, inf = float("nan"), float("inf")
    for bad in (
        dict(origin=(nan, 40.0)),
        dict(reference_angle=inf),
        dict(angle_max=nan),
        dict(scale_max=nan),
        dict(min_contrast=vm.Contrast.raw(nan)),
    ):
        with pytest.raises(ValueError):
            vm.ShapeModel(make_bracket(), BRACKET_ROI, vm.ShapeModelConfig(**bad))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_contrast_is_a_tagged_type_not_a_bare_float():
    raw = vm.Contrast.raw(12.0)
    frac = vm.Contrast.fraction_of_range(0.1)
    assert "raw" in repr(raw)
    assert "fraction_of_range" in repr(frac)
    # Both variants plug into a config without error.
    vm.ShapeModelConfig(min_contrast=raw)
    vm.ShapeSearchConfig(min_contrast=frac)


def test_shape_search_config_has_nested_tuning():
    tuning = vm.ShapeSearchTuning(greediness=0.3, max_candidates=64, last_level=1)
    cfg = vm.ShapeSearchConfig(min_score=0.6, tuning=tuning)
    assert abs(cfg.tuning.greediness - 0.3) < 1e-6
    assert cfg.tuning.max_candidates == 64
    assert cfg.tuning.last_level == 1
    # The default is independent and unaffected.
    assert vm.ShapeSearchConfig().tuning.greediness != 0.3


def test_shape_proposals_keep_the_final_score_gate():
    reference = make_bracket()
    model = vm.ShapeModel(reference, BRACKET_ROI)
    scene = make_bracket(cx=115.0, cy=70.0, angle=0.61)
    assert vm.ShapeSearchTuning().proposal_min_score is None

    def search(proposal, final):
        cfg = vm.ShapeSearchConfig(
            min_score=final, refinement="least_squares",
            tuning=vm.ShapeSearchTuning(proposal_min_score=proposal),
        )
        return vm.ShapeMatcher(cfg).find(scene, model)

    candidate, = search(None, 0.6)
    assert search(0.6, candidate.score)[0].score == candidate.score
    assert candidate.score < 1.0 and not search(0.6, 1.0)
    with pytest.raises(ValueError):
        search(0.8, 0.6)


def test_shape_model_config_carries_an_edge_config():
    cfg = vm.ShapeModelConfig(edge=vm.Edge2DConfig(smooth_kind="none"))
    assert cfg.edge.smooth_kind == "none"
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI, cfg)
    assert model.num_levels >= 1


def test_shape_search_config_roi_restricts_matches():
    import math

    # Two brackets, far enough apart that a wide search finds both.
    w, h = 320, 240
    left = make_bracket(w, h, cx=90.0, cy=90.0)
    right_only = make_bracket(w, h, cx=230.0, cy=150.0)
    scene = np.maximum(left, right_only)

    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)
    wide = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.6, max_matches=5))
    both = wide.find(scene, model)
    assert len(both) == 2

    # Restrict the ROI to a box around the left instance only.
    narrow = vm.ShapeMatcher(
        vm.ShapeSearchConfig(min_score=0.6, max_matches=5, roi=(40.0, 40.0, 100.0, 100.0))
    )
    left_only = narrow.find(scene, model)
    assert len(left_only) == 1
    assert abs(left_only[0].x - 90.0) < 15.0
    assert abs(left_only[0].y - 90.0) < 15.0

    # A rotation range that excludes the model's own (unrotated) angle finds nothing.
    off_angle = vm.ShapeMatcher(
        vm.ShapeSearchConfig(
            min_score=0.6, angle_range=(math.radians(90.0), math.radians(150.0))
        )
    )
    assert off_angle.find(scene, model) == []


def make_disc(w: int, h: int, cx: float, cy: float, r: float) -> np.ndarray:
    """Anti-aliased disc: the true edge sits at exactly `r`, every direction."""
    ys, xs = np.mgrid[0:h, 0:w]
    d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    cover = np.clip(r + 0.5 - d, 0.0, 1.0)
    return (20 + 180 * cover).astype(np.uint8)


def test_caliper_rect_finds_a_step_edge():
    img = np.zeros((64, 64), dtype=np.uint8)
    img[:, 30:] = 200
    cal = vm.Caliper.rect((32.0, 32.0), 0.0, 20.0, 10.0)
    edges = cal.measure(img)
    assert len(edges) == 1
    assert abs(edges[0].x - 29.5) < 0.05
    assert edges[0].polarity == "rising"


def test_caliper_measure_raises_reject_reason_on_a_flat_field():
    flat = np.full((64, 64), 128, dtype=np.uint8)
    cal = vm.Caliper.rect((32.0, 32.0), 0.0, 20.0, 4.0)
    with pytest.raises(vm.MeasureRejected) as exc_info:
        cal.measure(flat)
    assert exc_info.value.args[0] == "no_edge"


def test_caliper_radial_and_measure_pairs():
    disc = make_disc(160, 160, 80.0, 80.0, 40.0)
    cal = vm.Caliper.radial((80.0, 80.0), 40.0, 0.0, 8.0, 3.0)
    edges = cal.measure(disc)
    assert len(edges) == 1
    assert abs(edges[0].x - 120.0) < 0.1  # centre.x + radius

    bar = np.zeros((96, 128), dtype=np.uint8)
    bar[:, 40:70] = 200
    pairs = vm.Caliper.rect((64.0, 48.0), 0.0, 50.0, 10.0).measure_pairs(bar)
    assert len(pairs) == 1
    assert abs(pairs[0].width - 30.0) < 0.05


def test_caliper_derivative_and_refinement_options_find_the_same_step():
    """Every operator and refinement must put an ideal step between the two pixels."""
    img = np.zeros((64, 64), dtype=np.uint8)
    img[:, 30:] = 200
    for derivative in ("derivative_of_gaussian", "smooth_then_central", "continuous"):
        for refine in ("parabolic", "gaussian"):
            cfg = vm.MeasureConfig(
                derivative=derivative,
                kernel_radius_px=3.0,
                locate=vm.Locate.gradient_peak(refine=refine),
            )
            edges = vm.Caliper.rect((32.0, 32.0), 0.0, 20.0, 4.0, config=cfg).measure(img)
            assert len(edges) == 1, (derivative, refine)
            assert abs(edges[0].x - 29.5) < 0.05, (derivative, refine, edges[0].x)
    with pytest.raises(ValueError):
        vm.Locate.gradient_peak(refine="cubic")
    with pytest.raises(ValueError):
        vm.MeasureConfig(derivative="sobel")


def test_profile_sampler_samples_a_ramp_and_honours_the_mask():
    """A ramp's derivative is its slope along each normal; masked or off-image support
    is invalid and reads NaN."""
    ys, xs = np.mgrid[0:40, 0:40].astype(np.float32)
    ramp = (3.0 * xs - 2.0 * ys + 100.0).astype(np.float32)
    points = np.array([[20.0, 20.0], [10.0, 25.0], [1.0, 20.0]], dtype=np.float32)
    normals = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    offsets = np.array([-1.0, 0.0, 1.5], dtype=np.float32)
    sampler = vm.ProfileSampler(sigma=1.0)
    value, derivative, valid = sampler.sample(ramp, points, normals, offsets)
    assert value.shape == derivative.shape == valid.shape == (3, 3)
    assert valid[:2].all() and not valid[2].any(), valid
    np.testing.assert_allclose(derivative[0], 3.0, atol=1e-4)
    np.testing.assert_allclose(derivative[1], -2.0, atol=1e-4)
    np.testing.assert_allclose(value[0], 3.0 * (20.0 + offsets) - 40.0 + 100.0, atol=1e-3)
    assert np.isnan(value[2]).all() and np.isnan(derivative[2]).all()

    mask = np.full((40, 40), 255, dtype=np.uint8)
    mask[20, 22] = 0
    _, _, valid = sampler.sample(ramp, points[:1], normals[:1], offsets, mask=mask)
    assert not valid.any(), "every sample of station 0 reaches the masked pixel"

    # Every image dtype gives the same samples.
    for img in (ramp.astype(np.uint16), ramp.astype(np.uint8)):
        _, d, _ = sampler.sample(img, points[:2], normals[:2], offsets)
        np.testing.assert_allclose(d, derivative[:2], atol=1e-4)

    with pytest.raises(ValueError):
        vm.ProfileSampler(sigma=0.0)
    with pytest.raises(ValueError):
        sampler.sample(ramp, points, normals[:2], offsets)
    with pytest.raises(ValueError):
        sampler.sample(ramp, points[:1], np.zeros((1, 2), dtype=np.float32), offsets)


def test_caliper_dtype_dispatch_agrees_on_a_synthetic_edge():
    """u8, u16 and f32 views of the same edge must agree to the bit."""
    img8 = np.zeros((64, 64), dtype=np.uint8)
    img8[:, 30:] = 200
    img16 = img8.astype(np.uint16)
    img32 = img8.astype(np.float32)

    xs = [
        vm.Caliper.rect((32.0, 32.0), 0.0, 20.0, 6.0).measure(im)[0].x
        for im in (img8, img16, img32)
    ]
    assert xs[0] == xs[1] == xs[2]


def test_caliper_unsupported_dtype_names_the_supported_ones():
    bad = np.zeros((16, 16), dtype=np.int32)
    with pytest.raises(ValueError, match="uint8|uint16|float32"):
        vm.Caliper.rect((8.0, 8.0), 0.0, 4.0, 2.0).measure(bad)


def strip_config(spacing: float) -> "vm.MeasureConfig":
    """Textbook settings: sigma of one sample, a radius-3 Gaussian, central
    differences, strict bounds, a response floor of 0.01 on a [0, 1] image."""
    return vm.MeasureConfig(
        sigma=spacing,
        threshold=0.01,
        derivative="smooth_then_central",
        kernel_radius_px=3.0 * spacing,
        off_image="reject",
    )


def make_bar_f32() -> np.ndarray:
    """A bright bar on columns 16..48 of a 9 x 64 image in [0, 1]."""
    img = np.zeros((9, 64), dtype=np.float32)
    img[:, 16:48] = 1.0
    return img


def test_caliper_strip_reports_distances_from_the_start():
    img = make_bar_f32()
    for start, end, n in [((0, 4), (63, 4), 64), ((63, 4), (0, 4), 64), ((0, 4), (63, 4), 127)]:
        cal = vm.Caliper.strip(start, end, samples=n, across=1, config=strip_config(63 / (n - 1)))
        edges = cal.measure(img)
        assert [e.polarity for e in edges] == ["rising", "falling"], (start, n)
        assert abs(edges[0].t - 15.5) < 1e-4, (start, n, edges)
        assert abs(edges[1].t - 47.5) < 1e-4, (start, n, edges)
        assert len(cal.profile()) == n


def test_caliper_strip_profile_is_bilinear_and_averaged_across():
    ys, xs = np.mgrid[0:30, 0:30]
    plane = (2 * xs + 3 * ys).astype(np.float32)
    cal = vm.Caliper.strip(
        (5, 5), (20, 20), half_width=1.0, samples=16, across=3, config=strip_config(1.0)
    )
    try:
        cal.measure(plane)
    except vm.MeasureRejected:
        pass
    assert np.allclose(cal.profile(), np.linspace(25, 100, 16), atol=1e-4)


def test_caliper_strip_off_image_reject_and_fill():
    short = np.zeros((3, 64), dtype=np.float32)
    short[:, 16:48] = 1.0
    reject = vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=strip_config(1.0))
    with pytest.raises(vm.MeasureRejected) as exc_info:
        reject.measure(short)
    assert exc_info.value.args[0] == "off_image"

    fill = strip_config(1.0)
    fill.off_image = "fill"
    edges = vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=fill).measure(short)
    assert len(edges) == 2

    with pytest.raises(ValueError):
        vm.MeasureConfig(off_image="clip")
    with pytest.raises(ValueError):
        vm.Caliper.strip((0, 4), (63, 4), samples=0)


def test_caliper_move_to_keeps_the_config():
    img = make_bar_f32()
    cal = vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=strip_config(1.0))
    cal.move_to_strip((63, 4), (0, 4), samples=64, across=1)
    edges = cal.measure(img)
    assert [round(e.t, 4) for e in edges] == [15.5, 47.5]
    assert [e.polarity for e in edges] == ["rising", "falling"]

    step = make_step_image(64, 64, 30)
    rect = vm.Caliper.rect((10.0, 10.0), 0.0, 5.0, 2.0)
    rect.move_to_rect((32.0, 32.0), 0.0, 20.0, 4.0)
    assert abs(rect.measure(step)[0].x - 29.5) < 0.05

    disc = make_disc(160, 160, 80.0, 80.0, 40.0)
    radial = vm.Caliper.radial((80.0, 80.0), 40.0, 0.0, 8.0, 3.0)
    radial.move_to_radial((80.0, 80.0), 40.0, np.pi, 8.0, 3.0)
    assert abs(radial.measure(disc)[0].x - 40.0) < 0.1  # centre.x - radius

    arc = vm.Caliper.arc((80.0, 80.0), 40.0, 0.0, 1.0, 2.0)
    arc.move_to_arc((80.0, 80.0), 20.0, 0.0, 1.0, 2.0)
    with pytest.raises(vm.MeasureRejected):
        arc.measure(disc)  # entirely inside the disc: nothing to cross

    # A bar across the arc has the same width scanned either way: `t` is the arc length
    # travelled from the start.
    bar = np.zeros((160, 160), dtype=np.uint8)
    bar[80:100, :] = 200
    ahead = vm.Caliper.arc((80.0, 80.0), 40.0, -0.5, 1.3, 1.0).measure_pairs(bar)
    back = vm.Caliper.arc((80.0, 80.0), 40.0, 0.8, -1.3, 1.0).measure_pairs(bar)
    assert len(ahead) == len(back) == 1
    assert ahead[0].width > 19.0 and abs(ahead[0].width - back[0].width) < 0.01
    assert 0.0 < back[0].first.t < back[0].second.t < 1.3 * 40.0


def test_caliper_in_order_selection_reads_a_bar_and_names_a_missing_edge():
    bar = np.zeros((96, 96), dtype=np.uint8)
    bar[:, 30:60] = 200

    def measure(sequence, polarity="any"):
        cfg = vm.MeasureConfig(select="in_order", sequence=sequence, polarity=polarity)
        return vm.Caliper.rect((48.0, 48.0), 0.0, 40.0, 8.0, config=cfg).measure(bar)

    edges = measure(["rising", "falling"])
    assert [e.polarity for e in edges] == ["rising", "falling"]
    assert abs(edges[0].x - 29.5) < 0.1 and abs(edges[1].x - 59.5) < 0.1
    assert [e.polarity for e in measure(["either"])] in (["rising"], ["falling"])

    with pytest.raises(vm.MeasureRejected) as exc_info:
        measure(["falling", "rising"])
    assert exc_info.value.args[0] == "incomplete_sequence"
    with pytest.raises(vm.MeasureRejected) as exc_info:
        measure(["rising"], polarity="falling")
    assert exc_info.value.args[0] == "wrong_polarity"

    cfg = vm.MeasureConfig(select="in_order", sequence=["rising", "either"])
    assert cfg.sequence == ["rising", "either"]
    assert "sequence" in repr(cfg)
    for bad in ([], ["up"], ["rising", "falling", "rising"]):
        with pytest.raises(ValueError):
            vm.MeasureConfig(select="in_order", sequence=bad)
    with pytest.raises(ValueError):
        vm.MeasureConfig(select="strongest", sequence=["rising"])
    # An attribute edit is checked when the config is used.
    cfg.sequence = []
    with pytest.raises(ValueError):
        vm.Caliper.rect((48.0, 48.0), 0.0, 40.0, 8.0, config=cfg)


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ("polarity", ["any", "rising", "falling"], ["either", "bright_to_dark", "Rising"]),
        ("select", ["all", "first", "last", "strongest", "in_order"], ["best", ""]),
        ("border_mode", ["clamp", "reflect101", "constant"], ["wrap"]),
        ("derivative", ["derivative_of_gaussian", "smooth_then_central"], ["dog", "sobel"]),
        ("off_image", ["fill", "reject"], ["clip"]),
    ],
)
def test_measure_config_string_fields_validate_on_assignment(field, valid, invalid):
    cfg = vm.MeasureConfig()
    for name in valid:
        setattr(cfg, field, name)
        assert getattr(cfg, field) == name
    kept = getattr(cfg, field)
    for name in invalid:
        with pytest.raises(ValueError, match=field) as exc_info:
            setattr(cfg, field, name)
        # The message lists what is allowed, and the field keeps its value.
        assert all(f'"{v}"' in str(exc_info.value) for v in valid)
        assert getattr(cfg, field) == kept


def test_measure_config_sequence_validates_its_names_on_assignment():
    cfg = vm.MeasureConfig(select="in_order", sequence=["rising"])
    cfg.sequence = ["falling", "either"]
    assert cfg.sequence == ["falling", "either"]
    for bad in (["up"], ["rising", "falling", "rising"]):
        with pytest.raises(ValueError, match="sequence"):
            cfg.sequence = bad
    assert cfg.sequence == ["falling", "either"]
    # A valid assignment is what the caliper then uses.
    cfg.polarity = "rising"
    cfg.sequence = ["rising"]
    bar = np.zeros((96, 96), dtype=np.uint8)
    bar[:, 30:60] = 200
    edges = vm.Caliper.rect((48.0, 48.0), 0.0, 40.0, 8.0, config=cfg).measure(bar)
    assert [e.polarity for e in edges] == ["rising"]
    assert abs(edges[0].x - 29.5) < 0.1


def test_caliper_midpoint_crossing_reads_one_edge_and_names_each_gate():
    """CaliperBench's midpoint method: the mean of the end levels, crossed nearest
    the middle; contrast is checked before polarity, polarity before the crossing."""
    step = np.zeros((9, 64), dtype=np.float32)
    step[:, 16:] = 1.0
    cfg = strip_config(1.0)
    cfg.locate = vm.Locate.midpoint_crossing(endpoint_samples=3, min_contrast=0.05)
    cal = vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=cfg)
    edges = cal.measure(step)
    assert len(edges) == 1 and edges[0].polarity == "rising"
    assert abs(edges[0].t - 15.5) < 1e-5
    assert abs(edges[0].amplitude - 1.0) < 1e-6
    (level,) = cal.levels()
    assert isinstance(level, vm.LevelEdge)
    assert abs(level.level - 0.5) < 1e-6 and level.iterations == 1
    assert level.x == edges[0].t

    def reason(img, polarity="any", min_contrast=0.05):
        cfg = strip_config(1.0)
        cfg.polarity = polarity
        cfg.locate = vm.Locate.midpoint_crossing(min_contrast=min_contrast)
        with pytest.raises(vm.MeasureRejected) as exc_info:
            vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=cfg).measure(img)
        return exc_info.value.args[0]

    assert reason(make_bar_f32()) == "low_contrast"  # the bar returns to its start level
    assert reason(step, polarity="falling") == "wrong_polarity"
    assert reason(step, polarity="falling", min_contrast=2.0) == "low_contrast"
    assert reason(np.full((9, 64), 0.5, np.float32), min_contrast=0.0) == "no_crossing"
    with pytest.raises(ValueError):
        vm.Locate.midpoint_crossing(endpoint_samples=0)


def test_caliper_that_can_measure_no_image_cannot_be_made():
    for bad in (dict(threshold=float("nan")), dict(sigma=float("inf"))):
        with pytest.raises(ValueError):
            vm.Caliper.strip((0, 4), (63, 4), across=1, config=vm.MeasureConfig(**bad))
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            vm.Caliper.rect((32, 4), 0.0, 20, bad)
        with pytest.raises(ValueError):
            vm.Caliper.arc((32, 4), 20, 0.0, 1.0, bad)
        with pytest.raises(ValueError):
            vm.Caliper.radial((32, 4), 20, 0.0, 5.0, bad)


def test_a_move_that_is_refused_leaves_the_caliper_where_it_was():
    bar = make_bar_f32()
    caliper = vm.Caliper.strip((0, 4), (63, 4), across=1, config=strip_config(1.0))
    before = [(e.t, e.polarity) for e in caliper.measure(bar)]
    for move in (lambda: caliper.move_to_strip((0, float("nan")), (63, 4)),
                 lambda: caliper.move_to_rect((32, 4), 0.0, 1e30, 1.0),
                 lambda: caliper.move_to_radial((32, 4), 20, 0.0, 5.0, -1.0),
                 lambda: caliper.move_to_arc((32, 4), 20, float("inf"), 1.0, 1.0)):
        with pytest.raises(ValueError):
            move()
        assert [(e.t, e.polarity) for e in caliper.measure(bar)] == before


def test_pairs_say_why_there_is_no_edge_and_are_empty_when_nothing_pairs():
    caliper = vm.Caliper.strip((0, 4), (63, 4), across=1, config=strip_config(1.0))
    with pytest.raises(vm.MeasureRejected, match="no_edge"):
        caliper.measure_pairs(np.zeros((9, 64), dtype=np.float32))
    step = np.zeros((9, 64), dtype=np.float32)
    step[:, 30:] = 1.0
    assert len(caliper.measure(step)) == 1 and caliper.measure_pairs(step) == []


def test_a_config_no_search_can_use_is_an_error():
    image = make_bracket()
    model = vm.ShapeModel(image, BRACKET_ROI)
    for bad in (dict(min_score=float("nan")), dict(min_score=1.5), dict(angle_range=(1.0, -1.0)),
                dict(max_overlap=float("nan"))):
        with pytest.raises(ValueError):
            vm.ShapeMatcher(vm.ShapeSearchConfig(**bad)).find(image, model)
    assert vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=0.6)).find(np.zeros_like(image), model) == []
    # No floor keeps poses that the default of 0.5 drops.
    assert vm.ShapeSearchConfig().min_score == 0.5
    every = vm.ShapeSearchConfig(min_score=None, max_matches=None)
    assert every.min_score is None
    assert min(m.score for m in vm.ShapeMatcher(every).find(image, model)) < 0.5
    with pytest.raises(ValueError):
        vm.ShapeModel(image, BRACKET_ROI, vm.ShapeModelConfig(max_levels=0))
    assert vm.ShapeModel(image, BRACKET_ROI, vm.ShapeModelConfig(max_levels=1)).num_levels == 1

    with pytest.raises(ValueError):
        vm.LsdDetector(vm.LsdConfig(ang_th=float("nan"))).detect(image)
    assert vm.LsdDetector().detect(np.zeros_like(image)) == []


# Every class of the package by name, for a `repr` to be evaluated with.
CLASSES = {**dict(inspect.getmembers(vm.experimental, inspect.isclass)),
           **dict(inspect.getmembers(vm, inspect.isclass))}


def config_objects():
    """One of every class that a caller sets values on, found by its writable fields."""
    arguments = {
        "DisplacementConfig": [(0, 0, 9, 9)],
        "EdgeTrackConfig": ["rising"],
        "EdgeExpectation": [2.0],
        "MetrologyObject": [vm.MetrologyShape.circle((0.0, 0.0), 5.0, (0.0, 1.0))],
        "CropSpec": [(0.1, 0.2, 9.3, 9.0), 1.2345678, False],
        "PlaneGrid": [(0.0, 0.0), 0.1, 9, 9],
    }
    made_by = {"Locate": vm.Locate.half_contrast, "Refine": vm.Refine.lucas_kanade}
    for name, cls in CLASSES.items():
        if name in made_by:
            yield name, made_by[name]()
        elif name in arguments or re.search("Config$|Tuning$|Coupling$|^(Bead|Edge)Caliper$|^RegionCheck$|Noise$", name):
            yield name, cls(*arguments.get(name, []))


def test_a_fixture_needs_a_scale():
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle((20.0, 20.0), 8.0)))
    image = np.zeros((40, 40), dtype=np.uint8)
    for scale in (0.0, -1.0, np.nan, np.inf):
        for call in (model.apply, model.explain):
            with pytest.raises(ValueError, match="scale"):
                call(image, 0.0, 0.0, scale=scale)
        with pytest.raises(ValueError, match="scale"):
            model.layout(0.0, 0.0, scale=scale)


# A name that some string field of a config accepts.
NAMES = """none independent smooth_then_central first falling dark bright_on_dark huber previous zero cols max reflect101 constant
    continuous reject miter ssd aligned least_squares binomial121 gaussian strongest single box
    nearest_to_expected sobel scharr parabolic tukey""".split()


def fields(config):
    return [f for f in dir(config) if not f.startswith("_") and not callable(getattr(config, f))]


def same(a, b):
    """Whether two values are equal, a config by its fields."""
    if type(a) is not type(b):
        return False
    if type(a) not in CLASSES.values():
        return a == b
    return a == b if not fields(a) else all(same(getattr(a, f), getattr(b, f)) for f in fields(a))


def other_values(field, value):
    """Values to put in place of `value`; the first that the class takes is used."""
    if value is None:
        return [
            3, 0.123456789, (0.5, 1.5), (0.0, 1.0, 9.0, 9.0),
            vm.BeadCapConfig(sigma=0.7), vm.BeadCoupling(bin_px=0.3), vm.EdgeExpectation(2.0),
        ]
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return [value + 1]
    if isinstance(value, float):
        return [value * 0.987654321 + 1.234567e-7]
    if isinstance(value, str):
        return [n for n in NAMES if n != value]
    if isinstance(value, tuple):
        return [tuple(v + 1 if isinstance(v, int) else v + 0.123456789 for v in value)]
    if isinstance(value, list):
        return [["rising", "either"]]
    if isinstance(value, vm.Contrast):
        return [vm.Contrast.fraction_of_range(0.123456789)]
    if isinstance(value, vm.Refine):
        return [vm.Refine.lucas_kanade(7), vm.Refine.none()]
    if isinstance(value, vm.Locate):
        return [vm.Locate.midpoint_crossing(5, 0.123456789), vm.Locate.gradient_peak("centroid", 4)]
    if isinstance(value, vm.MetrologyShape):
        return [vm.MetrologyShape.line((0.1, 0.2), (30.3, 0.4))]
    return [changed(value)[0]]


def changed(config):
    """`config` with every field moved off its value, and the fields that could not be."""
    stuck = []
    for field in fields(config):
        before = getattr(config, field)
        for value in other_values(field, before):
            try:
                setattr(config, field, value)
                if evaluates(config):
                    break
                setattr(config, field, before)
            except (TypeError, ValueError, AttributeError, OverflowError):
                continue
        else:
            stuck.append(field)
    return config, stuck


def evaluates(config):
    try:
        return same(eval(repr(config), dict(CLASSES)), config)
    except (SyntaxError, NameError, TypeError, ValueError):
        return False


def test_the_repr_of_every_config_builds_the_same_config():
    seen, wrong = set(), []
    for name, config in config_objects():
        seen.add(name)
        wrong += [] if evaluates(config) else [f"{name}: {config!r}"]
        config, stuck = changed(config)
        # These have no setters, and `sequence` belongs to one value of `select`.
        fixed = name in ("CropSpec", "Locate", "Refine")
        stuck = [f for f in stuck if not fixed and (name, f) != ("MeasureConfig", "sequence")]
        wrong += [f"{name}.{f}: {config!r}" for f in stuck]
        for field in fields(config):
            try:
                setattr(config, field, None)
            except (TypeError, AttributeError):
                continue
            wrong += [] if evaluates(config) else [f"{name}.{field}=None: {config!r}"]
    assert {"ShapeModelConfig", "CorrConfig", "BeadCapConfig", "RigPoseTuning", "MotionNoise",
            "SimilarityConfig", "LaserExtractConfig"} <= seen
    assert not wrong, "\n".join(wrong)
    assert evaluates(vm.MeasureConfig(select="in_order", sequence=["rising", "either"]))


def test_a_repr_keeps_a_value_that_is_small_or_not_finite():
    assert "tol=1e-6" in repr(vm.FitConfig(tol=1e-6))
    for value in (np.inf, -np.inf, np.nan):
        text = repr(vm.CorrConfig(min_score=value))
        assert eval(text, dict(CLASSES)).min_score == pytest.approx(value, nan_ok=True)
    assert "locate=Locate.half_contrast" in repr(vm.MeasureConfig(locate=vm.Locate.half_contrast()))


def test_a_bad_setting_and_a_bad_image_are_different_errors():
    assert issubclass(vm.ConfigError, ValueError)
    image = make_bracket()
    model = vm.ShapeModel(image, BRACKET_ROI)
    rect = dict(center=(20.0, 20.0), angle=0.0, half_len=5.0, half_width=2.0)
    template = vm.CorrTemplate(image, BRACKET_ROI)
    settings = [
        lambda: vm.ShapeMatcher(vm.ShapeSearchConfig(roi=(0, 0, -5, 5))).find(image, model),
        lambda: vm.ShapeMatcher(vm.ShapeSearchConfig(scale_range=(-2.0, -1.0))).find(image, model),
        lambda: vm.ShapeMatcher(vm.ShapeSearchConfig(refinement="best")).find(image, model),
        lambda: vm.find(template, image, vm.CorrConfig(min_score=1.5)),
        lambda: vm.Caliper.rect(**rect, config=vm.MeasureConfig(sigma=float("nan"))),
        lambda: vm.Caliper.rect(**{**rect, "half_len": -30.0}),
        lambda: vm.Caliper.rect(**rect).move_to_rect(**{**rect, "half_len": 0.0}),
        lambda: vm.MeasureConfig(polarity="up"),
        lambda: vm.detect_edges(image, vm.Edge2DConfig(subpix="cubic")),
        lambda: vm.CropSpec(BRACKET_ROI, np.inf).output_size,
    ]
    for call in settings:
        with pytest.raises(vm.ConfigError):
            call()
    images = [
        lambda: vm.ShapeMatcher().find(image.astype(np.float64), model),
        lambda: vm.ShapeModel(np.zeros_like(image), BRACKET_ROI),
        lambda: vm.Caliper.rect(**rect).measure(image[0]),
    ]
    for call in images:
        with pytest.raises(ValueError) as error:
            call()
        assert not isinstance(error.value, vm.ConfigError)


def test_a_crop_that_cannot_be_rendered_is_a_config_error():
    image = make_bracket()
    model = vm.ShapeModel(image, BRACKET_ROI)
    (match,) = vm.ShapeMatcher().find(image, model)
    # The last asks for 800 000 x 800 000 pixels.
    for rect, px_per_unit in [
        (BRACKET_ROI, np.inf), (BRACKET_ROI, np.nan), (BRACKET_ROI, 0.0), (BRACKET_ROI, -1.0),
        ((0.0, 0.0, 400.0, 400.0), 2000.0),
    ]:
        spec = vm.CropSpec(rect, px_per_unit)
        for call in (match.model_frame_map, model.reference_frame_map, lambda s: s.output_size):
            with pytest.raises(vm.ConfigError, match="crop"):
                call(spec)


def test_simplification_keeps_a_point_that_is_not_finite():
    points = np.array([[x, 0.0] for x in range(10)], dtype=np.float32)
    assert vm.simplify_polyline_rdp(points, 0.5) == [0, 9]
    points[4, 1] = np.nan
    assert vm.simplify_polyline_rdp(points, 0.5) == [0, 3, 4, 5, 9]


def test_a_fit_tolerance_must_mean_something():
    points = np.array([[x, 0.1 * x] for x in range(10)], dtype=np.float32)
    with pytest.raises(ValueError):
        vm.fit_line(points, vm.FitConfig(tol=float("nan")))
    # Every iteration, as at 0.
    assert vm.fit_line(points, vm.FitConfig(tol=-1.0)).rms < 1e-5


def test_an_open_end_is_no_limit():
    image = make_bracket()
    config = vm.ShapeModelConfig(angle_min=-np.inf, angle_max=np.inf, scale_max=np.inf)
    model = vm.ShapeModel(image, BRACKET_ROI, config)
    with pytest.raises(ValueError):
        vm.ShapeMatcher(vm.ShapeSearchConfig()).find(image, model)
    near = vm.ShapeSearchConfig(angle_range=(-0.1, 0.1), scale_range=(1.0, 1.0))
    assert len(vm.ShapeMatcher(near).find(image, model)) == 1
    with pytest.raises(ValueError):
        vm.ShapeModel(image, BRACKET_ROI, vm.ShapeModelConfig(angle_max=np.nan))

    template = vm.CorrTemplate(image, BRACKET_ROI, vm.CorrTemplateConfig(rotation=False))
    assert vm.find(template, image, vm.CorrConfig(min_score=None)).score > 0.99
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            vm.find(template, image, vm.CorrConfig(min_score=bad))


def test_caliper_half_contrast_refines_gradient_seeds():
    bar = make_bar_f32()
    cfg = strip_config(1.0)
    cfg.locate = vm.Locate.half_contrast(flank_px=(3.0, 8.0), tol_px=0.01, max_iter=5)
    cal = vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=cfg)
    edges = cal.measure(bar)
    assert [e.polarity for e in edges] == ["rising", "falling"]
    assert abs(edges[0].t - 15.5) < 1e-4 and abs(edges[1].t - 47.5) < 1e-4
    levels = cal.levels()
    assert len(levels) == 2
    assert levels[0].after > levels[0].before and levels[1].after < levels[1].before

    strict = strip_config(1.0)
    strict.locate = vm.Locate.half_contrast(min_contrast=2.0)
    with pytest.raises(vm.MeasureRejected) as exc_info:
        vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=strict).measure(bar)
    assert exc_info.value.args[0] == "low_contrast"

    loc = vm.Locate.half_contrast()
    assert (loc.kind, loc.flank_px, loc.max_iter) == ("half_contrast", (3.0, 8.0), 5)
    assert "half_contrast" in repr(loc)
    for bad in (dict(max_iter=0), dict(flank_px=(8.0, 3.0))):
        with pytest.raises(ValueError):
            vm.Locate.half_contrast(**bad)
    # A gradient peak leaves no level crossings behind.
    plain = vm.Caliper.strip((0, 4), (63, 4), samples=64, across=1, config=strip_config(1.0))
    plain.measure(bar)
    assert plain.levels() == []


def test_caliper_explain_traces_what_measure_returns():
    bar = np.zeros((96, 96), dtype=np.uint8)
    bar[:, 30:60] = 200
    cal = vm.Caliper.rect((45.0, 48.0), 0.0, 30.0, 6.0)
    trace = cal.explain(bar)
    assert isinstance(trace, vm.CaliperTrace)
    assert (trace.samples, trace.across, trace.spacing) == (61, 13, 1.0)
    assert trace.spacing == cal.spacing()
    for arr in (trace.profile, trace.smoothed, trace.response):
        assert isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.shape == (61,)
    assert trace.profile[0] == 0.0 and trace.profile[30] == 200.0
    assert trace.reject is None and trace.levels == []
    measured = cal.measure(bar)
    assert [(e.x, e.y, e.t, e.amplitude) for e in trace.edges] == [
        (e.x, e.y, e.t, e.amplitude) for e in measured
    ]
    assert len(trace.candidates) == 2
    assert int(np.argmax(trace.response)) in (14, 15)  # the rising side at x = 29.5

    # A rejection is the trace's `reject`, not an exception.
    flat = np.full((96, 96), 128, dtype=np.uint8)
    rejected = cal.explain(flat)
    assert rejected.reject == "no_edge" and rejected.edges == []
    assert "no_edge" in repr(rejected)

    cfg = vm.MeasureConfig(locate=vm.Locate.half_contrast())
    half = vm.Caliper.rect((45.0, 48.0), 0.0, 30.0, 6.0, config=cfg).explain(bar)
    assert len(half.levels) == 2
    assert half.levels[0].x * half.spacing + 15.0 == pytest.approx(half.edges[0].x)


def test_caliper_spacing_is_the_real_sample_distance():
    # half_len 10.3 at step 1: 21 samples over 20.6 px, 1.03 px apart.
    img = make_step_image(96, 96, 40)
    cfg = vm.MeasureConfig(locate=vm.Locate.midpoint_crossing(min_contrast=10.0))
    cal = vm.Caliper.rect((41.3, 48.0), 0.0, 10.3, 4.0, config=cfg)
    trace = cal.explain(img)
    assert trace.samples == 21
    assert cal.spacing() == pytest.approx(20.6 / 20)
    assert trace.spacing == cal.spacing()
    edge, level = trace.edges[0], trace.levels[0]
    assert edge.x == pytest.approx(39.5, abs=0.05)
    assert level.x * trace.spacing - 10.3 == pytest.approx(edge.t, abs=1e-4)


def test_fit_line_object_and_function():
    pts = np.array([[float(i), 2.0] for i in range(10)], dtype=np.float32)
    obj = vm.Fitter().fit_line(pts)
    fn = vm.fit_line(pts, vm.FitConfig())
    assert obj is not None and fn is not None
    assert abs(obj.dy) < 1e-4, "should be horizontal"
    assert obj.rms < 1e-4
    assert obj.n_used == 10


def test_measurement_chain_disc_to_radial_calipers_to_circle_fit():
    """The chain by hand: synthetic disc -> Caliper.radial around it ->
    Fitter().fit_circle -- the same chain MetrologyModel automates, exercised
    at the primitive level so a break in either half is localized."""
    c = (90.0, 70.0)
    r = 35.0
    disc = make_disc(180, 160, c[0], c[1], r)

    n = 24
    points = []
    for i in range(n):
        angle = 2.0 * np.pi * i / n
        cal = vm.Caliper.radial(c, r, angle, 10.0, 3.0)
        edge = cal.measure(disc)[0]
        points.append((edge.x, edge.y))
    pts = np.array(points, dtype=np.float32)

    fit = vm.Fitter().fit_circle(pts)
    assert fit is not None
    assert abs(fit.cx - c[0]) < 0.05
    assert abs(fit.cy - c[1]) < 0.05
    assert abs(fit.r - r) < 0.05
    assert fit.rms < 0.05
    assert fit.n_used == n


def test_metrology_model_measures_a_circle():
    """The measurement chain: synthetic disc -> radial calipers -> circle fit."""
    c = (80.0, 80.0)
    disc = make_disc(160, 160, c[0], c[1], 40.0)

    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle((0.0, 0.0), 40.0)))
    assert model.num_objects == 1

    results = model.apply(disc, c[0], c[1])
    assert len(results) == 1
    r = results[0]
    assert isinstance(r, vm.MetrologyResult)
    assert r.kind == "circle"
    assert abs(r.circle.r - 40.0) < 0.05
    assert r.rms < 0.05
    assert len(r.hits) == 32


def test_metrology_model_apply_honors_nonzero_origin():
    """Regression for the origin correction: `apply` must not build
    `scale·R(angle)·point + (x, y)`, skipping the `point - origin`
    subtraction that `ShapeMatch::pose` applies. Here the model's origin is
    (20, 10), the circle (radius ~40) is taught off-origin at (35, 10), and the
    fixture rotates by ~-90 degrees -- if `origin` were
    ignored the fitted circle would land 15 px away from the true center."""
    origin = (20.0, 10.0)
    shape_center = (35.0, 10.0)  # origin + (15, 0) in model space
    radius = 40.0
    image_center = (80.0, 80.0)
    angle = -np.pi / 2
    scale = 1.0

    disc = make_disc(200, 200, image_center[0], image_center[1], radius)

    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle(shape_center, radius)))

    # image_center = (x, y) + scale*R(angle)*(shape_center - origin)
    #              = (x, y) + R(-90deg)*(15, 0) = (x, y - 15)
    fixture_x, fixture_y = image_center[0], image_center[1] + 15.0

    results = model.apply(disc, fixture_x, fixture_y, angle=angle, scale=scale, origin=origin)
    assert len(results) == 1
    r = results[0]
    assert isinstance(r, vm.MetrologyResult)
    assert r.kind == "circle"
    assert abs(r.circle.cx - image_center[0]) < 0.05
    assert abs(r.circle.cy - image_center[1]) < 0.05
    assert abs(r.circle.r - radius) < 0.05


def test_metrology_model_reports_a_failed_object_without_dropping_others():
    flat = np.full((64, 64), 128, dtype=np.uint8)
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle((0.0, 0.0), 20.0)))
    model.add(vm.MetrologyObject(vm.MetrologyShape.line((10.0, 10.0), (10.0, 50.0))))
    outcomes = model.apply(flat, 32.0, 32.0)
    assert len(outcomes) == 2
    assert all(isinstance(o, vm.MetrologyError) for o in outcomes)
    assert all(isinstance(o.message, str) and o.message for o in outcomes)


def test_metrology_model_layout_places_radial_calipers_without_an_image():
    """`layout` needs no image and mirrors `apply`'s own placement math."""
    c = (80.0, 80.0)
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle((0.0, 0.0), 40.0), n_calipers=8))

    (placements,) = model.layout(c[0], c[1])
    assert len(placements) == 8
    for i, p in enumerate(placements):
        assert isinstance(p, vm.CaliperPlacement)
        assert p.object_index == 0
        assert p.caliper_index == i
        assert p.kind == "radial"
        assert p.radius is not None
        assert abs(p.radius - 40.0) < 1e-4
        # `MeasureRadial.center` is the circle's own centre, for every caliper.
        assert abs(p.center[0] - c[0]) < 1e-4
        assert abs(p.center[1] - c[1]) < 1e-4
        expected_angle = 2 * np.pi * i / 8
        assert abs(p.angle - expected_angle) < 1e-4


def test_metrology_model_layout_places_rect_calipers_along_a_line():
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.line((0.0, 0.0), (10.0, 0.0)), n_calipers=3))

    (placements,) = model.layout(0.0, 0.0)
    assert len(placements) == 3
    assert all(p.kind == "rect" for p in placements)
    assert all(p.radius is None for p in placements)
    xs = [p.center[0] for p in placements]
    assert xs == sorted(xs)
    assert abs(xs[0] - 0.0) < 1e-4
    assert abs(xs[-1] - 10.0) < 1e-4


def test_metrology_model_layout_agrees_with_apply_hit_positions():
    """The whole point: `layout`'s placement is the same geometry `apply`
    actually measured from, not a re-derivation that could drift."""
    c = (80.0, 80.0)
    radius = 40.0
    disc = make_disc(160, 160, c[0], c[1], radius)

    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle((0.0, 0.0), radius), n_calipers=16))

    (placements,) = model.layout(c[0], c[1])
    results = model.apply(disc, c[0], c[1])
    hits = results[0].hits
    assert len(hits) == 16

    for p, hit in zip(placements, hits):
        # The hit should lie close to the caliper's own radial ray through
        # `p.center` at `p.angle`, near the nominal `p.radius`.
        px = p.center[0] + p.radius * np.cos(p.angle)
        py = p.center[1] + p.radius * np.sin(p.angle)
        assert abs(hit.x - px) < 1.0
        assert abs(hit.y - py) < 1.0


def test_metrology_model_explain_is_apply_with_every_calipers_trace():
    """`explain` measures each caliper once and returns, per object, what `apply`
    returns plus each caliper's placement and trace."""
    c = (80.0, 80.0)
    disc = make_disc(160, 160, c[0], c[1], 40.0)
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.circle((0.0, 0.0), 40.0), n_calipers=16))
    # Two calipers on flat ground: placed and traced, nothing to fit.
    model.add(vm.MetrologyObject(vm.MetrologyShape.line((-75.0, -70.0), (-75.0, -60.0)), n_calipers=2, caliper_half_len=3.0))

    traces = model.explain(disc, c[0], c[1])
    applied = model.apply(disc, c[0], c[1])
    assert [t.object_index for t in traces] == [0, 1]
    assert all(isinstance(t, vm.ObjectTrace) for t in traces)

    rim = traces[0]
    assert isinstance(rim.result, vm.MetrologyResult)
    assert (rim.result.circle.cx, rim.result.circle.cy, rim.result.circle.r) == (
        applied[0].circle.cx,
        applied[0].circle.cy,
        applied[0].circle.r,
    )
    assert len(rim.calipers) == 16
    assert all(isinstance(d, vm.CaliperDiagnostics) for d in rim.calipers)
    placed = model.layout(c[0], c[1])[0]
    assert [(d.placement.center, d.placement.angle) for d in rim.calipers] == [
        (p.center, p.angle) for p in placed
    ]
    assert [d.placement.caliper_index for d in rim.calipers] == list(range(16))
    traces_ = [d.trace for d in rim.calipers]
    assert all(isinstance(t, vm.CaliperTrace) and t.reject is None for t in traces_)
    assert "CaliperDiagnostics(caliper_index=0" in repr(rim.calipers[0])
    firsts = [(t.edges[0].x, t.edges[0].y) for t in traces_]
    assert firsts == [(h.x, h.y) for h in rim.result.hits]

    flat = traces[1]
    assert isinstance(flat.result, vm.MetrologyError) and isinstance(applied[1], vm.MetrologyError)
    assert flat.result.message == applied[1].message
    assert [d.trace.reject for d in flat.calipers] == ["no_edge", "no_edge"]
    assert "ObjectTrace(object_index=1" in repr(flat)


def test_metrology_model_layout_says_why_an_object_has_no_place():
    model = vm.MetrologyModel()
    for radius, n in ((20.0, 2), (0.0, 2), (30.0, 3)):
        model.add(vm.MetrologyObject(vm.MetrologyShape.circle((0.0, 0.0), radius), n_calipers=n))
    first, none, last = model.layout(0.0, 0.0)
    assert [(p.object_index, p.caliper_index) for p in first] == [(0, 0), (0, 1)]
    assert [(p.object_index, p.caliper_index) for p in last] == [(2, 0), (2, 1), (2, 2)]
    assert isinstance(none, vm.MetrologyError)
    applied = model.apply(np.zeros((64, 64), np.uint8), 0.0, 0.0)[1]
    assert none.message == applied.message


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_a_polyline_setting_that_does_nothing_is_refused(bad):
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]], np.float32)
    for call in (vm.smooth_polyline, vm.simplify_polyline_rdp):
        if call is vm.smooth_polyline and bad == float("inf"):
            continue  # Below.
        with pytest.raises(vm.ConfigError, match=call.__name__):
            call(points, bad)


def test_an_endless_sigma_leaves_the_chord():
    points = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, -3.0], [3.0, 0.0]], np.float32)
    assert np.abs(vm.smooth_polyline(points, float("inf"))[:, 1]).max() < 1e-5


def test_contour_graph_build_and_smooth():
    disc = make_disc(160, 160, 80.0, 80.0, 40.0)
    g = vm.build_contour_graph(disc)
    assert g.num_edges >= 1
    assert g.num_junctions == 0

    polylines = g.polylines()
    assert len(polylines) == g.num_edges
    poly = polylines[0]
    assert poly.ndim == 2 and poly.shape[1] == 2
    assert poly.dtype == np.float32

    smoothed = vm.smooth_polyline(poly, 1.5)
    assert smoothed.shape == poly.shape


def test_contour_graph_accepts_uint16_and_float32():
    disc = make_disc(160, 160, 80.0, 80.0, 40.0)
    u8_graph = vm.build_contour_graph(disc)
    u16_graph = vm.build_contour_graph(disc.astype(np.uint16) * 256)
    f32_graph = vm.build_contour_graph(disc.astype(np.float32) / 255.0)
    assert u16_graph.num_edges >= 1
    assert f32_graph.num_edges >= 1
    assert u16_graph.num_edges == u8_graph.num_edges
    assert f32_graph.num_edges == u8_graph.num_edges


def test_morph_basics_round_trip_shapes():
    disc = make_disc(96, 96, 48.0, 48.0, 30.0)
    binary = (disc > 100).astype(np.uint8) * 255

    for fn in (vm.erode_binary, vm.dilate_binary, vm.open_binary, vm.close_binary):
        out = fn(binary, shape="disk", radius=2)
        assert out.shape == binary.shape
        assert out.dtype == np.uint8

    thinned = vm.thin_binary(binary)
    assert thinned.shape == binary.shape

    dist = vm.chamfer_distance(binary)
    assert dist.shape == binary.shape
    assert dist.dtype == np.float32
    assert dist.max() > 0


def test_package_ships_py_typed_and_a_stub_matching_the_runtime_surface():
    """`py.typed` and `__init__.pyi` must be installed, and the stub's names
    must be a subset of what actually exists at runtime (no promising an API
    the extension doesn't have)."""
    import importlib.resources as res
    import re

    root = res.files("vision_metrology")
    assert (root / "py.typed").is_file()

    stub_text = (root / "__init__.pyi").read_text()
    class_names = re.findall(r"^class (\w+)", stub_text, re.MULTILINE)
    func_names = re.findall(r"^def (\w+)\(", stub_text, re.MULTILINE)

    assert "Edge2DDetector" in class_names
    assert "MetrologyModel" in class_names
    assert "Caliper" in class_names
    assert "detect_edges" in func_names
    assert "fit_line" in func_names

    for name in class_names + func_names:
        assert hasattr(vm, name), f"{name} is declared in the stub but missing at runtime"


@pytest.mark.parametrize("module", ["__init__", "experimental"])
def test_stub_defaults_match_the_runtime_signatures(module):
    """Every literal default in the stubs is the one the extension uses."""
    import ast
    import importlib.resources as res
    import inspect

    from vision_metrology import experimental

    namespace = vm if module == "__init__" else experimental
    tree = ast.parse((res.files("vision_metrology") / f"{module}.pyi").read_text())

    def check(label, fn, obj):
        runtime = inspect.signature(obj).parameters
        a = fn.args
        positional = a.posonlyargs + a.args
        stubbed = dict(zip(positional[len(positional) - len(a.defaults) :], a.defaults))
        stubbed.update((k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None)
        for arg in positional + a.kwonlyargs:
            if arg.arg in ("self", "cls"):
                continue
            where = f"{label}({arg.arg})"
            default = runtime[arg.arg].default
            assert (arg in stubbed) == (default is not inspect.Parameter.empty), where
            # PyO3 prints a default that is not a simple literal as `...`.
            if arg in stubbed and default is not ...:
                value = ast.literal_eval(stubbed[arg])
                assert value == default and type(value) is type(default), where

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            check(node.name, node, getattr(namespace, node.name))
        elif isinstance(node, ast.ClassDef):
            cls = getattr(namespace, node.name)
            for fn in node.body:
                if not isinstance(fn, ast.FunctionDef) or fn.decorator_list and not (
                    isinstance(fn.decorator_list[0], ast.Name)
                    and fn.decorator_list[0].id == "staticmethod"
                ):
                    continue
                obj = cls if fn.name == "__new__" else getattr(cls, fn.name)
                check(f"{node.name}.{fn.name}", fn, obj)


def test_stub_defaults_that_the_runtime_cannot_print():
    """A default that is not a simple literal shows as `...` in the runtime signature, so
    neither the test above nor `stubtest` can compare it: pass the stubbed value instead.
    `stubtest-allowlist.txt` names the same callables."""
    import ast
    import importlib.resources as res
    import inspect

    from test_array_inputs import canon

    image = make_bracket()
    curve = vm.Curve(np.array([[0, 0], [40, 0], [40, 30]], np.float32))
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.line((30.0, 20.0), (30.0, 90.0))))
    def setting(factory, *args):
        """The setting a constructor stored: the attribute of the same name."""
        def call(**k):
            (name,) = k or [wanted[0]]
            return getattr(factory(*args, **k), name)
        return call

    wanted = [""]
    # Callable -> a call that takes the keyword argument under test.
    calls = {
        "Curve.offset": lambda **k: curve.offset(3.0, **k).points,
        "Locate.half_contrast": setting(vm.Locate.half_contrast),
        "MetrologyModel.apply": lambda **k: model.apply(image, 0.0, 0.0, **k),
        "MetrologyModel.explain": lambda **k: model.explain(image, 0.0, 0.0, **k)[0].result,
        "MetrologyModel.layout": lambda **k: model.layout(0.0, 0.0, **k),
        "EdgeTrackConfig.__new__": setting(vm.EdgeTrackConfig, "rising"),
        "TranslationConfig.__new__": setting(vm.TranslationConfig),
        "DisplacementConfig.__new__":
            setting(vm.DisplacementConfig, (4.0, 4.0, 40.0, 40.0)),
        "InspectConfig.__new__": setting(vm.InspectConfig),
        "ProfileSampler.__new__": setting(vm.ProfileSampler),
        "RegionCheck.__new__": setting(vm.RegionCheck),
        "RigPoseConfig.__new__": setting(vm.RigPoseConfig),
        "RigSmootherConfig.__new__": setting(vm.RigSmootherConfig),
    }
    stub = ast.parse((res.files("vision_metrology") / "__init__.pyi").read_text())
    compared = set()
    for cls in (node for node in stub.body if isinstance(node, ast.ClassDef)):
        for fn in (node for node in cls.body if isinstance(node, ast.FunctionDef)):
            a = fn.args
            positional = a.posonlyargs + a.args
            stubbed = dict(zip(positional[len(positional) - len(a.defaults):], a.defaults))
            stubbed.update((k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None)
            if not stubbed or any(isinstance(d, ast.Name) and d.id == "property"
                                  for d in fn.decorator_list):
                continue
            owner = getattr(vm, cls.name)
            obj = owner if fn.name == "__new__" else getattr(owner, fn.name)
            runtime = inspect.signature(obj).parameters
            for arg, default in stubbed.items():
                # A literal, or a call such as `EdgeExpectation()`.
                value = eval(ast.unparse(default), dict(vars(vm)))
                if runtime[arg.arg].default is not ... or value is ...:
                    continue
                name = f"{cls.name}.{fn.name}"
                assert name in calls, f"{name}({arg.arg}): add a call that compares it"
                wanted[0] = arg.arg
                given = calls[name](**{arg.arg: value})
                assert canon(given) == canon(calls[name]()), f"{name}({arg.arg}={value})"
                compared.add(name)
    assert compared == set(calls), "a call here is no longer needed"


def test_shape_model_save_load_roundtrip(tmp_path):
    """A persisted model must match at the identical pose and score."""
    model = vm.ShapeModel(make_bracket(), BRACKET_ROI)

    path = str(tmp_path / "bracket.model")
    model.save(path)
    restored = vm.ShapeModel.load(path)
    assert restored.num_levels == model.num_levels
    assert restored.point_counts == model.point_counts

    scene = make_bracket(cx=115.0, cy=70.0)
    matcher = vm.ShapeMatcher()
    a = matcher.find(scene, model)
    b = matcher.find(scene, restored)
    assert len(a) == len(b) == 1
    assert a[0].score == b[0].score
    assert (a[0].x, a[0].y) == (b[0].x, b[0].y)

    # The stored document is opaque and versioned. The only thing the format
    # promises a caller is that a foreign document is refused rather than
    # mis-read, so that is what this checks.
    bad = str(tmp_path / "bad.model")
    open(bad, "w").write("not a shape model at all")
    try:
        vm.ShapeModel.load(bad)
        assert False, "expected ValueError for an unreadable document"
    except ValueError:
        pass



# ---------------------------------------------------------------------------
# warp: Map
# ---------------------------------------------------------------------------


def test_warp_map_is_in_the_stub():
    assert hasattr(vm, "Map")


def test_warp_map_affine_identity_is_a_copy():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    identity = np.eye(3, dtype=np.float32)
    m = vm.Map.affine(4, 3, identity)
    assert (m.width, m.height) == (4, 3)

    out = m.apply(img, interp="nearest")
    assert out.dtype == np.uint8
    assert out.shape == (3, 4)
    np.testing.assert_array_equal(out, img)


def test_warp_map_affine_translation_shifts_a_ramp():
    w, h = 8, 8
    ramp = np.array(
        [[10.0 * y + x for x in range(w)] for y in range(h)], dtype=np.float32
    )
    # dst -> src translation by (+0.5, 0): dst(x, y) samples src(x + 0.5, y).
    matrix = np.array(
        [[1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    m = vm.Map.affine(w, h, matrix)
    out = m.apply(ramp, interp="bilinear", border_mode="clamp")
    assert out.dtype == np.float32

    # Interior columns: bilinear reproduces a linear ramp exactly.
    for y in range(h):
        for x in range(w - 1):
            assert abs(out[y, x] - (10.0 * y + x + 0.5)) < 1e-4


def test_warp_map_projective_rejects_a_non_3x3_matrix():
    with pytest.raises(ValueError):
        vm.Map.affine(4, 4, np.eye(2, dtype=np.float32))


def test_warp_map_affine_rejects_a_non_affine_bottom_row():
    # A genuine homography (nonzero bottom-left entries) is not affine.
    matrix = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 0.0, 1.0]], dtype=np.float32
    )
    with pytest.raises(ValueError):
        vm.Map.affine(4, 4, matrix)
    # The same matrix is fine through `projective`.
    m = vm.Map.projective(4, 4, matrix)
    assert (m.width, m.height) == (4, 4)


def test_warp_map_projective_shows_one_side_of_the_horizon():
    src = np.full((64, 64), 7, np.uint8)
    # The divisor is 1 - x / 4, positive on columns 0 to 3, and its negative.
    for side, seen in [(1, range(0, 4)), (-1, range(5, 9))]:
        matrix = np.array(
            [[1, 0, 1], [0, 1, 1], [-0.25 * side, 0, side]], dtype=np.float32
        )
        _, mask = vm.Map.projective(9, 3, matrix).apply_with_mask(src)
        np.testing.assert_array_equal(np.flatnonzero(mask.any(axis=0)), list(seen))


def test_warp_map_polar_places_a_bump_at_its_expected_bin():
    """A sharp intensity bump at a known (r, phi) must land at the matching
    bin-center column/row of the unwrapped strip — the binding-level check
    that `center`/`r`/`phi`/`w`/`h` reach `Map::polar` in the right order and
    units (the exact bin-center formula itself is pinned by the Rust unit
    tests)."""
    n = 160
    cx, cy = 80.0, 80.0
    r_lo, r_hi = 20.0, 60.0
    r0, phi0 = 40.0, 1.2  # radians, well inside both ranges

    bx = cx + r0 * np.cos(phi0)
    by = cy + r0 * np.sin(phi0)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    src = np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2)) / (2.0 * 1.5**2)).astype(np.float32)

    sw, sh = 360, 160
    forward = vm.Map.polar((cx, cy), (r_lo, r_hi), (0.0, 2 * np.pi), sw, sh)
    strip = forward.apply(src, interp="bilinear")
    assert strip.shape == (sh, sw)

    peak_v, peak_u = np.unravel_index(np.argmax(strip), strip.shape)
    want_u = phi0 / (2 * np.pi) * sw - 0.5
    want_v = (r0 - r_lo) / (r_hi - r_lo) * sh - 0.5
    assert abs(peak_u - want_u) < 2.0
    assert abs(peak_v - want_v) < 2.0


def test_warp_map_mask_marks_out_of_source_taps():
    w, h = 6, 4
    img = np.full((h, w), 7, dtype=np.uint8)
    # dst -> src translation by (-3, 0): the leftmost 3 dst columns sample
    # outside the source under Nearest.
    matrix = np.array(
        [[1.0, 0.0, -3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    m = vm.Map.affine(w, h, matrix)
    out, mask = m.apply_with_mask(img, interp="nearest", border_mode="constant", border_constant=0.0)
    assert mask.dtype == np.uint8
    assert out.shape == mask.shape == (h, w)

    np.testing.assert_array_equal(mask[:, :3], 0)
    np.testing.assert_array_equal(mask[:, 3:], 255)
    np.testing.assert_array_equal(out[:, :3], 0)
    np.testing.assert_array_equal(out[:, 3:], 7)


def test_warp_map_unsupported_dtype_names_the_supported_ones():
    m = vm.Map.affine(2, 2, np.eye(3, dtype=np.float32))
    bad = np.zeros((2, 2), dtype=np.int32)
    with pytest.raises(ValueError):
        m.apply(bad)


# ---------------------------------------------------------------------------
# metric: the calibration bridge
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "vision-metrology" / "tests" / "fixtures"


def _identity_camera() -> "vm.CameraModel":
    return vm.CameraModel(vm.PinholeIntrinsics(1000.0, 1000.0, 320.0, 240.0, 0.0))


def test_metric_types_are_in_the_stub_and_round_trip_fields():
    assert hasattr(vm, "PinholeIntrinsics")
    assert hasattr(vm, "BrownConrady5")
    assert hasattr(vm, "CameraModel")
    assert hasattr(vm, "Plane3")
    assert hasattr(vm, "PlaneGrid")

    intr = vm.PinholeIntrinsics(800.0, 810.0, 320.0, 240.0, skew=1.5)
    assert (intr.fx, intr.fy, intr.cx, intr.cy, intr.skew) == (800.0, 810.0, 320.0, 240.0, 1.5)

    dist = vm.BrownConrady5(k1=-0.1, k2=0.02, p1=0.001)
    assert dist.k1 == pytest.approx(-0.1)
    assert dist.k2 == pytest.approx(0.02)
    assert dist.k3 == 0.0
    assert dist.p1 == pytest.approx(0.001)

    cam = vm.CameraModel(intr, dist)
    assert cam.intrinsics.fx == 800.0
    assert cam.distortion.k1 == pytest.approx(-0.1)

    # distortion defaults to all-zero when omitted.
    cam_no_dist = vm.CameraModel(intr)
    assert cam_no_dist.distortion.k1 == 0.0

    plane = vm.Plane3((0.0, 0.0, 1.0), 0.0)
    assert plane.n == (0.0, 0.0, 1.0)
    xy = vm.Plane3.xy()
    assert xy.n == (0.0, 0.0, 1.0) and xy.d == 0.0

    grid = vm.PlaneGrid((-10.0, -20.0), 0.5, 100, 80)
    assert grid.origin_mm == (-10.0, -20.0)
    assert (grid.mm_per_px, grid.w, grid.h) == (0.5, 100, 80)


def test_pixel_to_plane_matches_pinhole_similar_triangles():
    camera = _identity_camera()
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 1000.0  # camera 1000mm above the z=0 plane
    plane = vm.Plane3.xy()

    pixels = np.array(
        [[320.0, 240.0], [420.0, 240.0], [320.0, 440.0]], dtype=np.float32
    )
    mm = vm.pixel_to_plane(camera, pose, plane, pixels)
    assert mm.shape == (3, 2)
    assert mm.dtype == np.float64

    # Principal point projects to the plane origin.
    np.testing.assert_allclose(mm[0], [0.0, 0.0], atol=1e-3)
    # +100px in x at fx=1000, standoff 1000mm -> +100mm on the plane.
    np.testing.assert_allclose(mm[1], [100.0, 0.0], atol=1e-2)
    np.testing.assert_allclose(mm[2], [0.0, 200.0], atol=1e-2)


def test_pixel_to_ray_and_ray_plane_intersect():
    camera = _identity_camera()
    rays = vm.pixel_to_ray(camera, np.array([[320.0, 240.0], [420.0, 240.0]], dtype=np.float32))
    assert rays.shape == (2, 3) and rays.dtype == np.float64
    np.testing.assert_allclose(rays[0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1e-6)

    plane = vm.Plane3((0.0, 0.0, 1.0), -400.0)  # z = 400
    dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    hits = vm.ray_plane_intersect((0.0, 0.0, 0.0), dirs, plane)
    np.testing.assert_allclose(hits[0], [0.0, 0.0, 400.0], atol=1e-4)
    assert np.isnan(hits[1]).all() and np.isnan(hits[2]).all()  # behind, parallel


def test_laser_line_to_profile_lifts_a_stripe_onto_the_sheet():
    # Pinhole camera, no distortion; the sheet 2x + z = 400 over a floor at z = 380 mm
    # draws a vertical stripe at x = 10 mm, i.e. u = cx + f * 10 / 380.
    camera = vm.CameraModel(vm.PinholeIntrinsics(500.0, 500.0, 63.5, 47.5))
    sheet = vm.LaserPlane((2.0, 0.0, 1.0), -400.0)
    assert vm.LaserPlane((-4.0, 0.0, -2.0), 800.0).normal == pytest.approx(sheet.normal)
    assert sheet.offset == pytest.approx(400.0 / np.sqrt(5.0), rel=1e-6)
    u = 63.5 + 500.0 * 10.0 / 380.0
    x = np.arange(128, dtype=np.float32)
    img = np.zeros((96, 128), dtype=np.uint8)
    img[10:] = (20.0 + 180.0 * np.exp(-0.5 * ((x - u) / 1.5) ** 2)).astype(np.uint8)
    line = vm.extract_laser_line(img, vm.LaserExtractConfig(axis="rows", min_score=20.0))

    profile = vm.laser_line_to_profile(camera, sheet, line)
    assert len(profile) == 96
    np.testing.assert_array_equal(profile.scan_i, np.arange(96))
    assert profile.reject[:10] == ["invalid_sample"] * 10
    assert np.isnan(profile.xyz[:10]).all() and np.isnan(profile.mm_per_px[:10]).all()
    lifted = profile.points()
    assert lifted.shape == (86, 3)
    np.testing.assert_allclose(lifted[:, 2], 380.0, atol=0.5)
    np.testing.assert_allclose(lifted[:, 0], 10.0, atol=0.25)
    assert np.all(profile.mm_per_px[10:] > 0.5)

    # A camera-from-reference pose: the floor is the reference frame's z = 0.
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 380.0
    on_floor = vm.laser_line_to_profile(camera, sheet, line, pose=pose).points()
    np.testing.assert_allclose(on_floor[:, 2], 0.0, atol=0.5)

    # The sheet x = 10 mm is nearly edge-on to these rays (about 1.5 degrees).
    grazing = vm.laser_line_to_profile(camera, vm.LaserPlane((1.0, 0.0, 0.0), -10.0), line)
    assert set(grazing.reject[10:]) == {"grazing_ray"}

    # A lens whose distortion folds before it reaches the stripe.
    folding = vm.CameraModel(camera.intrinsics, vm.BrownConrady5(k1=-2000.0))
    outside = vm.laser_line_to_profile(folding, sheet, line)
    assert set(outside.reject[10:]) == {"outside_lens_view"}
    assert np.isnan(outside.xyz).all()
    with pytest.raises(ValueError):
        vm.LaserPlane((0.0, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError):
        vm.LaserPlane((0.0, 0.0, 1.0), 0.0)
    with pytest.raises(ValueError):
        vm.laser_line_to_profile(camera, sheet, line, min_incidence_deg=90.0)


def test_pixel_to_plane_rejects_a_bad_pose_shape():
    camera = _identity_camera()
    bad_pose = np.eye(3, dtype=np.float64)
    plane = vm.Plane3.xy()
    pixels = np.array([[0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        vm.pixel_to_plane(camera, bad_pose, plane, pixels)


def test_plane_grid_map_leaves_out_the_plane_behind_the_camera():
    """An oblique view: the mask agrees with `plane_to_pixel`, which gives a
    point behind the camera a NaN row."""
    camera = vm.CameraModel(vm.PinholeIntrinsics(500.0, 500.0, 320.0, 240.0))
    sn, cs = np.sin(np.radians(10.0)), np.cos(np.radians(10.0))
    pose = np.eye(4)
    pose[:3, :3] = [[0.0, -1.0, 0.0], [-sn, 0.0, -cs], [cs, 0.0, -sn]]
    pose[:3, 3] = -pose[:3, :3] @ [0.0, 0.0, 300.0]
    grid = vm.PlaneGrid((-4000.0, -2000.0), 25.0, 321, 161)

    img = np.full((480, 640), 200, dtype=np.uint8)
    dst, mask = vm.plane_grid_map(camera, pose, grid).apply_with_mask(
        img, border_mode="constant", border_constant=7.0
    )
    xs = -4000.0 + 25.0 * np.arange(321, dtype=np.float32)
    ys = -2000.0 + 25.0 * np.arange(161, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)
    behind = np.isnan(vm.plane_to_pixel(camera, pose, pts)[:, 0]).reshape(161, 321)
    assert behind.sum() > 1000
    assert not mask[behind].any()
    assert (dst[behind] == 7).all()
    assert (mask == 255).sum() > 1000


def test_plane_grid_map_and_undistort_map_return_map_instances():
    camera = _identity_camera()
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 1000.0
    grid = vm.PlaneGrid((-80.0, -80.0), 1.0, 40, 30)

    m = vm.plane_grid_map(camera, pose, grid)
    assert isinstance(m, vm.Map)
    assert (m.width, m.height) == (40, 30)

    um = vm.undistort_map(camera, 64, 48)
    assert isinstance(um, vm.Map)
    assert (um.width, um.height) == (64, 48)

    # Zero distortion: undistort_map is a copy.
    img = np.arange(64 * 48, dtype=np.uint8).reshape(48, 64)
    out = um.apply(img, interp="nearest")
    np.testing.assert_array_equal(out, img)


def test_load_rig_extrinsics_converts_meters_to_mm():
    path = str(FIXTURES_DIR / "rig_extrinsics.json")
    cams = vm.load_rig_extrinsics(path)
    assert len(cams) == 2

    cam0, pose0 = cams[0]
    assert cam0.intrinsics.fx == 800.0
    assert cam0.distortion.k1 == pytest.approx(-0.12)
    assert pose0.shape == (4, 4)
    # translation [0, 0, 1.0] m -> [0, 0, 1000] mm.
    assert pose0[2, 3] == pytest.approx(1000.0, abs=1e-3)
    np.testing.assert_allclose(pose0[:3, :3], np.eye(3), atol=1e-6)

    _cam1, pose1 = cams[1]
    assert pose1[0, 3] == pytest.approx(100.0, abs=1e-2)

    with open(path, "rb") as f:
        raw = f.read()
    cams_from_bytes = vm.load_rig_extrinsics(raw)
    assert len(cams_from_bytes) == 2


def test_load_rig_extrinsics_reads_the_typed_cameras():
    (cam0, pose0), (cam1, pose1) = vm.load_rig_extrinsics(
        str(FIXTURES_DIR / "rig_extrinsics_typed.json"))
    assert cam0.distortion.k1 == pytest.approx(-0.0501597, abs=1e-6)
    assert cam1.intrinsics.fx == pytest.approx(820.15426, abs=1e-3)
    np.testing.assert_allclose(pose0, np.eye(4), atol=1e-6)
    assert pose1[0, 3] == pytest.approx(-59.87835, abs=1e-3)


def test_load_rig_extrinsics_rejects_garbage():
    with pytest.raises(ValueError):
        vm.load_rig_extrinsics(b"not json")


def test_calibration_importers_name_the_camera_they_refuse():
    rig = json.loads((FIXTURES_DIR / "rig_extrinsics.json").read_text())
    flat = {"tilt_x": 0.0, "tilt_y": 0.0}
    vm.load_rig_extrinsics(json.dumps({**rig, "sensors": [flat, flat]}).encode())
    tilted = {**rig, "sensors": [flat, {"tilt_x": 0.087, "tilt_y": 0.0}]}
    with pytest.raises(ValueError, match="camera1: .*tilted"):
        vm.load_rig_extrinsics(json.dumps(tilted).encode())
    rig["cam_se3_rig"][1]["rotation"] = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="camera1: .*quaternion"):
        vm.load_rig_extrinsics(json.dumps(rig).encode())

    table = json.loads((FIXTURES_DIR / "table_calibration.json").read_text())
    k = np.array(table["intrinsic"]["camera1"]["matrix"])
    table["intrinsic"]["camera1"]["matrix"] = k.T.tolist()
    with pytest.raises(ValueError, match="camera1: needs a matrix"):
        vm.load_table_calibration(json.dumps(table).encode())


def test_load_laser_plane_reads_one_camera_and_a_rig():
    path = FIXTURES_DIR / "laserline_device.json"
    [(cam, pose, sheet)] = vm.load_laser_plane(str(path))
    assert cam.intrinsics.fx == pytest.approx(899.70256, abs=1e-3)
    np.testing.assert_array_equal(pose, np.eye(4))
    # Metres on the wire, and its normal already points at the camera.
    assert sheet.offset == pytest.approx(478.7301, abs=1e-3)
    assert sheet.normal == pytest.approx((-0.2872174, 0.0003231, -0.9578654), abs=1e-6)

    rig = vm.load_laser_plane((FIXTURES_DIR / "rig_laserline_device.json").read_bytes())
    assert len(rig) == 2
    assert rig[1][1][0, 3] == pytest.approx(-60.0, abs=1e-3)
    # The other sign on the wire.
    assert rig[1][2].normal[2] == pytest.approx(-0.9119065, abs=1e-6)
    assert rig[1][2].offset == pytest.approx(455.95606, abs=1e-3)
    # `test_gil.py` checks that a kind-less document is refused.
    for name in ("rig_extrinsics_typed.json", "table_calibration.json"):
        with pytest.raises(ValueError):
            vm.load_laser_plane(str(FIXTURES_DIR / name))


def test_load_laser_plane_says_what_is_wrong():
    text = (FIXTURES_DIR / "laserline_device.json").read_text()

    def load(edit):
        doc = json.loads(text)
        edit(doc)
        return vm.load_laser_plane(json.dumps(doc).encode())

    tilt = {"type": "scheimpflug", "tilt_x": 0.087, "tilt_y": 0.0}
    with pytest.raises(ValueError, match="kind"):
        load(lambda d: d.update(kind="rig_extrinsics"))
    with pytest.raises(ValueError, match="camera0: .*tilted"):
        load(lambda d: d["camera"].update(sensor=tilt))
    with pytest.raises(ValueError, match="camera0: .*metres"):
        load(lambda d: d["laser_plane"].update(distance=478.73))
    with pytest.raises(ValueError, match="camera0: .*sign, unit or frame"):
        load(lambda d: d["laser_plane"].update(distance=-0.47873))


def test_load_table_calibration_reads_the_real_fixture():
    path = str(FIXTURES_DIR / "table_calibration.json")
    cams = vm.load_table_calibration(path)
    assert len(cams) == 2

    cam0, pose0 = cams[0]
    assert cam0.intrinsics.fx == pytest.approx(21440.34, abs=1e-1)
    assert cam0.intrinsics.cx == pytest.approx(1023.5)
    # camera0's sensor2camera is the identity.
    np.testing.assert_allclose(pose0, np.eye(4), atol=1e-6)

    cam1, pose1 = cams[1]
    assert cam1.intrinsics.fx == pytest.approx(21343.379, abs=1e-1)
    # baseline magnitude ~111mm, treated as already-mm.
    assert pose1[0, 3] == pytest.approx(111.382927, abs=1e-2)


def test_load_table_calibration_rejects_garbage():
    with pytest.raises(ValueError):
        vm.load_table_calibration(b"{}")


def test_plane_to_pixel_is_the_forward_of_pixel_to_plane():
    camera = _identity_camera()
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 1000.0  # camera 1000mm above the z=0 plane
    plane = vm.Plane3.xy()

    points_mm = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 200.0]], dtype=np.float32)
    pixels = vm.plane_to_pixel(camera, pose, points_mm)
    assert pixels.shape == (3, 2)
    assert pixels.dtype == np.float64

    # Plane origin projects to the principal point (no distortion).
    np.testing.assert_allclose(pixels[0], [320.0, 240.0], atol=1e-2)

    # Round-trip: projecting mm -> pixel -> pixel_to_plane recovers mm.
    back = vm.pixel_to_plane(camera, pose, plane, pixels.astype(np.float32))
    np.testing.assert_allclose(back, points_mm, atol=1e-2)


def test_a_folding_lens_has_no_answer_past_the_fold():
    # 1 - 1.05 r^2 is zero at r = 0.976, imaged 390 px from the centre.
    camera = vm.CameraModel(
        vm.PinholeIntrinsics(600.0, 600.0, 639.5, 511.5), vm.BrownConrady5(k1=-0.35)
    )
    pose = np.eye(4)
    pose[2, 3] = 500.0
    pixels = np.array([[700.0, 511.5], [639.5 + 389.0, 511.5], [1200.0, 511.5]])
    for out in (
        vm.pixel_to_plane(camera, pose, vm.Plane3.xy(), pixels),
        vm.pixel_to_ray(camera, pixels),
    ):
        assert np.isfinite(out[:2]).all()
        assert np.isnan(out[2]).all()

    points = np.array([[400.0, 0.0], [480.0, 0.0], [500.0, 0.0], [800.0, 0.0]])
    out = vm.plane_to_pixel(camera, pose, points)
    assert np.isfinite(out[:2]).all()
    assert np.isnan(out[2:]).all()

    grid = vm.PlaneGrid((-800.0, 0.0), 100.0, 17, 1)
    image = np.full((1024, 1280), 200, np.uint8)
    _, mask = vm.plane_grid_map(camera, pose, grid).apply_with_mask(image)
    x = np.abs(-800.0 + 100.0 * np.arange(17))
    np.testing.assert_array_equal(mask[0] == 255, x < 488.0)


def test_plane_to_pixel_marks_behind_camera_as_nan():
    camera = _identity_camera()
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = -1000.0  # camera below the z=0 plane, looking away from it
    points_mm = np.array([[0.0, 0.0]], dtype=np.float32)
    pixels = vm.plane_to_pixel(camera, pose, points_mm)
    assert np.isnan(pixels).all()


# ---------------------------------------------------------------------------
# corr: cross-correlation matching + displacement
# ---------------------------------------------------------------------------


def _value_noise_sampler(seed: int, cell: float = 9.0, grid_extent: int = 64):
    """A smooth, aperiodic value-noise field, sampled at continuous `(x, y)`
    — evaluable at any fractional coordinate, which is what makes a
    fractional ground-truth shift exact rather than an artifact of discrete
    resampling. Mirrors `tests/accuracy.rs`'s `corr_value_noise` fixture."""
    rng = np.random.default_rng(seed)
    grid = rng.random((grid_extent, grid_extent)).astype(np.float32)

    def sample(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gx = x / cell
        gy = y / cell
        x0 = np.floor(gx).astype(np.int64)
        y0 = np.floor(gy).astype(np.int64)
        fx = gx - x0
        fy = gy - y0
        sx = fx * fx * (3.0 - 2.0 * fx)
        sy = fy * fy * (3.0 - 2.0 * fy)
        x0c = np.clip(x0, 0, grid_extent - 2)
        y0c = np.clip(y0, 0, grid_extent - 2)
        v00 = grid[y0c, x0c]
        v10 = grid[y0c, x0c + 1]
        v01 = grid[y0c + 1, x0c]
        v11 = grid[y0c + 1, x0c + 1]
        a = v00 * (1.0 - sx) + v10 * sx
        b = v01 * (1.0 - sx) + v11 * sx
        return a * (1.0 - sy) + b * sy

    return sample


def _render_corr_frame(sample, shape, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    """`(H, W)` uint8 frame of `sample`, shifted by `(dx, dy)` — the content
    moves by `+(dx, dy)` relative to `dx=dy=0`."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    v = 128.0 + 100.0 * (sample(xs - dx, ys - dy) - 0.5)
    return np.clip(np.round(v), 0.0, 255.0).astype(np.uint8)


def test_corr_template_find_recovers_a_translation():
    shape = (120, 120)
    sample = _value_noise_sampler(seed=1)
    reference = _render_corr_frame(sample, shape)

    rect = (40.0, 40.0, 48.0, 48.0)
    template = vm.CorrTemplate(reference, rect)
    assert template.width == 48
    assert template.height == 48
    assert template.is_rotated  # default CorrTemplateConfig has rotation=True

    dx, dy = 5.0, -3.0
    scene = _render_corr_frame(sample, shape, dx=dx, dy=dy)
    m = vm.find(template, scene)
    assert isinstance(m, vm.CorrMatch)

    expected_x = rect[0] + rect[2] / 2.0 + dx
    expected_y = rect[1] + rect[3] / 2.0 + dy
    assert abs(m.x - expected_x) < 1.0
    assert abs(m.y - expected_y) < 1.0
    assert m.score > 0.8


def test_corr_find_topk_returns_scores_descending():
    shape = (120, 120)
    sample = _value_noise_sampler(seed=3)
    reference = _render_corr_frame(sample, shape)
    template = vm.CorrTemplate(reference, (40.0, 40.0, 40.0, 40.0))
    scene = _render_corr_frame(sample, shape, dx=2.0, dy=1.0)

    matches = vm.find_topk(template, scene, 3)
    assert len(matches) >= 1
    scores = [m.score for m in matches]
    assert scores == sorted(scores, reverse=True)


def test_corr_score_floor_applies_to_the_reported_score():
    shape = (120, 120)
    reference = _render_corr_frame(_value_noise_sampler(seed=3), shape)
    template = vm.CorrTemplate(reference, (40.0, 40.0, 40.0, 40.0))
    best = vm.find(template, reference, vm.CorrConfig(min_score=0.95))
    assert best.score > 0.99
    matches = vm.find_topk(template, reference, 5, vm.CorrConfig(min_score=0.95))
    assert matches and all(m.score >= 0.95 for m in matches)
    # A template that is not there is no match, not an error.
    elsewhere = _render_corr_frame(_value_noise_sampler(seed=9), shape)
    assert vm.find(template, elsewhere, vm.CorrConfig(min_score=0.95)) is None
    assert vm.find_topk(template, elsewhere, 5, vm.CorrConfig(min_score=0.95)) == []
    # No score reaches these.
    for floor, metric in [(1.5, "zncc"), (-1.5, "zncc"), (0.1, "ssd"), (float("nan"), "zncc")]:
        for search in (vm.find, lambda *args: vm.find_topk(*args[:2], 5, args[2])):
            with pytest.raises(vm.ConfigError):
                search(template, reference, vm.CorrConfig(metric=metric, min_score=floor))
    window = (40.0, 40.0, 40.0, 40.0)
    with pytest.raises(vm.ConfigError):
        vm.displacement(reference, reference, vm.DisplacementConfig(window, min_score=1.5))


def test_corr_rotation_search_without_a_rotated_template_is_an_error():
    shape = (120, 120)
    sample = _value_noise_sampler(seed=4)
    reference = _render_corr_frame(sample, shape)
    template = vm.CorrTemplate(reference, (40.0, 40.0, 40.0, 40.0), vm.CorrTemplateConfig(rotation=False))
    assert not template.is_rotated

    scene = _render_corr_frame(sample, shape)
    with pytest.raises(ValueError):
        vm.find(template, scene, vm.CorrConfig(rotation=True))


def test_corr_displacement_recovers_a_subpixel_shift_with_lk():
    shape = (120, 120)
    sample = _value_noise_sampler(seed=2)
    prev = _render_corr_frame(sample, shape)
    dx, dy = 2.37, -1.84
    curr = _render_corr_frame(sample, shape, dx=dx, dy=dy)

    cfg = vm.DisplacementConfig(
        window=(20.0, 20.0, 80.0, 80.0),
        search=(6, 6),
        refine=vm.Refine.lucas_kanade(iters=5),
    )
    d = vm.displacement(prev, curr, cfg)
    assert isinstance(d, vm.Displacement)
    assert abs(d.dx - dx) < 0.05
    assert abs(d.dy - dy) < 0.05
    assert d.score > 0.5


def test_corr_displacement_ignores_brightness_and_reports_the_search_limit():
    shape = (120, 120)
    sample = _value_noise_sampler(seed=2)
    prev = _render_corr_frame(sample, shape)
    window = (40.0, 40.0, 40.0, 40.0)

    moved = _render_corr_frame(sample, shape, dx=2.3, dy=-1.6)
    cfg = vm.DisplacementConfig(window=window)
    plain = vm.displacement(prev, moved, cfg)
    dimmed = np.round(0.5 * moved.astype(np.float64) + 60.0).astype(np.uint8)
    d = vm.displacement(prev, dimmed, cfg)
    assert abs(d.dx - plain.dx) < 0.03
    assert abs(d.dy - plain.dy) < 0.03

    beyond = _render_corr_frame(sample, shape, dx=7.0, dy=0.0)
    limited = vm.displacement(prev, beyond, vm.DisplacementConfig(window=window, search=(6, 6)))
    assert limited.status == "search_boundary" and limited.dx == 6.0
    other = _render_corr_frame(_value_noise_sampler(seed=9), shape)
    poor = vm.displacement(prev, other, vm.DisplacementConfig(window=window, min_score=0.9))
    assert poor.status == "low_score" and poor.score < 0.9 and poor.dx is not None
    flat = vm.displacement(prev, np.full_like(prev, 90), cfg)
    assert flat.status == "low_texture"
    assert (flat.dx, flat.dy, flat.score) == (None, None, None)


def test_corr_displacement_says_when_the_image_edge_cut_the_window_off():
    sample = _value_noise_sampler(seed=2)
    prev = _render_corr_frame(sample, (120, 120))
    cfg = vm.DisplacementConfig(window=(4.0, 40.0, 40.0, 40.0))
    inside = vm.displacement(prev, _render_corr_frame(sample, (120, 120), dx=-2.0), cfg)
    assert inside.status == "accepted"
    cut = vm.displacement(prev, _render_corr_frame(sample, (120, 120), dx=-5.5), cfg)
    assert cut.status == "image_edge"
    assert "image_edge" in repr(cut)


def test_corr_displacement_takes_uint16_and_float32():
    sample = _value_noise_sampler(seed=2)
    prev = _render_corr_frame(sample, (120, 120))
    curr = _render_corr_frame(sample, (120, 120), dx=2.37, dy=-1.84)
    cfg = vm.DisplacementConfig(window=(30.0, 30.0, 60.0, 60.0))
    plain = vm.displacement(prev, curr, cfg)
    for dtype, gain in [(np.uint16, 200.0), (np.float32, 1 / 255)]:
        d = vm.displacement((prev * gain).astype(dtype), (curr * gain).astype(dtype), cfg)
        assert d.status == "accepted"
        assert abs(d.dx - plain.dx) < 1e-3 and abs(d.dy - plain.dy) < 1e-3
    with pytest.raises(ValueError, match="same dtype"):
        vm.displacement(prev, curr.astype(np.uint16), cfg)
    bad = curr.astype(np.float32)
    bad[60, 60] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        vm.displacement(prev.astype(np.float32), bad, cfg)


def test_corr_says_when_an_edge_does_not_fix_the_position():
    y, x = np.mgrid[:96, :96]
    u = (x - 48) * np.cos(0.4) + (y - 48) * np.sin(0.4)
    rng = np.random.default_rng(3)

    def frame(shift):
        clean = 128 + 40 * np.tanh((u - shift) / 1.2)
        return np.clip(np.rint(clean + rng.normal(size=u.shape)), 0, 255).astype(np.uint8)

    prev, curr = frame(0.0), frame(0.7)
    window = (32.0, 32.0, 32.0, 32.0)
    d = vm.displacement(prev, curr, vm.DisplacementConfig(window=window))
    m = vm.find(vm.CorrTemplate(prev, window, vm.CorrTemplateConfig(rotation=False)), curr)
    assert d.status == "not_fixed" and d.score > 0.9
    assert m.fixed is False and m.score > 0.9 and "fixed=False" in repr(m)
    assert d.covariance.shape == (2, 2) and m.covariance.shape == (3, 3)
    assert not m.covariance[2].any()
    for c in (d.covariance, m.covariance[:2, :2]):
        loose = np.linalg.eigh(c)[1][:, 1]
        assert abs(loose @ [-np.sin(0.4), np.cos(0.4)]) > 0.99

    sample = _value_noise_sampler(seed=2)
    textured = _render_corr_frame(sample, (96, 96))
    ok = vm.displacement(textured, textured, vm.DisplacementConfig(window=window))
    assert ok.status == "accepted" and np.sqrt(ok.covariance.diagonal().max()) < 0.05
    assert vm.displacement(textured, 0 * textured, vm.DisplacementConfig(window=window)).covariance is None


def test_corr_config_defaults_and_refine_tag():
    cfg = vm.CorrConfig()
    assert cfg.rotation is False
    assert cfg.metric == "zncc"
    assert cfg.min_score is None
    assert cfg.tuning.beam_width is None
    assert cfg.tuning.min_var_i is None
    with pytest.raises(TypeError):
        vm.CorrSearchTuning(4)
    assert cfg.tuning.min_distance is None
    assert vm.DisplacementConfig(window=(0, 0, 9, 9)).min_score == 0.5
    assert vm.DisplacementConfig(window=(0, 0, 9, 9), min_score=None).min_score is None
    assert vm.TranslationConfig().min_score == 0.5
    assert vm.TranslationConfig(min_score=None).min_score is None

    none_refine = vm.Refine.none()
    lk_refine = vm.Refine.lucas_kanade(iters=4)
    assert "none" in repr(none_refine)
    assert "lucas_kanade" in repr(lk_refine)
    assert "iters=4" in repr(lk_refine)


def test_corr_template_config_has_nested_tuning():
    cfg = vm.CorrTemplateConfig()
    assert cfg.rotation is True
    assert cfg.max_levels is None
    assert cfg.tuning.coarse_angle_step_deg is None
    assert cfg.tuning.min_angle_step_deg == 0.5

    reference = _render_corr_frame(_value_noise_sampler(seed=1), (120, 120))
    rect = (40.0, 40.0, 40.0, 40.0)
    with pytest.raises(ValueError, match="max_levels"):
        vm.CorrTemplate(reference, rect, vm.CorrTemplateConfig(max_levels=0))
    steps = vm.CorrTemplateTuning(coarse_angle_step_deg=0.1)
    with pytest.raises(ValueError, match="min_step_deg"):
        vm.CorrTemplate(reference, rect, vm.CorrTemplateConfig(tuning=steps))


@pytest.mark.parametrize("dtype, base, span", [
    (np.uint8, 128.0, 100.0),
    # A contrast that 8 bits would reduce to one level.
    (np.uint16, 30000.0, 260.0),
    (np.float32, 0.5, 0.004),
])
def test_corr_searches_the_template_dtype(dtype, base, span):
    sample = _value_noise_sampler(seed=5)
    ys, xs = np.mgrid[0:120, 0:120].astype(np.float32)

    def frame(dx, dy):
        v = base + span * (sample(xs - dx, ys - dy) - 0.5)
        return (np.round(v) if dtype != np.float32 else v).astype(dtype)

    template = vm.CorrTemplate(frame(0, 0), (40.0, 40.0, 41.0, 41.0))
    assert np.dtype(dtype).name in repr(template)
    config = vm.CorrConfig(rotation=True, min_score=0.9)
    m = vm.find(template, frame(5, -3), config)
    assert (m.x, m.y, m.angle) == pytest.approx((65.0, 57.0, 0.0), abs=0.1)
    assert [n.x for n in vm.find_topk(template, frame(5, -3), 3, config)][0] == m.x
    for other in {np.uint8, np.uint16, np.float32} - {dtype}:
        with pytest.raises(ValueError, match=f"template, which is {np.dtype(dtype).name}"):
            vm.find(template, frame(5, -3).astype(other))


def test_corr_refuses_a_nan_pixel():
    scene = _render_corr_frame(_value_noise_sampler(seed=5), (120, 120)).astype(np.float32)
    template = vm.CorrTemplate(scene, (40.0, 40.0, 40.0, 40.0))
    scene[3, 7] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        vm.find(template, scene)


# ---------------------------------------------------------------------------
# scale: estimate-then-verify
# ---------------------------------------------------------------------------


DISC_SIZE = 260
DISC_ROI = (60.0, 60.0, 200.0, 200.0)
DISC_CENTER = (130.0, 130.0)


def make_scale_disc(r: float) -> np.ndarray:
    """A `make_disc` scene sized for the `scale` tests below: bright disc of
    radius `r` centered on `DISC_CENTER`, on `DISC_SIZE`x`DISC_SIZE`."""
    return make_disc(DISC_SIZE, DISC_SIZE, DISC_CENTER[0], DISC_CENTER[1], r)


def test_shape_model_teach_point_count_and_resample_at():
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    assert model.teach_point_count > 0

    same = model.resample_at(1.0)
    assert isinstance(same, vm.ShapeModel)
    half = model.resample_at(0.5)
    assert half.num_levels >= 1

    with pytest.raises(ValueError):
        model.resample_at(0.0)
    with pytest.raises(ValueError):
        model.resample_at(-1.0)


def test_estimate_scale_moments_recovers_a_larger_disc():
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    scene = make_scale_disc(48.0)
    est = vm.estimate_scale_moments(
        model, scene, DISC_ROI, vm.MomentScaleConfig(polarity="bright_on_dark")
    )
    assert isinstance(est, vm.ScaleEstimate)
    assert abs(est.scale - 48.0 / 30.0) < 0.2
    assert est.angle is None


def test_estimate_scale_logpolar_recovers_a_larger_disc():
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    scene = make_scale_disc(45.0)
    est = vm.estimate_scale_logpolar(model, scene, DISC_CENTER)
    assert isinstance(est, vm.ScaleEstimate)
    assert abs(est.scale - 45.0 / 30.0) < 0.3


def test_find_scale_invariant_roi_recovers_scale_within_one_percent():
    """Synthetic: teach at 1.0, scene at 0.6x and 1.7x -- recovered scale
    within 1%, same acceptance bar as the Rust C1 estimate-then-verify rows
    (`tests/accuracy.rs`'s `estimate_verify_scale_bias`/`_position`)."""
    base_r = 30.0
    model = vm.ShapeModel(make_scale_disc(base_r), DISC_ROI)
    cfg = vm.ScaleInvariantConfig(
        moments=vm.MomentScaleConfig(polarity="bright_on_dark"),
        search=vm.ShapeSearchConfig(refinement="least_squares"),
    )
    for true_scale in (0.6, 1.7):
        scene = make_scale_disc(base_r * true_scale)
        matches = vm.find_scale_invariant_roi(model, scene, DISC_ROI, cfg)
        assert len(matches) == 1, f"expected one match at scale {true_scale}"
        m = matches[0]
        assert abs(m.scale - true_scale) / true_scale < 0.01, (
            f"scale {m.scale} not within 1% of {true_scale}"
        )


def test_find_scale_invariant_center_uses_logpolar():
    base_r = 30.0
    model = vm.ShapeModel(make_scale_disc(base_r), DISC_ROI)
    scene = make_scale_disc(base_r * 1.5)
    cfg = vm.ScaleInvariantConfig(search=vm.ShapeSearchConfig(refinement="least_squares"))
    matches = vm.find_scale_invariant_center(model, scene, DISC_CENTER, cfg)
    assert len(matches) == 1
    assert abs(matches[0].scale - 1.5) / 1.5 < 0.05


def test_a_scene_without_a_part_has_no_scale():
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    flat = np.full_like(make_scale_disc(30.0), 128)
    assert vm.estimate_scale_moments(model, flat, DISC_ROI) is None
    assert vm.estimate_scale_logpolar(model, flat, DISC_CENTER) is None
    assert vm.find_scale_invariant_roi(model, flat, DISC_ROI) == []
    assert vm.find_scale_invariant_center(model, flat, DISC_CENTER) == []


def test_estimate_scale_moments_errors_when_the_roi_does_not_overlap_the_scene():
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    scene = make_scale_disc(30.0)
    cfg = vm.MomentScaleConfig(polarity="bright_on_dark")
    off_scene_roi = (10_000.0, 10_000.0, 50.0, 50.0)
    with pytest.raises(ValueError):
        vm.estimate_scale_moments(model, scene, off_scene_roi, cfg)


def test_find_scale_invariant_recovers_an_extreme_scale():
    """A tiny, far-off-center disc: moments estimates ~1/10th the taught
    radius, `resample_at` rebuilds the model that small, and the verify
    stage still finds it precisely -- the pipeline degrades gracefully far
    outside the 0.6-1.7x range the accuracy-suite / 1%-tolerance test above
    exercises."""
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    tiny = make_disc(DISC_SIZE, DISC_SIZE, 20.0, 20.0, 3.0)
    roi = (0.0, 0.0, 40.0, 40.0)
    cfg = vm.ScaleInvariantConfig(moments=vm.MomentScaleConfig(polarity="bright_on_dark"))
    matches = vm.find_scale_invariant_roi(model, tiny, roi, cfg)
    assert len(matches) == 1
    m = matches[0]
    assert abs(m.x - 20.0) < 1.0
    assert abs(m.y - 20.0) < 1.0
    assert abs(m.scale - 0.1) < 0.03
    assert m.score > 0.9


def test_find_scale_invariant_returns_empty_not_an_error_when_nothing_verifies():
    """A ROI that segments *some* blob (so the estimate succeeds) but whose
    shape does not match the taught model at all still lets the verify
    stage run -- it just finds nothing, an empty list rather than an error,
    the same "not found is a result" convention as `ShapeMatcher`."""
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    square = np.full((DISC_SIZE, DISC_SIZE), 25, dtype=np.uint8)
    square[100:161, 100:161] = 230  # a solid square, not a disc
    cfg = vm.ScaleInvariantConfig(
        moments=vm.MomentScaleConfig(polarity="bright_on_dark"),
        search=vm.ShapeSearchConfig(min_score=0.95),
    )
    matches = vm.find_scale_invariant_roi(model, square, DISC_ROI, cfg)
    assert matches == []


def test_scale_config_defaults():
    m = vm.MomentScaleConfig()
    assert m.polarity == "dark_on_bright"
    assert m.min_area == 25

    lp = vm.LogPolarScaleConfig()
    assert lp.scale_search == pytest.approx((0.4, 2.5))
    assert lp.angle_margin is None


def test_moment_scale_config_rejects_an_unknown_polarity():
    model = vm.ShapeModel(make_scale_disc(30.0), DISC_ROI)
    bad = vm.MomentScaleConfig(polarity="sideways")
    with pytest.raises(ValueError):
        vm.estimate_scale_moments(model, make_scale_disc(30.0), DISC_ROI, bad)


def test_map_log_polar_places_a_bump_at_its_expected_log_row():
    n = 200
    cx, cy = 100.0, 100.0
    r_lo, r_hi = 5.0, 100.0
    r0, phi0 = 20.0, 0.7  # radians, well inside both ranges

    bx = cx + r0 * np.cos(phi0)
    by = cy + r0 * np.sin(phi0)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    src = np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2)) / (2.0 * 1.5**2)).astype(np.float32)

    sw, sh = 360, 200
    m = vm.Map.log_polar((cx, cy), (r_lo, r_hi), (0.0, 2 * np.pi), sw, sh)
    strip = m.apply(src, interp="bilinear")
    assert strip.shape == (sh, sw)

    peak_v, peak_u = np.unravel_index(np.argmax(strip), strip.shape)
    want_u = phi0 / (2 * np.pi) * sw - 0.5
    want_v = (np.log(r0 / r_lo) / np.log(r_hi / r_lo)) * sh - 0.5
    assert abs(peak_u - want_u) < 2.0
    assert abs(peak_v - want_v) < 2.0


# ---------------------------------------------------------------------------
# measure: the bead tracker
# ---------------------------------------------------------------------------


def make_bead(w=240, h=200, width=40.0, sigma=1.2, bg=40.0, fg=180.0, dark=False):
    """A straight bead through (120, 100) at 20 degrees: a box `width` px across the
    normal, blurred by a Gaussian of `sigma` px, sampled at pixel centres. Returns the
    float image (DN), a point on the centreline and the unit tangent."""
    import math

    t = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    n = np.array([-t[1], t[0]])
    a = np.array([120.0, 100.0])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d = (xx - a[0]) * n[0] + (yy - a[1]) * n[1]
    erf = np.vectorize(math.erf)

    def phi(z):
        return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))

    box = phi((0.5 * width - d) / sigma) - phi((-0.5 * width - d) / sigma)
    lo, hi = (fg, bg) if dark else (bg, fg)
    return lo + (hi - lo) * box, a, t


def bead_prior(a, t, offset, half_len=80.0, step=8.0):
    """A straight prior along the bead, `offset` px along +n, as (N, 2) float32."""
    n = np.array([-t[1], t[0]])
    s = np.arange(-half_len, half_len + 1e-9, step)
    return (a + np.outer(s, t) + offset * n).astype(np.float32)


def test_bead_config_mirrors_the_native_defaults():
    cfg = vm.BeadConfig()
    assert cfg.polarity == "light"
    assert (cfg.min_width, cfg.max_width, cfg.spacing) == (30.0, 80.0, 4.0)
    assert cfg.clearance is None and cfg.min_margin is None
    assert cfg.track.max_offset == 15.0 and cfg.track.half_width == 2.0
    assert cfg.measure.max_offset == 3.0 and cfg.measure.step == 0.5
    assert cfg.measure.max_obliquity_deg == 30.0
    assert cfg.tuning.passes == 3 and cfg.tuning.loss == "huber"
    assert vm.BeadCaliper().max_offset == 15.0


def test_bead_tracker_follows_a_rendered_bead():
    img, a, t = make_bead()
    n = np.array([-t[1], t[0]])
    tracker = vm.BeadTracker(vm.BeadConfig())
    bead = tracker.track(img.round().astype(np.uint8), bead_prior(a, t, offset=6.0))

    stations = bead.centerline.shape[0]
    assert bead.centerline.shape == (stations, 2) and bead.centerline.dtype == np.float32
    assert bead.normals.shape == (stations, 2) and bead.center.shape == (stations, 2)
    assert bead.width.shape == (stations,) and bead.offset.shape == (stations,)
    assert bead.reject == [None] * stations
    assert bead.support == 1.0 and bead.n_used == stations
    assert bead.stop in ("converged", "pass_limit")
    assert bead.rejects == {}
    assert bead.passes[0].solve.correction_max > 5.0
    assert bead.passes[0].solve.step_scale == 1.0

    # The refined centreline lies on the bead's, and the widths are the bead's.
    off_line = (bead.centerline - a) @ n
    assert np.abs(off_line).max() < 0.05, off_line
    assert np.abs(bead.width - 40.0).max() < 0.1
    assert abs(bead.width_mean - 40.0) < 0.05 and bead.center_rms < 0.05
    # Normals are t.perp(); the first edge is on the -n side.
    assert np.allclose(bead.normals, n, atol=1e-3)
    assert np.all((bead.second - bead.first) @ n > 0)


def test_bead_tracker_rejects_every_station_on_a_flat_image():
    flat = np.full((200, 240), 100, dtype=np.uint8)
    _, a, t = make_bead()
    bead = vm.BeadTracker().track(flat, bead_prior(a, t, offset=0.0))
    stations = bead.centerline.shape[0]
    assert bead.stop == "too_few_valid"
    assert bead.reject == ["no_edge"] * stations
    assert bead.rejects == {"no_edge": stations}
    assert np.isnan(bead.width).all() and np.isnan(bead.center).all()
    assert bead.n_used == 0 and bead.width_mean is None and bead.center_rms is None
    assert bead.passes[0].n_valid == 0
    assert bead.passes[0].solve is None, "a pass that never solved has no solve record"


def test_bead_tracker_finds_a_dark_bead_only_when_asked():
    img, a, t = make_bead(dark=True)
    prior = bead_prior(a, t, offset=-4.0)
    u8 = img.round().astype(np.uint8)
    assert vm.BeadTracker().track(u8, prior).stop == "too_few_valid"
    bead = vm.BeadTracker(vm.BeadConfig(polarity="dark")).track(u8, prior)
    assert bead.support == 1.0 and abs(bead.width_mean - 40.0) < 0.05


def test_bead_tracker_dispatches_on_dtype():
    img, a, t = make_bead()
    prior = bead_prior(a, t, offset=6.0)
    base = vm.BeadTracker().track(img.round().astype(np.uint8), prior)
    # uint16 is DN x 256 here, so the thresholds scale with it.
    cfg16 = vm.BeadConfig(
        track=vm.BeadCaliper(threshold=5.0 * 256),
        measure=vm.BeadCaliper(
            max_offset=3.0,
            half_width=1.0,
            max_obliquity_deg=30.0,
            step=0.5,
            threshold=5.0 * 256,
        ),
    )
    wide = vm.BeadTracker(cfg16).track((img * 256).round().astype(np.uint16), prior)
    flt = vm.BeadTracker().track(img.astype(np.float32), prior)
    for other in (wide, flt):
        assert np.abs(other.centerline - base.centerline).max() < 0.02
        assert np.abs(other.width - base.width).max() < 0.03


def test_bead_config_errors_raise_value_error():
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(min_width=90.0))
    with pytest.raises(ValueError):
        vm.BeadConfig(polarity="sideways")
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(track=vm.BeadCaliper(locate=vm.Locate.midpoint_crossing())))
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(tuning=vm.BeadTuning(passes=0)))
    for bad in (vm.BeadTuning(passes=-1), vm.BeadTuning(irls_iters=-3)):
        with pytest.raises(ValueError):
            vm.BeadTracker(vm.BeadConfig(tuning=bad))
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(min_width=0.0))
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(track=vm.BeadCaliper(max_offset=1e9)))
    with pytest.raises(ValueError):
        vm.BeadTuning(loss="cauchy")
    tracker = vm.BeadTracker()
    with pytest.raises(ValueError):
        tracker.config = vm.BeadConfig(spacing=0.0)
    assert tracker.config.spacing == 4.0

    img = np.zeros((32, 32), dtype=np.uint8)
    for prior in (
        np.zeros((1, 2), dtype=np.float32),
        np.zeros((4, 3), dtype=np.float32),
        np.array([[1.0, 1.0], [np.nan, 2.0]], dtype=np.float32),
        np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        np.zeros((4, 2), dtype=np.int32),
        np.zeros(8, dtype=np.float32),
        [[1.0, 1.0], [5.0, 5.0]],
    ):
        with pytest.raises(ValueError):
            tracker.track(img, prior)


def test_bead_prior_accepts_float64_and_any_layout():
    img, a, t = make_bead()
    u8 = img.round().astype(np.uint8)
    prior = bead_prior(a, t, offset=6.0)
    base = vm.BeadTracker().track(u8, prior)
    wide = vm.BeadTracker().track(u8, prior.astype(np.float64))
    fortran = vm.BeadTracker().track(u8, np.asfortranarray(prior))
    # Every other row of a twice-as-long prior: a strided view of the same points.
    doubled = np.repeat(prior, 2, axis=0)[::2]
    assert not doubled.flags["C_CONTIGUOUS"]
    strided = vm.BeadTracker().track(u8, doubled)
    for other in (wide, fortran, strided):
        assert np.array_equal(other.centerline, base.centerline)


def test_bead_tracker_explain_returns_the_track_result_with_its_evidence():
    img, a, t = make_bead()
    u8 = img.round().astype(np.uint8)
    # A break in the bead, a few stations wide: those stations find no edge.
    u8[:, 150:170] = 40
    prior = bead_prior(a, t, offset=6.0)
    trace = vm.BeadTracker().explain(u8, prior)
    bead = vm.BeadTracker().track(u8, prior)

    r = trace.result
    assert isinstance(r, vm.TrackedBead)
    arrays = ("centerline", "normals", "offset", "width", "confidence", "center", "first", "second")
    for name in arrays:
        np.testing.assert_array_equal(getattr(r, name), getattr(bead, name), err_msg=name)
    for name in ("reject", "stop", "rejects", "support", "n_used", "width_mean"):
        assert getattr(r, name) == getattr(bead, name), name
    assert "no_edge" in r.reject and None in r.reject

    n = r.centerline.shape[0]
    assert len(trace.passes) == len(r.passes) > 1
    for p in trace.passes:
        for arr in (p.points, p.tangents, p.normals, p.windows, p.strip_starts, p.strip_ends):
            assert arr.shape == (n, 2) and arr.dtype == np.float32
        for arr in (p.observed, p.weights, p.corrections):
            assert arr.shape == (n,) and arr.dtype == np.float32
        assert len(p.reject) == n and len(p.calipers) == n
        assert all(isinstance(c, vm.CaliperTrace) for c in p.calipers)
        rejected = np.array([x is not None for x in p.reject])
        assert rejected.any() and not rejected.all()
        assert np.isnan(p.observed[rejected]).all() and not np.isnan(p.observed[~rejected]).any()
        assert (p.weights[rejected] == 0).all()
        # n = t.perp(), and each strip runs through its station along the normal.
        np.testing.assert_array_equal(p.normals[:, 0], -p.tangents[:, 1])
        mid = 0.5 * (p.strip_starts + p.strip_ends)
        assert np.abs(mid - p.points).max() < 1e-3
        assert np.all(p.windows[:, 0] < 0) and np.all(p.windows[:, 1] > 0)
    first = trace.passes[0]
    assert np.abs(first.corrections).max() == r.passes[0].solve.correction_max

    assert len(trace.measure) == n
    for i, st in enumerate(trace.measure):
        assert st.point == tuple(r.centerline[i]) and st.reject == r.reject[i]
        if st.reject is None:
            assert st.pair.width == r.width[i] and st.offset == r.offset[i]
            assert st.caliper.reject is None and len(st.caliper.edges) >= 2
        else:
            assert st.pair is None and st.offset is None and st.confidence is None
    gap = r.reject.index("no_edge")
    assert trace.measure[gap].caliper.reject == "no_edge"


def test_bead_tracker_explain_never_raises_on_a_missing_bead():
    flat = np.full((200, 240), 100, dtype=np.uint8)
    _, a, t = make_bead()
    trace = vm.BeadTracker().explain(flat, bead_prior(a, t, offset=0.0))
    assert trace.result.stop == "too_few_valid"
    [p] = trace.passes
    assert (p.weights == 0).all() and (p.corrections == 0).all() and np.isnan(p.observed).all()
    assert all(st.reject == "no_edge" for st in trace.measure)
    with pytest.raises(ValueError):
        vm.BeadTracker().explain(flat, np.zeros((1, 2), dtype=np.float32))


def make_capsule(w=240, h=200, half=15.0, half_len=60.0, sigma=1.0, bg=40.0, fg=180.0):
    """A light capsule through (120, 100) at 20 degrees: the points within `half` px of
    a segment `2 * half_len` px long, so both ends are half discs, blurred by `sigma` px
    (as an edge, exact on the straight walls and close on the ends). Returns the float
    image, the centre, the unit tangent and a function giving the signed distance of
    (N, 2) points from the outline."""
    import math

    t = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    a = np.array([120.0, 100.0])

    def sdf(p):
        q = np.asarray(p, dtype=np.float64) - a
        s = np.clip(q @ t, -half_len, half_len)
        return np.linalg.norm(q - np.outer(s, t), axis=1) - half

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d = sdf(np.stack([xx.ravel(), yy.ravel()], axis=1)).reshape(h, w)
    erf = np.vectorize(math.erf)
    img = bg + (fg - bg) * 0.5 * (1.0 + erf(-d / (sigma * math.sqrt(2.0))))
    return img, a, t, sdf


def test_bead_cap_config_mirrors_the_native_defaults():
    c = vm.BeadCapConfig()
    assert (c.sigma, c.saturation, c.reach) == (1.0, 10.0, 2.0)
    assert c.min_evidence == pytest.approx(0.3) and c.min_coverage == 0.5
    assert (c.tuning.rays, c.tuning.step_px, c.tuning.max_slope) == (61, 0.25, 8.0)
    assert vm.BeadConfig().ends is None
    assert vm.BeadConfig(ends=vm.BeadCapConfig(reach=3.0)).ends.reach == 3.0
    img, a, t = make_bead()
    bead = vm.BeadTracker().track(img.round().astype(np.uint8), bead_prior(a, t, offset=0.0))
    assert bead.ends is None
    trace = vm.BeadTracker().explain(img.round().astype(np.uint8), bead_prior(a, t, offset=0.0))
    assert trace.start_cap is None and trace.end_cap is None


def test_bead_tracker_measures_both_ends_of_a_capsule():
    img, a, t, sdf = make_capsule()
    u8 = img.round().astype(np.uint8)
    prior = bead_prior(a, t, offset=2.0, half_len=72.0, step=4.0)
    cfg = vm.BeadConfig(min_width=20.0, max_width=45.0, ends=vm.BeadCapConfig())
    bead = vm.BeadTracker(cfg).track(u8, prior)
    for end in (bead.ends.start, bead.ends.end):
        assert end.reject is None and end.station is not None
        assert bead.reject[end.station] is None
        cap = end.cap
        assert cap.rim.shape == (61, 2) and cap.rim.dtype == np.float32
        assert cap.rim_evidence.shape == (61,) and np.isfinite(cap.rim_evidence).all()
        assert cap.coverage == 1.0 and cap.evidence > 0.6
        assert np.abs(sdf(cap.rim)).max() < 0.5
        assert abs(np.hypot(*cap.outward) - 1.0) < 1e-5
    # The start faces back along the prior, the end forward.
    assert np.dot(bead.ends.start.cap.outward, t) < -0.99
    assert np.dot(bead.ends.end.cap.outward, t) > 0.99

    trace = vm.BeadTracker(cfg).explain(u8, prior)
    for traced, end in ((trace.start_cap, trace.result.ends.start),
                        (trace.end_cap, trace.result.ends.end)):
        assert traced.station == end.station and traced.rays == 61
        assert traced.response.shape == (61, traced.radii.shape[0])
        assert traced.evidence.shape == traced.response.shape
        assert traced.evidence.dtype == np.bool_
        assert np.array_equal(traced.cap.rim, end.cap.rim)


def test_bead_capper_measures_an_end_from_its_walls():
    img, a, t, sdf = make_capsule()
    n = np.array([-t[1], t[0]])
    b = a + 60.0 * t
    walls = (tuple(b - 15.0 * n), tuple(b + 15.0 * n))
    capper = vm.BeadCapper()
    assert capper.config.tuning.rays == 61
    cap = capper.measure(img.astype(np.float32), walls, tuple(t))
    assert np.abs(sdf(cap.rim)).max() < 0.3
    assert abs(cap.extent - 15.0) < 0.3 and abs(cap.half_chord - 15.0) < 1e-3
    # The same end through uint8 and a mask that keeps everything.
    u8 = img.round().astype(np.uint8)
    keep = np.ones_like(u8)
    masked = capper.measure(u8, walls, tuple(t), mask=keep)
    assert np.array_equal(masked.rim, capper.measure(u8, walls, tuple(t)).rim)

    flat = np.full((200, 240), 40, dtype=np.uint8)
    with pytest.raises(vm.BeadCapRejected) as e:
        capper.measure(flat, walls, tuple(t))
    assert e.value.args[0] == "weak"
    with pytest.raises(vm.BeadCapRejected) as e:
        capper.measure(u8, (walls[0], walls[0]), tuple(t))
    assert e.value.args[0] == "geometry"
    with pytest.raises(vm.BeadCapRejected) as e:
        capper.measure(u8, walls, tuple(t), polarity="dark")
    assert e.value.args[0] == "weak"
    # Walls in the middle of the capsule: the end lies 60 px on, past the search.
    middle = (tuple(a - 15.0 * n), tuple(a + 15.0 * n))
    with pytest.raises(vm.BeadCapRejected) as e:
        capper.measure(u8, middle, tuple(t))
    assert e.value.args[0] == "open"
    # The rim starts and ends on the walls' points.
    assert np.allclose(cap.rim[0], walls[0], atol=1e-4)
    assert np.allclose(cap.rim[-1], walls[1], atol=1e-4)
    with pytest.raises(ValueError):
        capper.measure(u8, walls, tuple(t), polarity="grey")
    with pytest.raises(ValueError):
        vm.BeadCapper(vm.BeadCapConfig(tuning=vm.BeadCapTuning(rays=2)))
    with pytest.raises(ValueError):
        vm.BeadCapper(vm.BeadCapConfig(tuning=vm.BeadCapTuning(rays=-1)))
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(ends=vm.BeadCapConfig(min_coverage=0.0)))
    with pytest.raises(ValueError):
        capper.config = vm.BeadCapConfig(reach=0.5)
    assert capper.config.reach == 2.0


def test_bead_coupling_mirrors_the_native_defaults():
    c = vm.BeadCoupling()
    assert (c.saturation, c.absent_level, c.switch_cost, c.bin_px) == (10.0, 4.0, 2.0, 0.5)
    assert (c.margin_tol_px, c.margin_quantile) == (5.0, 0.25)
    assert vm.BeadConfig().pairing is None
    assert vm.BeadConfig(pairing=vm.BeadCoupling(bin_px=1.0)).pairing.bin_px == 1.0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_bead_visibility(dtype):
    img, a, t = make_bead()
    image = img.round().astype(dtype)
    prior = bead_prior(a, t, offset=0.0)
    mask = np.ones(image.shape, dtype=np.uint8)
    stage = vm.BeadCaliper(derivative="continuous")
    tracker = vm.BeadTracker(vm.BeadConfig(track=stage, measure=stage, pairing=vm.BeadCoupling()))
    ref = tracker.track(image, prior)
    assert ref.support == 1.0
    assert np.array_equal(tracker.track(image, prior, mask=mask).width, ref.width)
    with pytest.raises(ValueError):
        tracker.explain(image, prior, mask=mask[1:])
    with pytest.raises(ValueError, match="continuous"):
        vm.BeadTracker().track(image, prior, mask=mask)
    mask.fill(0)
    assert tracker.track(image, prior, mask=mask).support == 0.0
    assert tracker.explain(image, prior, mask=mask).result.support == 0.0
    assert tracker.track(image, prior).support == 1.0


def test_coupled_pairing_tracks_and_reports_its_margins():
    img, a, t = make_bead()
    u8 = img.round().astype(np.uint8)
    prior = bead_prior(a, t, offset=6.0)
    tracker = vm.BeadTracker(vm.BeadConfig(pairing=vm.BeadCoupling()))
    bead = tracker.track(u8, prior)
    n = np.array([-t[1], t[0]])
    assert bead.support == 1.0
    assert np.abs((bead.centerline - a) @ n).max() < 0.05
    assert np.abs(bead.width - 40.0).max() < 0.1
    assert np.isfinite(bead.margin).all() and np.isnan(bead.wall).all()
    assert bead.wall_side == [None] * len(bead.reject)
    assert bead.path_margin is not None and bead.path_margin > 1.0
    assert bead.passes[0].path_margin is not None and bead.passes[0].path_evidence > 0.0
    # Per-station pairing reports no path.
    plain = vm.BeadTracker().track(u8, prior)
    assert plain.path_margin is None and np.isnan(plain.margin).all()
    assert plain.passes[0].path_margin is None

    trace = tracker.explain(u8, prior)
    assert np.array_equal(trace.result.margin, bead.margin)
    assert np.isfinite(trace.passes[0].margins).all()
    assert trace.measure[0].margin == bead.margin[0] and trace.measure[0].wall is None
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(min_margin=0.2, pairing=vm.BeadCoupling()))
    with pytest.raises(ValueError):
        vm.BeadTracker(vm.BeadConfig(pairing=vm.BeadCoupling(margin_quantile=0.0)))


def test_bead_caliper_to_measure_config_keeps_every_edge():
    cal = vm.BeadCaliper(threshold=7.0, sigma=1.5, step=0.5, off_image="reject")
    m = cal.to_measure_config()
    assert isinstance(m, vm.MeasureConfig)
    assert (m.select, m.polarity) == ("all", "any")
    assert (m.threshold, m.sigma, m.step, m.off_image) == (7.0, 1.5, 0.5, "reject")
    bad = vm.BeadCaliper()
    bad.border_mode = "mirror"
    with pytest.raises(ValueError):
        bad.to_measure_config()


def test_declarative_fit_circle_and_default_configs():
    img = make_disc(128, 128, 64.0, 64.0, 30.0)
    edgels = vm.detect_edges(img)
    assert len(edgels) > 20
    segments = vm.detect_line_segments(img)
    assert isinstance(segments, list)

    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False, dtype=np.float32)
    circle_pts = np.column_stack([20.0 + 12.0 * np.cos(theta), 15.0 + 12.0 * np.sin(theta)]).astype(
        np.float32
    )
    c_default = vm.fit_circle(circle_pts)
    assert c_default is not None
    assert abs(c_default.cx - 20.0) < 1e-3
    assert abs(c_default.cy - 15.0) < 1e-3
    assert abs(c_default.r - 12.0) < 1e-3
    assert vm.fit_circle(circle_pts, vm.FitConfig()) is not None

    line_pts = np.column_stack(
        [np.linspace(0.0, 10.0, 16, dtype=np.float32), np.full(16, 4.0, dtype=np.float32)]
    ).astype(np.float32)
    line = vm.fit_line(line_pts)
    assert line is not None and abs(line.dy) < 1e-4

    ellipse = vm.fit_ellipse(circle_pts)
    assert ellipse is not None


def test_filter_workspace_matches_free_functions():
    rng = np.random.default_rng(7)
    u8 = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
    f32 = u8.astype(np.float32)

    ws = vm.FilterWorkspace()
    for r in (1, 3, 2):
        assert np.array_equal(ws.box_mean(u8, r), vm.box_mean(u8, r))
    for order in (2, 6, 4):
        assert np.array_equal(ws.binomial(u8, order), vm.binomial(u8, order))
    for sigma in (1.5, 4.0, 2.0, 10.0):
        assert np.array_equal(ws.gaussian(f32, sigma), vm.gaussian(f32, sigma))
    for r in (0, 1, 5, 2):
        assert np.array_equal(ws.median(u8, r), vm.median(u8, r))
        assert np.array_equal(ws.erode_gray(u8, r), vm.erode_gray(u8, r))
        assert np.array_equal(ws.dilate_gray(u8, r), vm.dilate_gray(u8, r))
        assert np.array_equal(ws.open_gray(u8, r), vm.open_gray(u8, r))
        assert np.array_equal(ws.close_gray(u8, r), vm.close_gray(u8, r))
        assert np.array_equal(ws.morph_gradient(u8, r), vm.morph_gradient(u8, r))
        assert np.array_equal(ws.top_hat(u8, r), vm.top_hat(u8, r))
        assert np.array_equal(ws.black_hat(u8, r), vm.black_hat(u8, r))


def test_blob_features_circle_ellipse_and_rotated_rectangle():
    yy, xx = np.mgrid[:160, :160]

    # Analytic circle (R = 35)
    circle_img = (((xx - 78.0) ** 2 + (yy - 82.0) ** 2) <= 35.0**2).astype(np.uint8) * 255
    labels, n = vm.label_components(circle_img, 8)
    blobs = vm.blob_features(labels, n)
    assert len(blobs) == 1
    assert abs(blobs[0].circularity - 1.0) < 0.02
    assert abs(blobs[0].elongation - 1.0) < 0.02
    assert blobs[0].solidity > 0.98
    assert len(blobs[0].convex_hull) >= 8

    # Analytic rotated ellipse (a=45, b=18, theta=-28 deg)
    theta = np.deg2rad(-28.0)
    dx, dy = xx - 80.0, yy - 80.0
    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)
    ellipse_img = (((xr / 45.0) ** 2 + (yr / 18.0) ** 2) <= 1.0).astype(np.uint8) * 255
    labels, n = vm.label_components(ellipse_img, 8)
    eb = vm.Segmenter().blob_features(labels, n)[0]
    assert abs(eb.semi_major - 45.0) < 0.6
    assert abs(eb.semi_minor - 18.0) < 0.6
    assert abs(eb.orientation - theta) < 0.02

    # Analytic rotated rectangle (60 x 20 at 33 deg)
    theta_r = np.deg2rad(33.0)
    xr = dx * np.cos(theta_r) + dy * np.sin(theta_r)
    yr = -dx * np.sin(theta_r) + dy * np.cos(theta_r)
    rect_img = ((np.abs(xr) <= 30.0) & (np.abs(yr) <= 10.0)).astype(np.uint8) * 255
    labels, n = vm.label_components(rect_img, 8)
    rb = vm.blob_features(labels, n)[0]
    assert abs(rb.min_area_rect.width - 60.0) < 1.0
    assert abs(rb.min_area_rect.height - 20.0) < 1.0
    assert len(rb.min_area_rect.corners) == 4
    assert rb.rectangularity > 0.94


def test_boundaries_ring_island_and_clipping():
    mask = np.zeros((9, 12), dtype=np.uint8)
    mask[1:8, 1:8] = 255  # a 7x7 block ...
    mask[2:7, 2:7] = 0  # ... hollowed into a ring ...
    mask[4, 4] = 255  # ... with an island in the hole
    mask[3:6, 10:12] = 255  # and a block cut by the right border

    loops = vm.boundaries_of_mask(mask, 8)
    assert [(l.label, l.kind, l.parent) for l in loops] == [
        (1, "outer", None),
        (1, "hole", 0),
        (2, "outer", None),
        (3, "outer", None),
    ]
    # Exact areas: enclosed pixel counts, negative for the hole.
    assert [l.signed_area for l in loops] == [49.0, -25.0, 6.0, 1.0]
    # Half-pixel corners, clockwise on screen from the top-left one.
    assert loops[0].points.dtype == np.float32
    assert loops[0].points.tolist() == [[0.5, 0.5], [7.5, 0.5], [7.5, 7.5], [0.5, 7.5]]
    assert loops[1].points.tolist() == [[1.5, 1.5], [1.5, 6.5], [6.5, 6.5], [6.5, 1.5]]
    # Only the block at the right border is clipped, on its right-hand segment.
    assert [l.is_clipped for l in loops] == [False, False, True, False]
    assert loops[2].on_border.tolist() == [False, True, False, False]
    assert loops[2].points[1].tolist() == [11.5, 2.5]

    # The label-map entry point gives the same loops.
    labels, n = vm.label_components(mask, 8)
    again = vm.boundaries(labels, n, 8)
    assert len(again) == len(loops)
    for a, b in zip(again, loops):
        assert np.array_equal(a.points, b.points) and a.kind == b.kind

    # A diagonal contact: one loop under C8, two under C4.
    diag = np.zeros((4, 4), dtype=np.uint8)
    diag[1, 1] = diag[2, 2] = 1
    assert len(vm.boundaries_of_mask(diag)) == 1
    assert len(vm.boundaries_of_mask(diag, 4)) == 2
    with pytest.raises(ValueError):
        vm.boundaries_of_mask(diag, 6)


def test_iso_contours_disc_saddle_and_open_chain():
    yy, xx = np.mgrid[:48, :48].astype(np.float32)
    d = np.hypot(xx - 23.4, yy - 24.7)
    soft = np.clip(12.0 - d + 0.5, 0.0, 1.0).astype(np.float32)
    contours = vm.iso_contours(soft, 0.5)
    assert len(contours) == 1 and contours[0].closed
    pts = contours[0].points
    assert pts.dtype == np.float32 and pts.shape[1] == 2
    err = np.abs(np.hypot(pts[:, 0] - 23.4, pts[:, 1] - 24.7) - 12.0)
    assert err.max() < 0.1
    # Inside on the right: clockwise on screen, a positive shoelace area in image axes.
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert abs(area / (np.pi * 144.0) - 1.0) < 0.01

    # The same call takes uint8, and a contour cut by the image is an open chain.
    step = np.zeros((4, 6), dtype=np.uint8)
    step[:, 3:] = 200
    (chain,) = vm.iso_contours(step, 100.0)
    assert not chain.closed
    assert chain.points.tolist() == [[2.5, 3.0], [2.5, 2.0], [2.5, 1.0], [2.5, 0.0]]

    # Saddle: the mean of the four corners decides.
    saddle = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    joined = vm.iso_contours(saddle, 0.4)
    assert np.allclose(joined[0].points, [[0.6, 0.0], [1.0, 0.4]], atol=1e-6)
    split = vm.iso_contours(saddle, 0.6)
    assert np.allclose(split[0].points, [[0.4, 0.0], [0.0, 0.4]], atol=1e-6)

    bad = soft.copy()
    bad[3, 3] = np.nan
    with pytest.raises(ValueError):
        vm.iso_contours(bad, 0.5)


def test_contour_primitive_segmentation_and_rdp():
    # RDP keeps endpoints and collinear corners, simplifies straight runs.
    t = np.linspace(0.0, 20.0, 21, dtype=np.float32)
    pts_line = np.column_stack([t, np.zeros_like(t)])
    pts_l = np.vstack([pts_line, np.column_stack([np.full(20, 20.0, np.float32), np.arange(1, 21, dtype=np.float32)])])
    kept = vm.simplify_polyline_rdp(pts_l, 0.1)
    assert kept == [0, 20, 40]

    # Stadium contour (2 straight segments + 2 semicircles R = 20)
    r = 20.0
    hl = 30.0
    segs = []
    for k in range(40):
        u = k / 40.0
        segs.append((100.0 - hl + 2 * hl * u, 100.0 - r))
    for k in range(40):
        a = -np.pi * 0.5 + np.pi * (k / 40.0)
        segs.append((100.0 + hl + r * np.cos(a), 100.0 + r * np.sin(a)))
    for k in range(40):
        u = k / 40.0
        segs.append((100.0 + hl - 2 * hl * u, 100.0 + r))
    for k in range(40):
        a = np.pi * 0.5 + np.pi * (k / 40.0)
        segs.append((100.0 - hl + r * np.cos(a), 100.0 + r * np.sin(a)))
    stadium = np.array(segs, dtype=np.float32)

    prims = vm.segment_polyline(stadium, is_closed=True)
    lines = [p for p in prims if p.kind == "line"]
    arcs = [p for p in prims if p.kind == "arc"]
    assert len(lines) == 2 and len(arcs) == 2
    assert all(p.line is not None and p.circle is None for p in lines)
    assert all(p.circle is not None and abs(p.circle.r - r) < 0.5 for p in arcs)

    # End-to-end ContourGraph.segment_primitives on a binary circle
    yy, xx = np.mgrid[:96, :96]
    disc = (((xx - 48.0) ** 2 + (yy - 48.0) ** 2) <= 26.0**2).astype(np.uint8) * 200
    g = vm.build_contour_graph(disc, min_component_size=20)
    edge_prims = g.segment_primitives()
    assert len(edge_prims) >= 1
    assert any(p.kind == "arc" and abs(p.circle.r - 26.0) < 1.0 for p in edge_prims[0])


def test_laser_1d_edge_segmentation_and_raw_edgels_parity():
    # 1. Laser stripe extraction across rows and cols
    x = np.arange(64, dtype=np.float32)
    img = np.zeros((40, 64), dtype=np.uint8)
    for y in range(40):
        cx = 28.25 + 0.1 * y
        stripe = 220.0 * np.exp(-0.5 * ((x - cx) / 2.0) ** 2)
        img[y] = np.clip(stripe, 0, 255).astype(np.uint8)
    line = vm.extract_laser_line(img, vm.LaserExtractConfig(axis="rows", sigma=1.0))
    assert line.axis == "rows"
    pts = line.points()
    assert len(pts) >= 35
    errs = np.abs(pts[:, 0] - (28.25 + 0.1 * pts[:, 1]))
    assert np.median(errs) < 0.25

    col_cfg = vm.LaserExtractConfig(axis="cols", coarse="max")
    col_line = vm.LaserExtractor().extract_line(img.T.copy(), col_cfg, scan_range=(0, 40))
    assert col_line.axis == "cols"
    assert len(col_line.samples) == 40
    with pytest.raises(ValueError):
        vm.extract_laser_line(img, scan_range=(10, 999))

    # 2. Edge1DDetector & LevelCrossing1D
    sig = np.where(np.arange(32) >= 15, 200.0, 20.0).astype(np.float32)
    det1d = vm.Edge1DDetector()
    peaks = det1d.detect(sig, vm.Edge1DConfig(pos_thresh=10.0, neg_thresh=10.0, refine="gaussian"))
    assert len(peaks) == 1 and peaks[0].polarity == "rising"
    assert abs(peaks[0].x - 14.5) < 0.1
    assert len(det1d.response()) == 32
    assert len(det1d.smooth(sig)) == 32

    lc = vm.LevelCrossing1D()
    lo, hi = lc.end_levels(sig, 5)
    assert lo == pytest.approx(20.0) and hi == pytest.approx(200.0)
    assert lc.crossings(sig, 110.0, "rising")[0] == pytest.approx(14.5)
    le = lc.half_contrast(sig, 14.0, vm.HalfContrastConfig())
    assert le is not None and abs(le.x - 14.5) < 0.1

    # 3. adaptive_threshold, watershed, grow_regions, build_graph_from_edgels
    ath = vm.adaptive_threshold(img, radius=5, offset=10.0)
    assert ath.shape == img.shape and ath.dtype == np.uint8

    grad = np.zeros((32, 32), dtype=np.float32)
    grad[:, 16] = 100.0
    ws, n = vm.watershed(grad, [(4, 16), (28, 16)])
    assert n == 2 and ws[16, 4] == 1 and ws[16, 28] == 2
    assert np.any(ws[:, 16] == 0)
    for markers in ([(99, 0)], [(3, 3), (3, 3)]):
        with pytest.raises(ValueError, match="marker"):
            vm.watershed(grad, markers)

    yy, xx = np.mgrid[:64, :64]
    box = ((xx >= 16) & (xx <= 48) & (yy >= 16) & (yy <= 48)).astype(np.uint8) * 200
    edgels = vm.detect_edges(box)
    graph = vm.build_graph_from_edgels(64, 64, edgels, min_component_size=10)
    assert graph.num_edges >= 1
    regions, n = vm.grow_regions(graph, max_gap=2.0, min_area=20)
    assert regions.shape == box.shape and n == regions.max() >= 1


@pytest.mark.parametrize("sigma", [0.0, -1.0, float("nan"), float("inf"), 1e30])
def test_an_unusable_sigma_raises(sigma):
    img = np.zeros((8, 8), dtype=np.uint8)
    sig = np.zeros(8, dtype=np.float32)
    laser_cfg, edge_cfg = vm.LaserExtractConfig(), vm.Edge1DConfig()
    laser_cfg.sigma = edge_cfg.sigma = sigma
    for call in (
        lambda: vm.LaserExtractConfig(sigma=sigma),
        lambda: vm.extract_laser_line(img, laser_cfg),
        lambda: vm.Edge1DConfig(sigma=sigma),
        lambda: vm.Edge1DDetector().detect(sig, edge_cfg),
        lambda: vm.Edge1DDetector().smooth(sig, edge_cfg),
    ):
        with pytest.raises(ValueError, match="edge s"):
            call()


@pytest.mark.parametrize("setting", ["pos_thresh", "neg_thresh"])
def test_a_nan_edge_threshold_raises(setting):
    config = vm.Edge1DConfig()
    setattr(config, setting, float("nan"))
    for call in (
        lambda: vm.Edge1DConfig(**{setting: float("nan")}),
        lambda: vm.Edge1DDetector().detect(np.zeros(8, np.float32), config),
        lambda: vm.Edge1DDetector().smooth(np.zeros(8, np.float32), config),
    ):
        with pytest.raises(vm.ConfigError, match="NaN"):
            call()


def test_an_empty_signal_has_no_end_levels():
    with pytest.raises(ValueError, match="empty"):
        vm.LevelCrossing1D().end_levels(np.zeros(0, np.float32), 3)


@pytest.mark.parametrize(
    "setting, value",
    [
        ("prior_weight", float("nan")),
        ("prior_weight", float("inf")),
        ("prior_weight", -0.02),
        ("min_lead", float("nan")),
        ("min_lead", -1.0),
        ("max_jump_px", float("nan")),
        ("max_jump_px", -1.0),
        ("min_width", float("nan")),
        ("max_width", -1.0),
        ("min_score", float("nan")),
    ],
)
def test_an_unusable_laser_setting_raises(setting, value):
    img = np.zeros((8, 32), np.uint8)
    with pytest.raises(ValueError, match=setting):
        vm.extract_laser_line(img, vm.LaserExtractConfig(**{setting: value}))


def test_the_laser_extractor_takes_its_smoothing_from_the_config_only():
    with pytest.raises(TypeError):
        vm.LaserExtractor(1.0)
    assert not hasattr(vm.LaserExtractor(), "set_sigma")


def test_a_line_without_a_stripe_has_no_centre():
    img = np.zeros((2, 64), np.uint8)
    img[0, 30:34] = 200
    found, missing = vm.extract_laser_line(img, vm.LaserExtractConfig()).samples
    assert found.valid and abs(found.center - 31.5) < 0.05
    assert not missing.valid and missing.scan_i == 1
    values = [missing.center, missing.width, missing.score, missing.left, missing.right]
    assert values == [None] * 5
    assert repr(missing) == "LaserSample(scan_i=1, valid=False)"


def test_the_laser_settings_suit_every_pixel_type():
    rng = np.random.default_rng(1)
    x = np.arange(200)
    grey = 20 + 12 * np.exp(-0.5 * ((x - 60) / 1.5) ** 2) + rng.normal(0, 1, (100, 200))
    images = [
        np.round(grey).astype(np.uint8),
        np.round(grey * 200).astype(np.uint16),
        (grey / 255).astype(np.float32),
    ]
    for img in images:
        points = vm.extract_laser_line(img, vm.LaserExtractConfig()).points()
        assert len(points) >= 98, img.dtype
        assert np.abs(points[:, 0] - 60).max() < 1.5, img.dtype
    # Without the gate noise passes where there is no stripe.
    noise = rng.normal(100, 2, (100, 200)).astype(np.float32)
    found = [
        len(vm.extract_laser_line(noise, vm.LaserExtractConfig(min_lead=g)).points())
        for g in (vm.LaserExtractConfig().min_lead, 3.0)
    ]
    assert found[0] > 50 and found[1] < 3
    # One side of a bright area and a peak of noise are not a stripe.
    noise[:, :90] += 40
    assert len(vm.extract_laser_line(noise, vm.LaserExtractConfig(min_lead=3.0)).points()) < 3


@pytest.mark.parametrize("bad", [float("nan"), -1.0])
def test_settings_of_edges_and_regions_without_a_meaning_raise(bad):
    img = np.zeros((16, 16), np.uint8)
    graph = vm.build_contour_graph(img)
    points = np.zeros((9, 2), np.float32)
    signal = np.zeros(40, np.float32)
    edge_cfg = vm.Edge2DConfig(low_thresh=bad)
    for call in (
        lambda: vm.Edge2DDetector(edge_cfg),
        lambda: vm.Edge2DDetector().set_config(edge_cfg),
        lambda: vm.detect_edges(img, edge_cfg),
        lambda: vm.build_contour_graph(img, edge_cfg),
        lambda: vm.grow_regions(graph, max_gap=bad),
        lambda: vm.segment_polyline(points, config=vm.ContourSegmentConfig(max_line_dev=bad)),
        lambda: graph.segment_primitives(vm.ContourSegmentConfig(smooth_sigma=bad)),
        lambda: vm.LevelCrossing1D().half_contrast(
            signal, 20.0, vm.HalfContrastConfig(tol=bad)),
    ):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(ValueError, match="offset"):
        vm.adaptive_threshold(img, offset=float("nan"))


def test_the_segmenter_has_the_defaults_of_the_functions():
    img = np.random.default_rng(3).integers(0, 255, (40, 50), dtype=np.uint8)
    seg = vm.Segmenter()
    mask = vm.adaptive_threshold(img)
    assert np.array_equal(mask, vm.adaptive_threshold(img, radius=15, offset=0.0))
    assert np.array_equal(mask, seg.adaptive_threshold(img))
    labels, n = vm.label_components(mask)
    own, m = seg.label_components(mask)
    assert n == m and np.array_equal(labels, own)
    assert repr(vm.component_stats(labels, n)) == repr(seg.component_stats(labels, n))


def test_connectivity_is_4_or_8_everywhere():
    img = np.zeros((16, 16), np.uint8)
    for connectivity in (4, 8):
        assert vm.build_contour_graph(img, connectivity=connectivity).num_edges == 0
        assert vm.build_graph_from_edgels(16, 16, [], connectivity=connectivity).num_edges == 0
    for call in (
        lambda: vm.build_contour_graph(img, connectivity=6),
        lambda: vm.build_graph_from_edgels(16, 16, [], connectivity=6),
        lambda: vm.label_components(img, 6),
    ):
        with pytest.raises(ValueError, match="4 or 8"):
            call()
    with pytest.raises(TypeError):
        vm.build_contour_graph(img, connectivity="c8")


def test_a_repr_prints_python_values():
    assert "low_thresh=None, high_thresh=8.0" in repr(vm.Edge2DConfig(high_thresh=8.0))
    assert "angle_margin=0.5" in repr(vm.LogPolarScaleConfig(angle_margin=0.5))
    ring = np.zeros((9, 9), np.uint8)
    ring[2:7, 2:7] = 1
    ring[4, 4] = 0
    outer, hole = (repr(loop) for loop in vm.boundaries_of_mask(ring))
    assert "parent=None" in outer and "is_clipped=False" in outer and "parent=0" in hole


def test_extreme_laser_and_edge_windows_do_not_panic():
    big = 2**64 - 1
    x = np.arange(64, dtype=np.float32)
    row = 200.0 * np.exp(-0.5 * ((x - 30.25) / 1.5) ** 2)
    img = np.tile(row.astype(np.float32), (20, 1))
    cfg = vm.LaserExtractConfig(axis="cols", roi_half_width=big, smoothing_half_window=big)
    pts = vm.extract_laser_line(img.T.copy(), cfg).points()
    assert np.abs(pts[:, 1] - 30.25).max() < 0.05

    centroid = vm.Edge1DConfig(refine="centroid", centroid_radius=big, pos_thresh=5.0)
    rising = [p for p in vm.Edge1DDetector().detect(row, centroid) if p.polarity == "rising"]
    assert len(rising) == 1 and 27.0 < rising[0].x < 30.0
    with pytest.raises(ValueError):
        vm.Edge1DConfig(smooth_radius=big)


def test_presmooth_modes_in_lsd_and_shape_model():
    yy, xx = np.mgrid[:64, :64]
    img = np.where((xx - 32) ** 2 + (yy - 32) ** 2 <= 18**2, 200, 30).astype(np.uint8)
    for mode in ("none", "binomial121", "binomial5", "binomial7", "binomial_order:8"):
        segs = vm.detect_line_segments(img, vm.LsdConfig(pre_smooth=mode))
        assert isinstance(segs, list)
        model = vm.ShapeModel(
            img,
            roi=(8.0, 8.0, 48.0, 48.0),
            config=vm.ShapeModelConfig(pre_smooth=mode),
        )
        assert model.num_levels >= 1
    with pytest.raises(ValueError):
        vm.detect_line_segments(img, vm.LsdConfig(pre_smooth="binomial_order:3"))
    with pytest.raises(ValueError):
        vm.ShapeModel(
            img,
            roi=(8.0, 8.0, 48.0, 48.0),
            config=vm.ShapeModelConfig(pre_smooth="unknown_filter"),
        )


def test_contrast_resolve_for_and_contour_graph_metadata():
    yy, xx = np.mgrid[:64, :64]
    img = np.where((xx - 32) ** 2 + (yy - 32) ** 2 <= 18**2, 220, 20).astype(np.uint8)
    thresh = vm.Contrast.fraction_of_range(0.1).resolve_for(img)
    assert thresh > 0.0
    edgels = [e for e in vm.detect_edges(img) if e.strength >= thresh]
    graph = vm.build_graph_from_edgels(64, 64, edgels, record_strengths=True)
    polylines = graph.polylines()
    lengths = graph.edge_lengths()
    scores = graph.edge_scores()
    loops = graph.edge_is_loops()
    assert len(polylines) == len(lengths) == len(scores) == len(loops) == graph.num_edges
    assert len(polylines) >= 1
    assert any(s > 0.0 for s in scores)
    assert any(loops)


# ---------------------------------------------------------------------------
# curve: planar curve geometry
# ---------------------------------------------------------------------------


def _circle_points(cx, cy, r, n):
    a = 2.0 * np.pi * np.arange(n) / n
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def test_curve_measures_a_closed_polygon():
    square = np.array([[0, 0], [40, 0], [40, 20], [0, 20], [0, 0]], dtype=np.float32)
    curve = vm.Curve(square, closed=True)
    assert curve.closed and len(curve) == 4, "the closing repeat is dropped"
    assert curve.points.dtype == np.float32 and curve.points.shape == (4, 2)
    assert curve.length == 120.0
    assert curve.signed_area() == 800.0
    np.testing.assert_array_equal(curve.arc_lengths(), [0.0, 40.0, 60.0, 100.0])

    mid = curve.at(50.0)
    assert (mid.s, mid.point, mid.tangent, mid.normal) == (
        50.0,
        (40.0, 10.0),
        (0.0, 1.0),
        (-1.0, 0.0),
    )
    assert curve.at(170.0).point == mid.point, "a closed curve wraps"

    back = curve.reversed()
    assert back.signed_area() == -800.0
    np.testing.assert_array_equal(back.points[0], curve.points[0])

    opened = vm.Curve(square)
    assert not opened.closed and len(opened) == 5
    assert opened.signed_area() is None
    assert opened.at(-1.0) is None and opened.at(121.0) is None


def test_curve_frames_on_a_circle():
    curve = vm.Curve(_circle_points(100.0, 80.0, 50.0, 360), closed=True)  # float64 in
    frames = curve.frames(4.0)
    assert frames.tangents.shape == (360, 2) and frames.normals.shape == (360, 2)
    assert frames.curvature.shape == (360,) and frames.curvature.dtype == np.float32
    inward = np.array([100.0, 80.0]) - curve.points
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    np.testing.assert_allclose(frames.normals, inward, atol=1e-4)
    np.testing.assert_allclose(frames.curvature, 1.0 / 50.0, atol=2e-5)

    even = curve.resample_count(40)
    assert even.closed and len(even) == 40
    assert len(curve.resample(curve.length / 25.0)) == 25
    with pytest.raises(ValueError, match="window"):
        curve.frames(0.0)
    with pytest.raises(ValueError, match="spacing"):
        curve.resample(-1.0)


def test_curve_nearest_reports_side_and_ambiguity():
    curve = vm.Curve(_circle_points(64.0, 64.0, 40.0, 180), closed=True)
    inside = curve.nearest((84.0, 64.0), 1.0)
    assert inside.side == "positive" and not inside.ambiguous
    assert abs(inside.distance - 20.0) < 0.01
    assert inside.signed_distance == inside.distance
    outside = curve.nearest((64.0, 109.0), 1.0)
    assert outside.side == "negative"
    assert abs(outside.signed_distance + 5.0) < 0.01
    assert curve.nearest((64.0, 64.0), 0.01).ambiguous, "the centre is as near to every point"

    hairpin = vm.Curve(np.array([[0, 0], [100, 0], [100, 10], [0, 10]], dtype=np.float32))
    mid = hairpin.nearest((40.0, 5.0), 0.0)
    assert (mid.s, mid.point, mid.distance, mid.ambiguous) == (40.0, (40.0, 0.0), 5.0, True)
    assert not hairpin.nearest((40.0, 4.5), 0.5).ambiguous
    with pytest.raises(ValueError, match="tolerance"):
        hairpin.nearest((1.0, 1.0), -1.0)


def test_curve_rejects_what_is_not_a_curve():
    with pytest.raises(ValueError, match="insufficient data"):
        vm.Curve(np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="zero length"):
        vm.Curve(np.ones((4, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        vm.Curve(np.array([[0.0, 0.0], [np.nan, 1.0]]))
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        vm.Curve(np.zeros((4, 3), dtype=np.float32))


def test_curve_to_plane_gives_metric_geometry():
    camera = _identity_camera()
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = 1000.0  # 1000 mm above the plane at fx = 1000: 1 px is 1 mm
    pose[:3, :3] = [[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]
    plane_mm = _circle_points(5.0, -3.0, 60.0, 240)
    pixels = vm.plane_to_pixel(camera, pose, plane_mm.astype(np.float32))
    curve = vm.Curve(pixels, closed=True).to_plane(camera, pose, vm.Plane3.xy())
    assert curve.closed and len(curve) == 240
    np.testing.assert_allclose(curve.points, plane_mm, atol=2e-3)
    np.testing.assert_allclose(curve.frames(8.0).curvature, 1.0 / 60.0, atol=2e-4)

    edge_on = vm.Plane3((0.0, 0.0, 1.0), 500.0)
    with pytest.raises(ValueError, match="does not map"):
        vm.Curve(pixels).to_plane(camera, np.eye(4), edge_on)


def test_curve_offset_of_a_concave_polygon_is_exact():
    ell = np.array(
        [[0, 0], [40, 0], [40, 20], [20, 20], [20, 40], [0, 40]], dtype=np.float32
    )
    curve = vm.Curve(ell, closed=True)
    inner = curve.offset(2.0, join="miter", miter_limit=2.0)
    assert inner.closed and inner.is_valid() and inner.defects == []
    np.testing.assert_array_equal(
        inner.points, [[2, 2], [38, 2], [38, 18], [18, 18], [18, 38], [2, 38]]
    )
    np.testing.assert_array_equal(inner.source_s, [0, 40, 60, 80, 100, 120])
    assert inner.valid.dtype == np.bool_ and inner.valid.all() and len(inner.valid) == 6

    outer = curve.offset(-2.0, join="round", max_angle=np.radians(10.0))
    arc = outer.points[outer.source_s == 0.0]
    assert len(arc) == 10, "a right angle in 10-degree chords"
    np.testing.assert_allclose(np.linalg.norm(arc, axis=1), 2.0, atol=1e-6)
    assert len(curve.offset(0.0)) == 6

    with pytest.raises(ValueError, match="join"):
        curve.offset(1.0, join="bevel")
    with pytest.raises(ValueError, match="miter limit"):
        curve.offset(1.0, join="miter", miter_limit=0.5)
    with pytest.raises(ValueError, match="finite"):
        curve.offset(float("nan"))


def test_curve_offset_reports_folds_collapse_and_valid_pieces():
    circle = vm.Curve(_circle_points(0.0, 0.0, 50.0, 360), closed=True)
    gone = circle.offset(60.0)
    assert not gone.valid.any()
    (collapse,) = gone.defects
    assert (collapse.kind, collapse.start, collapse.end) == ("collapse", 0, 0)
    assert collapse.s_end == pytest.approx(circle.length)
    assert gone.valid_pieces() == []

    # A 4-wide slot offset outwards by 3: its walls' offsets cross, its bottom's folds.
    slot = np.array(
        [[0, 0], [60, 0], [60, 60], [32, 60], [32, 40], [28, 40], [28, 60], [0, 60]],
        dtype=np.float32,
    )
    folded = vm.Curve(slot, closed=True).offset(-3.0)
    (fold,) = folded.defects
    assert fold.kind == "fold" and (fold.s_start, fold.s_end) == (148.0, 192.0)
    (piece,) = folded.valid_pieces()
    assert not piece.closed and piece.is_valid() and len(piece) == len(piece.source_s)

    # Past the end of an open hook, a stretch without a fold.
    hook = vm.Curve(np.array([[0, 0], [20, 0], [20, 10], [10, 10], [10, 1]], dtype=np.float32))
    crossed = hook.offset(3.0)
    assert [d.kind for d in crossed.defects] == ["self_intersection"] * 2
    assert (crossed.defects[0].s_start, crossed.defects[0].s_end) == (7.0, 13.0)
    assert "defects=2" in repr(crossed)


def _step_image(x_edge=99.5, w=200, h=160):
    """A vertical step: 200 left of `x_edge`, 40 right of it, area-sampled."""
    cover = np.clip(np.arange(w) + 0.5 - x_edge, 0.0, 1.0)
    return np.tile(np.round(200.0 - 160.0 * cover).astype(np.uint8), (h, 1))


def _step_prior(x=103.0):
    return np.array([[x, 20.0], [x, 140.0]], dtype=np.float32)


def test_edge_track_config_mirrors_the_native_defaults():
    with pytest.raises(TypeError):
        vm.EdgeTrackConfig()  # the polarity has no default
    with pytest.raises(TypeError):
        vm.EdgeTracker()
    cfg = vm.EdgeTrackConfig("any")
    assert (cfg.polarity, cfg.selection) == ("any", "coupled")
    assert (cfg.spacing, cfg.max_offset, cfg.saturation) == (4.0, 10.0, 10.0)
    assert (cfg.expected.offset, cfg.expected.width, cfg.expected.weight) == (0.0, 7.0, 1.0)
    assert vm.EdgeTrackConfig("rising", expected=None).expected is None
    assert cfg.caliper.derivative == "continuous" and cfg.caliper.half_width == 1.0
    assert (cfg.coupling.absent_level, cfg.coupling.switch_cost) == (4.0, 2.0)
    assert cfg.tuning.loss == "huber" and cfg.tuning.max_gap is None


def test_edge_tracker_follows_a_step():
    # The prior runs down the image, so +n points to -x: the scan goes from the dark
    # side to the bright one.
    img = _step_image()
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig(polarity="rising"))
    edge = tracker.track(img, _step_prior())
    n = len(edge.station_reject)
    assert n == 31 and edge.curve.shape == (n, 2) and edge.curve.dtype == np.float32
    np.testing.assert_allclose(edge.curve[:, 0], 99.5, atol=0.05)
    assert edge.observed.all() and edge.support == 1.0 and edge.reject is None
    np.testing.assert_allclose(edge.edge[:, 0], 99.5, atol=0.05)
    np.testing.assert_allclose(edge.offset, 3.5, atol=0.05)
    np.testing.assert_allclose(edge.normals, [[-1.0, 0.0]] * n, atol=1e-6)
    assert edge.residual_max < 0.05 and edge.rejects == {}
    # The other polarity is not there: a result, not an exception.
    falling = vm.EdgeTracker(vm.EdgeTrackConfig(polarity="falling")).track(img, _step_prior())
    assert not falling.observed.any() and falling.reject == "too_few_observed"
    assert np.isnan(falling.offset).all() and falling.margin is None
    # Pixel types and float64 priors.
    wide = tracker.track(img.astype(np.float32), _step_prior().astype(np.float64))
    np.testing.assert_allclose(wide.curve, edge.curve, atol=1e-3)


def test_edge_tracker_mask_and_selection():
    img = _step_image()
    mask = np.full(img.shape, 255, dtype=np.uint8)
    mask[60:100, :] = 0
    for selection in ("coupled", "independent"):
        cfg = vm.EdgeTrackConfig(polarity="rising", selection=selection)
        edge = vm.EdgeTracker(cfg).track(img, _step_prior(), mask=mask)
        ys = edge.points[:, 1]
        inside = (ys > 64) & (ys < 96)
        assert inside.sum() >= 7 and not edge.observed[inside].any()
        assert all(r == "masked" for r, m in zip(edge.station_reject, inside) if m)
        assert edge.rejects["masked"] >= inside.sum()
        assert edge.longest_gap >= 28.0
        # Bridged, on the edge, and never observed.
        np.testing.assert_allclose(edge.curve[:, 0], 99.5, atol=0.05)
        assert np.isnan(edge.edge[inside]).all()
    limited = vm.EdgeTrackConfig(polarity="rising", tuning=vm.EdgeTrackTuning(max_gap=10.0))
    assert vm.EdgeTracker(limited).track(img, _step_prior(), mask=mask).reject == "gap_too_long"


def test_edge_tracker_explain_returns_the_track_result_with_its_evidence():
    img = _step_image()
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig(polarity="rising"))
    edge = tracker.track(img, _step_prior())
    trace = tracker.explain(img, _step_prior())
    np.testing.assert_array_equal(trace.result.curve, edge.curve)
    np.testing.assert_array_equal(trace.result.offset, edge.offset)
    n = len(edge.station_reject)
    assert trace.windows.shape == (n, 2) and len(trace.calipers) == n
    np.testing.assert_allclose(trace.windows, [[-10.0, 10.0]] * n)
    assert trace.strip_starts[0, 0] > trace.strip_ends[0, 0]  # scans along -x
    assert len(trace.calipers[0].edges) >= 1


def test_edge_tracker_follows_a_closed_prior_round():
    # A bright disc; the prior runs clockwise on screen, so +n points into it and the
    # scan rises.
    yy, xx = np.mgrid[0:200, 0:220]
    d = np.hypot(xx - 108.4, yy - 99.7) - 60.0
    img = np.round(40.0 + 160.0 * np.clip(0.5 - d, 0.0, 1.0)).astype(np.uint8)
    prior = _circle_points(108.4, 99.7, 63.0, 96).astype(np.float32)
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig(polarity="rising"))
    edge = tracker.track(img, prior, closed=True)
    n = len(edge.station_reject)
    # One station per interval, none repeated at the seam.
    assert edge.closed and n == 99 and edge.curve.shape == (n, 2)
    radius = np.hypot(edge.curve[:, 0] - 108.4, edge.curve[:, 1] - 99.7)
    np.testing.assert_allclose(radius, 60.0, atol=0.08)
    assert edge.observed.all() and edge.longest_gap == 0.0 and edge.reject is None
    np.testing.assert_allclose(np.linalg.norm(edge.points[0] - edge.points[-1]), 4.0, atol=0.1)
    # Another start vertex, the same curve; a repeated closing point is dropped.
    turned = np.vstack([np.roll(prior, -37, axis=0), prior[37:38]])
    again = tracker.track(img, turned, closed=True)
    assert len(again.station_reject) == n
    r2 = np.hypot(again.curve[:, 0] - 108.4, again.curve[:, 1] - 99.7)
    np.testing.assert_allclose(r2, 60.0, atol=0.08)
    # The same points as an open prior: one more station, and an open curve.
    opened = tracker.track(img, prior)
    assert not opened.closed and len(opened.station_reject) == 99
    trace = tracker.explain(img, prior, closed=True)
    np.testing.assert_array_equal(trace.result.curve, edge.curve)
    assert trace.result.closed
    with pytest.raises(ValueError):
        tracker.track(img, prior[:2], closed=True)


def test_edge_tracker_rejects_bad_arguments():
    img = _step_image()
    with pytest.raises(ValueError, match="polarity"):
        vm.EdgeTrackConfig(polarity="light")
    with pytest.raises(ValueError, match="selection"):
        vm.EdgeTrackConfig("any", selection="both")
    with pytest.raises(ValueError, match="spacing"):
        vm.EdgeTracker(vm.EdgeTrackConfig("any", spacing=0.0))
    with pytest.raises(ValueError, match="irls_iters"):
        vm.EdgeTracker(vm.EdgeTrackConfig("any", tuning=vm.EdgeTrackTuning(irls_iters=0)))
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig("any"))
    bad = vm.EdgeTrackConfig("any")
    bad.max_offset = -1.0
    with pytest.raises(ValueError, match="max_offset"):
        tracker.config = bad
    assert tracker.config.max_offset == 10.0
    with pytest.raises(ValueError):
        tracker.track(img, np.zeros((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        tracker.track(img, np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        tracker.track(img, _step_prior(), mask=np.zeros((10, 10), dtype=np.uint8))
