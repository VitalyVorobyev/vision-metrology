"""Shape models, correlation, registration and the rig through the bindings."""

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import ROI, bracket, canon, disc
from vision_metrology import experimental

NAN, INF = float("nan"), float("inf")


def ranged(dtype, img):
    """The image over a range of its own for each pixel type."""
    return (img.astype(float) * {np.uint8: 1, np.uint16: 200, np.float32: 1 / 255}[dtype]).astype(dtype)


DTYPES = pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])


# ---------------------------------------------------------------------------
# Shape models
# ---------------------------------------------------------------------------


def search(scene, model, **config):
    return vm.ShapeMatcher(vm.ShapeSearchConfig(**config)).find(scene, model)


def test_a_shape_model_reports_its_structure(tmp_path):
    model = vm.ShapeModel(bracket(), ROI)
    assert model.num_levels == len(model.point_counts) >= 2
    infos = [model.level_info(i) for i in range(model.num_levels)]
    assert [i.points for i in infos] == model.point_counts and model.level_info(9) is None
    assert infos[0].radius > infos[1].radius > 0 and 0 < infos[0].angle_step < infos[1].angle_step
    assert infos[0].scale_step > 0 and model.teach_point_count >= model.point_counts[0]
    assert model.reference_points() == [(p[0], p[1]) for p in model.reference_geometry(0)]
    held = model.constraint
    assert 20 < held.position <= model.point_counts[0] and held.angle > 4 and held.scale > 4
    assert model.resample_at(0.5).level_info(0).radius == pytest.approx(infos[0].radius / 2, rel=0.1)
    with pytest.raises(vm.ConfigError):
        model.resample_at(0.0)
    edge = np.full((120, 160), 60, np.uint8)
    edge[:, 80:] = 180
    loose = vm.ShapeModel(edge, (30.0, 20.0, 100.0, 80.0)).constraint
    assert loose.position < 0.1 and abs(loose.weakest_direction) == pytest.approx(np.pi / 2, abs=0.02)

    model.save(str(tmp_path / "part.model"))
    back = vm.ShapeModel.load(str(tmp_path / "part.model"))
    scene = bracket(cx=115.0, cy=70.0)
    assert canon(search(scene, back)) == canon(search(scene, model))
    (tmp_path / "bad.model").write_text("not a shape model at all")
    with pytest.raises(ValueError):
        vm.ShapeModel.load(str(tmp_path / "bad.model"))


def test_what_a_model_is_made_of():
    """The mask keeps one arm of the bracket; the reference angle turns the model frame only."""
    mask = np.zeros((160, 200), np.uint8)
    mask[80:122, 58:100] = 255
    for made in (vm.ShapeModel(bracket(), ROI, None, mask), vm.ShapeModel(bracket(), (58, 80, 42, 42))):
        assert all(57 <= x <= 101 and 79 <= y <= 123 for x, y in made.reference_points())
    with pytest.raises(ValueError):
        vm.ShapeModel(bracket(), ROI, mask=mask[1:])
    plain, turned = (vm.ShapeModel(bracket(), ROI, vm.ShapeModelConfig(
        reference_angle=a, origin=(90.0, 70.0), max_points=60)) for a in (0.0, 0.6))
    assert plain.origin == (90.0, 70.0) and 30 < plain.point_counts[0] <= 60
    assert (plain.reference_angle, turned.reference_angle) == (0.0, pytest.approx(0.6))
    a, b = (np.array(m.model_geometry(0))[:, :2] - m.origin for m in (plain, turned))
    c, s = np.cos(0.6), np.sin(0.6)
    np.testing.assert_allclose(b, a @ [[c, -s], [s, c]], atol=1e-3)
    np.testing.assert_allclose(turned.reference_geometry(0), plain.reference_geometry(0), atol=1e-3)
    fewer = vm.ShapeModelConfig(max_levels=1, min_contrast=vm.Contrast.raw(1e6))
    with pytest.raises(ValueError):
        vm.ShapeModel(bracket(), ROI, fewer)
    assert vm.ShapeModel(bracket(), ROI, vm.ShapeModelConfig(max_levels=1)).num_levels == 1
    for roi, error in ((0.0, 0.0, 0.0, 10.0), vm.ConfigError), ((1e3, 1e3, 20.0, 20.0), ValueError):
        with pytest.raises(error):
            vm.ShapeModel(bracket(), roi)


@DTYPES
def test_a_match_says_where_the_part_is(dtype):
    contrast = vm.Contrast.fraction_of_range(0.1)  # which every pixel type can share
    taught = vm.ShapeModelConfig(min_contrast=contrast)
    model = vm.ShapeModel(ranged(dtype, bracket()), ROI, taught)
    scene = ranged(dtype, bracket(cx=115.0, cy=70.0, angle=0.6))
    config = vm.ShapeSearchConfig(min_score=0.6, refinement="least_squares", min_contrast=contrast)
    matcher = vm.ShapeMatcher(config)
    (m,) = matcher.find(scene, model)
    assert (m.angle, m.scale) == (pytest.approx(0.6, abs=2e-3), pytest.approx(1, abs=2e-3))
    assert 0.9 < m.score <= 1 and m.support > 20 and m.level == 0 and matcher.truncated is False
    assert m.constraint.position == pytest.approx(model.constraint.position, rel=0.1)
    matrix = np.array(m.matrix(model.origin))
    np.testing.assert_allclose(matrix @ [100, 80, 1], [115, 70], atol=0.1)
    np.testing.assert_allclose(matrix @ [*model.origin, 1], [m.x, m.y], atol=1e-3)
    (again,) = vm.find_shape_model(scene, ranged(dtype, bracket()), ROI, taught, config)
    assert canon(again) == canon(m)


def test_the_searched_image_comes_first():
    """The order of 0.5 is an error that names the argument, and all others go by name."""
    frame, small = bracket(), bracket()[40:80, 60:110]
    template, model = vm.CorrTemplate(small, (0.0, 0.0, 50.0, 40.0)), vm.ShapeModel(frame, ROI)
    assert vm.find(frame, template=template, config=vm.CorrConfig()).x == pytest.approx(84.5, abs=0.1)
    for old, name in (
        (lambda: vm.find(template, frame), "template"),
        (lambda: vm.find_topk(template, frame, 2), "template"),
        (lambda: vm.estimate_scale_moments(model, frame, ROI), "model"),
        (lambda: vm.estimate_scale_logpolar(model, frame, (100.0, 80.0)), "model"),
        (lambda: vm.find_scale_invariant_roi(model, frame, ROI), "model"),
        (lambda: vm.find_scale_invariant_center(model, frame, (100.0, 80.0)), "model"),
        (lambda: vm.find_shape_model(frame, ROI, frame), "roi|model_image"),
    ):
        with pytest.raises(TypeError, match=f"argument '({name})'"):
            old()


def test_a_search_keeps_to_its_settings():
    model = vm.ShapeModel(bracket(), ROI)
    scene = np.maximum(bracket(320, 240, 90.0, 90.0), bracket(320, 240, 230.0, 150.0))
    both = search(scene, model, min_score=0.6, max_matches=5)
    assert len(both) == 2 and len(search(scene, model, min_score=0.6)) == 1
    (left,) = search(scene, model, min_score=0.6, max_matches=5, roi=(40.0, 40.0, 100.0, 90.0))
    assert np.hypot(left.x - 90, left.y - 90) < 20
    for settings in (dict(angle_range=(1.6, 2.6)), dict(scale_range=(0.7, 0.8)),
                     dict(min_contrast=vm.Contrast.raw(1e6))):
        assert search(scene, model, min_score=0.6, **settings) == []
    assert min(m.score for m in search(bracket(), model, min_score=None, max_matches=None)) < 0.5
    refined, coarse = (search(bracket(angle=0.02), model, refinement=r)[0].angle
                       for r in ("least_squares", "none"))
    assert abs(refined - 0.02) < 1e-3 < abs(coarse - 0.02)

    inverted = 250 - bracket()
    assert search(inverted, model, min_score=0.6) == []
    either = vm.ShapeModel(bracket(), ROI, vm.ShapeModelConfig(polarity="ignore_global"))
    assert search(inverted, either, min_score=0.6)[0].score > 0.85
    for bad in (dict(roi=(0, 0, -5, 5)), dict(scale_range=(-2.0, -1.0)),
                dict(min_score=0.6, tuning=vm.ShapeSearchTuning(proposal_min_score=0.8))):
        with pytest.raises(vm.ConfigError):
            search(scene, model, **bad)
    # An open end is no limit, until a search needs one.
    config = vm.ShapeModelConfig(angle_min=-INF, angle_max=INF, scale_max=INF)
    endless = vm.ShapeModel(bracket(), ROI, config)
    with pytest.raises(vm.ConfigError):
        search(bracket(), endless)
    assert search(bracket(), endless, angle_range=(-0.1, 0.1), scale_range=(1.0, 1.0))


def test_a_match_is_cut_out_upright():
    model = vm.ShapeModel(bracket(), ROI)
    scene = bracket(cx=115.0, cy=70.0, angle=0.17)
    (m,) = search(scene, model, refinement="least_squares")
    spec = vm.CropSpec((60.0, 40.0, 80.0, 60.0), 1.5)
    assert (spec.output_size, spec.px_per_unit, spec.normalize_scale) == ((120, 90), 1.5, True)
    crops = [f(spec).apply_with_mask(img, border_mode="constant") for f, img in
             ((model.reference_frame_map, bracket()), (m.model_frame_map, scene))]
    (want, _), (got, mask) = crops
    assert got.shape == mask.shape == (90, 120) and (mask == 255).mean() > 0.8
    assert want[15, 30] == pytest.approx(bracket()[50, 80], abs=2)
    assert np.abs(got[mask > 0].astype(float) - want[mask > 0]).mean() < 5
    (bigger,) = search(bracket(), model.resample_at(0.9), scale_range=(1.0, 1.2), refinement="least_squares")
    unit, found = (np.linalg.det(np.array(bigger.model_frame_pose(vm.CropSpec(ROI, 1.0, k)))[:, :2])
                   for k in (True, False))
    assert unit == pytest.approx(1, abs=1e-5) and found == pytest.approx(bigger.scale**2, abs=1e-3)
    # The last asks for 800 000 x 800 000 pixels.
    for rect, px_per_unit in [(ROI, INF), (ROI, NAN), (ROI, 0.0), ((0.0, 0.0, 400.0, 400.0), 2000.0)]:
        bad = vm.CropSpec(rect, px_per_unit)
        for call in (m.model_frame_map, model.reference_frame_map, lambda s: s.output_size):
            with pytest.raises(vm.ConfigError, match="crop"):
                call(bad)


def test_scale_estimates():
    model = vm.ShapeModel(disc(30.0), (30.0, 50.0, 80.0, 80.0))
    scene, roi, centre = disc(45.0), (15.0, 35.0, 110.0, 110.0), (70.0, 90.0)
    bright = vm.MomentScaleConfig(polarity="bright_on_dark")
    config = vm.ScaleInvariantConfig(bright, search=vm.ShapeSearchConfig(refinement="least_squares"))
    for estimate, find in [
        (vm.estimate_scale_moments(scene, model, roi, bright),
         vm.find_scale_invariant_roi(scene, model, roi, config)),
        (vm.estimate_scale_logpolar(scene, model, centre),
         vm.find_scale_invariant_center(scene, model, centre, config)),
    ]:
        assert (estimate.scale, estimate.angle) == (pytest.approx(1.5, abs=0.15), None)
        (m,) = find
        assert (m.scale, m.x, m.y) == pytest.approx((1.5, 70, 90), abs=0.02)
    turned = vm.estimate_scale_logpolar(
        bracket(angle=0.2),
        vm.ShapeModel(bracket(), ROI, vm.ShapeModelConfig(origin=(100.0, 80.0))), (100.0, 80.0),
        vm.LogPolarScaleConfig(scale_search=(0.8, 1.25), angle_margin=0.5))
    assert turned.angle == pytest.approx(0.2, abs=0.05) and turned.score > 0
    flat = np.full_like(scene, 128)
    assert vm.estimate_scale_moments(flat, model, roi) is None
    assert vm.estimate_scale_logpolar(flat, model, centre) is None
    assert vm.find_scale_invariant_roi(flat, model, roi) == []
    assert vm.find_scale_invariant_center(flat, model, centre) == []
    with pytest.raises(ValueError):
        vm.estimate_scale_moments(scene, model, (10_000.0, 10_000.0, 50.0, 50.0), bright)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------


def waves(dx=0.0, dy=0.0, angle=0.0, scale=1.0, shape=(97, 161), phase=0.0):
    """A texture around the middle of the image, moved by `(dx, dy)`, turned and scaled."""
    y, x = np.mgrid[: shape[0], : shape[1]].astype(float)
    cx, cy = shape[1] // 2, shape[0] // 2
    u, v = x - cx - dx, y - cy - dy
    c, s = np.cos(angle) / scale, np.sin(angle) / scale
    x, y = c * u + s * v + cx + phase, c * v - s * u + cy
    return (100 + 25 * np.sin(x * 0.17 + y * 0.13) + 20 * np.cos(x * 0.08 - y * 0.21)
            + 15 * np.sin(x * 0.31 + y * 0.07) + 10 * np.cos(x * 0.03 + y * 0.39)).astype(np.float32)


@DTYPES
def test_correlation_finds_the_template(dtype):
    frame = ranged(dtype, waves())
    template = vm.CorrTemplate(frame, (50.0, 30.0, 41.0, 37.0))
    assert (template.width, template.height, template.is_rotated) == (41, 37, True)
    assert np.dtype(dtype).name in repr(template)
    moved = ranged(dtype, waves(5, -3))
    m = vm.find(moved, template, vm.CorrConfig(rotation=True, min_score=0.9))
    assert (m.x, m.y, m.angle) == pytest.approx((75.0, 45.0, 0.0), abs=0.1)
    assert m.fixed and m.covariance.shape == (3, 3) and 0.9 < m.score <= 1.0
    several = vm.find_topk(moved, template, 3)
    assert several[0].x == pytest.approx(75, abs=0.1) and len(several) == 3
    assert [n.score for n in several] == sorted((n.score for n in several), reverse=True)
    for other in {np.uint8, np.uint16, np.float32} - {dtype}:
        with pytest.raises(ValueError, match=f"template, which is {np.dtype(dtype).name}"):
            vm.find(moved.astype(other), template)


def test_correlation_settings_and_errors():
    frame, rect = waves(), (50.0, 30.0, 40.0, 40.0)
    straight = vm.CorrTemplate(frame, rect, vm.CorrTemplateConfig(rotation=False))
    assert not straight.is_rotated
    elsewhere = waves(angle=1.5, scale=0.4)
    assert vm.find(elsewhere, straight, vm.CorrConfig(min_score=0.99)) is None
    assert vm.find_topk(elsewhere, straight, 5, vm.CorrConfig(min_score=0.99)) == []
    assert vm.find(frame, straight, vm.CorrConfig(metric="ssd")).score == pytest.approx(0, abs=1e-3)
    holed = frame.copy()
    holed[3, 7] = NAN
    for call, error, match in [
        (lambda: vm.find(frame, straight, vm.CorrConfig(rotation=True)), ValueError, "rotation"),
        (lambda: vm.find(holed, straight), ValueError, "NaN"),
        (lambda: vm.find(frame, straight, vm.CorrConfig(metric="ssd", min_score=0.1)), vm.ConfigError, None),
        (lambda: vm.find_topk(frame, straight, 5, vm.CorrConfig(min_score=1.5)), vm.ConfigError, None),
        (lambda: vm.CorrSearchTuning(4), TypeError, None),
    ]:
        with pytest.raises(error, match=match):
            call()
    lk = vm.Refine.lucas_kanade(iters=4)
    assert ("iters=4" in repr(lk), "none" in repr(vm.Refine.none())) == (True, True)


@DTYPES
def test_a_displacement(dtype):
    prev, moved = (ranged(dtype, waves(*d)) for d in ((0, 0), (2.4, -1.8)))
    window = (45.0, 25.0, 70.0, 50.0)
    d = vm.displacement(prev, moved, vm.DisplacementConfig(window, refine=vm.Refine.lucas_kanade(5)))
    assert (d.dx, d.dy) == pytest.approx((2.4, -1.8), abs=0.05)
    assert d.status == "accepted" and d.score > 0.9 and d.covariance.shape == (2, 2)
    with pytest.raises(ValueError, match="same dtype"):
        vm.displacement(prev, moved.astype(np.uint16 if dtype != np.uint16 else np.uint8),
                        vm.DisplacementConfig(window))


def test_a_displacement_says_why_it_has_no_answer():
    prev, window = waves(), (45.0, 25.0, 70.0, 50.0)

    def moved(image, *args, **config):
        return vm.displacement(prev, image, vm.DisplacementConfig(*(args or (window,)), **config))

    beyond = moved(waves(5.0, 1.0), search=(3, 9))
    assert (beyond.status, beyond.dx) == ("search_boundary", 3.0)
    assert moved(waves(1.0, 5.0), search=(3, 9)).status == "accepted"
    poor = moved(waves(angle=1.5, scale=0.4), min_score=0.99)
    assert poor.status == "low_score" and poor.score < 0.99 and poor.dx is not None
    flat = moved(np.full_like(prev, 90))
    assert (flat.status, flat.dx, flat.dy, flat.score, flat.covariance) == ("low_texture", *[None] * 4)
    assert moved(waves(-5.5), (4.0, 30.0, 40.0, 40.0)).status == "image_edge"
    with pytest.raises(vm.ConfigError):
        moved(prev, min_score=1.5)


def test_an_edge_does_not_fix_the_position():
    y, x = np.mgrid[:96, :96]
    u = (x - 48) * np.cos(0.4) + (y - 48) * np.sin(0.4)
    noise = np.random.default_rng(3).normal(size=(2, 96, 96))
    prev, curr = (np.rint(128 + 40 * np.tanh((u - s) / 1.2) + n).astype(np.uint8)
                  for s, n in zip((0.0, 0.7), noise))
    window = (32.0, 32.0, 32.0, 32.0)
    d = vm.displacement(prev, curr, vm.DisplacementConfig(window))
    m = vm.find(curr, vm.CorrTemplate(prev, window, vm.CorrTemplateConfig(rotation=False)))
    assert (d.status, m.fixed) == ("not_fixed", False) and "fixed=False" in repr(m)
    assert not m.covariance[2].any()
    for c in (d.covariance, m.covariance[:2, :2]):
        loose = np.linalg.eigh(c)[1][:, 1]
        assert abs(loose @ [-np.sin(0.4), np.cos(0.4)]) > 0.99


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@DTYPES
def test_registration(dtype):
    """Both estimators under a mask; the current image is brighter by a gain and an offset."""
    mask = np.ones((97, 161), np.uint8)
    mask[20:45, 30:100] = 0
    prev, curr = waves().astype(dtype), (1.3 * waves(1.2, -0.4) + 17).astype(dtype)
    f = vm.TranslationEstimator().estimate(
        prev, curr, prediction=(1.0, 0.0), previous_mask=mask, current_mask=mask)
    assert f.status == "accepted" and f.shift == pytest.approx((1.2, -0.4), abs=0.1)
    assert (f.gain, f.offset) == (pytest.approx(1 / 1.3, abs=0.02), pytest.approx(-17 / 1.3, abs=2))
    assert f.support > 400 and f.score > 0.9 > f.margin > 0.02 and f.regions >= 2
    assert 0 < f.residual_rms < f.residual_max and len(f.covariance) == 3
    assert f.region_error < 0.5 and 0 <= f.region_chi2 <= vm.RegionCheck().max_chi2

    curr = (1.3 * waves(18.7, -0.3, 0.03, 1.02) + 17).astype(dtype)
    guess = experimental.SimilarityEstimator().estimate(
        prev, curr, prediction=(18.2, -2.1, 0.02, 1.01),
        previous_mask=mask, current_mask=mask)
    tx, ty, angle, scale = guess.transform
    assert guess.status == "accepted"
    assert (angle, scale) == (pytest.approx(0.03, abs=1e-3), pytest.approx(1.02, abs=1e-3))
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    assert (c * 80 - s * 48 + tx, s * 80 + c * 48 + ty) == pytest.approx((98.7, 47.7), abs=0.1)
    assert (guess.gain, guess.offset) == (pytest.approx(1 / 1.3, abs=0.02), pytest.approx(-17 / 1.3, abs=2))
    covariance = np.asarray(guess.covariance)
    assert covariance.shape == (4, 4) and np.linalg.eigvalsh(covariance).min() > -1e-9
    assert guess.support > 400 and guess.regions >= 2 and guess.region_error < 0.5
    assert 0 <= guess.region_chi2 <= vm.RegionCheck().max_chi2
    assert guess.score > 0.9 > guess.margin > 0.02 and 0 < guess.residual_rms < guess.residual_max


@pytest.mark.parametrize("estimator, config, bad_guesses", [
    (vm.TranslationEstimator, vm.TranslationConfig(search_radius=1), [(NAN, 0)]),
    (experimental.SimilarityEstimator, experimental.SimilarityConfig(max_angle=0.005),
     [(0, 0, 0, 0), (0, 0, 0, -1), (NAN, 0, 0, 1)]),
], ids=["translation", "similarity"])
def test_registration_that_fails(estimator, config, bad_guesses):
    a, b = waves(), waves(4.0, 0.0, 0.02)
    e, none = estimator(), np.zeros(a.shape, np.uint8)
    assert e.estimate(0 * a, 0 * a).status == "low_texture"
    for masks in (dict(previous_mask=none), dict(current_mask=none)):
        assert e.estimate(a, b, **masks).status == "insufficient_support"
    assert estimator(config).estimate(a, b).status == "search_boundary"
    for args in [dict(prediction=p) for p in bad_guesses] + [dict(current_mask=none[1:])]:
        with pytest.raises(ValueError):
            e.estimate(a, b, **args)
    with pytest.raises(ValueError):
        e.estimate(a, b.astype(np.uint8))


def test_the_region_check_sees_a_rotation():
    a, b = waves(shape=(97, 320)), waves(1.2, 0.5, 0.01, shape=(97, 320))
    config = vm.TranslationConfig(min_margin=0)
    f = vm.TranslationEstimator(config).estimate(a, b)
    assert f.status == "model_mismatch" and f.region_chi2 > config.region_check.max_chi2
    config.region_check = None
    f = vm.TranslationEstimator(config).estimate(a, b)
    assert (f.region_chi2, f.region_error) == (None, None)


# ---------------------------------------------------------------------------
# The rig
# ---------------------------------------------------------------------------

STEP, TURN = (0.4, 0.05), 2e-4


def rig(steps, sigma=0.0):
    """Three affine views 120 degrees apart, 20 px/mm, of a part that moves by `STEP` and
    `TURN` between frames."""
    middle, hs, d = np.array([640.0, 512.0]), [], np.zeros((steps, 3, 2))
    for v, a in enumerate(2 * np.pi * np.arange(3) / 3):
        c, s = np.cos(a), np.sin(a)
        h = np.eye(3)
        h[:2, :2] = 20 * np.array([[c, -s], [s, c]])
        h[:2, 2] = middle - h[:2, :2] @ [30 * c, 30 * s]
        point = np.array([30 * c, 30 * s])
        moved = [[np.cos(TURN), -np.sin(TURN)], [np.sin(TURN), np.cos(TURN)]] @ point + STEP
        d[:, v] = h[:2, :2] @ (moved - point)
        hs.append(h)
    d += sigma * np.random.default_rng(1).standard_normal(d.shape)
    var = max(sigma, 1e-3) ** 2
    return dict(plane_to_image=np.array(hs), d_px=d, covariance=np.tile([var, 0, var], (steps, 3, 1)),
                centroid=np.tile(middle, (steps, 3, 1)), accepted=np.ones((steps, 3), bool))


def test_a_trajectory_and_its_provenance():
    views = rig(20)
    views["d_px"][5] = NAN  # nothing measured
    views["accepted"][10, 1:] = False  # one view
    views["d_px"][15, 2] += [3.0, -1.0]  # a gross view
    traj = vm.RigPoseEstimator().estimate(**views)
    assert traj.poses.shape == (21, 3) and traj.covariances.shape == (21, 3, 3)
    assert (traj.steps[0], traj.steps[6], traj.steps[11]) == ("anchor", "bridged", "single_view")
    assert (traj.views_used[6], traj.views_used[11]) == (0, 1)
    assert (traj.measured, traj.single_view, traj.bridged) == (18, 1, 1)
    assert traj.view_outcomes[5] == ["missing"] * 3 and traj.view_outcomes[15][2] == "rejected"
    assert traj.view_outcomes[10] == ["used", "not_accepted", "not_accepted"]
    assert traj.view_weights.shape == (20, 3) and traj.view_levers_mm.shape == (20, 3, 2)
    assert np.isnan(traj.view_levers_mm[5]).all()
    at = 2 * np.pi * np.arange(3) / 3
    np.testing.assert_allclose(
        traj.view_levers_mm[0], 30 * np.stack([np.cos(at), np.sin(at)], axis=1), atol=0.5)
    inc = np.delete(traj.increments[1:], [5, 10], axis=0)
    np.testing.assert_allclose(inc, np.tile([*STEP, TURN], (18, 1)), atol=1e-3)
    assert np.isnan(traj.residual_rms_mm[0]) and traj.residual_median_mm < 1e-3
    limited = vm.RigPoseConfig(anchor=(1.0, 2.0, 0.5), rotation_hold="zero", tukey_c=None)
    held = vm.RigPoseEstimator(limited).estimate(**views)
    assert held.poses[0].tolist() == [1.0, 2.0, 0.5] and held.increments[11, 2] == 0.0
    assert held.view_outcomes[15][2] == "used"
    for bad in (dict(plane_to_image=views["plane_to_image"][:2]),
                dict(covariance=views["covariance"][:, :, :2])):
        with pytest.raises(ValueError):
            vm.RigPoseEstimator().estimate(**{**views, **bad})


def test_smoothing_and_the_path_length():
    est, views = vm.RigPoseEstimator(), rig(100, sigma=0.1)
    traj = est.estimate(**views)
    noise = vm.MotionNoise(translation_mm=1e-3, rotation_rad=1e-5)
    smoothed = est.smooth(traj, vm.RigSmootherConfig(motion_noise=noise))
    assert smoothed.poses.shape == (101, 3) and smoothed.gated_count == sum(smoothed.gated)
    of_views = traj.view_residuals_mm
    np.testing.assert_allclose(traj.residual_max_mm[1:], of_views.max(axis=1), rtol=1e-5)
    np.testing.assert_allclose(
        traj.residual_rms_mm[1:], np.sqrt((of_views**2).mean(axis=1)), rtol=1e-5)
    raw, less = (np.abs(t.increments[1:, 0] - 0.4).mean() for t in (traj, smoothed))
    assert less < raw / 2
    assert traj.path_length_ratio((0.0, 0.0), traj.poses[:, :2].copy()) == pytest.approx(1)
    assert smoothed.path_length_ratio((0.0, 0.0), np.zeros((101, 2))) is None

    true = 100 * float(np.hypot(*STEP))
    encoder = vm.Measured(true, 0.001 * true)
    ratio = traj.scale_ratio((0.0, 0.0), encoder)
    assert abs(ratio.value - 1) < 4 * ratio.sigma < 0.02
    # A plane height that is wrong by 1 % scales every view alike.
    scaled = dict(views, plane_to_image=views["plane_to_image"] @ np.diag([1 / 1.01, 1 / 1.01, 1]))
    assert est.estimate(**scaled).scale_ratio((0.0, 0.0), encoder).value == pytest.approx(
        1.01 * ratio.value, abs=1e-3)
    assert traj.scale_ratio((0.0, 0.0), vm.Measured(true)).sigma is None
    assert traj.scale_ratio((0.0, 0.0), vm.Measured(0.0, 0.0)) is None
    views["d_px"][50:54] = NAN  # four frames in a row leave the scale unchecked
    assert est.estimate(**views).scale_ratio((0.0, 0.0), encoder) is None
    with pytest.raises(ValueError):
        traj.scale_ratio((0.0, 0.0), vm.Measured(-1.0, 0.0))
