"""What every class and function shares: the stub states the runtime's defaults, a `repr`
builds the object again, a bad setting is refused by its name, and threads and forks work."""

import ast
import inspect
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import (
    RECT, ROI, arc_points, ribbon_image, bracket, canon, estimate, learned, polyline, rig_inputs,
    section, step_image, stripe, stubbed, texture,
)
from vision_metrology import experimental

# Every class of the package by name.
CLASSES = {**dict(inspect.getmembers(experimental, inspect.isclass)),
           **dict(inspect.getmembers(vm, inspect.isclass))}
NAN, INF = float("nan"), float("inf")


# ---------------------------------------------------------------------------
# Defaults of the stubs
# ---------------------------------------------------------------------------


def stubbed_defaults():
    """`(name, runtime callable, parameter names, {parameter: default})` of every callable."""
    for module, name, fn, _ in stubbed():
        if any(ast.unparse(d) == "property" or ast.unparse(d).endswith(".setter")
               for d in fn.decorator_list):
            continue
        obj = module
        for part in name.removesuffix(".__init__").split("."):
            obj = getattr(obj, part)
        a = fn.args
        names = [p.arg for p in a.posonlyargs + a.args]
        given = dict(zip(names[len(names) - len(a.defaults):], a.defaults))
        given.update((k.arg, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None)
        names += [k.arg for k in a.kwonlyargs]
        yield name, obj, [n for n in names if n not in ("self", "cls")], given


def setting(factory, *args):
    """The attribute that a constructor stored for its one keyword argument, or by default."""
    def call(wanted, **k):
        return getattr(factory(*args, **k), wanted)
    return call


def on_metrology_model(method):
    def call(_, **k):
        model = vm.MetrologyModel()
        model.add(vm.MetrologyObject(vm.MetrologyShape.line((30.0, 20.0), (30.0, 90.0))))
        image = () if method == "layout" else (bracket(),)
        out = getattr(model, method)(*image, 0.0, 0.0, **k)
        return out[0].result if method == "explain" else out
    return call


# PyO3 prints a default that is not a simple literal as `...`, which neither a comparison nor
# `stubtest` can read: these pass the stubbed value. `stubtest-allowlist.txt` names them too.
UNPRINTED = {
    "Curve.offset": lambda _, **k: vm.Curve(polyline()).offset(3.0, **k).points,
    "Locate.half_contrast": setting(vm.Locate.half_contrast),
    "MetrologyModel.apply": on_metrology_model("apply"),
    "MetrologyModel.explain": on_metrology_model("explain"),
    "MetrologyModel.layout": on_metrology_model("layout"),
    "EdgeTrackConfig.__init__": setting(vm.EdgeTrackConfig, "rising"),
    "DisplacementConfig.__init__": setting(vm.DisplacementConfig, (4.0, 4.0, 40.0, 40.0)),
    **{f"{c}.__init__": setting(CLASSES[c]) for c in [
        "TranslationConfig", "InspectConfig", "ProfileSampler", "RegionCheck", "RigPoseConfig",
        "RigSmootherConfig"]},
}


def test_stub_defaults_are_those_of_the_runtime():
    unprinted = set()
    for name, obj, names, given in stubbed_defaults():
        runtime = inspect.signature(obj).parameters
        for arg in names:
            default = runtime[arg].default
            assert (arg in given) == (default is not inspect.Parameter.empty), f"{name}({arg})"
            if arg not in given:
                continue
            value = eval(ast.unparse(given[arg]), dict(CLASSES))
            if default is not ...:
                assert (value, type(value)) == (default, type(default)), f"{name}({arg})"
            elif value is not ...:
                call = UNPRINTED[name]
                assert canon(call(arg, **{arg: value})) == canon(call(arg)), f"{name}({arg})"
                unprinted.add(name)
    assert unprinted == set(UNPRINTED), "a call that is no longer needed"


def test_defaults_that_are_none_in_the_signature():
    """A config takes its defaults from the library; the stub says `None` and its docstring
    the number. One value of each class that the signature cannot show."""
    image = np.full((9, 9), 5, np.uint8)
    seg = vm.Segmenter()
    assert np.array_equal(vm.adaptive_threshold(image), seg.adaptive_threshold(image))
    for got, want in [
        (vm.RibbonConfig().max_width, 80.0), (vm.RibbonConfig().track.max_offset, 15.0),
        (vm.RibbonConfig().measure.max_offset, 3.0), (vm.RibbonCaliper().max_offset, 15.0),
        (vm.RibbonCapConfig().reach, 2.0), (vm.RibbonCoupling().bin_px, 0.5),
        (vm.CorrTemplateConfig().rotation, True), (vm.CorrConfig().metric, "zncc"),
        (vm.LogPolarScaleConfig().scale_search, pytest.approx((0.4, 2.5))),
        (vm.MomentScaleConfig().polarity, "dark_on_bright"), (vm.FitConfig().loss, "none"),
        (vm.ShapeSearchConfig().max_matches, 1), (vm.ShapeSearchConfig().min_score, 0.5),
    ]:
        assert got == want


def test_experimental_names_say_so():
    """`scale`, `profile`, `metric::rig` and the offsets, wherever the stubs name them."""
    text = (Path(vm.__file__).parent / "__init__.pyi").read_text()
    nodes = [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    marked = {n.name for n in nodes if "Experimental: may change in any minor release." in (ast.get_docstring(n) or "")}
    assert marked == set("""
        estimate_scale_moments estimate_scale_logpolar find_scale_invariant_roi find_scale_invariant_center
        ScaleEstimate MomentScaleConfig LogPolarScaleConfig ScaleInvariantConfig
        Profile ProfileFrame PieceConfig LinePiece CirclePiece Extremum Area step Step corner Corner seam Seam Sheet
        HeightGrid HeightMap plane_step PlaneStep offset OffsetCurve OffsetDefect
        RigPoseEstimator RigPoseConfig RigPoseTuning RigSmootherConfig RigTrajectory RigSmoothed MotionNoise
    """.split())


def test_similarity_is_experimental_only():
    for name in experimental.__all__:
        assert not hasattr(vm, name) and hasattr(experimental, name)


# ---------------------------------------------------------------------------
# A repr is the call that builds the object
# ---------------------------------------------------------------------------


def config_objects():
    """One of every class that a caller sets values on, found by its name."""
    arguments = {
        "DisplacementConfig": [(0, 0, 9, 9)],
        "EdgeTrackConfig": ["rising"],
        "EdgeExpectation": [2.0],
        "MetrologyObject": [vm.MetrologyShape.circle((0.0, 0.0), 5.0, (0.0, 1.0))],
        "CropSpec": [(0.1, 0.2, 9.3, 9.0), 1.2345678, False],
        "PlaneGrid": [(0.0, 0.0), 0.1, 9, 9],
    }
    made_by = {"Locate": vm.Locate.half_contrast, "Refine": vm.Refine.lucas_kanade}
    pattern = "Config$|Tuning$|Coupling$|^(Ribbon|Edge)Caliper$|^RegionCheck$|Noise$"
    for name, cls in CLASSES.items():
        if name in made_by:
            yield name, made_by[name]()
        elif name in arguments or re.search(pattern, name):
            yield name, cls(*arguments.get(name, []))


# A name that some string field of a config accepts.
NAMES = """none independent smooth_then_central first falling dark bright_on_dark huber previous
    zero cols max reflect101 constant continuous reject miter ssd aligned least_squares
    binomial121 gaussian strongest single box nearest_to_expected sobel scharr parabolic
    tukey""".split()


def fields(config):
    return [f for f in dir(config) if not f.startswith("_") and not callable(getattr(config, f))]


def same(a, b):
    """Whether two values are equal, a config by its fields."""
    if type(a) is not type(b):
        return False
    if type(a) not in CLASSES.values() or not fields(a):
        return a == b
    return all(same(getattr(a, f), getattr(b, f)) for f in fields(a))


def other_values(value):
    """Values to put in place of `value`; the first that the class takes is used."""
    if value is None:
        return [3, 0.123456789, (0.5, 1.5), (0.0, 1.0, 9.0, 9.0), vm.RibbonCapConfig(sigma=0.7),
                vm.RibbonCoupling(bin_px=0.3), vm.EdgeExpectation(2.0)]
    by_type = {
        bool: lambda: [not value],
        int: lambda: [value + 1],
        float: lambda: [value * 0.987654321 + 1.234567e-7],
        str: lambda: [n for n in NAMES if n != value],
        tuple: lambda: [tuple(v + 1 if isinstance(v, int) else v + 0.123456789 for v in value)],
        list: lambda: [["rising", "either"]],
        vm.Contrast: lambda: [make(0.123456789) for make in (
            vm.Contrast.raw, vm.Contrast.gray_levels, vm.Contrast.fraction_of_range)],
        vm.Refine: lambda: [vm.Refine.lucas_kanade(7), vm.Refine.none()],
        vm.Locate: lambda: [vm.Locate.midpoint_crossing(5, 0.123456789),
                            vm.Locate.gradient_peak("centroid", 4)],
        vm.MetrologyShape: lambda: [vm.MetrologyShape.line((0.1, 0.2), (30.3, 0.4))],
    }
    return by_type.get(type(value), lambda: [changed(value)[0]])()


def changed(config):
    """`config` with every field moved off its value, and the fields that could not be."""
    stuck = []
    for field in fields(config):
        before = getattr(config, field)
        for value in other_values(before):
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
        # These have no setters, and `sequence` belongs to one value of `select`, as
        # `search_half_width` does to one of `coarse`.
        fixed = name in ("CropSpec", "Locate", "Refine")
        bound = [("MeasureConfig", "sequence"), ("LaserExtractConfig", "search_half_width")]
        stuck = [f for f in stuck if not fixed and (name, f) not in bound]
        wrong += [f"{name}.{f}: {config!r}" for f in stuck]
        for field in fields(config):
            try:
                setattr(config, field, None)
            except (TypeError, AttributeError):
                continue
            wrong += [] if evaluates(config) else [f"{name}.{field}=None: {config!r}"]
    assert {"ShapeModelConfig", "CorrConfig", "RibbonCapConfig", "RigPoseTuning", "MotionNoise",
            "SimilarityConfig", "LaserExtractConfig"} <= seen
    assert not wrong, "\n".join(wrong)
    assert evaluates(vm.MeasureConfig(select="in_order", sequence=["rising", "either"]))
    assert evaluates(vm.LaserExtractConfig(search_half_width=8))


def test_a_repr_keeps_every_value():
    assert "tol=1e-6" in repr(vm.FitConfig(tol=1e-6))
    for value in (INF, -INF, NAN):
        text = repr(vm.CorrConfig(min_score=value))
        assert eval(text, dict(CLASSES)).min_score == pytest.approx(value, nan_ok=True)
    for value in (
        vm.Measured(1.5, 0.25), vm.Tolerance(None, 2.0), vm.Limit(1.5, 2.5),
        vm.MeasuredPoint(1.0, 2.0, np.eye(2)), vm.HeightGrid((1.0, 2.0), (3.0, 4.0), 5, 6),
        vm.MetrologyShape.rectangle((1.0, 2.0), (3.0, 4.0), 0.5),
        vm.MetrologyShape.slot((1.0, 2.0), 3.0, 4.0),
        vm.MetrologyShape.ellipse((1.0, 2.0), (3.0, 4.0)),
    ):
        assert repr(eval(repr(value), {**CLASSES, "array": np.array})) == repr(value)


# ---------------------------------------------------------------------------
# A bad setting is a `ConfigError` that names it
# ---------------------------------------------------------------------------


def shape_search(config):
    return vm.ShapeMatcher(config).find(bracket(), vm.ShapeModel(bracket(), ROI))


def correlate(template=None, search=None):
    return vm.find(bracket(), vm.CorrTemplate(bracket(), RECT, template), search)


def track_ribbon(**k):
    return vm.RibbonTracker(vm.RibbonConfig(**k)).track(*ribbon_image())


def track_edge(config):
    return vm.EdgeTracker(config).track(step_image(), np.array([[103, 20], [103, 140.0]]))


def edge_config(**k):
    return vm.EdgeTrackConfig("any", **k)


def register(**k):
    return vm.TranslationEstimator(vm.TranslationConfig(**k)).estimate(texture(), texture())


def smooth_rig(config):
    return vm.RigPoseEstimator().smooth(estimate(**rig_inputs()), config)


# Class -> a call that uses the config.
USED_BY = {
    "RibbonCaliper": lambda c: track_ribbon(track=c),
    "RibbonCapConfig": lambda c: track_ribbon(ends=c),
    "RibbonCapTuning": lambda c: track_ribbon(ends=vm.RibbonCapConfig(tuning=c)),
    "RibbonConfig": lambda c: vm.RibbonTracker(c).track(*ribbon_image()),
    "RibbonCoupling": lambda c: track_ribbon(pairing=c),
    "RibbonTuning": lambda c: track_ribbon(tuning=c),
    "ContourSegmentConfig": lambda c: vm.segment_polyline(polyline(), config=c),
    "CorrConfig": lambda c: correlate(search=c),
    "CorrSearchTuning": lambda c: correlate(search=vm.CorrConfig(tuning=c)),
    "CorrTemplateConfig": lambda c: correlate(c),
    "CorrTemplateTuning": lambda c: correlate(vm.CorrTemplateConfig(tuning=c)),
    "DisplacementConfig": lambda c: vm.displacement(bracket(), bracket(), c),
    "Edge1DConfig": lambda c: vm.Edge1DDetector().detect(np.zeros(40, np.float32), c),
    "Edge2DConfig": lambda c: vm.detect_edges(bracket(), c),
    "EdgeCaliper": lambda c: track_edge(edge_config(caliper=c)),
    "EdgeCoupling": lambda c: track_edge(edge_config(coupling=c)),
    "EdgeExpectation": lambda c: track_edge(edge_config(expected=c)),
    "EdgeTrackConfig": track_edge,
    "EdgeTrackTuning": lambda c: track_edge(edge_config(tuning=c)),
    "FitConfig": lambda c: vm.fit_circle(arc_points(), c),
    "HalfContrastConfig": lambda c: vm.LevelCrossing1D().half_contrast(
        np.arange(40, dtype=np.float32), 20.0, c),
    "InspectConfig": lambda c: vm.SurfaceInspector(learned(), c),
    "LaserExtractConfig": lambda c: vm.extract_laser_line(stripe(), c),
    "LogPolarScaleConfig": lambda c: vm.estimate_scale_logpolar(
        bracket(), vm.ShapeModel(bracket(), ROI), (100.0, 80.0), c),
    "LsdConfig": lambda c: vm.detect_line_segments(bracket(), c),
    "MeasureConfig": lambda c: vm.Caliper.rect((99.0, 62.0), 0.1, 20.0, 10.0, config=c),
    "MomentScaleConfig": lambda c: vm.estimate_scale_moments(
        bracket(), vm.ShapeModel(bracket(), ROI), ROI, c),
    "MotionNoise": lambda c: smooth_rig(vm.RigSmootherConfig(motion_noise=c)),
    "PieceConfig": lambda c: vm.Profile(section()[8:, ::2].copy()).line((0.0, 3.0), c),
    "RegionCheck": lambda c: register(region_check=c),
    "RigPoseConfig": lambda c: vm.RigPoseEstimator(c).estimate(**rig_inputs()),
    "RigPoseTuning": lambda c: vm.RigPoseEstimator(vm.RigPoseConfig(tuning=c)).estimate(
        **rig_inputs()),
    "RigSmootherConfig": smooth_rig,
    "ShapeModelConfig": lambda c: vm.ShapeModel(bracket(), ROI, c),
    "ShapeSearchConfig": shape_search,
    "ShapeSearchTuning": lambda c: shape_search(vm.ShapeSearchConfig(tuning=c)),
    "SimilarityConfig": lambda c: experimental.SimilarityEstimator(c).estimate(
        texture(), texture()),
    "TranslationConfig": lambda c: vm.TranslationEstimator(c).estimate(texture(), texture()),
    "TranslationTuning": lambda c: register(tuning=c),
}
# Where the message has other words than the name of the field, or of every field of a class.
WORDS = {
    "RibbonTuning.loss_scale": "loss constant", "EdgeTrackTuning.loss_scale": "loss constant",
    "ContourSegmentConfig": "contour segmentation limits", "CorrSearchTuning.min_var_i": "min_variance",
    "Edge1DConfig.neg_thresh": "edge thresholds", "Edge1DConfig.pos_thresh": "edge thresholds", "Edge2DConfig.low_thresh": "hysteresis",
    "Edge2DConfig.high_thresh": "hysteresis", "LsdConfig": "LSD setting",
    "MotionNoise": "motion noise",
    "RegionCheck": "translation configuration", "ShapeModelConfig.angle_max": "angle_range",
    "ShapeSearchConfig.angle_range": "search range", "ShapeSearchTuning.angle_step": "search step",
    "ShapeSearchTuning.scale_step": "search step", "ShapeSearchConfig.max_matches": "zero",
    "SimilarityConfig": "similarity bounds", "TranslationConfig": "translation configuration",
    "TranslationTuning": "translation configuration",
}
# Fields that take any value of their type, or say no more than its type.
UNCHECKED = """RibbonCaliper.border_constant RibbonCaliper.kernel_radius_px RibbonCaliper.locate
    CorrConfig.rotation CorrSearchTuning.min_distance CorrTemplateConfig.rotation
    ContourSegmentConfig.min_segment_points DisplacementConfig.refine DisplacementConfig.window
    Edge1DConfig.border_value Edge1DConfig.centroid_radius EdgeCaliper.border_constant
    EdgeCaliper.kernel_radius_px FitConfig.inlier_tol FitConfig.loss_scale FitConfig.max_iters
    FitConfig.min_inliers FitConfig.ransac_iters FitConfig.seed InspectConfig.bright
    InspectConfig.dark LaserExtractConfig.max_gap_scans LaserExtractConfig.roi_half_width
    LaserExtractConfig.search_half_width LaserExtractConfig.smoothing_half_window
    LsdConfig.downscale_levels
    MeasureConfig.border_constant MeasureConfig.kernel_radius_px MeasureConfig.locate
    MeasureConfig.sequence MomentScaleConfig.min_area PieceConfig.min_points RigPoseConfig.anchor
    ShapeModelConfig.max_points
    ShapeModelConfig.min_points_per_level
    ShapeSearchTuning.last_level ShapeSearchTuning.max_candidates""".split()
BAD_VALUES = [NAN, -1.0, 0.0, INF, -1, 0, "zz", (NAN, 1.0), (1.0, -1.0), (NAN,) * 4, (-5, -5),
              vm.Contrast.raw(NAN), vm.Contrast.gray_levels(-1.0)]


def refusals(name, field):
    """What the class or the call that uses it says to each bad value of the field."""
    for bad in BAD_VALUES:
        config = dict(config_objects())[name]
        try:
            setattr(config, field, bad)
            USED_BY[name](config)
        except (TypeError, OverflowError):
            continue  # not a value of this field's type
        except ValueError as error:
            if isinstance(error, vm.ConfigError) or "zero" in str(error):
                yield str(error)


@pytest.mark.parametrize("name", sorted(USED_BY))
def test_a_bad_setting_is_refused_by_its_name(name):
    """Where a field has a message of its own, this also shows that it reaches the library's field
    of the same name; `WORDS` lists those that share one."""
    config = dict(config_objects())[name]
    silent = set()
    for field in fields(config):
        nested = getattr(config, field)
        if type(nested).__name__ in USED_BY or field in ("ends", "pairing", "motion_noise"):
            continue
        word = WORDS.get(f"{name}.{field}", WORDS.get(name, field))
        if not any(field in text or word in text for text in refusals(name, field)):
            silent.add(f"{name}.{field}")
    assert silent == {f for f in UNCHECKED if f.split(".")[0] == name}


def test_every_config_is_in_the_table_above():
    others = {"CropSpec", "PlaneGrid", "Locate", "Refine", "MetrologyObject", "ScaleInvariantConfig"}
    assert {name for name, _ in config_objects()} - set(USED_BY) == others


def test_a_config_keeps_its_value_when_it_refuses_another():
    config = vm.MeasureConfig(select="in_order", sequence=["falling", "either"])
    for field, bad in [("polarity", "either"), ("select", "best"), ("sequence", ["up"]),
                       ("sequence", ["rising", "falling", "rising"])]:
        kept = getattr(config, field)
        with pytest.raises(vm.ConfigError, match=field):
            setattr(config, field, bad)
        assert getattr(config, field) == kept
    with pytest.raises(vm.ConfigError, match='"any", "rising", "falling"'):
        config.polarity = "up"
    tracker, edges = vm.RibbonTracker(), vm.EdgeTracker(edge_config())
    detector, capper = vm.Edge2DDetector(), vm.RibbonCapper()
    for call in (lambda: setattr(tracker, "config", vm.RibbonConfig(spacing=0.0)),
                 lambda: setattr(edges, "config", edge_config(max_offset=-1.0)),
                 lambda: setattr(capper, "config", vm.RibbonCapConfig(reach=0.5)),
                 lambda: detector.set_config(vm.Edge2DConfig(low_thresh=NAN))):
        with pytest.raises(vm.ConfigError):
            call()
    assert (tracker.config.spacing, edges.config.max_offset, capper.config.reach) == (4, 10, 2)
    assert detector.config().low_thresh is None


def test_a_bad_setting_and_a_bad_image_are_different_errors():
    assert issubclass(vm.ConfigError, ValueError)
    image = bracket()
    caliper = vm.Caliper.rect((20.0, 20.0), 0.0, 5.0, 2.0)
    for call in (
        lambda: vm.ShapeModel(np.zeros_like(image), ROI),
        lambda: vm.ShapeMatcher().find(image.astype(np.float64), vm.ShapeModel(image, ROI)),
        lambda: caliper.measure(image[0]),
        lambda: vm.fit_circle(np.zeros((2, 2), np.float32)),
        lambda: vm.fit_line(np.full((9, 2), NAN)),
        lambda: learned().add(np.full((40, 56), NAN, np.float32)),
    ):
        with pytest.raises(ValueError) as error:
            call()
        assert not isinstance(error.value, vm.ConfigError)


# ---------------------------------------------------------------------------
# Threads and forks
# ---------------------------------------------------------------------------


def test_the_shape_matcher_finds_the_same_on_any_number_of_threads():
    model = vm.ShapeModel(bracket(), ROI)
    scene = bracket(cx=115.0, cy=70.0, angle=0.6)
    config = vm.ShapeSearchConfig(max_matches=None, min_score=0.3)
    expected = canon(vm.ShapeMatcher(config).find(scene, model))
    assert expected
    for threads in [1, 3, 8]:
        assert canon(vm.ShapeMatcher(config, threads=threads).find(scene, model)) == expected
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


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system does not fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_matcher_with_threads_works_and_is_dropped_after_a_fork():
    """A fork copies no threads, and the child must not wait for them. It may catch a thread
    on its way to sleep, about once in 250 times."""
    model, scene = vm.ShapeModel(bracket(), ROI), bracket(cx=115.0, cy=70.0)
    matcher = vm.ShapeMatcher(threads=2)
    expected = matcher.find(scene, model)[0].x

    def search():
        assert matcher.find(scene, model)[0].x == expected

    assert ends_in_a_fork(search, 30.0)
    for _ in range(400):
        matchers = [vm.ShapeMatcher(threads=8)]
        matchers[0].find(scene, model)
        assert ends_in_a_fork(matchers.clear, 10.0)
