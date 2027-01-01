"""Calls that do work release the GIL, and that is safe.

A second thread watches each call. Python's switch interval is set so long that the second
thread never takes the GIL by force: it runs during a call only when the call releases it.
While it runs, it overwrites the call's input arrays and uses the same object. So one test
says three things about a call:

- it releases the GIL;
- it has read its arrays before that, so a thread that changes one does not change the
  result;
- another thread can use the same object meanwhile, without an error.

A call that is not caught releasing is tried again until a deadline, so a busy machine makes
the test slower, not red.
"""

import sys
import threading
import time

import numpy as np
import pytest
import vision_metrology as vm
from test_array_inputs import (
    AFFINE,
    CASES,
    HOMOGRAPHY,
    ROI,
    arc_points,
    ribbon_image,
    bracket,
    camera,
    canon,
    capsule,
    disc,
    fit_data,
    graph_data,
    grid,
    keep_mask,
    line_data,
    model_data,
    pad_mask,
    pixels,
    pose,
    reference_data,
    relief,
    rig_inputs,
    section,
    step_image,
    stripe,
    texture,
)

DEADLINE_S = 20.0

# Array-taking callables that keep the GIL: name -> reason.
KEEPS_GIL = {
    "Circle.known": "only copies a small matrix",
    "Curve.__init__": "only copies the points",
    "ImageToPlane.calibrated": "only copies a small matrix",
    "Line.known": "only copies a small matrix",
    "MeasuredPoint.__init__": "only copies a small matrix",
    "PlaneGrid.covering": "maps 160 points for each camera",
    "RigTrajectory.path_length_ratio": "one short pass over the frames",
    "RigSmoothed.path_length_ratio": "one short pass over the frames",
}


class Bystander:
    """A thread that runs `hook` whenever it gets the GIL."""

    def __init__(self):
        self.hook = None
        self.turns = 0
        self.errors = []
        self._stop = False
        self._started = threading.Event()

    def _run(self):
        self._started.set()
        while not self._stop:
            hook, self.hook = self.hook, None
            if hook is not None:
                self.turns += 1
                try:
                    hook()
                except BaseException as error:  # noqa: B036 - a panic is not an Exception
                    self.errors.append(error)
            time.sleep(1e-4)

    def __enter__(self):
        self._interval = sys.getswitchinterval()
        sys.setswitchinterval(1000.0)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._started.wait()
        return self

    def __exit__(self, *exc):
        self._stop = True
        self._thread.join(60.0)
        sys.setswitchinterval(self._interval)
        assert not self._thread.is_alive(), "the second thread hangs: a deadlock"


def watch(call, arrays=(), read=lambda result: result, intrude=None):
    """Call until the second thread has run during a call; every result must be the same."""
    originals = [a.copy() for a in arrays]
    expected = canon(read(call()))

    def scribble():
        for array in arrays:
            array[...] = 0
        if intrude is not None:
            intrude()

    with Bystander() as other:
        deadline = time.monotonic() + DEADLINE_S
        released = False
        while not released and time.monotonic() < deadline:
            for array, original in zip(arrays, originals, strict=True):
                array[...] = original
            before = other.turns
            other.hook = scribble
            result = call()
            released = other.turns != before
            other.hook = None
            got = canon(read(result))
            assert got == expected, "the result changed with the arrays it was called with"
    assert other.errors == []
    assert released, "the call never released the GIL"


# ---------------------------------------------------------------------------
# Cases: name -> a function that prepares the arguments of `watch`
# ---------------------------------------------------------------------------

GIL: dict = {}


def gil(*names):
    def add(setup):
        for name in names:
            assert name not in GIL
            GIL[name] = (lambda s=setup, n=name: s(n))
        return setup

    return add


def big(img, reps=(4, 4)):
    return np.ascontiguousarray(np.tile(img, reps))


def u8_noise(shape=(600, 800)):
    return np.random.default_rng(3).integers(0, 256, shape).astype(np.uint8)


def mask_u8():
    return (u8_noise() > 180).astype(np.uint8)


def few_regions():
    """A few large regions: a result small enough to compare quickly."""
    found, n = vm.label_components((big(bracket()) > 100).astype(np.uint8))
    return found, n


# Free functions of one image.
_ON_IMAGE = {
    "detect_edges": (vm.detect_edges, lambda: big(bracket())),
    "detect_line_segments": (vm.detect_line_segments, lambda: big(bracket(), (2, 2))),
    "build_contour_graph": (lambda i: graph_data(vm.build_contour_graph(i)),
                            lambda: big(bracket(), (2, 2))),
    "iso_contours": (lambda i: vm.iso_contours(i, 120.0), lambda: big(bracket(), (2, 2))),
    "extract_laser_line": (
        lambda i: line_data(vm.extract_laser_line(i, vm.LaserExtractConfig(axis="cols"))),
        lambda: big(stripe())),
    "box_mean": (lambda i: vm.box_mean(i, 2), u8_noise),
    "binomial": (lambda i: vm.binomial(i, 4), u8_noise),
    "gaussian": (lambda i: vm.gaussian(i, 1.5), u8_noise),
    "median": (lambda i: vm.median(i, 2), u8_noise),
    "otsu_threshold": (vm.otsu_threshold, u8_noise),
    "threshold_binary": (lambda i: vm.threshold_binary(i, 128), u8_noise),
    "adaptive_threshold": (lambda i: vm.adaptive_threshold(i, radius=3), u8_noise),
    "threshold_band": (lambda i: vm.threshold_band(i, 50, 90), u8_noise),
    "threshold_hysteresis": (lambda i: vm.threshold_hysteresis(i, 90, 200), u8_noise),
    "threshold_local_contrast": (vm.threshold_local_contrast, u8_noise),
    "linear_map": (lambda i: vm.linear_map(i, 0.5, 3.0), u8_noise),
    "to_luma": (vm.to_luma, lambda: np.stack([u8_noise()] * 3, axis=2)),
    "ShadingCorrection.apply": (
        vm.ShadingCorrection.from_flat(u8_noise() // 2 + 60).apply, u8_noise),
    "label_components": (vm.label_components, mask_u8),
    "boundaries_of_mask": (vm.boundaries_of_mask, lambda: big((bracket() > 100).astype(np.uint8))),
}
for _name in ["erode_gray", "dilate_gray", "open_gray", "close_gray", "morph_gradient",
              "top_hat", "black_hat"]:
    _ON_IMAGE[_name] = (lambda i, f=getattr(vm, _name): f(i, 2), u8_noise)
for _name in ["erode_binary", "dilate_binary", "open_binary", "close_binary", "thin_binary",
              "chamfer_distance", "euclidean_distance", "invert_mask", "fill_holes"]:
    _ON_IMAGE[_name] = (getattr(vm, _name), mask_u8)


@gil(*_ON_IMAGE)
def on_image(name):
    function, make = _ON_IMAGE[name]
    img = make()
    return dict(call=lambda: function(img), arrays=[img])


@gil("combine_images", "combine_masks", "stretch_contrast", "check_image",
     "ShadingCorrection.from_flat", "ShadingCorrection.from_image")
def on_two_images(name):
    a, b = u8_noise(), mask_u8()
    call = {
        "combine_images": lambda: vm.combine_images(a, "abs_diff", b),
        "combine_masks": lambda: vm.combine_masks(a, "xor", b),
        "stretch_contrast": lambda: vm.stretch_contrast(a, mask=b),
        "check_image": lambda: vm.check_image(a, (0, 255), b),
        "ShadingCorrection.from_flat": lambda: vm.ShadingCorrection.from_flat(a, b).gain,
        "ShadingCorrection.from_image":
            lambda: vm.ShadingCorrection.from_image(a, mask=b).gain,
    }[name]
    return dict(call=call, arrays=[a, b])


@gil("Contrast.resolve_for", "Contrast.resolve_slope_for")
def resolve_for(name):
    img = u8_noise()
    resolve = getattr(vm.Contrast.fraction_of_range(0.1), name.split(".")[1])
    return dict(call=lambda: resolve(img), arrays=[img])


@gil("Edge2DDetector.detect", "LsdDetector.detect")
def detector(name):
    img = big(bracket(), (2, 2))
    det = getattr(vm, name.split(".")[0])()

    def intrude():
        det.set_config(det.config())
        det.detect(bracket())

    return dict(call=lambda: det.detect(img), arrays=[img], intrude=intrude)


@gil("LaserExtractor.extract_line")
def laser_extractor(_):
    img = big(stripe())
    extractor = vm.LaserExtractor()
    cfg = vm.LaserExtractConfig(axis="cols")

    def intrude():
        extractor.extract_line(stripe(), cfg)

    return dict(call=lambda: extractor.extract_line(img, cfg), arrays=[img],
                read=line_data, intrude=intrude)


@gil(*[f"FilterWorkspace.{n}" for n in [
    "box_mean", "binomial", "gaussian", "median", "erode_gray", "dilate_gray", "open_gray",
    "close_gray", "morph_gradient", "top_hat", "black_hat"]])
def filter_workspace(name):
    img = u8_noise()
    workspace = vm.FilterWorkspace()
    method = getattr(workspace, name.split(".")[1])
    argument = {"binomial": 4, "gaussian": 1.5}.get(name.split(".")[1], 2)
    return dict(call=lambda: method(img, argument), arrays=[img],
                intrude=lambda: method(u8_noise((30, 40)), argument))


@gil("local_stats", "FilterWorkspace.local_stats")
def local_stats(name):
    img = u8_noise()
    mask = keep_mask(img.shape, (slice(8, 16), slice(10, 20)))
    workspace = vm.FilterWorkspace()
    function = vm.local_stats if name == "local_stats" else workspace.local_stats
    return dict(call=lambda: function(img, 2, mask), arrays=[img, mask],
                intrude=lambda: workspace.local_stats(u8_noise((30, 40)), 2))


@gil("ReferenceModel.add")
def reference_add(_):
    img = u8_noise()
    mask = keep_mask(img.shape, (slice(8, 16), slice(10, 20)))

    def call():
        model = vm.ReferenceModel(800, 600)
        model.add(img, mask)
        return model

    return dict(call=call, arrays=[img, mask], read=reference_data)


@gil("SurfaceInspector.inspect")
def surface_inspector(_):
    model = vm.ReferenceModel(800, 600)
    for k in range(3):
        model.add((u8_noise() // 4 + k).astype(np.uint8))
    img = u8_noise()
    mask = keep_mask(img.shape, (slice(8, 16), slice(10, 20)))
    spare = img.copy()
    inspector = vm.SurfaceInspector(model, vm.InspectConfig(min_images=3))
    return dict(call=lambda: inspector.inspect(img, mask), arrays=[img, mask],
                intrude=lambda: inspector.inspect(spare))


@gil("Segmenter.otsu_threshold", "Segmenter.threshold_binary", "Segmenter.adaptive_threshold",
     "Segmenter.label_components")
def segmenter(name):
    method = name.split(".")[1]
    img = mask_u8() if method == "label_components" else u8_noise()
    args = {"otsu_threshold": (), "threshold_binary": (128,), "adaptive_threshold": (3,),
            "label_components": (8,)}[method]
    function = getattr(vm.Segmenter(), method)
    return dict(call=lambda: function(img, *args), arrays=[img])


@gil("keep_regions", "remove_border_regions", "gray_features")
def on_a_label_map(name):
    label_img, n = few_regions()
    img = big(bracket())
    call = {
        "keep_regions": lambda: vm.keep_regions(label_img, [1, 3]),
        "remove_border_regions": lambda: vm.remove_border_regions(label_img),
        "gray_features": lambda: vm.gray_features(label_img, n, img),
    }[name]
    return dict(call=call, arrays=[label_img, img] if name == "gray_features" else [label_img])


@gil("component_stats", "blob_features", "boundaries", "inscribed_circles")
def on_labels(name):
    label_img, n = few_regions()
    function = getattr(vm, name)
    return dict(call=lambda: function(label_img, n), arrays=[label_img])


@gil("Segmenter.component_stats", "Segmenter.blob_features")
def segmenter_on_labels(name):
    label_img, n = few_regions()
    function = getattr(vm.Segmenter(), name.split(".")[1])
    args = (n, 1) if name.endswith("component_stats") else (n,)
    return dict(call=lambda: function(label_img, *args), arrays=[label_img])


@gil("watershed", "Segmenter.watershed")
def watershed(name):
    relief = np.abs(np.gradient(big(bracket()).astype(np.float32), axis=1)).astype(np.float32)
    function = vm.watershed if name == "watershed" else vm.Segmenter().watershed
    return dict(call=lambda: function(relief, [(10, 10), (100, 60)]), arrays=[relief])


def long_signal():
    step = np.concatenate([np.full(12, 10.0), [40, 90, 150], np.full(20, 180.0),
                           [120, 50], np.full(9, 20.0)])
    return np.tile(step, 2000).astype(np.float32)


@gil("Edge1DDetector.detect", "Edge1DDetector.smooth")
def edge_1d(name):
    signal = long_signal()
    det = vm.Edge1DDetector()
    method = getattr(det, name.split(".")[1])

    def intrude():
        det.smooth(signal, vm.Edge1DConfig(sigma=3.0))
        det.response()

    return dict(call=lambda: method(signal), arrays=[signal], intrude=intrude)


@gil("LevelCrossing1D.end_levels", "LevelCrossing1D.crossings", "LevelCrossing1D.half_contrast")
def level_crossing(name):
    signal = long_signal()
    locator = vm.LevelCrossing1D()
    method = name.split(".")[1]
    # `end_levels` sorts both ends; `half_contrast` iterates over two long flanks.
    args = {"end_levels": (len(signal) // 2,), "crossings": (100.0,),
            "half_contrast": (13.0, vm.HalfContrastConfig(flank_near=3.0, flank_far=2e4))}
    function = getattr(locator, method)
    return dict(call=lambda: function(signal, *args[method]), arrays=[signal],
                intrude=lambda: locator.end_levels(np.ones(8, np.float32), 2))


@gil("ProfileSampler.sample")
def profile_sampler(_):
    img = u8_noise()
    n = 400
    points = np.tile(np.array([[400, 300]], np.float32), (n, 1))
    angle = np.linspace(0, 6.0, n)
    normals = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
    offsets = np.linspace(-50, 50, 200).astype(np.float32)
    mask = keep_mask(img.shape, (slice(8, 16), slice(10, 20)))
    sampler = vm.ProfileSampler()

    spare = img.copy(), points[:1].copy(), normals[:1].copy(), offsets.copy()

    def intrude():
        sampler.sigma = sampler.sigma
        sampler.sample(*spare)

    return dict(call=lambda: sampler.sample(img, points, normals, offsets, mask=mask),
                arrays=[points, normals, offsets, mask], intrude=intrude)


@gil("Caliper.measure", "Caliper.measure_pairs", "Caliper.explain")
def calipers(name):
    img = big(step_image())
    cal = vm.Caliper.rect((99.0, 300.0), 0.0, 90.0, 250.0)
    method = getattr(cal, name.split(".")[1])

    def intrude():
        cal.move_to_rect((99.0, 300.0), 0.0, 90.0, 250.0)
        cal.profile(), cal.spacing(), cal.levels()

    return dict(call=lambda: method(img), arrays=[img], intrude=intrude)


@gil("MetrologyModel.apply", "MetrologyModel.explain")
def metrology(name):
    img = big(step_image())
    model = vm.MetrologyModel()
    obj = vm.MetrologyObject(vm.MetrologyShape.line((99.5, 20.0), (99.5, 600.0)),
                             n_calipers=200, caliper_half_width=20.0)
    model.add(obj)
    method = getattr(model, name.split(".")[1])

    def intrude():
        model.layout(0.0, 0.0)
        assert model.num_objects == 1

    return dict(call=lambda: method(img, 0.0, 0.0), arrays=[img], intrude=intrude)


@gil("RibbonTracker.track", "RibbonTracker.explain")
def ribbon_tracker(name):
    image, prior = ribbon_image()
    mask = keep_mask(image.shape, (slice(40, 110), slice(90, 130)))
    stage = dict(derivative="continuous")
    tracker = vm.RibbonTracker(vm.RibbonConfig(
        track=vm.RibbonCaliper(**stage), measure=vm.RibbonCaliper(max_offset=3.0, **stage)))
    method = getattr(tracker, name.split(".")[1])

    spare = image.copy(), prior.copy()

    def intrude():
        tracker.config = tracker.config
        tracker.track(*spare)

    return dict(call=lambda: method(image, prior, mask=mask), arrays=[image, prior, mask],
                intrude=intrude)


@gil("RibbonCapper.measure")
def ribbon_capper(_):
    image, walls, heading = capsule()
    mask = keep_mask(image.shape, (slice(118, 126), slice(176, 186)))
    capper = vm.RibbonCapper(vm.RibbonCapConfig(tuning=vm.RibbonCapTuning(rays=361)))

    def intrude():
        capper.config = capper.config

    return dict(call=lambda: capper.measure(image, walls, heading, mask=mask),
                arrays=[image, mask], intrude=intrude)


@gil("EdgeTracker.track", "EdgeTracker.explain")
def edge_tracker(name):
    image = step_image()
    prior = np.array([[103.0, 20.0], [101.0, 90.0], [103.0, 140.0]], np.float32)
    mask = keep_mask(image.shape, (slice(60, 100), slice(80, 120)))
    tracker = vm.EdgeTracker(vm.EdgeTrackConfig("any"))
    method = getattr(tracker, name.split(".")[1])

    spare = step_image(), prior.copy()

    def intrude():
        tracker.config = tracker.config
        tracker.track(*spare)

    return dict(call=lambda: method(image, prior, mask), arrays=[image, prior, mask],
                intrude=intrude)


@gil("ShapeModel.__init__")
def shape_model(_):
    img = bracket()
    mask = keep_mask((160, 200), (slice(30, 75), slice(95, 150)))
    return dict(call=lambda: vm.ShapeModel(img, ROI, mask=mask), arrays=[img, mask],
                read=model_data)


@gil("ShapeMatcher.find")
def shape_matcher(_):
    scene = big(bracket(cx=112.0, cy=72.0), (3, 3))
    model = vm.ShapeModel(bracket(), ROI)
    matcher = vm.ShapeMatcher()

    def intrude():
        matcher.config = matcher.config
        matcher.find(bracket(), model)
        matcher.truncated  # noqa: B018 - reading it takes the lock

    return dict(call=lambda: matcher.find(scene, model), arrays=[scene], intrude=intrude)


@gil("find_shape_model")
def find_shape_model(_):
    model_image, scene = bracket(), bracket(cx=112.0, cy=72.0)
    mask = keep_mask((160, 200), (slice(30, 75), slice(95, 150)))
    return dict(call=lambda: vm.find_shape_model(scene, model_image, ROI, model_mask=mask),
                arrays=[model_image, scene, mask])


@gil("ShapeModel.resample_at", "ShapeModel.save", "ShapeModel.load")
def shape_model_io(name):
    model = vm.ShapeModel(big(bracket(), (3, 3)), (0.0, 0.0, 600.0, 480.0))
    if name == "ShapeModel.resample_at":
        return dict(call=lambda: model.resample_at(1.3), read=model_data)
    import os
    import tempfile

    path = os.path.join(tempfile.mkdtemp(), "model.json")
    model.save(path)
    if name == "ShapeModel.save":
        return dict(call=lambda: model.save(path))
    return dict(call=lambda: vm.ShapeModel.load(path), read=model_data)


DISC_ROI = (30.0, 50.0, 80.0, 80.0)


@gil("estimate_scale_moments", "estimate_scale_logpolar", "find_scale_invariant_roi",
     "find_scale_invariant_center")
def scale(name):
    model = vm.ShapeModel(disc(30.0), DISC_ROI)
    scene = disc(40.0)
    moments = vm.MomentScaleConfig(polarity="bright_on_dark")
    args = {
        "estimate_scale_moments": (DISC_ROI, moments),
        "estimate_scale_logpolar": ((70.0, 90.0),),
        "find_scale_invariant_roi": (DISC_ROI, vm.ScaleInvariantConfig(moments=moments)),
        "find_scale_invariant_center": ((70.0, 90.0),),
    }[name]
    function = getattr(vm, name)
    return dict(call=lambda: function(scene, model, *args), arrays=[scene])


RECT = (60.0, 40.0, 50.0, 40.0)


@gil("CorrTemplate.__init__")
def corr_template(_):
    img = bracket()
    scene = bracket(cx=112.0, cy=72.0)
    cfg = vm.CorrTemplateConfig(rotation=True)
    return dict(call=lambda: vm.CorrTemplate(img, RECT, cfg), arrays=[img],
                read=lambda template: vm.find(scene, template))


@gil("find", "find_topk")
def corr_find(name):
    template = vm.CorrTemplate(bracket(), RECT)
    scene = big(bracket(cx=112.0, cy=72.0), (2, 2))
    extra = () if name == "find" else (2,)
    function = getattr(vm, name)
    return dict(call=lambda: function(scene, template, *extra), arrays=[scene])


@gil("displacement")
def displacement(_):
    prev, curr = bracket(), bracket(cx=112.0, cy=72.0)
    cfg = vm.DisplacementConfig(window=(50.0, 30.0, 90.0, 80.0), search=(16, 12))
    return dict(call=lambda: vm.displacement(prev, curr, cfg), arrays=[prev, curr])


@gil("TranslationEstimator.estimate")
def registration(_):
    previous, current = texture(), texture((0.7, -0.3))
    previous_mask = keep_mask((97, 161), (slice(10, 40), slice(20, 90)))
    current_mask = keep_mask((97, 161), (slice(50, 80), slice(100, 150)))
    estimator = vm.TranslationEstimator()

    def run():
        return estimator.estimate(previous, current, previous_mask=previous_mask,
                                  current_mask=current_mask)

    return dict(call=run, arrays=[previous, current, previous_mask, current_mask],
                intrude=lambda: estimator.estimate(texture(), texture((0.2, 0.1))))


def many_points():
    return np.tile(arc_points(), (2000, 1))


@gil("fit_line", "fit_circle", "fit_ellipse")
def fits(name):
    pts = many_points()
    function = getattr(vm, name)
    cfg = vm.FitConfig(ransac_iters=50)
    return dict(call=lambda: function(pts, cfg), arrays=[pts])


def many_on_side(a, b):
    """Points along a side, a little off it."""
    t = np.linspace(0.1, 0.9, 50_000)[:, None]
    wave = 0.1 * np.sin(1000.0 * t)
    return (np.array(a) * (1 - t) + np.array(b) * t + wave).astype(np.float32)


def many_on_end(x, side):
    t = np.linspace(-1.4, 1.4, 50_000)
    xy = np.stack([x + side * 15.0 * np.cos(t), 40.0 + 15.0 * np.sin(t)], axis=1)
    return xy.astype(np.float32)


@gil("fit_rect")
def rect_fit(name):
    corners = [(90, 20), (90, 60), (10, 60), (10, 20), (90, 20)]
    sides = [many_on_side(a, b) for a, b in zip(corners, corners[1:])]
    return dict(call=lambda: vm.fit_rect(sides), arrays=sides)


@gil("fit_slot")
def slot_fit(name):
    sides = [many_on_side((80, 55), (30, 55)), many_on_side((30, 25), (80, 25))]
    ends = [many_on_end(80, 1), many_on_end(30, -1)]
    return dict(call=lambda: vm.fit_slot(sides, ends), arrays=sides + ends)


@gil("Fitter.fit_line", "Fitter.fit_circle", "Fitter.fit_ellipse")
def fitter(name):
    pts = many_points()
    fit = vm.Fitter(vm.FitConfig(ransac_iters=50))
    function = getattr(fit, name.split(".")[1])

    def intrude():
        fit.set_config(fit.config())
        function(arc_points())

    return dict(call=lambda: function(pts), arrays=[pts], intrude=intrude)


@gil("fit_rigid", "fit_similarity")
def pose_fits(name):
    src = many_points()
    dst = (src @ np.array([[0.9, 0.2], [-0.2, 0.9]], np.float32)).astype(np.float32)
    weights = np.linspace(0.05, 3.0, len(src), dtype=np.float32)
    function = getattr(vm, name)
    return dict(call=lambda: function(src, dst, weights), arrays=[src, dst, weights],
                read=fit_data)


def long_polyline():
    x = np.arange(0.0, 6000.0, 2.0)
    y = np.where(x < 3000, 0.5 * x, 1500.0) + np.random.default_rng(7).normal(0, 0.2, x.size)
    return np.stack([x, y], axis=1).astype(np.float32)


@gil("smooth_polyline", "simplify_polyline_rdp", "segment_polyline")
def polylines(name):
    points = long_polyline()
    function = getattr(vm, name)
    args = {"smooth_polyline": (20.0,), "simplify_polyline_rdp": (0.5,),
            "segment_polyline": ()}[name]
    return dict(call=lambda: function(points, *args), arrays=[points])


@gil("build_graph_from_edgels")
def graph_from_edgels(_):
    img = big(bracket(), (2, 2))
    edgels = vm.detect_edges(img)
    h, w = img.shape
    return dict(call=lambda: vm.build_graph_from_edgels(w, h, edgels), read=graph_data)


@gil("ContourGraph.segment_primitives")
def segment_primitives(_):
    graph = vm.build_contour_graph(big(bracket()))
    return dict(call=graph.segment_primitives)


@gil("ContourGraph.chains")
def chains(_):
    graph = vm.build_contour_graph(u8_noise())
    return dict(call=graph.chains, read=lambda found: [(c.edges, c.closed) for c in found])


@gil("Map.affine", "Map.projective")
def map_from_matrix(name):
    matrix = (AFFINE if name == "Map.affine" else HOMOGRAPHY).copy()
    build = getattr(vm.Map, name.split(".")[1])
    img = u8_noise((60, 80))
    return dict(call=lambda: build(800, 600, matrix), arrays=[matrix],
                read=lambda m: m.apply(img))


@gil("Map.polar", "Map.log_polar")
def map_polar(name):
    build = getattr(vm.Map, name.split(".")[1])
    img = u8_noise((60, 80))
    return dict(call=lambda: build((40.0, 30.0), (2.0, 25.0), (0.0, 6.0), 800, 600),
                read=lambda m: m.apply(img))


@gil("Map.apply", "Map.apply_with_mask")
def map_apply(name):
    img = u8_noise()
    method = getattr(vm.Map.affine(800, 600, AFFINE), name.split(".")[1])
    return dict(call=lambda: method(img), arrays=[img])


def many_pixels():
    return np.tile(pixels(), (4000, 1))


@gil("ImageToPlane.map", "plane_to_pixel")
def plane_points(name):
    cam, m, pts = camera(), pose(), many_pixels()
    if name == "ImageToPlane.map":
        to_mm = vm.ImageToPlane.calibrated(cam, m, vm.Plane3.xy())
        call = lambda: to_mm.map(pts)  # noqa: E731
    else:
        call = lambda: vm.plane_to_pixel(cam, m, pts)  # noqa: E731
    return dict(call=call, arrays=[m, pts])


@gil("fit_line_on_plane", "fit_circle_on_plane")
def plane_fits(name):
    to_mm, pts = vm.ImageToPlane.scale(0.02), many_points()
    fit = getattr(vm, name.removesuffix("_on_plane"))(pts)
    function = getattr(vm, name)
    return dict(call=lambda: function(to_mm, pts, fit), arrays=[pts])


@gil("mosaic")
def two_views(_):
    m, images = pose(), [u8_noise((80, 120)), u8_noise((80, 120))]
    plane = vm.PlaneGrid(origin_mm=(-20.0, -15.0), mm_per_px=0.05, w=800, h=600)
    return dict(call=lambda: vm.mosaic([(camera(), m)] * 2, images, plane), arrays=[m, *images],
                read=lambda out: [out.image, out.source])


@gil("masked_zncc")
def agreement(_):
    a, b = u8_noise(), u8_noise()[::-1].copy()
    mask = np.ones(a.shape, np.uint8)
    return dict(call=lambda: vm.masked_zncc(a, b, mask), arrays=[a, b, mask])


@gil("pixel_to_ray")
def rays(_):
    cam, pts = camera(), many_pixels()
    return dict(call=lambda: vm.pixel_to_ray(cam, pts), arrays=[pts])


@gil("ray_plane_intersect")
def intersect(_):
    dirs = np.tile(np.array([[0.1, 0.2, 1], [-0.3, 0.1, 0.9]], np.float32), (50000, 1))
    plane = vm.Plane3((0, 0, 1), -50.0)
    return dict(call=lambda: vm.ray_plane_intersect((1.0, 2.0, 0.0), dirs, plane),
                arrays=[dirs])


@gil("plane_grid_map", "undistort_map")
def camera_maps(name):
    cam, m = camera(), pose()
    img = u8_noise((80, 120))
    if name == "undistort_map":
        return dict(call=lambda: vm.undistort_map(cam, 800, 600), read=lambda x: x.apply(img))
    grid = vm.PlaneGrid(origin_mm=(-20.0, -15.0), mm_per_px=0.05, w=800, h=600)
    return dict(call=lambda: vm.plane_grid_map(cam, m, grid), arrays=[m],
                read=lambda x: x.apply(img))


@gil("ShapeModel.reference_frame_map", "ShapeMatch.model_frame_map")
def crop_maps(name):
    model = vm.ShapeModel(bracket(), ROI)
    spec = vm.CropSpec(ROI, 8.0)
    if name == "ShapeModel.reference_frame_map":
        function = model.reference_frame_map
    else:
        function = vm.ShapeMatcher().find(bracket(), model)[0].model_frame_map
    img = bracket()
    return dict(call=lambda: function(spec), read=lambda m: m.apply(img))


@gil("Curve.to_plane")
def curve_to_plane(_):
    curve = vm.Curve(many_pixels())
    to_mm = vm.ImageToPlane.calibrated(camera(), pose(), vm.Plane3.xy())
    return dict(call=lambda: curve.to_plane(to_mm), read=lambda c: c.points)


@gil("Curve.resample", "Curve.resample_count", "Curve.frames", "Curve.nearest", "Curve.offset")
def curve_methods(name):
    curve = vm.Curve(long_polyline())
    method = getattr(curve, name.split(".")[1])
    args, read = {
        "resample": ((0.01,), lambda c: c.points),
        "resample_count": ((500000,), lambda c: c.points),
        "frames": ((40.0,), lambda f: f.normals),
        "nearest": (((3000.0, 100.0), 1e-3), lambda n: n.distance),
        "offset": ((3.0,), lambda o: o.points),
    }[name.split(".")[1]]
    return dict(call=lambda: method(*args), read=read)


@gil("contour_deviation")
def contour_deviations(_):
    nominal = vm.Curve(long_polyline()[:5000])
    stations = nominal.points
    edges = stations + np.array([0.3, 0.2], np.float32)
    return dict(call=lambda: vm.contour_deviation(nominal, stations, edges, 50.0),
                arrays=[stations, edges], read=lambda d: d.deviation)


@gil("laser_line_to_profile")
def laser_to_profile(_):
    line = vm.extract_laser_line(big(stripe(), (1, 40)), vm.LaserExtractConfig(axis="cols"))
    plane = vm.LaserPlane((0.0, 0.8, 0.6), -150.0)
    cam, m = camera(), pose()
    return dict(call=lambda: vm.laser_line_to_profile(cam, plane, line, pose=m), arrays=[m],
                read=lambda p: p.points())


@gil("Profile.__init__", "Profile.from_points", "fit_plane")
def on_points_in_space(name):
    points = section(200_000)
    if name == "fit_plane":
        points = points[8:].copy()
        points[:, 1] = np.random.default_rng(2).normal(size=len(points))
        return dict(call=lambda: vm.fit_plane(points), arrays=[points])
    if name.endswith("from_points"):
        return dict(call=lambda: vm.Profile.from_points(points, vm.ProfileFrame.xz()), arrays=[points],
                    read=lambda p: p.points)
    points = points[:, :2].copy()
    return dict(call=lambda: vm.Profile(points), arrays=[points], read=lambda p: p.points)


@gil("Profile.line", "Profile.circle", "Profile.extremum", "Profile.area",
     "Profile.end_of_face")
def on_a_profile(name):
    points = section(200_000)
    points[:, 2] = np.sqrt(1e8 - (points[:, 0] - 1e4) ** 2)
    frame = vm.ProfileFrame.xz()
    profile = vm.Profile.from_points(points, frame)
    face = vm.Profile.from_points(section(200_000), frame).line((3.0, 2e4)).fit
    piece = lambda p: [p.fit, p.n_points, p.correlation]  # noqa: E731
    method = name.split(".")[1]
    args, read = {
        "line": (((3.0, 2e4),), piece),
        "circle": (((3.0, 2e4),), piece),
        "extremum": (((3.0, 2e4), "highest", 10.0, face), lambda e: e),
        "area": (((3.0, 2e4), face, 0.5), lambda a: a),
        "end_of_face": ((face, "left", 0.5), lambda e: e),
    }[method]
    function = getattr(profile, method)
    return dict(call=lambda: function(*args), read=read, intrude=lambda: len(profile))


@gil("HeightMap.__init__", "HeightMap.from_image", "HeightMap.add", "HeightMap.add_at", "HeightMap.plane",
     "HeightMap.flatness", "HeightMap.volume", "HeightMap.over", "HeightMap.fill_holes")
def on_a_map(name):
    size = 600, 400
    method = name.split(".")[1]
    if method == "__init__":
        return dict(call=lambda: vm.HeightMap(grid(4000, 4000)), read=lambda m: m.get(3, 4))
    if method == "from_image":
        heights = relief(*size)
        return dict(call=lambda: vm.HeightMap.from_image(grid(*size), heights),
                    arrays=[heights], read=lambda m: m.image)
    if method.startswith("add"):
        # One map for all calls, since making one releases the GIL too. Level points leave its
        # heights as they are, however often they are added.
        points, m, made = section(200_000), np.eye(4), vm.HeightMap(grid(*size))
        points[:, 2] = 1.0
        args = (points, m) if method == "add" else (points, (0.0, 0.2, 0.0), 3.0)
        return dict(call=lambda: [getattr(made, method)(*args), made.image], arrays=[points, m])
    made = vm.HeightMap.from_image(grid(*size), relief(*size))
    plane, mask = made.plane(), pad_mask(*size)
    if method in ("over", "fill_holes"):
        argument = plane if method == "over" else 4
        return dict(call=lambda: getattr(made, method)(argument), read=lambda m: m.image,
                    intrude=lambda: made.mask)
    args = (mask,) if method == "plane" else (plane, mask)
    return dict(call=lambda: getattr(made, method)(*args), arrays=[mask],
                intrude=lambda: made.get(3, 4))


@gil("load_rig_extrinsics", "load_laser_plane", "load_table_calibration")
def importers(name):
    import json

    camera_json = {"k": [500.0, 520.0, 60.0, 40.0], "dist": [0.0] * 5}
    # A large document that is refused at its end: parsing it is the work.
    source = json.dumps({"cameras": [camera_json] * 20000}).encode()
    function = getattr(vm, name)

    def call():
        try:
            function(source)
        except ValueError as error:
            return str(error)
        raise AssertionError("the document was accepted")

    return dict(call=call)


@gil("RigPoseEstimator.estimate")
def rig_estimate(_):
    arrays = rig_inputs(steps=2000)
    estimator = vm.RigPoseEstimator(vm.RigPoseConfig(max_closure_px=1.0))

    def intrude():
        estimator.estimate(**rig_inputs())

    return dict(call=lambda: estimator.estimate(**arrays), arrays=list(arrays.values()),
                intrude=intrude)


@gil("RigPoseEstimator.smooth")
def rig_smooth(_):
    estimator = vm.RigPoseEstimator(vm.RigPoseConfig(max_closure_px=1.0))
    trajectory = estimator.estimate(**rig_inputs(steps=2000))
    return dict(call=lambda: estimator.smooth(trajectory), read=lambda s: s.poses,
                intrude=lambda: estimator.smooth(trajectory))


def test_every_array_call_releases_the_gil_or_says_why_not():
    wanted = {name.split("[")[0] for name in CASES}
    assert set(KEEPS_GIL) <= wanted
    assert not set(KEEPS_GIL) & set(GIL)
    assert wanted - set(GIL) - set(KEEPS_GIL) == set(), "add a GIL case for these"


@pytest.mark.parametrize("name", sorted(GIL))
def test_the_call_releases_the_gil(name):
    watch(**GIL[name]())


def test_two_threads_sharing_one_detector_get_the_same_result():
    img = big(bracket(), (2, 2))
    det = vm.Edge2DDetector()
    expected = canon(det.detect(img))
    results, errors = [], []

    def run():
        try:
            for _ in range(5):
                results.append(canon(det.detect(img)))
                det.set_config(det.config())
        except BaseException as error:  # noqa: B036
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120.0)
    assert not any(thread.is_alive() for thread in threads), "a deadlock"
    assert errors == []
    assert len(results) == 20 and all(r == expected for r in results)
