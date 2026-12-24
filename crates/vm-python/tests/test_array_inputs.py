"""Array arguments: neither the memory layout nor the byte order changes a result, and
bad input raises a typed error that says what was expected and what was received.

Every callable that the stubs type with an array parameter needs a case in `CASES`, so
a new binding without one fails `test_every_array_parameter_has_a_case`.
"""

import ast
import importlib.resources as res
import inspect
import math
import re
import sys

import numpy as np
import pytest
import vision_metrology as vm
from vision_metrology import experimental

# Callables with an array parameter that need no case: name -> reason.
EXEMPT: dict = {}


# ---------------------------------------------------------------------------
# Layouts: the same values, stored differently
# ---------------------------------------------------------------------------


def fortran(a):
    return np.asfortranarray(a)


def strided(a):
    """Every other element of a larger buffer; the gaps hold other values."""
    buffer = np.full(tuple(2 * n + 1 for n in a.shape), 1, dtype=a.dtype)
    view = buffer[(slice(1, None, 2),) * a.ndim]
    view[...] = a
    return view


def reversed_strides(a):
    return np.flip(np.ascontiguousarray(np.flip(a)))


def field_view(a):
    """A field of a packed record array: unaligned for items over one byte, with strides
    that are no multiple of the item size."""
    record = np.full(a.shape, 0, dtype=[("pad", "u1"), ("v", a.dtype)])
    record["v"] = a
    return record["v"]


def byte_swapped(a):
    """The other byte order; a one-byte item has none and passes through."""
    swapped = a.astype(a.dtype.newbyteorder())
    assert swapped.dtype.isnative == (a.dtype.itemsize == 1)
    return swapped


LAYOUTS = [fortran, strided, reversed_strides, field_view, byte_swapped]


def misread(a):
    """What a reader gets that ignores the layout: the Fortran-ordered memory as
    C-ordered, or a 1-D array from the wrong end."""
    if a.ndim == 1:
        return a[::-1].copy()
    return a.ravel(order="F").reshape(a.shape).copy()


def canon(x):
    """A result as plain values that compare exactly, NaN included."""
    if isinstance(x, np.ndarray):
        return ("array", x.shape, x.dtype.str, x.tobytes())
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, dict):
        return {k: canon(v) for k, v in x.items()}
    fields = {n: getattr(x, n) for n in dir(x) if not n.startswith("_")}
    data = {n: canon(v) for n, v in fields.items() if not callable(v)}
    assert data, f"{type(x).__name__} has no readable attribute; extract it in the case"
    return (type(x).__name__, data)


# ---------------------------------------------------------------------------
# Inputs: deterministic, non-square, and asymmetric under transposition
# ---------------------------------------------------------------------------


def bracket(w=200, h=160, cx=100.0, cy=80.0):
    """An anti-aliased L-bracket on a ramp."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xs - cx, ys - cy

    def box(px, py, hx, hy):
        ax, ay = np.abs(px) - hx, np.abs(py) - hy
        outside = np.hypot(np.maximum(ax, 0), np.maximum(ay, 0))
        return outside + np.minimum(np.maximum(ax, ay), 0)

    sdf = np.minimum(box(dx, dy + 22, 30, 8), box(dx + 22, dy, 8, 30))
    t = np.clip((1.0 - sdf) / 2.0, 0.0, 1.0)
    return (40 + 170 * t * t * (3.0 - 2.0 * t) + 0.1 * xs).astype(np.uint8)


def noise(shape=(40, 56)):
    return np.random.default_rng(3).integers(0, 256, shape).astype(np.uint8)


def keep_mask(shape, hole):
    mask = np.ones(shape, dtype=np.uint8)
    mask[hole] = 0
    return mask


def disc(r, size=160):
    ys, xs = np.mgrid[0:size, 0:size]
    d = np.hypot(xs - 70.0, ys - 90.0)
    return (20 + 180 * np.clip(r + 0.5 - d, 0.0, 1.0)).astype(np.uint8)


def texture(shift=(0.0, 0.0)):
    y, x = np.mgrid[:97, :161].astype(np.float64)
    x, y = x - shift[0], y - shift[1]
    image = (100 + 25 * np.sin(x * 0.17 + y * 0.13) + 20 * np.cos(x * 0.08 - y * 0.21)
             + 15 * np.sin(x * 0.31 + y * 0.07) + 10 * np.cos(x * 0.03 + y * 0.39))
    return image.astype(np.float32)


def stripe(w=120, h=80):
    """A laser stripe crossing the columns, sloping downwards."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    centre = 25.0 + 0.2 * xs
    return (10 + 220 * np.exp(-0.5 * ((ys - centre) / 2.0) ** 2)).astype(np.uint8)


def bead_image(w=240, h=200, width=40.0, sigma=1.2):
    """A light bead through (120, 100) at 20 degrees, with a point and its tangent."""
    t = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    n = np.array([-t[1], t[0]])
    a = np.array([120.0, 100.0])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d = (xx - a[0]) * n[0] + (yy - a[1]) * n[1]
    erf = np.vectorize(math.erf)
    z = sigma * math.sqrt(2.0)
    box = 0.5 * (erf((0.5 * width - d) / z) - erf((-0.5 * width - d) / z))
    prior = a + np.outer(np.arange(-80.0, 80.1, 8.0), t) + 6.0 * n
    return np.round(40 + 140 * box).astype(np.uint8), prior.astype(np.float32)


def capsule(w=240, h=200, half=15.0, half_len=60.0):
    """A light capsule through (120, 100) at 20 degrees, with its far walls."""
    t = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    n = np.array([-t[1], t[0]])
    a = np.array([120.0, 100.0])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    q = np.stack([xx - a[0], yy - a[1]], axis=-1)
    s = np.clip(q @ t, -half_len, half_len)
    d = np.linalg.norm(q - s[..., None] * t, axis=-1) - half
    erf = np.vectorize(math.erf)
    image = np.round(40 + 70 * (1.0 + erf(-d / math.sqrt(2.0)))).astype(np.uint8)
    b = a + half_len * t
    return image, (tuple(b - half * n), tuple(b + half * n)), tuple(t)


def step_image(x_edge=99.5, w=200, h=160):
    cover = np.clip(np.arange(w) + 0.5 - x_edge, 0.0, 1.0)
    ramp = np.arange(h)[:, None] // 8
    return (np.round(200.0 - 160.0 * cover)[None, :] + ramp).astype(np.uint8)


def arc_points(n=40):
    """A noisy elliptical arc as (N, 2) float32."""
    t = np.linspace(0.2, 4.0, n)
    jitter = np.random.default_rng(5).normal(0, 0.05, (n, 2))
    pts = np.stack([50 + 30 * np.cos(t), 40 + 18 * np.sin(t)], axis=1)
    return (pts + jitter).astype(np.float32)


def polyline():
    x = np.arange(0.0, 60.0, 2.0)
    y = np.where(x < 30, 0.5 * x, 15.0) + np.random.default_rng(7).normal(0, 0.2, x.size)
    return np.stack([x, y], axis=1).astype(np.float32)


def pose():
    """A camera-from-reference transform: tilted, turned and shifted."""
    c, s = math.cos(0.3), math.sin(0.3)
    cx, sx = math.cos(0.1), math.sin(0.1)
    m = np.eye(4)
    m[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    )
    m[:3, 3] = [4.0, -7.0, 300.0]
    return m


def camera():
    return vm.CameraModel(
        vm.PinholeIntrinsics(500.0, 520.0, 60.0, 40.0),
        vm.BrownConrady5(k1=-0.1, k2=0.01),
    )


def pixels():
    return np.array([[10, 12], [80, 15], [70, 60], [20, 55], [44, 33]], np.float32)


AFFINE = np.array([[1, 0.1, 5], [-0.05, 1, 7], [0, 0, 1]], np.float32)
HOMOGRAPHY = np.array([[1, 0.1, 5], [-0.05, 1, 7], [1e-3, -2e-3, 1]], np.float32)


def rig_inputs(steps=4):
    """Three affine views 120 degrees apart and a few noisy increments."""
    rng = np.random.default_rng(1)
    hs = []
    for v in range(3):
        a = 2 * math.pi * v / 3
        c, s = math.cos(a), math.sin(a)
        centre = np.array([30.0 * c, 30.0 * s])
        matrix = 20.0 * np.array([[c, -s], [s, c]])
        h = np.eye(3)
        h[:2, :2] = matrix
        h[:2, 2] = np.array([640.0, 512.0]) - matrix @ centre
        hs.append(h)
    d_px = np.array([8.0, 1.0]) + rng.normal(0, 0.5, (steps, 3, 2))
    covariance = np.stack(
        [rng.uniform(0.01, 0.2, (steps, 3)), rng.uniform(-0.005, 0.005, (steps, 3)),
         rng.uniform(0.01, 0.2, (steps, 3))],
        axis=-1,
    )
    centroid = np.array([640.0, 512.0]) + rng.uniform(-200, 200, (steps, 3, 2))
    accepted = np.ones((steps, 3), dtype=bool)
    accepted[1, 0] = accepted[2, 2] = False
    closure = np.full((steps, 3), 0.01)
    closure[0, 1] = closure[3, 0] = 50.0
    return dict(plane_to_image=np.array(hs), d_px=d_px, covariance=covariance,
                centroid=centroid, accepted=accepted, closure=closure)


def external_path(frames=5):
    return np.stack([np.arange(frames) * 0.4, np.arange(frames) ** 2 * 0.03], axis=1)


def labels():
    """A label map of three regions of different shapes, and their number."""
    mask = np.zeros((40, 56), np.uint8)
    mask[3:12, 4:20] = 255
    mask[18:36, 8:13] = 255
    mask[20:25, 30:52] = 255
    found, n = vm.label_components(mask)
    assert n == 3
    return found


# ---------------------------------------------------------------------------
# Cases: name -> (call, arrays, permutation_invariant)
# ---------------------------------------------------------------------------

CASES: dict = {}


def case(name, call, permutation_invariant=False, **arrays):
    """`name` is the callable, optionally with a `[variant]`; `arrays` holds a C-ordered
    value for each of its array parameters. `permutation_invariant` marks a result that
    reads only the histogram, or a symmetric matrix, so that a misread cannot show."""
    assert name not in CASES
    CASES[name] = (call, arrays, permutation_invariant)


def graph_data(g):
    return [g.num_nodes, g.num_edges, g.polylines(), g.edge_lengths()]


def line_data(line):
    return [line.axis, line.samples, line.points()]


def model_data(model):
    return [model.origin, model.point_counts, model.reference_geometry(0)]


# Images ----------------------------------------------------------------------

case("Contrast.resolve_for", lambda img: vm.Contrast.fraction_of_range(0.1).resolve_for(img),
     permutation_invariant=True, img=noise())
case("detect_edges", lambda img: vm.detect_edges(img), img=bracket())
case("detect_edges[u16]", lambda img: vm.detect_edges(img),
     img=bracket().astype(np.uint16) * 200)
case("detect_edges[f32]", lambda img: vm.detect_edges(img),
     img=bracket().astype(np.float32) / 3)
case("Edge2DDetector.detect", lambda img: vm.Edge2DDetector().detect(img), img=bracket())
case("detect_line_segments", lambda img: vm.detect_line_segments(img), img=bracket())
case("LsdDetector.detect", lambda img: vm.LsdDetector().detect(img), img=bracket())
case("build_contour_graph", lambda img: graph_data(vm.build_contour_graph(img)),
     img=bracket())
case("iso_contours", lambda img: vm.iso_contours(img, 120.0), img=bracket())
case("extract_laser_line", lambda img: line_data(vm.extract_laser_line(
    img, vm.LaserExtractConfig(axis="cols"))), img=stripe())
case("LaserExtractor.extract_line", lambda img: line_data(vm.LaserExtractor().extract_line(
    img, vm.LaserExtractConfig(axis="cols"))), img=stripe())

case("box_mean", lambda img: vm.box_mean(img, 2), img=noise())
case("binomial", lambda img: vm.binomial(img, 4), img=noise())
case("gaussian", lambda img: vm.gaussian(img, 1.5), img=noise())
case("median", lambda img: vm.median(img, 1), img=noise())
for _name in ["erode_gray", "dilate_gray", "open_gray", "close_gray", "morph_gradient",
              "top_hat", "black_hat"]:
    case(_name, lambda img, f=getattr(vm, _name): f(img, 2), img=noise())
    case(f"FilterWorkspace.{_name}",
         lambda img, m=_name: getattr(vm.FilterWorkspace(), m)(img, 2), img=noise())
case("local_stats", lambda img, mask: vm.local_stats(img, 2, mask),
     img=noise(), mask=keep_mask((40, 56), (slice(3, 9), slice(20, 31))))
case("local_stats[f32]", lambda img, mask: vm.local_stats(img, 2, mask),
     img=noise().astype(np.float32) / 3, mask=keep_mask((40, 56), (slice(3, 9), slice(20, 31))))
case("FilterWorkspace.local_stats", lambda img, mask: vm.FilterWorkspace().local_stats(
    img, 2, mask), img=noise(), mask=keep_mask((40, 56), (slice(3, 9), slice(20, 31))))


def learned(image=None, mask=None):
    """A reference of three images, or of those and `image`."""
    model = vm.ReferenceModel(56, 40)
    for k in range(3):
        model.add((noise() // 4 + k).astype(np.uint8))
    if image is not None:
        model.add(image, mask)
    return model


def reference_data(model):
    return [model.images, model.mean(), model.spread(), model.count()]


case("ReferenceModel.add", lambda image, mask: reference_data(learned(image, mask)),
     image=noise(), mask=keep_mask((40, 56), (slice(3, 9), slice(20, 31))))
case("ReferenceModel.add[u16]", lambda image, mask: reference_data(learned(image, mask)),
     image=noise().astype(np.uint16) * 9, mask=keep_mask((40, 56), (slice(3, 9), slice(20, 31))))
case("SurfaceInspector.inspect", lambda image, mask: vm.SurfaceInspector(learned()).inspect(
    image, mask), image=noise(), mask=keep_mask((40, 56), (slice(3, 9), slice(20, 31))))
case("FilterWorkspace.box_mean", lambda img: vm.FilterWorkspace().box_mean(img, 2),
     img=noise())
case("FilterWorkspace.binomial", lambda img: vm.FilterWorkspace().binomial(img, 4),
     img=noise())
case("FilterWorkspace.gaussian", lambda img: vm.FilterWorkspace().gaussian(img, 1.5),
     img=noise())
case("FilterWorkspace.median", lambda img: vm.FilterWorkspace().median(img, 1),
     img=noise())
for _name in ["erode_binary", "dilate_binary", "open_binary", "close_binary", "thin_binary",
              "chamfer_distance", "euclidean_distance"]:
    case(_name, lambda img, f=getattr(vm, _name): f(img), img=(noise() > 90).astype(np.uint8))

# Preparation -----------------------------------------------------------------

case("combine_images", lambda a, b: vm.combine_images(a, "abs_diff", b),
     a=noise(), b=noise()[::-1].copy())
case("linear_map", lambda img: vm.linear_map(img, 0.5, 3.0), img=noise())
case("stretch_contrast", lambda img, mask: vm.stretch_contrast(img, mask=mask),
     img=noise(), mask=(noise() % 7 > 3).astype(np.uint8))
case("to_luma", lambda img: vm.to_luma(img, "bgr"),
     img=np.stack([noise(), noise() // 2, noise() // 3], axis=2))
case("check_image", lambda img, mask: vm.check_image(img, (0, 255), mask),
     img=noise(), mask=(noise() % 7 > 0).astype(np.uint8))


def shading(correction):
    return [correction.level, correction.limited, correction.gain]


case("ShadingCorrection.from_flat",
     lambda flat, dark: shading(vm.ShadingCorrection.from_flat(flat, dark, max_gain=4.0)),
     flat=noise(), dark=noise() // 9)
case("ShadingCorrection.from_image",
     lambda img, mask: shading(vm.ShadingCorrection.from_image(img, mask=mask)),
     img=noise(), mask=(noise() % 7 > 0).astype(np.uint8))
case("ShadingCorrection.apply",
     lambda img: vm.ShadingCorrection.from_flat(noise() // 2 + 60).apply(img), img=noise())

# Segmentation ----------------------------------------------------------------

case("threshold_band", lambda img: vm.threshold_band(img, 60, 120), img=noise())
case("threshold_hysteresis", lambda img: vm.threshold_hysteresis(img, 90, 200), img=noise())
case("threshold_local_contrast", lambda img: vm.threshold_local_contrast(img, 3), img=noise())
case("combine_masks", lambda a, b: vm.combine_masks(a, "subtract", b),
     a=(noise() > 90).astype(np.uint8), b=(noise() % 7 > 3).astype(np.uint8))
case("invert_mask", lambda mask: vm.invert_mask(mask), mask=(noise() > 90).astype(np.uint8))
case("fill_holes", lambda mask: vm.fill_holes(mask), mask=(noise() > 90).astype(np.uint8))
case("keep_regions", lambda label_img: vm.keep_regions(label_img, [1, 3]), label_img=labels())
case("remove_border_regions", lambda label_img: vm.remove_border_regions(label_img),
     label_img=labels())
case("inscribed_circles", lambda label_img: vm.inscribed_circles(label_img, 3),
     label_img=labels())
case("gray_features", lambda label_img, img: vm.gray_features(label_img, 3, img),
     label_img=labels(), img=noise(labels().shape))
case("otsu_threshold", lambda img: vm.otsu_threshold(img), permutation_invariant=True,
     img=noise())
case("Segmenter.otsu_threshold", lambda img: vm.Segmenter().otsu_threshold(img),
     permutation_invariant=True, img=noise())
case("threshold_binary", lambda img: vm.threshold_binary(img, 128), img=noise())
case("Segmenter.threshold_binary", lambda img: vm.Segmenter().threshold_binary(img, 128),
     img=noise())
case("adaptive_threshold", lambda img: vm.adaptive_threshold(img, radius=3), img=noise())
case("Segmenter.adaptive_threshold",
     lambda img: vm.Segmenter().adaptive_threshold(img, 3), img=noise())
case("label_components", lambda img: vm.label_components(img),
     img=(noise() > 180).astype(np.uint8))
case("Segmenter.label_components", lambda img: vm.Segmenter().label_components(img, 8),
     img=(noise() > 180).astype(np.uint8))
case("boundaries_of_mask", lambda img: vm.boundaries_of_mask(img),
     img=(noise() > 180).astype(np.uint8))
case("component_stats", lambda label_img: vm.component_stats(label_img, 3),
     label_img=labels())
case("Segmenter.component_stats",
     lambda label_img: vm.Segmenter().component_stats(label_img, 3, 1), label_img=labels())
case("blob_features", lambda label_img: vm.blob_features(label_img, 3), label_img=labels())
case("Segmenter.blob_features",
     lambda label_img: vm.Segmenter().blob_features(label_img, 3), label_img=labels())
case("boundaries", lambda label_img: vm.boundaries(label_img, 3), label_img=labels())
_gradient = np.abs(np.gradient(bracket().astype(np.float32), axis=1)).astype(np.float32)
case("watershed", lambda relief: vm.watershed(relief, [(10, 10), (100, 60)]),
     relief=_gradient)
case("Segmenter.watershed",
     lambda relief: vm.Segmenter().watershed(relief, [(10, 10), (100, 60)]),
     relief=_gradient)

# 1-D signals and profiles ----------------------------------------------------

_signal = np.concatenate([np.full(12, 10.0), [40, 90, 150], np.full(20, 180.0),
                          [120, 50], np.full(9, 20.0)]).astype(np.float32)
case("Edge1DDetector.detect", lambda signal: vm.Edge1DDetector().detect(signal),
     signal=_signal)
case("Edge1DDetector.smooth", lambda signal: vm.Edge1DDetector().smooth(signal),
     signal=_signal)
case("LevelCrossing1D.end_levels",
     lambda signal: vm.LevelCrossing1D().end_levels(signal, 5), signal=_signal)
case("LevelCrossing1D.crossings",
     lambda signal: vm.LevelCrossing1D().crossings(signal, 100.0), signal=_signal)
case("LevelCrossing1D.half_contrast",
     lambda signal: vm.LevelCrossing1D().half_contrast(signal, 13.0), signal=_signal)
case(
    "ProfileSampler.sample",
    lambda img, points, normals, offsets, mask: vm.ProfileSampler().sample(
        img, points, normals, offsets, mask=mask),
    img=noise(),
    points=np.array([[10, 12], [30, 14], [42, 30]], np.float32),
    normals=np.array([[1, 0.2], [0.3, 1], [-1, 0.5]], np.float32),
    offsets=np.array([-3, -1, 0, 2, 5], np.float32),
    mask=keep_mask((40, 56), (slice(8, 16), slice(10, 20))),
)

# Calipers and metrology ------------------------------------------------------


def caliper():
    return vm.Caliper.rect((99.0, 62.0), 0.1, 20.0, 10.0)


case("Caliper.measure", lambda img: caliper().measure(img), img=step_image())
case("Caliper.measure_pairs", lambda img: vm.Caliper.rect(
    (75.0, 80.0), 0.0, 40.0, 5.0).measure_pairs(img), img=bracket())
case("Caliper.explain", lambda img: caliper().explain(img), img=step_image())


def metrology():
    model = vm.MetrologyModel()
    model.add(vm.MetrologyObject(vm.MetrologyShape.line((99.5, 20.0), (99.5, 120.0))))
    return model


case("MetrologyModel.apply", lambda image: metrology().apply(image, 0.0, 0.0),
     image=step_image())
case("MetrologyModel.explain", lambda image: metrology().explain(image, 0.0, 0.0),
     image=step_image())

# Trackers ---------------------------------------------------------------------

def masked_bead_tracker():
    stage = dict(derivative="continuous")
    return vm.BeadTracker(vm.BeadConfig(
        track=vm.BeadCaliper(**stage),
        measure=vm.BeadCaliper(max_offset=3.0, **stage)))


_bead, _prior = bead_image()
_bead_mask = keep_mask(_bead.shape, (slice(40, 110), slice(90, 130)))
for _suffix, _p in [("", _prior), ("[f64]", _prior.astype(np.float64))]:
    case(f"BeadTracker.track{_suffix}",
         lambda image, prior, mask: masked_bead_tracker().track(image, prior, mask=mask),
         image=_bead, prior=_p, mask=_bead_mask)
    case(f"BeadTracker.explain{_suffix}",
         lambda image, prior, mask: masked_bead_tracker().explain(image, prior, mask=mask),
         image=_bead, prior=_p, mask=_bead_mask)

_capsule, _walls, _heading = capsule()
case("BeadCapper.measure",
     lambda image, mask: vm.BeadCapper().measure(image, _walls, _heading, mask=mask),
     image=_capsule, mask=keep_mask(_capsule.shape, (slice(118, 126), slice(176, 186))))

_step_prior = np.array([[103.0, 20.0], [101.0, 90.0], [103.0, 140.0]], np.float32)
_step_mask = keep_mask((160, 200), (slice(60, 100), slice(80, 120)))
for _suffix, _p in [("", _step_prior), ("[f64]", _step_prior.astype(np.float64))]:
    case(f"EdgeTracker.track{_suffix}",
         lambda image, prior, mask: vm.EdgeTracker(vm.EdgeTrackConfig("any")).track(
             image, prior, mask),
         image=step_image(), prior=_p, mask=_step_mask)
    case(f"EdgeTracker.explain{_suffix}",
         lambda image, prior, mask: vm.EdgeTracker(vm.EdgeTrackConfig("any")).explain(
             image, prior, mask),
         image=step_image(), prior=_p, mask=_step_mask)

# Matching and scale -----------------------------------------------------------

ROI = (58.0, 38.0, 84.0, 84.0)
_model_mask = keep_mask((160, 200), (slice(30, 75), slice(95, 150)))
_scene = bracket(cx=112.0, cy=72.0)
case("ShapeModel.__init__",
     lambda image, mask: model_data(vm.ShapeModel(image, ROI, mask=mask)),
     image=bracket(), mask=_model_mask)
case("ShapeMatcher.find",
     lambda image: vm.ShapeMatcher().find(image, vm.ShapeModel(bracket(), ROI)),
     image=_scene)
case("find_shape_model",
     lambda model_image, scene_image, model_mask: vm.find_shape_model(
         model_image, ROI, scene_image, model_mask=model_mask),
     model_image=bracket(), scene_image=_scene, model_mask=_model_mask)

DISC_ROI = (30.0, 50.0, 80.0, 80.0)


def disc_model():
    return vm.ShapeModel(disc(30.0), DISC_ROI)


_moments = vm.MomentScaleConfig(polarity="bright_on_dark")
case("estimate_scale_moments",
     lambda scene: vm.estimate_scale_moments(disc_model(), scene, DISC_ROI, _moments),
     scene=disc(40.0))
case("estimate_scale_logpolar",
     lambda scene: vm.estimate_scale_logpolar(disc_model(), scene, (70.0, 90.0)),
     scene=disc(40.0))
case("find_scale_invariant_roi",
     lambda scene: vm.find_scale_invariant_roi(
         disc_model(), scene, DISC_ROI, vm.ScaleInvariantConfig(moments=_moments)),
     scene=disc(40.0))
case("find_scale_invariant_center",
     lambda scene: vm.find_scale_invariant_center(disc_model(), scene, (70.0, 90.0)),
     scene=disc(40.0))

# Correlation and registration -------------------------------------------------

RECT = (60.0, 40.0, 50.0, 40.0)
case("CorrTemplate.__init__",
     lambda image: vm.find(vm.CorrTemplate(image, RECT), _scene), image=bracket())
case("find", lambda scene: vm.find(vm.CorrTemplate(bracket(), RECT), scene), scene=_scene)
case("find_topk", lambda scene: vm.find_topk(vm.CorrTemplate(bracket(), RECT), scene, 2),
     scene=_scene)
case("displacement",
     lambda prev, curr: vm.displacement(
         prev, curr, vm.DisplacementConfig(window=(50.0, 30.0, 90.0, 80.0), search=(16, 12))),
     prev=bracket(), curr=_scene)

_previous_mask = keep_mask((97, 161), (slice(10, 40), slice(20, 90)))
_current_mask = keep_mask((97, 161), (slice(50, 80), slice(100, 150)))
for _name, _estimator in [("TranslationEstimator", vm.TranslationEstimator),
                          ("SimilarityEstimator", experimental.SimilarityEstimator)]:
    case(f"{_name}.estimate",
         lambda previous, current, previous_mask, current_mask, e=_estimator: e().estimate(
             previous, current, previous_mask=previous_mask, current_mask=current_mask),
         previous=texture(), current=texture((0.7, -0.3)),
         previous_mask=_previous_mask, current_mask=_current_mask)

# Points -----------------------------------------------------------------------

for _name in ["fit_line", "fit_circle", "fit_ellipse"]:
    case(_name, lambda pts, f=getattr(vm, _name): f(pts), pts=arc_points())
    case(f"Fitter.{_name}", lambda pts, m=_name: getattr(vm.Fitter(), m)(pts),
         pts=arc_points())




def _side(start, end, n=6):
    """Points from `start` to `end`, unevenly spread and off the line by up to 0.1."""
    t = np.linspace(0.1, 0.9, n)[:, None] ** 1.2
    off = np.random.default_rng(11).uniform(-0.1, 0.1, (n, 2))
    return (np.array(start) + t * (np.array(end) - start) + off).astype(np.float32)


def _end(cx, sign, n=7):
    a = np.linspace(-1.2, 1.3, n)
    return np.stack([cx + sign * 15 * np.cos(a), 40 + 15 * np.sin(a)], axis=1).astype(np.float32)


# The array under test is the first part; the others stay as they are.
case("fit_rect",
     lambda sides: vm.fit_rect([sides, _side((90, 60), (10, 60)), _side((10, 60), (10, 20)),
                                _side((10, 20), (90, 20))]),
     sides=_side((90, 20), (90, 60)))
case("fit_slot",
     lambda sides, ends: vm.fit_slot([sides, _side((30, 25), (80, 25))], [ends, _end(30, -1)]),
     sides=_side((80, 55), (30, 55)), ends=_end(80, 1))

# A known shape refuses a covariance that is not symmetric. A point keeps it, which shows a
# transposed reading; the same code reads all three.
case("Line.known", lambda covariance: vm.Line.known((1, 2), (1, 0), (0, 5), covariance),
     permutation_invariant=True, covariance=np.array([[0.1, 0.02], [0.02, 0.4]]))
case("Circle.known", lambda covariance: vm.Circle.known((1, 2), 3, covariance),
     permutation_invariant=True,
     covariance=np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]))
case("MeasuredPoint.__init__", lambda covariance: vm.MeasuredPoint(1, 2, covariance),
     covariance=np.array([[0.1, 0.02], [0.03, 0.4]]))


def fit_data(fit):
    return [fit.matrix(), fit.rms, fit.max_dev, fit.inliers]


_dst = (arc_points() @ np.array([[0.9, 0.2], [-0.2, 0.9]], np.float32)
        + np.random.default_rng(9).normal(0, 0.5, (40, 2))).astype(np.float32)
_weights = np.linspace(0.05, 3.0, 40, dtype=np.float32)
for _name in ["fit_rigid", "fit_similarity"]:
    case(_name,
         lambda src, dst, weights, f=getattr(vm, _name): fit_data(f(src, dst, weights)),
         src=arc_points(), dst=_dst, weights=_weights)

case("smooth_polyline", lambda points: vm.smooth_polyline(points, 2.0), points=polyline())
case("simplify_polyline_rdp", lambda points: vm.simplify_polyline_rdp(points, 0.5),
     points=polyline())
case("segment_polyline", lambda points: vm.segment_polyline(points), points=polyline())
for _suffix, _dtype in [("", np.float32), ("[f64]", np.float64)]:
    case(f"Curve.__init__{_suffix}",
         lambda points: [vm.Curve(points).points, vm.Curve(points).length],
         points=polyline().astype(_dtype))

# Geometry: matrices and camera points -----------------------------------------

case("Map.affine", lambda matrix: vm.Map.affine(56, 40, matrix).apply(noise()),
     matrix=AFFINE)
case("Map.projective", lambda matrix: vm.Map.projective(56, 40, matrix).apply(noise()),
     matrix=HOMOGRAPHY)
case("Map.apply", lambda img: vm.Map.affine(56, 40, AFFINE).apply(img), img=noise())
case("Map.apply_with_mask",
     lambda img: vm.Map.affine(56, 40, AFFINE).apply_with_mask(img), img=noise())

case("pixel_to_plane",
     lambda pose, pixels: vm.pixel_to_plane(camera(), pose, vm.Plane3.xy(), pixels),
     pose=pose(), pixels=pixels())
case("plane_to_pixel",
     lambda pose, points_mm: vm.plane_to_pixel(camera(), pose, points_mm),
     pose=pose(), points_mm=pixels())
case("plane_grid_map",
     lambda pose: vm.plane_grid_map(camera(), pose, vm.PlaneGrid(
         origin_mm=(-20.0, -15.0), mm_per_px=1.0, w=56, h=40)).apply(noise((80, 120))),
     pose=pose())
case("pixel_to_ray", lambda pixels: vm.pixel_to_ray(camera(), pixels), pixels=pixels())
case("ray_plane_intersect",
     lambda dirs: vm.ray_plane_intersect((1.0, 2.0, 0.0), dirs, vm.Plane3((0, 0, 1), -50.0)),
     dirs=np.array([[0.1, 0.2, 1], [-0.3, 0.1, 0.9], [0.2, -0.4, 1.1], [0.0, 0.1, 1.0]],
                   np.float32))
case("Curve.to_plane",
     lambda pose: vm.Curve(pixels()).to_plane(camera(), pose, vm.Plane3.xy()).points,
     pose=pose())


def laser_profile(pose):
    line = vm.extract_laser_line(stripe(), vm.LaserExtractConfig(axis="cols"))
    plane = vm.LaserPlane((0.0, 0.8, 0.6), -150.0)
    return vm.laser_line_to_profile(camera(), plane, line, pose=pose).points()


case("laser_line_to_profile", laser_profile, pose=pose())

# Laser profiles and height maps -------------------------------------------------


def section(n=60):
    """A profile over two levels, `(N, 3)`, with one scan line without a point."""
    x = 0.1 * np.arange(n, dtype=np.float32)
    z = np.where(x < 3, 0.0, 1.5) + 0.01 * np.sin(2.4 * np.arange(n))
    rows = np.stack([x, 0.2 * x, z], axis=1).astype(np.float32)
    rows[7] = np.nan
    return rows


def grid(width=60, height=20):
    return vm.HeightGrid((0.0, -1.0), (0.1, 0.2), width, height)


def relief(width=60, height=20):
    """A plate with a pad and a missing cell."""
    row, col = np.mgrid[:height, :width]
    z = 0.01 * col + 0.02 * row + 0.01 * np.sin(2.4 * col + 1.7 * row)
    z = np.where((col > 30) & (row > 8), z + 0.8, z).astype(np.float32)
    z[3, 5] = np.nan
    return z


def pad_mask(width=60, height=20):
    row, col = np.mgrid[:height, :width]
    return ((col > 32) & (row > 10)).astype(np.uint8)


def map_of(heights):
    return vm.HeightMap.from_image(grid(), heights)


def add_to_map(method, *args):
    made = vm.HeightMap(grid())
    return [getattr(made, method)(*args), made.image, made.counts]


def turned():
    """A pose that keeps `section()` over the grid."""
    c, s = np.cos(0.1), np.sin(0.1)
    return np.array([[c, -s, 0.0, 0.3], [s, c, 0.0, -0.2], [0.0, 0.0, 1.0, 0.1], [0.0, 0.0, 0.0, 1.0]])


case("Profile.__init__", lambda points: vm.Profile(points).points, points=section()[:, ::2].copy())
case("Profile.from_points", lambda points: vm.Profile.from_points(points, vm.ProfileFrame.xz()).points,
     points=section())
case("fit_plane", lambda pts: vm.fit_plane(pts),
     pts=np.random.default_rng(1).normal(size=(40, 3)).astype(np.float32))
case("HeightMap.from_image", lambda heights: map_of(heights).image, heights=relief())
case("HeightMap.add", lambda points, map_from_points: add_to_map("add", points, map_from_points),
     points=section(), map_from_points=turned())
case("HeightMap.add_at", lambda points: add_to_map("add_at", points, (0.0, 0.2, 0.0), 3.0),
     points=section())
case("HeightMap.plane", lambda mask: map_of(relief()).plane(mask), mask=pad_mask())
case("HeightMap.flatness",
     lambda mask: map_of(relief()).flatness(map_of(relief()).plane(), mask), mask=pad_mask())
case("HeightMap.volume",
     lambda mask: map_of(relief()).volume(map_of(relief()).plane(), mask), mask=pad_mask())

# Rig --------------------------------------------------------------------------


def estimate(**arrays):
    # `closure` is read only with a closure limit.
    return vm.RigPoseEstimator(vm.RigPoseConfig(max_closure_px=1.0)).estimate(**arrays)


case("RigPoseEstimator.estimate", lambda **a: estimate(**a), **rig_inputs())
case("RigTrajectory.path_length_ratio",
     lambda external: estimate(**rig_inputs()).path_length_ratio((1.0, 2.0), external),
     external=external_path())
case("RigSmoothed.path_length_ratio",
     lambda external: vm.RigPoseEstimator().smooth(estimate(**rig_inputs()))
     .path_length_ratio((1.0, 2.0), external),
     external=external_path())


# ---------------------------------------------------------------------------
# Enumeration from the stubs
# ---------------------------------------------------------------------------


def stubbed():
    """`(module, qualified name, FunctionDef, names of array type aliases)` for every
    function and method the two stubs declare."""
    out = []
    for module, stem in [(vm, "__init__"), (experimental, "experimental")]:
        tree = ast.parse((res.files("vision_metrology") / f"{stem}.pyi").read_text())
        aliases = {"NDArray", "ndarray"}
        for node in tree.body:
            if isinstance(node, ast.Assign) and mentions(node.value, aliases):
                aliases |= {t.id for t in node.targets}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                out.append((module, node.name, node, aliases))
            elif isinstance(node, ast.ClassDef):
                # A constructor is `__new__` in the stubs; the cases call it `__init__`.
                out += [(module, f"{node.name}.{f.name.replace('__new__', '__init__')}", f,
                         aliases)
                        for f in node.body if isinstance(f, ast.FunctionDef)]
    return out


def mentions(annotation, aliases):
    return any(
        (isinstance(n, ast.Name) and n.id in aliases)
        or (isinstance(n, ast.Attribute) and n.attr in aliases)
        for n in ast.walk(annotation)
    )


def parameters(fn):
    a = fn.args
    return [p for p in a.posonlyargs + a.args + a.kwonlyargs if p.arg not in ("self", "cls")]


def array_parameters():
    """Name -> the parameters the stubs type as an array."""
    found = {}
    for _, name, fn, aliases in stubbed():
        arrays = {p.arg for p in parameters(fn)
                  if p.annotation is not None and mentions(p.annotation, aliases)}
        if arrays:
            found[name] = arrays
    return found


def test_every_array_parameter_has_a_case():
    wanted = array_parameters()
    covered = {}
    for name, (_, arrays, _) in CASES.items():
        covered.setdefault(name.split("[")[0], []).append(set(arrays))
    assert set(EXEMPT) <= set(wanted), "an exemption for a callable that takes no array"
    assert not set(covered) & set(EXEMPT)
    assert set(wanted) - set(covered) - set(EXEMPT) == set(), "add a case for these"
    for name, variants in covered.items():
        for arrays in variants:
            assert arrays == wanted[name], f"{name}: a case must pass every array parameter"


def test_no_parameter_escapes_the_enumeration():
    """A parameter without a specific type could take an array and go unnoticed."""
    vague = []
    for _, name, fn, _ in stubbed():
        catch_all = [p for p in (fn.args.vararg, fn.args.kwarg) if p is not None]
        vague += [f"{name}({p.arg})" for p in parameters(fn) + catch_all
                  if p.annotation is None or mentions(p.annotation, {"Any", "object"})]
    assert vague == []


def test_every_runtime_callable_is_stubbed():
    """The enumeration above reads the stubs, so they must list every callable and
    parameter of the extension."""
    declared = {(m.__name__, name): {p.arg for p in parameters(fn)}
                for m, name, fn, _ in stubbed()}

    def check(module, name, obj):
        runtime = [p for p in inspect.signature(obj).parameters if p != "self"]
        if name.endswith(".__init__") and not runtime:
            return
        key = (module.__name__, name)
        assert key in declared, f"{name} is missing from the stub"
        assert set(runtime) == declared[key], f"{name}: the stub's parameters differ"

    for module in (vm, experimental):
        for name in dir(module):
            obj = getattr(module, name)
            if name.startswith("_") or inspect.ismodule(obj):
                continue
            if inspect.isbuiltin(obj):
                check(module, name, obj)
            elif inspect.isclass(obj) and not issubclass(obj, BaseException):
                if "__new__" in vars(obj):
                    check(module, f"{name}.__init__", obj)
                for member in vars(obj):
                    bound = getattr(obj, member)
                    if not member.startswith("_") and inspect.isroutine(bound):
                        check(module, f"{name}.{member}", bound)


@pytest.mark.parametrize("name", sorted(CASES))
def test_result_does_not_depend_on_memory_layout(name):
    call, arrays, permutation_invariant = CASES[name]
    assert all(a.flags.c_contiguous and a.flags.aligned for a in arrays.values())
    base = canon(call(**arrays))

    for parameter, value in arrays.items():
        for layout in LAYOUTS:
            got = canon(call(**{**arrays, parameter: layout(value)}))
            assert got == base, f"{layout.__name__} {parameter}"
        if permutation_invariant:
            continue
        # The case can tell a wrong reading from a right one.
        try:
            wrong = canon(call(**{**arrays, parameter: misread(value)}))
        except Exception:
            continue
        assert wrong != base, f"the case is blind to the layout of {parameter}"

    for layout in LAYOUTS:
        got = canon(call(**{p: layout(a) for p, a in arrays.items()}))
        assert got == base, f"{layout.__name__}, all arrays"


# ---------------------------------------------------------------------------
# Errors: shape and dtype
# ---------------------------------------------------------------------------

RGB = np.zeros((8, 9, 3), np.uint8)


@pytest.mark.parametrize("call", [
    lambda: vm.detect_edges(RGB),
    lambda: vm.ShapeModel(RGB, (0.0, 0.0, 8.0, 8.0)),
    lambda: vm.Map.affine(4, 4, AFFINE).apply(RGB),
], ids=["detect_edges", "ShapeModel", "Map.apply"])
def test_a_colour_image_is_refused_by_its_shape(call):
    refusal = r"expected a 2-D array, got dtype uint8 and shape \(8, 9, 3\)"
    with pytest.raises(ValueError, match=refusal):
        call()


def message(error):
    """The text with its notes: from Python 3.11 a note names the argument."""
    return "\n".join([str(error), *getattr(error, "__notes__", [])])


def shape_text(shape):
    return str(tuple(int(n) for n in shape))


def empty_shapes(shape):
    """`shape` with each axis in turn of length 0; for 2-D also 0x5, 5x0 and 0x0."""
    shapes = {shape[:i] + (0,) + shape[i + 1:] for i in range(len(shape))}
    if len(shape) == 2:
        shapes |= {(0, 5), (5, 0), (0, 0)}
    return sorted(shapes)


@pytest.mark.parametrize("name", sorted(CASES))
def test_an_empty_array_gives_a_result_or_a_typed_error(name):
    call, arrays, _ = CASES[name]
    variants = [{p: np.zeros(shape, a.dtype)}
                for p, a in arrays.items() for shape in empty_shapes(a.shape)]
    # Every 2-D array empty at once, as when a camera delivers nothing.
    variants += [{p: np.zeros(shape, a.dtype) for p, a in arrays.items() if a.ndim == 2}
                 for shape in [(0, 5), (5, 0), (0, 0)]]
    failures = []
    for replaced in variants:
        try:
            call(**{**arrays, **replaced})
        except Exception:  # typed: a `ValueError`, a rejected measurement and so on
            pass
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # a Rust panic is not an `Exception`
            shapes = {p: v.shape for p, v in replaced.items()}
            failures.append(f"{shapes}: {type(e).__name__}: {e}")
    assert failures == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_refused_array_is_named_by_dtype_and_shape(name):
    call, arrays, _ = CASES[name]
    failures = []
    for parameter, value in arrays.items():
        # Another dtype, or one dimension too many.
        dtypes = [np.bool_, np.int64, np.float64, np.complex64]
        for bad in [value.astype(d) for d in dtypes] + [value[..., None]]:
            tried = f"{parameter} {bad.dtype.name} {bad.shape}"
            try:
                call(**{**arrays, parameter: bad})
            except (TypeError, ValueError) as e:
                text = message(e)
                if not (re.search(rf"got dtype {bad.dtype.name}\b", text)
                        and f"shape {shape_text(bad.shape)}" in text):
                    failures.append(f"{tried}: {text!r}")
            else:
                if bad.dtype == np.complex64 or bad.ndim != value.ndim:
                    failures.append(f"{tried}: accepted")
    assert failures == []


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0, 0)])
@pytest.mark.parametrize("method", ["apply", "apply_with_mask"])
def test_a_map_needs_a_source_pixel_unless_the_border_is_constant(method, shape):
    apply = getattr(vm.Map.affine(4, 3, AFFINE), method)
    img = np.zeros(shape, np.uint8)
    for border_mode in ["clamp", "reflect101"]:
        with pytest.raises(ValueError, match=rf"shape \({shape[0]}, {shape[1]}\)"):
            apply(img, border_mode=border_mode)
    out = apply(img, border_mode="constant", border_constant=7.0)
    out = out[0] if method == "apply_with_mask" else out
    assert out.shape == (3, 4) and (out == 7).all()


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_masked_array_is_refused(name):
    """numpy would hand over the data and drop the mask: the masked values would count."""
    call, arrays, _ = CASES[name]
    for parameter, value in arrays.items():
        hidden = np.zeros(value.shape, bool)
        hidden.flat[0] = True
        # With masked elements, without any, and with a mask that is not there at all.
        for masked in [np.ma.array(value, mask=hidden), np.ma.array(value)]:
            with pytest.raises(TypeError, match=r"numpy\.ma masked array.*filled\(") as error:
                call(**{**arrays, parameter: masked})
            assert "mask would be ignored" in str(error.value), parameter


def test_a_masked_array_of_a_wrong_dtype_is_refused_as_masked():
    masked = np.ma.array(np.zeros((8, 8), np.int64))
    for call in [vm.detect_edges, lambda a: vm.box_mean(a, 1), vm.fit_line, vm.Curve]:
        with pytest.raises(TypeError, match="masked array"):
            call(masked)


def test_a_plain_array_subclass_is_still_accepted():
    class Frame(np.ndarray):
        pass

    img = bracket()
    assert canon(vm.box_mean(img.view(Frame), 2)) == canon(vm.box_mean(img, 2))


def test_a_bool_array_of_other_bytes_reads_as_true():
    """A `bool` view of other data holds bytes besides 0 and 1; numpy reads them as true."""
    arrays = rig_inputs()
    expected = canon(estimate(**arrays))
    bytes_ = arrays["accepted"].astype(np.uint8) * 2
    assert canon(estimate(**{**arrays, "accepted": bytes_.view(bool)})) == expected


def test_boundaries_states_no_upper_limit_on_labels():
    label_img = labels()
    label_img[0, 0] = -1
    with pytest.raises(ValueError, match="label -1") as error:
        vm.boundaries(label_img, 3)
    assert "1..=" not in str(error.value)


@pytest.mark.parametrize("call, parameter", [
    (lambda: vm.adaptive_threshold(RGB), "img"),
    (lambda: vm.box_mean(RGB, 1), "img"),
    (lambda: vm.displacement(RGB, bracket(), vm.DisplacementConfig(window=RECT)), "prev"),
], ids=["adaptive_threshold", "box_mean", "displacement"])
def test_a_colour_image_is_refused_by_a_uint8_function(call, parameter):
    with pytest.raises(TypeError) as error:
        call()
    assert "expected a 2-D uint8 array, got dtype uint8 and shape (8, 9, 3)" in message(error.value)
    if sys.version_info >= (3, 11):
        assert f"'{parameter}'" in message(error.value)


def test_wrong_dtype_of_a_typed_array_names_both_dtypes():
    with pytest.raises(TypeError, match=r"expected a 2-D uint8 array, got dtype float64 and shape"):
        vm.adaptive_threshold(np.zeros((4, 4)))
    with pytest.raises(TypeError, match=r"expected a 2-D float32 array, got dtype float64 and shape"):
        vm.Map.affine(4, 4, np.eye(3))


def test_wrong_dimensions_of_points_and_signals_name_the_shape():
    refusal = r"expected a 2-D float32 or float64 array, got dtype float32 and shape \(5,\)"
    with pytest.raises(TypeError, match=refusal):
        vm.fit_line(np.zeros(5, np.float32))
    with pytest.raises(TypeError, match=r"expected a 1-D \w+ array, got dtype \w+ and shape \(5, 2\)"):
        vm.Edge1DDetector().detect(np.zeros((5, 2), np.float32))
    for call in (lambda p: vm.fit_line(p), lambda p: vm.smooth_polyline(p, 1.0),
                 lambda p: vm.Curve(p)):
        with pytest.raises(ValueError, match=r"got \(?.*\(5, 3\)"):
            call(np.zeros((5, 3), np.float32))


# ---------------------------------------------------------------------------
# Errors: labels
# ---------------------------------------------------------------------------


def two_regions():
    label_img = np.zeros((10, 12), np.int32)
    label_img[2:5, 2:5] = 1
    label_img[7, 9] = 2
    return label_img


LABEL_FUNCTIONS = [
    vm.component_stats, vm.blob_features, vm.boundaries, vm.inscribed_circles,
    lambda labels, n: vm.Segmenter().component_stats(labels, n, 1),
    vm.Segmenter().blob_features,
]
LABEL_IDS = ["component_stats", "blob_features", "boundaries", "inscribed_circles",
             "Segmenter.component_stats", "Segmenter.blob_features"]


@pytest.mark.parametrize("function", LABEL_FUNCTIONS, ids=LABEL_IDS)
def test_a_negative_label_is_refused(function):
    label_img = two_regions()
    label_img[0, 3] = -1
    with pytest.raises(ValueError, match=r"label -1 at \(x=3, y=0\)") as error:
        function(label_img, 2)
    assert ("1..=2" in str(error.value)) == (function is not vm.boundaries)


@pytest.mark.parametrize(
    "function", [f for f in LABEL_FUNCTIONS if f is not vm.boundaries],
    ids=[i for i in LABEL_IDS if i != "boundaries"])
@pytest.mark.parametrize("n_labels", [0, 1])
def test_a_label_above_n_labels_is_refused(function, n_labels):
    first = r"label 1 at \(x=2, y=2\)" if n_labels == 0 else r"label 2 at \(x=9, y=7\)"
    with pytest.raises(ValueError, match=rf"{first}.*0 for background.*n_labels = {n_labels}"):
        function(two_regions(), n_labels)


def test_boundaries_takes_any_non_negative_label():
    """`boundaries` allocates nothing per label: any positive value is a region."""
    loops = vm.boundaries(two_regions() * 7, 1)
    assert [loop.label for loop in loops] == [7, 14]


def test_every_labelling_feeds_every_measurement():
    relief = np.zeros((20, 24), np.float32)
    relief[:, 10] = 10.0
    image = np.zeros((40, 60), np.uint8)
    image[:, 30:] = 200
    for labels_, n in (
        vm.watershed(relief, [(2, 2), (17, 17)]),
        vm.grow_regions(vm.build_contour_graph(image, connectivity=4)),
        vm.label_components(two_regions().astype(np.uint8)),
    ):
        assert (labels_.dtype, labels_.min(), labels_.max(), n) == (np.int32, 0, 2, 2)
        assert [s.label for s in vm.component_stats(labels_, n)] == [1, 2]
        assert [b.label for b in vm.blob_features(labels_, n)] == [1, 2]
        assert [b.label for b in vm.boundaries(labels_, n)] == [1, 2]


def test_a_bounding_box_selects_its_component():
    labels_, n = vm.label_components(two_regions().astype(np.uint8))
    for s in vm.component_stats(labels_, n) + vm.blob_features(labels_, n):
        x, y, w, h = (int(v) for v in (s.bbox_x, s.bbox_y, s.bbox_w, s.bbox_h))
        assert np.count_nonzero(labels_[y : y + h, x : x + w] == s.label) == s.pixel_count
        assert np.count_nonzero(labels_ == s.label) == s.pixel_count


# ---------------------------------------------------------------------------
# Coordinates: float64 is accepted and rounded to float32
# ---------------------------------------------------------------------------

COORDINATES = {"pts", "points", "src", "dst", "pixels", "points_mm", "normals", "prior", "dirs"}
COORDINATE_ARGUMENTS = [(name, p) for name, (_, arrays, _) in sorted(CASES.items())
                        for p in arrays if p in COORDINATES]


def test_no_coordinate_parameter_is_stubbed_as_float32_only():
    assert [f"{name}({p.arg})" for _, name, fn, _ in stubbed() for p in parameters(fn)
            if p.annotation is not None and mentions(p.annotation, {"PointsF32"})] == []


@pytest.mark.parametrize("name, parameter", COORDINATE_ARGUMENTS)
def test_float64_coordinates_give_the_float32_result(name, parameter):
    call, arrays, _ = CASES[name]
    single = arrays[parameter].astype(np.float32)
    assert canon(call(**{**arrays, parameter: single.astype(np.float64)})) == canon(
        call(**{**arrays, parameter: single}))


@pytest.mark.parametrize("name, parameter", COORDINATE_ARGUMENTS)
def test_a_finite_coordinate_beyond_float32_is_refused(name, parameter):
    call, arrays, _ = CASES[name]
    huge = arrays[parameter].astype(np.float64)
    huge[1, 0] = -1e39
    with pytest.raises(ValueError, match="-1e39, which overflows float32"):
        call(**{**arrays, parameter: huge})


@pytest.mark.parametrize("name, parameter", COORDINATE_ARGUMENTS)
def test_a_nan_coordinate_reaches_the_operator(name, parameter):
    call, arrays, _ = CASES[name]
    holed = arrays[parameter].astype(np.float64)
    holed[1, 0] = np.nan
    try:
        call(**{**arrays, parameter: holed})
    except Exception as e:  # the operator's own report; a Rust panic is not an `Exception`
        assert "overflows" not in str(e)


def test_millimetres_from_pixel_to_plane_go_straight_into_a_fit():
    camera = vm.CameraModel(vm.PinholeIntrinsics(500.0, 500.0, 60.0, 40.0))
    pose = np.eye(4)
    pose[2, 3] = 300.0
    t = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    rim = np.stack([60.0 + 30.0 * np.cos(t), 40.0 + 30.0 * np.sin(t)], axis=1)
    millimetres = vm.pixel_to_plane(camera, pose, vm.Plane3.xy(), rim)
    assert millimetres.dtype == np.float64
    circle = vm.fit_circle(millimetres)
    np.testing.assert_allclose([circle.cx, circle.cy, circle.r], [0.0, 0.0, 18.0], atol=1e-3)
    assert vm.Fitter().fit_circle(millimetres).r == circle.r
