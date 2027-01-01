"""One function per operator: settings in, geometry out.

Each takes the grey image, the settings (the defaults below, changed by the case) and the case's
`inputs`, and returns `(layers, summary)`. Nothing is thinned or capped here: a gap in the drawing
is a gap in the result. Coordinates are the library's, with pixel centres at whole numbers.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import vision_metrology as vm


@dataclass
class Layer:
    """One thing to draw. `items` are flat `[x0, y0, x1, y1, ...]` lists for "lines" and one
    `[x, y]` each for "points"; `facts` holds one value per item under each name. Item `i` has the
    id `<layer>:<i>`. The colour "cycle" gives neighbours in the list different colours."""

    id: str
    label: str
    shape: str
    items: list
    colour: str = "feature"
    dashed: bool = False
    visible: bool = True
    facts: dict[str, list] = field(default_factory=dict)


def flat(points) -> list[float]:
    return np.asarray(points, dtype=np.float64).round(4).ravel().tolist()


def rounded(values, digits: int = 3) -> list:
    return [None if v is None or not np.isfinite(v) else round(float(v), digits) for v in values]


def arc_points(piece) -> list[float]:
    """An arc as chords that stay within 0.02 px of it."""
    c = piece.circle
    step = 2 * np.arccos(max(0.0, 1 - 0.02 / max(c.r, 0.04)))
    n = int(np.ceil(abs(piece.sweep_angle) / step)) + 1
    t = piece.start_angle + np.linspace(0, piece.sweep_angle, max(n, 2))
    return flat(np.stack([c.cx + c.r * np.cos(t), c.cy + c.r * np.sin(t)], 1))


def pick(settings: dict, *names: str) -> dict:
    return {n: settings[n] for n in names}


EDGE = {"smooth_kind": "binomial3", "low_thresh": None, "high_thresh": None,
        "subpix": "parabolic_along_normal"}


def edge_points(img, s, inputs):
    edgels = vm.detect_edges(img, vm.Edge2DConfig(**pick(s, *EDGE)))
    layer = Layer("edge", "Edge points", "points", [flat((e.x, e.y)) for e in edgels],
                  facts={"strength": rounded((e.strength for e in edgels), 1)})
    return [layer], {"edge points": len(edgels)}


def contour_graph(img, s, inputs):
    graph = vm.build_contour_graph(img, vm.Edge2DConfig(**pick(s, *EDGE)),
                                   min_component_size=s["min_component_size"])
    chains = graph.chains(max_gap=s["max_gap"], min_radius=s["min_radius"])
    found = graph.segment_primitives(vm.ContourSegmentConfig(**pick(
        s, "max_line_dev", "max_arc_dev", "min_segment_points")))
    # Release 0.5 returns a list of pieces and is silent about the rest.
    pieces = [p for one in found for p in getattr(one, "primitives", one)]
    stretches = [(line, u) for line, one in zip(graph.polylines(), found, strict=True)
                 for u in getattr(one, "unexplained", [])]
    left = [(line[i % len(line)], u.reason) for line, u in stretches for a, b in [u.range]
            for i in range(a, (b if b >= a else b + len(line)) + 1)]
    lines = [p for p in pieces if p.kind == "line"]
    arcs = [p for p in pieces if p.kind == "arc"]
    fit = {"rms": lambda ps: rounded(p.rms for p in ps),
           "largest distance": lambda ps: rounded(p.max_dev for p in ps)}
    ends = [q for c in chains if not c.closed for q in (c.points[0], c.points[-1])]
    polylines = graph.polylines()
    loops = graph.edge_is_loops()
    layers = [
        Layer("line", "Line pieces", "lines", [flat((p.start, p.end)) for p in lines], "series-1",
              facts={name: f(lines) for name, f in fit.items()}),
        Layer("arc", "Arc pieces", "lines", [arc_points(p) for p in arcs], "series-2",
              facts={"radius": rounded(p.circle.r for p in arcs),
                     **{name: f(arcs) for name, f in fit.items()}}),
        Layer("unexplained", "Neither line nor arc", "points", [flat(p) for p, _ in left], "defect",
              facts={"reason": [why for _, why in left]}),
        Layer("piece-end", "Ends of pieces", "points",
              [flat(q) for p in pieces for q in (p.start, p.end)], "label"),
        Layer("chain", "Chains", "lines",
              [flat(np.vstack([c.points, c.points[:1]]) if c.closed else c.points) for c in chains],
              "cycle", visible=False,
              facts={"points": [len(c.points) for c in chains],
                     "polylines": [len(c.edges) for c in chains],
                     "closed": [c.closed for c in chains]}),
        Layer("chain-end", "Ends of chains", "points", [flat(q) for q in ends], "label",
              visible=False),
        Layer("polyline", "Polylines before joining", "lines",
              [flat(np.vstack([p, p[:1]]) if loop else p)
               for p, loop in zip(polylines, loops, strict=True)],
              "cycle", visible=False, facts={"length": rounded(graph.edge_lengths(), 1)}),
    ]
    return layers, {"lines": len(lines), "arcs": len(arcs), "unexplained": len(stretches),
                    "chains": len(chains)}


def line_segments(img, s, inputs):
    s = dict(s)
    tolerance = s.pop("angle_tolerance_deg")
    if hasattr(vm.LsdConfig, "ang_th"):  # in degrees up to release 0.5.0
        s["ang_th"] = tolerance
    else:
        s["angle_tolerance"] = math.radians(tolerance)
    found = vm.detect_line_segments(img, vm.LsdConfig(**s))
    ends = [(p.x1, p.y1, p.x2, p.y2) for p in found]
    layers = [
        Layer("segment", "Segments", "lines", [flat(e) for e in ends], "cycle",
              facts={"length": rounded((p.length for p in found), 1),
                     "width": rounded((p.width for p in found), 2),
                     "log10 false alarms": rounded((p.nfa for p in found), 1)}),
        Layer("segment-end", "Ends of segments", "points",
              [flat(q) for e in ends for q in (e[:2], e[2:])], "label"),
    ]
    return layers, {"segments": len(found)}


def laser_line(img, s, inputs):
    config = {k: v for k, v in s.items() if v is not None}  # so that an older version runs as well
    line = vm.LaserExtractor().extract_line(img, vm.LaserExtractConfig(**config))
    rows = s["axis"] == "rows"

    def at(scan, along):
        return (along, scan) if rows else (scan, along)

    valid = [p for p in line.samples if p.valid]
    # A line joins only neighbouring scan lines, so every gap in the stripe stays open.
    runs: list[list] = []
    for p in valid:
        if runs and p.scan_i == runs[-1][-1].scan_i + 1:
            runs[-1].append(p)
        else:
            runs.append([p])
    layers = [
        Layer("run", "Stripe, without a gap", "lines",
              [flat([at(p.scan_i, p.center) for p in run]) for run in runs if len(run) > 1],
              facts={"scan lines": [len(run) for run in runs if len(run) > 1]}),
        Layer("single", "Centres without a neighbour", "points",
              [flat(at(run[0].scan_i, run[0].center)) for run in runs if len(run) == 1], "warn"),
        Layer("centre", "All centres", "points", [flat(at(p.scan_i, p.center)) for p in valid],
              "warn", visible=False,
              facts={"width": rounded((p.width for p in valid), 2),
                     "score": rounded((p.score for p in valid), 1)}),
        Layer("side", "Both edges of the stripe", "points",
              [flat(at(p.scan_i, q)) for p in valid for q in (p.left, p.right)], "model", visible=False),
    ]
    return layers, {"scan lines with a stripe": f"{len(valid)} of {len(line.samples)}",
                    "gaps": max(0, len(runs) - 1)}


def blob_mask(img, s):
    bright = s["foreground"] == "bright"
    if s["method"] == "local_contrast":
        return vm.threshold_local_contrast(img, s["radius"], s["deviations"], s["min_contrast"],
                                           s["foreground"])
    level = vm.otsu_threshold(img) if s["method"] == "otsu" else s["level"]
    if s["method"] == "hysteresis":
        return vm.threshold_hysteresis(img, s["low"], level)
    mask = vm.threshold_binary(img, int(level) if img.dtype != np.float32 else level)
    return mask if bright else vm.invert_mask(mask)


def region_layers(labels, n, features, colour="cycle", name="blob", label="Outlines"):
    """Outlines along pixel edges, with every hole."""
    kept = {f.label for f in features}
    loops = [b for b in vm.boundaries(labels, n) if b.label in kept]
    area = {f.label: f.pixel_count for f in features}
    return Layer(name, label, "lines",
                 [flat(np.vstack([b.points, b.points[:1]])) for b in loops], colour,
                 facts={"region": [b.label for b in loops],
                        "hole": [b.kind == "hole" for b in loops],
                        "region's area": [area[b.label] for b in loops]})


def blobs(img, s, inputs):
    mask = blob_mask(img, s)
    if s["open_radius"]:
        mask = vm.open_binary(mask, "disk", s["open_radius"])
    if s["fill_holes"]:
        mask = vm.fill_holes(mask)
    labels, n = vm.label_components(mask)
    if s["split_touching"]:
        labels, n = split_touching(mask, s["split_touching"])
    if s["drop_border"]:
        labels, n = vm.remove_border_regions(labels)
    found = [f for f in vm.blob_features(labels, n, s["min_area"])
             if f.circularity >= s["min_circularity"]
             and (s["max_area"] is None or f.pixel_count <= s["max_area"])]
    t = np.linspace(0, 2 * np.pi, 181)

    def ellipse(f):
        c, sn = np.cos(f.orientation), np.sin(f.orientation)
        x, y = f.semi_major * np.cos(t), f.semi_minor * np.sin(t)
        return flat(np.stack([f.cx + c * x - sn * y, f.cy + sn * x + c * y], 1))

    def corners(f):
        return flat([*f.min_area_rect.corners, f.min_area_rect.corners[0]])

    facts = {"area": [f.pixel_count for f in found],
             "circularity": rounded(f.circularity for f in found),
             "elongation": rounded(f.elongation for f in found),
             "orientation in degrees": rounded((np.degrees(f.orientation) for f in found), 1)}
    layers = [
        region_layers(labels, n, found),
        Layer("centre", "Centres", "points", [flat((f.cx, f.cy)) for f in found], "label",
              facts=facts),
        Layer("rectangle", "Smallest rectangles", "lines", [corners(f) for f in found],
              "structure", dashed=True, visible=False,
              facts={"width": rounded((f.min_area_rect.width for f in found), 1),
                     "height": rounded((f.min_area_rect.height for f in found), 1)}),
        Layer("ellipse", "Ellipses of the same moments", "lines", [ellipse(f) for f in found],
              "model", visible=False, facts=facts),
    ]
    return layers, {"blobs": len(found)}


def split_touching(mask, radius: int):
    """The recipe of the regions guide: one marker in each part that an erosion leaves."""
    cores, n = vm.label_components(vm.erode_binary(mask, "disk", radius))
    markers = [(round(c.cx), round(c.cy)) for c in vm.inscribed_circles(cores, n)]
    if not markers:
        return vm.label_components(mask)
    labels, n = vm.watershed(-vm.euclidean_distance(vm.invert_mask(mask)), markers)
    return np.where(mask > 0, labels, 0).astype(np.int32), n


def surface(img, s, inputs):
    good = inputs["good"]
    if s["align"]:
        x, y, w, h = part = tuple(float(v) for v in inputs["part"])
        model = vm.ShapeModel(good[0], part, vm.ShapeModelConfig(
            min_contrast=vm.Contrast.raw(s["align_contrast"])))
        crop = vm.CropSpec(part, px_per_unit=1.0)
        matcher = vm.ShapeMatcher(vm.ShapeSearchConfig(min_score=s["align_min_score"]))
        rows, columns = np.ogrid[:round(h), :round(w)]
        inside = np.hypot((columns - w / 2) * 2 / w, (rows - h / 2) * 2 / h) < 1

        def cut(image):
            found = matcher.find(image, model)
            if not found:
                return None
            image, valid = found[0].model_frame_map(crop).apply_with_mask(
                image, border_mode="constant")
            pose = np.asarray(found[0].model_frame_pose(crop), dtype=np.float64)
            pose[:, 2] += pose[:, :2] @ (x, y)  # from pixels of the cut-out, not of the taught image
            return image, valid * inside.astype(np.uint8) if s["round_part"] else valid, pose
    else:
        def cut(image):
            return image, None, np.array([[1.0, 0, 0], [0, 1.0, 0]])

    cuts = [c for c in map(cut, good) if c is not None]
    here = cut(img)
    if here is None:
        return [], {"part": "not found", "good images": f"{len(cuts)} of {len(good)}"}
    image, valid, pose = here
    reference = vm.ReferenceModel(image.shape[1], image.shape[0])
    for c in cuts:
        reference.add(c[0], c[1])
    limit = vm.Limit(s["absolute"], s["relative"])
    result = vm.SurfaceInspector(reference, vm.InspectConfig(
        bright=limit, dark=limit, shift_tolerance=s["shift_tolerance"])).inspect(image, valid)
    layers, summary = [], {"good images": f"{len(cuts)} of {len(good)}"}
    for name, mask, colour in (("bright", result.bright, "series-1"),
                               ("dark", result.dark, "series-2")):
        labels, n = vm.label_components(mask)
        layer = region_layers(labels, n, vm.blob_features(labels, n, s["min_area"]), colour, name,
                              f"Too {name}")
        layer.items = [flat(np.reshape(p, (-1, 2)) @ pose[:, :2].T + pose[:, 2]) for p in layer.items]
        layers.append(layer)
        summary[f"regions too {name}"] = len(set(layer.facts["region"]))
    if s["align"]:
        frame = np.array([[0, 0], [w, 0], [w, h], [0, h], [0, 0]]) - 0.5
        layers.append(Layer("part", "The part as aligned", "lines",
                            [flat(frame @ pose[:, :2].T + pose[:, 2])], "structure", dashed=True))
    return layers, summary


# The tracker of a long shape with two edges, and its name up to release 0.5.0.
RIBBON_NAMES = ("Ribbon", "Bead")


def ribbon(img, s, inputs):
    name = next((n for n in RIBBON_NAMES if hasattr(vm, f"{n}Tracker")), RIBBON_NAMES[0])
    kind = {k: getattr(vm, name + k) for k in ("Tracker", "Config", "Caliper", "Coupling")}
    threshold = s["threshold"]
    if threshold is not None:  # a plain number up to release 0.5.0
        threshold = getattr(vm.Contrast, "gray_levels", float)(threshold)
    config = kind["Config"](
        polarity=s["polarity"], min_width=s["min_width"], max_width=s["max_width"],
        spacing=s["spacing"], clearance=s["clearance"],
        track=kind["Caliper"](max_offset=s["search"], sigma=s["sigma"], threshold=threshold),
        measure=kind["Caliper"](max_offset=3.0, half_width=1.0, step=0.5, sigma=s["sigma"],
                                threshold=threshold),
        pairing=kind["Coupling"]() if s["pairing"] == "coupled" else None)
    prior = np.asarray(inputs["prior"], dtype=np.float32) - np.asarray(inputs["origin"], np.float32)
    r = kind["Tracker"](config).track(img, prior)
    ok = np.isfinite(r.center[:, 0])

    # A line joins only neighbouring stations with a result, so that a rejected one leaves a gap.
    runs = [q for q in np.split(np.arange(len(ok)), np.flatnonzero(np.diff(ok)) + 1) if len(q) and ok[q[0]]]
    alone = [q[0] for q in runs if len(q) == 1]
    lost = np.flatnonzero(~ok)
    layers = [
        Layer("first", "Edge on one side", "lines",
              [flat(r.first[q]) for q in runs if len(q) > 1], "series-1"),
        Layer("second", "Edge on the other side", "lines",
              [flat(r.second[q]) for q in runs if len(q) > 1], "series-2"),
        Layer("single", "Edges of a station without a neighbour", "points",
              [flat(side[i]) for i in alone for side in (r.first, r.second)], "warn"),
        Layer("middle", "Middle", "points", [flat(p) for p in r.center[ok]], "feature",
              facts={"width": rounded(r.width[ok], 2),
                     "confidence": rounded(r.confidence[ok], 2)}),
        Layer("lost", "Stations without a result", "points",
              [flat(r.centerline[i]) for i in lost], "defect",
              facts={"reason": [r.reject[i] for i in lost]}),
        Layer("prior", "Curve it started from", "lines", [flat(prior)], "structure", dashed=True),
    ]
    width = None if r.width_mean is None else round(float(r.width_mean), 2)
    return layers, {"stations with a result": f"{int(ok.sum())} of {len(ok)}", "mean width": width}


@dataclass(frozen=True)
class Operator:
    label: str
    defaults: dict[str, Any]
    run: Callable


OPERATORS: dict[str, Operator] = {
    "edge_points": Operator("Edge points", EDGE, edge_points),
    "contour_graph": Operator("Contours, lines and arcs", {
        **EDGE, "min_component_size": 16, "max_gap": 6.0, "min_radius": 16.0,
        "max_line_dev": 0.75, "max_arc_dev": 0.75, "min_segment_points": 8}, contour_graph),
    "line_segments": Operator("Line segments", {
        "downscale_levels": 1, "pre_smooth": "binomial121", "angle_tolerance_deg": 22.5, "log_eps": 0.0,
        "density_th": 0.7, "n_bins": 1024, "min_length": 3.0}, line_segments),
    "laser_line": Operator("Laser stripe", {
        "axis": "cols", "min_score": 0.0, "min_width": 2.0, "max_width": 10.0, "sigma": 1.2,
        "coarse": "center_of_mass", "roi_half_width": 32, "max_jump_px": 8.0, "max_gap_scans": 5,
        "prior_weight": 0.02, "smoothing_half_window": 0, "min_lead": 0.0,
        "search_half_width": None}, laser_line),
    "blobs": Operator("Blobs", {
        "method": "otsu", "foreground": "bright", "level": 128, "low": 64, "radius": 15,
        "deviations": 0.2, "min_contrast": 10.0, "open_radius": 0, "fill_holes": False,
        "split_touching": 0, "drop_border": False, "min_area": 20, "max_area": None,
        "min_circularity": 0.0}, blobs),
    "surface": Operator("Surface against good images", {
        "absolute": 10.0, "relative": 5.0, "shift_tolerance": 0.0, "min_area": 8, "align": False,
        "round_part": False, "align_contrast": 600.0, "align_min_score": 0.6}, surface),
    "ribbon": Operator("Ribbon with two edges", {
        "polarity": "dark", "min_width": 30.0, "max_width": 80.0, "spacing": 4.0,
        "clearance": None, "search": None, "sigma": None, "threshold": None, "pairing": "single"},
        ribbon),
}
