"""Measure the dimensions of a manifest on every part, light, motion and setting.

One JSON line per image and variant goes to `--out`; `analyse.py` turns them into tables. The
manifest is described in the README. Nothing is written beside the images.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import vision_metrology as vm
from PIL import Image

# Turn in degrees about the image centre, then shift in pixels: those of `pose_truth`.
MOTIONS = [
    (0.0, 0.31, -0.27),
    (7.3, -3.5, 2.5),
    (48.1, 5.12, 1.77),
    (90.0, 0.5, -0.5),
    (137.6, -2.83, -4.36),
    (181.7, 3.65, 0.08),
    (229.4, -0.19, 6.41),
    (293.9, 1.94, -5.73),
]
# A shift by whole pixels has to change nothing but the rounding of the arithmetic.
WHOLE = (0.0, 3.0, -2.0)
REPEATS = 8  # images with the noise added once more
# One change at a time from the manifest's own settings: factors of the number of calipers, their
# length and their width, then a shift of the nominal shape in px and a turn in degrees.
SETTINGS = {
    "half the calipers": {"calipers": 0.5},
    "twice the calipers": {"calipers": 2.0},
    "calipers 0.7 times as long": {"length": 0.7},
    "calipers 1.4 times as long": {"length": 1.4},
    "calipers half as wide": {"width": 0.5},
    "start 2 px right": {"start": (2.0, 0.0, 0.0)},
    "start 2 px down": {"start": (0.0, 2.0, 0.0)},
    "start turned by 0.5 deg": {"start": (0.0, 0.0, 0.5)},
}


def load(path):
    return np.asarray(Image.open(path).convert("L"), np.uint8)


def moved(image, motion):
    """`image` turned and shifted, resampled once with a Lanczos kernel of 8 x 8 pixels."""
    deg, tx, ty = motion
    h, w = image.shape
    cx, cy = 0.5*(w - 1), 0.5*(h - 1)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    src = np.pad(image, 5, mode="edge").astype(np.float32)
    out = np.empty(image.shape, np.uint8)
    for y0 in range(0, h, 128):
        y, x = np.mgrid[y0:min(y0 + 128, h), 0:w]
        dx, dy = x - cx - tx, y - cy - ty
        sx = np.clip(c*dx + s*dy + cx, 0, w - 1)
        sy = np.clip(-s*dx + c*dy + cy, 0, h - 1)
        ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
        kx, ky = _lanczos(sx - ix), _lanczos(sy - iy)
        value = np.zeros(x.shape, np.float32)
        for j in range(8):
            row = np.zeros(x.shape, np.float32)
            for i in range(8):
                row += kx[i]*src[iy + j + 2, ix + i + 2]
            value += ky[j]*row
        out[y0:y0 + 128] = np.clip(np.rint(value), 0, 255)
    return out


def _lanczos(f):
    x = np.arange(8).reshape((8,) + (1,)*f.ndim) - 3 - f
    k = np.sinc(x)*np.sinc(x/4)
    return (k/k.sum(0)).astype(np.float32)


def noise_of(image):
    """The standard deviation of the pixel noise, from a second difference that cancels flat and
    tilted grey: the median over tiles of 16 x 16 pixels in the quietest tenth. Texture of the
    part raises it, so it is an upper estimate on a brushed surface."""
    a = image.astype(np.float32)
    d = (a[:-2, :-2] + a[2:, 2:] + a[:-2, 2:] + a[2:, :-2] + 4*a[1:-1, 1:-1]
         - 2*(a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]))/6
    h, w = (n//16*16 for n in d.shape)
    tiles = d[:h, :w].reshape(h//16, 16, w//16, 16)
    level = a[1:h + 1, 1:w + 1].reshape(h//16, 16, w//16, 16).mean((1, 3)).ravel()
    var = (tiles**2).mean((1, 3)).ravel()
    part = level > 0.5*(level.min() + np.percentile(level, 99))
    if part.sum() < 20:
        part[:] = True
    var = np.sort(var[part])
    return float(np.sqrt(np.median(var[:max(len(var)//10, 1)])))


def polygon_mask(shape, polygons):
    from PIL import ImageDraw
    canvas = Image.new("L", (shape[1], shape[0]))
    draw = ImageDraw.Draw(canvas)
    for value, points in polygons:
        draw.polygon([tuple(p) for p in points], fill=value)
    return np.asarray(canvas, np.uint8)


def feature_object(f, light, change):
    """The `MetrologyObject` of a feature under one light."""
    f = {**f, **f.get("lights", {}).get(light, {})}
    if f["kind"] == "line":
        shape = vm.MetrologyShape.line(tuple(f["a"]), tuple(f["b"]))
    elif f["kind"] == "circle":
        arc = f.get("arc")
        arc = tuple(math.radians(v) for v in arc) if arc else None
        shape = vm.MetrologyShape.circle(tuple(f["center"]), f["radius"], arc)
    elif f["kind"] == "slot":
        shape = vm.MetrologyShape.slot(tuple(f["center"]), f["half_length"], f["radius"],
                                       math.radians(f["angle"]))
    else:
        raise ValueError(f["kind"])
    n = max(round(f["calipers"]*change.get("calipers", 1)), 12 if f["kind"] == "slot" else 4)
    return vm.MetrologyObject(
        shape, n_calipers=n,
        caliper_half_len=f["half_len"]*change.get("length", 1),
        caliper_half_width=f["half_width"]*change.get("width", 1),
        measure=vm.MeasureConfig(polarity=f["polarity"], select="strongest",
                                 **f.get("measure", {})),
        fit=vm.FitConfig(loss="tukey", loss_scale=f["loss"], max_iters=100))


class Recipe:
    """The taught part under one light: a model of each body, and the shapes on it."""

    def __init__(self, manifest, light):
        self.manifest, self.light = manifest, light
        spec = manifest["lights"][light]
        image = load(spec["frames"][manifest["teach"]])
        self.models = {}
        for name, body in manifest["bodies"].items():
            cfg = vm.ShapeModelConfig(min_contrast=vm.Contrast.raw(spec["floor"][name]))
            mask = polygon_mask(image.shape, body["mask"])
            self.models[name] = vm.ShapeModel(image, tuple(body["roi"]), cfg, mask)
        self.matcher = vm.ShapeMatcher(vm.ShapeSearchConfig(refinement="least_squares"))
        self._shapes = {}

    def shapes(self, change):
        key = json.dumps(change, sort_keys=True)
        if key not in self._shapes:
            made = {}
            for body in self.models:
                names = [n for n, f in self.manifest["features"].items() if f["body"] == body]
                model = vm.MetrologyModel()
                for n in names:
                    model.add(feature_object(self.manifest["features"][n], self.light, change))
                made[body] = names, model
            self._shapes[key] = made
        return self._shapes[key]

    def locate(self, image):
        found = {}
        for body, model in self.models.items():
            m = self.matcher.find(image, model)
            found[body] = m[0] if m else None
        return found

    def features(self, image, poses, change):
        """name -> (fit or None, record)."""
        out = {}
        dx, dy, turn = change.get("start", (0.0, 0.0, 0.0))
        for body, (names, model) in self.shapes(change).items():
            m = poses[body]
            if m is None:
                out.update({n: (None, {"error": "not located"}) for n in names})
                continue
            # The shift is in the part's frame, so that it means the same on every part.
            c, s = math.cos(m.angle), math.sin(m.angle)
            results = model.apply(image, m.x + c*dx - s*dy, m.y + s*dx + c*dy,
                                  m.angle + math.radians(turn), m.scale,
                                  origin=self.models[body].origin)
            for name, obj, r in zip(names, self._objects(names, change), results):
                out[name] = _record(r, obj)
        return out

    def _objects(self, names, change):
        for n in names:
            yield feature_object(self.manifest["features"][n], self.light, change)


def _record(r, obj):
    if isinstance(r, vm.MetrologyError):
        return None, {"error": r.message}
    fit = {"line": r.line, "circle": r.circle,
           "slot": r.slot and r.slot.slot}[r.kind]
    used = np.isin(np.arange(len(r.hits)), r.inliers)
    record = {"n": obj.n_calipers, "hits": len(r.hits), "used": r.n_used, "rms": r.rms,
              "max_dev": r.max_dev, "status": r.status}
    if fit is None:
        return None, {**record, "error": f"{r.kind} {r.status}"}
    points = np.array([(e.x, e.y) for e in r.hits])
    d = _off(fit, r.kind, points, used)
    record["scatter"] = 1.4826*float(np.median(np.abs(d - np.median(d))))
    if len(d) == obj.n_calipers:
        record["off"] = [round(float(v), 4) for v in d]     # in caliper order
    return fit, record


def _off(fit, kind, points, used):
    """How far each point lies off the fitted shape."""
    if kind == "circle":
        return np.hypot(points[:, 0] - fit.cx, points[:, 1] - fit.cy) - fit.r
    if kind == "slot":
        c, s = math.cos(fit.angle), math.sin(fit.angle)
        x, y = points[:, 0] - fit.cx, points[:, 1] - fit.cy
        along = np.maximum(np.abs(c*x + s*y) - fit.half_length, 0)
        return np.hypot(along, c*y - s*x) - fit.radius
    own = points[used]
    centre = own.mean(0)
    return (points - centre) @ np.linalg.svd(own - centre)[2][1]


def dimension(spec, fits):
    """One entry of the manifest's `dimensions`: `[kind, feature, feature]`. Angles in degrees."""
    kind, *names = spec
    f = [fits[n] for n in names]
    if any(x is None for x in f):
        return None
    if kind == "diameter":
        return vm.diameter(f[0])
    if kind == "gap":
        width = vm.gap(f[0], f[1], "mean", math.radians(35)).width
        return width.middle if width else None
    if kind == "angle":
        a = vm.line_line_angle(f[0], f[1])
        return vm.Measured(math.degrees(a.value), None if a.sigma is None
                           else math.degrees(a.sigma))
    if kind == "slot length":
        g, cov = np.array([0, 0, 2, 2, 0.0]), f[0].covariance
        return vm.Measured(2*(f[0].half_length + f[0].radius),
                           None if cov is None else float(np.sqrt(g @ cov @ g)))
    if kind == "concentricity":
        return vm.concentricity(f[0], f[1]).distance
    call = {"point to point": vm.point_point_distance, "point to line": vm.point_line_distance}
    return call[kind](f[0], f[1])


def row(recipe, part, variant, image, poses, change):
    got = recipe.features(image, poses, change)
    fits = {n: fit for n, (fit, _) in got.items()}
    values = {}
    for name, spec in recipe.manifest["dimensions"].items():
        m = dimension(spec, fits)
        values[name] = None if m is None else [m.value, m.sigma]
    return {"part": part, "light": recipe.light, "variant": variant, "values": values,
            "features": {n: r for n, (_, r) in got.items()},
            "poses": {b: None if m is None else [m.x, m.y, math.degrees(m.angle), m.score]
                      for b, m in poses.items()}}


_recipes = {}


def part_rows(job):
    path, light, part, what = job
    if (path, light) not in _recipes:
        _recipes[path, light] = Recipe(json.loads(Path(path).read_text()), light)
    recipe = _recipes[path, light]
    image = load(recipe.manifest["lights"][light]["frames"][part])
    poses = recipe.locate(image)
    rows = [row(recipe, part, "as photographed", image, poses, {})]
    if "settings" in what:
        rows += [row(recipe, part, name, image, poses, change)
                 for name, change in SETTINGS.items()]
    if "noise" in what:
        noise = noise_of(image)
        rows[0]["noise"] = noise
        rng = np.random.default_rng(random.Random(f"{light}/{part}").getrandbits(32))
        for k in range(REPEATS):
            again = image + rng.normal(0, noise, image.shape)
            again = np.clip(np.rint(again), 0, 255).astype(np.uint8)
            rows.append(row(recipe, part, f"noise {k}", again, recipe.locate(again), {}))
    if "motion" in what:
        whole = np.roll(image, (int(WHOLE[2]), int(WHOLE[1])), (0, 1))
        rows.append(row(recipe, part, "whole pixels", whole, recipe.locate(whole), {}))
        for k, motion in enumerate(MOTIONS):
            m = moved(image, motion)
            rows.append(row(recipe, part, f"motion {k}", m, recipe.locate(m), {}))
    return rows


def split(manifest):
    """The parts of `dev` and of `test`: 30% by a fixed draw, and the taught part is dev."""
    parts = sorted(set.intersection(*(set(v["frames"]) for v in manifest["lights"].values())))
    if manifest.get("all_test"):
        return [], [p for p in parts if p != manifest["teach"]]
    order = random.Random(0).sample(parts, len(parts))
    order.remove(manifest["teach"])
    n = round(0.3*len(parts)) - 1
    return sorted([manifest["teach"], *order[:n]]), sorted(order[n:])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--what", default="settings,noise,motion",
                    help="besides the images as they are (default: %(default)s)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    parts = split(manifest)[args.split == "test"]
    jobs = [(str(args.manifest), light, part, args.what)
            for light in manifest["lights"] for part in parts]
    with args.out.open("w") as f, ProcessPoolExecutor(args.jobs) as pool:
        for rows in pool.map(part_rows, jobs):
            f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
