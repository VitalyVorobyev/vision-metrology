"""Lengths on the held-out poses of the table set. The rule is in docs/evidence/physical.md.

    python tools/physical/table.py DATA --cache DIR --split dev|test
"""
import argparse
import itertools
from functools import lru_cache

import cv2
import numpy as np
import vision_metrology as vm

import camera as C
import targets as T
from stats import interval, row, table

SIZE = (2048, 1536)
TILTS = (-14, -9, 0, 9, 14)
GRID = [(a, b, 0) for a, b in itertools.product(TILTS, TILTS)]
DEV = [p for p in GRID if (TILTS.index(p[0]) + TILTS.index(p[1])) % 2]
TEST = [p for p in GRID if p not in DEV] + [(0, 0, -5), (0, 0, 5)]
MODEL = "f c k1 k2 p1 p2"  # least cross-validated error of the three that the library can hold
MM_PER_PX = 0.0125
SIDES = ("left", "right", "top", "bottom")
WRONG = 0.05  # mm

# Checked on the 12 calibration poses: a reach of 4 to 8 px and a radius of 0.25 to 1 px change the
# spread of the pitch by 2 %. The smallest radius loses five times as many sides.
HALF_LEN = 6.0  # px
LOSS = 0.5  # px
CALIPERS = 7


def detections(data, cache):
    return {key: T.cached(f"{cache}/table_{'_'.join(map(str, key))}.npz", lambda: T.corners(path))
            for key, path in T.table_frames(data).items()}


class Rig:
    """Both cameras, solved from the views of `poses`."""

    def __init__(self, found, poses):
        cams = [C.solve([found[(c, *p)] for p in poses], SIZE, MODEL) for c in (0, 1)]
        k0, d0, k1, d1, self.second = C.solve_rig([(found[(0, *p)], found[(1, *p)]) for p in poses], SIZE, cams, MODEL)
        self.cameras = C.library_model(k0, d0), C.library_model(k1, d1)
        self.solved = (k0, d0), (k1, d1)

    def lift(self, a, b):
        """Triangulated points common to two dicts `id -> px`, and their ids."""
        ids = sorted(set(a) & set(b))
        xyz, _ = C.triangulate(*self.cameras, self.second, [a[i] for i in ids], [b[i] for i in ids])
        return ids, xyz

    def plane(self, found, pose):
        """Camera from target plane for both cameras; the scale is that of the calibration."""
        a, b = (dict(zip(found[(c, *pose)]["id"].tolist(), found[(c, *pose)]["px"])) for c in (0, 1))
        centre, normal = C.plane_of(self.lift(a, b)[1])
        first = C.plane_pose(centre, normal)
        return first, self.second @ first


@lru_cache
def _white():
    return T.white_squares()


def square_corners(view, size, margin=20.0):
    """`(column, row) -> corners` in px, clockwise from the top left, of the white squares in view."""
    at = dict(zip(view["id"].tolist(), view["px"]))
    out = {}
    for col, line in _white():
        n = T.SQUARES - 1
        if not (0 < col < n and 0 < line < n):
            continue
        ids = [c - 1 + n * (r - 1) for c, r in ((col, line), (col + 1, line), (col + 1, line + 1), (col, line + 1))]
        if all(i in at for i in ids):
            p = np.array([at[i] for i in ids])
            if (p >= margin).all() and (p <= np.array(size) - 1 - margin).all():
                out[col, line] = p
    return out


def sides(image, squares, to_mm, mm_per_px, half_len=None, loss=None):
    """`(column, row, side) -> vm.Line` in mm, and how many sides gave none."""
    model, keys = vm.MetrologyModel(), []
    for square, (tl, tr, br, bl) in squares.items():
        for side, a, b in (("left", tl, bl), ("right", tr, br), ("top", tl, tr), ("bottom", bl, br)):
            shape = vm.MetrologyShape.line(tuple(a + 0.2 * (b - a)), tuple(b + 0.2 * (a - b)))
            model.add(vm.MetrologyObject(shape, n_calipers=CALIPERS, caliper_half_len=half_len or HALF_LEN,
                                         caliper_half_width=2.0))
            keys.append((*square, side))
    fit = vm.FitConfig(loss="tukey", loss_scale=(loss or LOSS) * mm_per_px, tol=1e-4 * mm_per_px)
    lines, lost = {}, 0
    for key, found in zip(keys, model.apply(image, 0.0, 0.0)):
        hits = [] if isinstance(found, vm.MetrologyError) else [(h.x, h.y) for h in found.hits]
        line = None
        if len(hits) >= 0.75 * CALIPERS:
            line = vm.fit_line(to_mm(np.array(hits)), fit)
        if line is None or line.n_used < 0.75 * CALIPERS or line.covariance is None:
            lost += 1
        else:
            lines[key] = line
    return lines, lost


def lengths(lines):
    """Every size and pitch as `(kind, axis, column, row, side, mm, sigma)`, and refusals."""
    out, refused = [], 0
    pairs = []
    for col, line, side in lines:
        if side == "left":
            pairs.append(("size", "x", (col, line, "left"), (col, line, "right"), 1))
        if side == "top":
            pairs.append(("size", "y", (col, line, "top"), (col, line, "bottom"), 1))
        step = (2, 0) if side in ("left", "right") else (0, 2)
        pairs.append(("pitch", "xy"[step[1] // 2], (col, line, side), (col + step[0], line + step[1], side), 2))
    for kind, axis, a, b, cells in pairs:
        if b not in lines:
            continue
        width = vm.gap(lines[a], lines[b], "mean", 0.05).width
        if width is None or width.middle.sigma is None:
            refused += 1
        else:
            out.append((kind, axis, *a, width.middle.value / cells, width.middle.sigma / cells))
    return out, refused


def edge_width(image, squares):
    """Gaussian sigma of the edges in px, from the 10 to 90 % rise across the sides, by square."""
    t = np.arange(-6, 6.01, 0.25)
    out = {}
    for key, p in squares.items():
        widths = []
        for a, b in ((p[0], p[3]), (p[1], p[2]), (p[0], p[1]), (p[3], p[2])):
            u = (b - a) / np.linalg.norm(b - a)
            n = np.array([-u[1], u[0]])
            s = a + np.linspace(0.3, 0.7, 24)[:, None] * (b - a)
            q = (s[:, None] + t[None, :, None] * n).astype(np.float32)
            f = cv2.remap(image, q[..., 0], q[..., 1], cv2.INTER_LINEAR).mean(0)
            f = f if f[-1] > f[0] else f[::-1]
            f = np.maximum.accumulate((f - f.min()) / np.ptp(f))
            widths.append((np.interp(0.9, f, t) - np.interp(0.1, f, t)) / 2.563)
        out[key] = float(np.median(widths))
    return out


def measure(data, found, rig, poses, **settings):
    """A record per length, over both cameras and all `poses`, with the counts of what was left out."""
    frames, records, lost, refused = T.table_frames(data), [], 0, 0
    for p in poses:
        for c, pose in enumerate(rig.plane(found, p)):
            image = cv2.imread(str(frames[(c, *p)]), cv2.IMREAD_GRAYSCALE)
            squares = square_corners(found[(c, *p)], SIZE)
            mm = lambda px: vm.pixel_to_plane(rig.cameras[c], pose, vm.Plane3.xy(), px)
            scale = np.linalg.norm(np.diff(mm(np.array([[1000.0, 760], [1001, 760]])), axis=0))
            lines, n = sides(image, squares, mm, scale, **settings)
            out, m = lengths(lines)
            lost, refused = lost + n, refused + m
            blur = edge_width(image, squares)
            axis = pose[:3, 2]
            allowance = 0.04 * scale * 2**0.5  # the guide's 0.04 px for each edge
            for kind, xy, col, line, side, value, sigma in out:
                at = squares[col, line].mean(0)
                records.append(dict(pose=p, camera=c, kind=kind, axis=xy, side=side, key=(col, line, xy, side),
                                    error=value - T.PITCH, sigma=sigma,
                                    allowed=float(np.hypot(sigma, allowance / (2 if kind == "pitch" else 1))), x=at[0], y=at[1], blur=blur[col, line],
                                    tilt=float(np.degrees(np.arccos(abs(axis[2]))))))
    return records, lost, refused


def centres(data, found, rig, pose):
    """`(column, row) -> px` of the white squares, from the library's edges, in both cameras."""
    frames, out = T.table_frames(data), []
    for c in (0, 1):
        image = cv2.imread(str(frames[(c, *pose)]), cv2.IMREAD_GRAYSCALE)
        lines, _ = sides(image, square_corners(found[(c, *pose)], SIZE), lambda px: px, 1.0)
        at = {}
        for col, line in {k[:2] for k in lines}:
            s = [lines.get((col, line, side)) for side in SIDES]
            if None in s:
                continue
            left, right, top, bottom = s
            q = [vm.line_line_intersection(*ab) for ab in ((left, top), (right, bottom), (right, top), (left, bottom))]
            a, b, d, e = (np.array([m.x, m.y]) for m in q)
            w = np.linalg.solve(np.stack([b - a, d - e], 1), d - a)
            at[col, line] = a + w[0] * (b - a)
        out.append(at)
    return out


def heights(rig, at):
    """Steps between the three heights, from `at[z]`: `(from, to, plane height, motion, angle)`."""
    lifted = {z: dict(zip(*rig.lift(*at[z]))) for z in (-5, 0, 5)}
    out = []
    for lo, hi in ((-5, 0), (0, 5), (-5, 5)):
        a, b = (np.array(list(lifted[z].values())) for z in (lo, hi))
        centre, normal = C.plane_of(a)
        flat = np.linalg.inv(C.plane_pose(centre, normal))
        fits = [vm.fit_plane(C.apply(flat, x)) for x in (a, b)]
        height = vm.plane_step(*fits).height
        both = [k for k in lifted[lo] if k in lifted[hi]]
        move = np.mean([lifted[hi][k] - lifted[lo][k] for k in both], axis=0)
        length = float(np.linalg.norm(move))
        out.append((lo, hi, height.value, height.sigma, length,
                    float(np.degrees(np.arccos(abs(move @ normal) / length))), len(both)))
    return out


def seams(data, found, rig, poses, shift=0.0):
    """Pitch and step on mosaics of both cameras: `(pose, crosses the seam, kind, mm)`."""
    frames, out = T.table_frames(data), []
    for p in poses:
        cam_from_plane = [q @ C.pose(np.eye(3), [0, 0, shift]) for q in rig.plane(found, p)]
        images = [cv2.imread(str(frames[(c, *p)]), cv2.IMREAD_GRAYSCALE) for c in (0, 1)]
        foot = [vm.pixel_to_plane(rig.cameras[c], cam_from_plane[c], vm.Plane3.xy(),
                                  np.array([[0.0, 0], [2047, 0], [2047, 1535], [0, 1535]])) for c in (0, 1)]
        lo, hi = np.max([f.min(0) for f in foot], 0), np.min([f.max(0) for f in foot], 0)
        w, h = (int(v) for v in (hi - lo) / MM_PER_PX)
        grid = vm.PlaneGrid(tuple(lo), MM_PER_PX, w, h)
        drawn = [vm.plane_grid_map(rig.cameras[c], cam_from_plane[c], grid).apply(images[c]) for c in (0, 1)]
        seam = w // 2
        mosaic = np.concatenate([drawn[0][:, :seam], drawn[1][:, seam:]], 1)
        # Where to look: the detected corners of the camera that shows them.
        view = {}
        for c in (0, 1):
            f = found[(c, *p)]
            at = (vm.pixel_to_plane(rig.cameras[c], cam_from_plane[c], vm.Plane3.xy(), f["px"]) - lo) / MM_PER_PX
            keep = at[:, 0] < seam if c == 0 else at[:, 0] >= seam
            view |= dict(zip(f["id"][keep].tolist(), at[keep]))
        view = dict(id=np.array(list(view)), px=np.array(list(view.values())))
        squares = square_corners(view, (w, h))
        clear = {k: q for k, q in squares.items()
                 if q[:, 0].max() < seam - 10 or q[:, 0].min() > seam + 10}
        lines, _ = sides(np.ascontiguousarray(mosaic), clear, lambda px: px * MM_PER_PX, MM_PER_PX)
        # The board may be turned: pairs run along the axis that lies across the seam.
        any_square = next(iter(clear.values()))
        along = 0 if abs(np.subtract(*any_square[[1, 0]])[0]) > abs(np.subtract(*any_square[[3, 0]])[0]) else 1
        ends, beside = ("left", "top") if along == 0 else ("top", "left")
        for (col, line, side), first in lines.items():
            other = (col + 2, line) if along == 0 else (col, line + 2)
            second = lines.get((*other, side))
            if second is None or side not in (ends, beside):
                continue
            crosses = (clear[col, line][0, 0] < seam) != (clear[other][0, 0] < seam)
            if side == ends:
                width = vm.gap(first, second, "mean", 0.05).width
                if width is not None:
                    out.append((p, crosses, "pitch", width.middle.value / 2 - T.PITCH))
            else:
                # Halfway between the two, so that the angle of neither line counts twice.
                (p0, d0), (p1, d1) = ((np.array([ln.px, ln.py]), np.array([ln.dx, ln.dy])) for ln in (first, second))
                d1 = d1 * np.sign(d0 @ d1)
                normal, mid = np.array([-d0[1], d0[0]]), (p0 + p1) / 2
                at = [q + (mid - q) @ d * d for q, d in ((p0, d0), (p1, d1))]
                out.append((p, crosses, "step", float(normal @ (at[1] - at[0]) * np.sign(d0[0]))))
    return out


def report(records, lost, refused):
    print(f"\n{len(records)} lengths; {lost} sides without a fit, {refused} gaps refused")
    um = 1000.0
    rows = []
    for name, keep in [("size", lambda r: r["kind"] == "size"), ("size, along x of the board", lambda r: r["key"][2] == "x" and r["kind"] == "size"),
                       ("size, along y", lambda r: r["key"][2] == "y" and r["kind"] == "size"),
                       ("pitch", lambda r: r["kind"] == "pitch"), ("pitch, along x", lambda r: r["key"][2] == "x" and r["kind"] == "pitch"),
                       ("pitch, along y", lambda r: r["key"][2] == "y" and r["kind"] == "pitch")]:
        rows.append(row(name, [r for r in records if keep(r)], um, WRONG))
    print(table(rows))
    pitch = [r for r in records if r["kind"] == "pitch"]
    for kind in ("size", "pitch"):
        some, rows = [r for r in records if r["kind"] == kind], []
        for c in (0, 1):
            rows.append(row(f"{kind}, camera {c + 1}", [r for r in some if r["camera"] == c], um, WRONG))
        for what, label in (("x", "x in the image"), ("y", "y in the image"), ("tilt", "tilt, deg"), ("blur", "edge sigma, px")):
            v = np.array([r[what] for r in some])
            cuts = np.quantile(v, [0, 1 / 3, 2 / 3, 1])
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                part = [r for r, x in zip(some, v) if lo <= x <= hi]
                rows.append(row(f"{kind}, {label} {lo:.2f} to {hi:.2f}", part, um, WRONG))
        print(table(rows))
    return pitch


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data")
    args.add_argument("--cache", required=True)
    args.add_argument("--split", choices=("dev", "test"), required=True)
    args.add_argument("--resamples", type=int, default=100)
    args = args.parse_args()
    found = detections(args.data, args.cache)
    rig = Rig(found, DEV)

    if args.split == "dev":
        for model in C.MODELS:
            errors = [C.cross_validate([found[(c, *p)] for p in DEV], SIZE, model) for c in (0, 1)]
            print(f"cross-validated reprojection, {model}: {errors[0]:.3f} and {errors[1]:.3f} px")
        for half_len, loss in itertools.product((4.0, 6.0, 8.0), (0.25, 0.5, 1.0)):
            records, lost, refused = measure(args.data, found, rig, DEV, half_len=half_len, loss=loss)
            e = np.array([r["error"] for r in records if r["kind"] == "pitch"]) * 1000
            print(f"half_len {half_len} loss {loss}: pitch {e.mean():+.2f} um, spread {e.std():.2f}, "
                  f"n {len(e)}, lost {lost}, refused {refused}")
        report(*measure(args.data, found, rig, DEV))
        return

    for c, (k, d) in enumerate(rig.solved):
        print(f"camera {c + 1}: f {k[0, 0]:.0f} {k[1, 1]:.0f}, c {k[0, 2]:.0f} {k[1, 2]:.0f}, dist {np.round(d, 4)}")
        left = np.concatenate([C.view_pose(found[(c, *p)], k, d)[1] for p in TEST])
        print(f"  held-out reprojection, pose fitted: {np.sqrt((left**2).sum(1).mean()):.3f} px")
    report(*measure(args.data, found, rig, TEST))

    at = {z: centres(args.data, found, rig, (0, 0, z)) for z in (-5, 0, 5)}
    rng, spread = np.random.default_rng(1), []
    for _ in range(args.resamples):
        pick = [DEV[i] for i in rng.integers(0, len(DEV), len(DEV))]
        if len(set(pick)) >= 5:
            spread.append([s[2:5:2] for s in heights(Rig(found, pick), at)])
    lo, hi = np.percentile(spread, [2.5, 97.5], axis=0)
    print("\nheights, mm")
    for i, (a, b, height, sigma, length, angle, n) in enumerate(heights(rig, at)):
        print(f"  {a:+d} to {b:+d}: height {height:.4f} [{lo[i, 0]:.4f}, {hi[i, 0]:.4f}], stated sigma {sigma:.5f}; motion "
              f"{length:.4f} [{lo[i, 1]:.4f}, {hi[i, 1]:.4f}], {angle:.2f} deg from the normal; {n} squares; "
              f"implied pitch {T.PITCH * (b - a) / length:.4f}")

    print("\nmosaic, um")
    for shift in (0.0, 0.1):
        out = seams(args.data, found, rig, TEST, shift)
        for kind in ("pitch", "step"):
            for crosses in (False, True):
                e = [(p, v) for p, x, k, v in out if k == kind and x == crosses]
                v = np.array([x for _, x in e]) * 1000
                lo_, hi_ = interval([p for p, _ in e], v)
                print(f"  plane +{shift} mm, {kind}, {'across' if crosses else 'beside'} the seam: "
                      f"{v.mean():+.2f} [{lo_:+.2f}, {hi_:+.2f}], spread {v.std():.2f}, worst {np.abs(v).max():.1f}, n {len(v)}")


if __name__ == "__main__":
    main()
