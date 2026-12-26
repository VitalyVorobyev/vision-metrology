"""Heights of a laser stripe on the laser set. The rule is in docs/evidence/physical.md.

    python tools/physical/laser.py DATA --cache DIR --split dev|test
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import vision_metrology as vm

import camera as C
import targets as T
from stats import interval, table

SIZE = (T.TILE, 540)
POSES, CAMERAS = range(22), range(6)
DEV = (2, 14)  # their images were looked at before the rule was written
LIBRARY, TILTED = "f c k1 k2 p1 p2", "f c k1 k2 tilt"
MIN_RINGS = 12
OUTLIER = 0.3  # mm
RING_RADIUS = 4.8 / T.AXIAL  # mm
STEP = 20.0  # mm, poses 0 to 5
WILD = 3.0  # px: not the stripe
# Five times the scatter of the points of a profile on poses 2 and 14.
PIECE_LOSS = 1.4 / T.AXIAL  # mm; 1.4 when it was frozen, with every length √3 too large


class Data:
    def __init__(self, folder, cache):
        self.rings, self.lines, self.light = {}, {}, {}
        config = vm.LaserExtractConfig(axis="cols", min_lead=3.0)
        for p in POSES:
            target, laser = T.strip(folder, "target", p), T.strip(folder, "laser", p)
            for c in CAMERAS:
                self.rings[c, p] = T.cached(f"{cache}/rings_{p}_{c}.npz", lambda: T.rings(T.tile(target, c)))
                self.light[c, p] = T.tile(laser, c)
                self.lines[c, p] = vm.LaserExtractor().extract_line(T.tile(laser, c), config)
        mm = np.unique(np.concatenate([r["mm"] for r in self.rings.values()]), axis=0)
        hull = cv2.convexHull(mm.astype(np.float32))[:, 0]
        out = hull - hull.mean(0)
        self.plate = (hull + RING_RADIUS * out / np.linalg.norm(out, axis=1)[:, None]).astype(np.float32)

    def usable(self, c, p):
        return len(self.rings[c, p]["id"]) >= MIN_RINGS

    def on_plate(self, mm):
        return np.array([cv2.pointPolygonTest(self.plate, (float(x), float(y)), False) >= 0 for x, y in mm[:, :2]], bool)


def plane3(pose):
    n = pose[:3, 2]
    return vm.Plane3(tuple(n), -float(n @ pose[:3, 3]))


def lift(k, dist, model, px, plane):
    """`px` on a plane of the camera frame, through the library or, for a tilted sensor, OpenCV."""
    if model == LIBRARY:
        rays = vm.pixel_to_ray(C.library_model(k, dist), px)
    else:
        rays = np.pad(cv2.undistortPoints(np.asarray(px, float)[:, None], k, dist)[:, 0], ((0, 0), (0, 1)), constant_values=1)
    return vm.ray_plane_intersect((0.0, 0.0, 0.0), rays, plane)


def sheet_of(points):
    """Plane through the points with a Tukey loss of five robust standard deviations."""
    centre, n = C.plane_of(points)
    for _ in range(20):
        d = (points - centre) @ n
        w = np.clip(1 - (d / (5 * 1.4826 * np.median(np.abs(d)) + 1e-9)) ** 2, 0, None) ** 2
        centre = (points * w[:, None]).sum(0) / w.sum()
        q = (points - centre) * np.sqrt(w)[:, None]
        n = np.linalg.svd(q, full_matrices=False)[2][2]
    d = (points - centre) @ n
    return vm.LaserPlane.from_point_normal(tuple(centre), tuple(n)), float(1.4826 * np.median(np.abs(d)))


def calibrate(data, c, left_out, model):
    """Intrinsics and light sheet of camera `c` without the poses `left_out`."""
    poses = [p for p in POSES if p not in left_out and data.usable(c, p)]
    k, dist = C.solve([data.rings[c, p] for p in poses], SIZE, model)
    points = []
    for p in poses:
        target, _ = C.view_pose(data.rings[c, p], k, dist)
        xyz = lift(k, dist, model, data.lines[c, p].points(), plane3(target))
        xyz = xyz[np.isfinite(xyz).all(1)]
        points.append(xyz[data.on_plate(C.apply(np.linalg.inv(target), xyz))])
    sheet, rms = sheet_of(np.concatenate(points))
    return k, dist, sheet, rms


def expected(data, k, dist, sheet, target):
    """The row where the sheet meets the plate, by column, NaN where that is off the plate or out of
    view, and that line in the camera frame."""
    n0, n1 = np.array(sheet.normal), target[:3, 2]
    along = np.cross(n0, n1)
    along /= np.linalg.norm(along)
    a = np.stack([n0, n1, along])
    start = np.linalg.solve(a, [-sheet.offset, n1 @ target[:3, 3], along @ target[:3, 3]])
    xyz = start + np.arange(-200, 200, 0.05)[:, None] * along
    xyz = xyz[data.on_plate(C.apply(np.linalg.inv(target), xyz)) & (xyz[:, 2] > 1)]
    rows = np.full(SIZE[0], np.nan)
    if not len(xyz):
        return rows, start, along
    px = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, dist)[0][:, 0]
    px = px[(px >= 0).all(1) & (px[:, 0] <= SIZE[0] - 1) & (px[:, 1] <= SIZE[1] - 1)]
    px = px[np.argsort(px[:, 0])]
    seen = np.unique(np.round(px[:, 0]).astype(int))
    rows[seen] = np.interp(seen, px[:, 0], px[:, 1])
    return rows, start, along


def stripe(data, c, p, k, dist, sheet, model):
    """`xyz` per column, NaN where there is none, and the library's profile."""
    line, xyz = data.lines[c, p], np.full((SIZE[0], 3), np.nan)
    if model == LIBRARY:
        profile = vm.laser_line_to_profile(C.library_model(k, dist), sheet, line)
        xyz[profile.scan_i.astype(int)] = profile.xyz
        return xyz, profile
    px = line.points()
    at = lift(k, dist, model, px, sheet.as_plane3())
    grazing = np.abs(at @ sheet.normal) < np.sin(np.radians(5)) * np.linalg.norm(at, axis=1)  # as the library
    at[grazing] = np.nan
    xyz[np.round(px[:, 0]).astype(int)] = at
    return xyz, None


def straight(profile, sheet, columns, start, along):
    """Error across the sheet of the middle of the fitted piece, and the library's sigma for it."""
    frame = vm.ProfileFrame.of_sheet(sheet)
    across, up, origin = (np.array(v) for v in (frame.across, frame.up, frame.origin))
    whole = vm.Profile.from_laser(profile, frame)
    x = whole.points[columns, 0]
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return None
    config = vm.PieceConfig(fit=vm.FitConfig(loss="tukey", loss_scale=PIECE_LOSS, tol=1e-5))
    piece = whole.line((float(x.min()), float(x.max())), config)
    fit = piece.fit
    if fit is None or fit.covariance is None:
        return piece.reject
    # The line where the sheet meets the plate, in the frame of the profile.
    p, d = np.array([(start - origin) @ across, (start - origin) @ up]), np.array([along @ across, along @ up])
    n = np.array([-d[1], d[0]]) * np.sign(d[0])
    return float((np.array([fit.px, fit.py]) - p) @ n), float(np.sqrt(fit.covariance[1][1])), float(fit.rms)


def trial(data, c, p, model):
    k, dist, sheet, sheet_rms = calibrate(data, c, (p,), model)
    target, left = C.view_pose(data.rings[c, p], k, dist)
    rows, start, along = expected(data, k, dist, sheet, target)
    columns = np.isfinite(rows)
    xyz, profile = stripe(data, c, p, k, dist, sheet, model)
    error = ((xyz - target[:3, 3]) @ target[:3, 2])[columns]
    error *= -np.sign(target[:3, 2] @ target[:3, 3])
    error = error[np.isfinite(error)]
    centre = np.full(SIZE[0], np.nan)
    px = data.lines[c, p].points()
    centre[np.round(px[:, 0]).astype(int)] = px[:, 1]
    off = (centre - rows)[columns & np.isfinite(centre)]
    # Whether the laser lights the plate there at all: 20 grey levels within 4 px of where it should.
    lit = np.array([data.light[c, p][max(0, int(v) - 4) : int(v) + 5, u].max() >= 20 if np.isfinite(v) else False for u, v in enumerate(rows)])
    dark = ~lit[columns & np.isfinite(centre)]
    x = np.flatnonzero(columns)[np.isfinite(xyz[columns]).all(1)]
    out = dict(camera=c, pose=p, columns=int(columns.sum()), found=len(error), outliers=int((np.abs(error) > OUTLIER).sum()),
               wild=int((np.abs(off) > WILD).sum()), wild_dark=int(((np.abs(off) > WILD) & dark).sum()),
               reprojection=float(np.sqrt((left**2).sum(1).mean())), sheet_rms=sheet_rms, height=float(target[2, 3]))
    if len(error) < 20:
        return out
    slope, _ = np.polyfit(x, error, 1)
    out |= dict(mean=float(error.mean()), median=float(np.median(error)), scatter=float(1.4826 * np.median(np.abs(error - np.median(error)))),
                lit=int(lit.sum()), lit_found=int((lit & np.isfinite(centre)).sum()), spread=float(error.std()), off=float(np.median(off)),
                off_scatter=float(1.4826 * np.median(np.abs(off - np.median(off)))), mm_per_px=float(np.median(np.abs(error)) / np.median(np.abs(off))), slope=float(slope * 700), tilt=float(np.degrees(np.arccos(abs(target[2, 2])))))
    piece = straight(profile, sheet, columns, start, along) if profile is not None else None
    if isinstance(piece, str):
        out["no_piece"] = piece
    elif piece:
        out |= dict(zip(("piece", "stated", "piece_rms"), piece))
    return out


def robot_step(data, c, a, b, model):
    """Distance between the plates at poses `a` and `b` less the robot's step: by stripe, by rings."""
    k, dist, sheet, _ = calibrate(data, c, (a, b), model)
    targets = [C.view_pose(data.rings[c, p], k, dist)[0] for p in (a, b)]
    normal = targets[0][:3, 2] + targets[1][:3, 2]
    normal /= np.linalg.norm(normal)
    middle = np.append(data.plate.mean(0), [0, 1])
    move = ((targets[1] - targets[0]) @ middle)[:3]
    truth = STEP * (b - a) * abs(move @ normal) / np.linalg.norm(move)
    at = []
    for p, target in zip((a, b), targets):
        columns = np.isfinite(expected(data, k, dist, sheet, target)[0])
        xyz, _ = stripe(data, c, p, k, dist, sheet, model)
        at.append(np.nanmedian(xyz[columns] @ normal))
    return dict(camera=c, span=(a, b), stripe=float(abs(at[1] - at[0]) - truth), rings=float(abs(move @ normal) - truth),
                angle=float(np.degrees(np.arccos(abs(move @ normal) / np.linalg.norm(move)))))


_data = None


def _start(*args):
    global _data
    cv2.setNumThreads(1)
    _data = Data(*args)


def _run(job):
    return globals()[job[0]](_data, *job[1:])


def summary(trials):
    rows = []
    for name, keep in [*((f"{c + 1}", (c,)) for c in CAMERAS), ("all", tuple(CAMERAS))]:
        some = [t for t in trials if t["camera"] in keep]
        full = [t for t in some if "mean" in t]
        m = np.array([t["mean"] for t in full])
        md = np.array([t["median"] for t in full])
        lo, hi = interval([t["pose"] for t in full], m)
        n, found, outliers, wild = (sum(t[key] for t in some) for key in ("columns", "found", "outliers", "wild"))
        rows.append([name, len(full), f"{m.mean():+.3f}", f"{lo:+.3f} to {hi:+.3f}", f"{m.std():.3f}", f"{np.abs(m).max():.3f}", f"{md.mean():+.3f}",
                     f"{md.std():.3f}", f"{np.median([t['scatter'] for t in full]):.3f}", f"{np.median([t['off_scatter'] for t in full]):.2f}",
                     f"{np.median([t['mm_per_px'] for t in full]):.2f}", f"{100 * outliers / found:.1f} %", f"{100 * wild / found:.2f} %", f"{100 * found / n:.1f} %",
                     f"{np.median([t['reprojection'] for t in full]):.2f}"])
    return table(rows, ["camera", "trials", "mean", "95 %", "spread", "worst", "median, mean", "median, spread", "scatter in a profile", "the same, px",
                        "mm per px", "over 0.3 mm", "over 3 px", "coverage", "rings, px"])


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data")
    args.add_argument("--cache", required=True)
    args.add_argument("--split", choices=("dev", "test"), required=True)
    args.add_argument("--jobs", type=int, default=4)
    args = args.parse_args()
    data = Data(args.data, args.cache)
    poses = DEV if args.split == "dev" else [p for p in POSES if p not in DEV]
    trials = [(c, p) for p in poses for c in CAMERAS if data.usable(c, p)]
    print(f"{len(trials)} trials; without {MIN_RINGS} rings: "
          f"{[(p, c + 1) for p in poses for c in CAMERAS if not data.usable(c, p)]} (pose, camera)")
    spans = [] if args.split == "dev" else [(i, i + 1) for i in range(5)] + [(0, 5)]
    with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=(args.data, args.cache)) as pool:
        for model in (LIBRARY, TILTED):
            done = list(pool.map(_run, [("trial", c, p, model) for c, p in trials]))
            print(f"\n## {model}: errors in mm\n{summary(done)}")
            for t in done:
                print("  ", {k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()})
            pieces = [t for t in done if "piece" in t]
            if pieces:
                e, s = np.array([t["piece"] for t in pieces]), np.array([t["stated"] for t in pieces])
                print(f"pieces: {len(pieces)} of {len(done)}; mean {e.mean():+.4f}, spread {e.std():.4f}, stated {np.sqrt((s**2).mean()):.4f}, "
                      f"ratio {np.sqrt((s**2).mean()) / e.std():.3f}, median rms {np.median([t['piece_rms'] for t in pieces]):.4f}, "
                      f"over 3 stated: {(np.abs(e) > 3 * s).mean():.2f}")
            wild, dark, lit, seen = (sum(t.get(key, 0) for t in done) for key in ("wild", "wild_dark", "lit", "lit_found"))
            print(f"of {wild} points over 3 px, {dark} lie where the plate is dark; of {lit} columns with light, {seen} have a point")
            print("no piece:", dict(Counter(t["no_piece"] for t in done if "no_piece" in t)))
            steps = list(pool.map(_run, [("robot_step", c, a, b, model) for a, b in spans for c in CAMERAS
                                         if data.usable(c, a) and data.usable(c, b)]))
            rows = []
            for span in spans:
                some = [s for s in steps if s["span"] == span]
                rows.append([f"{STEP * (span[1] - span[0]):.0f} mm, poses {span[0]} and {span[1]}",
                             *(f"{s['stripe'] - s['rings']:+.3f}" for s in some), *(f"{np.mean([s[k] for s in some]):+.3f}" for k in ("stripe", "rings")),
                             f"{np.std([s['rings'] for s in some]):.3f}", f"{np.mean([s['angle'] for s in some]):.2f}"])
            if rows:
                print("\nstripe less rings by camera; then each less the robot, mean over the cameras")
                print(table(rows, ["step", *(f"camera {c + 1}" for c in CAMERAS), "stripe", "rings", "rings, spread of cameras", "angle, deg"]))


if __name__ == "__main__":
    main()
