"""The scale of the laser set's plate from the robot: a hand-eye fit whose target may grow or shrink.

    python tools/physical/hand_eye.py DATA --cache DIR

Each camera alone, over all poses and without 0 to 5. Prints the distance between neighbouring rings
that fits the robot's file best, and the residuals with it and with the 8 mm of `targets.py`.
"""
import argparse

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import camera as C
import laser as L
import targets as T
from stats import table

LEVER = 200.0  # mm: what a radian weighs


def fit(robot, views, free):
    """`robot[i] @ tool_from_camera @ views[i]` is one pose of the plate, `views` scaled by the answer."""

    def residual(q):
        tool = C.pose(Rotation.from_rotvec(q[:3]).as_matrix(), q[3:6])
        plate = C.pose(Rotation.from_rotvec(q[6:9]).as_matrix(), q[9:12])
        t, r = [], []
        for hand, view in zip(robot, views):
            scaled = view.copy()
            scaled[:3, 3] *= q[12] if free else 1.0
            at = hand @ tool @ scaled
            t.append(at[:3, 3] - plate[:3, 3])
            r.append(Rotation.from_matrix(at[:3, :3].T @ plate[:3, :3]).as_rotvec())
        return np.array(t), np.array(r)

    def flat(q):
        t, r = residual(q)
        return np.concatenate([t.ravel(), LEVER * r.ravel()])

    size = np.r_[1, 1, 1, 100, 100, 100, 1, 1, 1, 100, 100, 100, [1] * free]
    starts = []
    for turn in Rotation.create_group("O"):
        plate = Rotation.from_matrix(robot[0][:3, :3] @ turn.as_matrix() @ views[0][:3, :3])
        start = np.r_[turn.as_rotvec(), 0, 0, 0, plate.as_rotvec(), 320, 0, 0, [0.8] * free]
        starts.append(least_squares(flat, start, x_scale=size))
    best = min(starts, key=lambda s: s.cost).x
    t, r = residual(best)
    return best[12] if free else 1.0, np.sqrt((t**2).sum(1).mean()), np.degrees(np.sqrt((r**2).sum(1).mean()))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data")
    args.add_argument("--cache", required=True)
    args = args.parse_args()
    data, robot = L.Data(args.data, args.cache), T.robot(args.data)
    rows = []
    for name, poses in (("all", L.POSES), ("6 to 21", range(6, 22))):
        for c in L.CAMERAS:
            seen = [p for p in L.POSES if data.usable(c, p)]
            k, dist = C.solve([data.rings[c, p] for p in seen], L.SIZE, L.LIBRARY)
            seen = [p for p in poses if p in seen]
            views = [C.view_pose(data.rings[c, p], k, dist)[0] for p in seen]
            scale, t, r = fit([robot[p] for p in seen], views, True)
            _, t8, r8 = fit([robot[p] for p in seen], views, False)
            rows.append([name, c + 1, f"{T.RING_SPACING * scale:.3f}", f"{t:.2f}", f"{r:.2f}", f"{t8:.2f}", f"{r8:.2f}"])
    print(table(rows, ["poses", "camera", "spacing, mm", "residual, mm", "deg", "with 8 mm: mm", "deg"]))


if __name__ == "__main__":
    main()
