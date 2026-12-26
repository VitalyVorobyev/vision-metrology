"""Finds the two calibration targets with outside detectors: OpenCV and `ringgrid`.

Nothing here uses vision-metrology. Pixel centres are integers, as in the library.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

PITCH = 1.35  # mm, table target; see docs/evidence/physical.md for where it comes from
MARKER = 0.75  # side of a marker over the pitch
SQUARES = 22
RING_SPACING = 8.0  # mm between neighbouring rings of the laser target
AXIAL = 3**0.5  # `ringgrid` calls 1/√3 of that distance the pitch
TILE = 720  # width of one of the six images in a strip

_NAME = re.compile(r"Cam(\d)_([+-][\d.]+)Rx([+-][\d.]+)Ry\+0\.0X\+0\.0Y([+-][\d.]+)Z\.png")


def cached(path, make):
    """The dict of arrays in `path`, made on the first call."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **make())
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def table_frames(data):
    """`{(camera, rx, ry, z): path}` of the 54 images; camera is 0 or 1."""
    out = {}
    for path in sorted(Path(data).glob("cam*/Cam*.png")):
        cam, rx, ry, z = _NAME.fullmatch(path.name).groups()
        out[int(cam) - 1, int(float(rx)), int(float(ry)), int(float(z))] = path
    return out


def corners(path):
    """Checkerboard corners `id`, `px` and `mm` (z = 0) of one table image."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    board = cv2.aruco.CharucoBoard((SQUARES, SQUARES), PITCH, PITCH * MARKER, dictionary)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    px, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(image)
    ids, px = ids.ravel(), px.reshape(-1, 2).astype(float)
    mm = board.getChessboardCorners()[ids][:, :2].astype(float)
    return dict(zip(("id", "px", "mm"), _consistent(ids, px, mm, 3.0)))


def rings(tile):
    """Ring centres `id`, `px` and `mm` in the image of one camera of the laser set."""
    import ringgrid

    target = ringgrid.TargetLayout.coded_hex(8.0, 15, 14, 4.8, 3.2, 1.152)
    config = ringgrid.DetectConfig(target)
    config.scale = ringgrid.AdaptiveScale()
    config.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC
    found = ringgrid.Detector(config).detect(tile).detected_markers
    found = [m for m in found if m.id is not None and m.board_xy_mm is not None]
    ids = np.array([m.id for m in found], int)
    px = np.array([m.center for m in found], float).reshape(-1, 2)
    # Neighbours are 8√3 apart in that layout. Its proportions are what the detector needs.
    mm = np.array([m.board_xy_mm for m in found], float).reshape(-1, 2) * RING_SPACING / (8.0 * AXIAL)
    return dict(zip(("id", "px", "mm"), _consistent(ids, px, mm, 6.0)))


def _consistent(ids, px, mm, tolerance):
    """Without points off one homography by more than `tolerance` px: wrong codes. The tolerance
    is wide, so that lens distortion and sensor tilt drop nothing."""
    if len(ids) < 8:
        return ids[:0], px[:0], mm[:0]
    _, keep = cv2.findHomography(mm, px, cv2.RANSAC, tolerance)
    keep = keep.ravel().astype(bool)
    return ids[keep], px[keep], mm[keep]


def strip(data, kind, pose):
    """The strip image `target` or `laser` of a pose, 540 rows by six tiles."""
    return cv2.imread(str(Path(data) / f"{kind}_{pose}.png"), cv2.IMREAD_GRAYSCALE)


def tile(image, camera):
    return np.ascontiguousarray(image[:, TILE * camera : TILE * (camera + 1)])


def robot(data):
    """The 22 poses base-from-tool, mm."""
    return np.array([p["tcp2base"] for p in json.loads((Path(data) / "poses.json").read_text())])


def white_squares():
    """The coded squares as `(column, row)`; corner `id` = column + 21 row lies between squares."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    board = cv2.aruco.CharucoBoard((SQUARES, SQUARES), PITCH, PITCH * MARKER, dictionary)
    centres = np.array([p.mean(0)[:2] for p in board.getObjPoints()])
    return [tuple(int(v) for v in c) for c in np.floor(centres / PITCH)]
