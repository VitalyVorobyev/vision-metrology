"""Calibration with OpenCV, and the few pieces of geometry that the library leaves to the caller."""
import cv2
import numpy as np
import vision_metrology as vm

_BASE = cv2.CALIB_FIX_K3 | cv2.CALIB_USE_INTRINSIC_GUESS
MODELS = {
    "f k1": _BASE | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K2 | cv2.CALIB_ZERO_TANGENT_DIST,
    "f c k1": _BASE | cv2.CALIB_FIX_K2 | cv2.CALIB_ZERO_TANGENT_DIST,
    "f c k1 k2 p1 p2": _BASE,
    # Not a model of the library: the sensor is tilted about two axes instead.
    "f c k1 k2 tilt": _BASE | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_TILTED_MODEL,
}
_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-10)


def _f32(points, z=False):
    points = np.asarray(points, np.float32)
    return np.pad(points, ((0, 0), (0, 1))) if z else points


def solve(views, size, model):
    """Intrinsics from `views`, dicts with `px` and `mm`: `(K, dist)`."""
    obj, img = [_f32(v["mm"], True) for v in views], [_f32(v["px"]) for v in views]
    k = cv2.initCameraMatrix2D(obj, img, size, 1.0)
    k[0, 2], k[1, 2] = (size[0] - 1) / 2, (size[1] - 1) / 2
    dist = np.zeros(14 if "tilt" in model else 5)
    _, k, dist, _, _ = cv2.calibrateCamera(obj, img, size, k, dist, flags=MODELS[model], criteria=_CRITERIA)
    return k, dist.ravel()


def solve_rig(pairs, size, cams, model):
    """`(K0, d0, K1, d1, camera 1 from camera 0)` from views of both cameras at once."""
    obj, img0, img1 = [], [], []
    for a, b in pairs:
        _, i, j = np.intersect1d(a["id"], b["id"], return_indices=True)
        obj.append(_f32(a["mm"][i], True))
        img0.append(_f32(a["px"][i]))
        img1.append(_f32(b["px"][j]))
    (k0, d0), (k1, d1) = cams
    out = cv2.stereoCalibrate(obj, img0, img1, k0.copy(), d0.copy(), k1.copy(), d1.copy(), size,
                              flags=MODELS[model], criteria=_CRITERIA)
    _, k0, d0, k1, d1, r, t = out[:7]
    return k0, d0.ravel(), k1, d1.ravel(), pose(r, t)


def pose(r, t):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, np.ravel(t)
    return out


def view_pose(view, k, dist):
    """Camera from target, and the residuals in px."""
    obj, img = _f32(view["mm"], True).astype(float), np.asarray(view["px"], float)
    _, r, t = cv2.solvePnP(obj, img, k, dist)
    r, t = cv2.solvePnPRefineLM(obj, img, k, dist, r, t, (cv2.TERM_CRITERIA_COUNT, 100, 0))
    seen, _ = cv2.projectPoints(obj, r, t, k, dist)
    return pose(cv2.Rodrigues(r)[0], t), seen.reshape(-1, 2) - img


def cross_validate(views, size, model, folds=4):
    """RMS in px on views that did not calibrate; the pose of such a view is fitted to it."""
    left = []
    for f in range(folds):
        k, d = solve([v for i, v in enumerate(views) if i % folds != f], size, model)
        left += [view_pose(v, k, d)[1] for i, v in enumerate(views) if i % folds == f]
    return float(np.sqrt((np.concatenate(left) ** 2).sum(1).mean()))


def library_model(k, dist):
    """The same camera as the library's `CameraModel`."""
    k1, k2, p1, p2, k3 = dist[:5]
    return vm.CameraModel(vm.PinholeIntrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], k[0, 1]),
                          vm.BrownConrady5(k1=k1, k2=k2, k3=k3, p1=p1, p2=p2))


def apply(m, points):
    return points @ m[:3, :3].T + m[:3, 3]


def triangulate(camera0, camera1, cam1_from_cam0, px0, px1):
    """Midpoint of the two rays, in the frame of camera 0, and the gap between the rays."""
    a = vm.pixel_to_ray(camera0, np.asarray(px0))
    b = vm.pixel_to_ray(camera1, np.asarray(px1)) @ cam1_from_cam0[:3, :3]
    o = -cam1_from_cam0[:3, :3].T @ cam1_from_cam0[:3, 3]
    ab = (a * b).sum(1)
    s = (a @ o - ab * (b @ o)) / (1 - ab**2)
    t = (ab * (a @ o) - b @ o) / (1 - ab**2)
    p, q = a * s[:, None], o + b * t[:, None]
    return (p + q) / 2, np.linalg.norm(p - q, axis=1)


def plane_of(points):
    """Centre and unit normal of the plane through `(N, 3)` points, normal towards the camera."""
    centre = points.mean(0)
    n = np.linalg.svd(points - centre)[2][2]
    return centre, -n * np.sign(n[2])


def plane_pose(centre, normal):
    """Camera from plane: z along the normal and x near the camera's x."""
    x = np.array([1.0, 0, 0]) - normal[0] * normal
    x /= np.linalg.norm(x)
    return pose(np.stack([x, np.cross(normal, x), normal], 1), centre)
