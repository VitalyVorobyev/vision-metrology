"""The synthetic scenes behind the `mosaic` and `recipe_*` fixtures, and the operations on
them. `export_contract_fixtures.Run` calls these; see that file for how the fixtures are
stored and replayed.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image as PILImage

import vision_metrology as vm

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "contract" / "fixtures"

# -- a mosaic of a tilted plane ----------------------------------------------------------

MOSAIC_W, MOSAIC_H = 320, 240
MOSAIC_F = 450.0
#: The plane is this far along the optical axis of camera 0, and tilted about its y axis.
MOSAIC_DISTANCE_MM = 500.0
MOSAIC_TILT_DEG = 10.0
MOSAIC_BASELINE_MM = 120.0
MOSAIC_GRID = {"origin_mm": [-240.0, -90.0], "mm_per_px": 1.5, "width": 240, "height": 120}


def mosaic_plane() -> dict[str, float]:
    s, c = math.sin(math.radians(MOSAIC_TILT_DEG)), math.cos(math.radians(MOSAIC_TILT_DEG))
    return {"nx": s, "ny": 0.0, "nz": c, "d": -MOSAIC_DISTANCE_MM * c}


def mosaic_calibration_json() -> bytes:
    """Two cameras side by side. The reference frame is camera 0, as a stereo calibration has
    it, so the frame's own `z = 0` plane passes through that camera's centre."""
    lens = {
        "matrix": [[MOSAIC_F, 0.0, MOSAIC_W / 2], [0.0, MOSAIC_F, MOSAIC_H / 2], [0.0, 0.0, 1.0]],
        "distortion": [-0.06, 0.008, 0.0004, -0.0002, 0.0],
        "frame_cols": MOSAIC_W,
        "frame_rows": MOSAIC_H,
    }

    def pose(x: float) -> dict[str, Any]:
        return {"sensor2camera": [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]}

    doc = {
        "intrinsic": {"camera0": lens, "camera1": lens},
        "extrinsic": {"camera0": pose(0.0), "camera1": pose(-MOSAIC_BASELINE_MM)},
    }
    return (json.dumps(doc, indent=2) + "\n").encode()


def mosaic_pattern(x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
    """What is printed on the plane: smooth waves that do not repeat within the view."""
    return (
        128.0
        + 45.0 * np.cos(0.11 * x_mm + 0.3)
        + 35.0 * np.cos(0.13 * y_mm - 0.4)
        + 25.0 * np.cos(0.07 * x_mm + 0.09 * y_mm)
    )


def mosaic_views() -> list[np.ndarray]:
    """The plane as each camera sees it."""
    p = mosaic_plane()
    plane = vm.Plane3((p["nx"], p["ny"], p["nz"]), p["d"])
    ys, xs = np.mgrid[0:MOSAIC_H, 0:MOSAIC_W].astype(np.float32)
    pixels = np.stack([xs.ravel(), ys.ravel()], axis=1)
    views = []
    for camera, pose in vm.load_table_calibration(mosaic_calibration_json()):
        mm = vm.ImageToPlane.calibrated(camera, pose, plane).map(pixels)
        views.append(mosaic_pattern(mm[:, 0], mm[:, 1]).round().clip(0, 255).astype(np.uint8).reshape(MOSAIC_H, MOSAIC_W))
    return views


def png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    PILImage.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def upload_mosaic(client: TestClient) -> tuple[str, list[str], dict[str, bytes]]:
    """The calibration's id, the views' ids and the files behind them."""
    files = {"mosaic_calibration.json": mosaic_calibration_json()}
    files |= {f"mosaic_{i}.png": png(view) for i, view in enumerate(mosaic_views())}
    calibration = client.post(
        "/api/calibration",
        files={"file": ("mosaic_calibration.json", files["mosaic_calibration.json"], "application/json")},
    ).json()["id"]
    images = [
        client.post("/api/images", files={"file": (name, files[name], "image/png")}).json()["id"]
        for name in ("mosaic_0.png", "mosaic_1.png")
    ]
    return calibration, images, files


# -- a plate with holes, inspected with a recipe ---------------------------------------------

PLATE_W, PLATE_H = 320, 240
#: Half the size of the plate, and its holes `(x, y, radius)`, from the plate's centre. The
#: small hole off the axis makes its orientation unique.
PLATE_HALF = (60.0, 40.0)
PLATE_HOLES = ((-32.0, 0.0, 12.0), (32.0, 0.0, 12.0), (0.0, -24.0, 6.0))
PLATE_CENTRE = (160.0, 120.0)
PLATE_ROI = [90.0, 70.0, 140.0, 100.0]

#: The camera of the millimetre scene: tilted about its x axis, 400 mm from the plate.
PLATE_F, PLATE_TILT_DEG, PLATE_DISTANCE_MM = 640.0, 12.0, 400.0
#: Millimetres per unit of the plate's drawing, so that it fills the frame as in pixels.
PLATE_MM = 0.5


def _on_plate(x: np.ndarray, y: np.ndarray, pose: tuple[float, float, float], holes: Any) -> np.ndarray:
    """Whether points of the drawing's plane are on the plate at `(x, y, degrees)`."""
    s, c = math.sin(math.radians(pose[2])), math.cos(math.radians(pose[2]))
    dx, dy = x - pose[0], y - pose[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    inside = (np.abs(u) <= PLATE_HALF[0]) & (np.abs(v) <= PLATE_HALF[1])
    for cx, cy, r in holes:
        inside &= np.hypot(u - cx, v - cy) > r
    return inside


def _shade(inside: np.ndarray, n: int) -> np.ndarray:
    cover = inside.reshape(PLATE_H, n, PLATE_W, n).mean(axis=(1, 3))
    return (40.0 + 160.0 * cover).round().astype(np.uint8)


def _samples(n: int) -> tuple[np.ndarray, np.ndarray]:
    offsets = (np.arange(n) + 0.5) / n - 0.5
    return np.meshgrid(
        (np.arange(PLATE_W)[:, None] + offsets).ravel(), (np.arange(PLATE_H)[:, None] + offsets).ravel()
    )


def plates_px(poses: list[tuple[float, float, float]], holes: Any = PLATE_HOLES) -> np.ndarray:
    """Bright plates on a dark ground, seen square on: one drawing unit is one pixel."""
    x, y = _samples(8)
    return _shade(np.logical_or.reduce([np.zeros(x.shape, bool)] + [_on_plate(x, y, p, holes) for p in poses]), 8)


def plate_mm(pose: tuple[float, float, float], holes: Any = PLATE_HOLES) -> np.ndarray:
    """The plate on the plane `z = 0` under the tilted camera, at `(x mm, y mm, degrees)`."""
    u, v = _samples(8)
    u, v = (u - PLATE_W / 2) / PLATE_F, (v - PLATE_H / 2) / PLATE_F
    s, c = math.sin(math.radians(PLATE_TILT_DEG)), math.cos(math.radians(PLATE_TILT_DEG))
    # `p_cam = R p_ref + (0, 0, distance)` with R about x, inverted on the ray.
    t = c * PLATE_DISTANCE_MM / (-s * v + c)
    x, y = t * u, -s * PLATE_DISTANCE_MM + t * (c * v + s)
    at = (pose[0] / PLATE_MM, pose[1] / PLATE_MM, pose[2])
    return _shade(_on_plate(x / PLATE_MM, y / PLATE_MM, at, holes), 8)


def plate_calibration_json() -> bytes:
    s, c = math.sin(math.radians(PLATE_TILT_DEG)), math.cos(math.radians(PLATE_TILT_DEG))
    doc = {
        "intrinsic": {
            "camera0": {
                "matrix": [[PLATE_F, 0.0, PLATE_W / 2], [0.0, PLATE_F, PLATE_H / 2], [0.0, 0.0, 1.0]],
                "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                "frame_cols": PLATE_W,
                "frame_rows": PLATE_H,
            }
        },
        "extrinsic": {
            "camera0": {
                "sensor2camera": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, c, -s, 0.0],
                    [0.0, s, c, PLATE_DISTANCE_MM],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            }
        },
    }
    return (json.dumps(doc, indent=2) + "\n").encode()


def _circle(label: str, hole: tuple[float, float, float], n: int = 16) -> dict[str, Any]:
    cx, cy = PLATE_CENTRE[0] + hole[0], PLATE_CENTRE[1] + hole[1]
    return {
        "kind": "circle", "label": label, "cx": cx, "cy": cy, "r": hole[2],
        "n_calipers": n, "caliper_half_len": 5.0, "caliper_half_width": 1.0,
    }


def _edge(label: str, a: tuple[float, float], b: tuple[float, float]) -> dict[str, Any]:
    (cx, cy), (hx, hy) = PLATE_CENTRE, PLATE_HALF
    return {
        "kind": "line", "label": label,
        "ax": cx + a[0] * hx, "ay": cy + a[1] * hy, "bx": cx + b[0] * hx, "by": cy + b[1] * hy,
        "n_calipers": 12, "caliper_half_len": 5.0, "caliper_half_width": 2.0,
    }


def plate_objects() -> list[dict[str, Any]]:
    return [
        _circle("left hole", PLATE_HOLES[0]),
        _circle("right hole", PLATE_HOLES[1]),
        _edge("top", (-0.8, -1.0), (0.8, -1.0)),
        _edge("bottom", (-0.8, 1.0), (0.8, 1.0)),
        _edge("left side", (-1.0, -0.8), (-1.0, 0.8)),
    ]


def plate_dimensions(unit: float) -> list[dict[str, Any]]:
    """One of every kind, with limits of 0.6 units of the drawing either side."""

    def length(name: str, kind: str, a: str, b: str | None, nominal: float, **own: Any) -> dict[str, Any]:
        n = nominal * unit
        return {"name": name, "kind": kind, "a": a, "b": b, "nominal": n, "lower": n - 0.6 * unit, "upper": n + 0.6 * unit, **own}

    def zone(name: str, kind: str, a: str, b: str, **own: Any) -> dict[str, Any]:
        return {"name": name, "kind": kind, "a": a, "b": b, "nominal": 0.0, "upper": 0.8 * unit, **own}

    return [
        length("left bore", "diameter", "left hole", None, 24.0),
        length("hole distance", "point_point_distance", "left hole", "right hole", 64.0),
        length("hole to top", "point_line_distance", "left hole", "top", 40.0),
        length("wall at the side", "line_circle_distance", "left side", "left hole", 16.0),
        length("web", "circle_circle_distance", "left hole", "right hole", 40.0),
        {"name": "holes in line", "kind": "concentricity", "a": "left hole", "b": "right hole", "nominal": 128.0 * unit, "lower": 126.0 * unit, "upper": 130.0 * unit},
        {"name": "corner", "kind": "line_line_angle", "a": "top", "b": "left side", "nominal": 90.0, "lower": 89.0, "k": 2.0},
        length("height", "gap", "top", "bottom", 80.0, width="largest", reference="second", max_angle_deg=2.0),
        zone("sides parallel", "parallelism", "bottom", "top", length=120.0 * unit),
        zone("side square", "perpendicularity", "left side", "top", length=80.0 * unit),
    ]


#: A part turned and moved, and one whose left hole is 1.2 units too large.
GOOD_POSE = (171.3, 112.6, 17.0)
BAD_POSE = (150.2, 126.7, -8.0)
BAD_HOLES = ((-32.0, 0.0, 12.6), *PLATE_HOLES[1:])
#: Two parts in one frame.
CROWD = ((85.0, 60.0, 0.0), (225.0, 175.0, 5.0))


def _post(client: TestClient, url: str, body: Any) -> Any:
    response = client.post(url, json=body)
    assert response.status_code == 200, (url, response.text)
    return response.json()


def run_recipes(client: TestClient, files: dict[str, bytes], mapping: dict[str, str]) -> dict[str, tuple[str, Any, Any]]:
    """The recipe runs: `{fixture: (description, request, response)}`. A request holds the
    recipe as it is created and the run of it. `files` and `mapping` get what they use."""

    def image(name: str, pixels: np.ndarray, placeholder: str) -> str:
        files[name] = png(pixels)
        image_id = client.post("/api/images", files={"file": (name, files[name], "image/png")}).json()["id"]
        mapping[image_id] = placeholder
        return image_id

    def teach(image_id: str, placeholder: str) -> str:
        model = _post(client, "/api/models", {"image_id": image_id, "roi": PLATE_ROI, "min_contrast": 0.2, "origin": list(PLATE_CENTRE)})
        mapping[model["id"]] = placeholder
        return model["id"]

    def run(recipe: dict[str, Any], images: list[str], **own: Any) -> tuple[Any, Any]:
        stored = _post(client, "/api/recipes", recipe)
        assert stored["problems"] == []
        mapping[stored["id"]] = "$RECIPE_ID"
        request = {"image_ids": images, "version": 1, **own}
        return {"recipe": recipe, "run": request}, _post(client, f"/api/recipes/{stored['id']}/run", request)

    taught = image("plate.png", plates_px([(*PLATE_CENTRE, 0.0)]), "$PLATE_ID")
    good = image("plate_good.png", plates_px([GOOD_POSE]), "$PLATE_GOOD_ID")
    bad = image("plate_bad.png", plates_px([BAD_POSE], BAD_HOLES), "$PLATE_BAD_ID")
    empty = image("plate_empty.png", plates_px([]), "$PLATE_EMPTY_ID")
    model = teach(taught, "$PLATE_MODEL_ID")
    base = {
        "model": {"id": model}, "search": {"min_score": 0.6}, "objects": plate_objects(),
        "image_limits": {"max_clipped": 0.01, "min_level": 120.0, "min_sharpness": 0.05},
    }
    out = {}
    request, response = run(base | {"name": "plate px", "unit": "px", "dimensions": plate_dimensions(1.0)}, [good, bad])
    out["recipe_px"] = ("A recipe in pixels over a good part and one with a bore too large.", request, response)
    request, response = run(
        base | {"name": "plate missing", "unit": "px", "parts_per_frame": 2, "dimensions": plate_dimensions(1.0)[:2]},
        [good, empty],
    )
    out["recipe_missing"] = (
        "Two parts expected: one of them, then both, are missing. An empty frame is dark, without contrast.",
        request,
        response,
    )

    crowd = image("plate_crowd.png", plates_px(list(CROWD)), "$PLATE_CROWD_ID")
    dimensions = plate_dimensions(1.0)[:2]
    request, response = run(base | {"name": "plate crowd", "unit": "px", "dimensions": dimensions}, [crowd, good])
    out["recipe_crowd"] = ("One part expected: two are there, then one.", request, response)
    close = [dimensions[0], dimensions[1] | {"allowance": 0.4}]
    request, response = run(base | {"name": "plate crowd close", "unit": "px", "dimensions": close}, [crowd])
    out["recipe_crowd_close"] = ("Two parts for one, which is uncertain by a dimension too.", request, response)
    # The same bore twice: only the smaller allowance leaves it inside its limits by k times as much.
    allowances = [dimensions[0] | {"name": f"allowance {a}", "allowance": a} for a in (0.25, 0.4)]
    request, response = run(base | {"name": "plate allowance", "unit": "px", "dimensions": allowances}, [good])
    out["recipe_allowance"] = ("An allowance that leaves a good bore inside its limits, and one that does not.", request, response)

    files["plate_calibration.json"] = plate_calibration_json()
    calibration = client.post(
        "/api/calibration",
        files={"file": ("plate_calibration.json", files["plate_calibration.json"], "application/json")},
    ).json()["id"]
    mapping[calibration] = "$PLATE_CALIBRATION_ID"
    taught_mm = image("plate_mm.png", plate_mm((0.0, 0.0, 0.0)), "$PLATE_MM_ID")
    moved_mm = image("plate_mm_moved.png", plate_mm((4.0, -3.0, 10.0)), "$PLATE_MM_MOVED_ID")
    model_mm = teach(taught_mm, "$PLATE_MM_MODEL_ID")
    request, response = run(
        base
        | {
            "name": "plate mm", "unit": "mm", "model": {"id": model_mm},
            "calibration": {"id": calibration, "camera_index": 0},
            "objects": plate_mm_objects(),
            "dimensions": plate_dimensions(PLATE_MM),
        },
        [moved_mm],
        overlay=True,
    )
    out["recipe_mm"] = ("A recipe in millimetres under a camera tilted 12 degrees, with the overlay.", request, response)
    return out


def recipe_document(client: TestClient) -> dict[str, Any]:
    """The recipe of `recipe_rules.json` as the lab stores and exports it, with the model's id
    and hash replaced."""
    rules = json.loads((FIXTURES_DIR / "recipe_rules.json").read_text())
    pixels = png(plates_px([(*PLATE_CENTRE, 0.0)]))
    image_id = client.post("/api/images", files={"file": ("plate.png", pixels, "image/png")}).json()["id"]
    model = _post(client, "/api/models", {"image_id": image_id, "roi": PLATE_ROI, "min_contrast": 0.2, "origin": list(PLATE_CENTRE)})
    stored = _post(client, "/api/recipes", rules["recipe"] | {"model": {"id": model["id"]}})["recipe"]
    stored["model"] = {"id": "$PLATE_MODEL_ID", "sha256": "$SHA256"}
    return stored


def plate_mm_objects() -> list[dict[str, Any]]:
    """Where the plate's features are in the taught millimetre frame, in pixels. The scale there
    differs from that of `plate_objects` by the ratio of `PLATE_F * PLATE_MM / PLATE_DISTANCE_MM`."""
    scale = PLATE_F * PLATE_MM / PLATE_DISTANCE_MM
    out = []
    for obj in plate_objects():
        obj = dict(obj)
        for field, centre in (("cx", 0), ("cy", 1), ("ax", 0), ("ay", 1), ("bx", 0), ("by", 1)):
            if field in obj:
                obj[field] = PLATE_CENTRE[centre] + scale * (obj[field] - PLATE_CENTRE[centre])
        if "r" in obj:
            obj["r"] *= scale
        out.append(obj)
    return out
