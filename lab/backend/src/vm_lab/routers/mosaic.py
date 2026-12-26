"""POST /api/mosaic: the views of several calibrated cameras on one grid of a plane. `vm.mosaic`
takes each pixel from the camera that reads it closest to its own principal point, and
`source_id` is 255 where no camera covers one.

**Feathering is opt-in and display-only.** `GET .../image?feather=true` returns a linear,
inverse-distance-weighted blend across the overlap instead -- never the default, and never
what `source_id`/coverage numbers describe (a measurement should always trace to one
camera). Both variants are rendered once at `POST` time and cached, mirroring `rectify.py`'s
crop cache: in-memory only, keyed by mosaic id, overwritten by nothing (each `POST` gets a
fresh id) and never disk-persisted.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from PIL import Image as PILImage

import vision_metrology as vm

from vm_lab.errors import refusals
from vm_lab.routers.measure import plane_from
from vm_lab.schemas import (
    MosaicCameraCoverageOut,
    MosaicOverlapOut,
    MosaicRequest,
    MosaicResponse,
)
from vm_lab.store import store, usable_camera

router = APIRouter(prefix="/api/mosaic", tags=["mosaic"])

# Flat fill for a grid pixel no camera covers.
_UNCOVERED_FILL = 30
# The grid fitted to the cameras' footprints: its width in pixels, not the dataset's own
# resolution, and its margin on each side as a share of the footprint.
_AUTO_TARGET_W = 800
_AUTO_MARGIN = 0.02
# The most pixels it is high, as `MosaicGridIn` allows and as in the desktop app.
_AUTO_MAX_H = 2000
# Palette for the `source_id` PNG; cycles if more cameras are requested.
_PALETTE = [
    (80, 140, 255),
    (255, 160, 60),
    (90, 220, 120),
    (230, 90, 200),
    (240, 220, 60),
    (120, 200, 230),
]

# mosaic_id -> {"mosaic": (h,w) u8, "feather": (h,w) u8, "source_id": (h,w) u8}
_mosaic_cache: dict[str, dict[str, np.ndarray]] = {}
_next_mosaic_id = 1


def _etag(payload: bytes) -> str:
    return f'"{hashlib.sha256(payload).hexdigest()[:16]}"'


def _resolve_cameras(req: MosaicRequest) -> list[tuple[vm.CameraModel, np.ndarray]]:
    """Each requested camera, with its pose from the frame of the request's plane."""
    from_plane = plane_from(req.plane).reference_from_plane()
    if req.calibration_id not in store.calibrations:
        raise HTTPException(404, f"no such calibration: {req.calibration_id}")
    try:
        cameras = store.get_calibration(req.calibration_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    resolved: list[tuple[vm.CameraModel, np.ndarray]] = []
    for c in req.cameras:
        if not 0 <= c.camera_index < len(cameras):
            raise HTTPException(
                400,
                f"camera_index {c.camera_index} out of range "
                f"(calibration has {len(cameras)} cameras)",
            )
        if c.image_id not in store.images:
            raise HTTPException(404, f"no such image: {c.image_id}")
        try:
            camera, pose = usable_camera(cameras, c.camera_index)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        resolved.append((camera, pose @ from_plane))
    return resolved


def _resolve_grid(req: MosaicRequest, cams: list[tuple[vm.CameraModel, np.ndarray]], images: list[np.ndarray]) -> vm.PlaneGrid:
    g = req.grid
    if None not in (g.origin_mm, g.mm_per_px, g.width, g.height):
        return vm.PlaneGrid(g.origin_mm, g.mm_per_px, g.width, g.height)
    try:
        auto = vm.PlaneGrid.covering(
            cams, [(img.shape[1], img.shape[0]) for img in images], _AUTO_MARGIN, _AUTO_TARGET_W
        )
    except ValueError:
        raise HTTPException(
            422,
            "none of the requested cameras sees the plane -- check the plane and the "
            "calibration, or pass a full grid: origin_mm, mm_per_px, width and height",
        ) from None
    origin = g.origin_mm if g.origin_mm is not None else auto.origin_mm
    mm_per_px = g.mm_per_px if g.mm_per_px is not None else auto.mm_per_px
    w = g.width if g.width is not None else auto.w
    h = g.height if g.height is not None else min(auto.h, _AUTO_MAX_H)
    return vm.PlaneGrid(origin, mm_per_px, w, h)


def _composite(
    grid: vm.PlaneGrid, cams: list[tuple[vm.CameraModel, np.ndarray]], images: list[np.ndarray]
) -> dict[str, Any]:
    with refusals():
        composed = vm.mosaic(cams, images, grid, fill=float(_UNCOVERED_FILL))
    views = composed.views
    rectified_stack = np.stack([v.image for v in views]).astype(np.float64)  # (C, h, w)
    mask_stack = np.stack([v.mask for v in views]) == 255  # (C, h, w) bool
    dist_stack = np.stack([v.off_axis for v in views]).astype(np.float64)  # (C, h, w)

    # Feather (display-only): inverse-distance weighting among valid cameras.
    eps = 1.0
    weights = np.where(mask_stack, 1.0 / (dist_stack + eps), 0.0)
    weight_sum = weights.sum(axis=0)
    feather = np.where(
        weight_sum > 0,
        (weights * rectified_stack).sum(axis=0) / np.maximum(weight_sum, 1e-9),
        float(_UNCOVERED_FILL),
    )

    # max - min over *valid* cameras only, without `nanmax`/`nanmin` (which
    # warn on an all-invalid pixel -- exactly the pixels `overlap_mask`
    # excludes below anyway, so sentinel fills are simpler than suppressing
    # a warning for a value never read).
    n_valid = mask_stack.sum(axis=0)
    overlap_mask = n_valid >= 2
    masked_hi = np.where(mask_stack, rectified_stack, -np.inf).max(axis=0)
    masked_lo = np.where(mask_stack, rectified_stack, np.inf).min(axis=0)
    disparity = masked_hi - masked_lo

    return {
        "mosaic": composed.image,
        "feather": np.clip(feather, 0, 255).astype(np.uint8),
        "source_id": composed.source,
        "views": views,
        "mask_stack": mask_stack,
        "overlap_mask": overlap_mask,
        "disparity": disparity,
    }


def _stats(
    req: MosaicRequest, result: dict[str, Any]
) -> tuple[list[MosaicCameraCoverageOut], float, float, float | None, float | None]:
    mask_stack = result["mask_stack"]
    n = mask_stack.shape[1] * mask_stack.shape[2]
    coverage = [
        MosaicCameraCoverageOut(
            camera_index=c.camera_index,
            image_id=c.image_id,
            coverage_fraction=float(mask_stack[i].sum()) / n,
        )
        for i, c in enumerate(req.cameras)
    ]
    any_valid = mask_stack.any(axis=0)
    union = int(any_valid.sum())
    overlap = int(result["overlap_mask"].sum())
    union_fraction = union / n
    overlap_fraction = (overlap / union) if union > 0 else 0.0

    disparities = result["disparity"][result["overlap_mask"]]
    if disparities.size == 0:
        return coverage, union_fraction, overlap_fraction, None, None
    p50 = float(np.percentile(disparities, 50))
    p95 = float(np.percentile(disparities, 95))
    return coverage, union_fraction, overlap_fraction, p50, p95


def _overlaps(req: MosaicRequest, result: dict[str, Any]) -> list[MosaicOverlapOut]:
    """How well each pair of views agrees where both cover the grid. Low when the plane is not
    where the part is: each view then shows it somewhere else."""
    views = result["views"]
    out = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            a, b = views[i], views[j]
            agreement = vm.masked_zncc(a.image, b.image, a.mask, b.mask)
            if agreement.pixels == 0:
                continue
            out.append(
                MosaicOverlapOut(
                    camera_a=req.cameras[i].camera_index,
                    camera_b=req.cameras[j].camera_index,
                    pixels=agreement.pixels,
                    zncc=agreement.zncc,
                )
            )
    return out


def _colorize_source_id(source_id: np.ndarray, intensity: np.ndarray) -> bytes:
    h, w = source_id.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    k = (intensity.astype(np.float64) / 255.0)[:, :, None]
    for i, color in enumerate(_PALETTE):
        sel = source_id == i
        if sel.any():
            rgb[sel] = (np.array(color, dtype=np.float64) * k[sel]).round().clip(0, 255).astype(np.uint8)
    rgb[source_id == 255] = (24, 24, 28)
    buf = io.BytesIO()
    PILImage.fromarray(rgb, mode="RGB").save(buf, "PNG")
    return buf.getvalue()


def _gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


@router.post("", response_model=MosaicResponse)
async def mosaic(req: MosaicRequest) -> MosaicResponse:
    global _next_mosaic_id

    cams = _resolve_cameras(req)
    images = [store.load_array(c.image_id) for c in req.cameras]
    grid = _resolve_grid(req, cams, images)

    result = _composite(grid, cams, images)
    coverage, union_fraction, overlap_fraction, p50, p95 = _stats(req, result)

    mosaic_id = f"mosaic-{_next_mosaic_id}"
    _next_mosaic_id += 1
    _mosaic_cache[mosaic_id] = {
        "mosaic": result["mosaic"],
        "feather": result["feather"],
        "source_id": result["source_id"],
    }

    return MosaicResponse(
        id=mosaic_id,
        width=grid.w,
        height=grid.h,
        origin_mm=grid.origin_mm,
        mm_per_px=grid.mm_per_px,
        image_url=f"/api/mosaic/{mosaic_id}/image",
        source_id_url=f"/api/mosaic/{mosaic_id}/source_id",
        cameras=coverage,
        union_coverage_fraction=union_fraction,
        overlap_fraction=overlap_fraction,
        seam_disparity_p50=p50,
        seam_disparity_p95=p95,
        overlaps=_overlaps(req, result),
    )


@router.get("/{mosaic_id}/image")
async def get_image(mosaic_id: str, request: Request, feather: bool = False) -> Response:
    cached = _mosaic_cache.get(mosaic_id)
    if cached is None:
        raise HTTPException(404, "no cached mosaic for this id -- POST /api/mosaic first")
    payload = _gray_png(cached["feather"] if feather else cached["mosaic"])
    tag = _etag(payload)
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304)
    return Response(content=payload, media_type="image/png", headers={"ETag": tag})


@router.get("/{mosaic_id}/source_id")
async def get_source_id(mosaic_id: str, request: Request) -> Response:
    cached = _mosaic_cache.get(mosaic_id)
    if cached is None:
        raise HTTPException(404, "no cached mosaic for this id -- POST /api/mosaic first")
    payload = _colorize_source_id(cached["source_id"], cached["mosaic"])
    tag = _etag(payload)
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304)
    return Response(content=payload, media_type="image/png", headers={"ETag": tag})
