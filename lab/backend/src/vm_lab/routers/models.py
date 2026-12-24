from __future__ import annotations

import io
import math
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Response
from PIL import Image as PILImage

import vision_metrology as vm

from vm_lab.errors import crop_spec, refusals
from vm_lab.schemas import (
    ContourOut,
    ModelCreateRequest,
    ModelCropRequest,
    ModelGeometryOut,
    ModelOut,
    PoseConstraintOut,
    TeachPreviewRequest,
    TeachPreviewResponse,
)
from vm_lab.store import store

router = APIRouter(prefix="/api/models", tags=["models"])

_MASK_DILATION = 6


def _constraint(model_id: str) -> PoseConstraintOut | None:
    try:
        c = store.get_model(model_id).constraint
    except (OSError, ValueError):
        return None
    return PoseConstraintOut(position=c.position, weakest_direction=c.weakest_direction, angle=c.angle, scale=c.scale)


def _to_out(rec) -> ModelOut:  # noqa: ANN001 - ModelRecord, avoids a circular import at type level
    return ModelOut(
        id=rec.id,
        image_id=rec.image_id,
        roi=rec.roi,
        min_contrast=rec.min_contrast,
        max_levels=rec.max_levels,
        origin=rec.origin,
        num_levels_built=rec.num_levels_built,
        point_counts=rec.point_counts,
        reference_angle=getattr(rec, "reference_angle", 0.0),
        constraint=_constraint(rec.id),
    )


def _contours_in_roi(
    img: np.ndarray, roi: tuple[float, float, float, float], min_contrast: float
) -> list[ContourOut]:
    h_img, w_img = img.shape[:2]
    x0 = max(0, int(math.floor(roi[0])))
    y0 = max(0, int(math.floor(roi[1])))
    x1 = min(w_img, int(math.ceil(roi[0] + roi[2])))
    y1 = min(h_img, int(math.ceil(roi[1] + roi[3])))
    if x1 <= x0 or y1 <= y0:
        raise HTTPException(400, "roi must have positive extent inside the image")

    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    floor = vm.Contrast.fraction_of_range(min_contrast).resolve_for(crop)
    edgels = [e for e in vm.detect_edges(crop) if e.strength >= floor]
    graph = vm.build_graph_from_edgels(
        crop.shape[1], crop.shape[0], edgels, record_strengths=True
    )

    polylines = graph.polylines()
    lengths = graph.edge_lengths()
    scores = graph.edge_scores()
    loops = graph.edge_is_loops()

    out: list[ContourOut] = []
    for i, (poly, length, score, closed) in enumerate(
        zip(polylines, lengths, scores, loops, strict=True)
    ):
        shifted = poly.astype(np.float64, copy=True)
        shifted[:, 0] += float(x0)
        shifted[:, 1] += float(y0)
        out.append(
            ContourOut(
                id=i,
                points=[float(v) for v in shifted.ravel()],
                closed=bool(closed),
                length=float(length),
                mean_strength=float(score),
            )
        )
    return out


def _mask_for_contours(
    height: int, width: int, contours: list[ContourOut], keep: list[int]
) -> np.ndarray:
    by_id = {c.id: c for c in contours}
    mask = np.zeros((height, width), dtype=np.uint8)
    painted = 0
    for cid in keep:
        contour = by_id.get(cid)
        if contour is None:
            raise HTTPException(400, f"no contour with id {cid} in this ROI")
        pts = contour.points
        for i in range(0, len(pts) - 1, 2):
            cx = round(pts[i])
            cy = round(pts[i + 1])
            y0 = max(0, cy - _MASK_DILATION)
            y1 = min(height, cy + _MASK_DILATION + 1)
            x0 = max(0, cx - _MASK_DILATION)
            x1 = min(width, cx + _MASK_DILATION + 1)
            if y0 < y1 and x0 < x1:
                mask[y0:y1, x0:x1] = 255
            painted += 1
    if painted == 0:
        raise HTTPException(400, "no contours selected -- a model needs at least one")
    return mask


@router.post("/preview", response_model=TeachPreviewResponse)
async def teach_preview(req: TeachPreviewRequest) -> TeachPreviewResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    img = store.load_array(req.image_id)
    contours = _contours_in_roi(img, req.roi, req.min_contrast)
    total_points = sum(len(c.points) // 2 for c in contours)
    return TeachPreviewResponse(contours=contours, total_points=total_points)


@router.post("", response_model=ModelOut)
async def create_model(req: ModelCreateRequest) -> ModelOut:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    img = store.load_array(req.image_id)
    mask: np.ndarray | None = None
    if req.keep_contours is not None:
        contours = _contours_in_roi(img, req.roi, req.min_contrast)
        mask = _mask_for_contours(img.shape[0], img.shape[1], contours, req.keep_contours)

    with refusals():
        config = vm.ShapeModelConfig(
            max_levels=req.max_levels,
            min_contrast=vm.Contrast.fraction_of_range(req.min_contrast),
            origin=req.origin,
            reference_angle=req.reference_angle,
        )
    try:
        model = vm.ShapeModel(img, req.roi, config, mask=mask)
    except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the caller
        raise HTTPException(400, f"teach failed: {exc}") from None
    rec = store.add_model(req.image_id, req.roi, req.min_contrast, req.max_levels, model)
    return _to_out(rec)


@router.get("", response_model=list[ModelOut])
async def list_models() -> list[ModelOut]:
    return [_to_out(r) for r in store.models.values()]


@router.get("/{model_id}/geometry", response_model=ModelGeometryOut)
async def model_geometry(
    model_id: str, level: int = 0, frame: Literal["reference", "model"] = "reference"
) -> ModelGeometryOut:
    if model_id not in store.models:
        raise HTTPException(404, f"no such model: {model_id}")
    model = store.get_model(model_id)
    pairs = model.model_geometry(level) if frame == "model" else model.reference_geometry(level)
    origin = model.origin
    return ModelGeometryOut(
        model_id=model_id,
        level=level,
        origin=(float(origin[0]), float(origin[1])),
        reference_angle=float(model.reference_angle),
        points=[float(c) for quad in pairs for c in quad],
        frame=frame,
    )


@router.post("/{model_id}/crop")
async def model_crop(model_id: str, req: ModelCropRequest) -> Response:
    if model_id not in store.models:
        raise HTTPException(404, f"no such model: {model_id}")
    rec = store.models[model_id]
    model = store.get_model(model_id)
    img = store.load_array(rec.image_id)
    spec = crop_spec(req.rect, req.px_per_unit, normalize_scale=True)
    dst, _mask = model.reference_frame_map(spec).apply_with_mask(img, border_mode="constant")
    buf = io.BytesIO()
    PILImage.fromarray(dst).save(buf, "PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@router.delete("/{model_id}")
async def delete_model(model_id: str) -> dict[str, str]:
    try:
        store.delete_model(model_id)
    except KeyError:
        raise HTTPException(404, f"no such model: {model_id}") from None
    return {"deleted": model_id}
