"""Image preprocessing router: linear filters, median, morphology, and chamfer distance."""

from __future__ import annotations

import hashlib
import io
import time
from collections import OrderedDict

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from PIL import Image as PILImage

import vision_metrology as vm

from vm_lab.schemas import ImageOut, PreprocessRequest, PreprocessResponse, PreprocessSaveRequest
from vm_lab.store import store

router = APIRouter(prefix="/api/preprocess", tags=["preprocess"])

_MAX_CACHE = 64
_cache: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_next_id = 1


def _encode_gray_png(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(arr_u8, mode="L").save(buf, "PNG")
    return buf.getvalue()


def _etag(payload: bytes) -> str:
    return f'"{hashlib.sha256(payload).hexdigest()[:16]}"'


def _put_cache(png_bytes: bytes, suggested_name: str) -> str:
    global _next_id
    rid = f"pre-{_next_id}"
    _next_id += 1
    _cache[rid] = (png_bytes, suggested_name)
    while len(_cache) > _MAX_CACHE:
        _cache.popitem(last=False)
    return rid


@router.post("", response_model=PreprocessResponse)
async def run_preprocess(req: PreprocessRequest) -> PreprocessResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")

    rec = store.images[req.image_id]
    gray = store.load_array(req.image_id)
    threshold_used: int | None = None

    if req.op == "binomial" and (req.order % 2 != 0 or not 2 <= req.order <= 12):
        raise HTTPException(400, "binomial order must be an even integer in 2..=12")

    t0 = time.perf_counter()
    op = req.op
    border = req.border
    val = req.constant_value

    if op == "box_mean":
        raw = vm.box_mean(gray, req.radius, border=border, value=val)
    elif op == "binomial":
        raw = vm.binomial(gray, req.order, border=border, value=val)
    elif op == "gaussian":
        raw = vm.gaussian(gray, req.sigma, border=border, value=float(val))
    elif op == "median":
        raw = vm.median(gray, req.radius, border=border, value=val)
    elif op == "erode_gray":
        raw = vm.erode_gray(gray, req.radius, border=border, value=val)
    elif op == "dilate_gray":
        raw = vm.dilate_gray(gray, req.radius, border=border, value=val)
    elif op == "open_gray":
        raw = vm.open_gray(gray, req.radius, border=border, value=val)
    elif op == "close_gray":
        raw = vm.close_gray(gray, req.radius, border=border, value=val)
    elif op == "morph_gradient":
        raw = vm.morph_gradient(gray, req.radius, border=border, value=val)
    elif op == "top_hat":
        raw = vm.top_hat(gray, req.radius, border=border, value=val)
    elif op == "black_hat":
        raw = vm.black_hat(gray, req.radius, border=border, value=val)
    else:
        t = req.threshold if req.threshold is not None else int(vm.otsu_threshold(gray))
        threshold_used = t
        mask = vm.threshold_binary(gray, t)
        if op == "erode_binary":
            raw = vm.erode_binary(mask, shape=req.structuring_element, radius=req.radius)
        elif op == "dilate_binary":
            raw = vm.dilate_binary(mask, shape=req.structuring_element, radius=req.radius)
        elif op == "open_binary":
            raw = vm.open_binary(mask, shape=req.structuring_element, radius=req.radius)
        elif op == "close_binary":
            raw = vm.close_binary(mask, shape=req.structuring_element, radius=req.radius)
        elif op == "thin_binary":
            raw = vm.thin_binary(mask)
        elif op == "chamfer_distance":
            raw = vm.chamfer_distance(mask)
        else:
            raise HTTPException(400, f"unsupported preprocess op: {op}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    min_v = float(raw.min()) if raw.size else 0.0
    max_v = float(raw.max()) if raw.size else 0.0
    mean_v = float(raw.mean()) if raw.size else 0.0

    if op == "chamfer_distance":
        span = max_v - min_v
        if span > 1e-6:
            disp = np.clip(np.round((raw - min_v) * (255.0 / span)), 0, 255).astype(np.uint8)
        else:
            disp = np.zeros_like(raw, dtype=np.uint8)
    elif raw.dtype != np.uint8:
        disp = np.clip(np.round(raw), 0, 255).astype(np.uint8)
    else:
        disp = raw

    stem = rec.filename.rsplit(".", 1)[0]
    png_bytes = _encode_gray_png(disp)
    result_id = _put_cache(png_bytes, f"{stem}_{op}.png")
    h, w = disp.shape

    return PreprocessResponse(
        result_id=result_id,
        op=op,
        width=int(w),
        height=int(h),
        elapsed_ms=elapsed_ms,
        threshold_used=threshold_used,
        min_value=min_v,
        max_value=max_v,
        mean_value=mean_v,
        image_url=f"/api/preprocess/{result_id}/image",
    )


@router.get("/{result_id}/image")
async def get_preprocess_image(result_id: str, request: Request) -> Response:
    entry = _cache.get(result_id)
    if entry is None:
        raise HTTPException(404, f"no such preprocess result: {result_id}")
    payload, _ = entry
    tag = _etag(payload)
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304)
    return Response(content=payload, media_type="image/png", headers={"ETag": tag})


@router.post("/{result_id}/save", response_model=ImageOut)
async def save_preprocess_image(result_id: str, req: PreprocessSaveRequest | None = None) -> ImageOut:
    entry = _cache.get(result_id)
    if entry is None:
        raise HTTPException(404, f"no such preprocess result: {result_id}")
    payload, default_name = entry
    filename = (req.filename.strip() if req and req.filename else "") or default_name
    rec = store.add_image(filename, payload)
    return ImageOut(id=rec.id, filename=rec.filename, width=rec.width, height=rec.height, sha256=rec.sha256)
