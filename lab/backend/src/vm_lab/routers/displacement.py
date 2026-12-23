"""POST /api/displacement — pairwise subpixel inter-frame shift over an ordered image
sequence (`vm.displacement`, `crates/vision-metrology/src/corr/displacement.rs`).

Each consecutive pair in `image_ids` is tracked independently (the same `window` rect,
taken from the *first* image of each pair — i.e. always in the previous frame's own
coordinates, not re-anchored to `image_ids[0]`); the response also reports the running
cumulative trajectory the Motion tab plots. A pair whose window was not found says why in its
`status`, and the trajectory holds its last value there. A window that does not fit the
images is a 422 that names the pair.
"""

from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, HTTPException

import vision_metrology as vm

from vm_lab.schemas import (
    DisplacementPairOut,
    DisplacementRequest,
    DisplacementResponse,
    MaskedTranslationPairOut,
    MaskedTranslationRequest,
    MaskedTranslationResponse,
)
from vm_lab.store import store

router = APIRouter(prefix="/api/displacement", tags=["displacement"])


def _refine(req: DisplacementRequest) -> vm.Refine:
    if req.refine == "none":
        return vm.Refine.none()
    return vm.Refine.lucas_kanade(iters=req.lk_iters)


@router.post("", response_model=DisplacementResponse)
async def compute_displacement(req: DisplacementRequest) -> DisplacementResponse:
    for image_id in req.image_ids:
        if image_id not in store.images:
            raise HTTPException(404, f"no such image: {image_id}")

    cfg = vm.DisplacementConfig(
        window=req.window,
        search=(req.search_x, req.search_y),
        refine=_refine(req),
        min_score=req.min_score,
    )

    arrays = [store.load_array(image_id) for image_id in req.image_ids]

    pairs: list[DisplacementPairOut] = []
    cumulative_x = [0.0]
    cumulative_y = [0.0]
    for i in range(len(arrays) - 1):
        prev_id, curr_id = req.image_ids[i], req.image_ids[i + 1]
        try:
            d = vm.displacement(arrays[i], arrays[i + 1], cfg)
        except ValueError as exc:
            raise HTTPException(
                422, f"displacement failed between {prev_id} and {curr_id}: {exc}"
            ) from exc
        pairs.append(
            DisplacementPairOut(
                from_image_id=prev_id, to_image_id=curr_id, dx=d.dx, dy=d.dy, score=d.score, status=d.status
            )
        )
        found = d.status in ("accepted", "image_edge")
        cumulative_x.append(cumulative_x[-1] + (d.dx if found else 0.0))
        cumulative_y.append(cumulative_y[-1] + (d.dy if found else 0.0))

    return DisplacementResponse(pairs=pairs, cumulative_x=cumulative_x, cumulative_y=cumulative_y)


def _exclusion_mask(shape: tuple[int, int], roi: tuple[float, float, float, float] | None) -> np.ndarray | None:
    if roi is None:
        return None
    h, w = shape
    x0 = max(0, int(round(roi[0])))
    y0 = max(0, int(round(roi[1])))
    x1 = min(w, int(round(roi[0] + roi[2])))
    y1 = min(h, int(round(roi[1] + roi[3])))
    mask = np.full((h, w), 255, dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 0
    return mask


@router.post("/masked", response_model=MaskedTranslationResponse)
async def compute_masked_displacement(
    req: MaskedTranslationRequest,
) -> MaskedTranslationResponse:
    for image_id in req.image_ids:
        if image_id not in store.images:
            raise HTTPException(404, f"no such image: {image_id}")

    try:
        cfg = vm.TranslationConfig(
            search_radius=req.search_radius,
            min_support=req.min_support,
            min_score=req.min_score,
            min_margin=req.min_margin,
            region_check=vm.RegionCheck() if req.region_check else None,
        )
        est = vm.TranslationEstimator(cfg)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    arrays = [store.load_array(image_id) for image_id in req.image_ids]
    pairs: list[MaskedTranslationPairOut] = []
    cumulative_x = [0.0]
    cumulative_y = [0.0]

    t0 = time.perf_counter()
    for i in range(len(arrays) - 1):
        prev_id, curr_id = req.image_ids[i], req.image_ids[i + 1]
        prev_arr, curr_arr = arrays[i], arrays[i + 1]
        prev_mask = _exclusion_mask(prev_arr.shape, req.exclude_roi)
        curr_mask = _exclusion_mask(curr_arr.shape, req.exclude_roi)
        try:
            res = est.estimate(prev_arr, curr_arr, previous_mask=prev_mask, current_mask=curr_mask)
        except ValueError as exc:
            raise HTTPException(
                422, f"masked displacement failed between {prev_id} and {curr_id}: {exc}"
            ) from exc
        dx = float(res.shift[0]) if res.shift is not None else None
        dy = float(res.shift[1]) if res.shift is not None else None
        pairs.append(
            MaskedTranslationPairOut(
                from_image_id=prev_id,
                to_image_id=curr_id,
                status=res.status,
                dx=dx,
                dy=dy,
                score=float(res.score) if res.score is not None else None,
                margin=float(res.margin) if res.margin is not None else None,
                support=int(res.support),
                residual_rms=float(res.residual_rms) if res.residual_rms is not None else None,
                region_chi2=float(res.region_chi2) if res.region_chi2 is not None else None,
                gain=float(res.gain) if res.gain is not None else None,
                offset=float(res.offset) if res.offset is not None else None,
            )
        )
        if dx is not None and dy is not None and res.status == "accepted":
            cumulative_x.append(cumulative_x[-1] + dx)
            cumulative_y.append(cumulative_y[-1] + dy)
        else:
            cumulative_x.append(cumulative_x[-1])
            cumulative_y.append(cumulative_y[-1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return MaskedTranslationResponse(
        elapsed_ms=elapsed_ms,
        pairs=pairs,
        cumulative_x=cumulative_x,
        cumulative_y=cumulative_y,
    )
