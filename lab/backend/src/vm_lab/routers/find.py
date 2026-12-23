from __future__ import annotations

import math
import time

from fastapi import APIRouter, HTTPException

import vision_metrology as vm

from vm_lab.errors import refusals
from vm_lab.schemas import (
    BatchFindItemOut,
    BatchFindRequest,
    BatchFindResponse,
    FindRequest,
    FindResponse,
    MatchOut,
    ScaleFindRequest,
    ScaleFindResponse,
)
from vm_lab.store import store

router = APIRouter(prefix="/api/find", tags=["find"])


def _to_match_out(m: vm.ShapeMatch) -> MatchOut:
    return MatchOut(
        x=m.x, y=m.y, angle=m.angle, scale=m.scale, score=m.score, support=m.support, level=m.level
    )


def run_find(req: FindRequest) -> list[vm.ShapeMatch]:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    if req.model_id not in store.models:
        raise HTTPException(404, f"no such model: {req.model_id}")
    img = store.load_array(req.image_id)
    model = store.get_model(req.model_id)
    with refusals():
        tuning = None
        if req.tuning is not None:
            d = vm.ShapeSearchTuning()
            tuning = vm.ShapeSearchTuning(
                greediness=req.tuning.greediness if req.tuning.greediness is not None else d.greediness,
                angle_step=req.tuning.angle_step,
                scale_step=req.tuning.scale_step,
                last_level=req.tuning.last_level if req.tuning.last_level is not None else d.last_level,
                max_candidates=(
                    req.tuning.max_candidates
                    if req.tuning.max_candidates is not None
                    else d.max_candidates
                ),
                proposal_min_score=req.tuning.proposal_min_score,
                coarse_score_factor=(
                    req.tuning.coarse_score_factor
                    if req.tuning.coarse_score_factor is not None
                    else d.coarse_score_factor
                ),
            )
        min_contrast = (
            vm.Contrast.fraction_of_range(req.min_contrast)
            if req.min_contrast is not None
            else None
        )
        config = vm.ShapeSearchConfig(
            min_score=req.min_score,
            max_matches=req.max_matches,
            roi=req.roi,
            angle_range=req.angle_range,
            scale_range=req.scale_range,
            refinement=req.refinement,
            min_contrast=min_contrast,
            tuning=tuning,
        )
        return vm.ShapeMatcher(config).find(img, model)


@router.post("", response_model=FindResponse)
async def find(req: FindRequest) -> FindResponse:
    matches = run_find(req)
    return FindResponse(matches=[_to_match_out(m) for m in matches])


@router.post("/batch", response_model=BatchFindResponse)
async def batch_find(req: BatchFindRequest) -> BatchFindResponse:
    items: list[BatchFindItemOut] = []
    for image_id in req.image_ids:
        started = time.perf_counter()
        sub_req = FindRequest(
            image_id=image_id,
            model_id=req.model_id,
            min_score=req.min_score,
            max_matches=req.max_matches,
            angle_range=req.angle_range,
            scale_range=req.scale_range,
            refinement=req.refinement,
            min_contrast=req.min_contrast,
            tuning=req.tuning,
        )
        try:
            matches = run_find(sub_req)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            items.append(
                BatchFindItemOut(
                    image_id=image_id,
                    matches=[_to_match_out(m) for m in matches],
                    elapsed_ms=elapsed_ms,
                )
            )
        except HTTPException as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            items.append(
                BatchFindItemOut(
                    image_id=image_id,
                    matches=[],
                    elapsed_ms=elapsed_ms,
                    error=str(exc.detail),
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolated per-frame error
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            items.append(
                BatchFindItemOut(
                    image_id=image_id,
                    matches=[],
                    elapsed_ms=elapsed_ms,
                    error=str(exc),
                )
            )
    return BatchFindResponse(items=items)


@router.post("/scale", response_model=ScaleFindResponse)
async def find_scale(req: ScaleFindRequest) -> ScaleFindResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    if req.model_id not in store.models:
        raise HTTPException(404, f"no such model: {req.model_id}")
    img = store.load_array(req.image_id)
    h, w = img.shape
    model = store.get_model(req.model_id)

    with refusals():
        moments_cfg = vm.MomentScaleConfig(polarity=req.polarity)
        angle_margin = (
            math.radians(req.angle_margin_deg)
            if req.angle_margin_deg is not None and req.angle_margin_deg > 0.0
            else None
        )
        logpolar_cfg = vm.LogPolarScaleConfig(angle_margin=angle_margin)
        search_cfg = vm.ShapeSearchConfig(min_score=req.min_score, max_matches=req.max_matches)
        inv_cfg = vm.ScaleInvariantConfig(
            moments=moments_cfg,
            logpolar=logpolar_cfg,
            search=search_cfg,
        )

        roi = req.roi if req.roi is not None else (0.0, 0.0, float(w), float(h))
        center = req.center if req.center is not None else (w * 0.5, h * 0.5)

        t0 = time.perf_counter()
        if req.method == "logpolar":
            est = vm.estimate_scale_logpolar(model, img, center, logpolar_cfg)
            matches = (
                vm.find_scale_invariant_center(model, img, center, inv_cfg) if req.verify else []
            )
        else:
            est = vm.estimate_scale_moments(model, img, roi, moments_cfg)
            matches = vm.find_scale_invariant_roi(model, img, roi, inv_cfg) if req.verify else []
    if est is None:
        raise HTTPException(422, "found nothing to estimate the scale from")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return ScaleFindResponse(
        elapsed_ms=elapsed_ms,
        scale=float(est.scale),
        angle=float(est.angle) if est.angle is not None else None,
        estimate_score=float(est.score),
        matches=[_to_match_out(m) for m in matches],
    )
