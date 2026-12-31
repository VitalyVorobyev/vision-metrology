"""Feature extraction routers: edges & contours, LSD lines, segmentation/blobs, and laser stripe."""

from __future__ import annotations

import hashlib
import io
import math
import time
from collections import OrderedDict

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from PIL import Image as PILImage

import vision_metrology as vm

from vm_lab.errors import refusals
from vm_lab.schemas import (
    RibbonRequest,
    RibbonResponse,
    RibbonStationOut,
    BlobOut,
    EdgesRequest,
    EdgesResponse,
    FeatureContourOut,
    FeaturePrimitiveOut,
    LaserRequest,
    LaserResponse,
    LaserSampleOut,
    LineSegmentOut,
    LsdRequest,
    LsdResponse,
    OverlayPrimitiveOut,
    SegmentRequest,
    SegmentResponse,
)
from vm_lab.store import store

router = APIRouter(prefix="/api/features", tags=["features"])

_MAX_MASK_CACHE = 32
_mask_cache: OrderedDict[str, bytes] = OrderedDict()
_next_mask_id = 1

_BLOB_PALETTE = np.array(
    [
        [91, 157, 255],
        [61, 220, 132],
        [242, 169, 61],
        [51, 198, 227],
        [255, 107, 107],
        [192, 132, 252],
        [250, 204, 21],
        [244, 114, 182],
    ],
    dtype=np.uint8,
)


def _etag(payload: bytes) -> str:
    return f'"{hashlib.sha256(payload).hexdigest()[:16]}"'


def _put_mask(labels: np.ndarray) -> str:
    global _next_mask_id
    h, w = labels.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (12, 18, 32)
    fg = labels > 0
    if fg.any():
        idx = (labels[fg] - 1) % len(_BLOB_PALETTE)
        rgb[fg] = _BLOB_PALETTE[idx]
    buf = io.BytesIO()
    PILImage.fromarray(rgb, mode="RGB").save(buf, "PNG")
    rid = f"mask-{_next_mask_id}"
    _next_mask_id += 1
    _mask_cache[rid] = buf.getvalue()
    while len(_mask_cache) > _MAX_MASK_CACHE:
        _mask_cache.popitem(last=False)
    return rid


@router.post("/edges", response_model=EdgesResponse)
async def features_edges(req: EdgesRequest) -> EdgesResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    gray = store.load_array(req.image_id)
    h, w = gray.shape

    with refusals():
        edge_cfg = vm.Edge2DConfig(
            smooth_kind=req.smooth_kind,
            low_thresh=req.low_thresh,
            high_thresh=req.high_thresh,
            subpix=req.subpix,
        )
    t0 = time.perf_counter()
    with refusals():
        edgels = vm.Edge2DDetector(edge_cfg).detect(gray)

    contours_out: list[FeatureContourOut] = []
    primitives_out: list[FeaturePrimitiveOut] = []
    overlay: list[OverlayPrimitiveOut] = []
    node_count = 0
    junction_count = 0
    line_count = 0
    arc_count = 0
    unexplained_count = 0

    if req.build_contours:
        with refusals():
            graph = vm.build_graph_from_edgels(
                w,
                h,
                edgels,
                connectivity=req.connectivity,
                min_component_size=req.min_component_size,
                record_strengths=True,
            )
        node_count = graph.num_nodes
        junction_count = graph.num_junctions
        polylines = graph.polylines()
        lengths = graph.edge_lengths()
        scores = graph.edge_scores()
        loops = graph.edge_is_loops()

        with refusals():
            seg_cfg = vm.ContourSegmentConfig(
                max_line_dev=req.max_line_dev,
                max_arc_dev=req.max_arc_dev,
                min_segment_points=req.min_segment_points,
            )

        # Order longest contours first for readability in inspector and bounded overlay density.
        order = sorted(range(len(polylines)), key=lambda idx: lengths[idx], reverse=True)
        for idx in order:
            pts = polylines[idx]
            length = float(lengths[idx])
            closed = bool(loops[idx])
            score = float(scores[idx])
            contours_out.append(
                FeatureContourOut(
                    id=idx,
                    point_count=int(len(pts)),
                    length=length,
                    closed=closed,
                    mean_strength=score,
                )
            )

            if len(overlay) < 1500:
                stride = max(1, len(pts) // 80)
                sampled = pts[::stride]
                if len(sampled) >= 2:
                    for k in range(len(sampled) - 1):
                        overlay.append(
                            OverlayPrimitiveOut(
                                kind="segment",
                                tone="signal",
                                x1=float(sampled[k, 0]),
                                y1=float(sampled[k, 1]),
                                x2=float(sampled[k + 1, 0]),
                                y2=float(sampled[k + 1, 1]),
                            )
                        )
                    if closed or stride > 1 and len(pts) > 2:
                        last_src = sampled[-1]
                        last_dst = pts[0] if closed else pts[-1]
                        if float(np.hypot(last_dst[0] - last_src[0], last_dst[1] - last_src[1])) > 1e-3:
                            overlay.append(
                                OverlayPrimitiveOut(
                                    kind="segment",
                                    tone="signal",
                                    x1=float(last_src[0]),
                                    y1=float(last_src[1]),
                                    x2=float(last_dst[0]),
                                    y2=float(last_dst[1]),
                                )
                            )

            if req.segment_primitives:
                with refusals():
                    found = vm.segment_polyline(pts, is_closed=closed, config=seg_cfg)
                unexplained_count += len(found.unexplained)
                for stretch in found.unexplained:
                    first, last = stretch.range
                    if last < first:
                        last += len(pts)
                    for k in range(first, last):
                        a, b = pts[k % len(pts)], pts[(k + 1) % len(pts)]
                        overlay.append(
                            OverlayPrimitiveOut(
                                kind="segment",
                                tone="defect",
                                x1=float(a[0]),
                                y1=float(a[1]),
                                x2=float(b[0]),
                                y2=float(b[1]),
                            )
                        )
                for prim in found.primitives:
                    p0, p1 = prim.range
                    n_pts = (
                        int(p1 - p0 + 1)
                        if p1 >= p0
                        else int((len(pts) - p0) + p1 + 1)
                    )
                    if prim.kind == "line":
                        line_count += 1
                        plen = float(math.hypot(prim.end[0] - prim.start[0], prim.end[1] - prim.start[1]))
                        primitives_out.append(
                            FeaturePrimitiveOut(
                                kind="line",
                                rms=float(prim.rms),
                                max_dev=float(prim.max_dev),
                                n_points=n_pts,
                                length=plen,
                            )
                        )
                        overlay.append(
                            OverlayPrimitiveOut(
                                kind="segment",
                                tone="normal",
                                x1=float(prim.start[0]),
                                y1=float(prim.start[1]),
                                x2=float(prim.end[0]),
                                y2=float(prim.end[1]),
                            )
                        )
                    elif prim.kind == "arc" and prim.circle is not None:
                        arc_count += 1
                        sweep = float(prim.sweep_angle or 0.0)
                        s_ang = float(prim.start_angle or 0.0)
                        r = float(prim.circle.r)
                        primitives_out.append(
                            FeaturePrimitiveOut(
                                kind="arc",
                                rms=float(prim.rms),
                                max_dev=float(prim.max_dev),
                                n_points=n_pts,
                                length=abs(sweep) * r,
                                radius=r,
                            )
                        )
                        if abs(sweep) >= 2.0 * math.pi - 1e-3:
                            overlay.append(
                                OverlayPrimitiveOut(
                                    kind="circle",
                                    tone="warn",
                                    cx=float(prim.circle.cx),
                                    cy=float(prim.circle.cy),
                                    r=r,
                                )
                            )
                        else:
                            a0, a1 = (s_ang, s_ang + sweep) if sweep >= 0.0 else (s_ang + sweep, s_ang)
                            overlay.append(
                                OverlayPrimitiveOut(
                                    kind="arc",
                                    tone="warn",
                                    cx=float(prim.circle.cx),
                                    cy=float(prim.circle.cy),
                                    r=r,
                                    startAngle=a0,
                                    endAngle=a1,
                                )
                            )
    else:
        step = max(1, len(edgels) // 1500)
        for e in edgels[::step]:
            overlay.append(OverlayPrimitiveOut(kind="point", tone="signal", x=float(e.x), y=float(e.y)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return EdgesResponse(
        elapsed_ms=elapsed_ms,
        edgel_count=len(edgels),
        contour_count=len(contours_out),
        node_count=node_count,
        junction_count=junction_count,
        line_count=line_count,
        arc_count=arc_count,
        unexplained_count=unexplained_count,
        contours=contours_out[:200],
        primitives=primitives_out[:200],
        overlay=overlay,
    )


@router.post("/lsd", response_model=LsdResponse)
async def features_lsd(req: LsdRequest) -> LsdResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    gray = store.load_array(req.image_id)
    with refusals():
        cfg = vm.LsdConfig(
            downscale_levels=req.downscale_levels,
            pre_smooth=req.pre_smooth,
            ang_th=req.ang_th,
            density_th=req.density_th,
            min_length=req.min_length,
        )
    t0 = time.perf_counter()
    with refusals():
        segs = vm.detect_line_segments(gray, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    segs_sorted = sorted(segs, key=lambda s: s.length, reverse=True)
    out: list[LineSegmentOut] = []
    overlay: list[OverlayPrimitiveOut] = []
    for idx, s in enumerate(segs_sorted):
        ang = math.degrees(math.atan2(s.y2 - s.y1, s.x2 - s.x1))
        out.append(
            LineSegmentOut(
                x1=float(s.x1),
                y1=float(s.y1),
                x2=float(s.x2),
                y2=float(s.y2),
                width=float(s.width),
                length=float(s.length),
                angle_deg=float(ang),
                nfa=float(s.nfa),
            )
        )
        overlay.append(
            OverlayPrimitiveOut(
                kind="segment",
                tone="signal",
                id=f"lsd-{idx}",
                x1=float(s.x1),
                y1=float(s.y1),
                x2=float(s.x2),
                y2=float(s.y2),
            )
        )

    return LsdResponse(
        elapsed_ms=elapsed_ms,
        segment_count=len(out),
        segments=out[:300],
        overlay=overlay,
    )


@router.post("/segment", response_model=SegmentResponse)
async def features_segment(req: SegmentRequest) -> SegmentResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    gray = store.load_array(req.image_id)
    t0 = time.perf_counter()
    threshold_used: int | None = None

    with refusals():
        if req.mode == "region_grow":
            graph = vm.build_contour_graph(gray, connectivity=req.connectivity)
            labels, n_labels = vm.grow_regions(graph, max_gap=req.max_gap, min_area=req.min_area)
        else:
            if req.mode == "otsu":
                threshold_used = int(vm.otsu_threshold(gray))
                mask = vm.threshold_binary(gray, threshold_used)
            elif req.mode == "fixed":
                threshold_used = req.threshold
                mask = vm.threshold_binary(gray, req.threshold)
            else:
                mask = vm.adaptive_threshold(gray, radius=req.radius, offset=req.offset)

            if req.invert:
                mask = np.where(mask > 0, np.uint8(0), np.uint8(255))

            if req.morph_op == "open":
                mask = vm.open_binary(mask, shape="square", radius=req.morph_radius)
            elif req.morph_op == "close":
                mask = vm.close_binary(mask, shape="square", radius=req.morph_radius)
            elif req.morph_op == "erode":
                mask = vm.erode_binary(mask, shape="square", radius=req.morph_radius)
            elif req.morph_op == "dilate":
                mask = vm.dilate_binary(mask, shape="square", radius=req.morph_radius)

            labels, n_labels = vm.label_components(mask, connectivity=req.connectivity)

        blobs = vm.blob_features(labels, n_labels, min_area=req.min_area)
    blobs_sorted = sorted(blobs, key=lambda b: b.pixel_count, reverse=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result_id = _put_mask(labels)
    blobs_out: list[BlobOut] = []
    overlay: list[OverlayPrimitiveOut] = []
    for b in blobs_sorted[:150]:
        blobs_out.append(
            BlobOut(
                label=int(b.label),
                pixel_count=int(b.pixel_count),
                cx=float(b.cx),
                cy=float(b.cy),
                bbox=(float(b.bbox_x), float(b.bbox_y), float(b.bbox_w), float(b.bbox_h)),
                orientation_deg=float(math.degrees(b.orientation)),
                semi_major=float(b.semi_major),
                semi_minor=float(b.semi_minor),
                elongation=float(b.elongation),
                perimeter=float(b.perimeter),
                circularity=float(b.circularity),
                solidity=float(b.solidity),
                rectangularity=float(b.rectangularity),
            )
        )
        overlay.append(
            OverlayPrimitiveOut(
                kind="point",
                tone="signal",
                id=f"blob-{b.label}",
                x=float(b.cx),
                y=float(b.cy),
                label=f"#{b.label}",
                cross=True,
            )
        )
        corners = b.min_area_rect.corners
        for idx in range(len(corners)):
            p0 = corners[idx]
            p1 = corners[(idx + 1) % len(corners)]
            overlay.append(
                OverlayPrimitiveOut(
                    kind="segment",
                    tone="normal",
                    id=f"blob-{b.label}",
                    x1=float(p0[0]),
                    y1=float(p0[1]),
                    x2=float(p1[0]),
                    y2=float(p1[1]),
                )
            )
        hull = b.convex_hull
        if len(hull) >= 3:
            for idx in range(len(hull)):
                p0 = hull[idx]
                p1 = hull[(idx + 1) % len(hull)]
                overlay.append(
                    OverlayPrimitiveOut(
                        kind="segment",
                        tone="warn",
                        id=f"blob-{b.label}",
                        x1=float(p0[0]),
                        y1=float(p0[1]),
                        x2=float(p1[0]),
                        y2=float(p1[1]),
                        dashed=True,
                    )
                )

    return SegmentResponse(
        elapsed_ms=elapsed_ms,
        threshold_used=threshold_used,
        blob_count=len(blobs_sorted),
        result_id=result_id,
        mask_url=f"/api/features/mask/{result_id}/image",
        blobs=blobs_out,
        overlay=overlay,
    )


@router.get("/mask/{result_id}/image")
async def get_mask_image(result_id: str, request: Request) -> Response:
    payload = _mask_cache.get(result_id)
    if payload is None:
        raise HTTPException(404, f"no such mask result: {result_id}")
    tag = _etag(payload)
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304)
    return Response(content=payload, media_type="image/png", headers={"ETag": tag})


@router.post("/laser", response_model=LaserResponse)
async def features_laser(req: LaserRequest) -> LaserResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    gray = store.load_array(req.image_id)
    with refusals():
        cfg = vm.LaserExtractConfig(
            axis=req.axis,
            sigma=req.sigma,
            min_score=req.min_score,
            min_width=req.min_width,
            max_width=req.max_width,
        )
    t0 = time.perf_counter()
    with refusals():
        line = vm.extract_laser_line(gray, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    raw_samples = line.samples
    total_scans = max(len(raw_samples), 1)
    valid_samples = [s for s in raw_samples if s.valid]
    coverage = len(valid_samples) / total_scans

    samples_out: list[LaserSampleOut] = []
    for s in valid_samples:
        x = float(s.scan_i) if req.axis == "cols" else float(s.center)
        y = float(s.center) if req.axis == "cols" else float(s.scan_i)
        samples_out.append(LaserSampleOut(x=x, y=y, width=float(s.width), score=float(s.score)))

    mean_width = (
        float(sum(s.width for s in samples_out) / len(samples_out)) if samples_out else None
    )
    mean_score = (
        float(sum(s.score for s in samples_out) / len(samples_out)) if samples_out else None
    )

    overlay: list[OverlayPrimitiveOut] = []
    for prev, curr in zip(samples_out, samples_out[1:]):
        if math.hypot(curr.x - prev.x, curr.y - prev.y) <= 4.0:
            overlay.append(
                OverlayPrimitiveOut(
                    kind="segment",
                    tone="signal",
                    x1=prev.x,
                    y1=prev.y,
                    x2=curr.x,
                    y2=curr.y,
                )
            )
    if not overlay and samples_out:
        step = max(1, len(samples_out) // 400)
        for s in samples_out[::step]:
            overlay.append(OverlayPrimitiveOut(kind="point", tone="signal", x=s.x, y=s.y))

    return LaserResponse(
        elapsed_ms=elapsed_ms,
        sample_count=len(samples_out),
        coverage=float(coverage),
        mean_width=mean_width,
        mean_score=mean_score,
        samples=samples_out[:500],
        overlay=overlay,
    )


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


@router.post("/ribbon", response_model=RibbonResponse)
async def features_ribbon(req: RibbonRequest) -> RibbonResponse:
    if req.image_id not in store.images:
        raise HTTPException(404, f"no such image: {req.image_id}")
    if req.min_width >= req.max_width:
        raise HTTPException(422, "min_width must be smaller than max_width")
    gray = store.load_array(req.image_id)

    with refusals():
        track_cal = vm.RibbonCaliper(
            max_offset=req.max_offset,
            half_width=req.half_width,
            threshold=req.threshold,
        )
        measure_cal = vm.RibbonCaliper(
            max_offset=min(req.max_offset, 10.0),
            half_width=req.half_width,
            threshold=req.threshold,
        )
        cfg = vm.RibbonConfig(
            polarity=req.polarity,
            min_width=req.min_width,
            max_width=req.max_width,
            spacing=req.spacing,
            track=track_cal,
            measure=measure_cal,
            tuning=vm.RibbonTuning(passes=req.passes),
            pairing=vm.RibbonCoupling() if req.coupled else None,
        )
    prior_arr = np.asarray(req.prior, dtype=np.float32)

    t0 = time.perf_counter()
    with refusals():
        tracked = vm.RibbonTracker(cfg).track(gray, prior_arr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    centerline = tracked.centerline
    first = tracked.first
    second = tracked.second
    n_stations = int(centerline.shape[0])

    stations: list[RibbonStationOut] = []
    overlay: list[OverlayPrimitiveOut] = []

    for a, b in zip(req.prior, req.prior[1:]):
        overlay.append(
            OverlayPrimitiveOut(
                kind="segment",
                tone="muted",
                dashed=True,
                x1=float(a[0]),
                y1=float(a[1]),
                x2=float(b[0]),
                y2=float(b[1]),
            )
        )

    for i in range(n_stations):
        px, py = float(centerline[i, 0]), float(centerline[i, 1])
        rej = tracked.reject[i]
        stations.append(
            RibbonStationOut(
                x=px,
                y=py,
                width=_finite_or_none(float(tracked.width[i])),
                offset=_finite_or_none(float(tracked.offset[i])),
                confidence=_finite_or_none(float(tracked.confidence[i])),
                reject=rej,
            )
        )
        if rej is not None:
            overlay.append(OverlayPrimitiveOut(kind="point", tone="defect", x=px, y=py))

    for i in range(max(0, n_stations - 1)):
        overlay.append(
            OverlayPrimitiveOut(
                kind="segment",
                tone="normal",
                x1=float(centerline[i, 0]),
                y1=float(centerline[i, 1]),
                x2=float(centerline[i + 1, 0]),
                y2=float(centerline[i + 1, 1]),
            )
        )
        if math.isfinite(float(first[i, 0])) and math.isfinite(float(first[i + 1, 0])):
            overlay.append(
                OverlayPrimitiveOut(
                    kind="segment",
                    tone="signal",
                    x1=float(first[i, 0]),
                    y1=float(first[i, 1]),
                    x2=float(first[i + 1, 0]),
                    y2=float(first[i + 1, 1]),
                )
            )
        if math.isfinite(float(second[i, 0])) and math.isfinite(float(second[i + 1, 0])):
            overlay.append(
                OverlayPrimitiveOut(
                    kind="segment",
                    tone="warn",
                    x1=float(second[i, 0]),
                    y1=float(second[i, 1]),
                    x2=float(second[i + 1, 0]),
                    y2=float(second[i + 1, 1]),
                )
            )

    return RibbonResponse(
        elapsed_ms=elapsed_ms,
        stop=tracked.stop,
        station_count=n_stations,
        n_used=int(tracked.n_used),
        support=float(tracked.support),
        # The first pass's window is the prior's.
        path_evidence=tracked.passes[0].path_evidence if tracked.passes else None,
        longest_gap=float(tracked.longest_gap),
        width_mean=float(tracked.width_mean) if tracked.width_mean is not None else None,
        width_std=float(tracked.width_std) if tracked.width_std is not None else None,
        width_min=float(tracked.width_min) if tracked.width_min is not None else None,
        width_max=float(tracked.width_max) if tracked.width_max is not None else None,
        center_rms=float(tracked.center_rms) if tracked.center_rms is not None else None,
        center_max_dev=float(tracked.center_max_dev)
        if tracked.center_max_dev is not None
        else None,
        stations=stations[:500],
        overlay=overlay,
    )
