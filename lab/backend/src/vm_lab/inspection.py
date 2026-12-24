"""One frame inspected with a recipe: find the parts, measure the objects of each, compute the
dimensions, and compare them with their limits. Every number and every verdict of a dimension
comes from the library; what is decided here is what a part's verdict is made of. The desktop's
copy is `lab/frontend/src-tauri/src/commands/inspect.rs`.
"""

from __future__ import annotations

import math

import numpy as np
from fastapi import HTTPException

import vision_metrology as vm

from vm_lab.errors import refusals
from vm_lab.recipe_schemas import (
    DimensionIn,
    DimensionResultOut,
    FrameWarning,
    ImageCheckOut,
    ImageLimitsIn,
    InspectedFrameOut,
    InspectedPartOut,
    OperandFitOut,
    Recipe,
)
from vm_lab.routers.find import _to_match_out, run_find
from vm_lab.routers.measure import (
    Metric,
    fit_config,
    fit_on_plane,
    measured_overlay,
    metrology_model,
    resolve_metric,
)
from vm_lab.schemas import FindRequest, MeasureObjectIn
from vm_lab.store import store

#: Dimensions in degrees; all others are lengths in the unit of the recipe.
_ANGLES = ("line_line_angle",)

Feature = vm.Circle | vm.Line


class NotMeasured(Exception):
    """Why a dimension has no value."""


def image_check(img: np.ndarray) -> ImageCheckOut:
    check = vm.check_image(img, (0.0, 255.0))
    return ImageCheckOut(
        clipped_dark=check.clipped_dark,
        clipped_bright=check.clipped_bright,
        mean=check.mean,
        percentile_1=check.percentile_1,
        median=check.median,
        percentile_99=check.percentile_99,
        sharpness=check.sharpness,
    )


def _image_warnings(check: ImageCheckOut, limits: ImageLimitsIn) -> list[FrameWarning]:
    out: list[FrameWarning] = []
    if limits.max_clipped is not None:
        if check.clipped_dark > limits.max_clipped:
            out.append("clipped_dark")
        if check.clipped_bright > limits.max_clipped:
            out.append("clipped_bright")
    if limits.min_level is not None and check.percentile_99 < limits.min_level:
        out.append("too_dark")
    # An image of one value has no sharpness, and nothing in it is sharp.
    if limits.min_sharpness is not None and (check.sharpness or 0.0) < limits.min_sharpness:
        out.append("blurred")
    return out


def _feature(obj: MeasureObjectIn, trace: vm.ObjectTrace, metric: Metric | None, min_used: float) -> Feature:
    """The fit a dimension is computed from, in the unit of the recipe."""
    raw = trace.result
    if isinstance(raw, vm.MetrologyError):
        raise NotMeasured(f"{obj.label}: {raw.message}")
    fit: Feature | None = raw.circle if raw.kind == "circle" else raw.line
    if metric is not None:
        fit = fit_on_plane(metric, raw, fit_config(obj))
        if fit is None:
            raise NotMeasured(f"{obj.label}: its edges do not reach the measuring plane")
    # The quotient, as on the desktop: 11 of 20 is 0.55, where a product may round above 11.
    if fit.n_used / obj.n_calipers < min_used:
        raise NotMeasured(f"{obj.label}: the fit used {fit.n_used} of {obj.n_calipers} calipers")
    if fit.status != "converged":
        raise NotMeasured(f"{obj.label}: the fit did not converge")
    return fit


def _measured(d: DimensionIn, a: Feature, b: Feature | None) -> vm.Measured:
    if d.kind == "diameter":
        return vm.diameter(a)
    if d.kind == "concentricity":
        return vm.concentricity(a, b).zone_diameter
    if d.kind in ("parallelism", "perpendicularity"):
        return getattr(vm, d.kind)(a, b, d.length).zone
    if d.kind == "gap":
        gap = vm.gap(a, b, d.reference, math.radians(d.max_angle_deg))
        if gap.width is None:
            raise NotMeasured(gap.reject.replace("_", " "))
        return getattr(gap.width, d.width)
    measured = getattr(vm, d.kind)(a, b)
    if d.kind in _ANGLES:
        sigma = None if measured.sigma is None else math.degrees(measured.sigma)
        return vm.Measured(math.degrees(measured.value), sigma)
    return measured


def _verdict(d: DimensionIn, measured: vm.Measured) -> str:
    """`Tolerance.check` with the allowance added to the standard deviation, in quadrature."""
    sigma = None if measured.sigma is None else math.hypot(measured.sigma, d.allowance)
    return vm.Tolerance(d.lower, d.upper).check(vm.Measured(measured.value, sigma), d.k)


def _dimension(recipe: Recipe, d: DimensionIn, features: dict[str, Feature | NotMeasured] | NotMeasured) -> DimensionResultOut:
    out = DimensionResultOut(
        name=d.name,
        kind=d.kind,
        unit="deg" if d.kind in _ANGLES else recipe.unit,
        nominal=d.nominal,
        lower=d.lower,
        upper=d.upper,
        k=d.k,
        allowance=d.allowance,
        fits=[],
        verdict="not_measured",
    )
    try:
        if isinstance(features, NotMeasured):
            raise features
        labels = [label for label in (d.a, d.b) if label is not None]
        operands = [features[label] for label in labels]
        for operand in operands:
            if isinstance(operand, NotMeasured):
                raise operand
        measured = _measured(d, operands[0], operands[1] if len(operands) > 1 else None)
        out.verdict = _verdict(d, measured)
        out.value, out.sigma = measured.value, measured.sigma
        calipers = {obj.label: obj.n_calipers for obj in recipe.objects}
        out.fits = [
            OperandFitOut(object=label, n_used=fit.n_used, n_calipers=calipers[label], rms=fit.rms)
            for label, fit in zip(labels, operands, strict=True)
        ]
    except (NotMeasured, ValueError) as exc:
        out.reason = str(exc)
    return out


def _part_verdict(dimensions: list[DimensionResultOut]) -> str:
    """The worst of its dimensions; one that was not measured leaves the part uncertain."""
    verdicts = {d.verdict for d in dimensions}
    if "fail" in verdicts:
        return "fail"
    return "pass" if verdicts == {"pass"} else "uncertain"


def _part(recipe: Recipe, index: int, img: np.ndarray, match: vm.ShapeMatch, metric: Metric | None, overlay: bool) -> InspectedPartOut:
    model = store.get_model(recipe.model.id)
    with refusals():
        traces = metrology_model(recipe.objects).explain(
            img, x=match.x, y=match.y, angle=match.angle, scale=match.scale, origin=model.origin
        )
    features: dict[str, Feature | NotMeasured] = {}
    for obj, trace in zip(recipe.objects, traces, strict=True):
        try:
            features[obj.label] = _feature(obj, trace, metric, recipe.min_used)
        except NotMeasured as exc:
            features[obj.label] = exc
    dimensions = [_dimension(recipe, d, features) for d in recipe.dimensions]
    drawn = []
    if overlay:
        for i, (obj, trace) in enumerate(zip(recipe.objects, traces, strict=True)):
            for primitive in measured_overlay(obj, trace, i):
                drawn.append(primitive.model_copy(update={"id": f"part-{index}-object-{i}"}))
    return InspectedPartOut(
        index=index,
        verdict=_part_verdict(dimensions),
        pose=_to_match_out(match),
        dimensions=dimensions,
        overlay=drawn,
    )


def _no_part(recipe: Recipe, index: int, verdict: str, why: str) -> InspectedPartOut:
    return InspectedPartOut(
        index=index, verdict=verdict, dimensions=[_dimension(recipe, d, NotMeasured(why)) for d in recipe.dimensions]
    )


def inspect_frame(recipe: Recipe, image_id: str, overlay: bool) -> InspectedFrameOut:
    """Never raises for a fault of this frame: a run goes on with the next one."""
    record = store.images.get(image_id)
    filename = record.filename if record is not None else image_id
    wanted = recipe.parts_per_frame
    try:
        if record is None:
            raise ValueError(f"no such image: {image_id}")
        img = store.load_array(image_id)
        check = image_check(img)
        cal = recipe.calibration
        metric = None if cal is None else resolve_metric(cal.id, cal.camera_index, cal.plane)
        # One more than wanted, to see that there are more.
        search = FindRequest(
            image_id=image_id, model_id=recipe.model.id, max_matches=wanted + 1, **recipe.search.model_dump()
        )
        found = sorted(run_find(search), key=lambda m: -m.score)
        kept = sorted(found[:wanted], key=lambda m: (m.x, m.y))
        parts = [_part(recipe, i, img, match, metric, overlay) for i, match in enumerate(kept)]
    except (HTTPException, OSError, ValueError) as exc:
        why = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
        return InspectedFrameOut(
            image_id=image_id,
            filename=filename,
            error=why,
            warnings=[],
            parts=[_no_part(recipe, i, "error", why) for i in range(wanted)],
        )
    warnings = _image_warnings(check, recipe.image_limits)
    if len(found) > wanted:
        warnings.append("more_parts")
        # One part was not measured, and which one is only a matter of the scores.
        for part in parts:
            if part.verdict != "fail":
                part.verdict = "uncertain"
                part.reason = "the frame holds more parts than the recipe expects"
    parts += [_no_part(recipe, i, "not_found", "the part was not found") for i in range(len(parts), wanted)]
    return InspectedFrameOut(image_id=image_id, filename=filename, warnings=warnings, check=check, parts=parts)
