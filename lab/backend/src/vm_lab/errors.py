"""How the routes answer settings that cannot be used."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException

import vision_metrology as vm

#: The most pixels a crop may have, as in the desktop app's `crop_spec`.
_MAX_CROP_PIXELS = 1 << 26


@contextmanager
def refusals(what: str = "") -> Iterator[None]:
    """Answer 422 with the library's reason, where its error would be a 500.

    The library raises `ValueError` for a setting or an image it cannot use, and the bindings
    `OverflowError` for a number that does not fit its type, such as a negative count.
    """
    try:
        yield
    except (ValueError, OverflowError) as exc:
        raise HTTPException(422, f"{what}: {exc}" if what else str(exc)) from exc


def crop_spec(rect: tuple[float, float, float, float], px_per_unit: float, normalize_scale: bool) -> vm.CropSpec:
    """The crop a request describes, or 422 for one too large to render."""
    with refusals():
        spec = vm.CropSpec(rect, px_per_unit, normalize_scale)
        width, height = spec.output_size
    if width * height > _MAX_CROP_PIXELS:
        raise HTTPException(422, f"a crop has at most {_MAX_CROP_PIXELS} pixels, got {width} x {height}")
    return spec
