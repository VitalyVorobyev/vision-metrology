"""POST /api/samples — deterministic synthetic metrology sample suite.

Mirrors `lab/frontend/src-tauri/src/commands/samples.rs` so both transports
offer the exact same built-in sample frames idempotently by filename.
"""

from __future__ import annotations

import io
import math

import numpy as np
from fastapi import APIRouter
from PIL import Image as PILImage

from vm_lab.schemas import ImageOut
from vm_lab.store import ImageRecord, store

router = APIRouter(prefix="/api/samples", tags=["samples"])

_MASK64 = (1 << 64) - 1


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(arr, mode="L").save(buf, "PNG")
    return buf.getvalue()


def _aa_step(signed_inside: np.ndarray) -> np.ndarray:
    return np.clip(signed_inside + 0.5, 0.0, 1.0)


def _render_flange(
    cx: float, cy: float, angle_rad: float, grad_bias: float, scale: float = 1.0
) -> bytes:
    w = h = 256
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xs - cx, ys - cy
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    inv_s = 1.0 / scale
    lx = (px * ca + py * sa) * inv_s
    ly = (-px * sa + py * ca) * inv_s
    r = np.hypot(lx, ly)

    sd = np.minimum(72.0 - r, r - 26.0)
    for hx, hy in ((50.0, 0.0), (-50.0, 0.0), (0.0, 50.0), (0.0, -50.0)):
        sd = np.minimum(sd, np.hypot(lx - hx, ly - hy) - 10.0)
    notch_dx = 9.0 - np.abs(lx)
    notch_dy = np.minimum(-54.0 - ly, ly + 76.0)
    sd = np.minimum(sd, -np.minimum(notch_dx, notch_dy))

    fg = _aa_step(sd * scale)
    bg = 30.0 + grad_bias * ((xs / w) * 28.0 + (ys / h) * 16.0)
    val = bg * (1.0 - fg) + (212.0 + grad_bias * 12.0 * (xs / w - 0.5)) * fg
    return _png_bytes(np.clip(np.round(val), 0, 255).astype(np.uint8))


def _hash01(ix: int, iy: int) -> float:
    h = (ix * 374761393 + iy * 668265263) & _MASK64
    h = ((h ^ (h >> 13)) * 1274126177) & _MASK64
    h ^= h >> 16
    return (h & 0xFFFF) / 65535.0


def _value_noise(x: float, y: float, cell: float) -> float:
    gx, gy = x / cell, y / cell
    x0, y0 = math.floor(gx), math.floor(gy)
    fx, fy = gx - x0, gy - y0
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash01(x0, y0) * (1.0 - sx) + _hash01(x0 + 1, y0) * sx
    b = _hash01(x0, y0 + 1) * (1.0 - sx) + _hash01(x0 + 1, y0 + 1) * sx
    return a * (1.0 - sy) + b * sy


def _render_texture(dx: float, dy: float) -> bytes:
    w = h = 160
    out = np.empty((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            v = (
                128.0
                + 90.0 * (_value_noise(x - dx, y - dy, 9.0) - 0.5)
                + 40.0 * (_value_noise(x - dx, y - dy, 2.5) - 0.5)
            )
            out[y, x] = int(round(min(255.0, max(0.0, v))))
    return _png_bytes(out)


def _render_laser_stripe() -> bytes:
    w, h = 256, 192
    sigma = 2.2
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    bump = np.where(
        (xs >= 100.0) & (xs < 156.0),
        -14.0 * np.minimum(np.clip((xs - 100.0) / 4.0, 0.0, 1.0), np.clip((156.0 - xs) / 4.0, 0.0, 1.0)),
        0.0,
    )
    yc = 96.0 + 18.0 * np.sin(xs / 38.0) + 6.0 * np.cos(xs / 19.0) + bump
    dy = ys - yc
    stripe = 212.0 * np.exp(-dy * dy * inv2s2)
    bg = 18.0 + 4.0 * np.sin(xs * 0.12) * np.cos(ys * 0.12)
    return _png_bytes(np.clip(np.round(bg + stripe), 0, 255).astype(np.uint8))


def _render_shapes() -> bytes:
    w = h = 256
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ca, sa = math.cos(0.45), math.sin(0.45)

    rect_sd = np.minimum(np.minimum(xs - 30.0, 108.0 - xs), np.minimum(ys - 36.0, 96.0 - ys))
    ex = (xs - 184.0) * ca + (ys - 74.0) * sa
    ey = -(xs - 184.0) * sa + (ys - 74.0) * ca
    ell_sd = (1.0 - np.hypot(ex / 38.0, ey / 20.0)) * 24.0
    cr = np.hypot(xs - 78.0, ys - 182.0)
    ring_sd = np.minimum(36.0 - cr, cr - 14.0)

    bx = (xs - 184.0) * 0.94 + (ys - 184.0) * 0.34
    by = -(xs - 184.0) * 0.34 + (ys - 184.0) * 0.94
    bars_sd = np.full_like(xs, -10.0)
    for cy_off in (-24.0, 0.0, 24.0):
        sd = np.minimum(36.0 - np.abs(bx), 5.0 - np.abs(by - cy_off))
        bars_sd = np.maximum(bars_sd, sd)

    fg = _aa_step(np.maximum(np.maximum(rect_sd, ell_sd), np.maximum(ring_sd, bars_sd)))
    val = 28.0 * (1.0 - fg) + 216.0 * fg
    return _png_bytes(np.clip(np.round(val), 0, 255).astype(np.uint8))


def _render_bead_ribbon() -> bytes:
    w, h = 256, 192
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    yc = 96.0 + 20.0 * np.sin(xs / 42.0)
    hw = 9.0
    fg = _aa_step(hw - np.abs(ys - yc))
    bg = 26.0 + 10.0 * (xs / float(w))
    val = bg * (1.0 - fg) + 214.0 * fg
    return _png_bytes(np.clip(np.round(val), 0, 255).astype(np.uint8))


def _to_out(rec: ImageRecord) -> ImageOut:
    return ImageOut(
        id=rec.id,
        filename=rec.filename,
        width=rec.width,
        height=rec.height,
        sha256=rec.sha256,
    )


@router.post("", response_model=list[ImageOut])
async def load_samples() -> list[ImageOut]:
    specs = (
        ("sample_flange_ref.png", lambda: _render_flange(128.0, 128.0, 0.0, 0.0)),
        ("sample_flange_scene.png", lambda: _render_flange(140.5, 118.25, math.radians(23.0), 1.0)),
        (
            "sample_flange_scaled.png",
            lambda: _render_flange(132.0, 124.0, math.radians(15.0), 0.5, scale=1.25),
        ),
        ("sample_motion_a.png", lambda: _render_texture(0.0, 0.0)),
        ("sample_motion_b.png", lambda: _render_texture(4.5, -2.75)),
        ("sample_laser_stripe.png", _render_laser_stripe),
        ("sample_bead_ribbon.png", _render_bead_ribbon),
        ("sample_shapes.png", _render_shapes),
    )
    by_name = {rec.filename: rec for rec in store.images.values()}
    out: list[ImageOut] = []
    for filename, render in specs:
        rec = by_name.get(filename)
        if rec is None:
            rec = store.add_image(filename, render())
        out.append(_to_out(rec))
    return out
