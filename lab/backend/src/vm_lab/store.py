"""In-memory registries backed by files on disk under `data/` (no database, no jobs).

Uploaded images and taught models are durable — a PNG/model file plus a JSON sidecar of
metadata, so a server restart rebuilds the registries from disk (`rehydrate`). Tier caches
(thumb/preview) are pure derived data, kept in `data/thumbnails/` and safe to delete.

Content-addressed: an image's id is assigned in upload order, but its `sha256` (of the
grayscale-converted pixel bytes) is what the tier ETag keys on — see `media.py`.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

import vision_metrology as vm

from vm_lab.config import settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageRecord:
    id: str
    filename: str
    width: int
    height: int
    sha256: str

    @property
    def path(self) -> Path:
        return settings.images_dir / f"{self.id}.png"

    @property
    def sidecar(self) -> Path:
        return settings.images_dir / f"{self.id}.json"


def detect_calibration_format(doc: dict) -> str:
    """Detect which of the two supported calibration JSON shapes `doc` is,
    by field presence — there is no shared envelope between them.

    `RigExtrinsicsExport` (calibration-rs) always carries a `kind` field;
    `table_calibration`'s `calibration.json` has no such tag, but always
    carries top-level `intrinsic`/`extrinsic` maps.
    """
    if isinstance(doc, dict) and doc.get("kind") == "rig_extrinsics":
        return "rig_extrinsics"
    if isinstance(doc, dict) and "intrinsic" in doc and "extrinsic" in doc:
        return "table_calibration"
    raise ValueError(
        'unrecognized calibration format: expected a RigExtrinsicsExport document '
        '(kind="rig_extrinsics") or a table_calibration calibration.json '
        '(top-level "intrinsic"/"extrinsic")'
    )


@dataclass(frozen=True)
class CalibrationRecord:
    id: str
    filename: str
    format: str
    n_cameras: int

    @property
    def path(self) -> Path:
        return settings.calibrations_dir / f"{self.id}.json"

    @property
    def sidecar(self) -> Path:
        return settings.calibrations_dir / f"{self.id}.meta.json"


@dataclass(frozen=True)
class ModelRecord:
    id: str
    image_id: str
    roi: tuple[float, float, float, float]
    min_contrast: float
    max_levels: int | None
    origin: tuple[float, float]
    num_levels_built: int
    point_counts: list[int]
    reference_angle: float = 0.0

    @property
    def path(self) -> Path:
        return settings.models_dir / f"{self.id}.bin"

    @property
    def sidecar(self) -> Path:
        return settings.models_dir / f"{self.id}.json"


#: Pillow's modes without colour. Their one channel is the grey value.
_GREY_MODES = ("1", "L", "LA", "La", "F")


def _to_gray8(img: PILImage.Image) -> PILImage.Image:
    """`img` as 8-bit grayscale, a colour file with the library's BT.601 weights, as in the
    desktop app (`state.rs`, `to_grey`). A 16-bit grayscale file is scaled by its full range,
    rounding, as the desktop app does (`image`'s `to_luma8`); Pillow's own conversion
    clips it at 255. Pillow opens such a file in an "I;16" mode, or "I" for a PGM. A TIFF
    in mode "I" holds signed or 32-bit integers, which the desktop app refuses too."""
    if img.mode == "I" and img.format == "TIFF":
        raise ValueError("signed or 32-bit integer TIFF is not supported: save it as 8- or 16-bit grayscale")
    if img.mode == "I" or img.mode.startswith("I;16"):
        values = np.clip(np.asarray(img, dtype=np.int64), 0, 65535)
        return PILImage.fromarray(((values + 128) // 257).astype(np.uint8))
    if img.mode in _GREY_MODES:
        return img.convert("L")
    return PILImage.fromarray(vm.to_luma(np.asarray(img.convert("RGB"))))


Camera = tuple[vm.CameraModel, np.ndarray]


def _one_camera_documents(fmt: str, doc: dict) -> list[dict]:
    """`doc` split into one document per camera, in the importer's order."""
    if fmt == "rig_extrinsics":
        per_camera = [key for key in ("cameras", "cam_se3_rig", "sensors") if doc.get(key) is not None]
        return [{**doc, **{key: [doc[key][i]] for key in per_camera}} for i in range(len(doc["cameras"]))]
    names = sorted(doc["intrinsic"], key=lambda name: int(name.removeprefix("camera")))
    return [{**doc, **{part: {name: doc[part][name]} for part in ("intrinsic", "extrinsic")}} for name in names]


def _load_cameras(fmt: str, raw_bytes: bytes) -> list[Camera | str]:
    """Every camera of a rig, or why that camera cannot be used. The importers refuse a rig
    with one bad camera; the lab keeps it usable through the others, as the desktop app does
    (`state/calibration.rs`). `ValueError` when the fault is not in single cameras."""
    load = vm.load_rig_extrinsics if fmt == "rig_extrinsics" else vm.load_table_calibration
    try:
        return list(load(raw_bytes))
    except ValueError as exc:
        if not re.search(r"camera\d+: ", str(exc)):
            raise
    cameras: list[Camera | str] = []
    for index, one in enumerate(_one_camera_documents(fmt, json.loads(raw_bytes))):
        try:
            cameras += load(json.dumps(one).encode())
        except ValueError as exc:
            why = re.split(r"camera\d+: ", str(exc), maxsplit=1)[-1]
            cameras.append(f"calibration camera {index}: {why}")
    return cameras


def usable_camera(cameras: list[Camera | str], index: int) -> Camera:
    """Camera `index`, which must exist; `ValueError` with the reason if it cannot be used."""
    camera = cameras[index]
    if isinstance(camera, str):
        raise ValueError(camera)
    return camera


def _highest_id(directory: Path, prefix: str) -> int:
    """The highest `N` any file `<prefix>-N.*` is named for, whether or not it can be read."""
    matches = (re.match(rf"{prefix}-(\d+)\.", path.name) for path in directory.glob(f"{prefix}-*"))
    return max((int(m[1]) for m in matches if m), default=0)


def _claim(directory: Path, prefix: str, number: int, suffixes: tuple[str, ...]) -> tuple[str, int]:
    """Create the empty files of the first free id from `number` up, and return that id and
    the next number to try. An existing file is never opened for writing."""
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        paths = [directory / f"{prefix}-{number}{suffix}" for suffix in suffixes]
        if not any(path.exists() for path in paths):
            for path in paths:
                path.touch(exist_ok=False)
            return f"{prefix}-{number}", number + 1
        number += 1


def _sidecars(directory: Path, pattern: str) -> Iterator[tuple[Path, dict]]:
    """Each sidecar that can be read and parsed. One that cannot is logged and left alone:
    it must not stop the server from starting."""
    for path in sorted(directory.glob(pattern)):
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as exc:
            log.warning("ignoring %s: %s", path, exc)
            continue
        yield path, data


class Store:
    """Process-wide registries. One instance (`store`, below); FastAPI depends on it
    directly rather than through a DI container — this is a single-user local workbench,
    not a multi-tenant service."""

    def __init__(self) -> None:
        self.images: dict[str, ImageRecord] = {}
        self.models: dict[str, ModelRecord] = {}
        self.calibrations: dict[str, CalibrationRecord] = {}
        self._model_objs: dict[str, vm.ShapeModel] = {}
        # camera/pose pairs, keyed by calibration id: (CameraModel, pose[4,4]).
        self._calibration_objs: dict[str, list[Camera | str]] = {}
        self._next_image = 1
        self._next_model = 1
        self._next_calibration = 1

    # -- images ----------------------------------------------------------------

    def add_image(self, filename: str, raw_bytes: bytes) -> ImageRecord:
        img = PILImage.open(io.BytesIO(raw_bytes))
        img = _to_gray8(img)  # grayscale-convert on ingest, per the lab's scope
        sha256 = hashlib.sha256(img.tobytes()).hexdigest()
        image_id, self._next_image = _claim(settings.images_dir, "img", self._next_image, (".png", ".json"))
        rec = ImageRecord(
            id=image_id, filename=filename, width=img.width, height=img.height, sha256=sha256
        )
        img.save(rec.path, "PNG")
        rec.sidecar.write_text(json.dumps(asdict(rec)))
        self.images[image_id] = rec
        return rec

    def load_array(self, image_id: str) -> np.ndarray:
        rec = self.images[image_id]
        return np.asarray(PILImage.open(rec.path).convert("L"), dtype=np.uint8)

    def delete_image(self, image_id: str) -> None:
        rec = self.images.pop(image_id)
        rec.path.unlink(missing_ok=True)
        rec.sidecar.unlink(missing_ok=True)
        for tier in ("thumb", "preview"):
            (settings.thumbnails_dir / tier / f"{image_id}.webp").unlink(missing_ok=True)

    # -- models ------------------------------------------------------------------

    def add_model(
        self,
        image_id: str,
        roi: tuple[float, float, float, float],
        min_contrast: float,
        max_levels: int | None,
        model: vm.ShapeModel,
    ) -> ModelRecord:
        model_id, self._next_model = _claim(settings.models_dir, "model", self._next_model, (".bin", ".json"))
        rec = ModelRecord(
            id=model_id,
            image_id=image_id,
            roi=roi,
            min_contrast=min_contrast,
            max_levels=max_levels,
            origin=model.origin,
            num_levels_built=model.num_levels,
            point_counts=model.point_counts,
            reference_angle=model.reference_angle,
        )
        model.save(str(rec.path))
        rec.sidecar.write_text(json.dumps(asdict(rec)))
        self.models[model_id] = rec
        self._model_objs[model_id] = model
        return rec

    def delete_model(self, model_id: str) -> None:
        rec = self.models.pop(model_id)
        self._model_objs.pop(model_id, None)
        rec.path.unlink(missing_ok=True)
        rec.sidecar.unlink(missing_ok=True)

    def get_model(self, model_id: str) -> vm.ShapeModel:
        if model_id not in self._model_objs:
            rec = self.models[model_id]
            self._model_objs[model_id] = vm.ShapeModel.load(str(rec.path))
        return self._model_objs[model_id]

    # -- calibrations --------------------------------------------------------------

    def add_calibration(self, filename: str, raw_bytes: bytes) -> CalibrationRecord:
        doc = json.loads(raw_bytes)
        fmt = detect_calibration_format(doc)
        cameras = _load_cameras(fmt, raw_bytes)  # raises ValueError on a malformed document
        # A rig with some bad cameras is kept: each is refused when a request names it.
        if cameras and all(isinstance(camera, str) for camera in cameras):
            raise ValueError(cameras[0])

        calibration_id, self._next_calibration = _claim(
            settings.calibrations_dir, "cal", self._next_calibration, (".json", ".meta.json")
        )
        rec = CalibrationRecord(
            id=calibration_id, filename=filename, format=fmt, n_cameras=len(cameras)
        )
        rec.path.write_bytes(raw_bytes)
        rec.sidecar.write_text(json.dumps(asdict(rec)))
        self.calibrations[calibration_id] = rec
        self._calibration_objs[calibration_id] = cameras
        return rec

    def get_calibration(self, calibration_id: str) -> list[Camera | str]:
        if calibration_id not in self._calibration_objs:
            rec = self.calibrations[calibration_id]
            try:
                raw_bytes = rec.path.read_bytes()
            except OSError as exc:
                raise ValueError(f"calibration {calibration_id} cannot be read: {exc.strerror}") from None
            self._calibration_objs[calibration_id] = _load_cameras(rec.format, raw_bytes)
        return self._calibration_objs[calibration_id]

    def delete_calibration(self, calibration_id: str) -> None:
        rec = self.calibrations.pop(calibration_id)
        self._calibration_objs.pop(calibration_id, None)
        rec.path.unlink(missing_ok=True)
        rec.sidecar.unlink(missing_ok=True)

    # -- startup rehydration -------------------------------------------------------

    def rehydrate(self) -> None:
        settings.ensure()
        # From every file there is, so that no id is given out twice.
        self._next_image = _highest_id(settings.images_dir, "img") + 1
        self._next_model = _highest_id(settings.models_dir, "model") + 1
        self._next_calibration = _highest_id(settings.calibrations_dir, "cal") + 1
        for path, data in _sidecars(settings.images_dir, "img-*.json"):
            try:
                rec = ImageRecord(**data)
            except TypeError as exc:
                log.warning("ignoring %s: %s", path, exc)
                continue
            if rec.path.is_file():
                self.images[rec.id] = rec
        for path, data in _sidecars(settings.models_dir, "model-*.json"):
            try:
                data["roi"] = tuple(data["roi"])
                data["origin"] = tuple(data["origin"])
                if "num_levels" in data:  # as version 0.4 wrote it
                    data["max_levels"] = data.pop("num_levels")
                rec = ModelRecord(**data)
            except (KeyError, TypeError) as exc:
                log.warning("ignoring %s: %s", path, exc)
                continue
            if rec.path.is_file():
                self.models[rec.id] = rec
        for path, data in _sidecars(settings.calibrations_dir, "cal-*.meta.json"):
            try:
                rec = CalibrationRecord(**data)
            except TypeError as exc:
                log.warning("ignoring %s: %s", path, exc)
                continue
            # Listed whether or not its data loads: `get_calibration` says why on use.
            if rec.path.is_file():
                self.calibrations[rec.id] = rec


store = Store()
