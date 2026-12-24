"""The inspection recipe, its file format and the results of a run. `lab/README.md` describes
the file; `lab/frontend/src-tauri/src/recipe.rs` is the desktop's copy of these rules."""

from __future__ import annotations

import unicodedata
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator, model_validator

import vision_metrology as vm

from vm_lab.schemas import (
    AngleRange,
    MatchLimit,
    MatchOut,
    MeasureObjectIn,
    OverlayPrimitiveOut,
    PlaneIn,
    Refinement,
    Roi,
    SearchTuningIn,
    StrictIn,
)

FORMAT = "vm-lab-recipe"
FORMAT_VERSION = 1

Unit = Literal["px", "mm"]
DimensionUnit = Literal["px", "mm", "deg"]
DimensionKind = Literal[
    "diameter",
    "point_point_distance",
    "point_line_distance",
    "line_circle_distance",
    "circle_circle_distance",
    "concentricity",
    "line_line_angle",
    "gap",
    "parallelism",
    "perpendicularity",
]

#: Which objects each dimension is between, in order. The names are those of the library's
#: `relate` functions; where one takes a point, it gets the centre of a circle.
OPERANDS: dict[str, tuple[str, ...]] = {
    "diameter": ("circle",),
    "point_point_distance": ("circle", "circle"),
    "point_line_distance": ("circle", "line"),
    "line_circle_distance": ("line", "circle"),
    "circle_circle_distance": ("circle", "circle"),
    "concentricity": ("circle", "circle"),
    "line_line_angle": ("line", "line"),
    "gap": ("line", "line"),
    "parallelism": ("line", "line"),
    "perpendicularity": ("line", "line"),
}
#: The settings only some dimensions have.
_OWN_SETTINGS = {
    "gap": ("width", "reference", "max_angle_deg"),
    "parallelism": ("length",),
    "perpendicularity": ("length",),
}
#: One caliper more than the shape has parameters: without it a fit has no standard deviation.
_MIN_CALIPERS = {"circle": 4, "line": 3}


def _name(value: str) -> str:
    value = value.strip()
    if not 0 < len(value) <= 100 or any(unicodedata.category(c) == "Cc" for c in value):
        raise ValueError("a name has 1 to 100 characters, without line breaks or tabs")
    return value


Name = Annotated[str, AfterValidator(_name)]


class RecipeModelIn(StrictIn):
    id: str
    sha256: str | None = Field(
        default=None,
        description="of the model's file, set by the lab when it stores the recipe: an id "
        "alone may name another model in another copy of the lab. Null chooses the model that "
        "has the id now; a draft with the hash of another file is refused",
    )


class RecipeCalibrationIn(StrictIn):
    id: str
    sha256: str | None = None
    camera_index: int = Field(default=0, ge=0)
    plane: PlaneIn = Field(default_factory=PlaneIn)


class RecipeSearchIn(StrictIn):
    """How the part is found: the settings of `FindRequest`, with the same meaning."""

    min_score: float = Field(default=0.7, ge=0, le=1)
    roi: Roi | None = None
    angle_range: AngleRange | None = Field(default=None, description="radians")
    refinement: Refinement | None = None
    min_contrast: float | None = Field(default=None, gt=0, le=1)
    tuning: SearchTuningIn | None = None


class DimensionIn(StrictIn):
    name: Name
    kind: DimensionKind
    a: str = Field(description="label of the measured object")
    b: str | None = Field(default=None, description="label of the second object, the reference where there is one")
    width: Literal["middle", "smallest", "largest"] | None = Field(
        default=None, description="which width of a gap, `middle` by default"
    )
    reference: Literal["mean", "first", "second"] | None = Field(
        default=None, description="direction a gap is measured square to, `mean` by default"
    )
    max_angle_deg: float | None = Field(
        default=None, description="largest angle between the edges of a gap, 5 degrees by default"
    )
    length: float | None = Field(
        default=None, description="length of the edge that a parallelism or perpendicularity zone is for"
    )
    nominal: float
    lower: float | None = Field(default=None, description="a value, not a deviation; null for no limit")
    upper: float | None = None
    k: float = Field(default=2.0, description="how many standard deviations from a limit count as uncertain")
    allowance: float = Field(
        default=0.0,
        description="standard deviation of what the edges do not show, such as light, focus and calibration, "
        "in the unit of the limits; the verdict adds it in quadrature to `sigma`",
    )

    @model_validator(mode="after")
    def _is_complete(self) -> DimensionIn:
        two = len(OPERANDS[self.kind]) == 2
        if two and self.b is None:
            raise ValueError(f"{self.name}: {self.kind} is between two objects")
        if not two and self.b is not None:
            raise ValueError(f"{self.name}: {self.kind} has one object")
        if self.a == self.b:
            raise ValueError(f"{self.name}: the two objects must differ")
        own = _OWN_SETTINGS.get(self.kind, ())
        for setting in ("width", "reference", "max_angle_deg", "length"):
            if setting not in own and getattr(self, setting) is not None:
                raise ValueError(f"{self.name}: {self.kind} has no {setting}")
        if self.kind == "gap":
            self.width = self.width or "middle"
            self.reference = self.reference or "mean"
            self.max_angle_deg = 5.0 if self.max_angle_deg is None else self.max_angle_deg
            if not 0.0 <= self.max_angle_deg < 90.0:
                raise ValueError(f"{self.name}: max_angle_deg is from 0 to below 90")
        elif own and (self.length is None or self.length <= 0.0):
            raise ValueError(f"{self.name}: {self.kind} needs a length above 0")
        if self.allowance < 0.0:
            raise ValueError(f"{self.name}: the allowance is 0 or more")
        if self.kind == "line_line_angle" and any(
            v is not None and v > 90.0 for v in (self.nominal, self.lower, self.upper)
        ):
            raise ValueError(
                f"{self.name}: the smaller angle between two lines is never above 90 degrees, so no limit is; "
                "for a right angle use perpendicularity, or a lower limit alone"
            )
        try:
            vm.Tolerance(self.lower, self.upper).check(vm.Measured(self.nominal, 0.0), self.k)
        except ValueError as exc:
            raise ValueError(f"{self.name}: {exc}") from None
        return self


class ImageLimitsIn(StrictIn):
    """When a frame gets a warning. Null switches a check off."""

    max_clipped: float | None = Field(
        default=None, ge=0, le=1, description="largest share of black pixels, and of white ones"
    )
    min_level: float | None = Field(
        default=None, ge=0, le=255, description="least grey value that 1 % of the pixels exceed"
    )
    min_sharpness: float | None = Field(default=None, ge=0, description="`sharpness` of the image check, in 1/px")


class RecipeIn(StrictIn):
    """What a recipe says. The objects are in the frame of the model."""

    name: Name
    model: RecipeModelIn
    calibration: RecipeCalibrationIn | None = None
    unit: Unit = Field(description="of the limits: `mm` with a calibration, `px` without")
    search: RecipeSearchIn = Field(default_factory=RecipeSearchIn)
    parts_per_frame: MatchLimit = Field(default=1, le=1000)
    objects: list[MeasureObjectIn] = Field(min_length=1)
    dimensions: list[DimensionIn] = Field(min_length=1)
    min_used: float = Field(
        default=0.75, ge=0, le=1, description="share of an object's calipers its fit must use, or it is not measured"
    )
    image_limits: ImageLimitsIn = Field(default_factory=ImageLimitsIn)

    @field_validator("objects")
    @classmethod
    def _objects_can_be_named(cls, objects: list[MeasureObjectIn]) -> list[MeasureObjectIn]:
        for obj in objects:
            obj.label = _name(obj.label or "")
            needed = ("cx", "cy", "r") if obj.kind == "circle" else ("ax", "ay", "bx", "by")
            if any(getattr(obj, field) is None for field in needed):
                raise ValueError(f"{obj.label}: a {obj.kind} needs {', '.join(needed)}")
            if obj.kind == "circle" and obj.r <= 0.0:
                raise ValueError(f"{obj.label}: the radius must be above 0")
            if obj.kind == "line" and (obj.ax, obj.ay) == (obj.bx, obj.by):
                raise ValueError(f"{obj.label}: the line needs a length")
            if obj.fit.inlier_tol is not None and obj.fit.inlier_tol <= 0.0:
                raise ValueError(f"{obj.label}: inlier_tol must be above 0")
            least = _MIN_CALIPERS[obj.kind]
            if not least <= obj.n_calipers <= 1000:
                raise ValueError(f"{obj.label}: a {obj.kind} needs {least} to 1000 calipers")
            if not (0.0 < obj.caliper_half_len <= 1000.0 and 0.0 <= obj.caliper_half_width <= 1000.0):
                raise ValueError(f"{obj.label}: a caliper reaches at most 1000 px, and more than 0 along its axis")
        _unique("object", [obj.label for obj in objects])
        return objects

    @model_validator(mode="after")
    def _parts_fit_together(self) -> RecipeIn:
        if (self.unit == "mm") != (self.calibration is not None):
            raise ValueError("the unit is mm with a calibration and px without")
        _unique("dimension", [d.name for d in self.dimensions])
        kinds = {obj.label: obj.kind for obj in self.objects}
        for d in self.dimensions:
            for label, kind in zip((d.a, d.b), OPERANDS[d.kind], strict=False):
                if label not in kinds:
                    raise ValueError(f"{d.name}: no object is called {label}")
                if kinds[label] != kind:
                    raise ValueError(f"{d.name}: {d.kind} needs a {kind}, and {label} is a {kinds[label]}")
        return self


def _unique(what: str, names: list[str]) -> None:
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"two {what}s are called {name}")


class Recipe(RecipeIn):
    """A recipe as it is stored and exported."""

    format: Literal["vm-lab-recipe"] = FORMAT
    format_version: Literal[1] = FORMAT_VERSION
    version: int = Field(ge=1, description="1 when created, and one more with every change")


# -- requests and responses ---------------------------------------------------------------


class RecipeOut(BaseModel):
    id: str
    recipe: Recipe
    problems: list[str] = Field(description="why it cannot be run now, such as a deleted model; empty when it can")


class UnreadableRecipeOut(BaseModel):
    id: str
    reason: str


class RecipeListOut(BaseModel):
    recipes: list[RecipeOut]
    unreadable: list[UnreadableRecipeOut] = Field(
        description="stored recipes this version cannot read. They are left as they are"
    )


class RecipeRenameRequest(StrictIn):
    name: Name


class RecipeImportRequest(StrictIn):
    text: str = Field(description="the content of an exported recipe file")


class RecipeRunRequest(StrictIn):
    image_ids: list[str] = Field(min_length=1)
    version: int | None = Field(
        default=None, description="refuse to run any other version of the recipe, for a run in several requests"
    )
    overlay: bool = Field(default=False, description="also return what to draw over the image")


FrameWarning = Literal["clipped_dark", "clipped_bright", "too_dark", "blurred", "more_parts"]


class ImageCheckOut(BaseModel):
    """`vm.check_image` over the frame, for 8-bit levels."""

    clipped_dark: float
    clipped_bright: float
    mean: float
    percentile_1: float
    median: float
    percentile_99: float
    sharpness: float | None


class OperandFitOut(BaseModel):
    """How well the fit of one object of a dimension is supported."""

    object: str
    n_used: int = Field(description="calipers whose edge the fit used")
    n_calipers: int
    rms: float = Field(description="of the distances of these edges from the fit, in the unit of the recipe")


class DimensionResultOut(BaseModel):
    name: str
    kind: DimensionKind
    unit: DimensionUnit
    nominal: float
    lower: float | None
    upper: float | None
    k: float
    allowance: float
    value: float | None = None
    sigma: float | None = Field(default=None, description="from the scatter of the edges, without the allowance")
    fits: list[OperandFitOut] = Field(description="of its one or two objects; empty where it was not measured")
    verdict: Literal["pass", "fail", "uncertain", "not_measured"]
    reason: str | None = Field(default=None, description="why it was not measured")


class InspectedPartOut(BaseModel):
    index: int = Field(description="from 0, left to right")
    verdict: Literal["pass", "fail", "uncertain", "not_found", "error"]
    reason: str | None = Field(default=None, description="why the part is uncertain, whatever its dimensions say")
    pose: MatchOut | None = None
    dimensions: list[DimensionResultOut]
    overlay: list[OverlayPrimitiveOut] = Field(
        default_factory=list, description="ids are `part-<index>-object-<index>`"
    )


class InspectedFrameOut(BaseModel):
    image_id: str
    filename: str
    error: str | None = Field(default=None, description="why the frame could not be inspected at all")
    warnings: list[FrameWarning]
    check: ImageCheckOut | None = None
    parts: list[InspectedPartOut] = Field(description="at least `parts_per_frame`")


class RecipeRunResponse(BaseModel):
    recipe_id: str
    name: str
    version: int
    unit: Unit
    frames: list[InspectedFrameOut]
