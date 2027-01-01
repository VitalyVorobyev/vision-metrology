"""Request/response models for the `/api` surface. Pydantic, not the raw PyO3 classes —
keeps the wire contract stable even as the Rust-side types evolve, and gives FastAPI's
OpenAPI schema (consumed by the frontend for types) something concrete to describe."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Roi = tuple[float, float, float, float]  # (x, y, w, h), source-image pixels
AngleRange = tuple[float, float]
MatchLimit = Annotated[int, Field(strict=True, ge=1)]
Refinement = Literal["none", "single_fit", "least_squares"]


class StrictIn(BaseModel):
    """A request a user keeps in a file and sends again. A field it does not know is refused,
    not ignored: ignoring one would measure with the default instead of the stored value. A
    field that was renamed is refused with its new name."""

    model_config = ConfigDict(extra="forbid")
    renamed: ClassVar[dict[str, str]] = {}

    @model_validator(mode="before")
    @classmethod
    def _name_the_renamed(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for old, new in cls.renamed.items():
                if old in data:
                    raise ValueError(f"`{old}` is now called `{new}`; its value means the same")
        return data


# -- images --------------------------------------------------------------------------


class ImageOut(BaseModel):
    id: str
    filename: str
    width: int
    height: int
    sha256: str


# -- models (teach) --------------------------------------------------------------------


class ModelCreateRequest(StrictIn):
    renamed: ClassVar[dict[str, str]] = {"num_levels": "max_levels"}

    image_id: str
    roi: Roi
    min_contrast: float = Field(
        default=0.1, gt=0, le=1, description="fraction of the ROI's grey-value range"
    )
    max_levels: int | None = Field(
        default=None, ge=1, description="most pyramid levels; null for the library's own choice"
    )
    keep_contours: list[int] | None = None
    origin: tuple[float, float] | None = None
    reference_angle: float = 0.0


class PoseConstraintOut(BaseModel):
    """`ShapeModel.constraint`: how many points hold each part of the pose."""

    position: float = Field(description="in its weakest direction; below about 4, wrong matches are common")
    weakest_direction: float = Field(description="radians, in the model's frame")
    angle: float
    scale: float


class ModelOut(BaseModel):
    id: str
    image_id: str
    roi: Roi
    min_contrast: float
    max_levels: int | None
    origin: tuple[float, float]
    num_levels_built: int
    point_counts: list[int]
    reference_angle: float = 0.0
    constraint: PoseConstraintOut | None = Field(description="null when the model's file cannot be read")


class ContourOut(BaseModel):
    id: int
    points: list[float]
    closed: bool
    length: float
    mean_strength: float


class TeachPreviewRequest(BaseModel):
    image_id: str
    roi: Roi
    min_contrast: float = Field(default=0.1, gt=0, le=1)


class TeachPreviewResponse(BaseModel):
    contours: list[ContourOut]
    total_points: int


class ModelGeometryOut(BaseModel):
    model_id: str
    level: int
    origin: tuple[float, float]
    reference_angle: float
    points: list[float]
    frame: Literal["reference", "model"]


class ModelCropRequest(BaseModel):
    rect: Roi
    px_per_unit: float = Field(default=1.0, gt=0)


# -- calibration -------------------------------------------------------------------------

CalibrationFormat = Literal["rig_extrinsics", "table_calibration"]


class CalibrationOut(BaseModel):
    id: str
    filename: str
    format: CalibrationFormat
    n_cameras: int


class PlaneIn(StrictIn):
    """A plane in the calibration's reference frame: `n . X + d = 0`, millimetres. The normal
    may have any length but zero. Defaults to the rig/table frame's own `z = 0` plane — the
    common case (a flat stage/conveyor)."""

    nx: float = 0.0
    ny: float = 0.0
    nz: float = 1.0
    d: float = 0.0


# -- find ------------------------------------------------------------------------------


class SearchTuningIn(StrictIn):
    greediness: float | None = None
    angle_step: float | None = None
    scale_step: float | None = None
    last_level: int | None = Field(default=None, ge=0)
    max_candidates: int | None = Field(default=None, ge=0)
    coarse_score_factor: float | None = None
    proposal_min_score: float | None = None


class FindRequest(BaseModel):
    image_id: str
    model_id: str
    min_score: float = Field(default=0.7, ge=0, le=1)
    max_matches: MatchLimit | None = Field(default=None, description="Null searches without a match limit.")
    roi: Roi | None = None
    angle_range: AngleRange | None = Field(default=None, description="radians")
    scale_range: tuple[float, float] | None = None
    refinement: Refinement | None = None
    min_contrast: float | None = Field(default=None, gt=0, le=1)
    tuning: SearchTuningIn | None = None


class BatchFindRequest(BaseModel):
    model_id: str
    image_ids: list[str]
    min_score: float = Field(default=0.7, ge=0, le=1)
    max_matches: MatchLimit | None = Field(default=None, description="Null searches without a match limit.")
    angle_range: AngleRange | None = None
    scale_range: tuple[float, float] | None = None
    refinement: Refinement | None = None
    min_contrast: float | None = Field(default=None, gt=0, le=1)
    tuning: SearchTuningIn | None = None


class BatchFindItemOut(BaseModel):
    image_id: str
    matches: list[MatchOut]
    elapsed_ms: float
    error: str | None = None


class BatchFindResponse(BaseModel):
    items: list[BatchFindItemOut]


class MatchOut(BaseModel):
    x: float
    y: float
    angle: float
    scale: float
    score: float
    support: int
    level: int


class FindResponse(BaseModel):
    matches: list[MatchOut]


# -- measure -----------------------------------------------------------------------------

MeasureShapeKind = Literal["circle", "line"]


class MeasureConfigIn(StrictIn):
    """Overrides for `vm.MeasureConfig`; unset fields fall back to library defaults."""

    sigma: float | None = None
    # Grey levels of an 8-bit image, whatever the image's depth.
    threshold: float | None = None
    polarity: Literal["bright_to_dark", "dark_to_bright", "either"] | None = None
    max_obliquity_deg: float | None = None


class FitConfigIn(StrictIn):
    """Overrides for `vm.FitConfig`."""

    loss: Literal["l2", "huber", "tukey"] | None = None
    inlier_tol: float | None = None


class MeasureObjectIn(StrictIn):
    """One metrology object, nominal geometry given in **model frame** (the taught
    `ShapeModel`'s own coordinates, i.e. relative to its `origin`)."""

    renamed: ClassVar[dict[str, str]] = {
        "caliper_len": "caliper_half_len",
        "caliper_width": "caliper_half_width",
    }

    kind: MeasureShapeKind
    label: str | None = None

    # circle
    cx: float | None = None
    cy: float | None = None
    r: float | None = None
    arc: AngleRange | None = None  # degrees, optional partial-circle span

    # line
    ax: float | None = None
    ay: float | None = None
    bx: float | None = None
    by: float | None = None

    n_calipers: int = 12
    caliper_half_len: float = Field(default=20.0, description="reach either side of the shape, px")
    caliper_half_width: float = Field(default=8.0, description="averaging either side of the axis, px")
    measure: MeasureConfigIn = Field(default_factory=MeasureConfigIn)
    fit: FitConfigIn = Field(default_factory=FitConfigIn)


class FixtureIn(BaseModel):
    x: float
    y: float
    angle: float = 0.0
    scale: float = 1.0


class MeasureRequest(BaseModel):
    image_id: str
    model_id: str
    """Whose frame `objects`' nominal geometry is expressed in — required even when
    `fixture` is given explicitly, since the model's `origin` anchors that frame."""
    fixture: FixtureIn | None = None
    """Explicit pose. If omitted, `model_id` is auto-found against `image_id` and the
    top-scoring match (by `min_score`) supplies the pose."""
    min_score: float = 0.7
    objects: list[MeasureObjectIn]

    calibration_id: str | None = Field(
        default=None,
        description="When set, the response is augmented with millimetre values "
        "(pixel_to_plane over the calibration's camera_index camera and plane).",
    )
    camera_index: int = Field(default=0, description="Index into the calibration's camera list.")
    plane: PlaneIn = Field(default_factory=PlaneIn)


class EdgeMarkOut(BaseModel):
    pos_px: float
    polarity: str
    x_mm: float | None = None
    y_mm: float | None = None
    amplitude: float | None = Field(
        default=None,
        description="the edge's local contrast: |derivative response| at a gradient peak, "
        "or |after - before| for a level crossing",
    )


class CaliperProfileOut(BaseModel):
    values: list[float]
    step_px: float
    edges: list[EdgeMarkOut]
    start_px: float | None = Field(
        default=None,
        description="position of values[0] along the caliper, in the frame of edges[].pos_px "
        "(signed from the caliper's centre); values[i] sits at "
        "start_px + (end_px - start_px) * i / (len(values) - 1)",
    )
    end_px: float | None = Field(default=None, description="position of the last sample, as start_px")


class CaliperResultOut(BaseModel):
    index: int
    status: Literal["hit", "rejected"]
    reason: str | None = None
    profile: CaliperProfileOut
    residual: float | None = Field(
        default=None,
        description="signed distance of the edge from the fitted shape, in pixels (outside a "
        "circle is positive); null for a rejected caliper or an object with no fit",
    )


class OverlayPrimitiveOut(BaseModel):
    """Mirrors `@vitavision/stage2d`'s `MeasurePrimitive` union exactly (field names and
    units — angles in radians) so the frontend can pass this straight through."""

    kind: Literal["point", "segment", "circle", "arc", "caliper", "dimension"]
    tone: Literal["signal", "normal", "defect", "warn", "muted"] | None = None
    id: str | None = Field(
        default=None,
        description="links the primitive to a row: `caliper-<object>-<caliper>` on a caliper's "
        "box and its edge mark",
    )

    x: float | None = None
    y: float | None = None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    cx: float | None = None
    cy: float | None = None
    r: float | None = None
    startAngle: float | None = None
    endAngle: float | None = None
    width: float | None = None
    height: float | None = None
    angle: float | None = None
    label: str | None = None
    dashed: bool | None = None
    cross: bool | None = None


class MeasureObjectResultOut(BaseModel):
    kind: MeasureShapeKind | Literal["error"]
    label: str | None = None
    # fitted params (circle)
    circle_cx: float | None = None
    circle_cy: float | None = None
    circle_r: float | None = None
    # fitted params (line)
    line_px: float | None = None
    line_py: float | None = None
    line_dx: float | None = None
    line_dy: float | None = None

    rms: float | None = None
    max_dev: float | None = None
    n_used: int | None = None
    n_placed: int | None = Field(default=None, description="How many calipers were placed.")
    status: str | None = Field(
        default=None,
        description="How the fit ended: `converged`, or for example `low_coverage` where it used less than half of the calipers.",
    )
    message: str | None = None

    # Millimetre values, present only when `MeasureRequest.calibration_id` was set. They
    # come from a fit on the plane: the edges the pixel fit used, each converted through
    # `pixel_to_plane`, then fitted with the same loss. A line has no millimetre geometry
    # here, only `rms_mm` and `n_used_mm`.
    circle_cx_mm: float | None = None
    circle_cy_mm: float | None = None
    circle_r_mm: float | None = None
    rms_mm: float | None = Field(default=None, description="RMS residual of the fit on the plane, in mm.")
    n_used_mm: int | None = Field(default=None, description="How many edges the fit on the plane used.")

    calipers: list[CaliperResultOut] = Field(default_factory=list)
    overlay: list[OverlayPrimitiveOut] = Field(default_factory=list)


class MeasureResponse(BaseModel):
    fixture: FixtureIn
    fixture_source: Literal["explicit", "auto_find"]
    objects: list[MeasureObjectResultOut]


# -- rectify (align) ---------------------------------------------------------------------


class CropSpecIn(BaseModel):
    """Mirrors `vm.CropSpec`. `rect` is in **model-frame coordinates** — the
    taught model's own reference-image frame, i.e. the same coordinates as
    `ModelOut.roi` — so a sensible default is the taught model's own `roi`."""

    rect: Roi
    px_per_unit: float = Field(default=1.0, gt=0)
    normalize_scale: bool = Field(
        default=True,
        description="Render at model scale (True, canonical) or found scale (False).",
    )


class RectifyRequest(BaseModel):
    image_id: str
    model_id: str
    crop: CropSpecIn
    min_score: float = Field(default=0.7, ge=0, le=1)
    max_matches: MatchLimit | None = Field(default=None, description="Null searches without a match limit.")
    angle_range: AngleRange | None = None
    scale_range: tuple[float, float] | None = None
    refinement: Refinement | None = None
    min_contrast: float | None = Field(default=None, gt=0, le=1)
    tuning: SearchTuningIn | None = None


class RectifyMatchOut(BaseModel):
    index: int
    x: float
    y: float
    angle: float
    scale: float
    score: float
    support: int
    level: int
    validity: float = Field(description="fraction of crop pixels sampled from inside the scene")
    crop_url: str
    width: int
    height: int


class RectifyResponse(BaseModel):
    width: int
    height: int
    matches: list[RectifyMatchOut]


# -- displacement (corr) --------------------------------------------------------------

RefineMode = Literal["none", "lucas_kanade"]


class DisplacementRequest(BaseModel):
    """Ordered sequence of at least 2 images; `window` (level-0 pixel coordinates,
    in the *first* image) is tracked pairwise through the sequence. Mirrors
    `vision_metrology::corr::DisplacementConfig`."""

    image_ids: list[str] = Field(min_length=2)
    window: Roi
    search_x: int = Field(default=12, ge=1)
    search_y: int = Field(default=12, ge=1)
    refine: RefineMode = "lucas_kanade"
    lk_iters: int = Field(default=3, ge=1, le=20)
    min_score: float = Field(default=0.5, ge=-1, le=1)


class DisplacementPairOut(BaseModel):
    from_image_id: str
    to_image_id: str
    dx: float | None = Field(default=None, description="null when `status` is `low_texture`")
    dy: float | None = None
    score: float | None = None
    status: str = Field(
        description="`accepted`, `image_edge`, `not_fixed`, `low_score`, `search_boundary` or `low_texture`"
    )


class DisplacementResponse(BaseModel):
    pairs: list[DisplacementPairOut]
    # One entry per `image_ids` element (`cumulative_x[0] == cumulative_y[0] == 0.0`),
    # the running sum of `pairs[...].dx`/`dy` — the trajectory the Motion tab plots. It
    # holds its last value over a pair that is neither `accepted` nor `image_edge`.
    cumulative_x: list[float]
    cumulative_y: list[float]


# -- mosaic (bird's-eye composite) ------------------------------------------------------


class MosaicCameraIn(BaseModel):
    camera_index: int = Field(ge=0, description="Index into the calibration's camera list.")
    image_id: str


class MosaicGridIn(BaseModel):
    """Explicit grid spec over the plane, in its own coordinates; any field left unset is
    auto-fit from the requested cameras' own image-border footprints on that plane
    (`pixel_to_plane` on a border sample, unioned, plus a small margin)."""

    origin_mm: tuple[float, float] | None = None
    mm_per_px: float | None = Field(default=None, gt=0)
    width: int | None = Field(default=None, gt=0, le=2000)
    height: int | None = Field(default=None, gt=0, le=2000)


class MosaicRequest(BaseModel):
    calibration_id: str
    cameras: list[MosaicCameraIn] = Field(
        min_length=2, description="At least 2 cameras -- a mosaic of 1 is just a crop."
    )
    plane: PlaneIn = Field(
        default_factory=PlaneIn,
        description="The plane to composite on. The grid is in its own coordinates, the ones "
        "`/api/measure` reports millimetres in: the origin is its point nearest to the origin "
        "of the reference frame. For a rig whose reference frame is a camera, `z = 0` passes "
        "through that camera's centre and shows nothing.",
    )
    grid: MosaicGridIn = Field(default_factory=MosaicGridIn)


class MosaicCameraCoverageOut(BaseModel):
    camera_index: int
    image_id: str
    coverage_fraction: float = Field(description="fraction of the grid this camera's mask covers")


class MosaicOverlapOut(BaseModel):
    camera_a: int
    camera_b: int
    pixels: int = Field(description="how many grid pixels both cameras cover")
    zncc: float | None = Field(
        description="zero-mean normalised correlation of the two views there, -1 to 1. Near 1 "
        "when the plane is where the part is; null when a view has no contrast there"
    )


class MosaicResponse(BaseModel):
    id: str
    width: int
    height: int
    origin_mm: tuple[float, float]
    mm_per_px: float

    # `?feather=true` on `image_url` switches from the default no-blend
    # nearest-camera-centre priority composite to the opt-in display-only
    # linear feather (see `routers/mosaic.py`'s module docstring).
    image_url: str
    source_id_url: str

    cameras: list[MosaicCameraCoverageOut]
    union_coverage_fraction: float
    overlap_fraction: float = Field(description="fraction of the *union* covered by >= 2 cameras")
    seam_disparity_p50: float | None = Field(
        default=None, description="null when no pixel is jointly covered by >= 2 cameras"
    )
    seam_disparity_p95: float | None = None
    overlaps: list[MosaicOverlapOut] = Field(description="every pair of cameras that share a pixel")


# -- preprocess ------------------------------------------------------------------------

PreprocessOp = Literal[
    "box_mean",
    "binomial",
    "gaussian",
    "median",
    "erode_gray",
    "dilate_gray",
    "open_gray",
    "close_gray",
    "morph_gradient",
    "top_hat",
    "black_hat",
    "erode_binary",
    "dilate_binary",
    "open_binary",
    "close_binary",
    "thin_binary",
    "chamfer_distance",
]
BorderKind = Literal["clamp", "reflect101", "constant"]
SeShape = Literal["square", "disk"]


class PreprocessRequest(BaseModel):
    image_id: str
    op: PreprocessOp
    radius: int = Field(default=2, ge=0, le=64)
    sigma: float = Field(default=1.2, gt=0.0, le=32.0)
    order: int = Field(default=4, ge=2, le=12)
    border: BorderKind = "clamp"
    constant_value: int = Field(default=0, ge=0, le=255)
    structuring_element: SeShape = "square"
    threshold: int | None = Field(default=None, ge=0, le=255)


class PreprocessResponse(BaseModel):
    result_id: str
    op: PreprocessOp
    width: int
    height: int
    elapsed_ms: float
    threshold_used: int | None = None
    min_value: float
    max_value: float
    mean_value: float
    image_url: str


class PreprocessSaveRequest(BaseModel):
    filename: str | None = None


# -- features (edges/contours, LSD, segmentation/blobs, laser) -------------------------


class EdgesRequest(BaseModel):
    image_id: str
    smooth_kind: Literal["none", "binomial3"] = "binomial3"
    low_thresh: float | None = None
    high_thresh: float | None = None
    subpix: Literal["none", "parabolic_along_normal"] = "parabolic_along_normal"
    build_contours: bool = True
    connectivity: Literal[4, 8] = 8
    min_component_size: int = Field(default=8, ge=1)
    segment_primitives: bool = True
    max_line_dev: float = Field(default=1.0, gt=0.0)
    max_arc_dev: float = Field(default=1.0, gt=0.0)
    min_segment_points: int = Field(default=8, ge=3)


class FeatureContourOut(BaseModel):
    id: int
    point_count: int
    length: float
    closed: bool
    mean_strength: float


class FeaturePrimitiveOut(BaseModel):
    kind: Literal["line", "arc"]
    rms: float
    max_dev: float
    n_points: int
    length: float
    radius: float | None = None


class EdgesResponse(BaseModel):
    elapsed_ms: float
    edgel_count: int
    contour_count: int
    node_count: int
    junction_count: int
    line_count: int
    arc_count: int
    unexplained_count: int = Field(description="stretches of a contour that no line and no arc describes")
    contours: list[FeatureContourOut]
    primitives: list[FeaturePrimitiveOut]
    overlay: list[OverlayPrimitiveOut]


class LsdRequest(BaseModel):
    image_id: str
    downscale_levels: int = Field(default=0, ge=0, le=4)
    pre_smooth: Literal["none", "binomial121", "binomial5", "binomial7"] = "none"
    angle_tolerance_deg: float = Field(default=22.5, gt=0.0, le=90.0)
    density_th: float = Field(default=0.7, ge=0.0, le=1.0)
    min_length: float = Field(default=10.0, ge=1.0)


class LineSegmentOut(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    length: float
    angle_deg: float
    nfa: float


class LsdResponse(BaseModel):
    elapsed_ms: float
    segment_count: int
    segments: list[LineSegmentOut]
    overlay: list[OverlayPrimitiveOut]


class SegmentRequest(BaseModel):
    image_id: str
    mode: Literal["otsu", "fixed", "adaptive"] = "otsu"
    threshold: int = Field(default=128, ge=0, le=255)
    invert: bool = False
    radius: int = Field(default=15, ge=1, le=128)
    offset: float = 5.0
    connectivity: Literal[4, 8] = 8
    min_area: int = Field(default=25, ge=1)
    morph_op: Literal["none", "open", "close", "erode", "dilate"] = "none"
    morph_radius: int = Field(default=1, ge=1, le=32)


class BlobOut(BaseModel):
    label: int
    pixel_count: int
    cx: float
    cy: float
    bbox: Roi
    orientation_deg: float
    semi_major: float
    semi_minor: float
    elongation: float
    perimeter: float
    circularity: float
    solidity: float
    rectangularity: float


class SegmentResponse(BaseModel):
    elapsed_ms: float
    threshold_used: int | None = None
    blob_count: int
    result_id: str
    mask_url: str
    blobs: list[BlobOut]
    overlay: list[OverlayPrimitiveOut]


class LaserRequest(BaseModel):
    image_id: str
    axis: Literal["rows", "cols"] = "cols"
    sigma: float = Field(default=1.5, gt=0.0, le=10.0)
    min_score: float = Field(default=15.0, ge=0.0)
    min_width: float = Field(default=1.5, gt=0.0)
    max_width: float = Field(default=25.0, gt=0.0)


class LaserSampleOut(BaseModel):
    x: float
    y: float
    width: float
    score: float


class LaserResponse(BaseModel):
    elapsed_ms: float
    sample_count: int
    coverage: float
    mean_width: float | None = None
    mean_score: float | None = None
    samples: list[LaserSampleOut]
    overlay: list[OverlayPrimitiveOut]


class RibbonRequest(BaseModel):
    image_id: str
    prior: list[tuple[float, float]] = Field(min_length=2)
    polarity: Literal["light", "dark"] = "light"
    min_width: float = Field(default=6.0, gt=0.0)
    max_width: float = Field(default=40.0, gt=0.0)
    spacing: float = Field(default=4.0, gt=0.0)
    max_offset: float = Field(default=24.0, gt=0.0)
    half_width: float = Field(default=2.0, ge=0.0)
    # As in `MeasureConfigIn`.
    threshold: float = Field(default=12.0, gt=0.0)
    coupled: bool = True
    passes: int = Field(default=3, ge=1, le=10)


class RibbonStationOut(BaseModel):
    x: float
    y: float
    width: float | None = None
    offset: float | None = None
    confidence: float | None = None
    reject: str | None = None


class RibbonResponse(BaseModel):
    elapsed_ms: float
    stop: str
    station_count: int
    n_used: int
    support: float
    path_evidence: float | None = None
    longest_gap: float
    width_mean: float | None = None
    width_std: float | None = None
    width_min: float | None = None
    width_max: float | None = None
    center_rms: float | None = None
    center_max_dev: float | None = None
    stations: list[RibbonStationOut]
    overlay: list[OverlayPrimitiveOut]


class ScaleFindRequest(BaseModel):
    image_id: str
    model_id: str
    method: Literal["moments", "logpolar"] = "moments"
    polarity: Literal["bright_on_dark", "dark_on_bright"] = "bright_on_dark"
    roi: Roi | None = None
    center: tuple[float, float] | None = None
    angle_margin_deg: float | None = Field(default=45.0, ge=0.0, le=180.0)
    verify: bool = True
    min_score: float = Field(default=0.6, ge=0.0, le=1.0)
    max_matches: MatchLimit | None = Field(default=1, description="Null searches without a match limit.")


class ScaleFindResponse(BaseModel):
    elapsed_ms: float
    scale: float
    angle: float | None = None
    estimate_score: float
    matches: list[MatchOut]


class MaskedTranslationRequest(BaseModel):
    image_ids: list[str] = Field(min_length=2)
    search_radius: int = Field(default=16, ge=1, le=128)
    min_support: int = Field(default=200, ge=16)
    min_score: float = Field(default=0.5, ge=-1.0, le=1.0)
    min_margin: float = Field(default=0.02, ge=0.0)
    exclude_roi: Roi | None = None
    region_check: bool = True


class MaskedTranslationPairOut(BaseModel):
    from_image_id: str
    to_image_id: str
    status: str
    dx: float | None = None
    dy: float | None = None
    score: float | None = None
    margin: float | None = None
    support: int
    residual_rms: float | None = None
    region_chi2: float | None = None
    gain: float | None = None
    offset: float | None = None


class MaskedTranslationResponse(BaseModel):
    elapsed_ms: float
    pairs: list[MaskedTranslationPairOut]
    cumulative_x: list[float]
    cumulative_y: list[float]
