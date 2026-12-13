"""Type stubs for `vision_metrology` — PyO3 bindings for the vision-metrology
library. See crates/vm-python/README.md for the guide; this file is the
contract IDEs and mypy see.
"""

# Hand-maintained: keep in step with `src/lib.rs`'s `#[pymodule]` registration
# list whenever a class or free function is added, renamed or removed.

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from . import experimental as experimental

# Every entry point generic over `vm_primitives::Pixel` accepts any of these
# three dtypes, dispatching at the Rust boundary; an unsupported dtype raises
# `ValueError`. Entry points whose Rust counterpart is genuinely `u8`-only
# (segmentation, morphology) are typed `ImageU8` instead.
ImageU8 = npt.NDArray[np.uint8]
ImageAny = Union[npt.NDArray[np.uint8], npt.NDArray[np.uint16], npt.NDArray[np.float32]]
PointsF32 = npt.NDArray[np.float32]  # (N, 2)
SignalF32 = npt.NDArray[np.float32]  # (N,)

# ---------------------------------------------------------------------------
# Config classes
# ---------------------------------------------------------------------------

class EdgeConfig:
    smooth_kind: str
    low_thresh: Optional[float]
    high_thresh: Optional[float]
    subpix: str
    def __init__(
        self,
        smooth_kind: Optional[str] = ...,
        low_thresh: Optional[float] = ...,
        high_thresh: Optional[float] = ...,
        subpix: Optional[str] = ...,
    ) -> None: ...

class LsdConfig:
    downscale_levels: int
    pre_smooth: str
    ang_th: float
    log_eps: float
    density_th: float
    n_bins: int
    min_length: float
    def __init__(
        self,
        downscale_levels: Optional[int] = ...,
        pre_smooth: Optional[str] = ...,
        ang_th: Optional[float] = ...,
        log_eps: Optional[float] = ...,
        density_th: Optional[float] = ...,
        n_bins: Optional[int] = ...,
        min_length: Optional[float] = ...,
    ) -> None: ...

class FitConfig:
    loss: str
    loss_scale: float
    ransac_iters: int
    inlier_tol: float
    min_inliers: int
    seed: int
    max_iters: int
    tol: float
    def __init__(
        self,
        loss: Optional[str] = ...,
        loss_scale: Optional[float] = ...,
        ransac_iters: Optional[int] = ...,
        inlier_tol: Optional[float] = ...,
        min_inliers: Optional[int] = ...,
        seed: Optional[int] = ...,
        max_iters: Optional[int] = ...,
        tol: Optional[float] = ...,
    ) -> None: ...

class Contrast:
    """Tagged `min_contrast` unit — construct with `raw` or `fraction_of_range`,
    never a bare float."""

    @staticmethod
    def raw(value: float) -> Contrast: ...
    @staticmethod
    def fraction_of_range(value: float) -> Contrast: ...
    def resolve_for(self, img: ImageAny) -> float: ...

class ShapeSearchTuning:
    greediness: float
    angle_step: Optional[float]
    scale_step: Optional[float]
    last_level: int
    max_candidates: int
    coarse_score_factor: float
    proposal_min_score: Optional[float]
    def __init__(
        self,
        greediness: Optional[float] = ...,
        angle_step: Optional[float] = ...,
        scale_step: Optional[float] = ...,
        last_level: Optional[int] = ...,
        max_candidates: Optional[int] = ...,
        coarse_score_factor: Optional[float] = ...,
        proposal_min_score: Optional[float] = ...,
    ) -> None: ...

class ShapeModelConfig:
    num_levels: Optional[int]
    edge: EdgeConfig
    pre_smooth: str
    min_contrast: Contrast
    max_points: Optional[int]
    origin: Optional[Tuple[float, float]]
    reference_angle: float
    angle_min: float
    angle_max: float
    scale_min: float
    scale_max: float
    polarity: str
    min_points_per_level: int
    def __init__(
        self,
        num_levels: Optional[int] = ...,
        edge: Optional[EdgeConfig] = ...,
        pre_smooth: Optional[str] = ...,
        min_contrast: Optional[Contrast] = ...,
        max_points: Optional[int] = ...,
        origin: Optional[Tuple[float, float]] = ...,
        reference_angle: Optional[float] = ...,
        angle_min: Optional[float] = ...,
        angle_max: Optional[float] = ...,
        scale_min: Optional[float] = ...,
        scale_max: Optional[float] = ...,
        polarity: Optional[str] = ...,
        min_points_per_level: Optional[int] = ...,
    ) -> None: ...

class ShapeSearchConfig:
    min_score: float
    max_matches: Optional[int]
    max_overlap: float
    roi: Optional[Tuple[float, float, float, float]]
    angle_range: Optional[Tuple[float, float]]
    scale_range: Optional[Tuple[float, float]]
    min_contrast: Contrast
    refinement: str
    tuning: ShapeSearchTuning
    def __init__(
        self,
        min_score: Optional[float] = ...,
        max_matches: Optional[int] = 1,
        max_overlap: Optional[float] = ...,
        roi: Optional[Tuple[float, float, float, float]] = ...,
        angle_range: Optional[Tuple[float, float]] = ...,
        scale_range: Optional[Tuple[float, float]] = ...,
        min_contrast: Optional[Contrast] = ...,
        refinement: Optional[str] = ...,
        tuning: Optional[ShapeSearchTuning] = ...,
    ) -> None: ...

class LevelInfo:
    """What one pyramid level of a `ShapeModel` holds. `radius` is in that
    level's pixel units, `angle_step` in radians."""

    points: int
    radius: float
    angle_step: float
    scale_step: float

class CropSpec:
    """Fixed crop geometry for `ShapeMatch.model_frame_map` — rectify a
    located match into a canonical, model-frame patch. `rect` is
    `(x, y, width, height)` in model-frame coordinates. Output pixel size
    (`output_size`) depends only on `rect` and `px_per_unit`, never on any
    particular match."""

    rect: Tuple[float, float, float, float]
    px_per_unit: float
    normalize_scale: bool
    def __init__(
        self,
        rect: Tuple[float, float, float, float],
        px_per_unit: float,
        normalize_scale: bool = ...,
    ) -> None: ...
    @property
    def output_size(self) -> Tuple[int, int]: ...

class CorrTemplateTuning:
    coarse_angle_step_deg: float
    min_angle_step_deg: float
    fill_value: int
    precompute_coarsest: bool
    def __init__(
        self,
        coarse_angle_step_deg: Optional[float] = ...,
        min_angle_step_deg: Optional[float] = ...,
        fill_value: Optional[int] = ...,
        precompute_coarsest: Optional[bool] = ...,
    ) -> None: ...

class CorrTemplateConfig:
    rotation: bool
    max_levels: Optional[int]
    tuning: CorrTemplateTuning
    def __init__(
        self,
        rotation: Optional[bool] = ...,
        max_levels: Optional[int] = ...,
        tuning: Optional[CorrTemplateTuning] = ...,
    ) -> None: ...

class CorrSearchTuning:
    max_image_levels: Optional[int]
    beam_width: int
    per_angle_topk: int
    nms_radius: int
    roi_radius: int
    angle_half_range_steps: int
    min_var_i: float
    def __init__(
        self,
        max_image_levels: Optional[int] = ...,
        beam_width: Optional[int] = ...,
        per_angle_topk: Optional[int] = ...,
        nms_radius: Optional[int] = ...,
        roi_radius: Optional[int] = ...,
        angle_half_range_steps: Optional[int] = ...,
        min_var_i: Optional[float] = ...,
    ) -> None: ...

class CorrConfig:
    rotation: bool
    metric: str
    min_score: Optional[float]
    tuning: CorrSearchTuning
    def __init__(
        self,
        rotation: Optional[bool] = ...,
        metric: Optional[str] = ...,
        min_score: Optional[float] = ...,
        tuning: Optional[CorrSearchTuning] = ...,
    ) -> None: ...

class Refine:
    """Tagged `DisplacementConfig.refine` — construct with `Refine.none()` or
    `Refine.lucas_kanade(iters=...)`, never a bare string."""

    @staticmethod
    def none() -> Refine: ...
    @staticmethod
    def lucas_kanade(iters: int = ...) -> Refine: ...

class DisplacementConfig:
    window: Tuple[float, float, float, float]
    search: Tuple[int, int]
    refine: Refine
    min_score: float
    def __init__(
        self,
        window: Tuple[float, float, float, float],
        search: Tuple[int, int] = ...,
        refine: Optional[Refine] = ...,
        min_score: float = ...,
    ) -> None: ...

class MomentScaleConfig:
    """`estimate_scale_moments` parameters."""

    polarity: str  # 'dark_on_bright' or 'bright_on_dark'
    min_area: int
    def __init__(
        self, polarity: Optional[str] = ..., min_area: Optional[int] = ...
    ) -> None: ...

class LogPolarScaleConfig:
    """`estimate_scale_logpolar` parameters."""

    scale_search: Tuple[float, float]
    angle_margin: Optional[float]
    edge: EdgeConfig
    def __init__(
        self,
        scale_search: Optional[Tuple[float, float]] = ...,
        angle_margin: Optional[float] = ...,
        edge: Optional[EdgeConfig] = ...,
    ) -> None: ...

class ScaleInvariantConfig:
    """`find_scale_invariant_roi`/`find_scale_invariant_center` parameters."""

    moments: MomentScaleConfig
    logpolar: LogPolarScaleConfig
    search: ShapeSearchConfig
    def __init__(
        self,
        moments: Optional[MomentScaleConfig] = ...,
        logpolar: Optional[LogPolarScaleConfig] = ...,
        search: Optional[ShapeSearchConfig] = ...,
    ) -> None: ...

class Locate:
    """How a caliper locates an edge on its profile. Construct with
    `Locate.gradient_peak(refine=...)`, `Locate.midpoint_crossing(...)` or
    `Locate.half_contrast(...)`."""

    kind: str
    refine: str
    centroid_radius: int
    endpoint_samples: int
    min_contrast: float
    flank_px: Tuple[float, float]
    tol_px: float
    max_iter: int
    @staticmethod
    def gradient_peak(refine: str = ..., centroid_radius: int = ...) -> Locate:
        """A local extremum of the derivative. `refine` is "none", "parabolic"
        (default), "gaussian" (log-parabola) or "centroid"."""
        ...
    @staticmethod
    def midpoint_crossing(endpoint_samples: int = ..., min_contrast: float = ...) -> Locate:
        """One edge where the smoothed profile crosses the mean of its end levels
        (medians of the first and last `endpoint_samples` samples), nearest the
        middle. Raises `MeasureRejected("low_contrast")` when the levels differ by
        less than `min_contrast`, `"wrong_polarity"` when their order is not the
        configured polarity, and `"no_crossing"` when there is no crossing."""
        ...
    @staticmethod
    def half_contrast(
        flank_px: Tuple[float, float] = ...,
        tol_px: float = ...,
        max_iter: int = ...,
        min_contrast: float = ...,
    ) -> Locate:
        """Gradient peaks, each moved to the crossing of its local half-contrast
        level: the mean of the medians `flank_px[0]` to `flank_px[1]` pixels before
        and after it, iterated until it moves by `tol_px` or less."""
        ...

class MeasureConfig:
    sigma: float
    threshold: float
    polarity: str
    select: str
    sequence: List[str]
    step: float
    max_obliquity_deg: float
    border_mode: str
    border_constant: float
    derivative: str
    kernel_radius_px: float
    locate: Locate
    off_image: str
    def __init__(
        self,
        sigma: Optional[float] = ...,
        threshold: Optional[float] = ...,
        polarity: Optional[str] = ...,
        select: Optional[str] = ...,
        sequence: Optional[List[str]] = ...,
        step: Optional[float] = ...,
        max_obliquity_deg: Optional[float] = ...,
        border_mode: Optional[str] = ...,
        border_constant: Optional[float] = ...,
        derivative: Optional[str] = ...,
        kernel_radius_px: Optional[float] = ...,
        locate: Optional[Locate] = ...,
        off_image: Optional[str] = ...,
    ) -> None:
        """`select` is "all" (default), "first", "last", "strongest" or
        "in_order"; "in_order" needs `sequence`, one or two of "rising",
        "falling" and "either", found in scan order, each the strongest edge of
        its polarity after the previous one (equal strength: the earlier edge).
        `derivative` is "dog" (derivative of Gaussian, default),
        "smooth_central" (Gaussian of half-width `kernel_radius_px`, then central
        differences) or "continuous" (the 2-D derivative of Gaussian sampled straight
        from the image at each profile point, as `ProfileSampler` does, with peaks
        refined on that continuous response; a sample whose support leaves the image
        reads 0 and is never evidence). `off_image` is "fill" (default: sample outside the image with
        `border_mode` and measure) or "reject" (raise `MeasureRejected("off_image")`
        whenever any sample lies outside the image). The string fields accept only
        these names, here and on assignment; anything else raises `ValueError`."""
        ...

class BeadCaliper:
    """The caliper one stage of a `BeadTracker` measures with. The default is the
    tracking stage's (`max_offset` 15 px, `half_width` 2 px); `BeadConfig()` measures
    with a stricter one. Every strip keeps all edges of both polarities. The string
    fields take the names `MeasureConfig`'s do; `locate` may not be
    `Locate.midpoint_crossing()`."""

    max_offset: float
    half_width: float
    threshold: float
    locate: Locate
    max_obliquity_deg: float
    sigma: float
    step: float
    border_mode: str
    border_constant: float
    derivative: str
    kernel_radius_px: float
    off_image: str
    def __init__(
        self,
        max_offset: Optional[float] = ...,
        half_width: Optional[float] = ...,
        threshold: Optional[float] = ...,
        locate: Optional[Locate] = ...,
        max_obliquity_deg: Optional[float] = ...,
        sigma: Optional[float] = ...,
        step: Optional[float] = ...,
        border_mode: Optional[str] = ...,
        border_constant: Optional[float] = ...,
        derivative: Optional[str] = ...,
        kernel_radius_px: Optional[float] = ...,
        off_image: Optional[str] = ...,
    ) -> None: ...
    def to_measure_config(self) -> MeasureConfig:
        """The `MeasureConfig` each strip of this stage measures with: every edge
        (`select="all"`) of either polarity (`polarity="any"`)."""
        ...

class BeadTuning:
    """How hard a `BeadTracker` works and how stiff its corrections are. `loss` is
    "none", "huber" (default, `loss_scale` 1 px) or "tukey", applied by `irls_iters`
    reweighted solves after a least-squares one. Corrections shorter than about
    `2*pi*bending_px` are suppressed in one pass and decay over passes. `passes` and
    `irls_iters` must be at least 1, or the config raises `ValueError` when used."""

    passes: int
    tol: float
    damping: float
    tension_px: float
    bending_px: float
    loss: str
    loss_scale: float
    irls_iters: int
    tangent_window_px: float
    min_support: float
    def __init__(
        self,
        passes: Optional[int] = ...,
        tol: Optional[float] = ...,
        damping: Optional[float] = ...,
        tension_px: Optional[float] = ...,
        bending_px: Optional[float] = ...,
        loss: Optional[str] = ...,
        loss_scale: Optional[float] = ...,
        irls_iters: Optional[int] = ...,
        tangent_window_px: Optional[float] = ...,
        min_support: Optional[float] = ...,
    ) -> None: ...

class BeadCoupling:
    """The costs of a `BeadTracker`'s coupled pairing: set `BeadConfig.pairing` to one
    to choose both walls at every station together, as one exact path along the curve,
    with states for one visible wall and for absence. `saturation` and `absent_level`
    are derivative responses in input units per px; the stiffnesses, `switch_cost` and
    `offset_prior` are dimensionless; the slopes are px per px of curve; `bin_px` and
    `margin_tol_px` are px; `margin_quantile` is in (0, 1]."""

    saturation: float
    absent_level: float
    wall_stiffness: float
    width_stiffness: float
    max_wall_slope: float
    max_width_slope: float
    switch_cost: float
    offset_prior: float
    bin_px: float
    margin_tol_px: float
    margin_quantile: float
    def __init__(
        self,
        saturation: Optional[float] = ...,
        absent_level: Optional[float] = ...,
        wall_stiffness: Optional[float] = ...,
        width_stiffness: Optional[float] = ...,
        max_wall_slope: Optional[float] = ...,
        max_width_slope: Optional[float] = ...,
        switch_cost: Optional[float] = ...,
        offset_prior: Optional[float] = ...,
        bin_px: Optional[float] = ...,
        margin_tol_px: Optional[float] = ...,
        margin_quantile: Optional[float] = ...,
    ) -> None: ...

class BeadCapTuning:
    """The search grid and the smoothness of a bead end's rim. `rays` is the number of
    rays over the half turn, at least 3; `step_px` the radial step in px; `stiffness` the
    dimensionless cost of bending the rim; `max_slope` the steepest radius change, in px
    per px of arc."""

    rays: int
    step_px: float
    stiffness: float
    max_slope: float
    def __init__(
        self,
        rays: Optional[int] = ...,
        step_px: Optional[float] = ...,
        stiffness: Optional[float] = ...,
        max_slope: Optional[float] = ...,
    ) -> None: ...

class BeadCapConfig:
    """How a bead's end is measured: set `BeadConfig.ends` to one, or pass one to
    `BeadCapper`. The rim is searched over rays from the middle of the chord between the
    walls' last points, out to `reach` half chords, for the edge from bead to background.
    `sigma` is the derivative's scale in px; `saturation` the edge response, in input
    units per px, at which evidence reaches half its full weight; `min_evidence` in
    [0, 1) and `min_coverage` in (0, 1] decide when the rim is measured. `tuning` is a
    copy: assign a whole new value to change it."""

    sigma: float
    saturation: float
    reach: float
    min_evidence: float
    min_coverage: float
    tuning: BeadCapTuning
    def __init__(
        self,
        sigma: Optional[float] = ...,
        saturation: Optional[float] = ...,
        reach: Optional[float] = ...,
        min_evidence: Optional[float] = ...,
        min_coverage: Optional[float] = ...,
        tuning: Optional[BeadCapTuning] = ...,
    ) -> None: ...

class BeadConfig:
    """What a `BeadTracker` tracks and measures. `polarity` is "light" (default) or
    "dark". `clearance` and `min_margin` are off when `None`. `track`, `measure` and
    `tuning` are copies: assign a whole new value to change one. `pairing` is `None`
    (each station's pair chosen on its own) or a `BeadCoupling` (both walls along the
    whole curve at once); coupled pairing needs `min_margin` to be `None` and reads
    `clearance` as a cost. `ends` is `None` (default: the ends are not measured) or a
    `BeadCapConfig`, which measures the rim of each end into `TrackedBead.ends`."""

    polarity: str
    min_width: float
    max_width: float
    spacing: float
    clearance: Optional[float]
    min_margin: Optional[float]
    track: BeadCaliper
    measure: BeadCaliper
    tuning: BeadTuning
    pairing: Optional[BeadCoupling]
    ends: Optional[BeadCapConfig]
    def __init__(
        self,
        polarity: Optional[str] = ...,
        min_width: Optional[float] = ...,
        max_width: Optional[float] = ...,
        spacing: Optional[float] = ...,
        clearance: Optional[float] = ...,
        min_margin: Optional[float] = ...,
        track: Optional[BeadCaliper] = ...,
        measure: Optional[BeadCaliper] = ...,
        tuning: Optional[BeadTuning] = ...,
        pairing: Optional[BeadCoupling] = ...,
        ends: Optional[BeadCapConfig] = ...,
    ) -> None: ...

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

class Edgel:
    x: float
    y: float
    nx: float
    ny: float
    strength: float

class LineSegment:
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    nfa: float
    angle: float
    length: float

class Circle:
    cx: float
    cy: float
    r: float
    rms: float
    max_dev: float
    n_used: int

class Ellipse:
    cx: float
    cy: float
    a: float
    b: float
    angle: float
    rms: float
    max_dev: float
    n_used: int

class Line:
    px: float
    py: float
    dx: float
    dy: float
    rms: float
    max_dev: float
    n_used: int

class PoseFit:
    """A rigid or similarity transform fitted to point pairs: `dst ≈ T · src`.

    `tx`, `ty`, `rms` and `max_dev` are in the units of the points. `scale` is 1.0
    for a rigid fit. `covariance` is (3, 3) over `(angle, tx, ty)` for a rigid fit
    and (4, 4) over `(angle, tx, ty, ln scale)` for a similarity; it is `None` for
    a similarity fitted to two pairs."""

    @property
    def angle(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def tx(self) -> float: ...
    @property
    def ty(self) -> float: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def inliers(self) -> npt.NDArray[np.uint32]: ...
    @property
    def covariance(self) -> Optional[npt.NDArray[np.float64]]: ...
    def point_covariance(self, x: float, y: float) -> Optional[npt.NDArray[np.float64]]:
        """(2, 2) covariance of the mapped point `T · (x, y)`."""

    def matrix(self) -> List[List[float]]:
        """The transform as a 3×3 homogeneous matrix."""

class ShapeMatch:
    x: float
    y: float
    angle: float
    scale: float
    score: float
    support: int
    level: int
    def matrix(self, origin: Tuple[float, float]) -> List[List[float]]: ...
    def model_frame_map(self, spec: CropSpec) -> Map: ...
    def model_frame_pose(self, spec: CropSpec) -> List[List[float]]: ...

class ComponentStats:
    label: int
    pixel_count: int
    cx: float
    cy: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float

class MinAreaRect:
    cx: float
    cy: float
    width: float
    height: float
    angle: float
    corners: List[Tuple[float, float]]

class BoundaryLoop:
    label: int
    kind: str  # "outer" or "hole"
    parent: Optional[int]
    points: PointsF32
    on_border: npt.NDArray[np.bool_]
    clipped: bool
    signed_area: float

class IsoContour:
    points: PointsF32
    closed: bool

class BlobFeatures:
    label: int
    pixel_count: int
    cx: float
    cy: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    mu20: float
    mu11: float
    mu02: float
    orientation: float
    semi_major: float
    semi_minor: float
    elongation: float
    perimeter: float
    circularity: float
    convex_hull: List[Tuple[float, float]]
    convex_area: float
    solidity: float
    min_area_rect: MinAreaRect
    rectangularity: float

class MeasureEdge:
    """One caliper edge. `t` is the position along the scan, in pixels: the
    distance from `start` for a strip, the signed distance from the centre for
    rect and radial calipers, the arc length from `angle_start` for an arc."""

    x: float
    y: float
    t: float
    amplitude: float
    polarity: str

class MeasurePair:
    first: MeasureEdge
    second: MeasureEdge
    cx: float
    cy: float
    width: float

class CorrMatch:
    """One `corr.find`/`find_topk` match. Not `ShapeMatch`: `score` is a raw
    correlation coefficient, not `1 - occluded_fraction`, and there is no
    scale."""

    x: float
    y: float
    angle: float
    score: float

class Displacement:
    """`corr.displacement` result: `(dx, dy)` in pixels plus the stage-1
    (ZNCC) score — Lucas-Kanade refines the shift only, it has no score of
    its own."""

    dx: float
    dy: float
    score: float

class ScaleEstimate:
    """One `estimate_scale_*` answer. `score`'s meaning differs between
    estimators (a fill-fraction diagnostic for moments, a ZNCC correlation
    score for log-polar) -- see each function's own docs, not this class."""

    scale: float
    angle: Optional[float]
    score: float

# ---------------------------------------------------------------------------
# measure / metrology
# ---------------------------------------------------------------------------

class MetrologyShape:
    kind: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    center: Tuple[float, float]
    radius: float
    arc: Optional[Tuple[float, float]]
    @staticmethod
    def line(a: Tuple[float, float], b: Tuple[float, float]) -> MetrologyShape: ...
    @staticmethod
    def circle(
        center: Tuple[float, float],
        radius: float,
        arc: Optional[Tuple[float, float]] = ...,
    ) -> MetrologyShape: ...

class MetrologyObject:
    shape: MetrologyShape
    n_calipers: int
    caliper_len: float
    caliper_width: float
    measure: MeasureConfig
    fit: FitConfig
    def __init__(
        self,
        shape: MetrologyShape,
        n_calipers: Optional[int] = ...,
        caliper_len: Optional[float] = ...,
        caliper_width: Optional[float] = ...,
        measure: Optional[MeasureConfig] = ...,
        fit: Optional[FitConfig] = ...,
    ) -> None: ...

class MetrologyResult:
    kind: str
    line: Optional[Line]
    circle: Optional[Circle]
    rms: float
    max_dev: float
    n_used: int
    hits: List[MeasureEdge]

class MetrologyError:
    message: str

class CaliperPlacement:
    """Where one caliper of a `MetrologyModel` sits at a fixture pose, without
    measuring — see `MetrologyModel.layout`. `kind` is `"rect"` or `"radial"`;
    `radius` is set only for `"radial"` placements, where `center` is the
    *circle's* own centre (not the caliper's position on the circle)."""

    object_index: int
    caliper_index: int
    kind: str
    center: Tuple[float, float]
    angle: float
    half_len: float
    half_width: float
    radius: Optional[float]

class MetrologyModel:
    def __init__(self) -> None: ...
    def add(self, object: MetrologyObject) -> int: ...
    @property
    def num_objects(self) -> int: ...
    def apply(
        self,
        image: ImageAny,
        x: float,
        y: float,
        angle: float = ...,
        scale: float = ...,
        origin: Tuple[float, float] = ...,
    ) -> List[Union[MetrologyResult, MetrologyError]]: ...
    def layout(
        self,
        x: float,
        y: float,
        angle: float = ...,
        scale: float = ...,
        origin: Tuple[float, float] = ...,
    ) -> List[CaliperPlacement]: ...
    def explain(
        self,
        image: ImageAny,
        x: float,
        y: float,
        angle: float = ...,
        scale: float = ...,
        origin: Tuple[float, float] = ...,
    ) -> List[ObjectTrace]:
        """`apply` and `Caliper.explain` in one pass: per object, what `apply`
        returns plus every caliper's placement and trace."""
        ...

class ObjectTrace:
    """One object of a `MetrologyModel`, measured and explained. `result` is
    what `apply` returns for it; `calipers` holds one `CaliperDiagnostics` per
    caliper, in caliper order."""

    object_index: int
    result: Union[MetrologyResult, MetrologyError]
    calipers: List[CaliperDiagnostics]

class CaliperDiagnostics:
    """One caliper of an `ObjectTrace`: where it sat (`placement`, as `layout`
    reports it) and what it computed (`trace`). The caliper hit when
    `trace.edges` is not empty, and its first edge is the one the fit used."""

    placement: CaliperPlacement
    trace: CaliperTrace

class Caliper:
    """A reusable caliper. Construct with `rect`, `arc`, `radial` or `strip`;
    `move_to_rect`, `move_to_arc`, `move_to_radial` and `move_to_strip`
    reposition it, keeping its config and scratch buffers."""

    @staticmethod
    def rect(
        center: Tuple[float, float],
        angle: float,
        half_len: float,
        half_width: float,
        config: Optional[MeasureConfig] = ...,
    ) -> Caliper: ...
    @staticmethod
    def arc(
        center: Tuple[float, float],
        radius: float,
        angle_start: float,
        angle_extent: float,
        half_width: float,
        config: Optional[MeasureConfig] = ...,
    ) -> Caliper: ...
    @staticmethod
    def radial(
        center: Tuple[float, float],
        radius: float,
        angle: float,
        half_len: float,
        half_width: float,
        config: Optional[MeasureConfig] = ...,
    ) -> Caliper: ...
    @staticmethod
    def strip(
        start: Tuple[float, float],
        end: Tuple[float, float],
        half_width: float = ...,
        samples: Optional[int] = ...,
        across: Optional[int] = ...,
        config: Optional[MeasureConfig] = ...,
    ) -> Caliper:
        """A strip from `start` to `end`. `samples` points along it include both
        endpoints; `across` lines are spread evenly over `+-half_width`. `None`
        follows the config's `step` along and about one line per pixel across.
        An edge's `t` is its distance from `start`."""
        ...
    def move_to_rect(
        self,
        center: Tuple[float, float],
        angle: float,
        half_len: float,
        half_width: float,
    ) -> None: ...
    def move_to_arc(
        self,
        center: Tuple[float, float],
        radius: float,
        angle_start: float,
        angle_extent: float,
        half_width: float,
    ) -> None: ...
    def move_to_radial(
        self,
        center: Tuple[float, float],
        radius: float,
        angle: float,
        half_len: float,
        half_width: float,
    ) -> None: ...
    def move_to_strip(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        half_width: float = ...,
        samples: Optional[int] = ...,
        across: Optional[int] = ...,
    ) -> None: ...
    def measure(self, img: ImageAny) -> List[MeasureEdge]: ...
    def measure_pairs(self, img: ImageAny) -> List[MeasurePair]: ...
    def profile(self) -> List[float]: ...
    def levels(self) -> List[LevelEdge]:
        """The level crossings behind the last `measure` call's edges (none for
        `Locate.gradient_peak`); `x` is in profile samples."""
        ...
    def spacing(self) -> float:
        """Distance between profile samples, in pixels: the scan's extent divided
        by `samples - 1`, which differs from the config's `step` whenever the
        extent is not a whole number of steps. Index `x` of the profile (a
        `LevelEdge.x`) sits `x * spacing` from the first sample."""
        ...
    def explain(self, img: ImageAny) -> CaliperTrace:
        """Measure and keep every intermediate. Never raises `MeasureRejected`:
        a rejection is the trace's `reject`."""
        ...

class CaliperTrace:
    """Everything one caliper measurement computed. `edges` and `reject` are
    exactly what `measure` returns or raises; `spacing` is what
    `Caliper.spacing()` reports."""

    spacing: float
    samples: int
    across: int
    threshold: float
    profile: npt.NDArray[np.float32]
    smoothed: npt.NDArray[np.float32]
    response: npt.NDArray[np.float32]
    candidates: List[MeasureEdge]
    levels: List[LevelEdge]
    edges: List[MeasureEdge]
    reject: Optional[str]

class LevelEdge:
    """An edge located as a level crossing."""

    x: float
    before: float
    after: float
    level: float
    iterations: int

class MeasureRejected(Exception):
    """Raised by `Caliper.measure`; `args[0]` is one of `"profile_too_short"`,
    `"no_edge"`, `"wrong_polarity"`, `"too_oblique"`, `"off_image"`,
    `"incomplete_sequence"`, `"low_contrast"`, `"no_crossing"`."""

class BeadCapRejected(Exception):
    """Raised by `BeadCapper.measure` when the end was not measured; `args[0]` is one
    of `"geometry"` (the walls or the heading are degenerate), `"unobserved"` (too few
    rays observed), `"weak"` (too little evidence along the rim) or `"open"` (no end
    closes the walls within the search)."""

class BeadCap:
    """A measured bead end's rim. `rim` is (K, 2), one point per ray, from the wall on
    the -n side round the end to the wall on the +n side, starting and ending on the
    walls' points; `rim_evidence` is each point's evidence in (-1, 1), NaN where the
    point was not observed. `extent` counts only the points with evidence. `center` is the middle of
    the chord between the walls' last points and `outward` the unit direction the end
    faces; `half_chord` and `extent` (how far the rim reaches past the chord along
    `outward`) are in px; `evidence` is the mean over the observed points and `coverage`
    the fraction of points observed."""

    rim: npt.NDArray[np.float32]
    rim_evidence: npt.NDArray[np.float32]
    center: Tuple[float, float]
    outward: Tuple[float, float]
    half_chord: float
    extent: float
    evidence: float
    coverage: float

class BeadEnd:
    """One end of a tracked bead. `station` indexes the tracked bead's arrays at the
    station whose walls the rim starts from (`None` without walls). `cap` is the measured
    rim, or `None` with `reject` naming why: "no_walls", "geometry", "unobserved",
    "weak" or "open". The outline at this end is the walls up to `station`, then the
    rim; the stations beyond it, noise pairs past the end included, stay in the arrays."""

    station: Optional[int]
    cap: Optional[BeadCap]
    reject: Optional[str]

class BeadEnds:
    """Both ends of a tracked bead: `start` at the prior's first point, `end` at its
    last."""

    start: BeadEnd
    end: BeadEnd

class BeadSolve:
    """One pass's solve and the correction it applied. Lengths are in px;
    `step_scale` is the fraction of the solved correction applied, below 1 when the
    full step would fold the curve; `irls_iters` counts the reweighted solves after the
    least-squares one."""

    correction_rms: float
    correction_max: float
    residual_rms: float
    residual_max: float
    step_scale: float
    irls_iters: int

class BeadPass:
    """One tracking pass. `longest_gap` is in px; `solve` is `None` when the pass
    found too few pairs to solve and left the curve where it was. With coupled
    pairing, `path_margin` is the pass's whole-call margin (the first pass's window is
    the prior's, so its margin flags a competing line; later passes do not compute
    it) and `path_evidence` the path's mean gain per px over absence; both are `None`
    with per-station pairing."""

    n_valid: int
    support: float
    longest_gap: float
    solve: Optional[BeadSolve]
    rejects: Dict[str, int]
    path_margin: Optional[float]
    path_evidence: Optional[float]

class TrackedBead:
    """A tracked bead, one array row per station of the refined curve. `centerline`
    is the next call's prior as it stands. `offset`, `width`, `confidence`, `center`,
    `first` and `second` (the edges on the -n and +n sides) come from the final stage
    and are NaN where it rejected; `reject` names the reason there. The statistics are
    `None` without a hit. `stop` is "converged" (the last solved correction was below
    `tol` and applied in full), "pass_limit" or "too_few_valid"; it says the loop
    stopped, while `center_rms` and `center_max_dev` say whether the curve sits on the
    bead. `rejects` counts the final stage's rejections by reason, in a fixed order.
    With coupled pairing, `margin` is each station's max-marginal margin (NaN where the
    path found no wall), `wall` the one wall of a "one_sided" station (NaN elsewhere)
    and `wall_side` its side, "first" or "second"; `path_margin` and `path_evidence`
    score the final stage's path. With per-station pairing they are NaN and `None`."""

    centerline: npt.NDArray[np.float32]
    spacing: float
    normals: npt.NDArray[np.float32]
    offset: npt.NDArray[np.float32]
    width: npt.NDArray[np.float32]
    confidence: npt.NDArray[np.float32]
    center: npt.NDArray[np.float32]
    first: npt.NDArray[np.float32]
    second: npt.NDArray[np.float32]
    reject: List[Optional[str]]
    margin: npt.NDArray[np.float32]
    wall: npt.NDArray[np.float32]
    wall_side: List[Optional[str]]
    path_margin: Optional[float]
    path_evidence: Optional[float]
    support: float
    longest_gap: float
    n_used: int
    center_rms: Optional[float]
    center_max_dev: Optional[float]
    width_mean: Optional[float]
    width_std: Optional[float]
    width_min: Optional[float]
    width_max: Optional[float]
    rejects: Dict[str, int]
    stop: str
    passes: List[BeadPass]
    ends: Optional[BeadEnds]

class EdgeCaliper:
    """The strip caliper an `EdgeTracker` measures each station with. `derivative`
    is "dog", "smooth_central" or "continuous" (default); `border_mode` is "clamp",
    "reflect101" or "constant"; `off_image` is "fill" or "reject"."""

    half_width: float
    threshold: float
    max_obliquity_deg: float
    sigma: float
    step: float
    border_mode: str
    border_constant: float
    derivative: str
    kernel_radius_px: float
    off_image: str
    def __init__(
        self,
        half_width: Optional[float] = ...,
        threshold: Optional[float] = ...,
        max_obliquity_deg: Optional[float] = ...,
        sigma: Optional[float] = ...,
        step: Optional[float] = ...,
        border_mode: Optional[str] = ...,
        border_constant: Optional[float] = ...,
        derivative: Optional[str] = ...,
        kernel_radius_px: Optional[float] = ...,
        off_image: Optional[str] = ...,
    ) -> None: ...

class EdgeExpectation:
    """Where along the normal an `EdgeTracker` expects its edge: `offset` from the
    prior along +n and the scoring `width`, px; `weight` is the largest penalty, in
    units of a saturated edge's score."""

    offset: float
    width: float
    weight: float
    def __init__(
        self,
        offset: Optional[float] = ...,
        width: Optional[float] = ...,
        weight: Optional[float] = ...,
    ) -> None: ...

class EdgeCoupling:
    """The costs of an `EdgeTracker`'s coupled selection. `absent_level` is a
    derivative response per px; `max_slope` is px of offset per px of curve;
    `bin_px` is the offset grid."""

    absent_level: float
    stiffness: float
    max_slope: float
    switch_cost: float
    bin_px: float
    def __init__(
        self,
        absent_level: Optional[float] = ...,
        stiffness: Optional[float] = ...,
        max_slope: Optional[float] = ...,
        switch_cost: Optional[float] = ...,
        bin_px: Optional[float] = ...,
    ) -> None: ...

class EdgeTrackTuning:
    """How an `EdgeTracker` smooths and when it rejects a run. `loss` is "none",
    "huber" or "tukey" with `loss_scale` in px; `max_gap` is px or `None`."""

    tension_px: float
    bending_px: float
    loss: str
    loss_scale: float
    irls_iters: int
    tangent_window_px: float
    min_support: float
    max_gap: Optional[float]
    margin_tol_px: float
    def __init__(
        self,
        tension_px: Optional[float] = ...,
        bending_px: Optional[float] = ...,
        loss: Optional[str] = ...,
        loss_scale: Optional[float] = ...,
        irls_iters: Optional[int] = ...,
        tangent_window_px: Optional[float] = ...,
        min_support: Optional[float] = ...,
        max_gap: Optional[float] = ...,
        margin_tol_px: Optional[float] = ...,
    ) -> None: ...

class EdgeTrackConfig:
    """What an `EdgeTracker` follows and how. `polarity` is required: "rising",
    "falling" or "any" along each scan from -n to +n (with "any" on a thin bar the
    wall followed is arbitrary). `selection` is "coupled" (default, with
    `coupling`'s costs) or "independent". `expected` defaults to an
    `EdgeExpectation` on the prior; `None` removes it, and with it what keeps a
    parallel edge from taking the curve."""

    polarity: str
    spacing: float
    max_offset: float
    caliper: EdgeCaliper
    saturation: float
    expected: Optional[EdgeExpectation]
    selection: str
    coupling: EdgeCoupling
    tuning: EdgeTrackTuning
    def __init__(
        self,
        polarity: str,
        spacing: Optional[float] = ...,
        max_offset: Optional[float] = ...,
        caliper: Optional[EdgeCaliper] = ...,
        saturation: Optional[float] = ...,
        expected: Optional[EdgeExpectation] = ...,
        selection: Optional[str] = ...,
        coupling: Optional[EdgeCoupling] = ...,
        tuning: Optional[EdgeTrackTuning] = ...,
    ) -> None: ...

class TrackedEdge:
    """A tracked edge, as arrays with one entry per station. `curve` is the refined
    curve, bridged across stations without an observation; `closed` says whether its
    last point joins its first. `edge`, `offset`,
    `strength`, `residual` and `weight` are the native observations, NaN where
    `observed` is False; `station_reject` names the reason there. `margins` is
    finite, or NaN where there is no observation or no competing answer. `reject` is `None`, "too_few_observed" or
    "gap_too_long"."""

    curve: PointsF32
    closed: bool
    spacing: float
    points: PointsF32
    tangents: PointsF32
    normals: PointsF32
    observed: npt.NDArray[np.bool_]
    edge: PointsF32
    offset: npt.NDArray[np.float32]
    strength: npt.NDArray[np.float32]
    residual: npt.NDArray[np.float32]
    weight: npt.NDArray[np.float32]
    smoothed: npt.NDArray[np.float32]
    margins: npt.NDArray[np.float32]
    station_reject: List[Optional[str]]
    n_observed: int
    support: float
    longest_gap: float
    residual_rms: float
    residual_max: float
    margin: Optional[float]
    irls_iters: int
    rejects: Dict[str, int]
    reject: Optional[str]

class EdgeTrace:
    """An edge tracker's run, explained. `result` is what `track` returns; the rest
    has one entry per station: `windows` (N, 2) of offsets (lo, hi), the strips'
    ends, and each strip's `CaliperTrace`."""

    result: TrackedEdge
    windows: PointsF32
    strip_starts: PointsF32
    strip_ends: PointsF32
    calipers: List[CaliperTrace]

class EdgeTracker:
    """Follows one edge along a prior curve, open or closed. Raises `ValueError` for
    an invalid config."""

    config: EdgeTrackConfig
    def __init__(self, config: EdgeTrackConfig) -> None: ...
    def track(
        self,
        image: ImageAny,
        prior: Union[PointsF32, npt.NDArray[np.float64]],
        mask: Optional[ImageU8] = ...,
        closed: bool = ...,
    ) -> TrackedEdge:
        """Track along `prior`, an (N, 2) polyline: open, or with `closed=True` a loop
        whose last point joins its first, tracked once round with no seam. Zeros of
        `mask`, a uint8 array the image's size, carry no evidence. A missing edge is a result with
        its stations rejected; a bad prior or a mask of another size raises
        `ValueError`. Reject reasons are the caliper's ("no_edge", "off_image", ...),
        "masked", "offset" or "absent"."""
        ...
    def explain(
        self,
        image: ImageAny,
        prior: Union[PointsF32, npt.NDArray[np.float64]],
        mask: Optional[ImageU8] = ...,
        closed: bool = ...,
    ) -> EdgeTrace:
        """`track` with every station's evidence kept."""
        ...

class BeadTracker:
    """Tracks a bead along a prior curve and measures its position and width along the
    refined curve. Raises `ValueError` for an invalid config."""

    config: BeadConfig
    def __init__(self, config: Optional[BeadConfig] = ...) -> None: ...
    def track(
        self, image: ImageAny, prior: Union[PointsF32, npt.NDArray[np.float64]],
        *, mask: Optional[ImageU8] = ...,
    ) -> TrackedBead:
        """Track from `prior`, an (N, 2) float32 or float64 polyline in any memory
        layout. A same-sized uint8 mask excludes zeros and requires continuous
        derivatives in both stages. A missing bead is a result
        with every station rejected; a prior with fewer than two points, a non-finite
        point or no length raises `ValueError`. Reject reasons are the caliper's
        (`"no_edge"`, `"off_image"`, ...) or the pair gates' (`"no_pair"`, `"width"`,
        `"offset"`, `"clearance"`, `"ambiguous"`), and with coupled pairing the path's
        (`"absent"`, `"one_sided"`)."""
        ...
    def explain(
        self, image: ImageAny, prior: Union[PointsF32, npt.NDArray[np.float64]],
        *, mask: Optional[ImageU8] = ...,
    ) -> BeadTrace:
        """`track` with every station's evidence kept: `result` is what `track`
        returns for the same arguments. A rejected station is part of the trace,
        never an exception; a bad prior raises `ValueError` as in `track`."""
        ...

class BeadCapper:
    """Measures one end of a bead from its walls' last points. Raises `ValueError` for
    an invalid config."""

    config: BeadCapConfig
    def __init__(self, config: Optional[BeadCapConfig] = ...) -> None: ...
    def measure(
        self,
        image: ImageAny,
        walls: Tuple[Tuple[float, float], Tuple[float, float]],
        heading: Tuple[float, float],
        polarity: str = ...,
        mask: Optional[ImageU8] = ...,
    ) -> BeadCap:
        """Measure the end whose last wall points are `walls` (-n side, then +n side),
        heading towards the end along `heading`. `polarity` is "light" (default) or
        "dark"; the mask's zeros carry no evidence. Raises `BeadCapRejected` when the end
        was not measured."""
        ...

class BeadTrace:
    """A bead tracker's run, explained. `result` is what `track` returns;
    `passes` has one `BeadPassTrace` per tracking pass, parallel to
    `result.passes`; `measure` has one `BeadStationTrace` per station of the
    final stage, parallel to `result`'s arrays. `start_cap` and `end_cap` explain
    each measured end, `None` when the ends are off or the end had no walls."""

    result: TrackedBead
    passes: List[BeadPassTrace]
    measure: List[BeadStationTrace]
    start_cap: Optional[BeadCapTrace]
    end_cap: Optional[BeadCapTrace]

class BeadCapTrace:
    """One end's measurement, explained. `station` is the end station; `center`,
    `outward` and `half_chord` the rays' frame. `radii` holds the search radii in px;
    `response` is (rays, len(radii)), each ray's edge response at each radius (bead to
    background positive), and `evidence` the same shape, whether each sample counted.
    `cap` and `reject` are the end's result. With degenerate walls the frame is zero and
    the arrays are empty."""

    station: int
    center: Tuple[float, float]
    outward: Tuple[float, float]
    half_chord: float
    rays: int
    radii: npt.NDArray[np.float32]
    response: npt.NDArray[np.float32]
    evidence: npt.NDArray[np.bool_]
    cap: Optional[BeadCap]
    reject: Optional[str]

class BeadPassTrace:
    """One tracking pass, one array row or list entry per station, as the pass
    measured it, before it moved it. `points`, `tangents`, `normals`,
    `strip_starts` and `strip_ends` are (N, 2) `(x, y)`; `windows` is (N, 2) of
    `(lo, hi)`, the offsets in px along the normal that a pair's midpoint had to
    fall in. `observed` is each station's pair offset, NaN where it was
    rejected; `weights` is the weight each observation carried in the pass's
    last solve, 0 at a rejected station; `corrections` is the correction the
    pass applied, in px along the normal. `reject` names each rejection (`None`
    at a hit), and `calipers` holds each strip's `CaliperTrace`. `margins` is the
    coupled path's margin at each station, NaN where it found no wall, in the passes
    after the first, or with per-station pairing."""

    points: npt.NDArray[np.float32]
    tangents: npt.NDArray[np.float32]
    normals: npt.NDArray[np.float32]
    windows: npt.NDArray[np.float32]
    strip_starts: npt.NDArray[np.float32]
    strip_ends: npt.NDArray[np.float32]
    observed: npt.NDArray[np.float32]
    weights: npt.NDArray[np.float32]
    corrections: npt.NDArray[np.float32]
    reject: List[Optional[str]]
    calipers: List[CaliperTrace]
    margins: npt.NDArray[np.float32]

class BeadStationTrace:
    """One station of the final stage, explained. Points and directions are
    `(x, y)`; the strip scans from `strip_start`, its -n end, to `strip_end`;
    `window` is `(lo, hi)` in px along the normal. `caliper` is everything the
    strip's caliper computed. At a hit `pair`, `offset` and `confidence`
    describe the bead's pair and `reject` is `None`; at a rejection they are
    `None` and `reject` names the reason. With coupled pairing `margin` is the
    path's margin there, and `wall` and `wall_side` the one wall of a
    "one_sided" station; `None` otherwise."""

    point: Tuple[float, float]
    tangent: Tuple[float, float]
    normal: Tuple[float, float]
    window: Tuple[float, float]
    strip_start: Tuple[float, float]
    strip_end: Tuple[float, float]
    caliper: CaliperTrace
    pair: Optional[MeasurePair]
    offset: Optional[float]
    confidence: Optional[float]
    reject: Optional[str]
    margin: Optional[float]
    wall: Optional[Tuple[float, float]]
    wall_side: Optional[str]

# ---------------------------------------------------------------------------
# Detectors, fitters, matchers, segmentation
# ---------------------------------------------------------------------------

class EdgeDetector:
    def __init__(self, config: Optional[EdgeConfig] = ...) -> None: ...
    def detect(self, img: ImageAny) -> List[Edgel]: ...
    def config(self) -> EdgeConfig: ...
    def set_config(self, config: EdgeConfig) -> None: ...

class ProfileSampler:
    """Continuous derivative-of-Gaussian profiles along arbitrary directions.

    At each sample the kernel is a Gaussian of `sigma` px tapered by `(1 - d²/r²)²`
    to zero at `r = 4 sigma`, so the samples are C¹ in position. A sample whose
    support leaves the image or touches a masked pixel is invalid."""

    sigma: float
    def __init__(self, sigma: float = ...) -> None: ...
    def sample(
        self,
        img: ImageAny,
        points: PointsF32,
        normals: PointsF32,
        offsets: npt.NDArray[np.float32],
        mask: Optional[ImageU8] = ...,
    ) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """Sample station `i` at `points[i] + offsets[j] * normals[i]` (normalised).
        Returns `(value, derivative, valid)`, each `(N, M)`: the smoothed intensity,
        its derivative along the normal (input units per pixel) and whether the
        sample is valid; invalid samples read NaN. `mask` is non-zero where pixels
        are valid."""
        ...

class LsdDetector:
    def __init__(self, config: Optional[LsdConfig] = ...) -> None: ...
    def detect(self, img: ImageAny) -> List[LineSegment]: ...
    def config(self) -> LsdConfig: ...
    def set_config(self, config: LsdConfig) -> None: ...

class Fitter:
    def __init__(self, config: Optional[FitConfig] = ...) -> None: ...
    def fit_ellipse(self, pts: PointsF32) -> Optional[Ellipse]: ...
    def fit_circle(self, pts: PointsF32) -> Optional[Circle]: ...
    def fit_line(self, pts: PointsF32) -> Optional[Line]: ...
    def config(self) -> FitConfig: ...
    def set_config(self, config: FitConfig) -> None: ...

class ShapeModel:
    def __init__(
        self,
        image: ImageAny,
        roi: Tuple[float, float, float, float],
        config: Optional[ShapeModelConfig] = ...,
        mask: Optional[ImageU8] = ...,
    ) -> None:
        """Build a model from a reference image and a rectangular ROI.

        `mask`, when given, is a uint8 array the same size as `image`: an edge
        point enters the model only where the mask is non-zero. Use it when the
        part is not rectangular -- the ROI's corners otherwise contribute
        background edges that no instance can match, and each one dilutes the
        score, whose denominator is the model's own point count."""

    @property
    def num_levels(self) -> int: ...
    @property
    def origin(self) -> Tuple[float, float]: ...
    @property
    def point_counts(self) -> List[int]: ...
    def level_info(self, level: int) -> Optional[LevelInfo]:
        """What pyramid level `level` holds -- point count, radius and search
        steps -- or None when `level >= num_levels`. A diagnostic."""

    def reference_points(self) -> List[Tuple[float, float]]: ...
    @property
    def reference_angle(self) -> float:
        """The canonical orientation, radians, the model frame is rotated onto
        relative to the reference image (see ShapeModelConfig.reference_angle)."""

    def model_geometry(self, level: int) -> List[Tuple[float, float, float, float]]:
        """Model points at `level` as `(x, y, dx, dy)` in **model-frame**
        coordinates -- the frame a match's pose consumes, so these are what to
        transform by `ShapeMatch.matrix` to draw a found instance. Every level
        is reported in level-0 units. Empty when `level >= num_levels`."""

    def reference_geometry(self, level: int) -> List[Tuple[float, float, float, float]]:
        """`model_geometry` with `reference_angle` undone -- what to draw over
        the image the model was taught from."""

    def reference_frame_map(self, spec: CropSpec) -> Map:
        """The `dst -> src` map rectifying this model's own reference image
        into the same canonical crop `ShapeMatch.model_frame_map` produces for
        a found instance -- the untouched half of a side-by-side."""

    def save(self, path: str) -> None: ...
    @staticmethod
    def load(path: str) -> ShapeModel: ...
    @property
    def teach_point_count(self) -> int:
        """Points `resample_at` has to work with; 0 for a model loaded from
        a format-3 document (predating that stored data)."""

    def resample_at(self, s: float) -> ShapeModel:
        """Rebuild this model with every point resampled at scale `s`
        (estimate-then-verify). The result's own scale_range is
        a narrow band around 1.0 -- search that, and multiply a found
        match's own `scale` by `s` to recover scale relative to *this*
        model. Raises ValueError if `s` is not finite/positive, or this
        model has no stored teach data."""

class FilterWorkspace:
    """Reusable scratch workspace for linear, rank, and grayscale morphology filters across frames."""
    def __init__(self) -> None: ...
    def box_mean(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def binomial(self, img: ImageU8, order: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def gaussian(
        self, img: ImageAny, sigma: float, border: str = ..., value: float = ...
    ) -> npt.NDArray[np.float32]: ...
    def median(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def erode_gray(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def dilate_gray(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def open_gray(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def close_gray(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def morph_gradient(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def top_hat(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...
    def black_hat(self, img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8: ...

class ShapeMatcher:
    def __init__(self, config: Optional[ShapeSearchConfig] = ...) -> None: ...
    def find(self, image: ImageAny, model: ShapeModel) -> List[ShapeMatch]: ...
    @property
    def truncated(self) -> bool: ...
    @property
    def config(self) -> ShapeSearchConfig: ...
    @config.setter
    def config(self, value: ShapeSearchConfig) -> None: ...

class Segmenter:
    def __init__(self) -> None: ...
    def otsu_threshold(self, img: ImageU8) -> int: ...
    def threshold_binary(self, img: ImageU8, threshold: int) -> ImageU8: ...
    def label_components(
        self, img: ImageU8, connectivity: Optional[int] = ...
    ) -> Tuple[npt.NDArray[np.int32], int]: ...
    def component_stats(
        self,
        label_img: npt.NDArray[np.int32],
        n_labels: int,
        min_area: Optional[int] = ...,
    ) -> List[ComponentStats]: ...
    def blob_features(
        self,
        label_img: npt.NDArray[np.int32],
        n_labels: int,
        min_area: int = ...,
    ) -> List[BlobFeatures]: ...
    def adaptive_threshold(
        self, img: ImageU8, radius: int = ..., offset: float = ...
    ) -> ImageU8: ...
    def watershed(
        self, gradient: npt.NDArray[np.float32], markers: List[Tuple[int, int]]
    ) -> npt.NDArray[np.int32]: ...
    def grow_regions(
        self,
        graph: ContourGraph,
        max_gap: float = ...,
        min_area: int = ...,
    ) -> npt.NDArray[np.int32]: ...

class Edge1DConfig:
    sigma: float
    pos_thresh: float
    neg_thresh: float
    refine: str
    centroid_radius: int
    border: str
    border_value: float
    smooth_radius: Optional[int]
    def __init__(
        self,
        sigma: float = ...,
        pos_thresh: float = ...,
        neg_thresh: float = ...,
        refine: str = ...,
        centroid_radius: int = ...,
        border: str = ...,
        border_value: float = ...,
        smooth_radius: Optional[int] = ...,
    ) -> None: ...

class EdgePeak:
    x: float
    idx: int
    value: float
    strength: float
    polarity: str

class Edge1DDetector:
    def __init__(self, sigma: Optional[float] = ...) -> None: ...
    def set_sigma(self, sigma: float) -> None: ...
    def detect(
        self, signal: SignalF32, config: Optional[Edge1DConfig] = ...
    ) -> List[EdgePeak]: ...
    def response(self) -> SignalF32: ...
    def smooth(
        self, signal: SignalF32, config: Optional[Edge1DConfig] = ...
    ) -> SignalF32: ...

class HalfContrastConfig:
    flank_near: float
    flank_far: float
    tol: float
    max_iter: int
    min_contrast: float
    def __init__(
        self,
        flank_near: float = ...,
        flank_far: float = ...,
        tol: float = ...,
        max_iter: int = ...,
        min_contrast: float = ...,
    ) -> None: ...

class LevelCrossing1D:
    def __init__(self) -> None: ...
    def end_levels(self, signal: SignalF32, count: int) -> Tuple[float, float]: ...
    def crossings(
        self, signal: SignalF32, level: float, polarity: str = ...
    ) -> List[float]: ...
    def half_contrast(
        self,
        signal: SignalF32,
        seed: float,
        config: Optional[HalfContrastConfig] = ...,
    ) -> Optional[LevelEdge]: ...

class LaserExtractConfig:
    axis: str
    min_score: float
    min_width: float
    max_width: float
    sigma: float
    coarse: str
    roi_half_width: int
    max_jump_px: float
    max_gap_scans: int
    prior_weight: float
    smoothing_half_window: int
    def __init__(
        self,
        axis: str = ...,
        min_score: float = ...,
        min_width: float = ...,
        max_width: float = ...,
        sigma: float = ...,
        coarse: str = ...,
        roi_half_width: int = ...,
        max_jump_px: float = ...,
        max_gap_scans: int = ...,
        prior_weight: float = ...,
        smoothing_half_window: int = ...,
    ) -> None: ...

class LaserSample:
    scan_i: int
    center: float
    width: float
    score: float
    left: float
    right: float
    valid: bool

class LaserLine:
    @property
    def axis(self) -> str: ...
    @property
    def samples(self) -> List[LaserSample]: ...
    def points(self) -> PointsF32: ...

class LaserExtractor:
    def __init__(self, sigma: Optional[float] = ...) -> None: ...
    def set_sigma(self, sigma: float) -> None: ...
    def extract_line(
        self,
        img: ImageAny,
        config: Optional[LaserExtractConfig] = ...,
        scan_range: Optional[Tuple[int, int]] = ...,
    ) -> LaserLine: ...

class CorrTemplate:
    """Compiled `corr` matching assets for one reference patch (corrmatch's
    pyramid, plus an angle bank when `rotation=True`). `image` must be
    `uint8` — see the `corr` module docs for why."""

    def __init__(
        self,
        image: ImageU8,
        rect: Tuple[float, float, float, float],
        config: Optional[CorrTemplateConfig] = ...,
    ) -> None: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def is_rotated(self) -> bool: ...

class ContourSegmentConfig:
    max_line_dev: float
    max_arc_dev: float
    smooth_sigma: float
    corner_angle_rad: float
    min_segment_points: int
    max_arc_radius: float
    min_arc_sweep_rad: float
    def __init__(
        self,
        max_line_dev: float = ...,
        max_arc_dev: float = ...,
        smooth_sigma: float = ...,
        corner_angle_rad: Optional[float] = ...,
        min_segment_points: int = ...,
        max_arc_radius: float = ...,
        min_arc_sweep_rad: Optional[float] = ...,
    ) -> None: ...

class ContourPrimitive:
    kind: str
    start: Tuple[float, float]
    end: Tuple[float, float]
    rms: float
    max_dev: float
    range: Tuple[int, int]
    line: Optional[Line]
    circle: Optional[Circle]
    start_angle: Optional[float]
    sweep_angle: Optional[float]

class ContourGraph:
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_edges(self) -> int: ...
    @property
    def num_junctions(self) -> int: ...
    def polylines(self) -> List[PointsF32]: ...
    def edge_lengths(self) -> List[float]: ...
    def edge_scores(self) -> List[float]: ...
    def edge_is_loops(self) -> List[bool]: ...
    def segment_primitives(
        self, config: Optional[ContourSegmentConfig] = ...
    ) -> List[List[ContourPrimitive]]: ...

# A (3, 3) float32 homogeneous matrix, row-major (numpy's default layout).
Matrix3x3 = npt.NDArray[np.float32]

class Map:
    """A precomputed `dst -> src` coordinate map: build once with `affine`,
    `projective` or `polar`, then call `apply`/`apply_with_mask` per frame.
    Every builder states the mapping from a destination pixel to the source
    coordinate it samples — see the Rust `warp` module docs for the
    dst -> src convention and how to invert a forward transform."""

    @staticmethod
    def affine(w: int, h: int, matrix: Matrix3x3) -> Map: ...
    @staticmethod
    def projective(w: int, h: int, matrix: Matrix3x3) -> Map: ...
    @staticmethod
    def polar(
        center: Tuple[float, float],
        r: Tuple[float, float],
        phi: Tuple[float, float],
        w: int,
        h: int,
    ) -> Map: ...
    @staticmethod
    def log_polar(
        center: Tuple[float, float],
        r: Tuple[float, float],
        phi: Tuple[float, float],
        w: int,
        h: int,
    ) -> Map:
        """Log-polar unwrap: `x` sweeps `phi` linearly, `y` sweeps `r`
        logarithmically -- a uniform scale change becomes a constant shift
        along `y` (Fourier-Mellin, no FFT; see `estimate_scale_logpolar`).
        `r[0]` must be > 0 and < `r[1]`."""

    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def apply(
        self,
        img: ImageAny,
        interp: str = ...,
        border_mode: str = ...,
        border_constant: float = ...,
    ) -> ImageAny: ...
    def apply_with_mask(
        self,
        img: ImageAny,
        interp: str = ...,
        border_mode: str = ...,
        border_constant: float = ...,
    ) -> Tuple[ImageAny, ImageU8]: ...

# ---------------------------------------------------------------------------
# metric: the calibration bridge
# ---------------------------------------------------------------------------

# A (4, 4) float64 homogeneous camera-from-reference transform, row-major:
# top-left 3x3 rotation, last column translation in millimetres. `Pose3` has
# no dedicated Python class -- this is the numpy-friendly representation
# every function below takes and returns instead.
Pose3 = npt.NDArray[np.float64]

class PinholeIntrinsics:
    """Pinhole intrinsics, in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    skew: float
    def __init__(self, fx: float, fy: float, cx: float, cy: float, skew: float = ...) -> None: ...

class BrownConrady5:
    """Brown-Conrady 5-parameter radial-tangential distortion."""

    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    def __init__(
        self, k1: float = ..., k2: float = ..., k3: float = ..., p1: float = ..., p2: float = ...
    ) -> None: ...

class CameraModel:
    """A calibrated camera: intrinsics + distortion."""

    intrinsics: PinholeIntrinsics
    distortion: BrownConrady5
    def __init__(
        self, intrinsics: PinholeIntrinsics, distortion: Optional[BrownConrady5] = ...
    ) -> None: ...

class Plane3:
    """An oriented plane in the reference frame: `n . X + d = 0`."""

    n: Tuple[float, float, float]
    d: float
    def __init__(self, n: Tuple[float, float, float], d: float) -> None: ...
    @staticmethod
    def xy() -> Plane3: ...

class PlaneGrid:
    """A metric raster on the reference frame's `z = 0` plane."""

    origin_mm: Tuple[float, float]
    mm_per_px: float
    w: int
    h: int
    def __init__(
        self, origin_mm: Tuple[float, float], mm_per_px: float, w: int, h: int
    ) -> None: ...

def pixel_to_plane(
    camera: CameraModel, pose: Pose3, plane: Plane3, pixels: PointsF32
) -> npt.NDArray[np.float64]:
    """Project `(N, 2)` pixel coordinates onto `plane`, vectorized. Returns
    `(N, 2)` plane-frame `(x_mm, y_mm)`; a pixel whose ray misses the plane
    gets a NaN row rather than raising."""

def plane_grid_map(camera: CameraModel, pose: Pose3, grid: PlaneGrid) -> Map:
    """The runtime bird's-eye `dst -> src` map: destination is `grid` pixel
    coordinates, source is the raw (distorted) camera image."""

def undistort_map(camera: CameraModel, w: int, h: int) -> Map:
    """Build a `dst -> src` undistortion map for a `w x h` image shot by
    `camera`."""

def project_plane_points(
    camera: CameraModel, pose: Pose3, points_mm: PointsF32
) -> npt.NDArray[np.float64]:
    """Project `(N, 2)` reference-frame `z = 0` plane points (`x_mm, y_mm`)
    into `camera`'s raw (distorted) pixel space: `pose * (x_mm, y_mm, 0)`,
    perspective divide, then lens distortion, the forward geometry
    `plane_grid_map` uses, point by point. Returns `(N, 2)` pixel
    coordinates; a point behind the camera (`z <= 0`) gets a NaN row."""

def pixel_to_ray(camera: CameraModel, pixels: PointsF32) -> npt.NDArray[np.float64]:
    """Unit camera-frame rays `(N, 3)` for `(N, 2)` distorted pixels."""

def ray_plane_intersect(
    origin: Tuple[float, float, float],
    dirs: npt.NDArray[np.float32],
    plane: Plane3,
) -> npt.NDArray[np.float64]:
    """Intersect the rays `origin + t * dir` (`t >= 0`, `dirs` `(N, 3)`) with
    `plane`. Returns `(N, 3)` points; a ray parallel to the plane or meeting it
    behind its origin gets a NaN row."""

class LaserPlane:
    """A laser light sheet `n . X + d = 0` in the camera frame, millimetres.
    Construction normalises `n` and turns it to point at the camera
    (`d > 0`); raises `ValueError` for a non-finite or zero normal and for a
    sheet through the camera centre."""

    def __init__(self, n: Tuple[float, float, float], d: float) -> None: ...
    @staticmethod
    def from_point_normal(
        point: Tuple[float, float, float], normal: Tuple[float, float, float]
    ) -> LaserPlane: ...
    @property
    def normal(self) -> Tuple[float, float, float]: ...
    @property
    def offset(self) -> float: ...
    def as_plane3(self) -> Plane3: ...

class LaserProfile:
    """A laser stripe in millimetres: one row per `LaserLine` sample, in
    sample order. Rejected samples have NaN rows and a reason in `reject`."""

    def __len__(self) -> int: ...
    @property
    def scan_i(self) -> npt.NDArray[np.uint64]: ...
    @property
    def xyz(self) -> npt.NDArray[np.float64]: ...
    @property
    def score(self) -> npt.NDArray[np.float64]: ...
    @property
    def width(self) -> npt.NDArray[np.float64]: ...
    @property
    def mm_per_px(self) -> npt.NDArray[np.float64]: ...
    @property
    def reject(self) -> List[Optional[str]]:
        """`None`, `"invalid_sample"`, `"grazing_ray"` or `"behind_camera"`."""
    def points(self) -> npt.NDArray[np.float64]:
        """`(M, 3)` lifted points only, in sample order."""

def laser_line_to_profile(
    camera: CameraModel,
    plane: LaserPlane,
    line: LaserLine,
    pose: Optional[Pose3] = ...,
    min_incidence_deg: float = ...,
) -> LaserProfile:
    """Lift every sample of `line` onto the sheet `plane`. Points are in the
    camera frame, or in the reference frame of `pose` (camera-from-reference,
    `(4, 4)`). `mm_per_px` is millimetres of 3-D displacement per pixel of
    stripe-centre error along the scan direction."""

def load_rig_extrinsics(source: Union[str, bytes]) -> List[Tuple[CameraModel, Pose3]]:
    """Load a calibration-rs `RigExtrinsicsExport` JSON document (file path
    or raw bytes). One `(CameraModel, pose)` pair per camera."""

def load_table_calibration(source: Union[str, bytes]) -> List[Tuple[CameraModel, Pose3]]:
    """Load a `table_calibration` `calibration.json` document (file path or
    raw bytes). One `(CameraModel, pose)` pair per camera, sorted by index."""

# ---------------------------------------------------------------------------
# curve: planar curve geometry
# ---------------------------------------------------------------------------

class CurveFrames:
    """The tangent, normal and signed curvature at every vertex of a `Curve`, one row
    per vertex. Normals are `(-t_y, t_x)`; curvature is positive where the curve turns
    towards its normal, in the inverse of the curve's unit."""

    @property
    def tangents(self) -> PointsF32: ...
    @property
    def normals(self) -> PointsF32: ...
    @property
    def curvature(self) -> npt.NDArray[np.float32]: ...

class CurvePoint:
    """A point of a `Curve` at arc length `s`, with the polyline's own tangent and
    normal there: those of the segment `s` falls in."""

    @property
    def s(self) -> float: ...
    @property
    def point(self) -> Tuple[float, float]: ...
    @property
    def tangent(self) -> Tuple[float, float]: ...
    @property
    def normal(self) -> Tuple[float, float]: ...

class NearestPoint:
    """The point of a `Curve` nearest to a query. `side` is "positive" (the side the
    normal points to), "negative" or "on"; `signed_distance` carries that sign.
    `ambiguous` is set when the curve within the query's tolerance of `distance` is in
    more than one piece, or is the whole curve."""

    @property
    def s(self) -> float: ...
    @property
    def point(self) -> Tuple[float, float]: ...
    @property
    def distance(self) -> float: ...
    @property
    def signed_distance(self) -> float: ...
    @property
    def side(self) -> str: ...
    @property
    def ambiguous(self) -> bool: ...

class OffsetDefect:
    """One invalid stretch of an `OffsetCurve`. `kind` is "fold" (the offset folds back
    where |d·κ| ≥ 1), "self_intersection" (it runs nearer than |d| to another part of
    the curve) or "collapse" (a closed offset with no valid point). `start` and `end`
    are output point indices; `s_start` and `s_end` are source arc lengths, and on a
    closed curve a stretch across the seam ends below where it starts."""

    @property
    def kind(self) -> str: ...
    @property
    def start(self) -> int: ...
    @property
    def end(self) -> int: ...
    @property
    def s_start(self) -> float: ...
    @property
    def s_end(self) -> float: ...

class OffsetCurve:
    """A signed offset of a `Curve`. Every span is tagged valid or invalid, and the
    invalid stretches are listed in `defects`; nothing is removed or repaired. A point
    is valid when no part of the source is nearer to it than |d| (and, with miter
    joins, it is not inside another corner's miter)."""

    @property
    def points(self) -> PointsF32: ...
    @property
    def source_s(self) -> npt.NDArray[np.float32]:
        """Per point, the arc length of the source point it is the offset of."""
    @property
    def valid(self) -> npt.NDArray[np.bool_]:
        """Per span (point `i` to `i + 1`, the last back to 0 when closed)."""
    @property
    def defects(self) -> List[OffsetDefect]: ...
    @property
    def closed(self) -> bool: ...
    def __len__(self) -> int: ...
    def is_valid(self) -> bool: ...
    def valid_pieces(self) -> List[OffsetCurve]:
        """The valid stretches as separate open offsets; a valid closed offset whole."""

class Curve:
    """An ordered run of `(N, 2)` points in a plane, open or closed, in the caller's
    unit: pixels for a curve measured in an image, millimetres on a calibrated plane.
    A closed curve joins its last point to its first, and a last point equal to the
    first is dropped. Raises `ValueError` for fewer than two points (three when
    closed), a non-finite point or a curve without length."""

    def __init__(
        self, points: Union[PointsF32, npt.NDArray[np.float64]], closed: bool = False
    ) -> None: ...
    @property
    def points(self) -> PointsF32: ...
    @property
    def closed(self) -> bool: ...
    @property
    def length(self) -> float: ...
    def __len__(self) -> int: ...
    def arc_lengths(self) -> npt.NDArray[np.float32]:
        """Each vertex's arc length from the first vertex."""
    def resample(self, spacing: float) -> Curve:
        """The curve at about `spacing` along its length: both ends kept when open,
        the first vertex kept and the loop divided evenly when closed."""
    def resample_count(self, count: int) -> Curve:
        """The curve at `count` points uniform along its length."""
    def frames(self, window: float) -> CurveFrames:
        """Tangent, normal and curvature at every vertex. The tangent is the chord
        from arc length `s - window` to `s + window`; curvature is the turn between
        the neighbouring vertices' tangents over the arc length between them."""
    def at(self, s: float) -> Optional[CurvePoint]:
        """The point at arc length `s`. `None` outside `0..length` on an open curve;
        a closed curve wraps."""
    def nearest(self, point: Tuple[float, float], tolerance: float) -> NearestPoint:
        """The nearest point of the curve to `point`. `tolerance` is the distance
        margin that decides `ambiguous`."""
    def signed_area(self) -> Optional[float]:
        """The signed area of a closed curve, positive when the normal points
        inwards; `None` for an open curve."""
    def reversed(self) -> Curve:
        """The same curve run the other way; a closed curve keeps its first vertex."""
    def offset(
        self,
        distance: float,
        join: str = "round",
        max_angle: float = 0.08726646,
        miter_limit: float = 2.0,
    ) -> OffsetCurve:
        """The curve offset by the signed `distance` along its normal, positive towards
        the "positive" side, in the curve's unit. Inner corners are cut; outer ones are
        joined by `join`: "round" (chords turning at most `max_angle` radians) or
        "miter" (bevelled past `miter_limit` times the distance). Offset a pixel curve
        in millimetres after `to_plane`, not before. Raises `ValueError` for a
        non-finite distance or a join setting out of range."""
    def to_plane(self, camera: CameraModel, pose: Pose3, plane: Plane3) -> Curve:
        """This pixel curve mapped point by point onto a calibrated plane, in
        millimetres, so that its frames are metric. Raises `ValueError` when a vertex
        does not map onto the plane."""


# ---------------------------------------------------------------------------
# metric.rig: planar rig substrate poses
# ---------------------------------------------------------------------------

ArrayF64 = npt.NDArray[np.float64]

class MotionNoise:
    """Per-step 1-σ change of the increment, at the rig's lever centre."""
    translation_mm: float
    rotation_rad: float
    def __init__(self, *, translation_mm: float = 0.1, rotation_rad: float = 1e-3) -> None: ...

class RigPoseTuning:
    iterations: int
    tolerance_mm: float
    shift_sigma_floor_px: float
    def __init__(self, *, iterations: int = 20, tolerance_mm: float = 1e-7,
                 shift_sigma_floor_px: float = 0.05) -> None: ...

class RigPoseConfig:
    """`anchor` is the frame-0 substrate→plane `(tx, ty, theta)`; `rotation_hold` is
    `'previous'` or `'zero'`."""
    anchor: tuple[float, float, float]
    huber_k: float
    tukey_c: float | None
    max_closure_px: float | None
    rotation_hold: str
    rotation_prior_sigma_rad: float
    motion_noise: MotionNoise
    tuning: RigPoseTuning
    def __init__(self, *, anchor: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 huber_k: float = 2.0, tukey_c: float | None = 6.0,
                 max_closure_px: float | None = None, rotation_hold: str = "previous",
                 rotation_prior_sigma_rad: float = 1e-3,
                 motion_noise: MotionNoise | None = None,
                 tuning: RigPoseTuning | None = None) -> None: ...

class RigSmootherConfig:
    motion_noise: MotionNoise
    gate_sigma: float | None
    def __init__(self, *, motion_noise: MotionNoise | None = None,
                 gate_sigma: float | None = 5.0) -> None: ...

class RigTrajectory:
    """Per-frame arrays have one row per frame, the anchor first; per-view arrays
    one row per step. NaN marks an absent value."""
    @property
    def poses(self) -> ArrayF64: ...                    # (F, 3) tx, ty, theta
    @property
    def covariances(self) -> ArrayF64: ...              # (F, 3, 3)
    @property
    def increments(self) -> ArrayF64: ...               # (F, 3)
    @property
    def increment_covariances(self) -> ArrayF64: ...    # (F, 3, 3)
    @property
    def steps(self) -> List[str]: ...                   # anchor/measured/single_view/bridged
    @property
    def views_used(self) -> List[int]: ...
    @property
    def residual_rms_mm(self) -> ArrayF64: ...          # (F,)
    @property
    def residual_max_mm(self) -> ArrayF64: ...          # (F,)
    @property
    def residual_scale(self) -> ArrayF64: ...           # (F,) >= 1
    @property
    def view_outcomes(self) -> List[List[str]]: ...     # (S, V)
    @property
    def view_weights(self) -> ArrayF64: ...             # (S, V)
    @property
    def view_residuals_mm(self) -> ArrayF64: ...        # (S, V)
    @property
    def view_levers_mm(self) -> ArrayF64: ...           # (S, V, 2)
    @property
    def view_displacements_mm(self) -> ArrayF64: ...    # (S, V, 2)
    @property
    def measured(self) -> int: ...
    @property
    def single_view(self) -> int: ...
    @property
    def bridged(self) -> int: ...
    @property
    def longest_bridge(self) -> int: ...
    @property
    def residual_median_mm(self) -> float | None: ...
    @property
    def residual_max_overall_mm(self) -> float | None: ...
    def path_length_ratio(self, point: tuple[float, float],
                          external: ArrayF64) -> float | None: ...

class RigSmoothed:
    @property
    def poses(self) -> ArrayF64: ...                    # (F, 3)
    @property
    def increments(self) -> ArrayF64: ...               # (F, 3)
    @property
    def increment_covariances(self) -> ArrayF64: ...    # (F, 3, 3)
    @property
    def gated(self) -> List[bool]: ...
    @property
    def gated_count(self) -> int: ...
    def path_length_ratio(self, point: tuple[float, float],
                          external: ArrayF64) -> float | None: ...

class RigPoseEstimator:
    """One rigid SE(2) substrate pose per frame from per-view translations."""
    def __init__(self, config: RigPoseConfig | None = None) -> None: ...
    def estimate(self, plane_to_image: ArrayF64, d_px: ArrayF64, covariance: ArrayF64,
                 centroid: ArrayF64, accepted: npt.NDArray[np.bool_],
                 closure: ArrayF64 | None = None) -> RigTrajectory:
        """`plane_to_image` (V, 3, 3); `d_px`, `centroid` (S, V, 2); `covariance`
        (S, V, 3) as [xx, xy, yy] px²; `accepted` (S, V); `closure` (S, V), NaN where
        absent. All float64. A NaN in `d_px` marks a missing shift."""
    def smooth(self, trajectory: RigTrajectory,
               config: RigSmootherConfig | None = None) -> RigSmoothed: ...

# ---------------------------------------------------------------------------
# corr: cross-correlation matching + displacement

class TranslationTuning:
    max_levels: int
    iterations: int
    tolerance: float
    huber: float
    min_texture: float
    def __init__(self, *, max_levels: int = 3, iterations: int = 30,
                 tolerance: float = 0.005, huber: float = 1.5,
                 min_texture: float = 1e-5) -> None: ...

class RegionCheck:
    """Covariance-normalized regional consistency: the largest regional chi-square must
    not exceed `max_chi2`; `bias_floor_px` is added in quadrature to each component."""
    max_chi2: float
    bias_floor_px: float
    def __init__(self, *, max_chi2: float = 13.8, bias_floor_px: float = 0.1) -> None: ...

class TranslationConfig:
    search_radius: int
    min_support: int
    min_score: float
    min_margin: float
    region_check: RegionCheck | None
    tuning: TranslationTuning
    def __init__(self, *, search_radius: int = 12, min_support: int = 400,
                 min_score: float = 0.5, min_margin: float = 0.02,
                 region_check: RegionCheck | None = RegionCheck(),
                 tuning: TranslationTuning | None = None) -> None: ...

class Translation:
    """Content motion; only status 'accepted' permits using shift as a fixture."""
    shift: tuple[float, float] | None
    score: float | None
    margin: float | None
    support: int
    residual_rms: float | None
    residual_max: float | None
    gain: float | None
    offset: float | None
    covariance: tuple[float, float, float] | None
    regions: int
    region_error: float | None
    region_chi2: float | None
    status: str

class TranslationEstimator:
    """Masked subpixel registration. Python conversion copies inputs."""
    def __init__(self, config: TranslationConfig | None = None) -> None: ...
    def estimate(self, previous: ImageAny, current: ImageAny, *,
                 previous_mask: ImageU8 | None = None,
                 current_mask: ImageU8 | None = None,
                 prediction: tuple[float, float] | None = None) -> Translation: ...
# ---------------------------------------------------------------------------

def find(
    template: CorrTemplate, scene: ImageU8, config: Optional[CorrConfig] = ...
) -> CorrMatch:
    """Finds `template`'s best match in a `uint8` scene."""

def find_topk(
    template: CorrTemplate,
    scene: ImageU8,
    k: int,
    config: Optional[CorrConfig] = ...,
) -> List[CorrMatch]:
    """Finds up to `k` matches, best score first."""

def displacement(
    prev: ImageU8, curr: ImageU8, config: DisplacementConfig
) -> Displacement:
    """Two-stage subpixel inter-frame shift: bounded ZNCC search + (by
    default) translation-only Lucas-Kanade refinement."""

# ---------------------------------------------------------------------------
# scale: estimate-then-verify
# ---------------------------------------------------------------------------

def estimate_scale_moments(
    model: ShapeModel,
    scene: ImageU8,
    roi: Tuple[float, float, float, float],
    config: Optional[MomentScaleConfig] = ...,
) -> ScaleEstimate:
    """Estimate scale from a segmented scene blob's spatial spread vs. the
    taught model's own. Works on any model."""

def estimate_scale_logpolar(
    model: ShapeModel,
    scene: ImageU8,
    approx_center: Tuple[float, float],
    config: Optional[LogPolarScaleConfig] = ...,
) -> ScaleEstimate:
    """Estimate scale (and, with `config.angle_margin` set, rotation) via
    log-polar ZNCC correlation. Requires `model.teach_point_count > 0`
    (teach data, from format 4 or later)."""

def find_scale_invariant_roi(
    model: ShapeModel,
    scene: ImageU8,
    roi: Tuple[float, float, float, float],
    config: Optional[ScaleInvariantConfig] = ...,
) -> List[ShapeMatch]:
    """Estimate scale via `estimate_scale_moments` over `roi`, resample
    `model` at that estimate, and verify in a narrow band -- one call for
    the whole estimate-then-verify strategy. Empty list, not an error, when
    nothing scores above `config.search.min_score`."""

def find_scale_invariant_center(
    model: ShapeModel,
    scene: ImageU8,
    center: Tuple[float, float],
    config: Optional[ScaleInvariantConfig] = ...,
) -> List[ShapeMatch]:
    """Same as `find_scale_invariant_roi`, estimating scale via
    `estimate_scale_logpolar` around `center` instead of segmenting `roi`."""

# ---------------------------------------------------------------------------
# Free functions
# ---------------------------------------------------------------------------

def detect_edges(img: ImageAny, config: Optional[EdgeConfig] = ...) -> List[Edgel]: ...
def detect_line_segments(
    img: ImageAny, config: Optional[LsdConfig] = ...
) -> List[LineSegment]: ...
def fit_ellipse(pts: PointsF32, config: Optional[FitConfig] = ...) -> Optional[Ellipse]: ...
def fit_circle(pts: PointsF32, config: Optional[FitConfig] = ...) -> Optional[Circle]: ...
def fit_line(pts: PointsF32, config: Optional[FitConfig] = ...) -> Optional[Line]: ...
def fit_rigid(
    src: PointsF32,
    dst: PointsF32,
    weights: Optional[npt.NDArray[np.float32]] = ...,
    config: Optional[FitConfig] = ...,
) -> PoseFit:
    """Fit the rigid transform `dst ≈ T · src` to matched (N, 2) points.

    `weights` is (N,), non-negative; only ratios matter. `config` lengths are in
    the units of the points. Raises `ValueError` for mismatched lengths, fewer than
    two pairs, coincident points, or no RANSAC consensus."""

def fit_similarity(
    src: PointsF32,
    dst: PointsF32,
    weights: Optional[npt.NDArray[np.float32]] = ...,
    config: Optional[FitConfig] = ...,
) -> PoseFit:
    """As `fit_rigid`, with a uniform scale as well."""

def find_shape_model(
    model_image: ImageAny,
    roi: Tuple[float, float, float, float],
    scene_image: ImageAny,
    model_config: Optional[ShapeModelConfig] = ...,
    search_config: Optional[ShapeSearchConfig] = ...,
    model_mask: Optional[ImageU8] = ...,
) -> List[ShapeMatch]: ...
def otsu_threshold(img: ImageU8) -> int: ...
def threshold_binary(img: ImageU8, threshold: int) -> ImageU8: ...
def label_components(
    img: ImageU8, connectivity: int = ...
) -> Tuple[npt.NDArray[np.int32], int]: ...
def component_stats(
    label_img: npt.NDArray[np.int32], n_labels: int, min_area: int = ...
) -> List[ComponentStats]: ...
def blob_features(
    label_img: npt.NDArray[np.int32], n_labels: int, min_area: int = ...
) -> List[BlobFeatures]: ...
def boundaries(
    label_img: npt.NDArray[np.int32], n_labels: int, connectivity: int = ...
) -> List[BoundaryLoop]: ...
def boundaries_of_mask(img: ImageU8, connectivity: int = ...) -> List[BoundaryLoop]: ...
def iso_contours(img: ImageAny, level: float) -> List[IsoContour]: ...
def adaptive_threshold(
    img: ImageU8, radius: int = ..., offset: float = ...
) -> ImageU8: ...
def watershed(
    gradient: npt.NDArray[np.float32], markers: List[Tuple[int, int]]
) -> npt.NDArray[np.int32]: ...
def grow_regions(
    graph: ContourGraph, max_gap: float = ..., min_area: int = ...
) -> npt.NDArray[np.int32]: ...
def build_contour_graph(
    img: ImageAny,
    edge_config: Optional[EdgeConfig] = ...,
    connectivity: Optional[str] = ...,
    min_component_size: Optional[int] = ...,
    record_geometry: Optional[bool] = ...,
    thin: Optional[bool] = ...,
    record_strengths: Optional[bool] = ...,
) -> ContourGraph: ...
def build_graph_from_edgels(
    width: int,
    height: int,
    edgels: List[Edgel],
    connectivity: Optional[str] = ...,
    min_component_size: Optional[int] = ...,
    record_geometry: Optional[bool] = ...,
    thin: Optional[bool] = ...,
    record_strengths: Optional[bool] = ...,
) -> ContourGraph: ...
def extract_laser_line(
    img: ImageAny,
    config: Optional[LaserExtractConfig] = ...,
    scan_range: Optional[Tuple[int, int]] = ...,
) -> LaserLine: ...
def smooth_polyline(points: PointsF32, sigma: float) -> PointsF32: ...
def simplify_polyline_rdp(points: PointsF32, epsilon: float) -> List[int]: ...
def segment_polyline(
    points: PointsF32,
    is_closed: bool = ...,
    config: Optional[ContourSegmentConfig] = ...,
) -> List[ContourPrimitive]: ...
def box_mean(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Box mean of width 2*radius+1, rounded half up, exact in integers (ADR-0023)."""
def binomial(img: ImageU8, order: int, border: str = ..., value: int = ...) -> ImageU8:
    """Binomial smoothing of even order 2..12, exact in integers (ADR-0023)."""
def gaussian(img: ImageAny, sigma: float, border: str = ..., value: float = ...) -> npt.NDArray[np.float32]:
    """Gaussian by sigma on uint8/uint16/float32: exact FIR below sigma 8, three-box cascade from 8 (ADR-0023)."""
def median(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """2-D (2*radius+1)^2 median filter on uint8, exact in integers."""
def erode_gray(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Grayscale (2*radius+1)^2 erosion (box minimum) on uint8."""
def dilate_gray(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Grayscale (2*radius+1)^2 dilation (box maximum) on uint8."""
def open_gray(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Grayscale morphological opening on uint8."""
def close_gray(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Grayscale morphological closing on uint8."""
def morph_gradient(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Grayscale morphological gradient (dilate - erode) on uint8."""
def top_hat(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """White top-hat (img - open(img)) on uint8."""
def black_hat(img: ImageU8, radius: int, border: str = ..., value: int = ...) -> ImageU8:
    """Black top-hat (close(img) - img) on uint8."""
def erode(img: ImageU8, shape: str = ..., radius: int = ...) -> ImageU8: ...
def dilate(img: ImageU8, shape: str = ..., radius: int = ...) -> ImageU8: ...
def open(img: ImageU8, shape: str = ..., radius: int = ...) -> ImageU8: ...
def close(img: ImageU8, shape: str = ..., radius: int = ...) -> ImageU8: ...
def thin(img: ImageU8) -> ImageU8: ...
def chamfer_distance(img: ImageU8) -> npt.NDArray[np.float32]: ...
