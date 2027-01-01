"""Type stubs for `vision_metrology` — PyO3 bindings for the vision-metrology
library. See crates/vm-python/README.md for the guide; this file is the
contract IDEs and mypy see.

Array arguments may have any memory layout (C order, Fortran order, a crop, a
transpose or a strided view) and either byte order. Neither changes a result. A
C-ordered array in native byte order converts fastest.

A `numpy.ma` masked array raises `TypeError`, because its mask would be ignored. Pass
`a.filled(value)` or `a.data`, and a `mask` argument where a function has one.

Calls that do work release the GIL, so other Python threads run meanwhile. A call reads its
arrays before that: changing one during the call does not change the result. An object
may be shared between threads; calls on one object run one at a time.

Coordinate arguments, such as `pts`, `pixels` and `src`, accept float32 or float64,
and float64 is rounded to float32. A finite value too large for float32 raises
`ValueError`; NaN is passed on to the operator.

A setting or an argument that has no meaning for any image raises `ConfigError`, a
`ValueError`; an image or an array that cannot be processed raises a plain `ValueError`.
"""

# Hand-maintained: keep in step with `src/lib.rs`'s `#[pymodule]` registration
# list whenever a class or free function is added, renamed or removed.

from __future__ import annotations

import os
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union, final, overload

import numpy as np
import numpy.typing as npt

# Every entry point generic over `vm_primitives::Pixel` accepts any of these
# three dtypes, dispatching at the Rust boundary; an unsupported dtype raises
# `ValueError`. Entry points whose Rust counterpart is genuinely `u8`-only
# (segmentation, morphology) are typed `ImageU8` instead.
ImageU8 = npt.NDArray[np.uint8]
# A mask: any value but 0, or True, is in it.
MaskIn = Union[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]
ImageAny = Union[npt.NDArray[np.uint8], npt.NDArray[np.uint16], npt.NDArray[np.float32]]
PointsF32 = npt.NDArray[np.float32]  # (N, 2)
# Coordinate arguments: float64, as `ImageToPlane.map` returns, is rounded to float32.
PointsIn = Union[npt.NDArray[np.float32], npt.NDArray[np.float64]]  # (N, 2)
RaysIn = Union[npt.NDArray[np.float32], npt.NDArray[np.float64]]  # (N, 3)
SignalF32 = npt.NDArray[np.float32]  # (N,)

# ---------------------------------------------------------------------------
# Config classes
# ---------------------------------------------------------------------------

@final
class Edge2DConfig:
    """Settings of `Edge2DDetector` and `detect_edges`.

    `smooth_kind` is "binomial3" (default) or "none"; `subpix` is
    "parabolic_along_normal" (default) or "none". `low_thresh` and `high_thresh` are
    hysteresis thresholds in the units of `Edgel.strength`, which scales with the pixel values.
    With both `None` (default) they are 0.1 and 0.2 times the strongest response in the
    image; with only one set, the other is 0. Raises `ConfigError` where it is used when a
    threshold is NaN or negative."""

    smooth_kind: str
    low_thresh: Optional[float]
    high_thresh: Optional[float]
    subpix: str
    def __new__(
        cls,
        smooth_kind: Optional[str] = None,
        low_thresh: Optional[float] = None,
        high_thresh: Optional[float] = None,
        subpix: Optional[str] = None,
    ) -> Edge2DConfig: ...

@final
class LsdConfig:
    """Settings of `LsdDetector` and `detect_line_segments`; `None` means the default.

    `downscale_levels` (1) halves the image that many times before detecting; 0 keeps
    fine detail. `pre_smooth` ("binomial121") filters before each halving.
    `angle_tolerance` (pi/8) is that of the gradient, in radians, at most pi/2. `log_eps` (0) is
    the acceptance threshold on log10 of the number of false alarms. `density_th` (0.7) is the least
    share of its rectangle a segment's support must fill. `n_bins` (1024) orders the
    pixels by gradient. `min_length` (3) is in pixels of the input image. A NaN setting
    raises `ConfigError`, as does an angle in degrees above pi/2."""

    downscale_levels: int
    pre_smooth: str
    angle_tolerance: float
    log_eps: float
    density_th: float
    n_bins: int
    min_length: float
    def __new__(
        cls,
        downscale_levels: Optional[int] = None,
        pre_smooth: Optional[str] = None,
        angle_tolerance: Optional[float] = None,
        log_eps: Optional[float] = None,
        density_th: Optional[float] = None,
        n_bins: Optional[int] = None,
        min_length: Optional[float] = None,
    ) -> LsdConfig: ...

@final
class FitConfig:
    """Settings of the line, circle, ellipse and pose fits; `None` means the default.

    `loss` is "none" (default, least squares), "huber" or "tukey", with the constant
    `loss_scale` (2). `ransac_iters` (0) greater than 0 first draws that many random
    samples, seeded by `seed` (42), and fits the points within `inlier_tol` (1) of the
    sample's model that agrees best, if there are at least `min_inliers` (5). For few points
    a line, circle or ellipse tries every sample instead of random ones. Refinement stops after
    `max_iters` (100) or when the update falls below `tol` (1e-4; 0 or less runs them
    all, and NaN is an error). Lengths are in the units of the points.

    The default `tol` suits points in pixels. For points in another unit, multiply it by the size
    of a pixel in that unit: at 0.05 mm per pixel, 5e-6 for points in millimetres and 5e-9 for
    points in metres. A fit in metres with the default stops at an update of 0.1 mm and still
    says "converged".

    With "tukey", a line, circle or ellipse through up to 32 points finds its own way past
    outliers, when a few more points are sound than the 2, 3 or 5 that determine the curve.
    With more points and many outliers, set `ransac_iters`."""

    loss: str
    loss_scale: float
    ransac_iters: int
    inlier_tol: float
    min_inliers: int
    seed: int
    max_iters: int
    tol: float
    def __new__(
        cls,
        loss: Optional[str] = None,
        loss_scale: Optional[float] = None,
        ransac_iters: Optional[int] = None,
        inlier_tol: Optional[float] = None,
        min_inliers: Optional[int] = None,
        seed: Optional[int] = None,
        max_iters: Optional[int] = None,
        tol: Optional[float] = None,
    ) -> FitConfig: ...

@final
class Contrast:
    """An edge threshold and its unit: construct it with `raw`, `gray_levels` or
    `fraction_of_range`. No parameter takes a plain float for it.

    The calipers, the trackers and the ribbon caps compare it with the derivative of a
    profile, the matcher with the Scharr gradient, which answers a step of height `h` with
    `16 * h`."""

    @staticmethod
    def raw(value: float) -> Contrast:
        """A response in the operator's own unit, which scales with the pixel values: for the
        matcher the unit of `Edgel.strength`."""
    @staticmethod
    def gray_levels(value: float, full_scale: float = 255.0) -> Contrast:
        """Grey levels of an 8-bit image: `value * full_scale / 255` in pixel values. State
        the `full_scale` that the camera or the conversion delivers: 1023 for 10 bits, 4095 for
        12, 65535 for 16, and 1 for an image of 0 to 1. Nothing is measured from the image."""
    @staticmethod
    def fraction_of_range(value: float) -> Contrast:
        """A fraction of the difference between the image's largest and smallest finite value.
        Both are measured from the image, not taken from the dtype; when a `ShapeModel` is
        taught, the image is its ROI. One hot pixel anywhere raises it, so prefer
        `gray_levels` for calipers and trackers."""
    def resolve_for(self, img: ImageAny) -> float:
        """The Scharr response this threshold is for the matcher on `img`."""
    def resolve_slope_for(self, img: ImageAny) -> float:
        """The derivative response this threshold is for a caliper or a tracker on `img`, in
        pixel values. To measure one image with many calls and `fraction_of_range`, pass
        `Contrast.raw` of it."""

@final
class ShapeSearchTuning:
    """How hard a shape search works; `None` means the default.

    `greediness` (0.9) in [0, 1] stops scoring a pose early: 0 never drops a pose that
    would pass, 1 is fastest and can miss an occluded part. `angle_step` (radians) and
    `scale_step` are the grid steps at full resolution, by default derived from the
    model's radius. `last_level` (0) is the finest pyramid level searched.
    `max_candidates` (128) limits the poses kept between levels; when they lead to no
    match, a quarter as many others are tried, at most 32. `coarse_score_factor` (0.9) lowers
    the score threshold on the coarser levels. `proposal_min_score`, at most `min_score`,
    lets weaker poses into the refinement."""

    greediness: float
    angle_step: Optional[float]
    scale_step: Optional[float]
    last_level: int
    max_candidates: int
    coarse_score_factor: float
    proposal_min_score: Optional[float]
    def __new__(
        cls,
        greediness: Optional[float] = None,
        angle_step: Optional[float] = None,
        scale_step: Optional[float] = None,
        last_level: Optional[int] = None,
        max_candidates: Optional[int] = None,
        coarse_score_factor: Optional[float] = None,
        proposal_min_score: Optional[float] = None,
    ) -> ShapeSearchTuning: ...

@final
class ShapeModelConfig:
    """How a `ShapeModel` is taught; `None` means the default, except for `max_points`.

    `min_contrast` (`Contrast.raw(0)`) keeps edges with a weaker gradient out of the
    model. `origin` is the reference point in image coordinates, by default the centroid
    of the model points. `reference_angle` (0, radians) is the part's own zero direction
    in the image. `angle_min`, `angle_max` (-pi, pi; not wrapped) and `scale_min`,
    `scale_max` (1, 1) bound the poses the model is searched over; an infinite end sets no
    limit. Without a smallest angle or a largest scale in either the model or the
    `ShapeSearchConfig`, a search raises `ConfigError`. `polarity` is "match"
    (default), "ignore_global" or "ignore_local".

    `max_levels` is the most pyramid levels, 1 to 8; `None` (default) allows 5, and a small
    region gets fewer. `max_points` (512) limits the
    points per level; `None` is no limit. `min_points_per_level`
    is 8. `pre_smooth` ("none") filters before each pyramid step, for the model and the
    scene alike. `edge` configures the edge detector."""

    max_levels: Optional[int]
    edge: Edge2DConfig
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
    def __new__(
        cls,
        max_levels: Optional[int] = None,
        edge: Optional[Edge2DConfig] = None,
        pre_smooth: Optional[str] = None,
        min_contrast: Optional[Contrast] = None,
        max_points: Optional[int] = 512,
        origin: Optional[Tuple[float, float]] = None,
        reference_angle: Optional[float] = None,
        angle_min: Optional[float] = None,
        angle_max: Optional[float] = None,
        scale_min: Optional[float] = None,
        scale_max: Optional[float] = None,
        polarity: Optional[str] = None,
        min_points_per_level: Optional[int] = None,
    ) -> ShapeModelConfig: ...

@final
class ShapeSearchConfig:
    """What a `ShapeMatcher` looks for. `None` means the default, except that
    `max_matches=None` reports every instance and `min_score=None` sets no floor.

    `min_score` (0.5) is in [0, 1]. A partly hidden part scores close to the visible
    share of its outline. `max_overlap` (0.5) is the largest share of a
    match's points that may lie on a better match. A match is also dropped when more than
    that share, and more than half, of the scene edges under it belong to a better one. `roi` is `(x, y, width, height)` for the
    position of the model's origin, by default the whole image. `angle_range` (radians,
    not wrapped) and `scale_range` narrow the model's own ranges; a model of a full turn
    takes any `angle_range`, such as `(2.8, 3.5)`. `min_contrast` (`Contrast.raw(10)`)
    is the weakest scene gradient that counts. `refinement` is "single_fit" (default),
    "least_squares" (more accurate) or "none"."""

    min_score: Optional[float]
    max_matches: Optional[int]
    max_overlap: float
    roi: Optional[Tuple[float, float, float, float]]
    angle_range: Optional[Tuple[float, float]]
    scale_range: Optional[Tuple[float, float]]
    min_contrast: Contrast
    refinement: str
    tuning: ShapeSearchTuning
    def __new__(
        cls,
        min_score: Optional[float] = 0.5,
        max_matches: Optional[int] = 1,
        max_overlap: Optional[float] = None,
        roi: Optional[Tuple[float, float, float, float]] = None,
        angle_range: Optional[Tuple[float, float]] = None,
        scale_range: Optional[Tuple[float, float]] = None,
        min_contrast: Optional[Contrast] = None,
        refinement: Optional[str] = None,
        tuning: Optional[ShapeSearchTuning] = None,
    ) -> ShapeSearchConfig: ...

@final
class LevelInfo:
    """What one pyramid level of a `ShapeModel` holds. `radius` is in that
    level's pixel units, `angle_step` in radians."""

    points: int
    radius: float
    angle_step: float
    scale_step: float

@final
class CropSpec:
    """Fixed crop geometry for `ShapeMatch.model_frame_map` — rectify a
    located match into a canonical, model-frame patch. `rect` is
    `(x, y, width, height)` in model-frame coordinates. Output pixel size
    (`output_size`) depends only on `rect` and `px_per_unit`, never on any
    particular match. A `px_per_unit` that is not finite and positive, a `rect` that is not
    finite or has a negative size, and a crop of more than 2**28 pixels (16384 x 16384) raise
    `ConfigError` where the spec is used."""

    rect: Tuple[float, float, float, float]
    px_per_unit: float
    normalize_scale: bool
    def __new__(
        cls,
        rect: Tuple[float, float, float, float],
        px_per_unit: float,
        normalize_scale: bool = True,
    ) -> CropSpec: ...
    @property
    def output_size(self) -> Tuple[int, int]:
        """`(width, height)` of the crop, in pixels."""

@final
class CorrTemplateTuning:
    """The angles tried by a rotated `CorrTemplate`.

    `coarse_angle_step` is the step at the coarsest pyramid level, halved at each finer
    one; `None`, the default, chooses it from the template's size there.
    `min_angle_step` (0.5 degrees) is the smallest step; the result is interpolated between
    steps. Both are in radians, at most pi."""

    coarse_angle_step: Optional[float]
    min_angle_step: float
    def __new__(
        cls,
        *,
        coarse_angle_step: Optional[float] = None,
        min_angle_step: Optional[float] = None,
    ) -> CorrTemplateTuning: ...

@final
class CorrTemplateConfig:
    """How a `CorrTemplate` is compiled. `rotation` (default `True`) prepares it at every
    angle, which `CorrConfig(rotation=True)` needs. `max_levels` is the largest number of
    pyramid levels: by default as many as keep the shorter side at 12 px or more and the
    contrast visible, up to 6. Fewer lose fewer matches and take much longer."""

    rotation: bool
    max_levels: Optional[int]
    tuning: CorrTemplateTuning
    def __new__(
        cls,
        rotation: Optional[bool] = None,
        max_levels: Optional[int] = None,
        tuning: Optional[CorrTemplateTuning] = None,
    ) -> CorrTemplateConfig: ...

@final
class CorrSearchTuning:
    """How hard a correlation search works; `None` means the default.

    `beam_width` candidates are followed from one pyramid level to the next, and four times as
    many from the coarsest: more lose fewer matches and take longer. By default it is 8, with a
    second search at 256 if the first is in doubt: when it finds fewer matches than asked for,
    when the last of them is below `min_score`, or when that one scores less than 0.05 above
    the next best place. A number is one search with exactly that beam.

    `roi_radius` (4) is how far around a candidate each finer level searches, in pixels of that
    level. Two matches no farther apart than `min_distance` pixels along both axes are one
    object; by default a quarter of the template's shorter side. Windows with a variance not
    above `min_var_i`, in squared grey levels, are skipped by "zncc"; by default those with
    less than 1/10000 of the template's contrast."""

    beam_width: Optional[int]
    roi_radius: int
    min_distance: Optional[int]
    min_var_i: Optional[float]
    def __new__(
        cls,
        *,
        beam_width: Optional[int] = None,
        roi_radius: Optional[int] = None,
        min_distance: Optional[int] = None,
        min_var_i: Optional[float] = None,
    ) -> CorrSearchTuning: ...

@final
class CorrConfig:
    """Settings of `find` and `find_topk`. `rotation` (default `False`) needs a template
    compiled with rotation. `metric` is "zncc" (default) or "ssd", the negative mean squared
    difference per pixel. `min_score` is the lowest score to accept, by default none: from -1
    to 1 for "zncc", 0 or less for "ssd". A floor that no score reaches raises `ConfigError`
    in a search. It applies to the score that is reported, not to the coarse levels of the
    search."""

    rotation: bool
    metric: str
    min_score: Optional[float]
    tuning: CorrSearchTuning
    def __new__(
        cls,
        rotation: Optional[bool] = None,
        metric: Optional[str] = None,
        min_score: Optional[float] = None,
        tuning: Optional[CorrSearchTuning] = None,
    ) -> CorrConfig: ...

@final
class Refine:
    """Tagged `DisplacementConfig.refine` — construct with `Refine.none()` or
    `Refine.lucas_kanade(iters=...)`, never a bare string."""

    @staticmethod
    def none() -> Refine:
        """The peak of a quadratic surface through the correlation scores. It is for
        texture with a period under about 3 px, and less accurate on coarse texture."""
    @staticmethod
    def lucas_kanade(iters: int = 3) -> Refine:
        """Polish the shift with `iters` Lucas-Kanade iterations, which fit a gain and an
        offset between the images along with it."""

@final
class DisplacementConfig:
    """Settings of `displacement`. `window` is `(x, y, width, height)` in the previous
    image; `search` the largest shift `(x, y)` accepted, in pixels, where 0 holds that axis
    at a shift of 0; `refine` defaults to `Refine.lucas_kanade(3)`; `min_score` is the
    lowest correlation accepted, from -1 to 1, `None` for no floor. A shift outside `search`
    or a score below `min_score` is a `Displacement.status`; a negative `search` or a
    `min_score` outside its range raises `ConfigError`."""

    window: Tuple[float, float, float, float]
    search: Tuple[int, int]
    refine: Refine
    min_score: Optional[float]
    def __new__(
        cls,
        window: Tuple[float, float, float, float],
        search: Tuple[int, int] = (12, 12),
        refine: Optional[Refine] = None,
        min_score: Optional[float] = 0.5,
    ) -> DisplacementConfig: ...

@final
class MomentScaleConfig:
    """Settings of `estimate_scale_moments`. `polarity` defaults to "dark_on_bright" and
    `min_area` to 25 pixels.

    Experimental: may change in any minor release."""

    polarity: str  # 'dark_on_bright' or 'bright_on_dark'
    min_area: int
    def __new__(
        cls, polarity: Optional[str] = None, min_area: Optional[int] = None
    ) -> MomentScaleConfig: ...

@final
class LogPolarScaleConfig:
    """Settings of `estimate_scale_logpolar`. `scale_search` (0.4, 2.5) is the range of
    scales tried. `angle_margin` in radians also searches rotation, up to half a turn each
    way; `None` (default) does not. A negative margin raises `ConfigError`.

    Experimental: may change in any minor release."""

    scale_search: Tuple[float, float]
    angle_margin: Optional[float]
    edge: Edge2DConfig
    def __new__(
        cls,
        scale_search: Optional[Tuple[float, float]] = None,
        angle_margin: Optional[float] = None,
        edge: Optional[Edge2DConfig] = None,
    ) -> LogPolarScaleConfig: ...

@final
class ScaleInvariantConfig:
    """`find_scale_invariant_roi`/`find_scale_invariant_center` parameters.

    Experimental: may change in any minor release."""

    moments: MomentScaleConfig
    logpolar: LogPolarScaleConfig
    search: ShapeSearchConfig
    def __new__(
        cls,
        moments: Optional[MomentScaleConfig] = None,
        logpolar: Optional[LogPolarScaleConfig] = None,
        search: Optional[ShapeSearchConfig] = None,
    ) -> ScaleInvariantConfig: ...

@final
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
    def gradient_peak(refine: str = "parabolic", centroid_radius: int = 2) -> Locate:
        """A local extremum of the derivative. `refine` is "none", "parabolic"
        (default), "gaussian" (log-parabola) or "centroid"."""
        ...
    @staticmethod
    def midpoint_crossing(endpoint_samples: int = 3, min_contrast: float = 0.05) -> Locate:
        """One edge where the smoothed profile crosses the mean of its end levels
        (medians of the first and last `endpoint_samples` samples), nearest the
        middle. Rejected as `"low_contrast"` when the levels differ by
        less than `min_contrast`, `"wrong_polarity"` when their order is not the
        configured polarity, and `"no_crossing"` when there is no crossing."""
        ...
    @staticmethod
    def half_contrast(
        flank_px: Tuple[float, float] = (3.0, 8.0),
        tol_px: float = 0.01,
        max_iter: int = 5,
        min_contrast: float = 0.0,
    ) -> Locate:
        """Gradient peaks, each moved to the crossing of its local half-contrast
        level: the mean of the medians `flank_px[0]` to `flank_px[1]` pixels before
        and after it, iterated until it moves by `tol_px` or less."""
        ...

@final
class MeasureConfig:
    """How a caliper samples its profile and finds edges on it; `None` means the default.

    `sigma` (1 px) smooths the profile, sampled every `step` (1 px). `threshold`
    (`Contrast.gray_levels(5)`) is the weakest derivative response per sample. `polarity`
    is "any" (default), "rising" or "falling" along the scan. `max_obliquity` (pi,
    off) is the largest angle in radians between the scan and the image gradient at an edge.
    `border_mode` is "clamp" (default), "reflect101" or "constant" with
    `border_constant`. `locate` defaults to `Locate.gradient_peak()`."""

    sigma: float
    threshold: Contrast
    polarity: str
    select: str
    sequence: List[str]
    step: float
    max_obliquity: float
    border_mode: str
    border_constant: float
    derivative: str
    kernel_radius_px: float
    locate: Locate
    off_image: str
    def __new__(
        cls,
        sigma: Optional[float] = None,
        threshold: Optional[Contrast] = None,
        polarity: Optional[str] = None,
        select: Optional[str] = None,
        sequence: Optional[List[str]] = None,
        step: Optional[float] = None,
        max_obliquity: Optional[float] = None,
        border_mode: Optional[str] = None,
        border_constant: Optional[float] = None,
        derivative: Optional[str] = None,
        kernel_radius_px: Optional[float] = None,
        locate: Optional[Locate] = None,
        off_image: Optional[str] = None,
    ) -> MeasureConfig:
        """`select` is "all" (default), "first", "last", "strongest" or
        "in_order"; "in_order" needs `sequence`, one or two of "rising",
        "falling" and "either", found in scan order, each the strongest edge of
        its polarity after the previous one (equal strength: the earlier edge).
        `derivative` is "derivative_of_gaussian" (default),
        "smooth_then_central" (Gaussian of half-width `kernel_radius_px`, then central
        differences) or "continuous" (the 2-D derivative of Gaussian sampled straight
        from the image at each profile point, as `ProfileSampler` does, with peaks
        refined on that continuous response; a sample whose support leaves the image
        reads 0 and is never evidence). `off_image` is "fill" (default: sample outside the image with
        `border_mode` and measure) or "reject" (reject as `"off_image"`
        whenever any sample lies outside the image). The string fields accept only
        these names, here and on assignment; anything else raises `ConfigError`."""
        ...

@final
class RibbonCaliper:
    """The caliper one stage of a `RibbonTracker` measures with. The default is the
    tracking stage's (`max_offset` 15 px, `half_width` 2 px); `RibbonConfig()` measures
    with a stricter one. Every strip keeps all edges of both polarities. The string
    fields take the names `MeasureConfig`'s do; `locate` may not be
    `Locate.midpoint_crossing()`. The other defaults are those of `MeasureConfig`."""

    max_offset: float
    half_width: float
    threshold: Contrast
    locate: Locate
    max_obliquity: float
    sigma: float
    step: float
    border_mode: str
    border_constant: float
    derivative: str
    kernel_radius_px: float
    off_image: str
    def __new__(
        cls,
        max_offset: Optional[float] = None,
        half_width: Optional[float] = None,
        threshold: Optional[Contrast] = None,
        locate: Optional[Locate] = None,
        max_obliquity: Optional[float] = None,
        sigma: Optional[float] = None,
        step: Optional[float] = None,
        border_mode: Optional[str] = None,
        border_constant: Optional[float] = None,
        derivative: Optional[str] = None,
        kernel_radius_px: Optional[float] = None,
        off_image: Optional[str] = None,
    ) -> RibbonCaliper: ...
    def to_measure_config(self) -> MeasureConfig:
        """The `MeasureConfig` each strip of this stage measures with: every edge
        (`select="all"`) of either polarity (`polarity="any"`)."""
        ...

@final
class RibbonTuning:
    """How hard a `RibbonTracker` works and how stiff its corrections are. `loss` is
    "none", "huber" (default, `loss_scale` 1 px) or "tukey", applied by `irls_iters`
    reweighted solves after a least-squares one. Corrections shorter than about
    `2*pi*bending_px` are suppressed in one pass and decay over passes. `passes` and
    `irls_iters` must be at least 1, or the config raises `ConfigError` when used.

    Defaults: `passes` 3, `tol` 0.05 px, `damping` 0, `tension_px` 2, `bending_px` 4,
    `irls_iters` 5, `tangent_window_px` 10, `min_support` 0.2."""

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
    def __new__(
        cls,
        passes: Optional[int] = None,
        tol: Optional[float] = None,
        damping: Optional[float] = None,
        tension_px: Optional[float] = None,
        bending_px: Optional[float] = None,
        loss: Optional[str] = None,
        loss_scale: Optional[float] = None,
        irls_iters: Optional[int] = None,
        tangent_window_px: Optional[float] = None,
        min_support: Optional[float] = None,
    ) -> RibbonTuning: ...

@final
class RibbonCoupling:
    """The costs of a `RibbonTracker`'s coupled pairing: set `RibbonConfig.pairing` to one
    to choose both walls at every station together, as one exact path along the curve,
    with states for one visible wall and for absence. `saturation` and `absent_level`
    are derivative responses per px; the stiffnesses, `switch_cost` and
    `offset_prior` are dimensionless; the slopes are px per px of curve; `bin_px` and
    `margin_tol_px` are px; `margin_quantile` is in (0, 1].

    Defaults: `saturation` 10 and `absent_level` 4 grey levels (`Contrast.gray_levels`),
    `wall_stiffness` 0.2, `width_stiffness` 0.5, `max_wall_slope` 1, `max_width_slope` 0.5, `switch_cost` 2, `offset_prior` 0.1,
    `bin_px` 0.5, `margin_tol_px` 5, `margin_quantile` 0.25."""

    saturation: Contrast
    absent_level: Contrast
    wall_stiffness: float
    width_stiffness: float
    max_wall_slope: float
    max_width_slope: float
    switch_cost: float
    offset_prior: float
    bin_px: float
    margin_tol_px: float
    margin_quantile: float
    def __new__(
        cls,
        saturation: Optional[Contrast] = None,
        absent_level: Optional[Contrast] = None,
        wall_stiffness: Optional[float] = None,
        width_stiffness: Optional[float] = None,
        max_wall_slope: Optional[float] = None,
        max_width_slope: Optional[float] = None,
        switch_cost: Optional[float] = None,
        offset_prior: Optional[float] = None,
        bin_px: Optional[float] = None,
        margin_tol_px: Optional[float] = None,
        margin_quantile: Optional[float] = None,
    ) -> RibbonCoupling: ...

@final
class RibbonCapTuning:
    """The search grid and the smoothness of a ribbon end's rim. `rays` is the number of
    rays over the half turn, at least 3; `step_px` the radial step in px; `stiffness` the
    dimensionless cost of bending the rim; `max_slope` the steepest radius change, in px
    per px of arc. Defaults: 61, 0.25, 0.05 and 8."""

    rays: int
    step_px: float
    stiffness: float
    max_slope: float
    def __new__(
        cls,
        rays: Optional[int] = None,
        step_px: Optional[float] = None,
        stiffness: Optional[float] = None,
        max_slope: Optional[float] = None,
    ) -> RibbonCapTuning: ...

@final
class RibbonCapConfig:
    """How a ribbon's end is measured: set `RibbonConfig.ends` to one, or pass one to
    `RibbonCapper`. The rim is searched over rays from the middle of the chord between the
    walls' last points, out to `reach` half chords, for the edge from ribbon to background.
    `sigma` is the derivative's scale in px; `saturation` the edge response
    per px at which evidence reaches half its full weight; `min_evidence` in
    [0, 1) and `min_coverage` in (0, 1] decide when the rim is measured. `tuning` is a
    copy: assign a whole new value to change it.

    Defaults: `sigma` 1, `saturation` `Contrast.gray_levels(10)`, `reach` 2, `min_evidence` 0.3, `min_coverage`
    0.5."""

    sigma: float
    saturation: Contrast
    reach: float
    min_evidence: float
    min_coverage: float
    tuning: RibbonCapTuning
    def __new__(
        cls,
        sigma: Optional[float] = None,
        saturation: Optional[Contrast] = None,
        reach: Optional[float] = None,
        min_evidence: Optional[float] = None,
        min_coverage: Optional[float] = None,
        tuning: Optional[RibbonCapTuning] = None,
    ) -> RibbonCapConfig: ...

@final
class RibbonConfig:
    """What a `RibbonTracker` tracks and measures. `polarity` is "light" (default) or
    "dark". `clearance` and `min_margin` are off when `None`. `track`, `measure` and
    `tuning` are copies: assign a whole new value to change one. `pairing` is `None`
    (each station's pair chosen on its own) or a `RibbonCoupling` (both walls along the
    whole curve at once); coupled pairing needs `min_margin` to be `None` and reads
    `clearance` as a cost. `ends` is `None` (default: the ends are not measured) or a
    `RibbonCapConfig`, which measures the rim of each end into `TrackedRibbon.ends`.

    Defaults: `min_width` 30, `max_width` 80 and `spacing` 4, in px. `track` is
    `RibbonCaliper()`; `measure` searches 3 px either side with a `half_width` of 1 and a
    `step` of 0.5."""

    polarity: str
    min_width: float
    max_width: float
    spacing: float
    clearance: Optional[float]
    min_margin: Optional[float]
    track: RibbonCaliper
    measure: RibbonCaliper
    tuning: RibbonTuning
    pairing: Optional[RibbonCoupling]
    ends: Optional[RibbonCapConfig]
    def __new__(
        cls,
        polarity: Optional[str] = None,
        min_width: Optional[float] = None,
        max_width: Optional[float] = None,
        spacing: Optional[float] = None,
        clearance: Optional[float] = None,
        min_margin: Optional[float] = None,
        track: Optional[RibbonCaliper] = None,
        measure: Optional[RibbonCaliper] = None,
        tuning: Optional[RibbonTuning] = None,
        pairing: Optional[RibbonCoupling] = None,
        ends: Optional[RibbonCapConfig] = None,
    ) -> RibbonConfig: ...

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@final
class Edgel:
    """One subpixel edge point: position in pixel-centre coordinates, unit normal
    `(nx, ny)` from dark to bright, and gradient `strength`. A sharp step of height `h` along
    a row or a column has strength `12 * h`, or `16 * h` with `smooth_kind="none"`; at 45° it
    has `12.8 * h` or `18.4 * h`. A blurred step has less."""

    x: float
    y: float
    nx: float
    ny: float
    strength: float

@final
class LineSegment:
    """A line segment from `(x1, y1)` to `(x2, y2)` in pixel-centre coordinates. `width`
    is that of its support region and `length` its own, in pixels; `angle` is in radians;
    `nfa` is log10 of the number of false alarms, so lower is more significant."""

    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    nfa: float
    angle: float
    length: float

@final
class Circle:
    """A fitted circle: centre `(cx, cy)` and radius `r`. `rms` and `max_dev` are the RMS
    and the largest radial distance of the `n_used` points the fit used.

    `status` is "converged", or "not_converged" when the fit ran out of
    `FitConfig.max_iters`: raise it, or check `rms` before using the result. If more
    iterations do not help, the arc is too short for the noise: use a known radius, or points
    from more of the circle. It is `None` on
    a part of a contour (`ContourPrimitive`), which does not say.

    `covariance` is a (3, 3) array over `(cx, cy, r)`, in squared units of the points. It
    describes random errors of the points that are independent from point to point, sized by
    the residuals, or by `with_point_sigma`. **It does not cover bias**, such as an edge that
    every caliper reads 0.1 px too far out. **It is too small when neighbouring points share
    pixels**: by a factor of 1.1 when calipers stand side by side, 1.6 when they overlap by
    half their width, and up to 2.6 when by three quarters. Leave a gap of a third of the width, or
    two pixels, between them.

    With outliers among few points a robust fit now and then keeps one of them and lands far
    off, and nothing in this matrix shows it. It happens to one fit in sixty for a half
    circle through 10 points of which 2 are outliers, and to one in seven for an ellipse
    through 12 points on two thirds of it. Look at `max_dev` and `n_used`, or use more points.

    It is `None` when the fit did not converge, when it used no more points than it has
    parameters, when a Tukey radius lies inside the noise, and on a part of a contour.

    `point_sigma` is the standard deviation of one point that `covariance` uses.
    `with_point_sigma` returns the same fit with that number known instead of estimated, for a
    fit through few points; it raises `ConfigError` for a negative or non-finite one."""

    @property
    def cx(self) -> float: ...
    @property
    def cy(self) -> float: ...
    @property
    def r(self) -> float: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def status(self) -> Optional[str]: ...
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def point_sigma(self) -> Optional[float]: ...
    def with_point_sigma(self, sigma: float) -> Circle: ...
    @staticmethod
    def known(
        center: Tuple[float, float],
        radius: float,
        covariance: Optional[ArrayF64] = None,
    ) -> Circle:
        """A circle that was not fitted here, such as a nominal one or a result read back from
        a file. A covariance of zeros says that it is exact. The residuals are 0. Raises
        `ValueError` for a number that is not finite, a radius that is not positive, or a
        covariance that is not symmetric or is negative in some direction: write one to a file
        with 8 digits or more, since rounding can make it impossible."""

@final
class Ellipse:
    """A fitted ellipse: centre `(cx, cy)`, semi-axes `a` and `b`, and the `angle` of the
    major axis in radians. `rms` and `max_dev` are the RMS and the largest distance of the
    `n_used` points the fit used.

    `status` is "converged"; "not_converged" when the fit ran out of `FitConfig.max_iters`:
    raise it, or check `rms` before using the result, and if more iterations do not help, use
    points from more of the outline; or "axis_limit" when `a` grew to its
    limit, because the points are too short or too flat an arc to say how long the ellipse
    is: use a circle or a line, or points from more of the outline.

    `covariance` is a (5, 5) array over `(cx, cy, a, b, angle)`, and otherwise as for
    `Circle`. For equal axes the variance of the angle is infinite. When the axes differ by
    less than about three of their standard deviations, `a` comes out too large and `b` too
    small, because the longer one is called `a`: fit a circle."""

    @property
    def cx(self) -> float: ...
    @property
    def cy(self) -> float: ...
    @property
    def a(self) -> float: ...
    @property
    def b(self) -> float: ...
    @property
    def angle(self) -> float: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def status(self) -> str: ...
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def point_sigma(self) -> Optional[float]: ...
    def with_point_sigma(self, sigma: float) -> Ellipse: ...

@final
class Line:
    """A fitted line through `(px, py)` along the unit direction `(dx, dy)`. `rms` and
    `max_dev` are the RMS and the largest orthogonal distance of the `n_used` points the
    fit used. `status` is as for `Circle`.

    `covariance` is a (2, 2) array over `(angle, offset)`: the direction in radians, and the
    displacement across the line at `(px, py)`, the centroid of the points used. At the
    distance `t` along the line, the variance across it is `offset + t² · angle`. Otherwise it
    is as for `Circle`.

    `extent` is where the points used begin and end along the line, from `(px, py)`."""

    @property
    def px(self) -> float: ...
    @property
    def py(self) -> float: ...
    @property
    def dx(self) -> float: ...
    @property
    def dy(self) -> float: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def status(self) -> Optional[str]: ...
    @property
    def extent(self) -> Tuple[float, float]: ...
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def point_sigma(self) -> Optional[float]: ...
    def with_point_sigma(self, sigma: float) -> Line: ...
    @staticmethod
    def known(
        p: Tuple[float, float],
        direction: Tuple[float, float],
        extent: Tuple[float, float],
        covariance: Optional[ArrayF64] = None,
    ) -> Line:
        """A line that was not fitted here, such as a datum with a known position or a result
        read back from a file. `direction` is made unit length. A covariance of zeros says
        that the line is exact. Raises `ValueError` for a number that is not finite, a
        direction without a length, an extent that ends before it begins, or a covariance that
        is not symmetric or is negative in some direction: write one to a file with 8 digits
        or more, since rounding can make it impossible."""

@final
class Rectangle:
    """A fitted rectangle: centre `(cx, cy)`, half the size `hx` along `angle` and `hy`
    across it, and the `angle` in radians. `corners` are the four corners. Side 0 is the one
    in the direction of `angle`, and the sides go around from +x to +y; side `k` runs from
    corner `k - 1` to corner `k`.

    `rms` and `max_dev` are the RMS and the largest distance of the `n_used` points from their
    side. `status` is "converged" or "not_converged". `covariance` is a (5, 5) array over
    `(cx, cy, hx, hy, angle)`, and otherwise as for `Circle`."""

    @property
    def cx(self) -> float: ...
    @property
    def cy(self) -> float: ...
    @property
    def hx(self) -> float: ...
    @property
    def hy(self) -> float: ...
    @property
    def angle(self) -> float: ...
    @property
    def corners(self) -> List[Tuple[float, float]]: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def status(self) -> str: ...
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def point_sigma(self) -> Optional[float]: ...
    def with_point_sigma(self, sigma: float) -> Rectangle: ...

@final
class Slot:
    """A fitted slot: two parallel sides closed by two half circles. `half_length` is the
    distance from the centre `(cx, cy)` to the centre of a round end, in `end_centers`;
    `radius` is that of the ends and half the width; `angle` is the direction in radians. The
    slot is `2 * (half_length + radius)` long.

    `rms` and `max_dev` are the RMS and the largest distance of the `n_used` points from their
    side or end. `status` is "converged" or "not_converged". `covariance` is a (5, 5) array
    over `(cx, cy, half_length, radius, angle)`, and otherwise as for `Circle`."""

    @property
    def cx(self) -> float: ...
    @property
    def cy(self) -> float: ...
    @property
    def half_length(self) -> float: ...
    @property
    def radius(self) -> float: ...
    @property
    def angle(self) -> float: ...
    @property
    def end_centers(self) -> List[Tuple[float, float]]: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def status(self) -> str: ...
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def point_sigma(self) -> Optional[float]: ...
    def with_point_sigma(self, sigma: float) -> Slot: ...

@final
class RectFit:
    """What `fit_rect` found: the rectangle through all points, and each of the four sides
    fitted alone. A side at an angle to the rectangle is a corner that is not square.

    `rect` is `None` when a side could not be fitted, or when the points do not run around a
    rectangle; `rect_error` then says why. `sides[k]` is `None` for a side that could not be
    fitted, with the reason in `side_errors[k]`."""

    rect: Optional[Rectangle]
    rect_error: Optional[str]
    sides: List[Optional[Line]]
    side_errors: List[Optional[str]]

@final
class SlotFit:
    """What `fit_slot` found: the slot through all points, and each side and round end fitted
    alone. An end that is not a half circle of the slot's width shows there.

    `slot` is `None` when a side or an end could not be fitted, or when the points do not run
    around a slot; `slot_error` then says why. A part that could not be fitted is `None`, with
    the reason in `side_errors` or `end_errors`."""

    slot: Optional[Slot]
    slot_error: Optional[str]
    sides: List[Optional[Line]]
    side_errors: List[Optional[str]]
    ends: List[Optional[Circle]]
    end_errors: List[Optional[str]]

# ---------------------------------------------------------------------------
# Dimensions between fitted features
# ---------------------------------------------------------------------------

@final
class Measured:
    """A dimension and its standard deviation, in the units of the features: a length, or an
    angle in radians. `sigma` is `None` when a feature has no covariance.

    `sigma` is the random error of the points carried through the fit and the dimension, to
    first order. **It is not a full uncertainty**: a biased edge, a lens or a scale error is not
    in it, and calipers that overlap make it too small (`Circle.covariance`). It assumes that
    the features are independent; two that share points vary together.

    First order fails near zero for a value that cannot be negative, such as a distance
    between points: within about two standard deviations of zero it reads too large on
    average, by up to 1.25 standard deviations.

    `status` is that of the fits the value is from, the first that is not "converged". Such a
    value is "uncertain" in `Tolerance.check` where it would pass."""

    @property
    def value(self) -> float: ...
    @property
    def sigma(self) -> Optional[float]: ...
    @property
    def status(self) -> str: ...
    def __new__(
        cls, value: float, sigma: Optional[float] = None, status: str = "converged"
    ) -> Measured: ...
    def with_allowance(self, allowance: float) -> Measured:
        """The same value with `allowance` added to `sigma` in quadrature.

        An allowance is one standard deviation of an error that `sigma` does not hold, such as
        the light on an edge or the calibration, in the same units. Add it before
        `Tolerance.check`. A value without a `sigma` stays without one. Raises `ConfigError`
        for a negative or non-finite `allowance`."""

@final
class MeasuredPoint:
    """A point and the (2, 2) `covariance` of its coordinates, or `None` when it is not
    known. `status` is that of the fits it is from, as in `Measured`."""

    def __new__(
        cls, x: float, y: float, covariance: Optional[ArrayF64] = None
    ) -> MeasuredPoint: ...
    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def status(self) -> str: ...

# A point argument: a shape stands for its centre, and a pair has no covariance.
PointLike = Union[MeasuredPoint, Circle, Ellipse, Rectangle, Slot, Tuple[float, float]]

@final
class Concentricity:
    """How far a circle is off a reference circle. `distance` is between the centres.
    `zone_diameter` is twice that, the diameter of the smallest zone around the reference
    centre that holds the other centre: a concentricity on a drawing limits this one."""

    distance: Measured
    zone_diameter: Measured

@final
class GapWidth:
    """The width of a `Gap` over the stretch where both edges have points, which is `length`
    long: in its `middle`, and the `smallest` and the `largest` at its two ends. `smallest` is
    negative when the edges cross within the stretch. For edges parallel to within the noise it
    is below `middle`, and `largest` above it, by chance alone."""

    middle: Measured
    smallest: Measured
    largest: Measured
    length: float

@final
class Gap:
    """Two edges measured against each other. `angle` is between them, 0 to π/2, also when
    there is no width. `width` is `None` when there is none, and `reject` then says why:
    "no_common_extent" when the edges do not face each other, or "too_oblique" when their
    angle is above `max_angle`."""

    angle: Measured
    width: Optional[GapWidth]
    reject: Optional[str]

@final
class Orientation:
    """The orientation of an edge. `zone` is the width of the zone, parallel or square to the
    reference, that holds a straight edge of the given length at the fitted angle: a drawing
    limits this one. The form of the edge is not in it. `angle` is the deviation in radians,
    positive from +x to +y."""

    zone: Measured
    angle: Measured

@final
class Tolerance:
    """The limits of a dimension, in its units. A limit is itself allowed, and `None` is no
    limit."""

    lower: Optional[float]
    upper: Optional[float]
    def __new__(
        cls, lower: Optional[float] = None, upper: Optional[float] = None
    ) -> Tolerance: ...
    def check(self, measured: Measured, k: float) -> str:
        """Compare `measured` with the limits, and leave out the zone of `k` standard
        deviations on either side of each limit. Returns "pass", "fail", or "uncertain" inside
        that zone.

        This is the idea of ISO 14253-1, and not a statement of conformity to it, because
        `sigma` holds random errors only. With `k = 0` it is a plain comparison, and `sigma` is
        not read. A value whose `status` is not "converged" is "uncertain" where it would pass,
        at any `k`.

        With `k = 2` and many points, about 1 in 40 parts that lie exactly on a limit pass. With
        few it is more: 1 in 7 for one point more than the fit has parameters, 1 in 17 for four
        more. Student's t gives the `k` that restores 1 in 40: 12.7, 4.3, 2.8 and 2.2 for 1, 2, 4
        and 10 points more. A `sigma` of 0, from points without noise, leaves no zone at all.

        Raises `ConfigError` for a negative or non-finite `k`, for limits that are not finite
        or in the wrong order, and for no limit at all; `ValueError` for a value that is not
        finite, and with `k` above 0 for a `sigma` that is missing. Neither passes."""

@final
class ContourRange:
    """A stretch of a contour outside its limits, from `ContourDeviation.outside`: the arc lengths
    of its first and last station on the nominal contour, and the signed deviation furthest from
    zero. Across the first vertex of a closed contour `s_start` is above `s_end`. The stretch
    itself reaches up to one spacing further on either side."""

    s_start: float
    s_end: float
    peak: float

@final
class ContourMotion:
    """The motion that `alignment="best_fit"` took out: from the measured points to where they fit
    the nominal contour best. The part itself is displaced the other way."""

    @property
    def angle(self) -> float:
        """Rotation in radians."""
    @property
    def shift(self) -> Tuple[float, float]:
        """How far the centre of the measured points was moved."""
    @property
    def largest(self) -> float:
        """The longest way that a measured point was moved."""
    def matrix(self) -> ArrayF64:
        """The (3, 3) transform from the measured points onto the nominal contour."""

@final
class ContourDeviation:
    """The deviation of an outline from a nominal contour, from `contour_deviation`, in the unit
    of the points.

    **The sign is that of `Curve`:** positive on the side of the normal `n = (-t_y, t_x)`, which is the
    inside of a closed contour of positive `Curve.signed_area()`. For an outer contour,
    `-deviation * np.sign(signed_area)` is positive where there is too much material. For a hole,
    `deviation * np.sign(signed_area)` is.

    `sigma` of the extremes is that of one point. On a perfect contour the largest `|d|` of
    independent points is about 2.7 `point_sigma` for 100 stations and 3.4 for 1000, so a good
    part reads too large, and with `k` at 4 a "fail" is rarely the work of noise alone."""

    @property
    def s(self) -> ArrayF64:
        """(N,): the arc length of each station on the nominal contour, NaN for a NaN station."""
    @property
    def deviation(self) -> ArrayF64:
        """(N,): the signed deviation at each station, NaN where nothing was measured."""
    @property
    def smallest(self) -> Measured:
        """The smallest signed deviation."""
    @property
    def largest(self) -> Measured:
        """The largest signed deviation."""
    @property
    def zone(self) -> Measured:
        """Twice the largest distance from the nominal contour, on either side: the width of the
        smallest zone with the nominal contour in its middle that holds all measured points. A
        drawing that tolerances the profile of a line limits this one."""
    @property
    def rms(self) -> float: ...
    @property
    def seen(self) -> float:
        """The share of the nominal contour that was seen, 0 to 1. A station stands for the contour
        half-way to its neighbours, and an unseen one is missing with that stretch. Nothing counts
        as seen where stations are further apart than `max_unseen`. It does not say how the unseen
        stations lie: whether a defect can hide is the question of `longest_unseen`, which alone
        decides on the status."""
    @property
    def longest_unseen(self) -> float:
        """The longest stretch of the nominal contour between two measured stations, or between
        one and an end of an open contour. Never 0: nothing is seen between two stations."""
    @property
    def motion(self) -> Optional[ContourMotion]:
        """The motion that was taken out, with `alignment="best_fit"`."""
    def outside(self, limits: Tolerance) -> List[ContourRange]:
        """The stretches outside `limits`, in the order of their arc length. The limits are those
        of the signed deviation, compared without `sigma`. A station without an edge ends a
        stretch, and so does a gap longer than `max_unseen`. While there is a stretch, `check` with
        the same limits does not pass. None does not mean that it passes: see `longest_unseen`.
        Raises `ConfigError` for limits that `Tolerance.check` refuses."""
    def check(self, limits: Tolerance, k: float) -> str:
        """Compare every station with `limits` by `Tolerance.check`: of `smallest` and `largest`,
        the worse of "pass", "uncertain" and "fail". It is never "pass" while `outside` finds a
        stretch, or while `longest_unseen` is above `max_unseen`, whatever `k` is. After a best
        fit a "fail" is not proof that no other position of the part lies within the limits."""

@final
class PoseFit:
    """A rigid or similarity transform fitted to point pairs: `dst ≈ T · src`.

    `tx`, `ty`, `rms` and `max_dev` are in the units of the points. `scale` is 1.0
    for a rigid fit. `covariance` is (3, 3) over `(angle, tx, ty)` for a rigid fit
    and (4, 4) over `(angle, tx, ty, ln scale)` for a similarity; it is `None` when
    the fit did not converge, when a Tukey radius lies inside the noise, and for a
    similarity fitted to two pairs."""

    @property
    def angle(self) -> float:
        """Rotation in radians, in (-pi, pi]."""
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
    def status(self) -> str:
        """"converged", or "not_converged" when the fit ran out of iterations."""
    @property
    def inliers(self) -> npt.NDArray[np.uint32]:
        """Indices of the pairs the fit used, ascending."""
    @property
    def covariance(self) -> Optional[npt.NDArray[np.float64]]: ...
    def point_covariance(self, x: float, y: float) -> Optional[npt.NDArray[np.float64]]:
        """(2, 2) covariance of the mapped point `T · (x, y)`."""

    def matrix(self) -> List[List[float]]:
        """The transform as a 3×3 homogeneous matrix."""

@final
class PoseConstraint:
    """How well edge points fix a pose, from `ShapeModel.constraint` and
    `ShapeMatch.constraint`. The score does not tell: a model that leaves the pose loose
    scores close to 1 in wrong places.

    An edge shows a motion across it and none along it. Each figure counts points: that
    many, each with its edge square to the motion, would fix it as well, with the rotation
    and the scale free within the range that is searched. `position` is for
    the weakest direction, which is `weakest_direction` in radians in (-pi/2, pi/2], in the
    frame of the model for a model and of the scene for a match. `angle` and `scale` count
    points at the farthest distance from the centre. `angle` is close to 0 for a disc.
    Below a `position` of about 4 wrong matches are common."""

    position: float
    weakest_direction: float
    angle: float
    scale: float

@final
class ShapeMatch:
    """One found instance of a `ShapeModel`. `(x, y)` is where the model's origin landed
    in the scene, `angle` is in radians in (-pi, pi], and `score` in [0, 1] is about 1
    minus the occluded fraction. `support` counts the model points that found a gradient;
    `level` is the pyramid level of the score. `constraint` says how well the edges found
    in the scene fix this pose; `find` always sets it."""

    x: float
    y: float
    angle: float
    scale: float
    score: float
    support: int
    level: int
    constraint: Optional[PoseConstraint]
    def matrix(self, origin: Tuple[float, float]) -> List[List[float]]:
        """The 2x3 matrix `[[a, b, tx], [c, d, ty]]` from the model frame to the scene, as
        nested lists. `origin` is `ShapeModel.origin`. The model frame is the reference image,
        unless the model has a `reference_angle` or comes from `resample_at`."""
    def reference_matrix(self) -> List[List[float]]:
        """The 2x3 matrix from the image the model was taught from to the scene, for any
        model: what `MetrologyModel.apply` places the objects with. A model from `resample_at`
        that an older release stored does not know that image: resample it again."""
    def model_frame_map(self, spec: CropSpec) -> Map:
        """The map that cuts this instance out of the scene, upright in the model frame.
        Pass it the scene with `Map.apply_with_mask(scene, border_mode="constant")`."""
    def model_frame_pose(self, spec: CropSpec) -> List[List[float]]:
        """The 2x3 matrix behind `model_frame_map`: model frame to scene, with the scale set
        to 1 when `spec.normalize_scale` is true."""

@final
class ComponentStats:
    """Size and position of one labelled component. `(cx, cy)` is its centroid.

    The bounding box is made of whole pixels, so it can be used as a region of interest:
    `bbox_x` and `bbox_y` are its first column and row, and `bbox_w` and `bbox_h` its numbers
    of columns and rows. They are whole numbers of type `float`: with
    `x, y, w, h = (int(v) for v in (s.bbox_x, s.bbox_y, s.bbox_w, s.bbox_h))` for the stats
    `s`, `img[y : y + h, x : x + w]` holds the component."""

    label: int
    pixel_count: int
    cx: float
    cy: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float

@final
class MinAreaRect:
    """The smallest rectangle around a component, pixel edges included. `width >= height`;
    `angle` is that of the long side in radians, in (-pi/2, pi/2]. `corners` run clockwise
    on screen.

    It is in pixel-centre coordinates, for measuring and drawing: an upright one around
    columns 4 to 9 runs from 3.5 to 9.5, where the bounding box has `bbox_x = 4` and
    `bbox_w = 6`."""

    cx: float
    cy: float
    width: float
    height: float
    angle: float
    corners: List[Tuple[float, float]]

@final
class BoundaryLoop:
    """One closed boundary of a labelled region, along the edges between pixels.

    `points` are its corners at half-pixel coordinates; the last joins the first. The
    region is on the right of travel on screen. `parent` is the index of a hole's outer
    loop in the returned list. `signed_area` is the enclosed pixel count, negative for a
    hole. `on_border[i]` flags the segment from point `i` as lying on the image border,
    and `is_clipped` says whether any does."""

    label: int
    kind: str  # "outer" or "hole"
    parent: Optional[int]
    points: PointsF32
    on_border: npt.NDArray[np.bool_]
    is_clipped: bool
    signed_area: float

@final
class IsoContour:
    """One contour of a level: a closed loop, or a chain that ends at the outermost pixel
    centres (`closed` is `False`). `points` are in pixel-centre coordinates."""

    points: PointsF32
    closed: bool

@final
class GrayFeatures:
    """Grey values of one labelled region, from `gray_features`.

    `mean`, the standard deviation `std` (over all its pixels), `min` and `max` are in grey levels.
    `weighted_centroid` is the mean position `(x, y)` weighted with the grey values, or `None`
    when one is negative or all are 0; subtract a bright background first, which draws it to
    the middle of the region. `contrast` is the region's mean less that of the ring around it,
    or `None` when the ring has no pixel."""

    label: int
    pixel_count: int
    mean: float
    std: float
    min: float
    max: float
    weighted_centroid: Optional[Tuple[float, float]]
    contrast: Optional[float]

@final
class InscribedCircle:
    """The largest circle inside one labelled region: centre `(cx, cy)` on a pixel, and radius
    `r`, the distance to the nearest pixel outside less half a pixel."""

    label: int
    cx: float
    cy: float
    r: float

@final
class ImageCheck:
    """Exposure and sharpness of an image, from `check_image`.

    `clipped_dark` and `clipped_bright` are the shares, 0 to 1, of the `pixels` looked at that
    are at or beyond the black and the white level. A percentile is a value of the image that
    so many percent of the pixels do not exceed.

    `sharpness` is the root mean square of the gradient divided by the standard deviation of
    the grey values, in 1/px. It does not depend on exposure, but on the content and the noise:
    compare it with that of a sharp image of the same scene. `None` for an image of one value,
    or without a pixel whose four neighbours count too."""

    pixels: int
    clipped_dark: float
    clipped_bright: float
    mean: float
    percentile_1: float
    median: float
    percentile_99: float
    sharpness: Optional[float]

@final
class ShadingCorrection:
    """Takes the unevenness of lighting and lens out of images: `(pixel - dark) * gain`.

    It keeps the mean level: an even surface becomes `level` everywhere, the mean of
    `flat - dark`. The gain is at most `max_gain`, so a pixel that got no light is not
    amplified without limit; `limited` counts the pixels that would need more and are
    corrected only in part. Build it once and `apply` it to every frame."""

    @staticmethod
    def from_flat(
        flat: ImageAny, dark: Optional[ImageAny] = None, *, max_gain: float = 10.0
    ) -> ShadingCorrection:
        """From an image of an even surface and, if the camera has a black level, one with the
        light off, of the same dtype. Average several frames to keep their noise out."""
    @staticmethod
    def from_image(
        img: ImageAny,
        model: str = "plane",
        *,
        sigma: Optional[float] = None,
        mask: Optional[MaskIn] = None,
        max_gain: float = 10.0,
    ) -> ShadingCorrection:
        """From the image itself. Mask the parts out: every pixel where `mask` is not 0 is
        taken for evenly bright background, and a part among them makes the result less even
        than the image was. It is meant for a background that fills most of the image.
        `model` is "plane", "quadric" for light that is brightest in the middle, or
        "gaussian" with `sigma` pixels, which must be larger than the parts. Raises
        `ValueError` when a fitted plane or quadric is not above 0 in the whole image."""
    @property
    def level(self) -> float:
        """The grey level that an even surface gets."""
    @property
    def limited(self) -> int:
        """The number of pixels that would need more than `max_gain`."""
    @property
    def gain(self) -> npt.NDArray[np.float32]:
        """The gain of every pixel. A new array at each access."""
    def apply(self, img: ImageAny) -> ImageAny:
        """The corrected image, in the dtype of `img`. An integer result is rounded and kept
        within its range."""

@final
class BlobFeatures:
    """Shape measurements of one labelled component, in pixels and radians.

    Position and bounding box are as in `ComponentStats`. `mu20`, `mu11` and `mu02` are
    central moments; `orientation`, `semi_major` and `semi_minor` describe the ellipse
    with the same moments, and `elongation` is the ratio of its axes. `circularity`,
    `solidity` (against the convex hull) and `rectangularity` (against `min_area_rect`)
    are in [0, 1]. `convex_hull` runs clockwise on screen."""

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

@final
class MeasureEdge:
    """One caliper edge. `t` is the position along the scan, in pixels: the
    distance from `start` for a strip, the signed distance from the centre for
    rect and radial calipers, the arc length from `angle_start` for an arc."""

    x: float
    y: float
    t: float
    amplitude: float
    polarity: str

@final
class MeasurePair:
    """Two edges of opposite polarity: one bar or gap. `(cx, cy)` is the midpoint and
    `width` the distance along the scan, in pixels."""

    first: MeasureEdge
    second: MeasureEdge
    cx: float
    cy: float
    width: float

@final
class CorrMatch:
    """One `corr.find`/`find_topk` match. Not `ShapeMatch`: `score` is a raw
    correlation coefficient, not `1 - occluded_fraction`, and there is no
    scale. `(x, y)` is the template's centre, and `angle` is in radians. Both are refined to a
    fraction of a pixel, and `score` is that of the best whole pixel before it.

    `covariance` is the `(3, 3)` covariance of x, y (px) and the angle (radians) from the noise
    of the two images; the row and column of the angle are 0 without a rotation search. `fixed`
    is `False` where a standard deviation is more than 0.15 px in some direction, a turn counted as
    the rms movement of the template's pixels: on a straight edge or stripes, along which the
    position is arbitrary at a high score, on a round template that is searched turned, and on
    texture too weak for the noise. It can be `True` all the same on an edge that no lens blurred
    (a Gaussian of less than 0.3 px) or that is drawn without noise. A part that looks the same
    after some turn, such as a square, matches at any of these turns, and is fixed at each."""

    x: float
    y: float
    angle: float
    score: float
    fixed: bool
    @property
    def covariance(self) -> Optional[ArrayF64]: ...

@final
class Displacement:
    """`corr.displacement` result: `(dx, dy)` in pixels plus the stage-1
    (ZNCC) score — Lucas-Kanade refines the shift only, it has no score of
    its own.

    Check `status` first; only `"accepted"` is a measurement:
    - `"low_texture"`: the window, or every place it was compared with, is flat. `dx`, `dy`
      and `score` are `None`;
    - `"low_score"`: the best score is below `DisplacementConfig.min_score`;
    - `"search_boundary"`: the window matches better just outside `search` than inside it.
      Raise `search` to the largest motion you expect;
    - `"image_edge"`: the window was found against an edge of `curr`. A placement further out
      cannot be checked there: the shift is right, or too short because the content left the
      image in part;
    - `"not_fixed"`: the standard deviation of the shift is more than 0.15 px in some direction
      that was searched. The texture runs in one direction, as at a straight edge, or is too
      weak for the noise. An edge that no lens blurred (a Gaussian of less than 0.3 px) or that
      is drawn without noise can still be `"accepted"`.

    With `"low_score"` and `"search_boundary"` the shift is the best place inside `search`,
    without the refinement, and `covariance` is `None`. Else that is the `(2, 2)` covariance of
    `(dx, dy)` in px², from the noise of the two images. Its eigenvector with the largest
    eigenvalue is the direction that is fixed least."""

    dx: Optional[float]
    dy: Optional[float]
    score: Optional[float]
    status: str
    @property
    def covariance(self) -> Optional[ArrayF64]: ...

@final
class ScaleEstimate:
    """One `estimate_scale_*` answer. `score`'s meaning differs between
    estimators (a fill-fraction diagnostic for moments, a ZNCC correlation
    score for log-polar) -- see each function's own docs, not this class.

    Experimental: may change in any minor release."""

    scale: float
    angle: Optional[float]
    score: float

# ---------------------------------------------------------------------------
# measure / metrology
# ---------------------------------------------------------------------------

@final
class MetrologyShape:
    """A nominal shape in model coordinates. Construct it with the static method of its kind;
    `kind` says which, and only that shape's fields have meaning. Angles are in radians."""

    kind: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    center: Tuple[float, float]
    radius: float
    arc: Optional[Tuple[float, float]]
    semi_axes: Tuple[float, float]
    half_size: Tuple[float, float]
    half_length: float
    angle: float
    @staticmethod
    def line(a: Tuple[float, float], b: Tuple[float, float]) -> MetrologyShape:
        """A segment from `a` to `b`; its calipers scan across it."""
    @staticmethod
    def circle(
        center: Tuple[float, float],
        radius: float,
        arc: Optional[Tuple[float, float]] = None,
    ) -> MetrologyShape:
        """A circle, or with `arc = (start, extent)` in radians only that part of it; its
        calipers scan radially."""
    @staticmethod
    def ellipse(
        center: Tuple[float, float], semi_axes: Tuple[float, float], angle: float = 0.0
    ) -> MetrologyShape:
        """An ellipse with the `semi_axes` along and across `angle`, in either order. Its
        calipers scan across the outline at equal distances along it. Where the outline is
        sharply curved, at the tips of a flat ellipse, the averaging half-width is limited to a
        third of its radius."""
    @staticmethod
    def rectangle(
        center: Tuple[float, float], half_size: Tuple[float, float], angle: float = 0.0
    ) -> MetrologyShape:
        """A rectangle with square corners, half its size along and across `angle`. At least 8
        calipers are shared out evenly over the four sides, scan outwards and keep clear of the
        corners by `MetrologyObject.corner_margin`."""
    @staticmethod
    def slot(
        center: Tuple[float, float],
        half_length: float,
        radius: float,
        angle: float = 0.0,
    ) -> MetrologyShape:
        """Two parallel sides along `angle`, `2 * radius` apart, closed by two half circles whose
        centres are `half_length` from `center`. At least 12 calipers are shared out over the two
        sides and the two ends, and keep clear of the points where they meet by
        `MetrologyObject.corner_margin`."""

@final
class MetrologyObject:
    """One nominal shape and how to measure it; `None` means the default.

    `n_calipers` (32) calipers are spread along the shape. Each reaches
    `caliper_half_len` (10) either side of it and averages over `caliper_half_width` (5)
    either side of its axis, in model units. `corner_margin` (3) is the clearance between a
    caliper and the corner of a rectangle, or the point where a side of a slot turns into its
    end; other shapes ignore it. `min_share` (0.5) is the least share of the calipers that the
    fit must use to count as "converged"; 0 accepts any. A length of 0 or less, of a caliper or of the
    shape, is a mistake in the object, and `MetrologyModel.add` raises `ConfigError`. `measure` defaults to a `MeasureConfig` that takes the strongest edge,
    `fit` to `FitConfig()`.

    The calipers overlap on an outline shorter than 32 × 10 px, and the fit then states too
    small a covariance (`Circle`). Lower `n_calipers` or `caliper_half_width` when you read
    it."""

    shape: MetrologyShape
    n_calipers: int
    caliper_half_len: float
    caliper_half_width: float
    measure: MeasureConfig
    fit: FitConfig
    corner_margin: float
    min_share: float
    def __new__(
        cls,
        shape: MetrologyShape,
        n_calipers: Optional[int] = None,
        caliper_half_len: Optional[float] = None,
        caliper_half_width: Optional[float] = None,
        measure: Optional[MeasureConfig] = None,
        fit: Optional[FitConfig] = None,
        corner_margin: Optional[float] = None,
        min_share: Optional[float] = None,
    ) -> MetrologyObject: ...

@final
class MetrologyResult:
    """One measured object, in image coordinates. The field named by `kind` ("line",
    "circle", "ellipse", "rectangle" or "slot") holds the fit; `hits` the edge of every caliper
    that found one, and `inliers` the indices into `hits` of those the fit used, in ascending
    order. `rms` and `max_dev` are in pixels. The fit used `n_used` of the `n_placed` calipers.

    `status` is that of the fit: see `Circle`. It is "low_coverage" where a converged fit used
    less than `MetrologyObject.min_share` of the calipers: the rest of the object may be
    covered, and `rms` does not show how far the shape is off. It is "incomplete" for a rectangle or slot of
    which some part was not found: `rectangle.sides`, or `slot.sides` and `slot.ends`, hold the
    parts that were, and `inliers` is empty. `MetrologyModel.explain` says for each caliper why
    it found nothing."""

    kind: str
    line: Optional[Line]
    circle: Optional[Circle]
    ellipse: Optional[Ellipse]
    rectangle: Optional[RectFit]
    slot: Optional[SlotFit]
    rms: float
    max_dev: float
    n_placed: int
    n_used: int
    status: str
    hits: List[MeasureEdge]
    inliers: List[int]

@final
class MetrologyError:
    """Stands in the results for an object that could not be measured; `message` says
    why, and names `full_scale` when no edge could pass the threshold."""

    message: str

@final
class CaliperPlacement:
    """Where one caliper of a `MetrologyModel` sits at a fixture pose, without
    measuring — see `MetrologyModel.layout`. `kind` is `"rect"` or `"radial"`;
    `radius` is set only for `"radial"` placements, where `center` is the
    own centre of the circle under the caliper (not the caliper's position on it): of a
    circle object, of a slot's end, or the circle of curvature of an ellipse."""

    object_index: int
    caliper_index: int
    kind: str
    center: Tuple[float, float]
    angle: float
    half_len: float
    half_width: float
    radius: Optional[float]

@final
class MetrologyModel:
    """Nominal shapes measured together at the pose where a part was found.

    `add` the shapes as they lie in the image that the part was taught from, then call
    `apply(image, match)` with a match of `ShapeMatcher.find`.

    A pose from elsewhere is given as numbers: a model point `p` lands at
    `(x, y) + scale * R(angle) * (p - origin)`, with `angle` 0 and `scale` 1 by default.
    From a `ShapeModel` with a `reference_angle`, `angle` is that of the match less that one.
    `origin` is the model point that lands at `(x, y)`, by default `(0, 0)`. Leaving it out
    raises `ConfigError` when the shapes do not lie around `(0, 0)`, since they would land beside
    the part. At `(0, 0)` without a turn or a scale, shapes are measured where they were
    drawn."""

    def __new__(cls) -> MetrologyModel: ...
    def add(self, object: MetrologyObject) -> int:
        """Add an object and return its index in the results. Raises `ConfigError` for one that
        no image can be measured with: too few calipers, a length of 0 or less, a setting that
        `Caliper` or a fit refuses."""
    @property
    def num_objects(self) -> int:
        """How many objects were added."""
    @overload
    def apply(self, image: ImageAny, x: ShapeMatch, y: None = None) -> List[Union[MetrologyResult, MetrologyError]]: ...
    @overload
    def apply(
        self,
        image: ImageAny,
        x: float,
        y: float,
        angle: Optional[float] = None,
        scale: Optional[float] = None,
        *,
        origin: Optional[Tuple[float, float]] = None,
    ) -> List[Union[MetrologyResult, MetrologyError]]:
        """Measure every object at a match, or at the pose `x`, `y`, ... Returns one entry per object, in the order
        added: a `MetrologyResult`, or a `MetrologyError` for an object that failed."""
    @overload
    def layout(self, x: ShapeMatch, y: None = None) -> List[Union[List[CaliperPlacement], MetrologyError]]: ...
    @overload
    def layout(
        self,
        x: float,
        y: float,
        angle: Optional[float] = None,
        scale: Optional[float] = None,
        *,
        origin: Optional[Tuple[float, float]] = None,
    ) -> List[Union[List[CaliperPlacement], MetrologyError]]:
        """Where every caliper sits at a match or a pose, as in `apply`, without an image. Use it to draw them.
        Returns one entry per object, in the order added: its placements in caliper order, or a
        `MetrologyError` that says why the object has no place, as `apply` returns it."""
    @overload
    def explain(self, image: ImageAny, x: ShapeMatch, y: None = None) -> List[ObjectTrace]: ...
    @overload
    def explain(
        self,
        image: ImageAny,
        x: float,
        y: float,
        angle: Optional[float] = None,
        scale: Optional[float] = None,
        *,
        origin: Optional[Tuple[float, float]] = None,
    ) -> List[ObjectTrace]:
        """`apply` and `Caliper.explain` in one pass: per object, what `apply`
        returns plus every caliper's placement and trace."""
        ...

@final
class ObjectTrace:
    """One object of a `MetrologyModel`, measured and explained. `result` is
    what `apply` returns for it; `calipers` holds one `CaliperDiagnostics` per
    caliper, in caliper order."""

    object_index: int
    result: Union[MetrologyResult, MetrologyError]
    calipers: List[CaliperDiagnostics]

@final
class CaliperDiagnostics:
    """One caliper of an `ObjectTrace`: where it sat (`placement`, as `layout`
    reports it) and what it computed (`trace`). The caliper hit when
    `trace.edges` is not empty, and its first edge is the one the fit used."""

    placement: CaliperPlacement
    trace: CaliperTrace

@final
class Caliper:
    """A reusable caliper. Construct with `rect`, `arc`, `radial` or `strip`;
    `move_to_rect`, `move_to_arc`, `move_to_radial` and `move_to_strip`
    reposition it, keeping its config and scratch buffers. All of them raise `ConfigError` for a
    placement and a config that no image can be measured with: a NaN or infinite number, a
    length or a radius that is not positive, a negative half-width, or a scan of more than 4
    million samples. A move that raises leaves
    the caliper where it was."""

    @staticmethod
    def rect(
        center: Tuple[float, float],
        angle: float,
        half_len: float,
        half_width: float,
        config: Optional[MeasureConfig] = None,
    ) -> Caliper:
        """Scans along `angle` (radians) from `-half_len` to `half_len` about `center`, and
        averages over `half_width` either side. For straight edges. A `half_width` of 0
        reads a single line, here and below."""
    @staticmethod
    def arc(
        center: Tuple[float, float],
        radius: float,
        angle_start: float,
        angle_extent: float,
        half_width: float,
        config: Optional[MeasureConfig] = None,
    ) -> Caliper:
        """Scans along a circular arc from `angle_start` over `angle_extent` (radians) and
        averages radially. For features that cross the circle, such as gear teeth. An
        edge's `t` is the arc length travelled from `angle_start`, for either sign of
        `angle_extent`."""
    @staticmethod
    def radial(
        center: Tuple[float, float],
        radius: float,
        angle: float,
        half_len: float,
        half_width: float,
        config: Optional[MeasureConfig] = None,
    ) -> Caliper:
        """Scans along the radius at `angle`, `half_len` either side of `radius`, and averages
        along the arc. For the circle's own edge."""
    @staticmethod
    def strip(
        start: Tuple[float, float],
        end: Tuple[float, float],
        half_width: float = 0.0,
        samples: Optional[int] = None,
        across: Optional[int] = None,
        config: Optional[MeasureConfig] = None,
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
    ) -> None:
        """Move to a rectangle; the arguments are those of `rect`."""
    def move_to_arc(
        self,
        center: Tuple[float, float],
        radius: float,
        angle_start: float,
        angle_extent: float,
        half_width: float,
    ) -> None:
        """Move to an arc; the arguments are those of `arc`."""
    def move_to_radial(
        self,
        center: Tuple[float, float],
        radius: float,
        angle: float,
        half_len: float,
        half_width: float,
    ) -> None:
        """Move to a radial placement; the arguments are those of `radial`."""
    def move_to_strip(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        half_width: float = 0.0,
        samples: Optional[int] = None,
        across: Optional[int] = None,
    ) -> None:
        """Move to a strip; the arguments are those of `strip`."""
    def measure(self, img: ImageAny) -> CaliperEdges:
        """The edges at the current placement, in scan order. Empty when there is none, and
        `reject` says why."""
    def measure_pairs(self, img: ImageAny) -> CaliperPairs:
        """Every bar and gap at the current placement. Empty with a `reject` when there is no
        edge, and without one when no two edges form a pair. To see why, call
        `explain` on a caliper with `select="all"` and `polarity="any"`: its trace lists
        every edge found and the response it was found in."""
    def profile(self) -> List[float]:
        """The averaged profile of the last measurement, before smoothing."""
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
        """Measure and keep every intermediate."""
        ...

@final
class CaliperEdges:
    """What `Caliper.measure` found: a sequence of `MeasureEdge`s in scan order, also in
    `edges`. It is empty when nothing was found, and `reject` then says why:
    `"profile_too_short"`, `"no_edge"`, `"wrong_polarity"`, `"too_oblique"`, `"off_image"`,
    `"incomplete_sequence"`, `"low_contrast"` or `"no_crossing"`. `hint` is set when no edge
    could pass the threshold in what was read, as with a threshold for 0 to 255 on an image of
    0 to 1, and names the `full_scale` to state. `==` compares with a list, item by item."""

    @property
    def edges(self) -> List[MeasureEdge]: ...
    @property
    def reject(self) -> Optional[str]: ...
    @property
    def hint(self) -> Optional[str]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: int, /) -> MeasureEdge: ...
    def __iter__(self) -> Iterator[MeasureEdge]: ...

@final
class CaliperPairs:
    """What `Caliper.measure_pairs` found: a sequence of `MeasurePair`s in scan order, also in
    `pairs`. `reject` and `hint` are as in `CaliperEdges`, and `reject` is `None` for edges of
    which no two form a pair. `==` compares with a list, item by item."""

    @property
    def pairs(self) -> List[MeasurePair]: ...
    @property
    def reject(self) -> Optional[str]: ...
    @property
    def hint(self) -> Optional[str]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, key: int, /) -> MeasurePair: ...
    def __iter__(self) -> Iterator[MeasurePair]: ...

@final
class CaliperTrace:
    """Everything one caliper measurement computed. `edges`, `reject` and `hint` are
    those of `measure`; `spacing` is what `Caliper.spacing()` reports."""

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
    hint: Optional[str]

@final
class LevelEdge:
    """An edge located as a level crossing."""

    x: float
    before: float
    after: float
    level: float
    iterations: int

class ConfigError(ValueError):
    """A setting or an argument has no meaning, whatever the image: a NaN, a range that ends
    before it starts, an unknown name. Correct the call. An image or an array that cannot be
    processed is a plain `ValueError`."""

@final
class RibbonCap:
    """A measured ribbon end's rim. `rim` is (K, 2), one point per ray, from the wall on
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

@final
class RibbonEnd:
    """One end of a tracked ribbon. `station` indexes the tracked ribbon's arrays at the
    station whose walls the rim starts from (`None` without walls, and from
    `RibbonCapper.measure`). `cap` is the measured
    rim, or `None` with `reject` naming why: "no_walls", "geometry", "unobserved",
    "weak" (in an image of 0 to 1 for a `saturation` without its `full_scale`) or "open".
    The outline at this end is the walls up to `station`, then the
    rim; the stations beyond it, noise pairs past the end included, stay in the arrays."""

    station: Optional[int]
    cap: Optional[RibbonCap]
    reject: Optional[str]

@final
class RibbonEnds:
    """Both ends of a tracked ribbon: `start` at the prior's first point, `end` at its
    last."""

    start: RibbonEnd
    end: RibbonEnd

@final
class RibbonSolve:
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

@final
class RibbonPass:
    """One tracking pass. `longest_gap` is in px; `solve` is `None` when the pass
    found too few pairs to solve and left the curve where it was. With coupled
    pairing, `path_margin` is the pass's whole-call margin (the first pass's window is
    the prior's, so its margin flags a competing line; later passes do not compute
    it) and `path_evidence` the path's mean gain per px over absence; both are `None`
    with per-station pairing."""

    n_valid: int
    support: float
    longest_gap: float
    solve: Optional[RibbonSolve]
    rejects: Dict[str, int]
    path_margin: Optional[float]
    path_evidence: Optional[float]

@final
class TrackedRibbon:
    """A tracked ribbon, one array row per station of the refined curve. `centerline`
    is the next call's prior as it stands. `offset`, `width`, `confidence`, `center`,
    `first` and `second` (the edges on the -n and +n sides) come from the final stage
    and are NaN where it rejected; `reject` names the reason there. The statistics are
    `None` without a hit. `stop` is "converged" (the last solved correction was below
    `tol` and applied in full), "pass_limit" or "too_few_valid"; it says the loop
    stopped, while `center_rms` and `center_max_dev` say whether the curve sits on the
    ribbon. `rejects` counts the final stage's rejections by reason, in a fixed order.
    With coupled pairing, `margin` is each station's max-marginal margin (NaN where the
    path found no wall), `wall` the one wall of a "one_sided" station (NaN elsewhere)
    and `wall_side` its side, "first" or "second"; `path_margin` and `path_evidence`
    score the final stage's path. With per-station pairing they are NaN and `None`.

    No value says that the line found is the ribbon. `support` and `passes[0].path_evidence`
    together say how good a line it is: on cracks in concrete, at least 0.55 and 0.4 still
    accept 32% of the calls that followed another line. `hint` is set when no station could
    have had an edge, as in `CaliperEdges`."""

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
    passes: List[RibbonPass]
    ends: Optional[RibbonEnds]
    hint: Optional[str]

@final
class EdgeCaliper:
    """The strip caliper an `EdgeTracker` measures each station with. `derivative`
    is "derivative_of_gaussian", "smooth_then_central" or "continuous" (default); `border_mode` is "clamp",
    "reflect101" or "constant"; `off_image` is "fill" or "reject". `threshold` is a response
    per px of scan at any `step`. `half_width` defaults to 1 px; the other defaults are those of `MeasureConfig`."""

    half_width: float
    threshold: Contrast
    max_obliquity: float
    sigma: float
    step: float
    border_mode: str
    border_constant: float
    derivative: str
    kernel_radius_px: float
    off_image: str
    def __new__(
        cls,
        half_width: Optional[float] = None,
        threshold: Optional[Contrast] = None,
        max_obliquity: Optional[float] = None,
        sigma: Optional[float] = None,
        step: Optional[float] = None,
        border_mode: Optional[str] = None,
        border_constant: Optional[float] = None,
        derivative: Optional[str] = None,
        kernel_radius_px: Optional[float] = None,
        off_image: Optional[str] = None,
    ) -> EdgeCaliper: ...

@final
class EdgeExpectation:
    """Where along the normal an `EdgeTracker` expects its edge: `offset` from the
    prior along +n and the scoring `width`, px; `weight` is the largest penalty, in
    units of a saturated edge's score. Defaults: 0, 7 and 1."""

    offset: float
    width: float
    weight: float
    def __new__(
        cls,
        offset: Optional[float] = None,
        width: Optional[float] = None,
        weight: Optional[float] = None,
    ) -> EdgeExpectation: ...

@final
class EdgeCoupling:
    """The costs of an `EdgeTracker`'s coupled selection. `absent_level` is a
    derivative response per px; `max_slope` is px of offset per px of curve;
    `bin_px` is the offset grid. Defaults: `absent_level`
    `Contrast.gray_levels(4)`, `stiffness` 0.2, `max_slope`
    1, `switch_cost` 2, `bin_px` 0.5."""

    absent_level: Contrast
    stiffness: float
    max_slope: float
    switch_cost: float
    bin_px: float
    def __new__(
        cls,
        absent_level: Optional[Contrast] = None,
        stiffness: Optional[float] = None,
        max_slope: Optional[float] = None,
        switch_cost: Optional[float] = None,
        bin_px: Optional[float] = None,
    ) -> EdgeCoupling: ...

@final
class EdgeTrackTuning:
    """How an `EdgeTracker` smooths and when it rejects a run. `loss` is "none",
    "huber" (default) or "tukey" with `loss_scale` (1) in px; `max_gap` is px or `None`
    (default, no limit). Other defaults: `tension_px` 0, `bending_px` 4, `irls_iters` 5,
    `tangent_window_px` 10, `min_support` 0.2, `margin_tol_px` 2."""

    tension_px: float
    bending_px: float
    loss: str
    loss_scale: float
    irls_iters: int
    tangent_window_px: float
    min_support: float
    max_gap: Optional[float]
    margin_tol_px: float
    def __new__(
        cls,
        tension_px: Optional[float] = None,
        bending_px: Optional[float] = None,
        loss: Optional[str] = None,
        loss_scale: Optional[float] = None,
        irls_iters: Optional[int] = None,
        tangent_window_px: Optional[float] = None,
        min_support: Optional[float] = None,
        max_gap: Optional[float] = None,
        margin_tol_px: Optional[float] = None,
    ) -> EdgeTrackTuning: ...

@final
class EdgeTrackConfig:
    """What an `EdgeTracker` follows and how. `polarity` is required: "rising",
    "falling" or "any" along each scan from -n to +n (with "any" on a thin bar the
    wall followed is arbitrary). `selection` is "coupled" (default, with
    `coupling`'s costs) or "independent". `expected` defaults to an
    `EdgeExpectation` on the prior; `None` removes it, and with it what keeps a
    parallel edge from taking the curve. `spacing` defaults to 4 px, `max_offset` to
    10 px and `saturation`, the response per px at which an edge's score is half its ceiling,
    to `Contrast.gray_levels(10)`."""

    polarity: str
    spacing: float
    max_offset: float
    caliper: EdgeCaliper
    saturation: Contrast
    expected: Optional[EdgeExpectation]
    selection: str
    coupling: EdgeCoupling
    tuning: EdgeTrackTuning
    def __new__(
        cls,
        polarity: str,
        spacing: Optional[float] = None,
        max_offset: Optional[float] = None,
        caliper: Optional[EdgeCaliper] = None,
        saturation: Optional[Contrast] = None,
        expected: Optional[EdgeExpectation] = EdgeExpectation(),
        selection: Optional[str] = None,
        coupling: Optional[EdgeCoupling] = None,
        tuning: Optional[EdgeTrackTuning] = None,
    ) -> EdgeTrackConfig: ...

@final
class TrackedEdge:
    """A tracked edge, as arrays with one entry per station. `curve` is the refined
    curve, bridged across stations without an observation; `closed` says whether its
    last point joins its first. `edge`, `offset`,
    `strength`, `residual` and `weight` are the native observations, NaN where
    `observed` is False; `station_reject` names the reason there. `margins` is
    finite, or NaN where there is no observation or no competing answer. `reject` is `None`, "too_few_observed" or
    "gap_too_long". `hint` is set when no station could have had an edge, as in
    `CaliperEdges`."""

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
    hint: Optional[str]

@final
class EdgeTrace:
    """An edge tracker's run, explained. `result` is what `track` returns; the rest
    has one entry per station: `windows` (N, 2) of offsets (lo, hi), the strips'
    ends, and each strip's `CaliperTrace`."""

    result: TrackedEdge
    windows: PointsF32
    strip_starts: PointsF32
    strip_ends: PointsF32
    calipers: List[CaliperTrace]

@final
class EdgeTracker:
    """Follows one edge along a prior curve, open or closed. Raises `ConfigError` for
    an invalid config."""

    config: EdgeTrackConfig
    def __new__(cls, config: EdgeTrackConfig) -> EdgeTracker: ...
    def track(
        self,
        image: ImageAny,
        prior: PointsIn,
        mask: Optional[MaskIn] = None,
        closed: bool = False,
    ) -> TrackedEdge:
        """Track along `prior`, an (N, 2) polyline: open, or with `closed=True` a loop
        whose last point joins its first, tracked once round with no seam. Zeros of
        `mask`, an array the image's size, carry no evidence. A missing edge is a result with
        its stations rejected; a bad prior or a mask of another size raises
        `ValueError`. Reject reasons are the caliper's ("no_edge", "off_image", ...),
        "masked", "offset" or "absent"."""
        ...
    def explain(
        self,
        image: ImageAny,
        prior: PointsIn,
        mask: Optional[MaskIn] = None,
        closed: bool = False,
    ) -> EdgeTrace:
        """`track` with every station's evidence kept."""
        ...

@final
class RibbonTracker:
    """Tracks a ribbon along a prior curve and measures its position and width along the
    refined curve. Raises `ConfigError` for an invalid config."""

    config: RibbonConfig
    def __new__(cls, config: Optional[RibbonConfig] = None) -> RibbonTracker: ...
    def track(
        self,
        image: ImageAny,
        prior: PointsIn,
        mask: Optional[MaskIn] = None,
    ) -> TrackedRibbon:
        """Track from `prior`, an (N, 2) float32 or float64 polyline in any memory
        layout. A same-sized mask excludes zeros and requires continuous
        derivatives in both stages. A missing ribbon is a result
        with every station rejected; a prior with fewer than two points, a non-finite
        point or no length raises `ValueError`. Reject reasons are the caliper's
        (`"no_edge"`, `"off_image"`, ...) or the pair gates' (`"no_pair"`, `"width"`,
        `"offset"`, `"clearance"`, `"ambiguous"`), and with coupled pairing the path's
        (`"absent"`, `"one_sided"`)."""
        ...
    def explain(
        self,
        image: ImageAny,
        prior: PointsIn,
        mask: Optional[MaskIn] = None,
    ) -> RibbonTrace:
        """`track` with every station's evidence kept: `result` is what `track`
        returns for the same arguments. A rejected station is part of the trace,
        never an exception; a bad prior raises `ValueError` as in `track`."""
        ...

@final
class RibbonCapper:
    """Measures one end of a ribbon from its walls' last points. Raises `ConfigError` for
    an invalid config."""

    config: RibbonCapConfig
    def __new__(cls, config: Optional[RibbonCapConfig] = None) -> RibbonCapper: ...
    def measure(
        self,
        image: ImageAny,
        walls: Tuple[Tuple[float, float], Tuple[float, float]],
        heading: Tuple[float, float],
        polarity: str = "light",
        mask: Optional[MaskIn] = None,
    ) -> RibbonEnd:
        """Measure the end whose last wall points are `walls` (-n side, then +n side),
        heading towards the end along `heading`. `polarity` is "light" (default) or
        "dark"; the mask's zeros carry no evidence. The result has the `cap`, or the
        `reject` that says why the end was not measured: "geometry" (the walls or the heading
        are degenerate), "unobserved" (too few rays observed), "weak" (too little evidence
        along the rim) or "open" (no end closes the walls within the search)."""
        ...

@final
class RibbonTrace:
    """A ribbon tracker's run, explained. `result` is what `track` returns;
    `passes` has one `RibbonPassTrace` per tracking pass, parallel to
    `result.passes`; `measure` has one `RibbonStationTrace` per station of the
    final stage, parallel to `result`'s arrays. `start_cap` and `end_cap` explain
    each measured end, `None` when the ends are off or the end had no walls."""

    result: TrackedRibbon
    passes: List[RibbonPassTrace]
    measure: List[RibbonStationTrace]
    start_cap: Optional[RibbonCapTrace]
    end_cap: Optional[RibbonCapTrace]

@final
class RibbonCapTrace:
    """One end's measurement, explained. `station` is the end station; `center`,
    `outward` and `half_chord` the rays' frame. `radii` holds the search radii in px;
    `response` is (rays, len(radii)), each ray's edge response at each radius (ribbon to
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
    cap: Optional[RibbonCap]
    reject: Optional[str]

@final
class RibbonPassTrace:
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

@final
class RibbonStationTrace:
    """One station of the final stage, explained. Points and directions are
    `(x, y)`; the strip scans from `strip_start`, its -n end, to `strip_end`;
    `window` is `(lo, hi)` in px along the normal. `caliper` is everything the
    strip's caliper computed. At a hit `pair`, `offset` and `confidence`
    describe the ribbon's pair and `reject` is `None`; at a rejection they are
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

@final
class Edge2DDetector:
    """Finds subpixel edge points in an image. Reuse one detector for many images."""

    def __new__(cls, config: Optional[Edge2DConfig] = None) -> Edge2DDetector: ...
    def detect(self, img: ImageAny) -> List[Edgel]:
        """The edge points of `img`. Raises `ValueError` for another dtype or an array that
        is not 2-D."""
    def config(self) -> Edge2DConfig:
        """A copy of the current settings."""
    def set_config(self, config: Edge2DConfig) -> None:
        """Replace the settings."""

@final
class ProfileSampler:
    """Continuous derivative-of-Gaussian profiles along arbitrary directions.

    At each sample the kernel is a Gaussian of `sigma` px tapered by `(1 - d²/r²)²`
    to zero at `r = 4 sigma`, so the samples are C¹ in position. A sample whose
    support leaves the image or touches a masked pixel is invalid."""

    sigma: float
    def __new__(cls, sigma: float = 1.0) -> ProfileSampler: ...
    def sample(
        self,
        img: ImageAny,
        points: PointsIn,
        normals: PointsIn,
        offsets: npt.NDArray[np.float32],
        mask: Optional[MaskIn] = None,
    ) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """Sample station `i` at `points[i] + offsets[j] * normals[i]` (normalised).
        Returns `(value, derivative, valid)`, each `(N, M)`: the smoothed intensity,
        its derivative along the normal (input units per pixel) and whether the
        sample is valid; invalid samples read NaN. `mask` is non-zero where pixels
        are valid."""
        ...

@final
class LsdDetector:
    """Finds straight line segments in an image. Reuse one detector for many images."""

    def __new__(cls, config: Optional[LsdConfig] = None) -> LsdDetector: ...
    def detect(self, img: ImageAny) -> List[LineSegment]:
        """The line segments of `img`, in full-resolution coordinates; empty when there are
        none. Raises `ConfigError` for a NaN setting or no bins."""
    def config(self) -> LsdConfig:
        """A copy of the current settings."""
    def set_config(self, config: LsdConfig) -> None:
        """Replace the settings."""

@final
class Fitter:
    """Fits lines, circles and ellipses with one `FitConfig`."""

    def __new__(cls, config: Optional[FitConfig] = None) -> Fitter: ...
    def fit_ellipse(self, pts: PointsIn) -> Ellipse:
        """Same as the function `fit_ellipse`."""
    def fit_circle(self, pts: PointsIn) -> Circle:
        """Same as the function `fit_circle`."""
    def fit_line(self, pts: PointsIn) -> Line:
        """Same as the function `fit_line`."""
    def config(self) -> FitConfig:
        """A copy of the current settings."""
    def set_config(self, config: FitConfig) -> None:
        """Replace the settings."""

@final
class ShapeModel:
    """The taught edges of a part, for `ShapeMatcher` to find at any rotation and scale in
    its range. Raises `ValueError` when the region has too few edges."""

    def __new__(
        cls,
        image: ImageAny,
        roi: Tuple[float, float, float, float],
        config: Optional[ShapeModelConfig] = None,
        mask: Optional[MaskIn] = None,
    ) -> ShapeModel:
        """Build a model from a reference image and a rectangular ROI.

        `mask`, when given, is a uint8 or bool array the same size as `image`: an edge
        point enters the model only where the mask is non-zero. Use it when the
        part is not rectangular -- the ROI's corners otherwise contribute
        background edges that no instance can match, and each one dilutes the
        score, whose denominator is the model's own point count."""

    @property
    def num_levels(self) -> int:
        """Number of pyramid levels."""
    @property
    def origin(self) -> Tuple[float, float]:
        """The reference point, in reference-image coordinates."""
    @property
    def constraint(self) -> PoseConstraint:
        """How well the points of the finest level fix the pose. Check it when you teach: a
        model that holds its `position` by fewer than about 4 points often matches
        in wrong places, at high scores."""
    @property
    def point_counts(self) -> List[int]:
        """Points per pyramid level, finest first."""
    def level_info(self, level: int) -> Optional[LevelInfo]:
        """What pyramid level `level` holds -- point count, radius and search
        steps -- or None when `level >= num_levels`. A diagnostic."""

    def reference_points(self) -> List[Tuple[float, float]]:
        """The model points of the finest level, in reference-image coordinates."""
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

    def save(self, path: str) -> None:
        """Write the model to a file that `load` reads."""
    @staticmethod
    def load(path: str) -> ShapeModel:
        """Read a model written by `save`. Raises `ValueError` for any other document."""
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

@final
class FilterWorkspace:
    """The image filters as methods that reuse their scratch memory between calls.

    `border` is "clamp" (default), "reflect101" or "constant" with `value`, which puts the
    image on an endless plane of that value. Every filter
    but `gaussian` takes `uint8`. Raises `ValueError` for a parameter out of range."""

    def __new__(cls) -> FilterWorkspace: ...
    def box_mean(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Mean over a square of side `2 * radius + 1`, rounded half up."""
    def binomial(self, img: ImageU8, order: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Binomial smoothing of an even `order` from 2 to 12."""
    def gaussian(
        self, img: ImageAny, sigma: float, border: str = "clamp", value: float = 0.0
    ) -> npt.NDArray[np.float32]:
        """Gaussian smoothing with standard deviation `sigma`, in pixels, as `float32`."""
    def median(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Median over a square of side `2 * radius + 1`."""
    def erode_gray(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Minimum over a square of side `2 * radius + 1`."""
    def dilate_gray(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Maximum over a square of side `2 * radius + 1`."""
    def open_gray(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Erosion, then dilation: removes bright details narrower than the square."""
    def close_gray(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Dilation, then erosion: removes dark details narrower than the square."""
    def morph_gradient(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """Dilation minus erosion."""
    def top_hat(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """The image minus its opening: bright details narrower than the square."""
    def black_hat(self, img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
        """The closing minus the image: dark details narrower than the square."""
    def local_stats(
        self,
        img: ImageAny,
        radius: int,
        mask: Optional[MaskIn] = None,
        border: str = "clamp",
        value: float = 0.0,
    ) -> LocalStats:
        """Same as the function `local_stats`."""

@final
class LocalStats:
    """Mean, spread and number of the valid pixels around each pixel, from `local_stats`."""

    @property
    def mean(self) -> npt.NDArray[np.float32]:
        """Mean of the valid pixels in the square, NaN where there is none."""
    @property
    def std(self) -> npt.NDArray[np.float32]:
        """Standard deviation, with the number of pixels as the divisor. NaN where `count` is 0."""
    @property
    def count(self) -> npt.NDArray[np.uint32]:
        """Number of valid pixels in the square."""

@final
class Limit:
    """By how much a pixel must deviate from the reference to be marked: by more than
    **both** values.

    `absolute` is in grey levels of the image. Set it to a difference that would not matter
    anywhere on the part, about 10 for an 8-bit image. `relative` is a multiple of the pixel's
    spread over the good images, which counts as at least 0.29 grey levels, the error of rounding, in a
    `uint8` or `uint16` image."""

    absolute: float
    relative: float
    def __new__(cls, absolute: float = 0.0, relative: float = 5.0) -> Limit: ...

@final
class InspectConfig:
    """Settings of a `SurfaceInspector`.

    - `bright`, `dark`: the `Limit` for pixels brighter and darker than the reference; None does
      not look for them.
    - `shift_tolerance`: how far, in pixels along x and y, the part may lie from the place it
      was learned at; 0 to 4. A pixel then deviates only by what lies outside the range of the reference
      within that distance. Leave it at 0 when the good images already lie as far off as the
      inspected ones will.
    - `min_images`: pixels learned from fewer images are not judged, and so never marked;
      at least 2. `Inspection.judged` counts those that were, and `SurfaceInspector.region`
      shows them. The spread of a few images is often far too small by chance. On good parts
      with normally distributed noise, a relative limit of 5 alone marks 4.9% of the pixels
      learned from 3 images, 1.0% from 5, 0.10% from 10 and 0.01% from 20."""

    bright: Optional[Limit]
    dark: Optional[Limit]
    shift_tolerance: float
    min_images: int
    def __new__(
        cls,
        *,
        bright: Optional[Limit] = Limit(0.0, 5.0),
        dark: Optional[Limit] = Limit(0.0, 5.0),
        shift_tolerance: float = 0.0,
        min_images: int = 10,
    ) -> InspectConfig: ...

@final
class ReferenceModel:
    """What good parts look like: the mean and the spread of every pixel over the images it
    learned from.

    It takes one image at a time and keeps none. Add 20 or more images, of different parts, that
    hold every variation a good part may show; more is better. Every image must show the part
    in the same place to a fraction of a pixel."""

    def __new__(cls, width: int, height: int) -> ReferenceModel: ...
    def add(self, image: ImageAny, mask: Optional[MaskIn] = None) -> None:
        """Learn from one image of a good part; with a `mask`, only where it is not 0. Raises
        `ValueError` for another size and for a NaN or infinite pixel that the mask does not
        leave out; the model is then as it was."""
    def merge(self, other: ReferenceModel) -> None:
        """Add what `other` learned, as if its images had been added here."""
    @property
    def width(self) -> int:
        """Width of the images in pixels."""
    @property
    def height(self) -> int:
        """Height of the images in pixels."""
    @property
    def images(self) -> int:
        """Number of images learned."""
    def mean(self) -> npt.NDArray[np.float32]:
        """Mean of each pixel in grey levels, NaN where no image was learned."""
    def spread(self) -> npt.NDArray[np.float32]:
        """Standard deviation of each pixel from image to image, in grey levels, with
        `count - 1` as the divisor. NaN where fewer than two images were learned."""
    def count(self) -> npt.NDArray[np.uint32]:
        """Number of images that each pixel was learned from."""
    def save(self, path: Union[str, os.PathLike[str]]) -> None:
        """Write the model to a file that `load` reads."""
    @staticmethod
    def load(path: Union[str, os.PathLike[str]]) -> ReferenceModel:
        """Read a model written by `save`. Raises `ConfigError` for any other file."""

@final
class SurfaceInspector:
    """Compares images with a `ReferenceModel` and marks what deviates. Reuse one inspector
    for many images. It keeps what it needs of the model as it was: images added later do not
    change it."""

    def __new__(
        cls, reference: ReferenceModel, config: Optional[InspectConfig] = None
    ) -> SurfaceInspector:
        """Raises `ValueError` when no pixel has `InspectConfig.min_images` images."""
    @property
    def config(self) -> InspectConfig:
        """A copy of the settings it was built with."""
    def region(self) -> ImageU8:
        """255 where the reference can judge a pixel, 0 where it saw too few images."""
    def inspect(self, image: ImageAny, mask: Optional[MaskIn] = None) -> Inspection:
        """Compare `image` with the reference; with a `mask`, only where it is not 0. A part
        without a defect gives empty masks. Raises `ValueError` for another size, for a NaN or
        infinite pixel that the mask does not leave out."""

@final
class Inspection:
    """What a `SurfaceInspector` found in one image."""

    @property
    def deviation(self) -> npt.NDArray[np.float32]:
        """Difference to the reference in its grey levels, positive where the image is
        brighter; 0 where a pixel was not judged."""
    @property
    def bright(self) -> ImageU8:
        """255 where the image is brighter than the limit allows."""
    @property
    def dark(self) -> ImageU8:
        """255 where the image is darker than the limit allows."""
    @property
    def mask(self) -> ImageU8:
        """`bright` and `dark` together."""
    @property
    def judged(self) -> int:
        """Number of pixels judged. A pixel outside the mask, or one that too few good images
        covered, is never marked."""

@final
class ShapeMatcher:
    """Finds instances of a `ShapeModel` in images. Reuse one matcher for many images.

    With `threads` above 1, at most 256, the matcher starts that many threads of its own, which
    share the work of each search. The result is the same to the last bit. A search of tens of
    milliseconds gains most, and one around a known pose nothing. To search many images at once,
    give each of your own threads or processes a matcher with `threads=1` instead: if you do both,
    the threads multiply."""

    def __new__(
        cls, config: Optional[ShapeSearchConfig] = None, threads: int = 1
    ) -> ShapeMatcher: ...
    def find(self, image: ImageAny, model: ShapeModel) -> List[ShapeMatch]:
        """The instances of `model` in `image`, best score first; empty when none reaches
        `min_score`. Raises `ConfigError` for a config that no search can use: a NaN, a score
        outside [0, 1], a range that ends before it starts, only scales of 0 or less, or a
        `roi` of negative size. NaN and infinite pixels hold no edge, so an image without a
        finite pixel gives an empty list."""
    @property
    def truncated(self) -> bool:
        """Whether the last search dropped candidates at `max_candidates`, and so may have
        missed an instance. The further ones that a search without a match tries do not count."""
    @property
    def config(self) -> ShapeSearchConfig:
        """The search settings."""
    @config.setter
    def config(self, value: ShapeSearchConfig) -> None: ...

@final
class Segmenter:
    """The segmentation functions as methods; each does what the function of its name does."""

    def __new__(cls) -> Segmenter: ...
    def otsu_threshold(self, img: ImageAny) -> float:
        """Same as the function `otsu_threshold`."""
    def threshold_binary(self, img: ImageAny, threshold: float) -> ImageU8:
        """Same as the function `threshold_binary`."""
    def label_components(
        self, img: MaskIn, connectivity: int = 8
    ) -> Tuple[npt.NDArray[np.int32], int]:
        """Same as the function `label_components`."""
    def component_stats(
        self,
        label_img: npt.NDArray[np.int32],
        n_labels: int,
        min_area: int = 1,
    ) -> List[ComponentStats]:
        """Same as the function `component_stats`."""
    def blob_features(
        self,
        label_img: npt.NDArray[np.int32],
        n_labels: int,
        min_area: int = 1,
    ) -> List[BlobFeatures]:
        """Same as the function `blob_features`."""
    def adaptive_threshold(
        self, img: ImageU8, radius: int = 15, offset: float = 0.0
    ) -> ImageU8:
        """Same as the function `adaptive_threshold`."""
    def watershed(
        self, relief: npt.NDArray[np.float32], markers: List[Tuple[int, int]]
    ) -> Tuple[npt.NDArray[np.int32], int]:
        """Same as the function `watershed`."""

@final
class Edge1DConfig:
    """Settings of `Edge1DDetector`, in samples of the signal.

    `sigma` smooths the signal. `pos_thresh` and `neg_thresh` are the weakest rising and
    falling responses reported; at 0 every local extremum counts, so set them for your
    contrast. `refine` is "parabolic", "gaussian", "centroid" (over `centroid_radius`, up to
    the first change of sign; use "parabolic" for narrow bars) or "none". `border` is
    "clamp", "reflect101" or "constant" with `border_value`. `smooth_radius` selects a
    truncated Gaussian of that radius followed by central differences; `None` uses the
    derivative of the Gaussian. A `sigma` that is not finite and positive, a kernel that
    reaches more than 65536 samples, or a NaN threshold raises `ConfigError`."""

    sigma: float
    pos_thresh: float
    neg_thresh: float
    refine: str
    centroid_radius: int
    border: str
    border_value: float
    smooth_radius: Optional[int]
    def __new__(
        cls,
        sigma: float = 1.2,
        pos_thresh: float = 0.0,
        neg_thresh: float = 0.0,
        refine: str = "parabolic",
        centroid_radius: int = 3,
        border: str = "clamp",
        border_value: float = 0.0,
        smooth_radius: Optional[int] = None,
    ) -> Edge1DConfig: ...

@final
class EdgePeak:
    """One edge of a 1-D signal: subpixel position `x` and nearest sample `idx`, signed
    derivative `value`, its magnitude `strength`, and `polarity` "rising" or "falling"."""

    x: float
    idx: int
    value: float
    strength: float
    polarity: str

@final
class Edge1DDetector:
    """Finds subpixel edges in 1-D `float32` signals. Every call takes its settings, `sigma`
    included, from its `config`."""

    def __new__(cls) -> Edge1DDetector: ...
    def detect(
        self, signal: SignalF32, config: Optional[Edge1DConfig] = None
    ) -> List[EdgePeak]:
        """The rising and falling edges of `signal`, with `Edge1DConfig()` when `config` is
        `None`."""
    def response(self) -> SignalF32:
        """The derivative of the last signal given to `detect`, one value per sample."""
    def smooth(
        self, signal: SignalF32, config: Optional[Edge1DConfig] = None
    ) -> SignalF32:
        """`signal` smoothed by the Gaussian of `config`."""

@final
class HalfContrastConfig:
    """Settings of `LevelCrossing1D.half_contrast`, in samples. The level on each side is the
    median from `flank_near` to `flank_far` away from the edge. The search repeats until
    the edge moves by `tol` or less, at most `max_iter` times. Levels closer than
    `min_contrast` give no edge. A value that is NaN or negative, or `flank_far` below
    `flank_near`, raises `ConfigError`."""

    flank_near: float
    flank_far: float
    tol: float
    max_iter: int
    min_contrast: float
    def __new__(
        cls,
        flank_near: float = 3.0,
        flank_far: float = 8.0,
        tol: float = 0.01,
        max_iter: int = 5,
        min_contrast: float = 0.0,
    ) -> HalfContrastConfig: ...

@final
class LevelCrossing1D:
    """Locates where a 1-D `float32` signal crosses a level."""

    def __new__(cls) -> LevelCrossing1D: ...
    def end_levels(self, signal: SignalF32, count: int) -> Tuple[float, float]:
        """The medians of the first and of the last `count` samples."""
    def crossings(
        self, signal: SignalF32, level: float, polarity: str = "rising"
    ) -> List[float]:
        """Every interpolated crossing of `level` in the direction `polarity`, "rising" or
        "falling", in samples."""
    def half_contrast(
        self,
        signal: SignalF32,
        seed: float,
        config: Optional[HalfContrastConfig] = None,
    ) -> Optional[LevelEdge]:
        """The crossing nearest `seed` of the level halfway between the two sides of the edge,
        or `None` when there is none or the contrast is too low."""

@final
class LaserExtractConfig:
    """Settings of `LaserExtractor`, in pixels.

    `axis` "rows" scans each row, for a near-vertical stripe; "cols" scans each column.
    A stripe is a rising and a falling edge `min_width` to `max_width` apart with a score
    of at least `min_score`; `sigma` is the smoothing of the edge detector.

    A followed stripe is expected between its last centre and where the slope of the last
    lines leads from there. A pair more than `max_jump_px` from it does not count, however
    strong, and `roi_half_width` bounds the window that is searched. After more than
    `max_gap_scans` lines in a row without a stripe the whole line is searched, and the
    strongest pair counts.

    The score is twice the strength of the weaker edge, in the image's intensity units, divided
    by `1 + prior_weight * distance`, with the distance in pixels from the expected centre.
    While a stripe is followed but no pair has a `min_lead` of 3, the distance is that from
    the bright spot near the expected centre that `coarse` ("center_of_mass" or "max")
    finds, and counts 8 times.
    `min_lead` is how many times as strong as the other pairs of edges on its line a stripe
    must be. At 0, the default, a line without a stripe usually reports one; 3 keeps such
    lines empty and gives faint stripes gaps. A few stronger pairs do no harm; 3 within 32 px,
    2 near the end of the line, or 12 on a line of 640 px hide the stripe. Where a stripe is expected, 0.6 of it is enough. One value
    suits every pixel type.

    `search_half_width` is for images with a lit target or part in view, whose edges are
    otherwise taken for a stripe on lines without one. Only a stripe within so many pixels of the
    brightest spot then counts: that of the whole line, or, while a stripe is followed, of the
    window about the expected centre. 8 suits a stripe up to 10 px wide. A stripe beside
    something brighter is lost. `None`, the default, searches the whole line.

    `smoothing_half_window` above 0 applies a running median, whose window shrinks towards
    the ends of a run, so an outlier in the first or last sample of a run stays.

    `extract_line` raises `ConfigError` when `sigma` is not finite and positive, when
    `prior_weight` or `min_lead` is negative or not finite, when a width or `max_jump_px`
    is negative or NaN, and when `min_score` is NaN. `search_half_width` with `coarse` "max"
    raises it at once."""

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
    min_lead: float
    search_half_width: Optional[int]
    def __new__(
        cls,
        axis: str = "rows",
        min_score: float = 0.0,
        min_width: float = 2.0,
        max_width: float = 10.0,
        sigma: float = 1.2,
        coarse: str = "center_of_mass",
        roi_half_width: int = 32,
        max_jump_px: float = 8.0,
        max_gap_scans: int = 5,
        prior_weight: float = 0.02,
        smoothing_half_window: int = 0,
        min_lead: float = 0.0,
        search_half_width: Optional[int] = None,
    ) -> LaserExtractConfig: ...

@final
class LaserSample:
    """The stripe on scan line `scan_i`: subpixel `center`, `width` and edges `left` and
    `right` along the scan, in pixels. They are `None` when there is no stripe on the line,
    and `valid` is then false."""

    scan_i: int
    center: Optional[float]
    width: Optional[float]
    score: Optional[float]
    left: Optional[float]
    right: Optional[float]
    valid: bool

@final
class LaserLine:
    """An extracted stripe, one sample per scan line."""

    @property
    def axis(self) -> str:
        """"rows" or "cols", as scanned."""
    @property
    def samples(self) -> List[LaserSample]:
        """One sample per scan line, those without a stripe included."""
    def points(self) -> PointsF32:
        """The valid centres as `(N, 2)` image points `(x, y)`."""

@final
class LaserExtractor:
    """Extracts the centreline of a laser stripe. It keeps its buffers, so use one for a
    sequence of images. The smoothing is `config.sigma`."""

    def __new__(cls) -> LaserExtractor: ...
    def extract_line(
        self,
        img: ImageAny,
        config: Optional[LaserExtractConfig] = None,
        scan_range: Optional[Tuple[int, int]] = None,
    ) -> LaserLine:
        """The stripe on the scan lines `scan_range = (first, end)`, `end` excluded, by default
        all of them. Raises `ValueError` for a range outside the image."""

@final
class CorrTemplate:
    """One reference patch of a `uint8`, `uint16` or `float32` image, prepared for `find` and
    `find_topk`. It searches scenes of the same dtype, without reducing them to 8 bits. A NaN
    or infinite pixel in the patch or the scene raises `ValueError`."""

    def __new__(
        cls,
        image: ImageAny,
        rect: Tuple[float, float, float, float],
        config: Optional[CorrTemplateConfig] = None,
    ) -> CorrTemplate: ...
    @property
    def width(self) -> int:
        """Template width in pixels."""
    @property
    def height(self) -> int:
        """Template height in pixels."""
    @property
    def is_rotated(self) -> bool:
        """Whether the template was compiled with rotation."""

@final
class ContourSegmentConfig:
    """How a polyline is split into lines and arcs.

    `max_line_dev` and `max_arc_dev` are the largest distances of a point from its line or
    arc, in pixels. A turn above `corner_angle_rad` (default 35 degrees), measured over a
    stride set by `smooth_sigma` points, is a corner. `min_segment_points` is the least
    support of a segment. An arc has a radius of at most `max_arc_radius` and sweeps at
    least `min_arc_sweep_rad` (default 10 degrees). A NaN or a negative value raises
    `ConfigError` where the settings are used."""

    max_line_dev: float
    max_arc_dev: float
    smooth_sigma: float
    corner_angle_rad: float
    min_segment_points: int
    max_arc_radius: float
    min_arc_sweep_rad: float
    def __new__(
        cls,
        max_line_dev: float = 1.0,
        max_arc_dev: float = 1.0,
        smooth_sigma: float = 1.0,
        corner_angle_rad: Optional[float] = None,
        min_segment_points: int = 5,
        max_arc_radius: float = 10000.0,
        min_arc_sweep_rad: Optional[float] = None,
    ) -> ContourSegmentConfig: ...

@final
class ContourPrimitive:
    """One line or arc of a segmented contour (`kind` is "line" or "arc").

    `start` and `end` are its end points and `range` the first and last point index it
    covers, both included. `line` or `circle` holds the fit. An arc also has
    `start_angle` and the signed `sweep_angle`, in radians."""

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

@final
class ContourGraph:
    """Edge points linked into chains that meet at junctions. The lists returned by the
    methods all follow the order of `polylines`."""

    @property
    def num_nodes(self) -> int:
        """Number of chain ends, junctions and other nodes."""
    @property
    def num_edges(self) -> int:
        """Number of chains."""
    @property
    def num_junctions(self) -> int:
        """Number of nodes where three or more chains meet."""
    def polylines(self) -> List[PointsF32]:
        """The points of every chain, `(N, 2)` each."""
    def edge_lengths(self) -> List[float]:
        """The length of every chain, in pixels."""
    def edge_scores(self) -> List[float]:
        """The mean gradient strength of every chain; 0 unless the graph was built with
        `record_strengths=True`."""
    def edge_is_loops(self) -> List[bool]:
        """Whether each chain is a closed loop."""
    def segment_primitives(
        self, config: Optional[ContourSegmentConfig] = None
    ) -> List[List[ContourPrimitive]]:
        """Every chain split into lines and arcs, one list per chain."""
    def chains(self, max_gap: float = 6.0, min_radius: float = 16.0) -> List[ContourChain]:
        """Join the polylines through junctions and small gaps where each continues the other
        best: along one line or arc, with the same side bright.

        `max_gap` is the largest distance between two ends that are joined, in pixels, and
        `min_radius` the tightest curve that a join may follow. Every polyline is in exactly one
        chain.

        A chain is a proposal. It can leave its boundary where another edge leaves at a small
        angle, above all where texture touches the boundary. `gaps` does not show such a join:
        check the shape of the chain, for example the residuals of `fit_circle` on its points.

        A setting that is negative or not finite, or a `min_radius` of 0,
        raises `ConfigError`."""
    def edge_curve(self, index: int) -> Curve:
        """Polyline `index` as a `Curve`, closed when it is a loop. Raises `IndexError` for an
        index that is not there."""

@final
class ContourChain:
    """Polylines of a `ContourGraph` that follow each other along one boundary.

    `edges` are their indices in order. For each of them, `reversed` says whether the chain runs
    through it backwards, `starts` where it begins in `points`, and `gaps` how far it is from the
    end of the one before, in pixels: 0 where they meet. For the first polyline of a closed chain
    that is the gap which closes it. `points` is `(N, 2)`; nothing is put into a gap."""

    @property
    def edges(self) -> List[int]: ...
    @property
    def reversed(self) -> List[bool]: ...
    @property
    def starts(self) -> List[int]: ...
    @property
    def gaps(self) -> List[float]: ...
    @property
    def points(self) -> PointsF32: ...
    @property
    def closed(self) -> bool: ...
    def to_curve(self) -> Curve:
        """The chain as a `Curve`. Gaps are crossed by straight segments."""

# A (3, 3) float32 homogeneous matrix, row-major (numpy's default layout).
Matrix3x3 = npt.NDArray[np.float32]

@final
class Map:
    """A precomputed `dst -> src` coordinate map: build once with `affine`,
    `projective` or `polar`, then call `apply`/`apply_with_mask` per frame.
    Every builder states the mapping from a destination pixel to the source
    coordinate it samples — see the Rust `warp` module docs for the
    dst -> src convention and how to invert a forward transform."""

    @staticmethod
    def affine(w: int, h: int, matrix: Matrix3x3) -> Map:
        """From a `dst -> src` affine matrix, `(3, 3)` with a last row of `[0, 0, 1]`."""
    @staticmethod
    def projective(w: int, h: int, matrix: Matrix3x3) -> Map:
        """From a `dst -> src` homography, `(3, 3)`. Its visible side is where
        `h20 * x + h21 * y + h22` is positive; other pixels are reported invalid. A matrix
        estimated from points may have either sign: negate it when that sum is negative at a
        pixel that you know is visible. With a calibrated camera use `plane_grid_map`."""
    @staticmethod
    def polar(
        center: Tuple[float, float],
        r: Tuple[float, float],
        phi: Tuple[float, float],
        w: int,
        h: int,
    ) -> Map:
        """Unwraps a ring about `center`: `x` runs over the angles `phi` (radians), `y` over
        the radii `r` (pixels)."""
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
    def width(self) -> int:
        """Destination width in pixels."""
    @property
    def height(self) -> int:
        """Destination height in pixels."""
    def apply(
        self,
        img: ImageAny,
        interp: str = "bilinear",
        border_mode: str = "clamp",
        border_constant: float = 0.0,
    ) -> ImageAny:
        """Resample `img` into a `(height, width)` array of the same dtype. `interp` is
        "bilinear", "nearest" or "bicubic", which keeps fine texture sharper and overshoots
        beside steps by up to 13 %. Outside the image, `border_mode` is "clamp",
        "reflect101" or "constant" with `border_constant`."""
    def apply_with_mask(
        self,
        img: ImageAny,
        interp: str = "bilinear",
        border_mode: str = "clamp",
        border_constant: float = 0.0,
    ) -> Tuple[ImageAny, ImageU8]:
        """`apply`, plus a `uint8` mask that is 255 where every sampled pixel was inside the
        image and 0 elsewhere."""

# ---------------------------------------------------------------------------
# metric: the calibration bridge
# ---------------------------------------------------------------------------

# A (4, 4) float64 homogeneous camera-from-reference transform, row-major:
# top-left 3x3 rotation, last column translation in millimetres. `Pose3` has
# no dedicated Python class -- this is the numpy-friendly representation
# every function below takes and returns instead. A function that takes one raises
# `ValueError` for anything but a finite rigid transform. Likewise for a camera or a
# plane with a non-finite value, a zero focal length or a zero normal.
Pose3 = npt.NDArray[np.float64]

@final
class PinholeIntrinsics:
    """Pinhole intrinsics, in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float
    skew: float
    def __new__(cls, fx: float, fy: float, cx: float, cy: float, skew: float = 0.0) -> PinholeIntrinsics: ...

@final
class BrownConrady5:
    """Brown-Conrady 5-parameter radial-tangential distortion."""

    k1: float
    k2: float
    k3: float
    p1: float
    p2: float
    def __new__(
        cls, k1: float = 0.0, k2: float = 0.0, k3: float = 0.0, p1: float = 0.0, p2: float = 0.0
    ) -> BrownConrady5: ...

@final
class CameraModel:
    """A calibrated camera: intrinsics + distortion."""

    intrinsics: PinholeIntrinsics
    distortion: BrownConrady5
    def __new__(
        cls, intrinsics: PinholeIntrinsics, distortion: Optional[BrownConrady5] = None
    ) -> CameraModel: ...

@final
class Plane3:
    """An oriented plane in the reference frame: `n . X + d = 0`."""

    n: Tuple[float, float, float]
    d: float
    def __new__(cls, n: Tuple[float, float, float], d: float) -> Plane3: ...
    @staticmethod
    def xy() -> Plane3:
        """The plane `z = 0`."""
    def reference_from_plane(self) -> Pose3:
        """The pose of the plane's own frame: it takes a point `(x, y, 0)` of the plane, in the
        coordinates of `ImageToPlane.calibrated`, to the reference frame.

        `plane_grid_map`, `plane_to_pixel` and `mosaic` work on the plane `z = 0`. Give them
        `pose @ plane.reference_from_plane()` to work on this one. The origin is the point of the
        plane nearest to the reference origin. The `x` axis is the reference `x` axis projected
        onto the plane, or the `y` axis where the normal is within 26° of `x`, and `z` is the
        normal."""

@final
class PlaneGrid:
    """A metric raster on the reference frame's `z = 0` plane. `origin_mm` is the centre
    of grid pixel (0, 0)."""

    origin_mm: Tuple[float, float]
    mm_per_px: float
    w: int
    h: int
    def __new__(
        cls, origin_mm: Tuple[float, float], mm_per_px: float, w: int, h: int
    ) -> PlaneGrid: ...
    @staticmethod
    def covering(
        cameras: Sequence[Tuple[CameraModel, Pose3]],
        sizes: Sequence[Tuple[int, int]],
        margin: float,
        w: int,
    ) -> PlaneGrid:
        """The grid, `w` pixels wide, that holds what several cameras see of the plane `z = 0`.

        `cameras` are pairs of a camera and its pose, and `sizes` the `(width, height)` of
        their images. The grid spans the footprints of all image borders, and `margin` times their
        extent more on every side: 0.02 is 2 %.

        The height follows from the footprint. **A view that reaches the horizon of the plane has a
        footprint without an end**, and gives a grid that is very long or very coarse: check
        `h` and `mm_per_px` before you use it.

        Raises `ConfigError` for a `w` of 0 or a bad `margin`, and `ValueError` when the cameras
        see no area of the plane, without a camera, or for another number of sizes than cameras."""

@final
class ImageToPlane:
    """Where a pixel lies on the plane that is measured, in millimetres.

    `ImageToPlane.scale(0.02)` needs one number, the millimetres per pixel: for a telecentric
    lens, or a camera that looks squarely at a flat part. `ImageToPlane.calibrated` needs the
    camera, its pose and the plane, and takes out a tilt, the perspective and the lens distortion.
    `fit_circle_on_plane`, `fit_line_on_plane` and `Curve.to_plane` take either."""

    @staticmethod
    def scale(mm_per_px: float) -> ImageToPlane:
        """The same number of millimetres for every pixel: `(x, y)` px lies at
        `(x * mm_per_px, y * mm_per_px)`, with the axes of the image and the origin at the centre
        of pixel (0, 0).

        It is right for a square view without lens distortion, of a surface at the distance where
        the scale was taken. **An error of the scale is common to all lengths**, and no `sigma`
        holds it. Raises `ConfigError` unless `mm_per_px` is finite and positive."""
    @staticmethod
    def calibrated(camera: CameraModel, pose: Pose3, plane: Plane3) -> ImageToPlane:
        """The point where the ray of a pixel meets `plane`, exact for every pixel.

        `plane` is in the reference frame. **Its normal must have unit length**: another length
        gives wrong positions without an error. The origin of the result is the point of the plane
        nearest to the reference origin, and the axes are those of
        `Plane3.reference_from_plane`."""
    def map(self, pixels: PointsIn) -> npt.NDArray[np.float64]:
        """The positions of `(N, 2)` pixels, `(N, 2)` in millimetres. A pixel that is not finite,
        whose ray misses the plane, or that the lens model cannot place, gets a NaN row rather
        than raising."""

def plane_grid_map(camera: CameraModel, pose: Pose3, grid: PlaneGrid) -> Map:
    """The runtime bird's-eye `dst -> src` map: destination is `grid` pixel
    coordinates, source is the raw (distorted) camera image. A grid pixel on or
    behind the camera plane has no source: `Map.apply_with_mask` reports it invalid."""

@final
class MosaicView:
    """One camera's view of the plane in a `Mosaic`, on its grid."""

    @property
    def image(self) -> ImageAny:
        """The view, with the fill value where the camera does not show the plane."""
    @property
    def mask(self) -> ImageU8:
        """255 where the camera shows the plane, 0 elsewhere."""
    @property
    def off_axis(self) -> npt.NDArray[np.float32]:
        """How far from the camera's principal point each grid pixel was read, in pixels of the
        camera. Infinite where it cannot see the pixel at all."""

@final
class Mosaic:
    """Several cameras' views of one plane, put together on one grid by `mosaic`."""

    @property
    def image(self) -> ImageAny:
        """The composite, in the dtype of the images. No pixel is blended."""
    @property
    def source(self) -> ImageU8:
        """The index of the camera that each pixel comes from, or 255 where no camera shows it."""
    @property
    def views(self) -> List[MosaicView]:
        """What each camera shows, in the order of the cameras."""

def mosaic(
    cameras: Sequence[Tuple[CameraModel, Pose3]],
    images: Sequence[ImageAny],
    grid: PlaneGrid,
    fill: float = 0.0,
) -> Mosaic:
    """Draw the images of several calibrated cameras on one grid, each pixel from one camera.

    Where several cameras show a grid pixel, it comes from the one that reads it closest to its
    own principal point, in pixels, and at equal distances from the first of them. A pixel that
    no camera shows has the value `fill`. Nothing is blended and exposure is not matched, so a
    seam shows where two cameras differ in brightness.

    The grid lies on the reference plane `z = 0`: for another plane, multiply each pose by
    `Plane3.reference_from_plane`. **The plane must be the surface that you look at.** Off it, each
    camera shows the part at another place; `masked_zncc` of two views shows that.

    The images have one dtype, `uint8`, `uint16` or `float32`. Raises `ConfigError` for more than
    255 cameras or a grid without a size, and `ValueError` without a camera or for another number
    of images than cameras."""

def fit_line_on_plane(
    image_to_plane: ImageToPlane,
    points: PointsIn,
    fit: Line,
    config: Optional[FitConfig] = None,
) -> Line:
    """Fit a line on the plane, in millimetres, to the points that a line fit in the image used.
    The arguments, the errors and the covariance are as for `fit_circle_on_plane`.

    The edge must be straight on the plane: a lens bends it in the image, by more than a tight
    robust radius of `fit` allows if the distortion is strong."""

def fit_circle_on_plane(
    image_to_plane: ImageToPlane,
    points: PointsIn,
    fit: Circle,
    config: Optional[FitConfig] = None,
) -> Circle:
    """Fit a circle on the plane, in millimetres, to the points that a circle fit in the image used.

    `points` are the `(N, 2)` pixels that `fit` was made from, such as the positions of
    `MetrologyResult.hits`. Each one that `fit` used is mapped with `image_to_plane`, and
    the circle is fitted to the results. Mapping the fitted circle instead would be wrong: a
    circle seen at an angle is an ellipse in the image.

    **`config` is in pixels**, as for `fit`. Its robust radius and `tol` are converted with the
    mean length on the plane of one pixel across the edge. Its RANSAC settings are not used, because
    `fit` has chosen the points. A robust fit in the image drops good points where the view is
    tilted, because they lie on an ellipse: then make `fit` without a loss, and give it here.

    `covariance` is that of the fit on the plane. The noise of a point is taken from the residuals
    there, as one value for all points. Equal noise in pixels is unequal in millimetres under a
    tilted camera: the stated deviation of the centre of a full circle is then too small along the
    tilt and too large across it, and that of an arc can be the other way round. An error of the
    calibration, of the scale or of the plane is common to all points and is not in it.

    `status` is that of the fit on the plane. Where that one converged, a "low_coverage" of `fit`
    is kept, and with `ImageToPlane.scale` any status of `fit`. With `ImageToPlane.calibrated`, `fit`
    may be "not_converged" and the result "converged": under a tilt only the points on the plane lie
    on the shape.

    Raises `ConfigError` for an invalid `config`, and `ValueError` when too few points reach the
    plane or `fit` used a point that `points` does not have."""

def undistort_map(camera: CameraModel, w: int, h: int) -> Map:
    """Build a `dst -> src` undistortion map for a `w x h` image shot by
    `camera`. Pixels past the angle at which the lens model folds have no
    source."""

def plane_to_pixel(
    camera: CameraModel, pose: Pose3, points_mm: PointsIn
) -> npt.NDArray[np.float64]:
    """Project `(N, 2)` reference-frame `z = 0` plane points (`x_mm, y_mm`)
    into `camera`'s raw (distorted) pixel space: `pose * (x_mm, y_mm, 0)`,
    perspective divide, then lens distortion, the forward geometry
    `plane_grid_map` uses, point by point. Returns `(N, 2)` pixel
    coordinates; a point behind the camera (`z <= 0`), or past the angle at
    which the lens model folds back over the image, gets a NaN row."""

def pixel_to_ray(camera: CameraModel, pixels: PointsIn) -> npt.NDArray[np.float64]:
    """Unit camera-frame rays `(N, 3)` for `(N, 2)` distorted pixels. A pixel
    that the lens model cannot place gets a NaN row."""

def ray_plane_intersect(
    origin: Tuple[float, float, float],
    dirs: RaysIn,
    plane: Plane3,
) -> npt.NDArray[np.float64]:
    """Intersect the rays `origin + t * dir` (`t >= 0`, `dirs` `(N, 3)`) with
    `plane`. Returns `(N, 3)` points; a ray parallel to the plane or meeting it
    behind its origin gets a NaN row."""

@final
class LaserPlane:
    """A laser light sheet `n . X + d = 0` in the camera frame, millimetres.
    Construction normalises `n` and turns it to point at the camera
    (`d > 0`); raises `ValueError` for a non-finite or zero normal and for a
    sheet through the camera centre."""

    def __new__(cls, n: Tuple[float, float, float], d: float) -> LaserPlane: ...
    @staticmethod
    def from_point_normal(
        point: Tuple[float, float, float], normal: Tuple[float, float, float]
    ) -> LaserPlane:
        """The sheet through `point` with the given normal, in the camera frame."""
    @property
    def normal(self) -> Tuple[float, float, float]:
        """Unit normal, towards the camera."""
    @property
    def offset(self) -> float:
        """Distance of the camera centre from the sheet, in millimetres."""
    def as_plane3(self) -> Plane3:
        """The same plane as a `Plane3` in the camera frame."""

@final
class LaserProfile:
    """A laser stripe in millimetres: one row per `LaserLine` sample, in
    sample order. Rejected samples have NaN rows and a reason in `reject`."""

    def __len__(self) -> int: ...
    @property
    def scan_i(self) -> npt.NDArray[np.uint64]:
        """`(N,)` scan line of each sample."""
    @property
    def xyz(self) -> npt.NDArray[np.float64]:
        """`(N, 3)` points in millimetres."""
    @property
    def score(self) -> npt.NDArray[np.float64]:
        """`(N,)` scores from the extractor."""
    @property
    def width(self) -> npt.NDArray[np.float64]:
        """`(N,)` stripe widths in pixels."""
    @property
    def mm_per_px(self) -> npt.NDArray[np.float64]:
        """`(N,)` movement of the point, in millimetres, per pixel of centre error."""
    @property
    def reject(self) -> List[Optional[str]]:
        """`None`, `"invalid_sample"`, `"grazing_ray"`, `"behind_camera"` or
        `"outside_lens_view"` (the lens model cannot place the pixel)."""
    def points(self) -> npt.NDArray[np.float64]:
        """`(M, 3)` lifted points only, in sample order."""

def laser_line_to_profile(
    camera: CameraModel,
    plane: LaserPlane,
    line: LaserLine,
    pose: Optional[Pose3] = None,
    *,
    min_incidence: Optional[float] = None,
) -> LaserProfile:
    """Lift every sample of `line` onto the sheet `plane`. Points are in the
    camera frame, or in the reference frame of `pose` (camera-from-reference,
    `(4, 4)`). `mm_per_px` is millimetres of 3-D displacement per pixel of
    stripe-centre error along the scan direction. A viewing ray that meets the sheet at less
    than `min_incidence` radians, 5 degrees by default, gives no point."""

def load_rig_extrinsics(source: Union[str, bytes]) -> List[Tuple[CameraModel, Pose3]]:
    """Load a rig export of calibration-rs 0.7 to 1.6 (file path or raw bytes). One
    `(CameraModel, pose)` pair per camera; `pose` is camera from rig, in millimetres.
    Raises `ValueError` for another layout, and, naming the camera, for a zero focal length,
    a rotation that is not a unit quaternion, a value too large for `float32`, a tilted
    (Scheimpflug) sensor, or a projection or distortion that `CameraModel` does not have."""

def load_laser_plane(source: Union[str, bytes]) -> List[Tuple[CameraModel, Pose3, LaserPlane]]:
    """Load a laser calibration of calibration-rs 1.0 to 1.6 (file path or raw bytes), of
    kind `laserline_device`, `rig_laserline_device` or `rig_handeye_laserline`. One
    `(CameraModel, pose, LaserPlane)` per camera, in millimetres. The plane is in the frame of
    its own camera. `pose` is camera from rig, and the identity for a single camera.
    Raises `ValueError` for another document, and, naming the camera, for what
    `load_rig_extrinsics` refuses, such as a tilted sensor, and for a plane in another unit
    or frame or of another sign than the rest of the export shows."""

def load_table_calibration(source: Union[str, bytes]) -> List[Tuple[CameraModel, Pose3]]:
    """Load a `table_calibration` `calibration.json` document (file path or
    raw bytes). One `(CameraModel, pose)` pair per camera, sorted by index. Raises
    `ValueError`, naming the camera, for a matrix that is not
    `[[fx, skew, cx], [0, fy, cy], [0, 0, 1]]` with non-zero focal lengths, and for a pose
    that is not a rigid transform."""

# ---------------------------------------------------------------------------
# profile: features of laser profiles, and height maps
# ---------------------------------------------------------------------------

@final
class PieceConfig:
    """How `Profile.line` and `Profile.circle` fit a piece, and when they refuse.

    - `fit`: the fit. Without a robust loss, the default, a reflection inside the range pulls
      the piece. A "tukey" `loss_scale` of 5 times the scatter of the points, in their unit,
      drops it.
    - `min_points`: smallest number of points in the range (default 10).
    - `max_hole`: longest stretch of the range without a point, at its ends too, as a share of
      the length of the range, in (0, 1] (default 0.2).
    - `min_used`: smallest share of the points in the range that the fit has to use, in [0, 1]
      (default 0.8).
    - `correlation`: how many neighbouring points count as one independent one, at least 1. The
      residuals show it too, and the larger of the two counts. A short piece shows too little of
      it by chance, so with `None` (default) it is at least 4 up to 250 points, and `1000 / n`
      for `n` points from there to 1000. Points without correlation then state twice their
      error: give 1 for them, or the `correlation` of a longer piece of the same profile.

    Experimental: may change in any minor release."""

    fit: FitConfig
    min_points: int
    max_hole: float
    min_used: float
    correlation: Optional[float]
    def __new__(
        cls,
        fit: Optional[FitConfig] = None,
        min_points: Optional[int] = None,
        max_hole: Optional[float] = None,
        min_used: Optional[float] = None,
        correlation: Optional[float] = None,
    ) -> PieceConfig: ...

@final
class ProfileFrame:
    """The 2-D frame that a `Profile` lies in: an origin, the direction `across`, its first
    coordinate, and the direction `up`, its second one. `up` is kept, and `across` is turned
    square to it. It has the units and the frame of the points that it is applied to. Raises
    `ValueError` for directions that are not finite, have no length, or are less than 5° apart.

    Experimental: may change in any minor release."""

    def __new__(
        cls,
        origin: Tuple[float, float, float],
        across: Tuple[float, float, float],
        up: Tuple[float, float, float],
    ) -> ProfileFrame: ...
    @staticmethod
    def xz() -> ProfileFrame:
        """The x and z axes of the frame of the points, as for profiles in the frame of a table
        with z up and the feed along y."""
    @staticmethod
    def of_sheet(sheet: LaserPlane) -> ProfileFrame:
        """The frame of a light sheet, for profiles in the camera frame. `up` points towards
        the camera, and the origin is the point of the sheet nearest to it, so heights are
        negative and as large as the working distance. Raises `ValueError` when the sheet is
        less than 5° from square to the optical axis."""
    @property
    def origin(self) -> Tuple[float, float, float]: ...
    @property
    def across(self) -> Tuple[float, float, float]: ...
    @property
    def up(self) -> Tuple[float, float, float]: ...

@final
class LinePiece:
    """A straight piece of a profile. `fit` is `None` when there is none, and `reject` then
    says why: "too_few_points", "hole" (a stretch without points, longer than `max_hole`),
    "other_shape" (the robust loss dropped more than `min_used` allows) or "undetermined".

    `n_points` counts the points in the range, `longest_hole` is the longest stretch without
    one, and `correlation` how many neighbouring points count as one independent one, as the
    covariance of `fit` takes it.

    Experimental: may change in any minor release."""

    @property
    def fit(self) -> Optional[Line]: ...
    @property
    def reject(self) -> Optional[str]: ...
    @property
    def n_points(self) -> int: ...
    @property
    def longest_hole(self) -> float: ...
    @property
    def correlation(self) -> Optional[float]: ...

@final
class CirclePiece:
    """A round piece of a profile. As `LinePiece`, with a `Circle`.

    Experimental: may change in any minor release."""

    @property
    def fit(self) -> Optional[Circle]: ...
    @property
    def reject(self) -> Optional[str]: ...
    @property
    def n_points(self) -> int: ...
    @property
    def longest_hole(self) -> float: ...
    @property
    def correlation(self) -> Optional[float]: ...

@final
class Step:
    """The step from one straight piece to another. `height` is positive when the other piece
    is above the datum. It is `None` when there is none, and `reject` then says why:
    "too_oblique" or "overlap". `angle` is from the datum to the other piece in radians,
    positive when the other one rises more.

    Experimental: may change in any minor release."""

    height: Optional[Measured]
    angle: Measured
    reject: Optional[str]

@final
class Corner:
    """Where two straight pieces cross, and their angle in radians, 0 to π. A flat sheet has π.

    Experimental: may change in any minor release."""

    point: MeasuredPoint
    angle: Measured

@final
class Sheet:
    """One side of a `seam`: the flat `face` beside the gap and its `edge`, a fitted `Circle` for a
    rounded one, or a point such as that of `Profile.end_of_face`.

    Experimental: may change in any minor release."""

    def __new__(cls, face: Line, edge: Union[Circle, MeasuredPoint]) -> Sheet: ...

@final
class Seam:
    """`gap` is the distance of the two edges along the face of the datum sheet. It is `None`
    when there is none, and `reject` then says why: "too_oblique" or "closed". `flush` is the
    step from the face of the datum sheet to that of the other one.

    Experimental: may change in any minor release."""

    gap: Optional[Measured]
    flush: Step
    reject: Optional[str]

@final
class Extremum:
    """An extreme point: its place in the frame of the profile, and its height over the datum.
    Both are `None` when there is none, and `reject` then says why. "too_few_points": no window has
    5 points on each side of its middle. The others say what the profile comes to before it has
    fallen clearly: "at_end" of the range, a "hole", or an edge or a ridge, "other_shape".

    Experimental: may change in any minor release."""

    point: Optional[Tuple[float, float]]
    height: Optional[Measured]
    reject: Optional[str]

@final
class Area:
    """The area between a profile and a line, in squared units. `above` and `below` the line
    are never negative, and noise adds to both; `net` is their difference. `length` is the
    stretch that the area covers, and `missing` the stretch without samples, whose area is
    not in the result.

    Experimental: may change in any minor release."""

    above: Measured
    below: Measured
    net: Measured
    length: float
    missing: float

@final
class Profile:
    """A laser profile in two dimensions, `x` along it and `y` up: an `(N, 2)` array with one
    row per scan line, in order, and NaN where a scan line has no point. Every `range` is
    `(from, to)` in `x`, and raises `ConfigError` when it is empty or not finite.

    The definitions and the numbers were tested on rendered images of a synthetic scanner
    only, not on parts of known size.

    Experimental: may change in any minor release."""

    def __new__(cls, points: PointsIn) -> Profile: ...
    @staticmethod
    def from_laser(laser: LaserProfile, frame: ProfileFrame) -> Profile:
        """The profile of a lifted stripe. The points of a profile without a pose are in the frame of
        the camera, whose z axis points away from it: take `ProfileFrame.of_sheet` for them, and
        `ProfileFrame.xz()` for a frame that has z upwards and x along the profile.

        It keeps the scores of the samples, which `end_of_face` needs to find a sharp edge."""
    @staticmethod
    def from_points(points: RaysIn, frame: ProfileFrame) -> Profile:
        """The profile of `(N, 3)` points, one row per scan line and NaN where there is none."""
    def __len__(self) -> int: ...
    @property
    def points(self) -> PointsF32:
        """`(N, 2)` points, NaN rows where a scan line has none."""
    def line(self, range: Tuple[float, float], config: Optional[PieceConfig] = None) -> LinePiece:
        """The straight piece in the range."""
    def circle(self, range: Tuple[float, float], config: Optional[PieceConfig] = None) -> CirclePiece:
        """The round piece in the range, such as a bend or a rounded edge. The radius of a short arc is
        badly known, and its sigma says so: on rendered bends it was 0.97 to 1.32 times the real
        scatter."""
    def extremum(
        self,
        range: Tuple[float, float],
        extreme: str,
        width: float,
        datum: Optional[Line] = None,
    ) -> Extremum:
        """The "highest" or the "lowest" point over the line `datum`, or over the first axis without
        one. It is that of the profile smoothed by a parabola over `width`: the highest single
        sample would be the one with the largest error. Choose `width` below the size of the crown
        and so that it holds 11 points or more, and a `range` that reaches down on both sides.

        For round shapes only. The profile has to fall clearly on both sides before the range ends,
        a hole of more than a quarter of `width` comes, or the parabola does not fit: see
        `Extremum.reject`. An edge or a ridge within a few times the noise can pass: a rib of
        0.1 mm with a flat top, at a scatter of 0.01 mm and a `width` of 1 mm, passed in one of
        8 cases and read 0.02 mm too high, and a ridge with flanks of 17° in 4 of 10 and read
        0.03 mm too low. A larger `width` lets more of them pass."""
    def area(self, range: Tuple[float, float], datum: Line, max_gap: float) -> Area:
        """The area between the profile and `datum`. Let the range begin and end where the profile lies
        on it. Points further apart than `max_gap`, a length in the unit of the profile, are not
        joined: the stretch counts as `missing`."""
    def end_of_face(self, face: Line, end: str, drop: float) -> Optional[MeasuredPoint]:
        """Where a face ends at a sharp edge, on its line; `end` is "left" or "right". It is where the
        stripe falls to half of its brightness. Beside a floor or another sheet it is where the
        profile crosses the middle between the two levels, and down a slope where it leaves the line
        by more than `drop`. `None` when the profile stops with the last scan line, and with fewer
        than 5 points on the face."""

def step(datum: Line, other: Line, max_angle: float) -> Step:
    """The step from the piece `datum` to the piece `other` beside it. It is measured square to
    `datum`, midway between the ends that face each other. Pieces at more than `max_angle`, in
    radians, have none. Raises `ConfigError` for a `max_angle` that is not in the range from 0
    to below π/2.

    Experimental: may change in any minor release."""

def corner(a: Line, b: Line) -> Optional[Corner]:
    """The corner of two straight pieces, or `None` when they are parallel.

    Experimental: may change in any minor release."""

def seam(datum: Sheet, other: Sheet, max_angle: float) -> Seam:
    """Gap and flush between two sheets side by side. The gap is measured along the face of
    `datum`, between the outermost points of the two edges. `max_angle` is as for `step`.

    Experimental: may change in any minor release."""

@final
class PlaneFit:
    """A plane as a height over `x` and `y`: `height` at `center`, the mean `(x, y)` of the points
    used, and the change of the height along the two axes, `slope`. `rms` and `max_dev` are
    distances square to the plane. `status` is as for `Circle`.

    `covariance` is a (3, 3) array over `(height, slope x, slope y)`, or `None` when the fit did
    not converge or has no more points than parameters. `point_sigma` is the standard deviation
    of one point that it uses."""

    @property
    def center(self) -> Tuple[float, float]: ...
    @property
    def height(self) -> float: ...
    @property
    def slope(self) -> Tuple[float, float]: ...
    @property
    def status(self) -> str: ...
    @property
    def rms(self) -> float: ...
    @property
    def max_dev(self) -> float: ...
    @property
    def n_used(self) -> int: ...
    @property
    def normal(self) -> Tuple[float, float, float]:
        """Unit normal, upwards."""
    @property
    def covariance(self) -> Optional[ArrayF64]: ...
    @property
    def point_sigma(self) -> Optional[float]: ...
    def at(self, x: float, y: float) -> float:
        """Height of the plane at `(x, y)`."""
    def sigma_at(self, x: float, y: float) -> Optional[float]:
        """Standard deviation of the height of the plane at `(x, y)`."""

def fit_plane(pts: RaysIn, config: Optional[FitConfig] = None) -> PlaneFit:
    """Fit a plane to `(N, 3)` points by the distance along `z`: for a surface that a scanner sees
    from above. RANSAC is not supported (`ConfigError`). Raises `ValueError` with fewer than 3
    points, for a point that is not finite, and for points in line."""

@final
class HeightGrid:
    """The cells of a `HeightMap`. `origin` is the centre of the cell in column 0 and row 0, and
    `step` the distance between columns and between rows, both in the unit of the points.
    `width` columns lie along `x` and `height` rows along `y`; a map has at most 2^28 cells.

    Experimental: may change in any minor release."""

    origin: Tuple[float, float]
    step: Tuple[float, float]
    width: int
    height: int
    def __new__(
        cls, origin: Tuple[float, float], step: Tuple[float, float], width: int, height: int
    ) -> HeightGrid: ...

@final
class Flatness:
    """How flat a surface is. `zone` is the width of the zone between two planes parallel to the
    fitted one that holds the cells: a drawing limits this one. It lies from `lowest` to
    `highest` over the fitted plane. Noise only makes it wider, by 6 to 8 times the scatter of a
    cell. `n_missing` cells under the mask had no height, and may hide a dent."""

    zone: float
    highest: float
    lowest: float
    n_cells: int
    n_missing: int

@final
class Volume:
    """A volume over and under a plane, in cubed units. `above` and `below` are never negative,
    and noise adds to both; `net` is their difference. `area` is that of the cells with a
    height, and `missing_area` that of the cells without one, whose volume is not in the
    result."""

    above: float
    below: float
    net: Measured
    area: float
    missing_area: float

@final
class PlaneStep:
    """`height` is the distance of the middle of the other region from the plane of the datum,
    positive above it. `angle` is between the planes in radians, 0 or more.

    Experimental: may change in any minor release."""

    height: Measured
    angle: float

@final
class HeightMap:
    """Heights `z` over a grid in `x` and `y`, from any number of profiles.

    A cell holds the mean of the samples whose `(x, y)` lies nearest to its centre. A cell
    without a sample is missing: it is NaN in `image` and 0 in `mask`, and nothing fills it but
    `fill_holes`.

    A `mask` argument has the shape of the map and is non-zero inside; `None` takes all cells.
    One of another shape raises `ValueError`.

    Experimental: may change in any minor release."""

    def __new__(cls, grid: HeightGrid) -> HeightMap: ...
    @staticmethod
    def from_image(grid: HeightGrid, heights: npt.NDArray[np.float32]) -> HeightMap:
        """A map from heights that exist already, such as those of a scanner's own software. A
        value that is not finite is a missing cell."""
    def add(self, points: RaysIn, map_from_points: Pose3) -> int:
        """Add samples, mapped by the pose into the frame of the map (`np.eye(4)` for points that are
        in it), and return how many lie in the grid. Those outside, and NaN rows, are left out."""
    def add_at(
        self, points: RaysIn, feed: Tuple[float, float, float], position: float
    ) -> int:
        """Add one profile at the reading `position` of an encoder. `feed` is the way of the head
        over the part for one unit of the encoder, in the frame of the map. For a constant feed
        `position` is the number of the profile."""
    @property
    def grid(self) -> HeightGrid: ...
    @property
    def image(self) -> npt.NDArray[np.float32]:
        """A copy of the heights, NaN where a cell is missing. No function measures over a missing cell.
        `threshold_binary`, `threshold_band` and `threshold_hysteresis` make it background, and
        `otsu_threshold` leaves it out. `threshold_local_contrast`, `gray_features`,
        `iso_contours` and `find` raise `ValueError`. `Edge2DDetector` and a `Caliper` find no
        edge at it. Fill small holes first (`fill_holes`), or use `between` for a uint8 mask."""
    @property
    def counts(self) -> npt.NDArray[np.uint32]:
        """Samples in each cell: 0 for a missing cell, or one that was filled."""
    @property
    def mask(self) -> ImageU8:
        """255 where a cell has a height, 0 where it is missing."""
    def between(self, low: float, high: float) -> ImageU8:
        """255 where the height lies from `low` to `high`, both included, 0 elsewhere and where it
        is missing: for `label_components`, the morphology or a `mask`."""
    def get(self, col: int, row: int) -> Optional[float]:
        """Height of a cell, `None` where it is missing or outside the grid."""
    def center(self, col: int, row: int) -> Tuple[float, float]:
        """Centre of a cell in the frame of the map."""
    def over(self, plane: PlaneFit) -> HeightMap:
        """The map of the distances from `plane`, square to it and positive above."""
    def fill_holes(self, max_cells: int) -> HeightMap:
        """The map with its holes of up to `max_cells` filled with the plane through the cells around
        them, except at the border. The filled heights are not measured, so call `plane`,
        `flatness` and `volume` before."""
    def plane(self, mask: Optional[MaskIn] = None, config: Optional[FitConfig] = None) -> PlaneFit:
        """The plane through the cells under the mask. Its covariance allows for the correlation of
        neighbouring cells. Errors are those of `fit_plane`."""
    def flatness(
        self, plane: PlaneFit, mask: Optional[MaskIn] = None, share: float = 1.0
    ) -> Flatness:
        """The narrowest zone parallel to `plane` that holds the `share` of the cells, above 0 and at
        most 1. With 1, one lost sample makes it wide; 0.999 leaves out one cell in a thousand."""
    def volume(self, plane: PlaneFit, mask: Optional[MaskIn] = None) -> Volume:
        """The volume between the surface and `plane`. Missing cells are not guessed.

        The sigma of `net` holds the error of the plane and the noise of the cells under the mask, which
        is larger on a slope. On rendered scans it was 0.9 of the real scatter for a level plate,
        1.1 for a dome of 0.5 mm and 1.2 for one of 1.5 mm. The border of the mask, half a cell times
        the height there, is not in it, nor is an error that all cells share."""

def plane_step(datum: PlaneFit, other: PlaneFit) -> PlaneStep:
    """The step between two regions of a height map: the distance of the middle of the region of
    `other` from the plane `datum`, square to it.

    Experimental: may change in any minor release."""

# ---------------------------------------------------------------------------
# curve: planar curve geometry
# ---------------------------------------------------------------------------

@final
class CurveFrames:
    """The tangent, normal and signed curvature at every vertex of a `Curve`, one row
    per vertex. Normals are `(-t_y, t_x)`; curvature is positive where the curve turns
    towards its normal, in the inverse of the curve's unit."""

    @property
    def tangents(self) -> PointsF32: ...
    @property
    def normals(self) -> PointsF32: ...
    @property
    def curvature(self) -> npt.NDArray[np.float32]:
        """`(N,)` signed curvature."""

@final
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

@final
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

@final
class OffsetDefect:
    """One invalid stretch of an `OffsetCurve`. `kind` is "fold" (the offset folds back
    where |d·κ| ≥ 1), "self_intersection" (it runs nearer than |d| to another part of
    the curve) or "collapse" (a closed offset with no valid point). `start` and `end`
    are output point indices; `s_start` and `s_end` are source arc lengths, and on a
    closed curve a stretch across the seam ends below where it starts.

    Experimental: may change in any minor release."""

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

@final
class OffsetCurve:
    """A signed offset of a `Curve`. Every span is tagged valid or invalid, and the
    invalid stretches are listed in `defects`; nothing is removed or repaired. A point
    is valid when no part of the source is nearer to it than |d| (and, with miter
    joins, it is not inside another corner's miter).

    Experimental: may change in any minor release."""

    @property
    def points(self) -> PointsF32:
        """`(N, 2)` points; a closed offset does not repeat the first."""
    @property
    def source_s(self) -> npt.NDArray[np.float32]:
        """Per point, the arc length of the source point it is the offset of."""
    @property
    def valid(self) -> npt.NDArray[np.bool_]:
        """Per span (point `i` to `i + 1`, the last back to 0 when closed)."""
    @property
    def defects(self) -> List[OffsetDefect]:
        """The invalid stretches, in order along the offset."""
    @property
    def closed(self) -> bool: ...
    def __len__(self) -> int: ...
    def is_valid(self) -> bool:
        """Whether every span is valid."""
    def valid_pieces(self) -> List[OffsetCurve]:
        """The valid stretches as separate open offsets; a valid closed offset whole."""

@final
class Curve:
    """An ordered run of `(N, 2)` points in a plane, open or closed, in the caller's
    unit: pixels for a curve measured in an image, millimetres on a calibrated plane.
    A closed curve joins its last point to its first, and a last point equal to the
    first is dropped. Raises `ValueError` for fewer than two points (three when
    closed), a non-finite point or a curve without length."""

    def __new__(
        cls, points: PointsIn, closed: bool = False
    ) -> Curve: ...
    @property
    def points(self) -> PointsF32:
        """`(N, 2)` vertices."""
    @property
    def closed(self) -> bool: ...
    @property
    def length(self) -> float:
        """Total length, the closing segment of a closed curve included."""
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
        the neighbouring vertices' tangents over the arc length between them, and is
        1/R on a circular arc at every vertex, the ends included."""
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
        non-finite distance or a join setting out of range.

        Experimental: may change in any minor release."""
    def to_plane(self, image_to_plane: ImageToPlane) -> Curve:
        """This pixel curve mapped point by point onto the plane that is measured, in
        millimetres, so that its frames are metric. Raises `ValueError` when a vertex
        does not map onto the plane."""


# ---------------------------------------------------------------------------
# metric.rig: planar rig substrate poses
# ---------------------------------------------------------------------------

ArrayF64 = npt.NDArray[np.float64]

@final
class MotionNoise:
    """Per-step 1-σ change of the increment, at the rig's lever centre.

    Experimental: may change in any minor release."""
    translation_mm: float
    rotation_rad: float
    def __new__(cls, *, translation_mm: float = 0.1, rotation_rad: float = 1e-3) -> MotionNoise: ...

@final
class RigPoseTuning:
    """Numerical effort of `RigPoseEstimator`: the most `iterations` per step, the update in
    mm below which they stop, and a floor in px added in quadrature to every shift's
    standard deviation.

    Experimental: may change in any minor release."""

    iterations: int
    tolerance_mm: float
    shift_sigma_floor_px: float
    def __new__(cls, *, iterations: int = 20, tolerance_mm: float = 1e-7,
                 shift_sigma_floor_px: float = 0.05) -> RigPoseTuning: ...

@final
class RigPoseConfig:
    """`anchor` is the frame-0 substrate→plane `(tx, ty, theta)`. A step's rotation
    is expected to be the previous step's, or none, as `rotation_hold` says (`'previous'` or
    `'zero'`), to within `rotation_prior_sigma_rad`. This is averaged with what the views
    measure, by the certainty of each, and has no weight where they measure the rotation to
    a third of that σ. A step whose rotation is mostly the expected one, because there is one
    view or they see nearly the same point, is a `'single_view'` one. With `'zero'` a real
    rotation is drawn towards none at every such step, and the reported σ does not cover
    what is lost.

    Experimental: may change in any minor release."""
    anchor: tuple[float, float, float]
    huber_k: float
    tukey_c: float | None
    max_closure_px: float | None
    rotation_hold: str
    rotation_prior_sigma_rad: float
    motion_noise: MotionNoise
    tuning: RigPoseTuning
    def __new__(cls, *, anchor: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 huber_k: float = 2.0, tukey_c: float | None = 6.0,
                 max_closure_px: float | None = None, rotation_hold: str = "previous",
                 rotation_prior_sigma_rad: float = 1e-3,
                 motion_noise: MotionNoise | None = None,
                 tuning: RigPoseTuning | None = None) -> RigPoseConfig: ...

@final
class RigSmootherConfig:
    """Settings of `RigPoseEstimator.smooth`. `motion_noise` defaults to `MotionNoise()`: the
    change of the step from one frame to the next. A step further than `gate_sigma` standard
    deviations from the prediction counts as unmeasured; `None` turns that off. Single wrong
    steps, and two that disagree, are rejected. Two that agree within ten steps, or three or
    more in a row, count as motion: they are used, and their `gated` flags are cleared. A
    move that comes back less often than every ten steps is lost as an error: raise
    `motion_noise` for such a stop-and-go motion.

    Experimental: may change in any minor release."""

    motion_noise: MotionNoise
    gate_sigma: float | None
    def __new__(cls, *, motion_noise: MotionNoise | None = None,
                 gate_sigma: float | None = 5.0) -> RigSmootherConfig: ...

@final
class RigTrajectory:
    """Per-frame arrays have one row per frame, the anchor first; per-view arrays
    one row per step. NaN marks an absent value.

    Experimental: may change in any minor release."""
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
                          external: ArrayF64) -> float | None:
        """The path length of the substrate point `point` divided by that of `external`, `(F, 2)`;
        `None` when the external path has no length. Noise makes it too large: see `scale_ratio`."""
    def scale_ratio(self, point: tuple[float, float], external: Measured) -> Measured | None:
        """The path length of the substrate point `point` divided by `external`, the length of
        the same path from an encoder, a robot or a gauge, in mm. 1 where the scale is right,
        1.01 where lengths are 1% too long. Compare it with 1 at 3 `sigma`.

        Steps are joined until they stand out of the noise. A path that turns, jitters or comes
        back in between is longer than that, so the ratio can be too small. `sigma` covers it,
        with the random error of the steps and of `external`; it is `None` when `external` has
        none. An error of 1% shows on a straight path with steps of 30 of their own standard
        deviations (`increment_covariances`) or more.

        A step that is "bridged" or "single_view" may be wrong by as much as the longest measured
        step, and `sigma` covers that too. One in a hundred hides an error of 1%.

        `None` instead of a ratio when less than half of the motion stands out of the noise, when
        more than three steps in a row are bridged, when more than one step in ten is bridged or
        "single_view", or when `external` is 0. `None` or a wide `sigma` means that the scale was
        not checked, not that it is right.

        An `external` that is negative, not finite or so small that the ratio overflows raises
        `ValueError`."""

@final
class RigSmoothed:
    """A smoothed trajectory, one row per frame, the anchor first. `gated` flags the steps
    whose own measurement was rejected and not taken back.

    Experimental: may change in any minor release."""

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
                          external: ArrayF64) -> float | None:
        """The path length of the substrate point `point` divided by that of `external`, `(F, 2)`;
        `None` when the external path has no length."""

@final
class RigPoseEstimator:
    """One rigid SE(2) substrate pose per frame from per-view translations.

    Experimental: may change in any minor release."""
    def __new__(cls, config: RigPoseConfig | None = None) -> RigPoseEstimator: ...
    def estimate(self, plane_to_image: ArrayF64, d_px: ArrayF64, covariance: ArrayF64,
                 centroid: ArrayF64, accepted: npt.NDArray[np.bool_],
                 closure: ArrayF64 | None = None) -> RigTrajectory:
        """`plane_to_image` (V, 3, 3); `d_px`, `centroid` (S, V, 2); `covariance`
        (S, V, 3) as [xx, xy, yy] px²; `accepted` (S, V); `closure` (S, V), NaN where
        absent. All float64. A NaN in `d_px` marks a missing shift."""
    def smooth(self, trajectory: RigTrajectory,
               config: RigSmootherConfig | None = None) -> RigSmoothed:
        """Smooth a trajectory's steps over the whole sequence."""

# ---------------------------------------------------------------------------
# corr: cross-correlation matching + displacement

@final
class TranslationTuning:
    """Numerical effort of `TranslationEstimator`: pyramid levels, iterations, the update in
    pixels below which they stop, the Huber cutoff in standard deviations, and the least
    texture for a shift to be determined."""

    max_levels: int
    iterations: int
    tolerance: float
    huber: float
    min_texture: float
    def __new__(cls, *, max_levels: int = 3, iterations: int = 30,
                 tolerance: float = 0.005, huber: float = 1.5,
                 min_texture: float = 1e-5) -> TranslationTuning: ...

@final
class RegionCheck:
    """Covariance-normalized regional consistency: the largest regional chi-square must
    not exceed `max_chi2`; `bias_floor_px` is added in quadrature to each component."""
    max_chi2: float
    bias_floor_px: float
    def __new__(cls, *, max_chi2: float = 13.8, bias_floor_px: float = 0.1) -> RegionCheck: ...

@final
class TranslationConfig:
    """Search and acceptance limits of `TranslationEstimator`.

    `search_radius` is in pixels around the prediction. `min_support` is the least number
    of pixels valid in both images, `min_score` the least correlation (`None` for no floor)
    and `min_margin` its least lead over a competing shift. `region_check=None` turns off the
    comparison of the image quadrants."""

    search_radius: int
    min_support: int
    min_score: float | None
    min_margin: float
    region_check: RegionCheck | None
    tuning: TranslationTuning
    def __new__(cls, *, search_radius: int = 12, min_support: int = 400,
                 min_score: float | None = 0.5, min_margin: float = 0.02,
                 region_check: RegionCheck | None = RegionCheck(),
                 tuning: TranslationTuning | None = None) -> TranslationConfig: ...

@final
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

@final
class TranslationEstimator:
    """Masked subpixel registration. Python conversion copies inputs."""
    def __new__(cls, config: TranslationConfig | None = None) -> TranslationEstimator: ...
    def estimate(self, previous: ImageAny, current: ImageAny, *,
                 previous_mask: MaskIn | None = None,
                 current_mask: MaskIn | None = None,
                 prediction: tuple[float, float] | None = None) -> Translation:
        """The shift from `previous` to `current`, in pixels. The images must share a dtype.
        Pixels where a mask is 0 are ignored. `prediction` centres the search. Raises
        `ValueError` for mismatched sizes or dtypes; a failed estimate is a `status`."""
# ---------------------------------------------------------------------------

def find(
    scene: ImageAny, template: CorrTemplate, config: Optional[CorrConfig] = None
) -> Optional[CorrMatch]:
    """Finds `template`'s best match in a scene of the template's dtype; `None` when no place
    reaches `min_score`, or the scene is flat or smaller than the template. Raises
    `ValueError` for another dtype, and for a NaN or infinite pixel; `ConfigError` for a config
    that no search can use, such as a `min_score` that no score reaches.

    The result is the best place found, not proof that the target is there: a scene without it
    gives some other place. Set `min_score`, and compare the score with the next best place, by
    asking `find_topk` for one match more than you expect. If the two are close, the scene holds
    several places like the template, or the target is missing.

    The position and, with `rotation`, the angle are refined from the best whole pixel by a
    fit of the grey values with one gain and one offset. For a 64 px template on synthetic
    texture with 1 grey level of noise the bias is at most 0.012 px and 0.006 degrees. Texture
    in one direction only, such as a straight edge, fixes the position across it and not along
    it, at a score that is as high.

    A match can be lost: the search starts on a coarse pyramid level and follows only the
    best places down. By default it is repeated with more places when the result is in doubt
    (`CorrSearchTuning.beam_width`). On synthetic texture that does not resemble the template,
    every upright copy of a template of 24 to 256 px was found, and at least 99 of 100 turned
    ones. In scenes that repeat the template's own pattern it was 98 of 100 upright copies and
    91 of 100 turned ones, or more, depending on the size.

    A small template is slow in a large image, above all with rotation. A template under 24 px
    is searched at full resolution, one under 48 px at half and one under 96 px at a quarter,
    so 48 px took 1/15 of the time of 47 px. A result in doubt, as in a scene without the target,
    takes 2 to 5 times as long for a template under 96 px and 12 to 28 times for a larger one,
    whose first search is quick. Pass a crop of the scene if you can."""

def find_topk(
    scene: ImageAny,
    template: CorrTemplate,
    k: int,
    config: Optional[CorrConfig] = None,
) -> List[CorrMatch]:
    """Finds up to `k` matches, best score first; empty when no candidate reaches
    `min_score`. Matches can be lost, and small templates are slow, as for `find`."""

def displacement(
    prev: ImageAny, curr: ImageAny, config: DisplacementConfig
) -> Displacement:
    """Two-stage subpixel inter-frame shift: bounded ZNCC search + (by
    default) translation-only Lucas-Kanade refinement. One gain and one offset over the
    window do not move the result, unless grey values saturate. A brightness ramp across the
    window does: 60 levels over 24 px moved the shift by 0.17 px rms. Both images have the same
    dtype, `uint8`, `uint16` or `float32`; a NaN or infinite pixel in the searched region raises
    `ValueError`.

    A window that is not found is a result, and its `status` says why. Raises `ValueError`
    only for a window or a `search` that does not fit the images, and `ConfigError` for a
    `min_score` outside -1 to 1 or a negative `search`. Only placements with the whole
    window inside `curr` are searched: if the content moved partly out of the image, a wrong
    shift can come back with a high score. It mostly has the `status` `"image_edge"`, as
    has a right shift, also of 0, that leaves the window against an edge. Content that left by
    1.5 px or more can also match elsewhere, at a score of about 0.7. Keep the
    window `search` pixels from every edge to avoid both."""

@final
class MaskedZncc:
    """How well two images agree over the pixels that both have, from `masked_zncc`."""

    @property
    def zncc(self) -> Optional[float]:
        """The correlation, from -1 to 1. `None` when an image has the same value at all the
        pixels compared, or there is none."""
    @property
    def pixels(self) -> int:
        """How many pixels were compared."""

def masked_zncc(
    a: ImageAny,
    b: ImageAny,
    mask_a: Optional[MaskIn] = None,
    mask_b: Optional[MaskIn] = None,
) -> MaskedZncc:
    """Correlation of two images of one size and dtype, pixel by pixel, where both masks are not
    0. No mask means the whole image.

    It compares the images as they lie and searches nothing: 1 when one is the other times a gain
    plus an offset, near 0 when they have nothing in common. It tells whether two views of a
    `Mosaic` show the same thing at the same place. Raises `ValueError` for another size, and for
    a NaN or infinite pixel where both masks are not 0."""

# ---------------------------------------------------------------------------
# scale: estimate-then-verify
# ---------------------------------------------------------------------------

def estimate_scale_moments(
    scene: ImageU8,
    model: ShapeModel,
    roi: Tuple[float, float, float, float],
    config: Optional[MomentScaleConfig] = None,
) -> Optional[ScaleEstimate]:
    """Estimate scale from a segmented scene blob's spatial spread vs. the
    taught model's own. Works on any model. `None` when no component of `config.min_area`
    pixels is found.

    Experimental: may change in any minor release."""

def estimate_scale_logpolar(
    scene: ImageU8,
    model: ShapeModel,
    approx_center: Tuple[float, float],
    config: Optional[LogPolarScaleConfig] = None,
) -> Optional[ScaleEstimate]:
    """Estimate scale (and, with `config.angle_margin` set, rotation) via
    log-polar ZNCC correlation. Requires `model.teach_point_count > 0`
    (teach data, from format 4 or later). Edges in the inner quarter of the
    model's radius do not count, so a part whose strong edges all lie there can
    be estimated far off. `None` when the scene has no edge around `approx_center`.

    Experimental: may change in any minor release."""

def find_scale_invariant_roi(
    scene: ImageU8,
    model: ShapeModel,
    roi: Tuple[float, float, float, float],
    config: Optional[ScaleInvariantConfig] = None,
) -> List[ShapeMatch]:
    """Estimate scale via `estimate_scale_moments` over `roi`, resample
    `model` at that estimate, and verify in a narrow band -- one call for
    the whole estimate-then-verify strategy. Empty list, not an error, when there is
    nothing to estimate from or nothing scores above `config.search.min_score`.

    Experimental: may change in any minor release."""

def find_scale_invariant_center(
    scene: ImageU8,
    model: ShapeModel,
    center: Tuple[float, float],
    config: Optional[ScaleInvariantConfig] = None,
) -> List[ShapeMatch]:
    """Same as `find_scale_invariant_roi`, estimating scale via
    `estimate_scale_logpolar` around `center` instead of segmenting `roi`.

    Experimental: may change in any minor release."""

# ---------------------------------------------------------------------------
# Free functions
# ---------------------------------------------------------------------------

def detect_edges(img: ImageAny, config: Optional[Edge2DConfig] = None) -> List[Edgel]:
    """Subpixel edge points of an image, with `Edge2DConfig()` when `config` is `None`."""
def detect_line_segments(
    img: ImageAny, config: Optional[LsdConfig] = None
) -> List[LineSegment]:
    """Straight line segments of an image, with `LsdConfig()` when `config` is `None`."""
def fit_ellipse(pts: PointsIn, config: Optional[FitConfig] = None) -> Ellipse:
    """Fit an ellipse to `(N, 2)` points by orthogonal distance. Raises `ValueError` when they do
    not determine one, for a coordinate that is not finite, an array of another shape or an
    invalid config. Check `status` for a fit that stopped early."""
def fit_circle(pts: PointsIn, config: Optional[FitConfig] = None) -> Circle:
    """Fit a circle to `(N, 2)` points by orthogonal distance. Raises `ValueError` when they do
    not determine one, for a coordinate that is not finite, an array of another shape or an
    invalid config. Check `status` for a fit that stopped early."""
def fit_line(pts: PointsIn, config: Optional[FitConfig] = None) -> Line:
    """Fit a line to `(N, 2)` points by orthogonal distance. Raises `ValueError` when they do
    not determine one, for a coordinate that is not finite, an array of another shape or an
    invalid config. Check `status` for a fit that stopped early."""
def fit_rect(
    sides: Sequence[PointsIn], config: Optional[FitConfig] = None
) -> RectFit:
    """Fit a rectangle with four right angles to points whose side is known.

    `sides[k]` holds the `(N, 2)` points of side `k`, as `Rectangle` numbers them: starting
    anywhere, and going around in the sense from +x to +y. All points share one centre, one
    angle and two sizes, so a short side takes its direction from the long ones. Leave out
    points near the corners. Each side is also fitted alone, with the same settings.

    Raises `ConfigError` for an invalid config and `ValueError` for other than four sides.
    Points that give no rectangle are in `RectFit.rect_error`."""
def fit_slot(
    sides: Sequence[PointsIn],
    ends: Sequence[PointsIn],
    config: Optional[FitConfig] = None,
) -> SlotFit:
    """Fit a slot to points whose side or end is known.

    `ends[0]` holds the `(N, 2)` points of the end in the direction of the slot and `ends[1]`
    those of the opposite one. `sides[0]` is the side at +90° from that direction, at +y for a
    slot along +x, and `sides[1]` faces it. Each part is also fitted alone.

    Raises `ConfigError` for an invalid config and `ValueError` for other than two sides and two
    ends. Points that give no slot are in `SlotFit.slot_error`."""
def point_point_distance(a: PointLike, b: PointLike) -> Measured:
    """Distance between two points: centres, corners or plain points. A distance of a few
    standard deviations reads too large on average, see `Measured`."""
def point_line_distance(point: PointLike, line: Line) -> Measured:
    """Distance of a point from a line, never negative. The line is infinite, and the error of
    its angle grows with the distance from the middle of the edge."""
def line_line_intersection(a: Line, b: Line) -> Optional[MeasuredPoint]:
    """Where two infinite lines cross, with the covariance of the corner, or `None` for
    parallel lines."""
def line_line_angle(a: Line, b: Line) -> Measured:
    """The smaller angle between two lines, in radians, 0 to π/2. For edges that should be
    parallel or square use `parallelism` or `perpendicularity`, whose angle has a sign."""
def line_circle_distance(line: Line, circle: Circle) -> Measured:
    """Distance from an infinite line to the outline of a circle: that of the centre less the
    radius. Negative when the line cuts the circle, by how far it reaches in."""
def circle_circle_distance(a: Circle, b: Circle) -> Measured:
    """Smallest distance between the outlines of two circles, not between their centres: the
    clearance when they are apart, the thinnest wall of the ring when one is inside the other,
    and negative when they cross."""
def concentricity(feature: Circle, reference: Circle) -> Concentricity:
    """How far the centre of `feature` is from that of `reference`. Two circles with one
    centre never measure 0, see `Measured`."""
def diameter(circle: Circle) -> Measured:
    """Diameter of a fitted circle."""
def gap(first: Line, second: Line, reference: str, max_angle: float) -> Gap:
    """The width between two nearly parallel edges, such as a slot, a tab or a seam.

    It is measured perpendicular to the `reference` direction, "mean" for the mean of the two
    edges, or "first" or "second" for the edge that a drawing names as the datum, and only over
    the stretch where both edges have points (`Line.extent`). Edges at more than `max_angle`,
    in radians, have no width. Raises `ConfigError` for another `reference`, and for a
    `max_angle` that is not in the range from 0 to below π/2."""
def parallelism(measured: Line, reference: Line, length: float) -> Orientation:
    """How far `measured` is from parallel to `reference`, which counts as infinite. `length` is
    the length over which the drawing asks for the zone, in the units of the fits: the whole
    side, not the stretch between the outermost calipers (`Line.extent`), which is shorter and
    lets a bad part pass. Raises `ConfigError` when it is not positive and finite."""
def perpendicularity(measured: Line, reference: Line, length: float) -> Orientation:
    """How far `measured` is from square to `reference`. Otherwise as `parallelism`."""
def contour_deviation(
    nominal: Curve,
    stations: PointsIn,
    measured: PointsIn,
    max_unseen: float,
    point_sigma: Optional[float] = None,
    alignment: str = "as_placed",
) -> ContourDeviation:
    """The signed deviation of measured edge points from a nominal contour.

    `nominal` is the contour from a drawing or a good part, placed where the part should be.
    `stations` (N, 2) are the places on it where an edge was looked for, and `measured` (N, 2)
    the edges found there, such as `TrackedEdge.points` and `TrackedEdge.edge`. A NaN row means
    that nothing was seen there, which is never taken for good. All three are in one unit.

    The deviation is the distance to the nominal contour, not the offset along the scan. The
    nearest point is looked for no further from the station along the contour than twice the
    distance from the station to the edge. This is the zone of a profile of a line, and not a
    statement of conformity to ISO 1101.

    `max_unseen` is the longest stretch of the nominal contour that may lie between two measured
    stations: with a longer one the result never passes. **A narrow defect can hide, however high it
    is**, because beside a flank a strip still sees the nominal edge. Take 2.5 station spacings: one
    station without an edge is then accepted, and two in a row are not.

    With an `EdgeTracker`, a defect of at least
    `max_unseen + 2 * half_width + 4 * sqrt(sigma**2 + blur**2)` pixels does not pass **if** it is that
    wide everywhere from the nominal contour to the limit, and at least twice as high as the limit, and
    the `threshold` of its `EdgeCaliper` is at least twice the noise of the image and a fortieth of the
    edge's `strength`, and `sigma` is at least 1 px, and this is 2.5 spacings. `half_width` and `sigma` are the caliper's, `blur` is
    the sigma of the image's own blur. The guide "Compare an outline with a drawing" explains each
    condition, how to get the blur, and the settings for narrower defects.

    `point_sigma` is the standard deviation of one measured point. `alignment` is "as_placed", or
    "best_fit" for the rotation and shift with the smallest sum of squared distances: **it hides that
    the part is shifted or turned**, by `ContourDeviation.motion`.

    Raises `ConfigError` for a `max_unseen` that is not positive and finite, a `point_sigma` that
    is negative or not finite, and another `alignment`; `ValueError` for arrays of different
    length, for an infinite coordinate, when no station saw an edge, most often because the tracker
    had the wrong polarity, and for a best fit of fewer than 4 points."""
def fit_rigid(
    src: PointsIn,
    dst: PointsIn,
    weights: Optional[npt.NDArray[np.float32]] = None,
    config: Optional[FitConfig] = None,
) -> PoseFit:
    """Fit the rigid transform `dst ≈ T · src` to matched (N, 2) points.

    `weights` is (N,), non-negative; only ratios matter. `config` lengths are in
    the units of the points. Raises `ValueError` for mismatched lengths, fewer than
    two pairs, coincident points, or no RANSAC consensus."""

def fit_similarity(
    src: PointsIn,
    dst: PointsIn,
    weights: Optional[npt.NDArray[np.float32]] = None,
    config: Optional[FitConfig] = None,
) -> PoseFit:
    """As `fit_rigid`, with a uniform scale as well."""

def find_shape_model(
    scene_image: ImageAny,
    model_image: ImageAny,
    roi: Tuple[float, float, float, float],
    model_config: Optional[ShapeModelConfig] = None,
    search_config: Optional[ShapeSearchConfig] = None,
    model_mask: Optional[MaskIn] = None,
) -> List[ShapeMatch]:
    """Teach a `ShapeModel` from `roi` of `model_image` and find it in `scene_image`, in one call.
    Build the model once and use `ShapeMatcher` when there are several scenes."""
@overload
def otsu_threshold(img: Union[ImageU8, npt.NDArray[np.uint16]]) -> int: ...
@overload
def otsu_threshold(img: npt.NDArray[np.float32]) -> float:
    """The grey value that best splits the pixels into two classes: the largest of the darker
    one. Use it with `threshold_binary`. An `int` for an integer image. A float32 image is
    tried at 4096 steps between its smallest and largest value; NaN and infinite pixels do
    not count. 0 when all pixels are equal."""
def threshold_binary(img: ImageAny, threshold: float) -> ImageU8:
    """255 where a pixel is greater than `threshold`, 0 elsewhere and for NaN. For an integer
    image `threshold` must be an `int` within the range of its dtype."""
def threshold_band(img: ImageAny, low: float, high: float) -> ImageU8:
    """255 where `low <= pixel <= high`, 0 elsewhere. An infinite limit leaves that side open,
    and a NaN pixel is 0. Raises `ConfigError` for a NaN limit or `low > high`."""
def threshold_hysteresis(
    img: ImageAny, low: float, high: float, connectivity: int = 8
) -> ImageU8:
    """255 where a pixel is greater than `low` and connected, through such pixels, to one
    greater than `high`; 0 elsewhere. `high` decides which objects count, `low` how far they
    reach. Raises `ConfigError` for a NaN level or `low > high`."""
def threshold_local_contrast(
    img: ImageAny,
    radius: int = 15,
    deviations: float = 0.2,
    min_contrast: float = 10.0,
    foreground: str = "bright",
) -> ImageU8:
    """255 where a pixel is above the mean of the square of side `2 * radius + 1` around it by
    more than `deviations` standard deviations of that square and by more than `min_contrast`
    grey levels; 0 elsewhere. With `foreground` "dark", below it.

    Make the square larger than the widest object. `min_contrast` keeps noise out of empty
    areas: three or four times the noise. Its default suits 8 bits. Raises `ConfigError` for a
    setting out of range, and `ValueError` for a pixel that is not finite."""
def combine_masks(a: MaskIn, op: str, b: MaskIn) -> ImageU8:
    """Join two masks of one shape. `op` is "intersect", "union", "subtract" (in `a` and not in
    `b`) or "xor". Any value but 0 is in a mask; the result holds 0 and 255."""
def invert_mask(mask: MaskIn) -> ImageU8:
    """255 where `mask` is 0, and 0 elsewhere."""
def fill_holes(
    mask: MaskIn, max_area: Optional[int] = None, connectivity: int = 8
) -> ImageU8:
    """Fill the background that the regions of `mask` enclose, or only holes of at most
    `max_area` pixels. Background that touches the image border is no hole. `connectivity` is
    that of the regions, 4 or 8. The result holds 0 and 255."""
def label_components(
    img: MaskIn, connectivity: int = 8
) -> Tuple[npt.NDArray[np.int32], int]:
    """Label the connected non-zero regions of `img`, with `connectivity` 4 or 8. Returns
    `(labels, n)`: 0 is background and the regions are 1 to `n`."""
def component_stats(
    label_img: npt.NDArray[np.int32], n_labels: int, min_area: int = 1
) -> List[ComponentStats]:
    """Size and position of each component with at least `min_area` pixels. `label_img` and
    `n_labels` are what `label_components` or `watershed` returned: 0 is
    background and the regions are 1 to `n_labels`. Raises `ValueError` for a label outside that range."""
def blob_features(
    label_img: npt.NDArray[np.int32], n_labels: int, min_area: int = 1
) -> List[BlobFeatures]:
    """Shape measurements of each component with at least `min_area` pixels. `label_img` and
    `n_labels` are what `label_components` or `watershed` returned: 0 is
    background and the regions are 1 to `n_labels`. Raises `ValueError` for a label outside that range."""
def gray_features(
    label_img: npt.NDArray[np.int32],
    n_labels: int,
    img: ImageAny,
    min_area: int = 1,
    ring_gap: int = 2,
    ring_width: int = 3,
) -> List[GrayFeatures]:
    """Grey values of `img` under each region with at least `min_area` pixels, sorted by label.

    A region's `contrast` is to a ring: the pixels at most `ring_gap + ring_width` px from it
    and more than `ring_gap` px from every region. With `ring_width` 0 there is none. Raises
    `ValueError` when the shapes differ, or a pixel of a region or its ring is not finite."""
def inscribed_circles(
    label_img: npt.NDArray[np.int32], n_labels: int, min_area: int = 1
) -> List[InscribedCircle]:
    """The largest circle inside each region with at least `min_area` pixels, sorted by label:
    where it is thickest, and how thick. The radius is up to 1.2 px too small and 0.5 px too
    large. Of several places the first in raster order is taken. Other regions and everything
    outside the image are outside."""
def keep_regions(
    label_img: npt.NDArray[np.int32], keep: List[int]
) -> Tuple[npt.NDArray[np.int32], int]:
    """Keep the regions whose labels are in `keep` and number them from 1 without gaps, in the
    order of their old labels. The rest becomes 0. Labels that no pixel has are ignored.
    Returns `(labels, n)`."""
def remove_border_regions(
    label_img: npt.NDArray[np.int32],
) -> Tuple[npt.NDArray[np.int32], int]:
    """Remove the regions that touch the image border, whose true size is not known, and
    number the rest from 1 without gaps. Returns `(labels, n)`."""
def boundaries(
    label_img: npt.NDArray[np.int32], n_labels: int, connectivity: int = 8
) -> List[BoundaryLoop]:
    """The outer loop and the holes of every labelled region, ordered by label. Pass the
    `connectivity` the labels were made with, 4 or 8. 0 is background and every positive
    value a region; `n_labels` does not limit them. Raises `ValueError` for a negative
    label."""
def boundaries_of_mask(img: MaskIn, connectivity: int = 8) -> List[BoundaryLoop]:
    """Label the non-zero regions of a mask and trace their boundaries, as `boundaries`."""
def iso_contours(img: ImageAny, level: float) -> List[IsoContour]:
    """Contours where the image crosses `level`; the side at or above it is on the right of
    travel on screen. Raises `ValueError` for a non-finite level or pixel."""
def adaptive_threshold(
    img: ImageU8, radius: int = 15, offset: float = 0.0
) -> ImageU8:
    """255 where a pixel is greater than the mean of the square of side `2 * radius + 1`
    around it minus `offset`, 0 elsewhere. At the border the mean is over the part of the
    square inside the image. With `offset` 0 a flat area is 0; a positive `offset` makes it
    255. Raises `ConfigError` for an `offset` that is NaN."""
def watershed(
    relief: npt.NDArray[np.float32], markers: List[Tuple[int, int]]
) -> Tuple[npt.NDArray[np.int32], int]:
    """Grow regions from the `(x, y)` pixels `markers` over `relief`, lowest values first, so
    they meet along its ridges: a gradient magnitude, or `-chamfer_distance(background)` to
    split touching parts. Only the order of the values matters and negative ones are fine;
    -inf floods first, +inf after every finite value and NaN last. Returns
    `(labels, n)` as `label_components` does: the region of `markers[i]` is `i + 1`, and the
    ridge between two regions is 0. Raises `ConfigError` for a marker outside the image or
    two on the same pixel."""
def build_contour_graph(
    img: ImageAny,
    edge_config: Optional[Edge2DConfig] = None,
    connectivity: int = 8,
    min_component_size: Optional[int] = None,
    record_geometry: Optional[bool] = None,
    thin: Optional[bool] = None,
    record_strengths: Optional[bool] = None,
) -> ContourGraph:
    """Detect edges and link them into a `ContourGraph`. `connectivity` is 8 or 4.
    Components of fewer than `min_component_size` (2) points are dropped. `thin` (`True`)
    first reduces the points to chains one pixel wide. `record_strengths` (`False`) keeps
    the gradient for `ContourGraph.edge_scores`."""
def build_graph_from_edgels(
    width: int,
    height: int,
    edgels: List[Edgel],
    connectivity: int = 8,
    min_component_size: Optional[int] = None,
    record_geometry: Optional[bool] = None,
    thin: Optional[bool] = None,
    record_strengths: Optional[bool] = None,
) -> ContourGraph:
    """Link the edge points of a `width` x `height` image into a `ContourGraph`.

    `connectivity` is 8 or 4. Components of fewer than
    `min_component_size` (2) points are dropped. `thin` (`True`) first reduces the points to
    chains one pixel wide. `record_strengths` (`False`) keeps
    the gradient for `ContourGraph.edge_scores`."""
def extract_laser_line(
    img: ImageAny,
    config: Optional[LaserExtractConfig] = None,
    scan_range: Optional[Tuple[int, int]] = None,
) -> LaserLine:
    """Extract a laser stripe in one call; the arguments are those of
    `LaserExtractor.extract_line`."""
def smooth_polyline(points: PointsIn, sigma: float) -> PointsF32:
    """Smooth `(N, 2)` points along the polyline with a Gaussian of `sigma` pixels of arc
    length. The first and last points do not move. Raises `ConfigError` for a `sigma` that is
    not positive."""
def simplify_polyline_rdp(points: PointsIn, epsilon: float) -> List[int]:
    """Ramer-Douglas-Peucker simplification: the ascending indices of the points to keep, so
    that every dropped point lies within `epsilon` pixels of the simplified line. A point that
    is not finite is kept, and the stretches before and after it are simplified each on its
    own. Raises `ConfigError` for an `epsilon` that is not finite and positive."""
def segment_polyline(
    points: PointsIn,
    is_closed: bool = False,
    config: Optional[ContourSegmentConfig] = None,
) -> List[ContourPrimitive]:
    """Split an ordered `(N, 2)` polyline into lines and arcs. Stretches that fit neither, or
    with a point that is not finite, are left out. The points must be in pixels: the first
    split keeps a tolerance of 0.15 to 0.75 px."""
def box_mean(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Box mean of width 2*radius+1, rounded half up, exact in integers."""
def binomial(img: ImageU8, order: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Binomial smoothing of even order 2..12, exact in integers."""
def gaussian(img: ImageAny, sigma: float, border: str = "clamp", value: float = 0.0) -> npt.NDArray[np.float32]:
    """Gaussian by sigma on uint8/uint16/float32, as float32: exact FIR below sigma 8,
    three-box cascade from 8."""
def median(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """2-D (2*radius+1)^2 median filter on uint8, exact in integers."""
def erode_gray(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Grayscale (2*radius+1)^2 erosion (box minimum) on uint8."""
def dilate_gray(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Grayscale (2*radius+1)^2 dilation (box maximum) on uint8."""
def open_gray(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Grayscale morphological opening on uint8."""
def close_gray(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Grayscale morphological closing on uint8."""
def morph_gradient(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Grayscale morphological gradient (dilate - erode) on uint8."""
def top_hat(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """White top-hat (img - open(img)) on uint8."""
def black_hat(img: ImageU8, radius: int, border: str = "clamp", value: int = 0) -> ImageU8:
    """Black top-hat (close(img) - img) on uint8."""
def local_stats(
    img: ImageAny,
    radius: int,
    mask: Optional[MaskIn] = None,
    border: str = "clamp",
    value: float = 0.0,
) -> LocalStats:
    """Mean, standard deviation and number of the valid pixels in the square of side
    `2 * radius + 1` around each pixel. The time does not depend on `radius`, at most 1023.

    A pixel is valid where `mask` is not 0; NaN and infinite pixels never are. `border` is
    "clamp" (default), "reflect101" or "constant" with `value`, which `img`'s type must be able
    to hold."""
def erode_binary(img: MaskIn, shape: str = "square", radius: int = 1) -> ImageU8:
    """Shrink the non-zero regions of a mask, from the image border too: outside counts as zero.
    `shape` is "square" or "disk" and `radius` its half size in pixels."""
def dilate_binary(img: MaskIn, shape: str = "square", radius: int = 1) -> ImageU8:
    """Grow the non-zero regions of a mask.
    `shape` is "square" or "disk" and `radius` its half size in pixels."""
def open_binary(img: MaskIn, shape: str = "square", radius: int = 1) -> ImageU8:
    """Erode, then dilate: removes specks and thin bridges, and never adds to a region.
    Outside the image counts as zero.
    `shape` is "square" or "disk" and `radius` its half size in pixels."""
def close_binary(img: MaskIn, shape: str = "square", radius: int = 1) -> ImageU8:
    """Dilate, then erode: fills pinholes and narrow cracks, and never removes from a region,
    at the border too. Outside the image counts as zero.
    `shape` is "square" or "disk" and `radius` its half size in pixels."""
def thin_binary(img: MaskIn) -> ImageU8:
    """Reduce the non-zero regions of a mask to lines one pixel wide."""
def chamfer_distance(img: MaskIn) -> npt.NDArray[np.float32]:
    """Approximate Euclidean distance of each pixel to the nearest non-zero pixel, as
    `float32`; 0 on the non-zero pixels. The others are 5.7 % below to 5.4 % above the true
    distance, and exact along a row or a column. In a mask without non-zero pixels every
    value is above 1e37."""
def euclidean_distance(img: MaskIn) -> npt.NDArray[np.float32]:
    """Exact Euclidean distance of each pixel to the nearest non-zero pixel, as `float32`; 0 on
    the non-zero pixels. What lies outside the image does not count. In a mask without
    non-zero pixels every value is inf."""
def combine_images(a: ImageAny, op: str, b: Union[ImageAny, float]) -> ImageAny:
    """Combine two images of one shape and dtype, or an image and a number, pixel by pixel.

    `op` is "add", "subtract", "abs_diff", "multiply", "min" or "max". An integer result is
    rounded and kept within the range of its dtype, where numpy's own operators wrap round."""
def linear_map(
    img: ImageAny, gain: float, offset: float = 0.0, dtype: Optional[npt.DTypeLike] = None
) -> ImageAny:
    """`gain * pixel + offset`, in the dtype of `img` or in `dtype`: uint8, uint16 or float32.
    An integer result is rounded, halves away from zero, and kept within its range."""
def stretch_contrast(
    img: ImageAny,
    low_percent: float = 1.0,
    high_percent: float = 99.0,
    mask: Optional[MaskIn] = None,
) -> ImageU8:
    """An 8-bit image in which the values between two percentiles run from 0 to 255, for
    looking at or for an operator that takes 8 bits only. The levels change with the content,
    so a fixed threshold means nothing in it; `linear_map` with fixed numbers keeps it. The
    percentiles are over the pixels where `mask` is not 0."""
def to_luma(
    img: ImageAny,
    order: str = "rgb",
    weights: Optional[Tuple[float, float, float]] = None,
) -> ImageAny:
    """One grey value per pixel from an `(H, W, 3)` image: the sum of its channels times
    `weights`, given as (red, green, blue) whatever the `order`, "rgb" or "bgr". `None`
    takes those of BT.601, (0.299, 0.587, 0.114). For one channel, use `img[..., 0]`."""
def check_image(
    img: ImageAny, levels: Tuple[float, float], mask: Optional[MaskIn] = None
) -> ImageCheck:
    """Clipping, level and sharpness of an image, to check before measuring in it. `levels` are
    the black and the white level: (0, 255) in 8 bits, (0, 4095) for 12 bits in a uint16. With
    a `mask`, only where it is not 0. Raises `ValueError` when no pixel is left or one is not
    finite."""
