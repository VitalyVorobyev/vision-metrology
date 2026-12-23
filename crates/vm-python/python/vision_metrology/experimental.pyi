"""Type stubs for `vision_metrology.experimental`: outside the compatibility promise.

Hand-maintained: keep in step with the `_experimental` submodule in `src/lib.rs`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, final

import numpy as np

from . import TranslationConfig

__all__ = ["Similarity", "SimilarityConfig", "SimilarityEstimator"]

@final
class SimilarityConfig:
    """Search limits of `SimilarityEstimator`. `translation` holds the settings shared with
    `TranslationEstimator`. The transform may differ from the prediction by at most
    `max_angle` radians and `max_log_scale` in the logarithm of the scale."""

    # The default translation config carries similarity's own iterations and RegionCheck;
    # a plain TranslationConfig() passed here carries translation's.
    translation: TranslationConfig
    max_angle: float
    max_log_scale: float
    def __new__(cls, *, translation: Optional[TranslationConfig] = None, max_angle: float = 0.05, max_log_scale: float = 0.05) -> SimilarityConfig: ...

@final
class Similarity:
    """Only status='accepted' permits using the previous-to-current transform."""
    transform: Optional[Tuple[float, float, float, float]]  # tx, ty, angle radians, scale
    score: Optional[float]
    margin: Optional[float]
    support: int
    residual_rms: Optional[float]
    residual_max: Optional[float]
    gain: Optional[float]
    offset: Optional[float]
    covariance: Optional[List[List[float]]]  # centre dx/dy, angle, log-scale
    regions: int
    region_error: Optional[float]  # px, within each region's RMS radius
    region_chi2: Optional[float]
    status: str

@final
class SimilarityEstimator:
    """Estimates shift, rotation and scale between two images near a prediction. Pixels where
    a mask is 0 are ignored."""

    def __new__(cls, config: Optional[SimilarityConfig] = None) -> SimilarityEstimator: ...
    def estimate(self, previous: np.ndarray, current: np.ndarray, *, previous_mask: Optional[np.ndarray] = None, current_mask: Optional[np.ndarray] = None, prediction: Optional[Tuple[float, float, float, float]] = None) -> Similarity:
        """The transform from `previous` to `current`. The images must share a dtype.
        `prediction` is `(tx, ty, angle, scale)`, by default the identity. Raises
        `ValueError` for mismatched sizes or dtypes; a failed estimate is a `status`."""
