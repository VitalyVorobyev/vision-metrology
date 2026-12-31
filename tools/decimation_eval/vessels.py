"""Centre lines of the vessels in HRF's hand-drawn segmentations, for the ribbon tracker.

The skeleton is that of `tools/ribbon_eval`; it needs scikit-image."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / 'ribbon_eval'))


def centrelines(path, min_length=200.):
    """[(points, width)], longest first, at 1 px along each vessel, in source pixels."""
    import paths
    mask = np.asarray(Image.open(path).convert('L')) > 127
    settings = argparse.Namespace(spur_px=30., min_length=min_length, junction_trim=30., smooth_px=8.)
    found, _ = paths.image_paths(mask, settings)
    found.sort(key=lambda p: -p['length'])
    return [(np.array(p['points']), np.array(p['width'])) for p in found]
