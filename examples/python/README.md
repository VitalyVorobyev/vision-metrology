# Python Playbook

Self-contained runnable Python examples demonstrating classical image processing, subpixel
metrology, shape matching, and masked registration over NumPy arrays (`uint8`, `uint16`, `float32`).

All scripts use synthetic ground-truth images with no external data files and assert their own
subpixel accuracy:

| Script | Workflow Covered |
| --- | --- |
| [`filtering_and_morphology.py`](filtering_and_morphology.py) | `FilterWorkspace`, exact `median`, van Herk `black_hat` background flattening, `otsu_threshold`, CCL |
| [`edge_detection.py`](edge_detection.py) | 2-D subpixel edgels (`Edge2DDetector` object & `detect_edges` free API) |
| [`contour_primitives_and_blobs.py`](contour_primitives_and_blobs.py) | `build_graph_from_edgels`, `simplify_polyline_rdp`, `segment_primitives` (lines & arcs), `blob_features` (`MinAreaRect`, solidity) |
| [`segmentation.py`](segmentation.py) | Global `otsu_threshold`, binary threshold, `label_components`, `component_stats` |
| [`fit_ellipse.py`](fit_ellipse.py) | Ellipse fitting (Fitzgibbon start, orthogonal-distance refinement) on clean and noisy contours |
| [`line_segments.py`](line_segments.py) | Line Segment Detector (`LsdDetector` / `detect_line_segments`) |
| [`measure_circles.py`](measure_circles.py) | End-to-end edgel extraction -> contour components -> RANSAC `fit_circle` |
| [`calipers.py`](calipers.py) | 1-D `Caliper.rect` / `Caliper.radial` calipers, `explain` diagnostics, and `MetrologyModel` circle fits |
| [`part_dimensions.py`](part_dimensions.py) | Image to pass or fail in millimetres: locate, calipers, plane map, `fit_rect`, `gap`, `Tolerance.check` |
| [`profile_dimensions.py`](profile_dimensions.py) | Images of a laser scan to a gap, a step and a volume with a verdict: `Profile`, `seam`, `HeightMap` |
| [`laser_and_edge1d.py`](laser_and_edge1d.py) | `Edge1DDetector`, `LevelCrossing1D` half-contrast edge, and saturated `extract_laser_line` |
| [`ribbon_track.py`](ribbon_track.py) | Multi-pass `RibbonTracker` along a curved prior with gap & clearance rejection diagnostics |
| [`shape_matching.py`](shape_matching.py) | Pyramid `ShapeModel` + 360° `ShapeMatcher` + coordinate mapping verification |
| [`masked_registration.py`](masked_registration.py) | `TranslationEstimator` with dual foreground validity masks and gain/offset invariance |

## Run Every Script

```bash
pip install vision-metrology numpy
for script in examples/python/*.py; do
  python "$script"
done
```
