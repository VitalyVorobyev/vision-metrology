---
name: laser-extract
description: Use this when touching the `vision-metrology::laser` module. Encodes the intended coarse→ROI→DoG→pairing→tracking behavior and defaults.
---

# Laser extraction intent (industrial)

## Stripe assumptions

* Bright-on-dark.
* Typical width: 3–6 px (default accept window 2–10 px).

## Pipeline (expected)

1. Coarse estimate per scan (max or COM).
2. Precise pass in an ROI around prediction:

   * 1D DoG response → extrema
   * choose Rising→Falling pair
   * apply width constraints + prior to predicted center
3. Continuity along scan axis:

   * allow short gaps
   * drop a followed pair that may be noise when a stronger one is elsewhere on the line: the
     ROI always holds some pair made of noise
   * reacquire on the whole line after max gap exceeded
   * `CoarseMethod::NearBrightest` holds both searches near the brightest spot, for a lit target in
     view. It loses a stripe beside something brighter, so it is never the default

## Performance expectations

* Rows scan is the fast path (contiguous slices).
* One scan loop serves both axes and every access mode, so their samples are identical.
* Cols scan:

  * default: gather ROI segment into scratch buffer
  * optional: accept caller-provided transposed view

## “Don’t do”

* Quadratic peak fit on intensity (stripe can be wide/flat/saturated).
