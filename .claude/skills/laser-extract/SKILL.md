---
name: laser-extract
description: Use this when touching the `vision-metrology::laser` module. Encodes the intended DoG→pairing→path behavior and defaults.
---

# Laser extraction intent (industrial)

## Stripe assumptions

* Bright-on-dark: the scene is dark apart from the laser. Do not tune or test for a lit target.
* Typical width: 3–6 px (default accept window 2–10 px).
* It goes on smoothly for `min_lines` (12) scan lines or more.

## Pipeline (expected)

1. Per scan line, over the whole line:

   * 1D DoG response → extrema
   * the 32 strongest Rising→Falling pairs within the width window
2. Over all lines together: the best path through the pairs, with an absent state
   ([ADR-0031](../../../docs/dev/adr/0031-laser-stripe-path.md)). No line is judged alone.
3. Optional running median.

Costs are in lines (what one line of stripe earns), so no setting depends on the pixel type. Do not
add a threshold on noise or brightness: each one tried lost strong stripes somewhere.

## Performance expectations

* Rows scan is the fast path (contiguous slices).
* One scan loop serves both axes and every access mode, so their samples are identical.
* Cols scan:

  * default: copies blocks of columns into a scratch buffer
  * optional: accept caller-provided transposed view

## “Don’t do”

* Quadratic peak fit on intensity (stripe can be wide/flat/saturated).
* Tune on the real frames that the evidence counts. `tests/laser_scenes.rs` has the scenes to tune on.
