# Fits, dimensions and their standard deviation

Whether the standard deviation of a fit and of a dimension is the one that repeated
measurements show, and how accurate the shapes of several parts are. The headline numbers are in
the [performance guide](../performance.md), and how to use them is in
[dimensions and tolerances](../dimensions.md).

**The ratio** is the stated standard deviation over the observed spread. Below 1 the
library claims too much. Each cell is 3000 seeded fits, so the ratio itself is known to about 2 %.
The stated value is the root of the mean stated variance. The spread is given in two ways:

- **of all fits**: their standard deviation;
- **of the central 68 %**: half the width that holds them. It is the same for a normal
  distribution, and does not feel a few fits that landed far off.

The two agree without outliers. With outliers among few points they do not, and
[that is a finding](#outliers-among-few-points), not a detail of the method.

## Fits

Points on the shape with Gaussian noise of 0.05 to 0.3 px. Lines of 30 to 1500 px, circles of radius
10 to 500 px on arcs of 60° to 360°, ellipses of axis ratio 1.1 to 3.3 on arcs of 240° and 360°. With 10
(12 for an ellipse), 32 and 200 points. Outliers are 8 to 16 σ of the noise off.

| Fit | Central 68 %, all cells | All fits, no outliers | Lowest cell |
|---|---:|---:|---|
| `fit_line` | 0.94–1.07 | 0.98–1.06 | A RANSAC start and no loss |
| `fit_circle` | 0.94–1.08 | 0.96–1.04 | the same |
| `fit_ellipse` | 0.89–1.09 | 0.83–1.02 | 12 points, Tukey radius of 3.5 σ |

The cells combine no loss, Huber at 1 and 1.5 σ, Tukey at 3.5 and 5 σ, a RANSAC start, and 0, 10
and 20 % of outliers. The ellipse through 12 points with 20 % of outliers is left out: 5 parameters
and 2 outliers leave too little, and one fit in seven keeps an outlier.

**A robust loss needs a correction.** The residual variance taken from the weighted residuals,
without one, gives 0.77 to 0.79 for a Tukey radius of 3.5 σ.

## Iterations

Share of fits that do not end `Converged`, over 50 000 synthetic point sets for each entry (100 000 without a
loss): 8 to 48 points, sizes of 20 to 300 px, noise of 0.01 to 0.5 px, up to 25 % outliers of 3 px, arcs of 72°
to 360°, 0 to 20 000 px from the origin.

| `max_iters` | Line, Huber | Tukey | Circle, Huber | Tukey | Ellipse, no loss | Huber | Tukey |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.6 % | 13.6 % | 1.1 % | 8.8 % | 1.9 % | 6.4 % | 17.2 % |
| 100, the default | 0.03 % | 0.2 % | 0.09 % | 0.08 % | 1.7 % | 1.2 % | 0.6 % |

- Nearly all ellipses without a loss that are left end at `AxisLimit`, where no budget helps.
- **On real parts**, 45 of 2784 line and circle fits with a Tukey loss need more than 20 iterations, and
  none more than 100.
- **A fit that is `Converged` stays where it is.** With 5000 iterations instead of 100 none of the
  converged fits above moves by more than 0.0001 px. `a_converged_fit_stays_where_it_is` in
  `tests/fit_status.rs` checks it.

## Outliers among few points

The same ratio over **all** fits, with outliers and a Tukey radius of 5 σ. A fit is *stray* when it lies more than 6 stated
standard deviations off.

| Points | Outliers | Case | Ratio, all fits | Stray fits |
|---:|---:|---|---:|---:|
| 10 | 20 % | line | 1.03–1.05 | none |
| 10 | 10 % | circle, all arcs | 0.93–1.05 | up to 0.2 % |
| 10 | 20 % | circle, arc of 180° | 0.70–0.85 | 1.3 % |
| 10 | 20 % | the same with a RANSAC start | 0.78–0.90 | 1.0 % |
| 10 | 20 % | circle, arcs of 60° and 90° | 0.59–0.69 | 2.4 % |
| 12 | 10 % | ellipse 80 × 50 on 240° | 0.57–0.92 | 2.9 % |
| 32 | 20 % | circle, all arcs | 0.99–1.02 | none |
| 32 | 20 % | ellipse 80 × 50 on 240° | 0.74–0.95 | 0.6 % |
| 32 | 20 % | the same with a RANSAC start | 0.80–0.95 | 0.4 % |
| 200 | 20 % | circle, all arcs | 0.98–1.02 | none |

These are not wrong variances of good fits. They are fits that kept an outlier, and nothing in the
residuals at that solution shows it. More points help. A RANSAC start does not.

The fits through up to 32 points start twice, from the fit to all points and from the best curve through 2,
3 or 5 of them, and that is what keeps the share low. It does not help where hardly more points are sound than
the curve has parameters. With 2 outliers among 12 points on the same ellipse 14 % of the fits keep one.

The second start may win only when it uses at least as many points. Otherwise a form error misleads it. An
ellipse of 60 × 36 px with three lobes, noise of 0.05 px and no outlier, 1000 fits:

| Points | Form error | Tukey radius | Semi-major axis off by (68 %) | In stated deviations | Without the rule |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.2 px | 0.3 px | 0.12 px | 1.4 | 0.61 px, 6.2 |
| 32 | 0.5 px | 0.75 px | 0.17 px | 1.5 | 1.98 px, 9.0 |

From one start alone it is 0.10 px and 1.2, and 0.16 px and 1.4.

## Wrong verdicts

`Tolerance::check` with `k = 2` and no allowance, a Tukey radius of 5 σ, in percent of 6000 fits. The
part lies on its limit, or 6 observed standard deviations outside it, or in the middle of a tolerance
of ± 6 of them:

| Dimension | Outliers | Pass, on the limit | Pass, 6 outside | Fail, in the middle |
|---|---:|---:|---:|---:|
| Diameter, 180°, 10 points | 0 | 4.6 | 0 | 0 |
| | 2 | 6.2 | 0.3 | 0.7 |
| the same with a RANSAC start | 2 | 6.0 | 0.2 | 0.6 |
| Diameter, 180°, 32 points | 0 | 2.7 | 0 | 0 |
| | 6 | 2.9 | 0 | 0 |
| Major axis of an ellipse, 240°, 32 points | 0 | 2.7 | 0 | 0 |
| | 6 | 3.4 | 0.1 | 0.2 |

Without outliers and without a loss, few points alone raise the first column, as Student's
distribution says:

| Points | Line: 3 | 4 | 6 | 12 | 32 | Circle: 4 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pass, on the limit | 14.2 | 9.1 | 6.0 | 4.0 | 2.9 | 14.2 | 4.5 |
| Student's t above 2, `n − p` degrees | 14.8 | 9.2 | 5.8 | 3.7 | 2.7 | 14.8 | 4.3 |

## Wrong and sure of it

A rectangle of 120.4 × 80.8 px, 24 calipers, a Tukey radius of 0.3 px, noise of 2 grey levels:

| Scene | Status | `n_used` | `max_dev` | Width off by | `sigma` |
|---|---|---:|---:|---:|---:|
| A cover 0.6 px outside half of one side | `Converged` | 21 of 24 | 0.013 px | +0.61 px | 0.005 px |
| A parallel edge 6 px outside a side, 1.5 times as strong | `Converged` | 24 of 24 | 0.036 px | +5.95 px | 0.008 px |

## A tilted plane

Points with equal noise in pixels, mapped onto a plane 400 mm away and fitted there as a square of 80 mm.
The ratio for its length along the tilt is 0.99, 0.96, 0.86 and 0.79 at 0, 20, 45 and 60°. The far side
scatters more than the near one, and the fit gives both the same weight.

`fit_circle_on_plane` and `fit_line_on_plane` on a circle of 30 mm radius and a line of 89 mm, off the middle of
an image with lens distortion, 1500 px focal length and 400 mm away: 40 points with 0.1 px of noise, 4 of them
6 to 10 px off, and a Tukey radius of 6 σ. Ratio over 3000 fits, and the largest bias:

| Tilt | Circle: along the tilt | Across | Radius | Line: offset | Angle | Spread, µm | Worst \|bias\|, µm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0° | 1.04 | 1.02 | 1.03 | 1.00 | 0.99 | 4.5–6.4 | 0.05 |
| 25° | 1.01 | 1.04 | 1.03 | 1.00 | 0.99 | 4.7–6.7 | 0.06 |
| 45° | 0.95 | 1.10 | 1.02 | 1.00 | 0.99 | 5.3–8.1 | 0.06 |
| 60° | 0.89 | 1.20 | 1.02 | 1.00 | 0.99 | 6.7–11.0 | 0.08 |

The bias is the noise of the mean. A pixel is 0.27 mm. `tests/accuracy/on_plane.rs` holds the rows up to 45°.

**The direction of the effect depends on the points.** Too small along the tilt and too large across it holds for a
full circle. An arc of 90° can reverse it: one that starts across the tilt has 1.10 along it and 0.95 across at 60°.

## Overlapping calipers

Calipers 6 and 10 px wide across a straight edge, in images with independent noise per pixel. Neighbours
share pixels when they overlap, and through the interpolation also when they only touch.

| Distance between calipers, over their width | Ratio | `sigma` is too small by |
|---:|---:|---:|
| 4, 1.33 | 0.94–1.05 | |
| 1 (side by side) | 0.90–0.96 | 1.1 |
| 0.5 | 0.62–0.65 | 1.6 |
| 0.25 | 0.39–0.47 | 2.1 to 2.6 |

More calipers on the same stretch of edge do not measure it better. They only make `sigma` smaller.

## Ellipse, rectangle and slot objects

A `MetrologyModel` on images of 160 × 80 px and 90 × 48 px shapes, 0 to 45° to the grid, with noise of
2 and 8 grey levels on a contrast of 180, blurred by σ 1 px, with 16 calipers of 4 px. *Covered* hides
half of one side of the rectangle or slot, or a fifth of the ellipse. Worst value over the sweep, for
the centre, both lengths and the angle taken at the end of the shape:

| Object | Unit | Worst \|bias\| | Worst σ | Envelope (bias / σ) | Ratio | Ratio, covered |
|---|---|---:|---:|---|---:|---:|
| Ellipse | px | 0.026 | 0.050 | 0.04 / 0.075 | 0.94–1.05 | 0.91–1.08 |
| Rectangle | px | 0.020 | 0.032 | 0.03 / 0.048 | 0.97–1.08 | 1.00–1.08 |
| Slot | px | 0.012 | 0.049 | 0.018 / 0.073 | 1.00–1.09 | 0.97–1.06 |

**The robust radius matters more than the noise here.** The calipers at the border of the cover read an
edge that is 0.4 to 0.6 px off. The table uses a Tukey radius of 0.3 px. With 1 px these points stay in
the fit: the covered ellipse is up to 0.17 px off, five times its spread, and its `sigma` is 2.1 to 3.4
times the spread. A `sigma` that is larger than the noise of the edge explains is a sign of this.

## Dimensions

First-order propagation against 3000 repeated fits of the features, with noise of 0.1 px. No bias is
above a tenth of the spread.

| Dimension | Cases | Ratio |
|---|---|---:|
| Point to point, circle to circle | full circles, arcs of 70° | 0.97–1.00 |
| Thinnest wall, concentricity zone | 10 px off centre | 0.98 |
| Diameter | full circle, arc of 60° | 0.98–1.00 |
| Point or circle to line | across the edge, four lengths past its end, tilted, cutting the circle | 0.97–0.99 |
| Angle, corner | lines at 90°, 30° and 4° | 0.99 |
| Gap: middle, smallest, largest | parallel, 3° and 8° apart, short edge at one end, opposite directions, each reference | 0.97–1.05 |
| Parallelism, perpendicularity | the same edges; 1° off square | 0.99 |

### Near zero

Two circle centres that are 0 to 4 standard deviations apart:

| True distance, in `sigma` | Mean error, in `sigma` | Ratio |
|---:|---:|---:|
| 0 | +1.28 | 1.50 |
| 1 | +0.57 | 1.25 |
| 2 | +0.29 | 1.06 |
| 3 | +0.19 | 1.01 |
| 4 | +0.14 | 0.99 |

The value reads too large, and `sigma` is too large as well, so a check against a limit errs on the
safe side.

## Cost

A plain line fit takes 20 ns longer than one without a covariance would (67 instead of 46 ns at 10
points, 99 instead of 84 at 32), beside about 2 µs for each caliper. Its matrix is computed when it is
read.

A Tukey loss costs more through up to 32 points, for the second start. In instructions, beside the 49 000 of one
caliper of 20 × 10 px:

| Points on the shape, a Tukey loss | 10 (ellipse: 12) | 32 | 200 |
|---|---:|---:|---:|
| `fit_line` | 19 000 | 131 000 | 34 000 |
| `fit_circle` | 64 000 | 306 000 | 33 000 |
| `fit_ellipse` | 372 000 | 652 000 | |

## Reproduce

```bash
cargo test --release -p vision-metrology --all-features --test accuracy -- uncertainty relate objects verdicts --nocapture
cargo bench -p vision-metrology --all-features --bench dimensions
```
