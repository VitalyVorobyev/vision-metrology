# Edge tracking

Accuracy of `EdgeTracker` on open and closed curves, and where it locks onto the wrong edge.
The headline numbers are in the [performance guide](../performance.md).

## The edge tracker

`EdgeTracker` follows one wall of the synthetic ribbon (`tests/accuracy/edge_track.rs`):
40 px wide, 60 DN of contrast, 2 DN of seeded noise over five trials, along a line, an arc
and a sine, with the default config for the wall's polarity (the edge expected on the
prior, width 7 px) and stations every 4 px. Each case
runs both selections on the same images; a cell is the worst of the three curves.

- **Position** is the RMS distance of the refined curve from the true wall, and **angle**
  the RMS error of its normal over a 10 px window, at the stations where the wall exists.
- **Wrong locks** is the share of observations further than 1.5 px from the wall or where
  there is no wall; **coverage** the share of stations with a wall that observed it within
  1.5 px. Stations within 6 px of a gap's or an occluder's boundary are not counted.

| Case | Independent: position px / angle ° / wrong locks / coverage | Coupled: position px / angle ° / wrong locks / coverage |
|---|---|---|
| clean, blur σ 1 px, prior 2 px off and bent | 0.037 / 0.36 / 0 / 100% | 0.037 / 0.36 / 0 / 100% |
| dark ribbon (rising wall) | 0.040 / 0.40 / 0 / 100% | 0.040 / 0.40 / 0 / 100% |
| blur σ 0.6 px | 0.022 / 0.35 / 0 / 100% | 0.022 / 0.35 / 0 / 100% |
| blur σ 2 px | 0.155 / 0.68 / 0 / 100% | 0.155 / 0.68 / 0 / 100% |
| blur σ 3 px | 0.364 / 1.69 / 1.2% / 98.8% | 0.361 / 1.66 / 0.7% / 99.3% |
| 40 px gap | 0.037 / 0.35 / 0 / 100% | 0.037 / 0.35 / 0 / 100% |
| masked occluder, radius 14 px | 0.039 / 0.31 / 0 / 100% | 0.039 / 0.31 / 0 / 100% |
| 40 px gap beside a parallel stripe, 40 DN | 0.195 / 4.57 / 12.5% / 100% | 0.037 / 0.35 / 0 / 100% |
| parallel stripe, 90 DN, stronger than the wall | 4.62 / 14.4 / 29.1% / 70.9% | 0.042 / 0.37 / 0 / 100% |
| prior 6 px off | 0.038 / 0.35 / 0 / 100% | 0.038 / 0.35 / 0 / 100% |
| prior rotated by 3° | 0.038 / 0.37 / 0 / 100% | 0.038 / 0.37 / 0 / 100% |

The suite pins every cell at 1.5 times its value.

- **The selections differ only where something competes.** Without a second edge in the
  window the coupled path chooses what each station would choose alone.
- **In a gap beside a parallel stripe** the independent selection takes the stripe's edge
  at every station of the gap. The coupled path calls them absent.
- **A stripe stronger than the wall** wins at every station where the prior is nearer to
  it when stations choose alone. The path stays on the wall.
- **The expectation is what holds both of those rows.** Without it
  (`expected: None`) a parallel edge can take the whole curve with full support and no
  rejection. `tests/edge_tracker_rivals.rs` pins the boundary on a 120 DN step (53 DN
  per px) with a parallel step 8 px away, 71 stations, the prior on the wall:

  | Gap in the wall | Parallel step | Wrong locks, `expected: None` | Wrong locks, default |
  |---|---|---:|---:|
  | none | 40 / 83 / 115 DN | 0 / 0 / 0 | 0 / 0 / 0 |
  | 40 px | 40 / 83 / 115 DN | 7 / 71 / 71 | 0 / 0 / 0 |
  | 80 px | 40 / 83 / 115 DN | 17 / 71 / 71 | 0 / 0 / 0 |
  | 160 px | 83 / 115 DN | 71 / 71 | 0 / 33 |

  71 is every station. With the default, the gap's stations are absent, and the support
  falls with them. The last cell is the default's limit: the rival is followed through
  the gap and the wall outside it ([limitations](../edge-tracker.md#limitations)).
- **The expectation costs reach.** The same step alone is observed at every station with
  the prior 8 px off and at none with it 9.7 px off; without the expectation it is
  observed at 9.7 px.
- **At a blur σ of 3 px** the wall's derivative is about 8 DN per px against a threshold of 5,
  and under 1% of the observations are noise. The caliper's derivative of Gaussian on a
  bilinear profile (`Derivative::DerivativeOfGaussian`) measures 0.24 px there and
  0.097 px at σ 2 px, and 0.031 px at σ 0.6 px, where the continuous default measures
  0.022 px.

Speed, on a 1280×1024 frame along an S-bend 1080 px long, search half-width 10 px (the
`edge_tracker` bench, Apple M4 Pro):

| Operation | Time |
|---|---|
| `track`, 100 stations, coupled | 1.29 ms |
| `track`, 300 stations, coupled | 3.67 ms |
| `track`, 300 stations, independent | 3.51 ms |
| `track`, 300 stations, coupled, derivative of Gaussian on a bilinear profile | 0.31 ms |
| `track`, 300 stations, coupled, 30% of the edge in gaps, with a mask | 3.65 ms |
| `explain_edge`, 300 stations, coupled | 3.71 ms |

The continuous profile dominates the default's time; the path costs about 0.13 ms at 300
stations. A warmed-up tracker allocates only its result (`tests/edge_tracker_alloc.rs`).

### Closed priors

A closed prior is tracked round a disc of radius 70 px and a kidney (an outer arc of
radius 88 px, a concave inner arc of radius 36 px and round ends of radius 26 px)
(`tests/accuracy/edge_track_closed.rs`): 60 DN of contrast, 2 DN of seeded noise over
five trials, the prior 2 px off and bent, stations every 4 px. A cell is the worse of the
two shapes; position, angle, wrong locks and coverage are as above.

| Case | Independent: position px / angle ° / wrong locks / coverage | Coupled: position px / angle ° / wrong locks / coverage |
|---|---|---|
| clean, blur σ 1 px | 0.040 / 0.15 / 0 / 100% | 0.040 / 0.15 / 0 / 100% |
| blur σ 2 px | 0.158 / 0.63 / 0 / 100% | 0.158 / 0.63 / 0 / 100% |
| 40 px gap | 0.040 / 0.21 / 0 / 100% | 0.040 / 0.19 / 0 / 100% |
| masked occluder, radius 14 px | 0.040 / 0.15 / 0 / 99.4% | 0.040 / 0.15 / 0 / 99.4% |

| Seam and start vertex | Measured | Pinned |
|---|---:|---:|
| step of the refined offset at the first station, against the median step | 1.01 × | 1.5 × |
| bend of the refined curve at the first station, against the median bend | 1.07 × | 1.5 × |
| worst distance between the curves from 16 start vertices, px | 0.049 | 0.075 |

- **The seam rows** are medians over 80 seams per shape: the prior starts at 16 vertices
  in each of five trials, so the first station falls all round the outline.
- **The start vertex moves the stations, not the edge.** The 0.049 px is the two curves'
  noise, each measured at its own stations. With stations that coincide the curves agree
  to 2·10⁻⁵ px, and across a 40 px gap on the seam to 0.01 px
  (`tests/edge_tracker_closed.rs`).

Speed, closed against open at 300 stations on the same frame size (a disc of radius
172 px, as long round as the S-bend):

| Operation | Open | Closed |
|---|---:|---:|
| `track`, 300 stations, coupled | 3.67 ms | 3.99 ms |
| `track`, 300 stations, independent | 3.51 ms | 3.64 ms |
| `track`, 300 stations, coupled, derivative of Gaussian on a bilinear profile | 0.31 ms | 0.52 ms |

The closed coupled path costs about 0.3 ms more than the open one: the bounds, a second
conditioned solve and the margins' refinement. A warmed-up tracker still allocates only
its result.

Frames with no edge to follow are where a closed path costs most, because pricing every
station's rival exactly takes a solve for many states. The tracker refines its margins at
most 8 times and reads the solver's bound for a rival it has not priced: a lower bound on
the margin. 300 stations round a circle of radius 172 px, coupled, on a clean disc, on a
texture of 6 px blocks and on 25 DN of noise:

| Scene, search half-width | Open | Closed, refined to the end | Closed, at most 8 refinements |
|---|---:|---:|---:|
| disc, 10 px | 3.88 ms | 3.92 ms | 4.00 ms |
| disc, 40 px | 10.1 ms | 10.4 ms | 10.5 ms |
| blocky texture, 10 px | 6.32 ms | 11.1 ms | 7.40 ms |
| blocky texture, 40 px | 19.3 ms | 48.0 ms | 21.7 ms |
| noise, 10 px | 8.81 ms | 10.7 ms | 9.87 ms |
| noise, 40 px | 27.3 ms | 31.6 ms | 29.9 ms |

- **The cap is not reached on an edge**: the disc takes one refinement, and its margins
  are exact.
- **Where it is reached, only the large margins move.** The blocky texture needs 41
  refinements at 10 px and 106 at 40 px. With 8, the sum of its stations' margins falls
  from 123 to 71, and the lower quartile, the run's `margin`, is unchanged at 0.399; on
  the noise it is unchanged at 0.248.
- **The path was one solve on all six**, and is exact whatever it takes
  ([the ring's worst case](speed.md#speed)).

## An outline against its nominal contour

`contour_deviation` on the edges that `EdgeTracker` finds (`tests/accuracy/contour_deviation.rs`). The part is a drawn plate
of 320 × 200 px, turned by 12.3°, with three corners of radius 24 px and a sharp one, 130 grey levels of contrast, a blur of
σ 0.7 px and a Gaussian noise of σ 2 grey levels. Every pixel is the share of its area that the part covers. Stations are 2 px apart,
`max_unseen` is 5 px and the limits are ±2 px at `k = 2`. Each row is the range over 20 seeds of the noise.

| Part | Largest deviation drawn, px | As placed, px | After a best fit, px | Moved by the best fit, px | Verdict, as placed |
|---|---:|---|---|---|---|
| good | 0 | 0.53 to 0.63 | 0.53 to 0.62 | 0.003 to 0.017 | pass |
| bump, 3 px high and 30 wide | −3.00 | −2.96 to −2.89 | 2.82 to 2.89 | 0.071 to 0.081 | fail |
| dent of the same size | 3.00 | 2.91 to 2.98 | 2.83 to 2.91 | 0.084 to 0.098 | fail |
| sharp corner made with a radius of 10 px | 2.93 | 2.95 to 3.00 | 2.92 to 2.97 | 0.042 to 0.052 | fail |
| shifted by 2.00 px | 2.00 | 2.02 to 2.07 | 0.26 to 0.35 | 2.000 to 2.010 | uncertain |
| turned by 0.6° about its centre | −1.67 | −1.68 to −1.60 | 0.31 to 0.38 | 1.964 to 1.977 | pass |
| square tab, 14 px high and 20 wide | not seen | 0.53 to 0.63 | 0.53 to 0.62 | 0.003 to 0.016 | uncertain |
| the dent, hidden by a disc of radius 40 px | not seen | 0.53 to 0.63 | 0.53 to 0.62 | 0.004 to 0.019 | uncertain |

- **A good part is off at its sharp corner only**, by up to 0.67 px over 12 places and angles and stations 1, 2 and 4 px apart. Elsewhere
  it is off by at most 0.14 px.
- **The ends of the bump and the dent**, where they cross 1 px, are within 4 px of the drawn ones.
- **A perfect disc** reads inside its contour by 0.041 px at a radius of 24 px, 0.098 at 10, 0.190 at 5 and 0.278 at 3, on average over
  8 places with stations 1 px apart. The rounded corners are the cause of the 0.14 px.
- **A nominal contour from an image of the good part**, and a second image of it with other noise. The largest deviation is 0.436 px from
  the boundary of the mask (rms 0.180), 0.564 from the curve tracked along it once (0.212), 0.163 from the curve tracked
  twice (0.056), and 0.179 from the edge points of the first pass (0.027).
- **The largest of many points.** On 2000 perfect contours with independent noise, the largest `|d|` is on average 2.74 standard
  deviations of a point for 100 stations and 3.44 for 1000. One contour in 100 is above 3.87 and 4.32.

### How narrow a defect can hide

The same plate with its noise of σ 2 grey levels, limits of ±1 px at `k = 2` with a `point_sigma` of 0.05 px, and `max_unseen` at 2.5 spacings. The width is that where
the defect crosses the limit, and no shape here is narrower below it. The [guide](../contour-deviation.md#how-narrow-a-defect-can-hide) gives the rule and its conditions. For each strip and each whole width of 3 to 16 px there are 360 defects: rectangles, triangles
and cosines, 2, 3, 5, 10, 25 and 40 px high and as deep, each at 10 positions between the pixels and the stations.

Of the 360, how many pass:

| Spacing, `half_width`, `threshold` | 3 px | 4 px | 5 px | 6 px | 7 px | 8 to 16 px | `w` of the rule |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 px, 1 px, default | 227 | 188 | 100 | 0 | 0 | 0 | 9.4 px |
| 2 px, 1 px, default | 250 | 229 | 189 | 139 | 31 | 0 | 11.9 px |
| 0.5 px, 0, a quarter of the edge's `strength` | 33 | 0 | 0 | 0 | 0 | 0 | 3.7 px |

The rule is wider than the defects that passed, because it allows for an edge of a higher contrast and for a defect that lies worst between the
stations.

- **With noise.** Burrs and dents of the width `w` and 5 to 25 px height, limits of ±2 px, spacing 0.5 px, `half_width` 0 and a `threshold` of a quarter of the
  `strength`, at a contrast of 40, 80, 130 and 200 grey levels. Of 1500 each, 28 to 37 passed with the threshold equal to the noise, 0 to 4 at 1.5 times the noise and
  none at 2 and 3 times. The good part passed 60 of 60 times in all of them.
- **A wide head on a narrow stem.** A burr or a dent as wide as the rule says, on a stem of 0.4 of that width up to the limit, passed limits of ±1, ±2 and ±3 px in 30, 48
  and 48 of 48 positions, with the default strip 1 px apart. With a stem of the full width none did, for a head of 0.4, 1 and 1.6 times the width.
- **The blur from the strength.** `contrast / (2.507 · strength)` over `√(sigma² + blur²)` at `sigma` 1 px, for 4 angles, 8 places within a pixel and a `half_width` of 0, 1
  and 2 px: 0.83 to 0.96 at a blur of 0.5 px, 0.88 to 0.98 at 0.7, 0.91 to 0.98 at 1 and 0.95 to 0.99 at 1.5.
- **A missing tab** of 4 × 6 px reads 1.53 to 1.99 px, over 10 positions.
