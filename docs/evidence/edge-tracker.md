# Edge tracking

Accuracy of `EdgeTracker` on open and closed curves, and where it locks onto the wrong edge.
The headline numbers are in the [performance guide](../performance.md).

## The edge tracker

`EdgeTracker` follows one wall of the bead fixture's ribbon (`tests/accuracy/edge_track.rs`):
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
`edge_tracker` bench, Apple M4 Pro, measured 2026-12-03):

| Operation | Time |
|---|---|
| `track`, 100 stations, coupled | 1.20 ms |
| `track`, 300 stations, coupled | 3.44 ms |
| `track`, 300 stations, independent | 3.31 ms |
| `track`, 300 stations, coupled, derivative of Gaussian on a bilinear profile | 0.29 ms |
| `track`, 300 stations, coupled, 30% of the edge in gaps, with a mask | 3.46 ms |
| `explain_edge`, 300 stations, coupled | 3.52 ms |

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
- **The open rows above are unchanged** by the periodic variants: the open results are
  identical to the bit.

Speed, closed against open at 300 stations on the same frame size (a disc of radius
172 px, as long round as the S-bend; measured together on 2026-12-03, on a machine running
about 8% slower than for the table above):

| Operation | Open | Closed |
|---|---:|---:|
| `track`, 300 stations, coupled | 3.72 ms | 4.04 ms |
| `track`, 300 stations, independent | 3.62 ms | 3.74 ms |
| `track`, 300 stations, coupled, derivative of Gaussian on a bilinear profile | 0.32 ms | 0.53 ms |

The closed coupled path costs about 0.3 ms more than the open one: the bounds, a second
conditioned solve and the margins' refinement. A warmed-up tracker still allocates only
its result.

Frames with no edge to follow are where a closed path costs most, because pricing every
station's rival exactly takes a solve for many states. The tracker refines its margins at
most 8 times and reads the solver's bound for a rival it has not priced: a lower bound on
the margin. 300 stations round a circle of radius 172 px, coupled, on a clean disc, on a
texture of 6 px blocks and on 25 DN of noise (measured 2026-12-03):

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
