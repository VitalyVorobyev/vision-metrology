# Shape matching and contours on circuit boards

What the default operators find on photographs of real boards, where they miss, and what it costs.
The headline numbers are in the [performance guide](../performance.md).

## PCB examples

The [Pico board](../assets/sources/pico2_pcb.png) has 20 castellated pads on each
long side and three on the right. One top pad supplies the model and counts
toward the total. A detection must be within 5 px of a labelled hole centre.
Each pad and each detection count at most once. The positions are approximate visual labels.

| Proposal minimum | Final cutoff | Grid only | Interpolated | Least squares |
|---|---|---:|---:|---:|
| 0.70 | 0.70 | 42/43 | 40/43 | 39/43 |
| 0.65 | 0.70 | 42/43 | 40/43 | 40/43 |
| 0.65 | 0.65 | 43/43 | 43/43 | 43/43 |

The middle row uses a separate proposal threshold. The lower search
minimum admits more candidates throughout the pyramid. Only one additional
least-squares fit clears 0.70. All searches reached the candidate cap.

There were no extra detections. At 0.65 with least squares, the largest
orientation difference from the nominal board axes was 3.10°. The same
settings found no pads in the bearing or trace photos. Masking three pads
left 40 detections on the 40 visible pads. Rotating the board by 90° and
darkening it by 15 intensity levels gave 43 hits and no extras. The threshold was
selected on this board. Other boards, lighting and distractors need independent checks.

Excluding the teaching pad leaves 42 targets on the same board. With least
squares, a shared cutoff of 0.65 found 42/42 and 0.70 found 38/42. Proposing
at 0.65 and accepting at 0.70 found 39/42. The four
misses at 0.70 were on the bottom row and the right edge. All three settings
produced zero extras on the board and the two negative photos. Every scene
hit the candidate cap.

On this 960×720 board, a shared 0.70 threshold takes 41.1 ms per search,
compared with 46.5 ms for the split thresholds and 46.6 ms for a shared 0.65 threshold.
The extra recall at a final cutoff of 0.70 costs about 5 ms on this scene.

On the [trace photo](../assets/sources/pcb_traces.png), count the labelled locations
within 2.5 px of a detected boundary at each stage. The solder rim is an
approximate circle on a reflective joint. Its outline is partly obscured.

| Probe | Edgels | Graph points | Fitted lines and arcs |
|---|---:|---:|---:|
| Two sides of a straight run | 180/180 | 180/180 | 180/180 |
| Diagonal after a bend | 60/60 | 60/60 | 60/60 |
| Two via bores | 72/72 | 72/72 | 72/72 |
| Solder rim | 48/72 | 46/72 | 49/72 |

A fit can cross a gap between observations, which can increase coverage.
These local checks cannot establish connectivity or subpixel accuracy.
The upper boundary continues around the bend and the lower boundary stays
separate along the straight run. Both bore contours close without branches.
A junction marks connected image edges. Reflections also produce junctions.

### Contour continuity

At each reference position, a graph point within 2.5 px counts once.
The best single edge column limits the count to one edge of the graph, and the best chain
column to one chain of `ContourGraph::chains` at its defaults, with its joins sampled.
The last column counts consecutive unsupported positions after fitting,
including runs that cross the circle's starting point. Each circle uses
72 positions at 5° spacing. The [Arduino mounting holes](../assets/sources/arduino_uno.png)
are approximate 19 px radius circles read from the photograph.

| Rim | Graph coverage | Best single edge | Best chain | Fitted coverage | Longest missed run |
|---|---:|---:|---:|---:|---:|
| Reflective solder joint | 46/72 | 14/72 | 14/72 | 49/72 | 8 |
| North mounting hole | 72/72 | 37/72 | 72/72 | 72/72 | 0 |
| East mounting hole | 72/72 | 30/72 | 66/72 | 72/72 | 0 |
| Southeast mounting hole | 72/72 | 72/72 | 72/72 | 72/72 | 0 |
| Southwest mounting hole | 72/72 | 31/72 | 65/72 | 65/72 | 7 |

Every hole has complete graph coverage. Only the southeast hole has a single edge near every
sample. The chains reach round the others in 5, 3 and 4 edges, and no chain enters the labelled
gap beside the straight run. Drawn over the photo, their joins stay on the walls of the holes, and none goes to the background.
No chain of the four closes. The bore wall is two boundaries a few pixels apart that meet, and the north
chain starts on the outer one and ends on the inner one, as one of its edges does already. With `max_gap` 12 the southwest
chain closes, at 68/72. The solder joint stays in pieces: its reflections have no single outline.

### Chains on rendered scenes

The settings were chosen on rendered scenes with known boundaries (`tests/contour/scenes.rs`), and
the rules below ran once more on 100 other scenes for each of ten kinds, five gap widths and two noise levels
(σ 2 and 8 grey levels). The photo above was looked at once, after that. A join is wrong when the
two ends do not lie on the same boundary. The share is how much of a boundary its best piece covers,
of what the graph has of it.

| Rule | Largest gap | Right joins | Wrong joins | Best piece, σ 2 / 8 |
|---|---:|---:|---:|---:|
| Single edges | | | | 74.1 / 72.7% |
| Each the best continuation of the other | 0 | 3085 | 80 (2.5%) | 77.9 / 76.5% |
| The same, the default | 6 px | 11,225 | 154 (1.4%) | 90.1 / 89.4% |
| The same | 12 px | 15,092 | 236 (1.5%) | 95.9 / 95.2% |
| Shortest path between the ends of edges over 12 px | 6 px | 10,566 | 118 (1.1%) | 90.0 / 89.1% |
| The same | 12 px | 14,517 | 187 (1.3%) | 95.8 / 95.0% |
| Best continuation, either side bright | 12 px | 15,020 | 364 (2.4%) | 95.8 / 95.2% |
| Best continuation, strengths within a factor of 3 | 12 px | 14,888 | 234 (1.5%) | 95.7 / 95.1% |

The path rule makes a few wrong joins less and leaves more pieces: on the photo it follows 71, 66,
72 and 61 positions. `chains` uses the best continuation. The strength of the edges does not help,
because the background along one rim changes.

By scene, with the default and σ 2. The gaps are 1, 2, 4, 7 and 10 px wide, and the default bridges the first three:

| Scene | Right | Wrong | Best edge | Best chain |
|---|---:|---:|---:|---:|
| Rim with gaps | 538 | 0 | 78.3% | 91.7% |
| Rim against blocks of random grey | 683 | 33 | 66.9% | 87.8% |
| Ring against the same, with gaps | 1328 | 32 | 62.4% | 79.4% |
| T | 212 | 0 | 81.2% | 94.3% |
| Two edges that cross | 626 | 2 | 61.0% | 90.2% |
| Y, three edges at 120° | 0 | 0 | 99.6% | 99.6% |
| Two walls of a bar 4–20 px apart, with gaps | 570 | 0 | 55.1% | 81.7% |
| Two steps 4–20 px apart, with gaps | 564 | 0 | 55.7% | 82.2% |
| Rectangles in a row, 4–13 px apart | 0 | 0 | 99.6% | 99.6% |
| Rim that crosses an edge, with gaps | 615 | 0 | 85.1% | 97.9% |

Nearly all wrong joins are where texture touches a rim and leaves it at a small angle: there about
1 join in 20 to 40 is wrong. `cargo test --release -p vision-metrology --all-features --test
contour_chains -- --ignored --nocapture` prints the scenes.

### Pose limits

A synthetic L-shaped bracket is searched at a minimum score of 0.6.
One grid spans ±3° and scales 0.97–1.03. The other spans 177–183° at unit
scale. Each has seven poses near, on and beyond the limits, each with and
without a nine-column occluder. Of the 28 actual poses, 16 are inside and
12 outside. The table counts a hit within 5 px of the transformed model
origin. No run truncated or returned extra instances.

| Policy | Hits | Estimates outside grid | Hits with actual pose outside | Worst position (px) | Worst angle (°) | Worst relative scale (%) |
|---|---:|---:|---:|---:|---:|---:|
| Grid only | 28 | 8 | 12 | 0.647 | 1.000 | 3.163 |
| Interpolation | 28 | 20 | 12 | 0.046 | 0.014 | 0.050 |
| Least squares | 28 | 20 | 12 | 0.026 | 0.0064 | 0.046 |
| Reject fits outside | 8 | 0 | 0 | 0.025 | 0.0008 | 0.035 |
| Fall back to an earlier result | 20 | 0 | 4 | 0.647 | 1.000 | 2.100 |

Errors cover accepted hits only. Even grid-only search allows local steps
beyond the interval during pyramid descent. Strict rejection loses eight
valid poses. Choosing the highest-scoring in-range result from separate
grid and interpolation searches recovers them but also admits four
out-of-range parts. Each result carries its own score and support. This
comparison uses a single object and does not establish a safe inspection
tolerance. Check the fitted pose and measurement uncertainty separately.

### PCB stage timings

Apple M4 Pro, single thread, idle machine, Rust 1.100 release build
(`cargo bench -p vision-metrology --all-features --bench real_pcb`). These estimates exclude
image decoding, Python conversion and overlay rendering.

| Operation | Estimate | Confidence interval |
|---|---:|---:|
| Teach one 25 × 31 pad | 15.7 µs | 15.6–15.7 µs |
| Search 960 × 720, score 0.70 | 41.1 ms | 41.0–41.2 ms |
| Search 960 × 720, score 0.65 | 46.6 ms | 46.5–46.7 ms |
| Detect edges on 960 × 699 traces | 4.67 ms | 4.66–4.68 ms |
| Build graph from edgels | 7.58 ms | 7.56–7.61 ms |
| Fit primitives on graph edges | 10.8 ms | 10.8–10.8 ms |
| Detect, build and fit together | 23.4 ms | 23.4–23.5 ms |

A full detect, build and fit makes 33,899 allocation requests, nearly all in the fits.
The total includes output containers and counts every reallocation.

### Reusing search and stripe buffers

Reuse one matcher for a stream of similar scenes. On the board above, a
cold search made 46 allocation requests (26.3 MB). The next search needed
one request for the result. The number of bytes depends on the platform.

| Warm operation | Allocation requests | Bytes requested |
|---|---:|---:|
| Find all 43 pads | 1 | 2,064 |
| Return at most three matches | 1 | 144 |
| Return one match | 1 | 48 |
| Gather 512 columns from a 512 × 1280 u8 stripe image | 2 | 20,480 |
| Use an existing transpose of that stripe image | 2 | 20,480 |

The stripe extractor returns two vectors, samples and points. It retains
a separate column buffer for each pixel type used. The transpose cost is
excluded. These checks use default smoothing and a continuous six-pixel stripe.

Larger candidate sets can require more scratch. Switching the same matcher
from a two-level model to one level required six requests (11.1 MB), and
returning to two levels took two requests (0.69 MB). Repeating each model
without a depth change needed only the output allocation.

## Search score and pose limits

A match must reach the cutoff twice: as a grid score at full resolution, and again
after refinement. The four holes missed at 0.70 have different causes. These are best detections per labelled location with
the 0.65 search, rounded to three decimals.

| Hole near (x,y) | Grid | Interpolation | Least squares |
|---|---:|---:|---:|
| (183,474) | .709 | .676 | .677 |
| (249,473) | .689 | .696 | .720 |
| (736,466) | .740 | .690 | .668 |
| (797,350) | .716 | .727 | .696 |

At 0.70 the second hole is absent even without refinement. The other three
fall below the final threshold. Turning off greedy pruning and raising the cap
from 128 to 4096 removes truncation but recovers none. Refinement optimizes
edge alignment, so a lower orientation score alone does not establish a worse
pose. The second hole's fitted scale reaches 1.0722 despite a (1,1) search grid.
Check pose limits before using the transform as a metric fixture.

A controlled example separates pose accuracy from constraint enforcement.
A synthetic bracket is rotated
by −4°, −2°, 0°, 2° and 4° with a grid fixed at 0° and unit scale. Grid-only
matches score above 0.9 even at ±4°. Least squares recovers all five angles
within 0.1° and maps the bracket centre within 0.1 px per axis. The result
can be accurate and outside the requested interval at the same time. A hard
clamp would change the pose, score and support that callers rely on.

The [fixed-cutoff comparison](#pcb-examples) recovers the
second hole by searching at 0.65 and accepting at 0.70. This also lowers
the coarse thresholds, so it cannot isolate the effect of one pyramid level.
The release sweep checks that the two-threshold search agrees with filtering
the lower-threshold output for every refinement mode. Suppression visits
scores in descending order. The candidate cap still applies
before refinement. Keep defaults unchanged pending independent validation.

The [pose sweep](#pose-limits) measures position, angle and
relative scale error alongside misses and out-of-range poses. Even grid-only
search can leave a nondegenerate interval during local descent. Keep the
best-fit pose available for measurement. Falling back to an earlier result
can make an out-of-tolerance part appear acceptable.

The pad evaluator maximizes the number of unique pairs within 5 px by
reassigning contested detections. It tries nearer candidates first, with
detector order breaking ties. It does not minimize total position error.
Duplicate detections count as extras. The labelled positions are approximate and the teaching
pad counts in the gallery. The offline inspection report excludes it. Rotation, brightness and masking checks exercise the
same underlying observations. The solder rim probes measure proximity only.
A line joining two disconnected edges can pass that check.

The straight run has no branch between x = 355 and 445. Its upper side
continues to (505, 213). Both via bores must contain a closed isolated
chain through all four quadrant probes. The solder rim around (295, 347)
is ambiguous and has no junction labels. In the synthetic control, cutting
one sample from a loop adds two ends. Joining parallel chains creates two
junctions. Both corruptions preserve every 2.5 px proximity probe.
