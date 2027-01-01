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
| 0.70 | 0.70 | 41/43 | 41/43 | 38/43 |
| 0.65 | 0.70 | 41/43 | 41/43 | 39/43 |
| 0.65 | 0.65 | 43/43 | 41/43 | 42/43 |

The middle row uses a separate proposal threshold. The lower search
minimum admits more candidates throughout the pyramid. Only one additional
least-squares fit clears 0.70. All searches reached the candidate cap.

There were no extra detections. At 0.65 with least squares, the largest
orientation difference from the nominal board axes was 3.18°. The same
settings found no pads in the bearing or trace photos. Masking three pads
left 39 detections on the 40 visible pads. Rotating the board by 90° and
darkening it by 15 intensity levels gave 42 hits and no extras. The pad that is missed at 0.65 scores 0.646.
The threshold was selected on this board, with a version of the edge detector that left more gaps in edges
near 45°. With that version the same pad scored 0.677 and all 43 were found. Other boards, lighting and distractors need independent checks.

Excluding the teaching pad leaves 42 targets on the same board. With least
squares, a shared cutoff of 0.65 found 41/42 and 0.70 found 37/42. Proposing
at 0.65 and accepting at 0.70 found 38/42. The five
misses at 0.70 were on the bottom row and the right edge. All three settings
produced zero extras on the board and the two negative photos. Every scene
hit the candidate cap.

On this 960×720 board, a shared 0.70 threshold takes 32.5 ms per search,
compared with 37.5 ms for the split thresholds and 38.2 ms for a shared 0.65 threshold.
The extra recall at a final cutoff of 0.70 costs about 5 ms on this scene.

On the [trace photo](../assets/sources/pcb_traces.png), count the labelled locations
within 2.5 px of a detected boundary at each stage. The solder rim is an
approximate circle on a reflective joint. Its outline is partly obscured.

| Probe | Edgels | Graph points | Fitted lines and arcs |
|---|---:|---:|---:|
| Two sides of a straight run | 180/180 | 180/180 | 180/180 |
| Diagonal after a bend | 60/60 | 60/60 | 60/60 |
| Two via bores | 72/72 | 72/72 | 72/72 |
| Solder rim | 50/72 | 48/72 | 50/72 |

A fit can cross a gap between observations, which can increase coverage.
These local checks cannot establish connectivity or subpixel accuracy.
The upper boundary continues around the bend and the lower boundary stays
separate along the straight run. Both bore contours close without branches.
A junction marks connected image edges. Reflections also produce junctions.

### Outlines and widths of traces

![Traces of a circuit board outlined by fitted lines and arcs, with stations where their width is measured](../assets/showcase-contours.png)

**The task:** follow the outlines of the copper as lines and arcs, and give the width of a trace at 16 stations, in the part
[643, 10, 231, 154] (x, y, width, height) of the trace photo. The part was chosen without solder joints, whose reflections have no
single outline.

**The truth** is [traces.json](../../tools/inspection/traces.json): 40 outlines and 16 widths that an AI model, not a person, read by eye
from enlarged crops, before any result of the library was drawn on this part. A second reading differs by 0.72 px (rms) for an
outline, 1.44 px at worst, and by 0.37 px for a width. An outline is where copper turns into its dark border.

| | 0.5.0 | Now | The figure fails |
|---|---:|---:|---:|
| Outlines followed within 2 px, by a piece within 25° of their direction | 99.2%, 27 points missed | 99.2%, 26 points missed | under 99% |
| The same with the corners of the outlines rounded to one trace width, 7.4 px | | 20 points missed | |
| Right pieces / false pieces | 67 / 2 | 75 / 1 | over 2 false |
| Median length of a right piece | 34 px | 30 px | |
| Arcs of 20° or more among them | 24 | 30 | |
| Stations with both edges | 16 of 16 | 16 of 16 | under 16 |
| Width: mean error / rms error | −0.26 / 0.38 px | −0.21 / 0.36 px | from 0.35 / 0.5 px |

Both versions cut the same chains of the same edges here. On the edges of the graph, without chains, 0.5.0 misses 26 points and has 68 right and
3 false pieces, and now it is 21, 76 and 2. **On this photo the new choice of pieces is hardly better in what it follows.** What it is better at shows on drawn shapes:
[noise](#rounded-shapes-in-noise) and [corners](#rounded-corners).

- **The points that are lost** lie where a trace bends beside a via:
  - 9 at the inner side of the bend near (752, 128). One arc of radius 41 px stays within 0.56 px of what 0.5.0 cut into short pieces. Its direction is off by more than 25°.
  - 6 at the shoulder of the via near (661, 12), where 0.5.0 lost 5.
  - 11 in ones and twos. Some of these are at corners that are sharp in the reading and round in the copper.
  - 0.5.0 lost 4 at (704, 116), where 2 are lost now, and 3 each at (743, 130) and (803, 156), where none is.
- **The false piece** is a bright spot in one via.
- **Pieces can be farther off than `max_line_dev` and `max_arc_dev`,** because these allow for the noise of the points. In the whole photo 66 of 1739 pieces are beyond
  the 0.75 px of this recipe, the worst by 0.31 px. Three quarters of them have at most 20 points.
- **The error of a width is as large as the difference between two readings**, so the labels cannot say which part of it is the library's.
  Calipers of the library on the same stations agree with the fits to 0.15 px (rms). They are a cross-check, not the truth.
- **What the numbers do not show:** short straight runs beside a via are sometimes fitted as shallow arcs. The kind of a piece and its ends are
  not scored. Stretches in the figure that neither a line nor an arc describes are drawn in violet.
- **Without the library:** where the grey value crosses half its height, the same 16 widths differ from the labels by −0.16 px on average and 0.18 px
  rms, and the 40 outlines by 0.76 px rms. A second such check, by another reviewer, cut the widths square to the trace and gave −0.18, 0.32 and 0.73 px. The scripts are not kept.
- **Wrong results fail:** traces 2 px narrower, every other piece left out, and all pieces moved by 1 px up, down, left or right. An error common
  to all widths shows only from 0.1 px narrower or 0.6 px wider.

### Straight edges

![Seven straight edges of an Arduino board, covered by segments except for some gaps](../assets/showcase-lsd.png)

Seven straight edges of the [Arduino board](../assets/sources/arduino_uno.png) were read by eye from an enlarged copy, without looking at the
segments. `LsdDetector` runs at full resolution with segments of 10 px or more. A point of an edge is covered when a segment runs along it within 1.5 px.

| Edge | Points covered, of 101 |
|---|---:|
| Board: top / bottom / left | 89 / 92 / 99 |
| Bar beside "Digital": top / bottom | 84 / 77 |
| Bar beside "Power": top / bottom | 65 / 64 |

In all 81% are covered, and the segments lie 0.21 px off on average. The gaps are where the print or the light breaks the edge. The photo has 1124 segments, most of
them on traces and print, and nothing says which of those are right. Segments over 60 px alone fail the check, and so do all segments moved by 0.5 px.

### Pad holes as blobs

![Holes of the pads in boxes, with six other regions and two misses](../assets/showcase-blobs.png)

The task is that of the pads above, by blob analysis: dark regions of 90 to 180 px that something bright encloses, after a threshold
of 110 and an opening. The threshold and the area were chosen on this photo.

| Threshold | Found, of 43 | Extra | Centre error, mean / worst |
|---|---:|---:|---:|
| 110 | 41 | 6 | 1.7 / 3.5 px |
| 60 | 0 | 5 | |
| 180 | 29 | 7 | 0.9 / 1.9 px |

The extra regions are two holes of the USB connector, one letter and three berries of the logo. They have the area of a hole, so no threshold
removes them. The labels are approximate: 1.6 px of the centre error is common to all holes. So it says
little about the centroid, and only a move of 4 px or more shows in every direction. Blob analysis fits
[regions that stand apart](../regions.md). To pick one kind of part out of a crowded scene, use shape matching.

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
| Reflective solder joint | 48/72 | 14/72 | 14/72 | 50/72 | 8 |
| North mounting hole | 72/72 | 37/72 | 72/72 | 72/72 | 0 |
| East mounting hole | 72/72 | 39/72 | 66/72 | 72/72 | 0 |
| Southeast mounting hole | 72/72 | 72/72 | 72/72 | 72/72 | 0 |
| Southwest mounting hole | 72/72 | 46/72 | 48/72 | 65/72 | 7 |

Every hole has complete graph coverage. Only the southeast hole has a single edge near every
sample. The chains follow the north and the east hole in 5 and 2 edges, and no chain enters the labelled
gap beside the straight run. Drawn over the photo, their joins stay on the walls of the holes, and none goes to the background.
No chain of the four closes. The bore wall is two boundaries a few pixels apart that meet, and the north
chain starts on the outer one and ends on the inner one, as one of its edges does already. The southwest chain stops where the two walls meet, at 48/72. With `max_gap` 12
it goes on to 66/72, and does not close. The solder joint stays in pieces: its reflections have no single outline.

### Chains on rendered scenes

The settings were chosen on rendered scenes with known boundaries (`tests/contour/scenes.rs`),
seeds 0 to 19. The table is from seeds 1000 to 1099, for each of ten kinds, five gap widths and two noise levels
(σ 2 and 8 grey levels). The photo above was looked at once, after that. A join is wrong when the
two ends do not lie on the same boundary. The share is how much of a boundary its best piece covers,
of what the graph has of it.

| Largest gap | Right joins | Wrong joins | Not scored | Best piece, σ 2 / 8 |
|---|---:|---:|---:|---:|
| Single edges | | | | 73.8 / 73.6% |
| 0 | 4405 | 128 (2.8%) | 5556 | 79.4 / 79.2% |
| 6 px, the default | 11,187 | 181 (1.6%) | 7500 | 91.0 / 90.5% |
| 12 px | 14,931 | 266 (1.8%) | 7652 | 96.6 / 96.0% |

A join with neither end on a known boundary is not scored. Nearly all of these lie within the texture
of two of the scenes, where nothing says what is right: 7467 joins, beside 4752 that are scored. The wrong
joins are a share of the scored ones, so they say nothing about chains within texture.

By scene, with the default and σ 2. The gaps are 1, 2, 4, 7 and 10 px wide, and the default bridges the first three:

| Scene | Right | Wrong | Best edge | Best chain |
|---|---:|---:|---:|---:|
| Rim with gaps | 536 | 0 | 78.4% | 91.7% |
| Rim against blocks of random grey | 770 | 43 | 67.7% | 90.4% |
| Ring against the same, with gaps | 1502 | 33 | 62.0% | 81.3% |
| T | 258 | 0 | 81.5% | 97.2% |
| Two edges that cross | 715 | 3 | 58.3% | 91.9% |
| Y, three edges at 120° | 0 | 0 | 99.7% | 99.7% |
| Two walls of a bar 4–20 px apart, with gaps | 569 | 0 | 55.1% | 81.7% |
| Two steps 4–20 px apart, with gaps | 564 | 0 | 55.7% | 82.2% |
| Rectangles in a row, 4–13 px apart | 0 | 0 | 99.7% | 99.7% |
| Rim that crosses an edge, with gaps | 676 | 0 | 84.9% | 98.5% |

Nearly all wrong joins are where texture touches a rim and leaves it at a small angle: there about
1 scored join in 15 to 45 is wrong. Look at the shape of such a chain, not at its gaps. `cargo test --release -p vision-metrology --all-features --test
contour_chains -- --ignored --nocapture` prints the scenes.

### Rounded corners

Regular polygons with sides of 40 px and round corners are drawn 100 grey levels brighter than their surroundings, with a blur of
σ 1 px. Each cell has ten angles against the pixel grid. An answer is right when it has one line per side, one arc per corner and
nothing else. With `min_segment_points` at 5, these are right of 40, at 0, 1, 2 and 5 grey levels of noise together:

| Corner radius | Turns by 120° | 90° | 60° | 45° |
|---|---:|---:|---:|---:|
| 3 px | 40 | 40 | **0** (0.46 px) | **0** (0.25 px) |
| 5 px | 40 | 40 | 34 (0.77 px) | **0** (0.41 px) |
| 8 px | 40 | 40 | 40 | **16** (0.66 px) |
| 12 px | 40 | 40 | 40 | 34 (0.99 px) |
| 20 px | 40 | 40 | 40 | 40 |
| 40 px | 40 | 40 | 40 | 40 |

In brackets is what the rounding takes off the sharp corner. Below about 0.75 px the corner comes back as two lines that meet. Above
that all 600 answers up to 2 grey levels are right, and 188 of 200 at 5: the 45° corners of radius 12 px and the 60° ones of 5 px are right in 4 of 10.
`cargo test --release -p vision-metrology --all-features --test accuracy rounded -- --ignored --nocapture` prints every cell.

**By default a piece needs 8 points.** A shorter rounding goes to the two lines beside it when they stay within their limits, takes points
from them when it stays an arc over the same bend, and is otherwise an unexplained stretch. Right answers of 40, and the median radius
without noise:

| Corner radius | 120° | 90° | 60° | 45° |
|---|---:|---:|---:|---:|
| 3 px | 40, 3.2 px | **0**, 3.8 px | 0 | 0 |
| 5 px | 40, 4.9 px | 39, 5.1 px | **0** | 0 |
| 8 px | 40, 7.9 px | 40, 8.0 px | 23, 8.2 px | 0, 8.7 px |
| 12 px | 40, 12.0 px | 40, 12.0 px | 40, 12.0 px | 18, 12.1 px |
| 20 and 40 px | 80 | 80 | 80 | 80 |

The others are two lines that meet, because the corner is within 1 px of them. So **shallow roundings that 0.5.0 found are lost at the
default limits.** At 1 grey level of noise and 40 angles, these are the corners that come back as arcs, and the shapes that are right of 40:

| | Radius 5 px at 60° | 8 px at 60° | 8 px at 45° | 12 px at 45° | Right sharp squares, 2 grey levels |
|---|---:|---:|---:|---:|---:|
| 0.5.0 | 68%, 0 | 97%, 33 | 85%, 0 | 94%, 21 | 86 of 90 |
| Now | **0%**, 0 | 83%, 9 | **19%**, 0 | 92%, 16 | 90 of 90 |
| `max_line_dev` 0.4 px | 100%, 40 | 100%, 40 | 100%, 40 | 100%, 40 | **0 of 90** |
| `min_segment_points` 5 | 100%, 40 | 100%, 40 | 90%, 18 | 100%, 40 | **0 of 90** |

Both settings bring them back, with an arc at sharp corners too. With 8 points the radius reads high, 6.1 px for 5 and 8.9 for 8 at 45°. With 5 points it is
5.3 and 8.4 px.

**Sharp corners:** at 60 angles, squares without blur gave 54 closed outlines. By default all 54 are four lines. With 5 points 36 are, and the others
have an arc at a corner, over which the detector has spread the points. With a blur of σ 1 px, none of 88 is right with 5 points, and all are by default.

### Rounded shapes in noise

Points 1 px apart on rectangles of 80 × 50 px, or larger where the corner needs it, with white noise on each coordinate, at the default limits. Right answers of 40, four lines and four arcs:

| Corner radius | 0.5.0, 0.1 px of noise | Now | 0.5.0, 0.3 px | Now |
|---|---:|---:|---:|---:|
| 5 px | 29 | 40 | 0 | 19 |
| 8 px | 40 | 40 | 0 | 35 |
| 15 px | 40 | 40 | 0 | 40 |
| 40 px | 40 | 40 | 0 | 40 |
| 200 px | 38 | 40 | 0 | 40 |

**A slow form error within the limits cuts nothing.** An arc of 60 px radius over 90° with two periods of 0.5 px is one arc in each of 20 trials, as in
0.5.0. At noise of 0.1 px the pieces of 200 rounded rectangles are the same from any first point, and
no radius moves by more than 0.05 px when the points are reversed, turned by 90° or mirrored. That holds at 0.2 px too. **It happens
on other shapes.** On 200 smaller and more varied ones, with sides of 30 to 140 px and radii from 4 px, one of these moves a radius by more in 1 or 2 at 0.1 px, by up to
0.83 px, and in 1 by 2.3 px at 0.2. At 0.3 px up to 9 of 200 have other pieces.

**It is most frequent where a rounding is near what the limits hide.** On 360 polygons with sides of 40 px and corners of 2 to 8 px radius at 90°, 60° and
45°, at the limits of 0.75 px, reversing, turning by 90° or 180° or mirroring gives other pieces in 1 to 3 without noise, 2 to 13 at 0.05 px, 11 to 23 at 0.1 px,
10 to 20 at 0.2 px and 51 to 71 at 0.3 px. At the default limits it is 6 to 15, 5 to 28, 13 to 18 and 20 to 34. A corner is then an arc one way and two lines the other.

### Small shapes

Points 1 px apart on polygons with sharp corners, 60 angles and places each. Right answers at the default limits of 1 px, without noise and at 0.1 px:

| Shape, length of a side | 0.5.0 | Now | Now, limits of 0.5 px |
|---|---:|---:|---:|
| Square, 8 px | 39 / 27 | **0 / 0** | 60 / 44 |
| Square, 10 px | 60 / 44 | 52 / 25 | 60 / 57 |
| Square, 12 px | 60 / 57 | 60 / 60 | 60 / 60 |
| Hexagon, 10 px | 0 / 5 | 0 / 0 | 60 / 42 |
| Hexagon, 14 px | 60 / 56 | 55 / 34 | 60 / 60 |
| Hexagon, 20 px | 60 / 58 | 60 / 60 | 60 / 60 |
| Rectangle, 6 × 30 px | 46 / 36 | **0 / 0** | 0 / 0 |

**Squares with sides under 12 px and hexagons with sides under 20 px are not reliable at the default limits.** A square of 8 px is within 1 px of
a circle, and 58 of 60 come back as one. A side of 6 px has fewer than the 8 points of a piece. A limit that shrinks with the piece was tried, at
2 to 8% of its extent. From 4% on, 14 px hexagons were no better (34 or 35 of 60). At 3% they and the squares were right, but of the rounded
rectangles with corners of 8 px in noise of 0.3 px only 2 of 40 were, in place of 35.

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

Apple M4 Pro, single thread, little other work on the machine, Rust 1.101 release build, 2026-12-26
(`cargo bench -p vision-metrology --all-features --bench real_pcb`). These estimates exclude
image decoding, Python conversion and overlay rendering.

| Operation | Estimate | Confidence interval |
|---|---:|---:|
| Teach one 25 × 31 pad | 13.4 µs | 13.4–13.5 µs |
| Search 960 × 720, score 0.70 | 32.5 ms | 32.4–32.6 ms |
| Search 960 × 720, score 0.65 | 38.2 ms | 38.0–38.5 ms |
| Detect edges on 960 × 699 traces | 2.76 ms | 2.75–2.77 ms |
| Build graph from edgels | 7.48 ms | 7.46–7.51 ms |
| Fit primitives on graph edges | 16.4 ms | 16.3–16.4 ms |
| Detect, build and fit together | 26.5 ms | 26.5–26.5 ms |

**The last two rows were timed at commit 70b7ba00, after 0.5.0 and before the present choice of pieces,** which has not been timed on a quiet machine. It takes more
processor instructions, in millions. Each count is the difference between runs with more and with fewer passes over the same contours, so
start-up and loading are not in it:

| Contours | 0.5.0 | Now | Ratio |
|---|---:|---:|---:|
| Edges of this photo, limits of 0.75 px | 253 | 737 | 2.9 |
| Chains of the Arduino board | 136 | 553 | 4.1 |
| Chains of the bearing | 84 | 169 | 2.0 |
| 12 rounded rectangles of 80 × 50 px | 28 | 41 | 1.5 |
| 50 squares of 48 px, noise of 0.05 px | 9.6 | 56 | 5.8 |
| Thread flanks 3 px high, one thread per 40 px, 10,000 points | 89 | 964 | 11 |
| The same, 30,000 points | 799 | 5594 | 7 |
| Closed rough outline, 30,000 points | 126 | 2153 | 17 |
| Closed random walk, 10,000 points | 27 | 1728 | 63 |

At best the 30,000 points of the thread took 0.44 s, the rough outline 0.13 s and the walk 0.11 s, on a busy machine. The work grows with the square of
the number of flanks.

**Long noisy contours still take seconds.** 30,000 nearly straight points took 3.3 to 3.8 s with noise of σ 0.3 px and 6.1 to 6.3 s with σ 0.5 px,
on a busy machine, at the default limits. At 10,000 points and σ 0.5 px it was 0.6 s.

The fits took 10.8 ms and the three together 23.4 ms before the edge detector closed gaps
[near 45°](edges-and-calipers.md#edges-near-45-in-noise): the edges are longer now. Detection took 4.67 ms. That change explains only
a small part of its gain, 0.93 of the processor cycles; the rest was not looked into. Against the detector before the change, in cycles,
the three together take 1.01 and 1.03 of the time on the photos of the Arduino and the bearing, and the searches 1.02.
Detection with `Hysteresis::Manual` takes 0.95 to 1.08 on seven photos, and up to 1.10 with both thresholds at 0.

At that time a full detect, build and fit made 40,874 allocation requests, nearly all in the fits.
The total includes output containers and counts every reallocation.

### Reusing search and stripe buffers

Reuse one matcher for a stream of similar scenes. On the board above, a
cold search made 46 allocation requests (26.3 MB). The next search needed
one request for the result. The number of bytes depends on the platform.

| Warm operation | Allocation requests | Bytes requested |
|---|---:|---:|
| Find 42 pads | 1 | 3,024 |
| Return at most three matches | 1 | 216 |
| Return one match | 1 | 72 |
| Gather 512 columns from a 512 × 1280 u8 stripe image | 2 | 20,480 |
| Use an existing transpose of that stripe image | 2 | 20,480 |

The stripe extractor returns two vectors, samples and points. It retains
a separate column buffer for each pixel type used. The transpose cost is
excluded. These checks use default smoothing and a continuous six-pixel stripe.

Larger candidate sets can require more scratch. Switching the same matcher
from a two-level model to one level required six requests (11.1 MB), and
returning to two levels took two requests (0.69 MB). Repeating each model
without a depth change needed only the output allocation.

## The figures

`gen_showcase` draws the figures of the guides and checks each number that a caption states. It also checks that a wrong
result would fail.

| Figure | Truth | Result | Wrong results that fail |
|---|---|---|---|
| Shape matching | Approximate labels of 43 pads | 42 within 5 px, none extra | A cutoff of 0.80; all matches moved by 2 px |
| Length | 2.70 mm in the [print](physical.md#in-ci) | 2.6973 to 2.7012 mm; the taught square 0.5 px off its corners at most | The plane of the other image, 10 mm off; the place in the taught image |
| Contours, segments, blobs | [Labels](#outlines-and-widths-of-traces) read from the photos | Above | Above |
| Crack | The [hand-drawn mask](ribbon.md#real-data-ribbon-tracking-on-damsegment-cracks) of DamSegment | All of the centreline on the mask, 1.1 px from its middle in the median and 3.5 px at 90% | The prior, 69% on the mask; half of the track; the track moved by 4 px |
| Registration, simulated | A shift of (3.40, −1.80) px | (3.39, −1.81) px, 0.02 px off; 19% of the difference is left | No shift |
| Laser stripe, simulated | The drawn stripe | rms 0.12 px, worst 0.58 px, 726 of 760 columns | A stripe 0.2 px beside |
| Dimensions, drawn | 70.02 × 43.98 mm, a hole of 12.10 mm | 70.019, 43.975 and 12.092 mm | A hole of 12.0 or 12.2 mm |
| Regions, drawn | Four washers, two of them whole and clean | 4 and 2 | The light left uneven: 5 regions |
| Surface, drawn | A scratch and a stain | 2 regions, and none on a good part | The parts 2 px beside the reference |
| Profiles, simulated | A gap of 1.0 mm, a step of 0.3 mm | 1.001 and 0.299 mm | The two swapped |

The other figures are illustrations. Of the crack's 392 wall points, 57 lie outside the mask, where another edge was taken.
The mask is about twice as wide as the crack, so it cannot check the width. Its middle
lies a pixel or two from the crack, so a track moved by 3 px up passes.

*Moved* is up, down, left or right.

## Search score and pose limits

A match must reach the cutoff twice: as a grid score at full resolution, and again
after refinement. The five holes missed at 0.70 have different causes. These are best detections per labelled location with
a search at 0.55, rounded to three decimals.

| Hole near (x,y) | Grid | Interpolation | Least squares |
|---|---:|---:|---:|
| (183,474) | .670 | .642 | .646 |
| (249,473) | .655 | .641 | .713 |
| (573,468) | .741 | .741 | .662 |
| (736,466) | .737 | .708 | .671 |
| (797,350) | .722 | .729 | .694 |

At 0.70 the first two holes are absent even without refinement. The other three
fall below the final threshold. Turning off greedy pruning and raising the cap
from 128 to 4096 removes truncation but recovers none. Refinement optimizes
edge alignment, so a lower orientation score alone does not establish a worse
pose. The second hole's fitted scale reaches 1.0728 despite a (1,1) search grid.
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
