# ADR-0031: The laser stripe is one path over all scan lines, with an absent state

- Status: Accepted
- Date: 2026-12-31

## Context

`LaserExtractor` chose an edge pair on each line and followed it. A line without a stripe still has edges, if only of noise, so
the extractor reported one on 69% of the lines of an empty image. Settings each repaired a part: `min_lead` lost stripes
among reflections, and `max_jump_px` lost lines at each step. No rule for a single line can do it. What tells a stripe from noise
is that a stripe goes on.

The scene is dark apart from the laser. Images with other light in view are out of scope.

## Decision

- **The candidates are edge pairs**, at most 32 a line, the strongest. They keep their subpixel positions, so the
  accuracy of a centre is that of the pair, as before.
- **The stripe is the best path over all lines, and a line may have none.** A piece earns 1 for each line and pays
  `min_lines` once. So the shortest piece is the one setting, in lines, and there is no limit on a step: a new
  piece costs the same wherever it begins.
- **A piece that the scan cuts off pays about half.** It may be longer than what is seen of it. It only fills an end that would be empty.
- **What costs is a deviation from the course**, a line fitted to the last 6 points, and a change of width or strength. Small
  deviations are free, since they are noise.
- **A line earns less among rivals**, edges about as strong within 100 px. Uneven noise, texture and short lines need this:
  without it 62 of 726 simulated scenes get worse.
- **An own search, not `LayeredPath`** ([ADR-0020](0020-shared-path-and-smoother-cores.md)). Its cost of a step is a sum over the dimensions of a
  grid, and "the next position follows the slope" couples two of them. A line has a few candidates and no grid. Nothing
  of `measure` is moved or shared, and `laser` builds alone.
- **Each candidate keeps the slope of its own best path.** Keeping all pairs of candidates would be exact and cost the
  number of candidates once more. Ties are decided by order, and there is neither chance nor threads, so results are
  deterministic.
- **Each call stands alone**, as before: an extractor shares buffers between images, not results. A scan of fewer than
  2 × `min_lines` lines asks for half of its lines.
- **The edge detector skips blocks of a line that cannot hold an edge.** The response is at most the swing of the kernel times the range
  of the pixels under it, so the results stay the same to the bit.

## Alternatives

- **`min_lines` of 8.** More dashes are found, but in 6 simulated scenes a brighter reflection takes the place of the stripe.
- **A cap on the cost of a deviation**, or filling gaps from further away. A dome in strong speckle has fewer holes then, and 6 to 21 simulated scenes
  get worse.
- **A test against chance** (a contrario). Grooves are regular, not chance.

## Open

- **The default thresholds of 0 are slow on a clean stripe**: 22 times the instructions of 0.5.0, and 3.8 times with
  thresholds of 4 ([evidence](../../evidence/edges-and-calipers.md#choosing-the-stripe)).
- **A dome has a few empty cells in strong speckle.** At a speckle contrast of 0.3, 4 of 400 height maps miss 0.10 to 0.16 mm² of the 16.6 mm² under
  the mask, up to 1%. The ignored table `laser_features::tables::maps` asks for less than 0.1 mm² and fails.
- **Grooves as smooth as a stripe** count as one where there is none.

## Consequences

- **Pieces shorter than `min_lines` are lost**, by design, and a faint stripe whose edges pass the thresholds only here and there.
- The settings `coarse`, `roi_half_width`, `max_jump_px`, `prior_weight` and `min_lead` are gone, and `max_gap_scans` is `max_gap_lines`.
- `LaserStripe::score` no longer falls with the distance from the expected centre.
- The module has no `unsafe` code.
