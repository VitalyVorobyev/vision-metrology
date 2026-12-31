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
- **A step or a kink does not end a piece.** The course may begin again at any candidate, for a cost that grows with the jump and with the change of
  brightness, so in effect a truncated linear cost with the new piece as its cap. It costs more than one line earns, so noise does not
  chain itself together. Each candidate keeps two states, going on and beginning again. With the better one alone kinks were lost.
- **Brightness counts between lights that were there together.** A line earns up to 0.25 less when a brighter pair on it was seen first on the same line or before. So a
  faint reflection does not take the place of a stripe with a dark line, and a bright one that comes later does not either, for which it pays another 0.05 a line. Light that
  comes back after a dark stretch is not new.
- **A piece that the scan cuts off pays about half.** It may be longer than what is seen of it. It only fills an end that would be empty.
- **What costs is a deviation from the course**, a line fitted to the last 6 points, and a change of width or strength. Small
  deviations are free, since they are noise. All tolerances grow with the width of the stripe from 7.5 px on, since noise moves the edges on flat flanks further.
- **A line earns less among rivals**, edges about as strong within 100 px. Uneven noise, texture and short lines need this:
  without it 3.4% of the lines of 726 simulated scenes are wrong, and 1.1% with it.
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

- **`min_lines` of 8.** More dashes are found, and more false pieces.
- **Length alone**, with brightness as a tie-break. A faint, unbroken reflection then takes the place of the stripe on all lines as soon as the stripe has one dark line or a step.
- **Brightness against all light on the line.** A reflection on fewer lines than the stripe then takes its place.
- **A test against chance** (a contrario). Grooves are regular, not chance.

## Open

- **The default thresholds of 0 are slow on a clean stripe**: 25 times the instructions of 0.5.0, and 3.8 times with
  thresholds of 4 ([evidence](../../evidence/edges-and-calipers.md#choosing-the-stripe)).
- **The order of the lines matters for brighter light.** One that is there from the first line on and ends later wins as far as it reaches, and read from the
  other end the stripe wins. 0.5.0 does the same.
- **Grooves as smooth as a stripe** count as one where there is none.

## Consequences

- **Pieces shorter than `min_lines` are lost**, by design, and a faint stripe whose edges pass the thresholds only here and there.
- The settings `coarse`, `roi_half_width`, `max_jump_px`, `prior_weight` and `min_lead` are gone, and `max_gap_scans` is `max_gap_lines`.
- `LaserStripe::score` no longer falls with the distance from the expected centre.
- The module has no `unsafe` code.
