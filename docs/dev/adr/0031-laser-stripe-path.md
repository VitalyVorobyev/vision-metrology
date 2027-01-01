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
- **Brightness counts on each line by itself.** A line earns 1.5 · (1 − *p*/*b*) less, where *p* is the strength of its pair and *b* that of the strongest light on the line.
  So a fainter reflection of the whole stripe loses, unless the steps and kinks of the stripe cost more: about 1.5 · (1 − *p*/*b*) for each line it is on. A short glare is not worth two jumps. The factor of 1.5 is what a line
  without a pair costs, so the faintest light is never worse than none. Nothing depends on which light came first. From either end the path takes the same light, but for a few lines at a change
  ([how the factor was chosen](../../evidence/edges-and-calipers.md#choosing-the-stripe)).
- **Light is a pair that a path leads to, or that is there on three lines in a row**, each time at most twice as strong as before. The second part is for a stripe that begins beside its
  reflection: while the reflection earns its lines, no path to the stripe is worth more than a new piece, and the stripe would never be compared. Three lines leave out a spot of two, and the limit
  on strength a hot pixel in noise.
- **The way to other light costs the same in one step and in two.** When a course that has just begun again could go on to light of another strength for less than a jump, each line took that
  way anew, and neither light was followed.
- **A piece that the scan cuts off pays about half.** It may be longer than what is seen of it. It only fills an end that would be empty.
- **What costs is a deviation from the course**, a line fitted to the last 6 points, and a change of width or strength. Small
  deviations are free, since they are noise. All tolerances grow with the width of the stripe from 7.5 px on, since noise moves the edges on flat flanks further.
- **A line earns less among rivals**, edges about as strong within 100 px. Uneven noise, texture and short lines need this:
  without it 2.2% of the lines of 701 simulated scenes are wrong, and 1.0% with it.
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
- **Brightness only against light that was there first**, so that a brighter reflection that begins later does not take the place of the stripe. The age of a light has to be handed
  on over steps, kinks, dark lines and noise. Each rule for it lost whole stripes in another case: 15 of 300 stripes with one step of 2 to 12 px beside a fainter reflection, and grooves beside
  one of 10%. It also made the result depend on the end that is read first.
- **A smaller factor.** With 1.3 a reflection of 60% still takes the place of some ribs. With 1.35, the smallest that does not, a dim stretch may be 1.0 to 1.2 times as long.
- **A test against chance** (a contrario). Grooves are regular, not chance.

## Open

- **The default thresholds of 0 are slow on a clean stripe**: 23 times the instructions of 0.5.0, and 3.8 times with
  thresholds of 4 ([evidence](../../evidence/edges-and-calipers.md#choosing-the-stripe)).
- **Grooves as smooth as a stripe** count as one where there is none.

## Consequences

- **A reflection brighter than the stripe takes its place**, and so does a fainter one beside a dim stretch of 12 lines or more. 0.5.0 with its defaults kept the stripe when the scan began before the reflection,
  and lost it when the same image was read from the other end.
- **Pieces shorter than `min_lines` are lost**, by design, and a faint stripe whose edges pass the thresholds only here and there.
- The settings `coarse`, `roi_half_width`, `max_jump_px`, `prior_weight` and `min_lead` are gone, and `max_gap_scans` is `max_gap_lines`.
- `LaserStripe::score` no longer falls with the distance from the expected centre.
- The module has no `unsafe` code.
