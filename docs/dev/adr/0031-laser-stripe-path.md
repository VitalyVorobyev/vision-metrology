# ADR-0031: The laser stripe is one path over all scan lines, with an absent state

- Status: Proposed
- Date: 2026-12-31

## Context

`LaserExtractor` chose an edge pair on each line and followed it. A line without a stripe still has edges, so
the extractor reported one on half of the columns of a lit target. Three settings each repaired a part:
`min_lead` lost stripes among reflections, `CoarseMethod::NearBrightest` lost stripes beside something brighter, and
`max_jump_px` lost lines at each step. No rule for a single line can do it, because an edge of a target is as strong as
one of a stripe. What tells them apart is that a stripe goes on.

## Decision

- **The candidates are edge pairs**, at most 32 a line, the strongest. They keep their subpixel positions, so the
  accuracy of a centre is that of the pair, as before.
- **The stripe is the best path over all lines, and a line may have none.** A piece earns 1 for each line and pays
  `min_lines` once. So the shortest piece is the one setting, in lines, and there is no limit on a step: a new
  piece costs the same wherever it begins.
- **What costs is a deviation from the course**, a line fitted to the last 6 points, and a change of width or strength. Small
  deviations are free, since they are noise.
- **A line earns less among rivals**, edges about as strong within 100 px. Pieces on a target must therefore be longer.
- **An own search, not `LayeredPath`** ([ADR-0020](0020-shared-path-and-smoother-cores.md)). Its cost of a step is a sum over the dimensions of a
  grid, and "the next position follows the slope" couples two of them. A line has a few candidates and no grid. Nothing
  of `measure` is moved or shared, and `laser` builds alone.
- **Each candidate keeps the slope of its own best path.** Keeping all pairs of candidates would be exact and cost the
  number of candidates once more. Ties are decided by order, and there is neither chance nor threads, so results are
  deterministic.
- **Each call stands alone**, as before: an extractor shares buffers between images, not results. A scan of fewer than
  2 × `min_lines` lines asks for half of its lines.

## Alternatives

- **`NearBrightest` as the default.** It loses a stripe beside something brighter on every line.
- **A longer `min_lines`.** 20 lines leave 1.2% false columns on the real target of rings and still 45% on a printed board, and lose more
  dashes of real stripes ([evidence](../../evidence/edges-and-calipers.md#laser-stripes-and-a-lit-target)).
- **A test against chance** (a contrario). The edges of a target are a grid, not chance.

## Open

This is a proposal and not merged, because five things fail:

- **False columns on a real target: 12% where the goal was 5%**, and 66% on a board with white bars. Such bars are stripes in every
  respect that the path looks at. The guide says to subtract an image without the laser.
- **A gap with a floor 0.5 mm deep is read 0.02 mm too wide**, more than 3 stated standard deviations off in 25% of the
  trials. The limits of `a_floor_in_the_gap_does_not_widen_it` are 0.01 mm and 2%. A column on the edge shows both levels, each dim. The follower
  took the wide pair between them, and `Profile::end_of_face` looks for the middle. The path goes on with one of the levels. Leaving out dim
  ends of a piece made it worse, 0.03 to 0.05 mm.
- **A dome loses points in strong speckle.** On a dome 1.5 mm high and 4 mm wide, at a speckle contrast of 0.3, 16% of the cells of one height map
  are empty. The ignored table `laser_features::tables::maps` allows 10%, and stops there, so the tables of
  [the profile evidence](../../evidence/profiles.md) are still those of the follower.
- **Dashes at the end of an image are lost.** The ignored test `the_scenes_on_10_000_lines` fails on two scenes of dashes of 20 lines with gaps
  of 10: 60% of the lines are right, 65% before. The image cuts the last dash to 10 lines, and `min_lines` is 12.
- **A clean stripe costs far more than before.** The path needs the edges of the whole line, on every line, where the
  follower looked at 64 px about the stripe. On 2448×2048 px that is 0.5 to 1.0 billion instructions, with edge thresholds of 4 and 0, for
  every kind of image, where 0.5.0 needed 0.02 to 0.03 for a clean stripe. The goal was twice the time. On images without a stripe the two are
  equal. The convolution and the search for extrema in `vm-primitives` take one pixel at a time and could do several, for every user of them.

## Consequences

- **Pieces shorter than `min_lines` are lost**, by design, and a faint stripe whose edges pass the thresholds only here and there.
- The settings `coarse`, `roi_half_width`, `max_jump_px`, `prior_weight` and `min_lead` are gone, and `max_gap_scans` is `max_gap_lines`.
- `LaserStripe::score` no longer falls with the distance from the expected centre.
- The module has no `unsafe` code.
