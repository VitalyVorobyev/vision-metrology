# Shape matching on a circuit board: scores and pose limits

Why some pads are missed at a stricter cutoff, and what the pose limits do and do not
guarantee. The headline counts are in the
[performance guide](../performance.md#pcb-examples).

## Search score and pose limits

A match must reach the cutoff twice: as a grid score at full resolution, and again
after refinement. The four holes missed at 0.70 have different causes. These are best detections per labelled location with
the 0.65 search, rounded to three decimals.

| Hole near (x,y) | Grid | Interpolation | Least squares |
|---|---:|---:|---:|
| (183,474) | .709 | .686 | .677 |
| (249,473) | .689 | .735 | .753 |
| (736,466) | .740 | .763 | .678 |
| (797,350) | .716 | .721 | .695 |

At 0.70 the second hole is absent even without refinement. The other three
fall below the final threshold. Turning off greedy pruning and raising the cap
from 128 to 4096 removes truncation but recovers none. Refinement optimizes
edge alignment, so a lower orientation score alone does not establish a worse
pose. The second hole's fitted scale reaches 1.0805 despite a (1,1) search grid.
Check pose limits before using the transform as a metric fixture.

A controlled example separates pose accuracy from constraint enforcement.
A synthetic bracket is rotated
by −4°, −2°, 0°, 2° and 4° with a grid fixed at 0° and unit scale. Grid-only
matches score above 0.9 even at ±4°. Least squares recovers all five angles
within 0.1° and maps the bracket centre within 0.1 px per axis. The result
can be accurate and outside the requested interval at the same time. A hard
clamp would change the pose, score and support that callers rely on.

The [fixed-cutoff comparison](../performance.md#pcb-examples) recovers the
second hole by searching at 0.65 and accepting at 0.70. This also lowers
the coarse thresholds, so it cannot isolate the effect of one pyramid level.
The release sweep checks that the two-threshold search agrees with filtering
the lower-threshold output for every refinement mode. Suppression visits
scores in descending order. The candidate cap still applies
before refinement. Keep defaults unchanged pending independent validation.

The [pose sweep](../performance.md#pose-limits) measures position, angle and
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
