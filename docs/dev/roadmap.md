# Roadmap

Open work, in priority order, with acceptance criteria. Status values: `planned`,
`in progress`, `blocked`, `conditional`. When an item lands it leaves this file:
user-visible changes go to [`CHANGELOG.md`](../../CHANGELOG.md), and decisions to an ADR. Known debt that is not
scheduled lives in [`backlog.md`](backlog.md). Release tracks link to their GitHub issues. The
[inspection work](#inspection-reliability) has a separate order of execution.

## Where the library stands

The measurement chain runs end to end on real data: rectify → locate → fixture → calipers
→ robust fit → millimetres → pass/fail ([system design](system-design.md)). Beads and
stripes are tracked along a prior curve and measured station by station
([ADR-0018](adr/0018-tracked-curves.md)). Masked translation registration is a
general-purpose `corr` operator. `curve` gives a measured contour its arc length, tangent
frames, nearest-point queries and signed offsets with their invalid stretches reported,
in pixels or on a calibrated plane.

The open work below turns this into what tracked-curve metrology needs next: one curve
model from many registered observations, measured on native pixels. A downstream
application prototype has validated each step on private data. Its generic findings are
issues [#73] and [#75]. The goal is that such applications stand on these operators
instead of copies of them.

A second consumer is visual robot guidance. It needs the geometry around a measurement:
ordered part boundaries, single tracked edges, curve queries and offset paths, a part's
pose from correspondences, and laser profiles in millimetres. The remaining work for it is
[conditional](#conditional-guidance-operators).

## How the work is grounded

**Three tiers of evidence.** Every operator reports the tiers that apply to it.

| Tier | Data | Where it is reported | Rules |
|---|---|---|---|
| Synthetic | Generators with exact truth: the ribbon scenes, phase sweeps, the sequence benchmark ([#86]) | `tests/accuracy/*`, envelopes at about 1.5× the measured value; [`performance.md`](../performance.md) | In CI; deterministic (invariant 12) |
| Public real | DamSegment; planar-tracking and viewpoint benchmarks; human-annotated paired edges ([#85]) | [`performance.md`](../performance.md), with the dataset, split and bootstrap intervals | Licence checked and recorded in the [dataset registry](../../tools/datasets/README.md); data never committed; settings frozen on dev before the test split runs |
| Private | Application sequences under opaque labels: development A–D and the early part of H; held out E, F and the late part of H; raw multi-strip G; calibrated scans P1–P4 | Aggregates only, under those labels | Adapters in the git-ignored `tools/private/` write the neutral `sequence.json`; held-out data runs once with frozen settings; `check-invariants.py` guards against leaks |

Public reports never depend on private data. A claim that only private data supports is
labelled as such.

**An operator's lifecycle.**
1. An issue with the use case and a synthetic acceptance case.
2. A Python prototype in `tools/` when the algorithm is uncertain, with a decision gate.
3. An ADR.
4. Rust, Python parity (invariant 15), accuracy rows, a bench and a public report.
5. The downstream consumer adopts it in place of its copy, and its own private gate is no
   worse. Until then, a new operator is marked experimental.

**What stays downstream:** acquisition, recipes, tolerances and defect decisions, tool and
dispenser models, view selection for a laid curve ([#75]), pairing with blank runs by
external stamps, reviewer interfaces and label stores. Calibration solvers and target
detection belong in the calibration crates ([ADR-0003](adr/0003-metric-calibration-bridge.md)).

The motion models are not expanded further. Registration must not depend on the tracked
object: callers mask it out, and a test checks that an object moving relative to its
substrate is flagged, not absorbed as motion.

---

## Inspection reliability

This work runs alongside the release milestones. [PR #179](https://github.com/VitalyVorobyev/vision-metrology/pull/179)
covers the inspection review. Start with the [evidence and reproduction commands](review.md).
The [PCB measurements](../performance.md#pcb-examples) are development checks.
Use the [dataset intake rules](../../tools/datasets/README.md#intake-checklist)
for independent evidence. Keep raw images and annotations independent of detector output.

### 1. Measure pose error after refinement (`planned`)

**Next offline task.** Start from the [fixed-angle example](review.md#search-score-and-pose-limits).
Extend the asymmetric bracket fixture in `crates/vision-metrology/tests/shape_matching.rs`.
Use the model origin mapped by the known transform as position truth. Reuse
`scale_sweep_cells` in `tests/accuracy.rs` for the found-rate and error statistics.
Include misses in the recall denominator. Sweep motions near both ends of a
narrow angle and scale range, a fixed scale, an interval crossing π and
partially occluded instances. Include poses just outside the requested grid.

Compare grid only, interpolation and least squares at identical settings.
Record misses, extra instances, wrapped angular error, position error in pixels,
relative scale error and the fraction of final poses outside the grid. Separate
errors on accepted poses from coverage. Compare the costs of rejecting an
out-of-range pose and keeping its best valid predecessor. Recompute score and
support at any replacement pose.

**Accept** when deterministic tests cover the limits and the accuracy report
quantifies the trade-off. Keep the existing grid contract until a stricter
policy has evidence on independent scenes. Any public option needs Rust and
Python parity and a check of both Lab transports.

### 2. Verify instance selection on independent boards (`blocked` on labelled images)

Collect separate captures with glare, adjacent lookalikes, partial occlusions,
empty fields and scale changes. Split by physical board and capture session
before tuning. Keep all transformations of an image in its split. Record the
teaching region and exclude it from independent recall. For crowded scenes
replace the separated-pad evaluator with one-to-one assignment, testing
duplicates, competing detections and unmatched labels.

**Accept** when a frozen configuration has per-scene counts of hits, misses,
extras, false positives per negative frame, pose errors, truncation and time.
Compare a shared score threshold with a lower proposal threshold at the same
final cutoff. Report uncertainty across boards. Change defaults only if
held-out recall improves at the agreed false-alarm and pose-error limits.

### 3. Check contour topology and measurement repeatability (`planned`)

- Label visible junctions, expected connections, isolated loops and forbidden
  bridges on the trace photo. Mark ambiguous reflections separately. Add a
  synthetic broken loop and a close parallel pair with known connectivity.
  In `trace_boundaries`, score edgels, graph and fits separately. **Accept** when
  deliberately cutting a connection or joining the pair fails the test even if
  point coverage stays high. Keep the raw graph available across gaps in fits.
- Extend the strip tests to oblique bars crossing image borders. **Accept** when
  strict rejection, fill and valid reuse agree across Rust and Python and the
  measured width bias stays inside the existing synthetic envelope. Calibrated
  repeat captures are required before claiming physical repeatability.

### 4. Reduce duplication and measure allocations (`planned`)

- Give the site and performance guide one accuracy record. **Accept** when
  generation checks both outputs against identical units, estimator settings
  and values. Reuse the bindings work in [#171] for
  config parity. Exercise the quick starts against the installed packages.
- Profile one warmed matcher on repeated scenes and changing pyramid depths.
  Separate temporary tiled views, candidate storage and returned results.
  Then profile column scans in `laser/scan.rs`. **Accept** an optimization
  only with paired Criterion results, allocation counts, unchanged tie order
  and unchanged accuracy checks. Keep wall-clock thresholds out of CI.

---

## v0.4: many observations, one model

### Public two-boundary benchmark, `blocked: awaiting annotation` ([#85])

The existing paired-edge datasets are research-only or carry no licence. We therefore
annotate cross-sections ourselves on CC BY 4.0 images, HRF vessels and DamSegment cracks,
and publish the annotations under CC BY 4.0. The stations, manifests and evaluation driver
are in [`tools/bead_eval`](../../tools/bead_eval/README.md#hand-annotated-cross-sections).
What remains is the annotator's work:
- annotate both datasets in two blind passes, about 4 hours;
- freeze the settings on dev;
- run test once;
- report the wall and width error, for the tracker and the coupled mode, against the
  annotation mean and beside the annotator's σ, in `performance.md`.

**Accept:** licence recorded; dev/test split with the settings frozen on dev; numbers with
bootstrap intervals in `performance.md`.

### Synthetic sequence benchmark, `in progress` ([#86])

A deterministic generator writing `sequence.json` with truth: a curved ribbon with
asymmetric, variable-width walls on a moving textured substrate, one to three affine
views with a handover, camera-fixed highlights, occlusions, a parallel line, a
distractor also present in the blank, missing observations, an actual gap, injected
registration error, and a bead that moves relative to its substrate. No public dataset
has many registered observations of one curve, so this is the public stand-in.

The generator is [`tools/sequence_bench/`](../../tools/sequence_bench/README.md): it is
deterministic and in CI, with presets for #73 and #78. Open: the fusion's and the bead
ends' numbers on it.

**Accept:** deterministic and in CI; truth per station, per frame and per view; the
consuming operators' numbers in `performance.md`.

### Multi-observation fusion, `planned` ([#73])

- Prerequisite: the coupled extraction needs a mask argument before it can read occluded
  observations ([backlog, Measurement](backlog.md#measurement)).
- Stations in the model's own coordinates. Each observation is sampled in its native
  frame through the caller's map, as soft-saturated continuous profiles, weighted by
  visibility, registration uncertainty and whether the edge's support lies on the
  material side.
- **Accumulated evidence chooses, native edges place.** The coupled extraction runs on
  the accumulated evidence to choose the edges; each observation's own native edges then
  set positions through a robust consensus. A per-observation alignment is a nuisance
  parameter, reported for QA.
- Provenance: every model station traces to its observations, accepted and rejected.
- Each wall point rests on a native edge, on other observations, or on neither (bridged),
  and the result reports that.
- Soft pins, a straightened view (stations × offset) as an output for review, typed
  disconnected support across camera breaks, and rejection of fusion the registration
  does not support.
- Extension past the seed's end is the same extraction on new stations.

**Accept:** walls recovered where a single frame fails; the bead-moved case stays a
mismatch; degradation under injected registration error reported; the parallel line
flagged; on private sequences, the single-frame tracker, the single-frame extraction and
the fused extraction compared as aggregates.

---

## v0.5: online and metric

### Measurement plan, `planned` ([#89])

Compile a curve model into native caliper poses and search regions, with density set by
curvature and uncertainty, and execute it per frame given a pose. No panoramas.

**Accept:** runs on original incoming images, keeps irregular reference geometry, and
meets the latency budget its ADR states, in a bench; accuracy rows on the sequence
benchmark.

### Metric composition and scale diagnostics, `planned` ([#90])

Compose tracked-curve and fused results with `metric` while localization stays in native
coordinates. A common plane-height error cancels in frame-to-frame motion, so cross-view
agreement does not check scale; the path-length ratio against an external path does.

**Accept:** calibrated synthetic fixtures give consistent image and metric results; a
synthetic plane-height error is caught by the path ratio and not by cross-view agreement.
One reference supplies nominal geometry, never statistical tolerances.

### Appearance-assisted localization, `conditional` ([#92])

Only if fusion leaves a measurable wrong-lock residue. Fit `a·A_s(u − δ) + b` per station
against the fused profiles, and compare with the gradient calipers.

**Accept:** fewer wrong locks on held-out sequences and adversarial synthetic gradients,
at a reported coverage and cost; mismatch stays explicit; the reference is fixed.

### Planar pose graph, `conditional` ([#91])

Not scheduled. It starts only if chained poses drift beyond a threshold on synthetic loop
sequences and a consumer still reports layout drift after adopting rig poses and fusion.
Then a backlog item and an update to
[ADR-0016](adr/0016-scope-what-we-do-not-build.md) come first.

---

## Conditional guidance operators

What stays outside the library is in
[ADR-0016](adr/0016-scope-what-we-do-not-build.md). The lab is not extended for these
operators until a workspace needs one. Each item waits for its trigger:

- **Laser-plane import** ([#157]). Trigger: calibration-rs publishes a laser-plane export.
- **Sparse point tracking** ([#158]). Trigger: a consumer shows a case the masked
  translation estimator on local patches cannot serve. It starts as a benchmark in `tools/`
  with a recorded decision.
- **Local 3-D curve and surface geometry** ([#159]). Trigger: a consumer needs local
  frames from laser 3-D profiles.

---

## Alongside the milestones

These run between the milestones.

### Lab catch-up, `planned` ([#170])

- Move to `@vitavision/stage2d` 0.10 and `@vitavision/ui` 0.11. stage2d's `PointSet`,
  `ShapeEditor`, `HeatmapLayer` and cross-layer hit-test replace what the lab draws or
  hit-tests itself.
- Close our side of lab-ui issues [lab-ui#76], [lab-ui#77], [lab-ui#78] and [lab-ui#84].
- A Tauri `mosaic` command with a contract fixture. The desktop build has none and reports
  Mosaic as unavailable. Port `lab/backend/src/vm_lab/routers/mosaic.py`: grid auto-fit,
  nearest-centre priority, the `source_id` map, PNG encoding.

**Accept:** the lab on the latest packages with no local copy of a component they provide;
Mosaic works on the desktop.

[lab-ui#76]: https://github.com/VitalyVorobyev/lab-ui/issues/76
[lab-ui#77]: https://github.com/VitalyVorobyev/lab-ui/issues/77
[lab-ui#78]: https://github.com/VitalyVorobyev/lab-ui/issues/78
[lab-ui#84]: https://github.com/VitalyVorobyev/lab-ui/issues/84

### Bindings and CI, `planned` ([#171])

- Generate the vm-python config conversions instead of mirroring them by hand
  (`src/config/*.rs`, about 3,000 lines).
- A weekly miri job over every `unsafe` block.

**Accept:** the Python config conversions are generated from the Rust types and the
conversion tests pass unchanged; miri runs clean on every `unsafe` block and the job is
green for a week.

---

## Later

- **Direct `calibration-rs` dependency.** Trigger: calibration-rs's solver chain reaches
  nalgebra 0.35. It replaces the `metric` mirror types ([ADR-0003](adr/0003-metric-calibration-bridge.md)). The nalgebra range lets
  the two share one nalgebra ([ADR-0002](adr/0002-dependency-and-toolchain-policy.md)).
- **A shared raster substrate.** Trigger: a second crate in the family copies `ImageView`
  or `map_index`. Publishing `raster` as a common crate would end the copies
  ([ADR-0004](adr/0004-core-raster-and-geometry.md)).

[#73]: https://github.com/VitalyVorobyev/vision-metrology/issues/73
[#75]: https://github.com/VitalyVorobyev/vision-metrology/issues/75
[#85]: https://github.com/VitalyVorobyev/vision-metrology/issues/85
[#86]: https://github.com/VitalyVorobyev/vision-metrology/issues/86
[#89]: https://github.com/VitalyVorobyev/vision-metrology/issues/89
[#90]: https://github.com/VitalyVorobyev/vision-metrology/issues/90
[#91]: https://github.com/VitalyVorobyev/vision-metrology/issues/91
[#92]: https://github.com/VitalyVorobyev/vision-metrology/issues/92
[#157]: https://github.com/VitalyVorobyev/vision-metrology/issues/157
[#158]: https://github.com/VitalyVorobyev/vision-metrology/issues/158
[#159]: https://github.com/VitalyVorobyev/vision-metrology/issues/159
[#170]: https://github.com/VitalyVorobyev/vision-metrology/issues/170
[#171]: https://github.com/VitalyVorobyev/vision-metrology/issues/171
