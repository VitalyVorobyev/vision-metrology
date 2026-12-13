# Roadmap

[Inspection reliability](#inspection-reliability) is the next milestone. Prioritize
choosing the right feature and measuring its error on real parts. Use bead inspection,
PCB inspection, mechanical parts and laser profiles to exercise shared operators.
Keep the existing `BeadTracker` interface while extracting shared behavior where a
second application needs it. See the [review](review.md) for known failure modes,
[backlog](backlog.md) for unscheduled debt and [system design](system-design.md) for
the measurement chain.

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

Work in the order below. When labels or captures block a step, continue with
the next independent one. Keep [fusion](#9-many-observations-one-model)
behind a measured single-frame baseline.

### 1. Expand the real-image suite (`in progress`)

Start with the [offline inspection runner](../../tools/inspection/README.md).
Follow the [intake checklist](../../tools/datasets/README.md#intake-checklist).
Record provenance, split, physical part, session, raw image checksum and labels
independent of detector output. Keep a small deterministic CI subset. Publish
overlays including misses, extras and ambiguous regions alongside per-scene
errors, coverage, truncation and separate release timings. Retain the synthetic
phase sweeps for subpixel claims.

Plan for 30–50 scenes each for repeated instances, contours and mechanical
features, 40–60 paired-edge scenes, 30–50 registration pairs, 20–30 laser
profiles and 30–50 negative or ambiguous scenes. These are collection targets.
**Accept** each family when its frozen recipe and split reproduce the report
offline and a deliberately bad prediction fails the quality gate. Gallery
images from one part are development checks.

### 2. Verify instance selection on independent boards (`blocked` on labelled images)

Collect separate captures with glare, adjacent lookalikes, partial occlusions,
empty fields and scale changes. Split by physical board and capture session
before tuning. Keep all transformations of an image in its split. Record the
teaching region and exclude it from independent recall. Use the one-to-one
assignment in [the inspection recipe](../../crates/vision-metrology/examples/inspection/recipe.rs). Compare strict rejection and
fallback against the [pose sweep](../performance.md#pose-limits) before
proposing any change to the search contract.

**Accept** when a frozen configuration has per-scene counts of hits, misses,
extras, false positives per negative frame, pose errors, truncation and time.
Run the [strict and split recipes](../../tools/inspection/README.md) at the
same final cutoff. Report uncertainty across boards. Change defaults only if
held-out recall improves at the agreed false-alarm and pose-error limits.

### 3. Measure contour topology and primitive accuracy (`in progress`)

Extend the [ordered probes](../../tools/inspection/README.md#ordered-boundary-probes)
with independent junction, break and endpoint labels. Investigate the
[fragmented rims](../performance.md#contour-continuity) before joining edges.
Score false bridges, endpoint errors and fragmentation on separate captures. **Accept** a change when
fragmentation falls without bridging labelled gaps or weakening deviation
bounds. Include touching parts, holes and uneven illumination.

### Validate physical measurements (`blocked` on calibrated captures)

Label junctions and breaks independently on reflective joints. Separate
ambiguous highlights from part boundaries. Acquire repeated views of an
oblique gauge bar at known offsets, with unclipped controls. **Accept** when
the report separates missed features, false bridges and width bias from
repeatability, with the calibration uncertainty and rejection rate included.

---

### 4. Public two-boundary benchmark, `blocked: awaiting annotation` ([#85])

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

### 5. Acquire and measure general curves (`planned`)

Prototype ridge and valley selection in the [acquisition evaluation](../../tools/bead_eval/README.md#acquisition-without-a-prior).
Compare paths against existing baselines on
unseeded lines with distractors. Score correct path selection, junctions,
missed length and false length. Share paired-wall measurement across slots,
seams and beads. **Accept** when independent sections give wall and width
errors at matched coverage, including one-sided occlusion and real gaps.
Keep acquisition separate from prior-driven tracking. Follow
[ADR-0016](adr/0016-scope-what-we-do-not-build.md) before adding a detector
to the library. Require a real no-prior use case, scale selection and an
improvement over existing path selection on cluttered images.

### 6. Qualify measurements (`planned`)

Measure wrong locks at fixed coverage for poses, edges and paired walls.
Separate support, rival hypotheses, fit residual and calibration uncertainty.
**Accept** a confidence rule only after comparing its held-out false accepts
and rejections with support alone.

### 7. Geometric relationships and reference inspection (`planned`)

- Compose fitted features into gap, slot width, parallelism, perpendicularity
  and concentricity measurements. Verify residuals and repeatability against
  calibrated parts, including partial features.
- Register multiple good parts to a reference. Estimate per-pixel variation
  on valid support. Score missing and excess material on separate parts,
  reporting false alarms on good parts under pose and lighting changes.

### 8. Optimize validated operators (`planned`)

Profile representative accepted and rejected cases. Preserve accuracy,
coverage and allocation gates. Report paired Criterion timings, including
the continuous derivative cost, before changing defaults.

## 9. Many observations, one model

Resume fusion after the paired-wall and wrong-lock baselines are frozen.
Compare native single-frame and fused estimates on the same visible support.

### Synthetic sequence benchmark, `in progress` ([#86])

A deterministic generator writing `sequence.json` with truth: a curved ribbon with
asymmetric, variable-width walls on a moving textured substrate, one to three affine
views with a handover, camera-fixed highlights, occlusions, a parallel line, a
distractor also present in the blank, missing observations, an actual gap, injected
registration error, and a bead that moves relative to its substrate. No public dataset
has many registered observations of one curve, so this is the public stand-in.

The generator is [`tools/sequence_bench/`](../../tools/sequence_bench/README.md): it is
deterministic and in CI. Use the [bead-end report](../performance.md#end-placement-on-synthetic-sequences)
as a companion to the remaining fusion comparison. Report single-frame and fused
wall errors at matched coverage on each fusion preset.

**Accept:** deterministic and in CI; truth per station, per frame and per view; the
consuming operators' numbers in `performance.md`.

### Multi-observation fusion, `planned` ([#73])

- Use [masked continuous tracking](../bead.md#excluding-an-occluder) as the
  single-observation baseline at matched coverage.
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

## Online and metric measurement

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
