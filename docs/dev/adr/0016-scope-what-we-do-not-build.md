# ADR-0016: Scope: what this library builds, and what it does not

- Status: Accepted
- Date: 2026-12-23

## Context

The library is meant to be sufficient for a classical industrial inspection station: prepare
the image, find the part, measure it, inspect its surface, and report in millimetres. A user
who has to leave it for hole filling, a distance between two fitted lines or a comparison with
a good part cannot build a station on it. Each operator also carries maintenance, an accuracy
obligation and Python parity (invariant 15), so completeness needs a boundary.

## Decision

**In scope: classical 2-D inspection and laser 3-D profiles.**
- Image preparation, including colour input reduced to planes.
- Location by shape and by correlation.
- Dimensional measurement: features, the relations between them, and their uncertainty.
- Regions: thresholds, morphology, labelling, shape and grey-value features.
- Surface inspection: local statistics, comparison with a reference, line-like defects once a detector
  [proves itself](0028-surface-inspection.md) on them.
- Laser stripes, profiles in millimetres, and height maps built from profiles.

An operator inside this scope still needs a use case, synthetic truth and the
[lifecycle](../roadmap.md#how-the-work-is-grounded) before it is built.

**Inside the scope, held back until a case needs them:**
- **FFT-based methods**, for removing a periodic pattern. `corr` stays in the spatial domain.
- **Watershed variants** other than markers on a caller-supplied relief.
- **Rank filters beyond median** and grey morphology.
- **A ridge detector as a prior for tracking.** A tracked curve's first prior is the caller's;
  ADR-0018 gives the reasons. A line detector for scratches is a different task and is in
  scope, with a real scale space: a box-mean pyramid with a fixed-σ kernel is not one.
- **Timeouts or anytime search.** They make results depend on machine load, which breaks
  determinism (invariant 12). A deterministic budget would be acceptable.

**Out of scope.** These stay downstream or in sibling crates. The library takes their outputs
(masks, point correspondences, prior curves, calibrations) as plain data.
- **Codes and characters.** No barcode or 2-D code reading and no OCR.
- **Learned inference.** No model runtime. A segmentation arrives as a mask.
- **Homography and calibration solvers, and calibration targets**
  ([ADR-0003](0003-metric-calibration-bridge.md)).
- **Circle voting** (Hough-like detection without a prior).
- **Detectors, descriptors and matching.** `fit` estimates a pose from correspondences that
  the caller supplies.
- **SLAM, registration of point clouds, and meshes.** A height map from calibrated profiles is
  as far as 3-D goes.
- **Robot control.** The output ends at measured geometry in a stated frame.
- **Acquisition and orchestration.** No cameras, triggering or scheduling.
- **Verdicts on a part.** The library compares one measured value with its limits and says
  whether its uncertainty allows an answer
  ([ADR-0026](0026-dimensions-and-their-uncertainty.md)). Recipes, the limits themselves, and
  what a failed or uncertain dimension means for the part belong to the application, or to the
  lab.

## Alternatives

- **A narrow set of measuring operators only.** Each is easier to keep accurate, but every
  station then needs a second library for regions and surfaces, with its own pixel
  conventions.
- **Everything a commercial suite offers.** Codes and OCR are competitive only with learned
  models, and calibration already has its own crates.

## Consequences

- The [coverage table](../roadmap.md#coverage) says what is still missing.
- A request outside the scope starts as a backlog item with its use case, then an update to
  this ADR.
