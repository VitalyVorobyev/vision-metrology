# ADR-0016: Scope: what this library deliberately does not build

- Status: Accepted
- Date: 2026-10-07

## Context

A metrology library is judged on the accuracy and determinism of a small set of operators,
not on breadth. Each feature carries maintenance, an accuracy obligation and Python parity
(invariant 15).

## Decision

These are out of scope until a concrete inspection case needs them:

- **Watershed variants.** `segment::watershed` stays a single tool; there are no
  marker-controlled or hierarchical variants.
- **Rank filters beyond median.** The planned `filter` module covers Gaussian, box mean,
  median and grayscale morphology.
- **FFT-based methods.** No periodic-pattern removal and no frequency-domain correlation;
  `corr` covers correlation in the spatial domain.
- **Timeouts or anytime search.** They make results depend on machine load, which breaks the
  determinism contract (invariant 12). A deterministic budget, such as a maximum number of
  poses evaluated, would be acceptable.
- **A multi-scale edge detector without a real scale space.** A box-mean pyramid with a
  fixed-σ derivative of Gaussian is not a scale space. Scale selection, if needed, gets
  designed as one.
- **A ridge detector for acquisition without a prior.** A tracked curve's first prior is
  the caller's; ADR-0018 gives the reasons.

These stay outside the library, downstream or in the calibration crates. The library takes
their outputs (masks, point correspondences, prior curves, calibrations) as plain data:

- **Robot control.** No kinematics, trajectory timing, tool-centre-point selection or path
  execution. The library's output ends at measured geometry in a stated frame.
- **Learned inference.** No model runtime. A segmentation or a set of keypoints arrives as
  a mask or as points.
- **Acquisition and orchestration.** No cameras, triggering, time synchronisation, scan
  assembly or frame-to-frame scheduling.
- **Detectors, descriptors and matching.** `fit` estimates a rigid or similarity pose from
  correspondences the caller supplies; it does not produce them.
- **Homography and calibration solvers.** A projective fit from points is calibration
  ([ADR-0003](0003-metric-calibration-bridge.md)).
- **SLAM, point-cloud reconstruction and meshes.**

## Alternatives

Building them speculatively. Each would need its own accuracy rows and bindings before
anyone used it.

## Consequences

Requests in these areas start as a backlog item with the use case that motivates them,
followed by an update to this ADR.
