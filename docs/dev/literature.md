# Literature

What is known outside this repository about each operator, and what to take from it. Searched on
2026-12-31. A few searches per topic cannot prove that something does not exist.

Each reference says how much of it was read: **[full]** the whole text, **[part]** the passages
used here, **[abstract]** the abstract or landing page, **[record]** only a catalogue record.
Code under a copyleft licence is never ported: write from the paper.

## Lines and arcs from a contour

For `segment_polyline` in [`contour/primitive.rs`](../../crates/vision-metrology/src/contour/primitive.rs).
Today it splits by Douglas–Peucker, merges neighbours greedily by the smallest RMS, fits every piece
alone, and omits a span that no model or `min_segment_points` accepts.

**What the papers do**

| | Wenzel & Förstner 2013 [full] | Rajaei & von Gioi 2020 [full] | Canny/Devernay, IPOL 2017 [full] |
|---|---|---|---|
| Input | Chains of subpixel points | The image, by region growing | The gradient image |
| Candidates | Recursive split at the point farthest from a **circle** through both ends | Every partition of a chain of rectangles, at most 10 parts | — |
| Choice | Greedy merging under a statistical test | Lowest number of false alarms (NFA) over the whole contour | — |
| Neighbours meet | No. Each piece is refitted freely to its own points | Yes. Consecutive pieces share an end point by definition | — |
| Short pieces | Kept. Each becomes a line, or an ellipse if its curvature differs from 0 at 95% | Rejected with the contour if NFA > 1 | — |
| Evidence | 5 photographs and one synthetic scene. Counts of pieces, no error of position | 6 images, by eye. No numbers | Error over angle, phase and blur |

**Take**

1. **Split with circles, not chords.** At the same tolerance it leaves 39–45% of the pieces of
   Douglas–Peucker in four of Wenzel's five photographs and 69% in the fifth, and its breakpoints
   fall where the curvature changes. The circle has one free parameter, its height over the chord,
   fitted in L1. This replaces the first step only.
2. **A cost per piece that comes from noise.** Both papers replace a fixed tolerance:
   - *Wenzel:* merge when the variance after merging passes an F test against the one before, and
     when the parameter covariance does not grow by more than a bound. Then line against ellipse by
     `Ω + 2U`, with `Ω` the weighted squared residuals and `U` the number of parameters.
   - *Rajaei:* a contour of `f` pieces, `g` of them circular and `h` elliptical, in `N` pixels, has
     `NFA = 6^f · N^(f + (3 + g + 3h)/2) · k^l / l!`, with `k` the summed orientation error over `l` pixels.
     So one more line costs `ln 6 + ln N`, and an arc `½ ln N` more. In 5 MP that is 17 and
     25, against 2 and 3 for the parameters in `Ω/2 + U`. Try both scales on the dev labels.
3. **Shared end points belong in the model.** Only Rajaei has them, and there they also make the
   count of parameters right: a line adds one point, an arc one point and a curvature.
4. **Every point stays in some piece.** Neither paper drops a short span inside an accepted contour.
   Return it with a reason.
5. **Link subpixel points directly.** IPOL links each point to the nearest one ahead and the nearest
   one behind in the 5×5 pixels around it, if the gradients agree within 90° and the bright side stays
   the same. Each point has at most one link each way, so there is no thinning and no Y. Hysteresis
   then runs along the chain. Its result depends on the order of the scan, which the authors
   leave open; requiring both ends to agree, as `ContourGraph::chains` does, avoids that.

**Watch**

- **Neither paper uses dynamic programming.** One is greedy, the other enumerates. The exact
  version for lines and arcs is Horng & Li 2001 [record], and Tortorella et al. 2008 [abstract]. Both are
  closed access. With `m` candidate breakpoints it needs `m²/2` fits, so candidates come from step 1, not
  from every point.
- **Residuals of neighbouring points are correlated**, because smoothing spreads the noise. By our
  reasoning the F test then splits too often. Wenzel measures 0.1 px for an edge point and merges with 0.3 px, without a
  derivation.
- **Sharp corners** leave an extra short piece in Wenzel's result, and smoothing rounds a corner in
  IPOL's. A corner is better placed at the crossing of its two neighbours.
- **IPOL's position correction is in use already**: `edge2d.rs` interpolates along an axis, which
  removes errors of up to ¼ px at oblique angles.
- **Two edges a few pixels apart shift each other** once smoothed (IPOL, figure 14). No
  segmentation repairs that.
- Rajaei's NFA needs the image gradient. Points alone do not carry its null model.

**Licence:** IPOL's code is AGPL-3.0-or-later.

- Wenzel, Förstner, *Finding Poly-Curves of Straight Line and Ellipse Segments in Images*, TR-IGG-P-2013-02: <https://www.ipb.uni-bonn.de/pdfs/Wenzel2013Finding.pdf>
- Rajaei, von Gioi, *A Contrario Elliptical Arc, Circular Arc and Line Segment Detection*, VISAPP 2020: <https://www.scitepress.org/Papers/2020/91720/91720.pdf>
- von Gioi, Randall, *A Sub-Pixel Edge Detector*, IPOL 2017: <https://www.ipol.im/pub/art/2017/216/>
- Horng, Li, *Pattern Recognition Letters* 22, 2001: <https://doi.org/10.1016/S0167-8655(00)00104-5>
- Tortorella, Patraccone, Molinara, ICPR 2008: <https://doi.org/10.1109/ICPR.2008.4761177>
