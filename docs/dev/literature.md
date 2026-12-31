# Literature

What is known outside this repository about each operator, and what to take from it. Searched on
2026-12-31. A few searches per topic cannot prove that something does not exist.

- **[By topic](#by-topic)**: what the library uses, how good that is, and the better alternative.
- **Three repairs**, from the papers behind them: [lines and arcs](#lines-and-arcs-from-a-contour),
  [the laser stripe](#a-laser-stripe-as-one-path), [registration bias](#registration-without-phase-bias).
- **[Unexplored](#unexplored)**: what has not been tried here.

Each reference says how much of it was read: **[full]** the whole text, **[part]** the passages
used here, **[abstract]** the abstract or landing page, **[record]** only a catalogue record.
Code under a copyleft licence is never ported: write from the paper. Patent status is what Google
Patents shows, which it calls an assumption; no claims were read.

## By topic

*Current* means that no better classical method was found, *dated* that one exists, and *behind* that
it would remove a known defect.

### Edges, contours and fits

| Topic | Here | Verdict | Better alternative, and what it gains |
|---|---|---|---|
| 2-D edges | [`edge2d.rs`](../../crates/vm-primitives/src/edge/edge2d.rs): binomial, Scharr, parabola along an axis | Current for position, dated for scale and thresholds | A Gaussian of chosen σ, and thresholds from the noise [E1]. One bright reflection now sets the limits of the whole frame. No figure found |
| 1-D edges | [`edge1d.rs`](../../crates/vm-primitives/src/edge/edge1d.rs): derivative of Gaussian, three peak fits | Current | Fit of an erf or of partial areas [E2, E3], as an option. Compared only by a preprint that favours its own method |
| Lines and arcs | [`contour`](../../crates/vision-metrology/src/contour): all pieces together, by dynamic programming ([ADR-0030](adr/0030-lines-and-arcs-chosen-together.md)) | Current on given points | [Linking of subpixel points](#lines-and-arcs-from-a-contour), item 5. On the board photo most of what the pieces miss has no edge point |
| Line segments | [`lsd`](../../crates/vision-metrology/src/lsd): LSD 2010 | Dated, still competitive | ELSED [E4]: faster, and it jumps gaps. Learned detectors [E5] are out of scope |
| Calipers | [`measure`](../../crates/vision-metrology/src/measure) | Current | σ of each edge from the noise, compared with the bound on edge location [E6] |
| Fits | [`fit`](../../crates/vision-metrology/src/fit): algebraic start, geometric refinement, covariance | Current | Covariance for correlated points. Hyper-accurate algebraic fits differ from it very little [E7, E8] |
| Two-wall and single-edge tracking | [`numeric/minpath.rs`](../../crates/vision-metrology/src/measure/numeric/minpath.rs): exact path with max-marginals | Current, given a prior | Paths that penalise curvature [E9]: smoother through gaps. No figure found |

- **[E1]** von Gioi, Randall, *Unsupervised Smooth Contour Detection*, IPOL 2016 [abstract]; code AGPL-3.0: <https://www.ipol.im/pub/art/2016/175/>
- **[E2]** Trujillo-Pino et al., *Accurate subpixel edge location based on partial area effect*, 2013 [record]: <https://doi.org/10.1016/j.imavis.2012.10.005>
- **[E3]** Yang et al., *Converted Intensity Summation*, preprint 2025 [part]: <https://arxiv.org/abs/2502.16502>
- **[E4]** Suárez et al., *ELSED*, 2021 [abstract]; code Apache-2.0: <https://arxiv.org/abs/2108.03144>
- **[E5]** Pautrat et al., *DeepLSD*, CVPR 2023 [part]: <https://arxiv.org/abs/2212.07766>. Review of nine detectors, IPOL 2024 [abstract]: <https://www.ipol.im/pub/art/2024/481/>
- **[E6]** Kakarala, Hero, *On achievable accuracy in edge localization*, 1992 [record]: <https://doi.org/10.1109/34.142913>
- **[E7]** Kanatani, Rangarajan, *Hyper least squares fitting of circles and ellipses*, 2011 [part]: <https://iim.cs.tut.ac.jp/member/kanatani/papers/csdellipse3.pdf>
- **[E8]** Szpak et al., *Guaranteed ellipse fitting with a confidence region*, 2015 [part]: <https://zygmuntszpak.github.io/assets/pages/publications/ellipsefit_journal.pdf>
- **[E9]** Chen et al., *Finsler elastica minimal paths*, 2016 [abstract]: <https://arxiv.org/abs/1612.00343>

### Matching and registration

| Topic | Here | Verdict | Better alternative, and what it gains |
|---|---|---|---|
| Shape matching | [`matching`](../../crates/vision-metrology/src/matching): gradient orientation, pyramid, least squares | Current for rigid parts. The method's author reports 1/22 px and 1/100° on a real part [M1] | Quantised, spread orientations [M2] for a faster coarse search. Not measured here. Deformable models [M3] are patented |
| Scale | [`scale`](../../crates/vision-metrology/src/scale): estimate, then verify | Dated | First the known defect of `resample_at` ([backlog](backlog.md)). Then masked Fourier–Mellin [M4] |
| Correlation search | [`corr/template.rs`](../../crates/vision-metrology/src/corr/template.rs): pyramid and beam | Dated | Bounded correlation [M5], which returns the result of the full search |
| Displacement | [`corr/subpixel.rs`](../../crates/vision-metrology/src/corr/subpixel.rs): inverse-compositional, 4-point weights | Current | A better interpolant, [below](#registration-without-phase-bias) |
| Translation, similarity | [`corr/translation`](../../crates/vision-metrology/src/corr/translation), [`corr/similarity`](../../crates/vision-metrology/src/corr/similarity): forward, bilinear | **Behind** | [Below](#registration-without-phase-bias) |
| Rig pose | [`metric/rig`](../../crates/vision-metrology/src/metric/rig): Huber, then Tukey, smoother | Current for open chains | Pose graph with loops [M6], and covariance of correlated poses [M7]. Neither has a consumer |
| Mosaic | [`metric/mosaic.rs`](../../crates/vision-metrology/src/metric/mosaic.rs): nearest camera | Current for measuring | Gain compensation [M8], for looking |

`ShapeMatch` has no covariance, so the uncertainty of the fixture is missing from every dimension
measured in it. The bound to compare one with is in [M9].

- **[M1]** Steger, *Occlusion, clutter, and illumination invariant object recognition*, 2002 [part]: <https://www.isprs.org/proceedings/XXXIV/part3/papers/paper006.pdf>
- **[M2]** Hinterstoisser et al., *Gradient response maps*, PAMI 2012 [record]: <https://doi.org/10.1109/TPAMI.2011.206>. A BSD-2 implementation to compare with: <https://github.com/meiqua/shape_based_matching>
- **[M3]** Hofhauser, Steger, Navab, 2008 [record]: <https://doi.org/10.1007/978-3-540-89639-5_4>. **US 8260059 is active to 2031-07-06**: <https://patents.google.com/patent/US8260059B2/en>. Expired: rigid shape matching [US 7062093](https://patents.google.com/patent/US7062093B2/en) and component matching [US 7239929](https://patents.google.com/patent/US7239929B2/en), both in 2024
- **[M4]** Padfield, *Masked object registration in the Fourier domain*, 2012 [record]: <https://doi.org/10.1109/TIP.2011.2181402>
- **[M5]** Mattoccia, Tombari, Di Stefano, *Enhanced bounded correlation*, 2008 [record]: <https://doi.org/10.1109/TIP.2008.919362>
- **[M6]** Rosen et al., *SE-Sync* [abstract]: <https://arxiv.org/abs/1612.07386>
- **[M7]** Mangelson et al. [abstract]: <https://arxiv.org/abs/1906.07795>
- **[M8]** Brown, Lowe, 2007 [record]: <https://doi.org/10.1007/s11263-006-0002-3>
- **[M9]** Robinson, Milanfar, *Fundamental performance limits in image registration*, 2004 [part]: <https://users.soe.ucsc.edu/~milanfar/publications/journal/MotionPerformanceFinal.pdf>. Pham et al., 2005 [part]: <https://user.it.uu.se/~crilu684/Documents/Pham2005.pdf>

### Laser, regions, surface and metric

| Topic | Here | Verdict | Better alternative, and what it gains |
|---|---|---|---|
| Stripe | [`laser`](../../crates/vision-metrology/src/laser): edge pairs, greedy tracker | **Behind** in telling a stripe from none | [Below](#a-laser-stripe-as-one-path). For the position, Steger's ridge centre [L1] has no clear gain. In one gauge study with four operators, the repeatability and reproducibility of a gap was 0.038 mm against 0.047 for a grey centroid with a guide on the gauge, and 0.063 against 0.054 without. It took 4 times as long, and the authors chose the centroid [L2] |
| Profiles | [`profile`](../../crates/vision-metrology/src/profile): step at the edge, correlated σ | Current. NIST also extrapolates a line from each side [L3] | Minimum-zone flatness: least squares can only overstate the zone |
| Regions | [`segment`](../../crates/vision-metrology/src/segment), [`morph`](../../crates/vm-primitives/src/morph) | Dated, in speed only | Labelling by blocks [L4]. No ratio verified |
| Surface | [`surface`](../../crates/vision-metrology/src/surface): mean and spread per pixel | Dated | One false-alarm limit for regions of the deviation map [L5]. Learned methods lead on public sets but stay under 60% AU-PRO on the set made to be hard [L6] |
| Thin lines | — | Waits for data ([roadmap](roadmap.md#waiting-for-something-outside-the-code)) | Path operators [L7] resemble the rejected candidate; code GPL-3.0 |
| Filters, shading | [`filter`](../../crates/vm-primitives/src/filter), [`prep`](../../crates/vm-primitives/src/prep) | Current | Shading from a series of images [L8]. A faster median by sorting networks is patented to 2042: [US 11756175](https://patents.google.com/patent/US11756175B2/en) |
| Calibration bridge | [`metric`](../../crates/vision-metrology/src/metric) | Current in geometry, behind in uncertainty | Covariance of the camera and the laser plane, carried into millimetres [L9] |

- **[L1]** Steger, *An unbiased detector of curvilinear structures*, 1998 [record]: <https://doi.org/10.1109/34.659930>; with Gaussian profiles, 2013 [record]: <https://doi.org/10.1016/j.cviu.2012.08.007>
- **[L2]** Paolini et al., *Evaluation of gap and flush inspection algorithms*, 2026 [part]: <https://www.mdpi.com/2410-390X/10/1/7>
- **[L3]** NIST, *Surface roughness and step height calibrations* [part]: <https://www.nist.gov/document/nistsurfcalibpdf>
- **[L4]** Bolelli et al., *Spaghetti labeling*, 2020 [record]: <https://doi.org/10.1109/TIP.2019.2946979>
- **[L5]** Davy et al., *Reducing anomaly detection in images to detection in noise*, 2018 [abstract]: <https://arxiv.org/abs/1904.11276>
- **[L6]** *The MVTec AD 2 dataset*, 2025 [part]: <https://arxiv.org/abs/2503.21622>
- **[L7]** Merveille et al., *RORPO*, IPOL 2017 [abstract]: <https://www.ipol.im/pub/art/2017/207/>
- **[L8]** Peng et al., *BaSiC*, 2017 [abstract]: <https://doi.org/10.1038/ncomms14836>
- **[L9]** Hagemann et al., *Inferring bias and uncertainty in camera calibration*, 2022 [abstract]: <https://arxiv.org/abs/2107.13484>

## Lines and arcs from a contour

For `segment_polyline` in [`contour/primitive.rs`](../../crates/vision-metrology/src/contour/primitive.rs).
It chooses all pieces together by dynamic programming, at a cost from the noise, and returns what no piece
describes ([ADR-0030](adr/0030-lines-and-arcs-chosen-together.md)).

**What the papers do**

| | Wenzel & Förstner 2013 [full] | Rajaei & von Gioi 2020 [full] | Canny/Devernay, IPOL 2017 [full] |
|---|---|---|---|
| Input | Chains of subpixel points | The image, by region growing | The gradient image |
| Candidates | Recursive split at the point farthest from a **circle** through both ends | Every partition of a chain of rectangles, at most 10 parts | — |
| Choice | Greedy merging under a statistical test | Lowest number of false alarms (NFA) over the whole contour | — |
| Neighbours meet | No. Each piece is refitted freely to its own points | Yes. Consecutive pieces share an end point by definition | — |
| Short pieces | Kept. Each becomes a line, or an ellipse if its curvature differs from 0 at 95% | Rejected with the contour if NFA > 1 | — |
| Evidence | 5 photographs and one synthetic scene. Counts of pieces, no error of position | 6 images, by eye. No numbers | Error over angle, phase and blur |

**Take.** Items 2 to 4 are in ADR-0030; its price per piece, 20 and 23, is near the 17 and 25 of Rajaei.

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

## A laser stripe as one path

For [`laser`](../../crates/vision-metrology/src/laser), which takes the edges of a lit target for a stripe
on lines that have none ([backlog](backlog.md)).

**What the papers do**

- **Zhou et al. 2020 [full, in Chinese].** Threshold the image by Otsu. Cluster the bright pixels by density
  and drop clusters under 200 px. In each cluster, find the shortest path from left to right,
  where a pixel is linked to the 3 nearest in the next column at a cost of distance × exp(−brightness).
- **Lezama et al. 2015 [full].** Take every pair of points as the axis of a thin rectangle, cut it into boxes,
  and count the boxes that hold a point. Accept the alignment if as many would occur by chance less than once
  in the image, given the local density of points.

**Neither has an absent state.** Zhou's threshold always finds something bright, so an image without a
stripe can return one, and the paper does not test that. Its error of 0.4 px is for one stripe with three
simulated disturbances, against the grey centroid of the undisturbed image, in whole pixels.
What it does show: with the candidates reduced first, the error inside the disturbance falls from
1.3–2.0 px to 0.4–0.8 and the time by 12 times, against a path over all pixels.

**Take**

1. **A path over the edge pairs of each line**, not over pixels. The pairs are the reduced candidates, and
   they keep the subpixel position.
2. **An absent state on every line**, from [ADR-0019](adr/0019-coupled-two-boundary-extraction.md). If a line of
   stripe earns `g` over an absent one, and entering and leaving cost `a` and `b`, a stripe of `L` lines
   is accepted only if `L·g > a + b`. So the least length is not a separate rule, and a strong
   short piece can still pass.
3. **Penalise the change of slope, not the slope.** `LayeredPath` cannot do that: its step cost is a sum
   over the grid dimensions, and "the next position follows the slope" couples two of them. With
   `K` pairs on a line, a path over (previous pair, this pair) costs `K³` per line and needs no grid.
4. **Count lines, not points, over a gap**, as Lezama counts boxes: a cluster counts once.
   Take the density of rivals as the larger of the two sides, so the border of a bright area does not
   look like a detection.
5. **Accept the strongest first, remove its pairs, test the next again.** This is Lezama's masking, and it is
   how reflections and second stripes separate.

**Watch**

- **A test against chance does not reject a target.** Lezama's null is points scattered at random. In its
  figure 11, an 8×8 grid of points gives an alignment for every row and column. The edges of a chessboard are such
  a grid, so an NFA of alignment would confirm them. Smoothness, support and the width and brightness of the
  pair have to separate them.
- **Its alignments are straight.** Slightly curved ones are missed (figure 12), and the search takes
  `N³·√N` steps.
- **Bridging is the danger.** Links across missing lines let slivers chain, so a bridge must cost
  by its length and by its change of slope.
- **Test the absence:** scenes without a stripe, with a chessboard, rings and a bright edge. Score
  false lines and lost lines apart. The best remedy stays outside: a second image without the laser, subtracted.

No paper was found that finds a laser stripe by a path with an absent state.

**Licence:** Lezama's code is AGPL-3.0-or-later. For Zhou none was found.

- Zhou, Meng, Jiang, Tang, *Centerline extraction of structured light stripe under complex interference*, Chinese Journal of Lasers 47(12), 2020: <https://www.researching.cn/ArticlePdf/m00001/2020/47/12/1204004.pdf>
- Lezama, Randall, Morel, von Gioi, *An unsupervised point alignment detection algorithm*, IPOL 2015: <https://www.ipol.im/pub/art/2015/126/article.pdf>

## Registration without phase bias

For [`corr/translation/refine.rs`](../../crates/vision-metrology/src/corr/translation/refine.rs) and
`corr/similarity/refine.rs`. Both step forward: value and slope come from the *current* image, by bilinear
interpolation.

**Two errors depend on the subpixel phase `f`, and each needs its own repair.**

| | From interpolation | From noise |
|---|---|---|
| Cause | The interpolant misses the true value between pixels | In a forward step the slope `b − a` and the value `a + f(b − a)` hold the same noise. Their covariance is `σ²(2f − 1)` per pixel |
| Shape | 0 at `f` = 0 and ½, largest near ¼ | 0 at ½, largest beside whole pixels |
| Grows with | Fine texture | Noise, and *smooth* texture, as the slopes get small |
| Repair | A better interpolant | Slopes from the *previous* image, which do not share the noise: the inverse-compositional step |
| Source | Schreier 2000 [abstract], Turner 2015 [full]. Turner finds it with a search that uses no slopes at all | Shao 2015 [abstract], confirmed by experiment in Baldi 2022 [abstract]. Su 2016 [abstract] has a formula for other interpolants. The covariance is our derivation |

The bias in the [backlog](backlog.md) grows with blur and nearly vanishes without noise, so it is the second
kind. A throwaway simulation agrees. It fits the shift, gain and offset by plain least squares, in a 96 px window with a
contrast of 20 grey levels. Each number is the largest mean error along the rows, over 12 images per phase, at the phases
0.05, 0.1, ¼, 0.4 and ½ along the rows and 0, 0.05, ¼ and ½ across them:

| Texture blur, noise | Forward, bilinear | Inverse, bilinear | Inverse, 4-point |
|---|---|---|---|
| 1 px, none | 0.001 px | 0.020 | 0.007 |
| 1 px, 3 grey levels | 0.034 | 0.021 | 0.008 |
| 1.5 px, 3 grey levels | 0.066 | 0.012 | 0.004 |
| 3 px, 3 grey levels | 0.162 | 0.007 | 0.006 |

With noise, the forward scheme is worst at 0.05, the phase nearest to a whole pixel, and still grows from there: 0.037,
0.072 and 0.178 px at 0.01. The bias of the inverse schemes at a blur of 1 px is worst at ¼.

**Take**

1. **Change both, and expect a price.** The inverse step alone removes the noise bias, but brings an interpolation bias
   that today's fit does not have. With 4-point weights 0.007 px of it remains on fine texture without noise, where
   today has 0.001. Measure each change on its own, and the case without noise too.
2. **Slope by a central difference or another odd operator**, which has no weight on its own pixel. This is our
   reading of Shao's condition that the operator be "chosen properly".
3. **Start with the 4-point weights of `displacement`.** If 0.007 px on fine texture is too much, take the
   fourth-order Keys kernel (6 taps) or a cubic B-spline. At features of 2–4 px Turner has at most 0.03 px for
   bilinear, 0.007 for that kernel and 0.003 for the spline, at 2.9 and 31.5 times the bilinear time.
4. **"Cubic" is not enough of a name.** Turner's bicubic and third-order Keys kernels have the *same* 0.03 px as
   bilinear. The 4-point weights did better in the simulation above; the phase sweep decides.
5. **Leave out every pixel whose taps or slope leave the image or the mask.** This is where Briand's gain
   comes from: 3.7 to 780 times less error with least squares, 1.4 to 22 with a robust cost. The support
   shrinks as the kernel widens.
6. **If the slope is smoothed, smooth both images alike.** In Briand, six slope operators differ little, except one that
   is worse. Central differences are slightly ahead up to 5 grey levels of noise, and behind from 20. The 3-tap
   Farid kernel beats the 5-tap at 20, and the 5-tap leads clearly only at 50.

**Watch**

- **Simulate the whole fit.** Without gain and offset, the forward scheme shows an error in the first row of the table that
  the library does not have: 0.01 px at whole rows, 0.03 at half rows.
- **No gain in speed.** Robust weights change with each step, so the normal matrix is rebuilt, in Briand too.
- **Gain and offset** are not in Briand's model. `corr/subpixel.rs` has the version with both.

**Not read:** Shao, Baldi and Schreier are closed or refuse automated access. Read Shao before the ADR relies on more than
the abstract.

**Licence:** Briand's code is BSD-2-Clause.

- Shao, Dai, He, *Noise robustness and parallel computation of the inverse compositional Gauss–Newton algorithm*, 2015: <https://doi.org/10.1016/j.optlaseng.2015.03.005>
- Baldi, Santucci, Bertolino, *Experimental assessment of noise robustness*, 2022, abstract as quoted by a search engine: <https://doi.org/10.1016/j.optlaseng.2022.107012>
- Schreier, Braasch, Sutton, *Systematic errors in digital image correlation caused by intensity interpolation*, 2000: <https://doi.org/10.1117/1.1314593>
- Turner, Reu, Crozier, *Evaluation of various interpolants available in DICe*, Sandia 2015: <https://www.osti.gov/servlets/purl/1170515>
- Briand, Facciolo, Sánchez, *Improvements of the inverse compositional algorithm*, IPOL 2018 [full]: <https://www.ipol.im/pub/art/2018/222/>
- Su, Zhang, Gao, Xu, *Noise-induced bias for convolution-based interpolation*, 2016 [abstract]: <https://doi.org/10.1364/OE.24.001175>

## Unexplored

Not tried here. A line is a question, not a plan. It says what is already known, and *Scope* marks what needs a
decision on scope first.

**Edges and shapes**
- Corners and junctions located directly in the image, with a covariance ([Field of Junctions](https://arxiv.org/abs/2011.13866) [abstract]).
  Known: `line_line_intersection` gives the corner of two fitted lines, and a contour's junction sits on an edge point.
- Correcting the bias of two edges a few pixels apart. Known: [its size](../evidence/edges-and-calipers.md), up to 3.4 px on bars of 2 and 3 px.
- Fitting a small hole to the pixels themselves, through blur and pixel area ([Chojnacki, Szpak](https://arxiv.org/abs/1807.06814) [abstract]).
  Known: how far a small round edge reads inside ([backlog](backlog.md#measurement)).
- Ellipses found in an image without a start ([ELSDc](https://github.com/potato34/ELSDc), AGPL-3.0; [AAMED](https://github.com/Li-Zhaoxi/AAMED), GPL-2.0) [abstract]. Scope.
  Known: lines and arcs, from contours.
- One uncertainty budget for a dimension: the definition of the edge, light, lens and scale. NPL carries the uncertainty through Canny by Monte Carlo ([MS 49](https://eprintspublications.npl.co.uk/9719/1/MS49.pdf) [part]).
  Known: the part from [the fit](../evidence/dimensions.md), and the error of [real lengths](../evidence/physical.md).

**Matching**
- The chance that a given match is false. Known: [how many are](../evidence/matching.md).
- Parts of several bodies that move against each other. The patent has expired.
- A comparison with other matchers on public images ([Gao et al.](https://arxiv.org/abs/2303.08438) [abstract]). They hold perspective, so a similarity matcher needs a subset.

**Laser and surface**
- The time profile of each pixel as the stripe passes, which corrects errors at edges and changes of reflectance ([Curless, Levoy](https://graphics.stanford.edu/papers/spacetime/) [abstract]). Needs dense steps.
- Merging several exposures of one stripe on shiny parts. Known: [what saturation does](../evidence/profiles.md), on synthetic images.
- Light polarisation against reflections between surfaces ([Clark et al.](https://doi.org/10.1016/S0262-8856(96)01126-2) [record]). Needs hardware.
- How near the stripe noise is to the limit that speckle sets ([Dorsch et al.](https://cris.fau.de/publications/110424204/) [abstract]).
  Known: the [scatter at two speckle contrasts](../evidence/profiles.md), on synthetic images.
- Photometric stereo for scratches, deflectometry for mirrors, fringe projection for height ([review](https://www.osti.gov/pages/servlets/purl/1469785) [abstract]). Scope.

**Metric**
- Telecentric and line-scan cameras ([Steger](https://doi.org/10.1007/s11263-016-0964-8) [record]).
  Known: tilted sensors are refused ([backlog](backlog.md#measurement)), and on [one laser head](../evidence/physical.md) leaving the tilt out cost nothing.
- Generic camera models. On four cameras [Schöps et al.](https://arxiv.org/abs/1912.02908) [part] have a median test error of 0.018–0.072 px, against 0.036–0.091 px for OpenCV's model.
