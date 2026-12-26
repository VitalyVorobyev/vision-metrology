# Subpixel 1-D & 2-D Edges

Subpixel edge detection is the measurement frontend of industrial metrology. A 1-D or 2-D edge
detector locates intensity transitions to a fraction of a pixel, also in the presence of noise and blur.

## 1-D Derivative Peaks (`Edge1DDetector`)

Given a 1-D profile $s[i]$, `Edge1DDetector` smooths and differentiates according to
`Derivative1D`:

- **`Derivative1D::DerivativeOfGaussian`** (default): convolves $s$ directly with the continuous first derivative of a Gaussian kernel (`radius = ceil(3 * sigma)`):

$$G'_\sigma(x) = -\frac{x}{\sqrt{2\pi}\,\sigma^3} \exp\!\left(-\frac{x^2}{2\sigma^2}\right)$$

  For an ideal step edge blurred by Gaussian optics of width $\sigma_{\text{opt}}$, $s * G'_\sigma$ is a pure Gaussian bell of variance $\sigma^2 + \sigma_{\text{opt}}^2$, whose extremum coincides unbiasedly with the step location.
- **`Derivative1D::SmoothThenCentral { radius }`**: smooths in `f64` with a truncated Gaussian of half-width `radius`, then computes central differences $\frac{1}{2}(y[i+1] - y[i-1])$. Because every accumulation runs in `f64`, results stay tight against `float64` numerical references even on low-curvature broad edges.

After locating strict local extrema $g_0 = g[i_0]$ above `pos_thresh` (rising) or below `-neg_thresh`
(falling), `SubpixRefine` computes the fractional offset $\delta \in [-0.5, +0.5]$ so $x = i_0 + \delta$:

| Mode | Subpixel Offset Formula | Best Use |
| --- | --- | --- |
| `SubpixRefine::None` | $\delta = 0$ | Integer-index debugging |
| `SubpixRefine::Parabolic3` | $\delta = \dfrac{g_{-1} - g_{+1}}{2\,(g_{-1} - 2g_0 + g_{+1})}$ | General high-speed localization |
| `SubpixRefine::Gaussian3` | Fit a parabola to $\ln |g_{-1}|, \ln |g_0|, \ln |g_{+1}|$ (falls back to `Parabolic3` if signs differ) | Exact zero-bias fit to Gaussian DoG lobes |
| `SubpixRefine::Centroid` | Centroid of the edge's own response over $\pm \text{radius}$ samples, up to the first change of sign | Wide steps, and bars wider than about 5 response σ. Narrow bars read too wide |

Note that `Edge1DConfig::default()` sets thresholds to `0.0`, which keeps every extremum above the
rounding of `f32`: the response to a step of 4 `f32` steps of the values under the kernel.
Production pipelines configure `pos_thresh` / `neg_thresh` for their contrast range. For the two
sides of a bar or a stripe, use `Caliper::measure_pairs` or `LaserExtractor`.

## Half-Contrast Level Crossings (`LevelCrossing1D`)

Derivative peaks align with the **maximum slope** of a transition, which agrees with the true
boundary on symmetric steps. On asymmetric transitions — such as heavily saturated rims, thin backlit
webs, or one-sided glare — the derivative peak shifts slightly toward the sharper side.
`LevelCrossing1D` offers two alternatives. `crossings` finds every crossing of a level you give.
`half_contrast` starts from a seed position, takes the median level on each side of it,
$L_{\text{left}}$ and $L_{\text{right}}$, and finds the crossing of their midpoint nearest the seed:

$$L_{\text{half}} = \frac{L_{\text{left}} + L_{\text{right}}}{2}, \qquad x_{\text{cross}} = i + \frac{L_{\text{half}} - s[i]}{s[i+1] - s[i]}$$

Calipers offer both: `Locate::GradientPeak` and `Locate::HalfContrast`.

## 2-D Subpixel Edgels (`Edge2DDetector`)

`Edge2DDetector` extracts 1-pixel-thin, subpixel-refined 2-D `Edgel` primitives (`p`, unit normal `n`
pointing dark-to-bright, gradient `strength`, and grid `idx`):

1. **Optional pre-smoothing (`SmoothKind`):** `Binomial3` applies a separable $[1, 2, 1] / 4$ pass
   to damp high-frequency pixel noise before differentiation, or `SmoothKind::None` leaves input untouched.
2. **Dense $3 \times 3$ Scharr gradient:** computes $(g_x, g_y)$ and gradient magnitude $|\nabla I| = \sqrt{g_x^2 + g_y^2}$
   with superior rotational isotropy compared to Sobel $3 \times 3$. The kernel is not normalized: a sharp
   step of height $h$ along a row or a column has $|\nabla I| = 16h$, or $12h$ after `Binomial3`; at 45° it
   has $18.4h$ or $12.8h$. `strength` and the thresholds below
   are in these units.
3. **Axis-aligned non-maximum suppression (NMS):** compares $|\nabla I|$ along whichever cardinal axis
   lies closest to $\nabla I$ (`x` when $|g_x| > |g_y|$, `y` when $|g_y| > |g_x|$), keeping one
   candidate per scan crossing. Within about 10° of a diagonal noise decides which axis that is, and two
   neighbours can suppress each other. There a peak along the other axis stays where it closes a gap.
4. **Hysteresis thresholding (`Hysteresis`):** `Hysteresis::Auto` seeds chains at `0.2 * max_nms` and
   extends along `0.1 * max_nms` (great for exploratory scenes); `Hysteresis::Manual { low, high }`
   pins fixed thresholds across production frame sequences so global intensity outliers cannot shift
   the weak/strong gate.
5. **Subpixel refinement (`Subpix2D::ParabolicAlongNormal`):** fits a parabola through the pre-suppression
   magnitudes along the chosen comparison axis and displaces the edgel along unit normal $\mathbf{n}$
   by at most $0.5\text{ px}$ to intersect the gradient ridge.

For dense orientation fields without thresholding or thinning (such as gradient-based matching), use
`DirectionField`.

## Choosing Pre-Smoothing vs Bias & Variance

| Noise Level ($\sigma_{\text{noise}}$) | Recommended Pre-Smooth | Effect on Localization |
| --- | --- | --- |
| Clean optics ($\le 2\text{ DN}$) | `SmoothKind::None` or `Binomial3` | Sharpest corners, near-zero bias |
| Typical industrial CMOS ($3\text{–}8\text{ DN}$) | `Edge2DConfig::default()` (`Binomial3`) | Suppresses isolated spurious edgels cleanly |
| Heavy texture / low SNR | Separable `gaussian` ($\sigma = 0.8\text{–}1.5$) + `SmoothKind::None` | Trades slight corner rounding for smooth normals |

## NFA Line Segment Detection (`LsdDetector`)

For straight geometric segments directly from the gradient field, without building a contour graph, `lsd::LsdDetector` groups orientation-consistent gradient support and validates each rectangle via Helmholtz a-contrario NFA testing:

<figure>
  <img src="../assets/showcase-lsd.png" alt="Seven straight edges of an Arduino Uno board, covered by segments except for some gaps" width="640" />
  <figcaption>Seven straight edges that were read from the photo without looking at the segments. <code>LsdDetector</code> at full resolution, with segments of 10 px or more, covers 81% of them within 1.5 px (green), 63% of the worst and 98% of the best, and lies 0.21 px off on average, checked to 0.5 px. Rose is not covered. The photo has 1124 segments, most of them on traces and print.</figcaption>
</figure>
