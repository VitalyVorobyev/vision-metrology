# Shape-Based Object Detection

`vision_metrology::matching` finds taught object templates anywhere in an image under **translation,
full 360° rotation, and uniform scale**, remaining robust to partial occlusion, heavy background clutter,
and dramatic monotonic illumination changes.

<figure>
  <img src="../assets/showcase-shape-matching.png" alt="Castellated pads located on a Raspberry Pi Pico 2 board" width="640" />
  <figcaption>The cyan rectangle teaches one pad. A score threshold of 0.65 finds all 43 labelled pads in this photograph, including the teaching location. Green dots are the model at each pose, amber crosses the positions.</figcaption>
</figure>

## Illumination-Invariant Direction Similarity

Instead of matching raw grayscale intensities (which fail under linear gain/offset drift or uneven
lighting), `ShapeModelBuilder` extracts high-contrast model edgels across pyramid levels and stores
their **unit gradient direction vectors** $\mathbf{d}_i = (\cos\phi_i, \sin\phi_i)$.

When scoring a candidate scene pose $(x, y, \theta, s)$, model directions rotate by $\theta$ and are
compared against the pre-normalized scene gradient field $\mathbf{g}(\mathbf{p}'_i)$ at transformed
coordinates $\mathbf{p}'_i$:

$$\text{score} = \frac{1}{N}\sum_{i=1}^{N} \text{pol}\!\Bigl(\langle R(\theta)\mathbf{d}_i,\; \mathbf{g}(\mathbf{p}'_i) \rangle\Bigr)$$

Key mathematical properties of this normalized dot product (after Steger, DAGM 2001):

1. **Brightness invariance:** dividing each gradient vector $\nabla I$ by $|\nabla I|$ cancels any
   monotonic intensity scaling or global offset automatically.
2. **Direct occlusion interpretation:** low-gradient pixels in the scene (missing/occluded part area)
   contribute `0` rather than a negative penalty, while the denominator stays fixed at $N$. A $25\%$
   occluded part cleanly scores $\approx 0.75$.
3. **Polarity modes (`Polarity`):**
   - `Polarity::Match`: $\langle \mathbf{d}', \mathbf{g} \rangle$ — dark-to-bright transitions must keep
     the taught sign (default for image-taught models).
   - `Polarity::IgnoreGlobal`: $|\frac{1}{N}\sum \langle \mathbf{d}', \mathbf{g} \rangle|$ — allows
     uniform contrast inversion (e.g., bright-field vs dark-field lighting).
   - `Polarity::IgnoreLocal`: $\frac{1}{N}\sum |\langle \mathbf{d}', \mathbf{g} \rangle|$ — essential
     when teaching models directly from CAD polylines (`ShapeModel::from_polylines`) where inside/outside
     intensity polarity is arbitrary.

## Coarse-to-Fine Search, Greediness & Refinement

To search full $360^\circ$ across megapixel frames within a few milliseconds:

1. **Top-level coarse sweep:** scans the coarsest pyramid level (`Pyramid` 2×2 box mean) at angular
   step $\Delta\theta \approx \text{atan2}(1, r_{\max})$. Early termination (**greediness**) aborts partial
   sums once remaining points cannot possibly clear `min_score`.
2. **Hierarchical descent & greedy NMS:** candidates track down through finer pyramid levels using
   `level_to_base` / `base_to_level`, resolving overlapping detections by `max_overlap`.
3. **Subpixel pose refinement (`Refinement`):** quadratic or least-squares gradient-aligned polish on
   level 0 recovers pose repeatability to `< 0.02 px` in translation and `< 0.05°` in rotation.

> **Wrap caveat on `angle_range`:** search ranges are **not** modulo-wrapped internally. To search
> `[170°, 190°]`, pass `(2.967, 3.316)` (ascending radians), not `(2.967, -2.967)`. Output match
> angles (`ShapeMatch::angle()`) are wrapped into $(-\pi, \pi]$.

## Estimate-Then-Verify Scale Invariance (`scale`)

Scanning an extra 15-step scale pyramid at full 360° multiplies search time several fold. Whenever parts
appear in consistent scale groups, `vision_metrology::scale::find_scale_invariant` uses a 2×+ faster
two-stage pipeline:
1. Estimate candidate scale(s) via connected blob area moments (`estimate_scale_moments`) or log-polar
   ZNCC correlation (`estimate_scale_logpolar`).
2. Verify with a tight `ShapeMatcher::find` search around the predicted scale hint.
