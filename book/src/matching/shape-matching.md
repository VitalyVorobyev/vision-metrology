# Shape-Based Object Detection

`vision_metrology::matching` finds taught object templates anywhere in an image under **translation,
full 360° rotation, and uniform scale**, remaining robust to partial occlusion, heavy background clutter,
and dramatic monotonic illumination changes.

<figure>
  <img src="../assets/showcase-shape-matching.png" alt="Pads of a Raspberry Pi Pico 2 board, with a cross on the one that was missed" width="640" />
  <figcaption>The cyan rectangle teaches one pad. A score cutoff of 0.65, chosen on this photo, finds 42 of the 43 labelled pads within 5 px, the taught one included, and nothing else. Green dots are the model at each pose, amber crosses the positions, and the rose cross is the pad that was missed. The labels are approximate, so the places are checked to 2 px.</figcaption>
</figure>

## Illumination-Invariant Direction Similarity

Instead of matching raw grayscale intensities (which fail under linear gain/offset drift or uneven
lighting), a `ShapeModel` holds high-contrast edgels of the taught part at several pyramid levels, and stores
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
     when the contrast changes sign along the outline. A model taught from CAD polylines
     (`ShapeModel::from_polylines`) knows no polarity, so search with it under `IgnoreLocal` or
     `IgnoreGlobal`.

## Coarse-to-Fine Search, Greediness & Refinement

The search runs from coarse to fine:

1. **Top-level coarse sweep:** scans the coarsest pyramid level (`Pyramid` 2×2 box mean) at angular
   step $\Delta\theta \approx 1 / r_{\max}$, which moves the outermost model
   point by about one pixel. Early termination (**greediness**) aborts partial sums once remaining points cannot possibly clear `min_score`.
2. **Hierarchical descent & greedy NMS:** candidates track down through finer pyramid levels using
   `level_to_base` / `base_to_level`, resolving overlapping detections by `max_overlap`.
3. **Subpixel pose refinement (`Refinement`):** `SingleFit` (default) aligns up to 256 model points
   with the scene edges in one or two passes. `LeastSquares` continues with every model point; it is slower and
   more accurate in clutter. `None` returns the grid pose. The
   [Performance & Accuracy Report](/vision-metrology/performance/) compares their accuracy.

> **Wrap caveat on `angle_range`:** search ranges are **not** modulo-wrapped internally. To search
> `[170°, 190°]`, pass `(2.967, 3.316)` (ascending radians), not `(2.967, -2.967)`. Output match
> angles (`ShapeMatch::angle()`) are wrapped into $(-\pi, \pi]$.

## Estimate-Then-Verify Scale Invariance (`scale`)

`scale` is [experimental](https://docs.rs/vision-metrology/latest/vision_metrology/#experimental): it may change in any minor release.

The time of a search grows with the width of its scale range. When the scale is unknown but the part can
be located roughly, `vision_metrology::scale::find_scale_invariant` estimates the scale first and then
searches a narrow range around it:

1. Estimate the scale. `estimate_scale_moments` segments the part inside a region and compares its size
   with the model's; it needs a part that separates cleanly from the background.
   `estimate_scale_logpolar` needs only an approximate centre, and correlates log-polar images.
2. Verify with a `ShapeMatcher::find` search around the estimate.

Both estimators take `u8` images.
