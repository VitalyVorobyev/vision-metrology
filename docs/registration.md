# Masked translation registration

`corr::TranslationEstimator` estimates the motion of image content between two views.
If a point is `p` in the previous image, its predicted current position is
`p + result.shift`. Coordinates refer to pixel centres; integer coordinates are pixel
centres, with no half-pixel offset added by the caller.
Coordinates are local to the supplied views. If crop origins differ, full-image content
motion is `shift + current_crop_origin - previous_crop_origin`.

```rust
use vision_metrology::corr::{TranslationConfig, TranslationEstimator, TranslationStatus};
use vision_metrology::Image;

let previous = Image::new_fill(64, 48, 0u8);
let current = Image::new_fill(64, 48, 0u8);
let valid = Image::new_fill(64, 48, 1u8);
let mut estimator = TranslationEstimator::new();
let result = estimator.estimate(
    &previous.as_view(), &current.as_view(),
    Some(&valid.as_view()), Some(&valid.as_view()),
    None, &TranslationConfig::default(),
)?;
if result.status == TranslationStatus::Accepted {
    let motion = result.shift.expect("accepted estimates have a shift");
    println!("content motion: {motion:?}, residual {:?}", result.residual_rms);
}
# Ok::<(), vision_metrology::Error>(())
```

The estimator accepts `u8`, `u16` and `f32` without quantization. Two inputs to one call
share a pixel type, but can have different dimensions or strides. Each optional `u8`
mask has its own image's dimensions; zero means excluded and nonzero means valid.
An absent mask makes the entire image valid. Non-finite unmasked f32 pixels are errors;
excluded values are never evidence.

## Search and refinement

The optional prediction centers the search; it is a displacement, not a position.
The default search extends 12 full-resolution pixels in each direction around zero.
Up to three levels of 2× box-mean reduction initialize a bounded integer ZNCC search.
Every reduced cell requires all four source pixels to be valid; odd trailing rows or
columns are dropped. A level without usable evidence falls back to a finer search.
The competing-peak margin is the minimum margin over the searched levels, so an alias
at a coarse level remains visible after local fine-level refinement. This checks
searched alternatives, not every possible translation in the image.

Robust Gauss–Newton estimates translation, gain and offset together. Intensities are
standardized for numerical conditioning; the reported photometric model is restored to
input units:

`previous(x) ≈ gain * current(x + shift) + offset`.

Huber weights limit isolated photometric outliers. The current image is read with four-point
Lagrange weights along each axis, and the slopes that weight the equations are Scharr slopes of
the *previous* image. Slopes of the resampled image would share its noise, which interpolation
smooths least at whole pixels, and that pulls the shift towards half pixels.

Every pixel that a slope or a sample reads must be valid and in the image; there is no border
fill in the evidence. So the outer pixel ring of the previous image and the outer two of the
current one hold no evidence, and a mask excludes the pixels next to it too. Where a mask leaves
no room for four points, but does for two, the pixel is read with linear interpolation: without
these pixels, scattered dead pixels would leave little evidence. With 1% of dead pixels the
[error](evidence/reduced-photographs.md#masked-registration-before-and-after) hardly grows, with 10%
it doubles.

**With 15% or more dead pixels small images can return `InsufficientSupport`**, because hardly any pixel has a whole valid
neighbourhood: at 20% nearly all images of 96 px do. The better remedy is to fill each dead pixel with
the mean of its valid neighbours in the 3×3 block, and to leave it out of the mask. On drawn textures that registered every image with
up to 30% of dead pixels, to 0.01 px in the median. Where they have to stay excluded, `min_support` of 100 in place of 400 accepts all
at 20%, to 0.02 to 0.05 px. At 30% it does not help
([numbers](evidence/registration.md#many-dead-pixels)). Neither is for large areas that are not valid.

Each refinement freezes its observations at the start: the valid previous pixels whose
current-image taps stay valid for every shift within ±½ px of the seed, and how each is read. The
set is re-frozen only if the shift leaves that window, so taps entering or leaving validity cannot
make the solve chatter. The Huber scale is estimated at the seed and once after the first step,
then fixed. Convergence tests the translation step alone, against a tolerance of 0.005 px, within
30 iterations by default.

Illumination filtering and mask construction are caller choices. In a moving-camera
application, exclude stationary foreground structures and their shadows. Smooth
camera-fixed lighting can still bias raw-intensity registration; an appropriately
masked band-pass is useful when substrate texture must be separated from that lighting.
The estimator does not choose or learn such preprocessing.

## Interpreting the result

Use a shift as a fixture only when `status` is `Accepted`. Invalid configuration and
input shapes are errors; inability to register an image is a typed result:

| Status | Meaning |
|---|---|
| `InsufficientSupport` | Too few jointly visible pixels |
| `LowTexture` | Photometry or the translation Hessian cannot constrain the motion |
| `LowScore` | The best ZNCC is below `min_score` |
| `Ambiguous` | Another searched peak is nearly as good |
| `SearchBoundary` | The optimum reaches the configured search extent |
| `RefinementFailed` | Refinement cannot produce a finite converged solution within its budget |
| `ModelMismatch` | Independently refined regions disagree beyond the configured limit |

Failed results can retain a diagnostic shift. That value is not an accepted measurement.
RMS and maximum photometric residuals are in previous-image pixel units. The covariance
`[xx, xy, yy]` is in px², from the equations of the fit with gain and offset eliminated, the slopes
of both images and the residual variance. It is large in a direction in which the images show
nothing but noise, so compare it with a limit of your own: `Accepted` does not. It does not include model bias, mask errors, repeated
patterns or accumulated sequence drift, and is not a manufacturing tolerance.

The covariance is that of the noise alone. Two cases make it too small:
- **Images with hardly any noise:** only the bias of interpolation is left, and the covariance is near zero.
- **Scattered dead pixels:** with 5% of them the errors are 1.1 to 1.7 times the stated deviation, and 3 times on fine texture, because
  the pixels beside them are read with linear interpolation.

**Without noise, a small shift can be reported as no shift**, or as the next whole pixel, with the status `Accepted` and a stated deviation of a few
thousandths of a pixel. Rounding to whole grey levels makes most pixels of the two images equal. The fainter and smoother the texture, the larger the
shifts that are lost: up to 0.1 px at a contrast with a standard deviation of 20 grey levels, 0.25 px at 10 and 0.4 px at 5. The pixel type does not
matter, only the number of grey levels that the texture covers. Noise of half a grey level or more in both images prevents it, and a camera has that;
a drawn, averaged or strongly smoothed image may not.

The regional check refines four image quadrants where sufficient two-dimensional
texture exists; `regions` reports how many succeeded. With at least two, every pair of
regional shifts is compared by a covariance-normalized test,
`χ² = dᵀ (C_i + C_j + b² I)⁻¹ d`, where `d` is the shift difference, `C_i` and `C_j` the
regional covariances and `b` the configured model-bias floor. The largest χ² is
`region_chi2`; above `RegionCheck::max_chi2` the result is `ModelMismatch`.
`region_error` is the largest pairwise shift distance in px, for diagnosis. Both are
absent with fewer than two usable regions or when `region_check` is `None`.

| `RegionCheck` field | Default | Meaning |
|---|---|---|
| `max_chi2` | 13.8 | largest accepted χ²; the 99.9% quantile of χ² with 2 degrees of freedom |
| `bias_floor_px` | 0.1 | model bias added in quadrature to each component, px |

The covariance assumes independent residuals; the floor carries what it does not:
interpolation bias and the noise correlation a caller's band-pass introduces. With
negligible noise the test tolerates about `bias_floor_px · sqrt(2 · max_chi2)` of
disagreement between two quadrants; noisy pairs are allowed proportionally more. The
default floor is a tolerance, not a calibration: 0.06 px is the smallest floor with at
most 1% false rejects of true translations on a synthetic DoG-band texture under read
noise and on HPatches development self-pairs, and real strips' quadrants disagree by
more than noise, so the default tolerates more (0.1 px). A smaller floor rejects more model error at the
cost of coverage; an observable
rotation of a 320×97 strip is rejected at either. [performance.md](performance.md) has
the numbers for both.

**The regional check may refuse pairs that version 0.5.0 accepted, and the order of the two images matters.** On four private sequences 470 of 1428
pairs are accepted, and were 553. In the worst of them one quadrant really moves differently, and the
pull towards half pixels hid it. With the two images exchanged 593 are accepted, because the slopes come from the other image
([evidence](evidence/registration.md#real-data-masked-translation)). Acceptance with an unavailable regional check does not certify a
translation-only scene, and there is no estimate of rotation or deformation in this
operator.

The estimator owns reusable scratch. Its first call prepares capacity; changing sizes,
pyramid configuration or search capacity can grow it. At unchanged sizes and
configuration, subsequent native calls allocate nothing, even when mask contents change.
Filtering, image I/O, sequence bookkeeping and caller outputs are outside that contract.

## Python

```python
import numpy as np
import vision_metrology as vm

previous = np.zeros((48, 64), dtype=np.float32)
current = previous.copy()
valid = np.ones(previous.shape, dtype=np.uint8)
estimator = vm.TranslationEstimator(vm.TranslationConfig())
result = estimator.estimate(previous, current,
                            previous_mask=valid, current_mask=valid)
if result.status == "accepted":
    dx, dy = result.shift
```

`vm.RegionCheck(max_chi2=..., bias_floor_px=...)` configures the regional test, and
`TranslationConfig(region_check=None)` disables it; results carry `region_chi2`.
Python accepts matching `uint8`, `uint16` or `float32` images and `uint8` masks, in any
memory layout and byte order. Configuration is captured as a copy at construction. The usual
numpy-to-image conversion copies inputs; only the native numerical scratch has the
allocation-free guarantee. Python status names are the Rust names in snake case.
