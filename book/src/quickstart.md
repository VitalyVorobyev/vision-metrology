# Quickstart

This chapter runs the same compact pipeline in **Rust** and **Python**:

1. Generate a synthetic grayscale image containing a dark disk on a bright background (or vice versa)
   with anti-aliased boundaries.
2. Smooth gently with a separable Gaussian filter.
3. Extract subpixel 2-D edgels (`Edge2DDetector`).
4. Fit a circle robustly (`fit_circle`) and verify subpixel center and radius accuracy.

<figure>
  <img src="figures/pixel-center.svg" alt="Pixel-center coordinate system showing pixel (0,0) centered at (0.0, 0.0) and cell extent [-0.5, +0.5]." width="460" />
  <figcaption>Pixel-center convention: integer coordinates sit at pixel centers, not top-left corners.</figcaption>
</figure>

## Rust

Add `vision-metrology` to your `Cargo.toml`:

```toml
[dependencies]
vision-metrology = "0.1"
```

Run smoothing, subpixel edge detection, and circle fitting:

```rust
use vision_metrology::prelude::*;
use vision_metrology::vm_primitives::edge::Hysteresis;
use vision_metrology::vm_primitives::filter::FilterWorkspace;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (w, h) = (128usize, 128usize);
    let (cx_true, cy_true, r_true) = (64.3_f32, 63.7_f32, 30.0_f32);

    // Anti-aliased disk centered at (64.3, 63.7) in pixel-center coordinates.
    let mut img = Image::<f32>::new_fill(w, h, 0.0);
    for y in 0..h {
        for x in 0..w {
            let d = (x as f32 - cx_true).hypot(y as f32 - cy_true) - r_true;
            let val = if d <= -0.5 { 200.0 } else if d >= 0.5 { 20.0 } else { 110.0 - 180.0 * d };
            img.as_view_mut().set(x, y, val);
        }
    }

    // Zero-allocation Gaussian pre-smoothing with workspace reuse.
    let mut ws = FilterWorkspace::new();
    let mut smooth = Image::<f32>::new_fill(w, h, 0.0);
    ws.gaussian_into(&img.as_view(), 0.8, BorderMode::Clamp, &mut smooth.as_view_mut())?;

    // Subpixel 2-D edge detection.
    let mut det = Edge2DDetector::new();
    let cfg = Edge2DConfig {
        hysteresis: Hysteresis::Manual { low: 8.0, high: 20.0 },
        ..Default::default()
    };
    let edgels = det.detect(&smooth.as_view(), &cfg);

    // Collect edgel positions and fit a geometric circle.
    let pts: Vec<Point2f> = edgels.iter().map(|e| e.p).collect();
    let fit = fit_circle(&pts, &FitConfig::default())?;

    println!(
        "fitted center=({:.3}, {:.3}) r={:.3} rms={:.4} (edgels={})",
        fit.model.center.x, fit.model.center.y, fit.model.radius, fit.rms, edgels.len()
    );
    Ok(())
}
```

## Python

Install the wheel and NumPy:

```bash
pip install vision-metrology numpy
```

Run the matching pipeline directly on a NumPy array:

```python
import numpy as np
import vision_metrology as vm

h, w = 128, 128
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
d = np.hypot(xx - 64.3, yy - 63.7) - 30.0
img = np.clip(110.0 - 180.0 * d, 20.0, 200.0).astype(np.float32)

smooth = vm.gaussian(img, sigma=0.8)
edgels = vm.EdgeDetector(vm.EdgeConfig(low_thresh=8.0, high_thresh=20.0)).detect(smooth)
pts = np.array([[e.x, e.y] for e in edgels], dtype=np.float32)

fit = vm.fit_circle(pts)
assert fit is not None
print(f"center=({fit.cx:.3f}, {fit.cy:.3f}), r={fit.r:.3f}, rms={fit.rms:.4f}")
```

> **Note on coordinates:** Because pixel `(x, y)` sits at center `(x, y)`, the center of an image
> of width $W$ and height $H$ is $\left(\frac{W - 1}{2}, \frac{H - 1}{2}\right)$, not $(W/2, H/2)$.
> For $128 \times 128$, pixel indices run $0 \dots 127$, so the symmetric geometric center is
> $(63.5, 63.5)$.
