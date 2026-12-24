# Linear and rank filters

Filter timings against libblur, and what is exact.
The headline numbers are in the [performance guide](../performance.md).

## Linear filters

Apple M4 Pro (NEON), 1280×1024, best of 25 after 3 warm-up, single thread; libblur measured
in the same session, with
[`tools/filter_bench` of 0.5.0](https://github.com/VitalyVorobyev/vision-metrology/blob/v0.5.0/tools/filter_bench/README.md).
The rows with no comparator are Criterion estimates on an idle machine.
Ratios are libblur's time divided by ours, so above 1 means we are faster.

| case | ours | libblur | libblur / ours |
|---|---|---|---|
| box `u8`, r = 1, 2, 4, 8 (exact) | 0.63 to 1.06 ms | 0.83 to 0.91 ms | 1.3x, 0.93x, 0.79x (r = 1, 4, 8) |
| Gaussian `f32`, σ = 1 | 0.85 ms | 0.69 ms | 0.81x |
| Gaussian `f32`, σ = 2 | 1.33 ms | 1.21 ms | 0.92x |
| Gaussian `f32`, σ = 4 | 2.13 ms | 2.43 ms | 1.14x |
| Gaussian `f32`, σ = 6 | 3.52 ms | 3.89 ms | 1.10x |
| binomial `u8`, order 2, 4, 6 | 0.63, 0.86, 1.11 ms | no comparator | n/a |
| median `u8`, r = 1 / 3, 7, 15 (exact) | 0.24 ms / 12.3, 14.3, 13.7 ms | no comparator | n/a |
| grayscale erode `u8`, r = 1, 5, 15 (exact) | 1.07, 0.95, 1.09 ms | no comparator | n/a |
| grayscale open / top-hat `u8`, r = 5 (exact) | 1.91, 1.90 ms | no comparator | n/a |

x86_64 (GitHub `ubuntu-latest`, same run, single thread): the box is 1.8x to 2.3x faster
than libblur on the default target, and 0.91x to 1.13x on `x86-64-v3` (AVX2, FMA). The
Gaussian is behind libblur on x86_64: 0.47x to 0.67x on the default target, and 0.57x to
0.99x with AVX2 and FMA. The cause is not identified. Fusing the tap update gains at most
10%, and only where FMA is hardware: without it `mul_add` is a library call, 10 to 20
times slower. The shared runner moved timings by up to 40% between runs, so only ratios
within one run count.

The box is exact on every target; libblur's box differs from the rounded integer mean by
up to 1 LSB. The Gaussian is exact below σ = 8 and a three-box cascade above it, about
4.5 to 4.8 ms at every σ from 8 on the M4, so it is flat in σ. Median uses a vectorized 3×3 sorting network at r = 1 (0.24 ms on 1280×1024)
and an L1-striped `u16` Perreault–Hébert histogram for larger radii, keeping cost constant in
radius in safe Rust. Grayscale morphology (`erode_gray`, `dilate_gray`, `open_gray`,
`close_gray`, `morph_gradient`, `top_hat`, `black_hat`) uses separable van Herk–Gil-Werman
scans, staying at 0.95–1.09 ms per single pass across radii, and 1.9 ms per two-pass operation at
r = 5, on 1280×1024. The two-pass operations with `BorderMode::Constant` run on an image
padded by the radius, up to the image size on each side, so their cost grows to that of nine
times the area.
