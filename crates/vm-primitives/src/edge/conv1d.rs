use std::ops::Range;

use crate::raster::{BorderMode, resolve_index};

/// Convolve a 1-D `f32` signal with a symmetric kernel.
///
/// `kernel` must have length `2 * radius + 1`. The output `out` must have the
/// same length as `signal`. `border` controls how out-of-bounds positions are
/// handled during the convolution.
///
/// # Panics
/// Panics when `out.len() != signal.len()` or `kernel.len() != 2 * radius + 1`.
pub fn convolve_f32(
    signal: &[f32],
    kernel: &[f32],
    radius: usize,
    border: BorderMode<f32>,
    out: &mut [f32],
) {
    convolve_f32_at(signal, kernel, radius, border, out, 0..signal.len());
}

/// [`convolve_f32`] for the samples `range` of `out` only. It reads nothing of `signal` further than
/// `radius` from them, unless `signal` is no longer than the kernel.
pub(super) fn convolve_f32_at(
    signal: &[f32],
    kernel: &[f32],
    radius: usize,
    border: BorderMode<f32>,
    out: &mut [f32],
    range: Range<usize>,
) {
    assert_eq!(out.len(), signal.len(), "out must match signal length");
    assert_eq!(
        kernel.len(),
        2 * radius + 1,
        "kernel len must be 2*radius+1"
    );
    let n = signal.len();
    let inner = radius.clamp(range.start, range.end)
        ..n.saturating_sub(radius).clamp(range.start, range.end);
    let at_border = if inner.is_empty() {
        [range, 0..0]
    } else {
        [range.start..inner.start, inner.end..range.end]
    };
    for i in at_border.into_iter().flatten() {
        out[i] = kernel.iter().enumerate().fold(0.0, |acc, (k, &kv)| {
            let v = match (
                resolve_index((i + radius) as isize - k as isize, n, &border),
                border,
            ) {
                (Some(j), _) => signal[j],
                (None, BorderMode::Constant(c)) => c,
                (None, _) => unreachable!("the other modes resolve in a signal with samples"),
            };
            acc + v * kv
        });
    }
    if inner.is_empty() {
        return;
    }
    let (signal, out) = (
        &signal[inner.start - radius..inner.end + radius],
        &mut out[inner],
    );
    // The order of a sum decides its last bit, and each border mode has always had this one.
    let terms = kernel.iter().copied().enumerate();
    match border {
        BorderMode::Clamp => inner_sums(signal, terms.map(|(k, v)| (2 * radius - k, v)).rev(), out),
        _ => inner_sums(signal, terms.map(|(k, v)| (2 * radius - k, v)), out),
    }
}

/// `out[i]` as the sum of `signal[i + offset] * weight` over `terms`, in their order.
fn inner_sums(signal: &[f32], terms: impl Iterator<Item = (usize, f32)> + Clone, out: &mut [f32]) {
    /// Sums that are computed together, so that they vectorise.
    const LANES: usize = 16;
    let (blocks, rest) = out.as_chunks_mut::<LANES>();
    let done = blocks.len() * LANES;
    for (b, block) in blocks.iter_mut().enumerate() {
        let mut sums = [0.0f32; LANES];
        for (offset, weight) in terms.clone() {
            let values = signal[b * LANES + offset..]
                .first_chunk::<LANES>()
                .expect("the kernel lies inside the signal");
            for (sum, v) in sums.iter_mut().zip(values) {
                *sum += v * weight;
            }
        }
        *block = sums;
    }
    for (i, o) in (done..).zip(rest) {
        let add = |acc, (offset, weight): (usize, f32)| acc + signal[i + offset] * weight;
        *o = terms.clone().fold(0.0, add);
    }
}

/// Convolve a 1-D `f32` signal with a symmetric `f64` kernel, accumulating in `f64`.
///
/// The precise counterpart of [`convolve_f32`], for operators whose output is
/// differenced before it is rounded. `out` is resized to the signal length.
pub(crate) fn convolve_f64(
    signal: &[f32],
    kernel: &[f64],
    radius: usize,
    border: BorderMode<f32>,
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(signal.len(), 0.0);
    convolve_f64_at(signal, kernel, radius, border, out, 0..signal.len());
}

/// [`convolve_f64`] for the samples `range` of `out` only, as [`convolve_f32_at`].
pub(super) fn convolve_f64_at(
    signal: &[f32],
    kernel: &[f64],
    radius: usize,
    border: BorderMode<f32>,
    out: &mut [f64],
    range: Range<usize>,
) {
    debug_assert_eq!(
        kernel.len(),
        2 * radius + 1,
        "kernel len must be 2*radius+1"
    );
    let n = signal.len();
    let at = |idx: isize| -> f64 {
        match (resolve_index(idx, n, &border), border) {
            (Some(j), _) => f64::from(signal[j]),
            (None, BorderMode::Constant(c)) => f64::from(c),
            (None, _) => 0.0,
        }
    };
    for i in range {
        out[i] = if i >= radius && i + radius < n {
            // The whole footprint is inside: no border lookups.
            signal[i - radius..=i + radius]
                .iter()
                .zip(kernel.iter().rev())
                .map(|(&v, &k)| f64::from(v) * k)
                .sum()
        } else {
            kernel
                .iter()
                .enumerate()
                .map(|(k, &kv)| at(i as isize + radius as isize - k as isize) * kv)
                .sum()
        };
    }
}

#[cfg(test)]
mod tests {
    use crate::raster::BorderMode;

    use super::{convolve_f32, convolve_f64};

    #[test]
    fn convolve_matches_expected_identity() {
        let signal = [1.0f32, 2.0, 3.0, 4.0];
        let kernel = [1.0f32];
        let mut out = vec![0.0f32; signal.len()];
        convolve_f32(&signal, &kernel, 0, BorderMode::Clamp, &mut out);
        assert_eq!(&out, &signal);
    }

    /// Every sample is the plain sum over the kernel, bit for bit: from its last weight under
    /// `Clamp`, from its first under the other modes, alone or in a block.
    #[test]
    fn a_sum_keeps_its_order() {
        let signal: Vec<f32> = (0..45)
            .map(|i| ((i * 37 % 64) as f32).exp2().sqrt())
            .collect();
        let kernel = [0.1f32, 0.3, 0.7, 0.9, 1.1];
        for border in [BorderMode::Clamp, BorderMode::Reflect101] {
            let mut out = vec![0.0f32; signal.len()];
            convolve_f32(&signal, &kernel, 2, border, &mut out);
            for i in 2..signal.len() - 2 {
                let terms = (0..5).map(|k| signal[i + 2 - k] * kernel[k]);
                let add = |acc: f32, v: f32| acc + v;
                let want = match border {
                    BorderMode::Clamp => terms.rev().fold(0.0, add),
                    _ => terms.fold(0.0, add),
                };
                assert_eq!(out[i].to_bits(), want.to_bits(), "{border:?} {i}");
            }
        }
    }

    /// The `f64` convolution is the `f32` one, unrounded: every border mode, signals
    /// shorter and longer than the kernel.
    #[test]
    fn convolve_f64_matches_convolve_f32() {
        let kernel = [0.1f32, 0.2, 0.4, 0.2, 0.1];
        let kernel64: Vec<f64> = kernel.iter().map(|&k| f64::from(k)).collect();
        for n in [1usize, 3, 4, 9] {
            let signal: Vec<f32> = (0..n).map(|i| (i * i) as f32 * 0.5 + 1.0).collect();
            for border in [
                BorderMode::Clamp,
                BorderMode::Constant(7.0),
                BorderMode::Reflect101,
            ] {
                let mut want = vec![0.0f32; n];
                convolve_f32(&signal, &kernel, 2, border, &mut want);
                let mut got = Vec::new();
                convolve_f64(&signal, &kernel64, 2, border, &mut got);
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - f64::from(*w)).abs() < 1e-5,
                        "n={n} {border:?}: {got:?} vs {want:?}"
                    );
                }
            }
        }
    }
}
