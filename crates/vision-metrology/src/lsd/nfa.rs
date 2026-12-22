//! Number of False Alarms (NFA): the expected number of rectangles, among all those
//! tested, in which noise would align at least as many pixels.
//!
//! For `n` pixels of which `k` are aligned, each with probability `p` under noise:
//!
//! ```text
//! NFA(n, k, p) = N_T · Σ_{i=k}^{n} C(n, i) · p^i · (1 − p)^(n − i)
//! ```
//!
//! where `N_T` is the number of tests. All arithmetic is in the log₁₀ domain, because the
//! terms underflow for long segments.

/// Compute `log10 C(n, k) = log10(n!) - log10(k!) - log10((n-k)!)`
/// using Stirling-based `lgamma` from libm.
///
/// For small `n` (≤ 20) the exact integer formula avoids the function call.
#[inline]
pub(crate) fn log10_binomial(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }
    // log10(C(n,k)) = (lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)) / ln(10)
    let ln10 = core::f64::consts::LN_10;
    let v = libm::lgamma(n as f64 + 1.0)
        - libm::lgamma(k as f64 + 1.0)
        - libm::lgamma((n - k) as f64 + 1.0);
    v / ln10
}

/// `log10(NFA)` of `k` aligned pixels among `n`, each aligned with probability `p` under
/// noise, with `log10_tests` the logarithm of the number of tests. Negative values mean
/// less than one false alarm per image.
pub(crate) fn log10_nfa(log10_tests: f64, n: u64, k: u64, p: f64) -> f64 {
    // At or below the expected count the tail is of order one: no evidence.
    if k as f64 <= n as f64 * p {
        return log10_tests;
    }
    let first = log10_binomial(n, k) + k as f64 * p.log10() + (n - k) as f64 * (1.0 - p).log10();
    // Above the mean the terms fall faster than a geometric series, so the sum relative to
    // the first term is short.
    let odds = p / (1.0 - p);
    let (mut term, mut sum) = (1.0f64, 1.0f64);
    for i in k + 1..=n {
        term *= (n - i + 1) as f64 / i as f64 * odds;
        sum += term;
        if term < 1e-6 * sum {
            break;
        }
    }
    log10_tests + first + sum.log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_small_values() {
        // C(5, 2) = 10 → log10 = 1.0
        let v = log10_binomial(5, 2);
        assert!((v - 1.0).abs() < 1e-9, "log10 C(5,2)={v}");

        // C(10, 0) = 1 → log10 = 0
        assert!((log10_binomial(10, 0)).abs() < 1e-9);

        // C(10, 10) = 1 → log10 = 0
        assert!((log10_binomial(10, 10)).abs() < 1e-9);

        // C(n, k>n) → -inf
        assert!(log10_binomial(3, 5).is_infinite());
    }

    #[test]
    fn nfa_perfect_alignment_is_small() {
        // A region with all pixels perfectly aligned (p=1) and large k should have very
        // negative log NFA (very significant).
        // p = 22.5 / 180 ≈ 0.125; n=100, k=100 aligned
        let p = 22.5_f64 / 180.0;
        let n_tests = 8.0;
        let log_nfa = log10_nfa(n_tests, 100, 100, p);
        // With 100 perfect aligned pixels out of 100, NFA should be strongly negative
        assert!(log_nfa < -10.0, "log_nfa={log_nfa}");
    }

    #[test]
    fn nfa_random_alignment_is_large() {
        // If k ≈ p*n (random), NFA ≈ n_tests → log10(NFA) ≈ log10(n_tests) > 0
        let p = 22.5_f64 / 180.0;
        let n: u64 = 100;
        let k = (p * n as f64).round() as u64; // k ≈ expected by chance
        let n_tests = 8.0;
        let log_nfa = log10_nfa(n_tests, n, k, p);
        // For a random alignment fraction, NFA should be >> 1 (positive log10)
        assert!(log_nfa > 0.0, "log_nfa={log_nfa}");
    }

    /// The tail in the log domain against a direct sum, where that does not underflow.
    #[test]
    fn nfa_is_the_binomial_tail() {
        for (n, k, p) in [(20u64, 8u64, 0.125f64), (60, 30, 0.25), (12, 12, 0.125)] {
            let tail: f64 = (k..=n)
                .map(|i| {
                    10f64.powf(log10_binomial(n, i))
                        * p.powi(i as i32)
                        * (1.0 - p).powi((n - i) as i32)
                })
                .sum();
            let got = log10_nfa(3.0, n, k, p);
            assert!(
                (got - 3.0 - tail.log10()).abs() < 1e-5,
                "n={n} k={k} p={p}: {got}"
            );
        }
    }
}
