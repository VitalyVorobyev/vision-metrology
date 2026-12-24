//! How much neighbouring residuals have in common.

/// The lags looked at. A correlation longer than a fifth of this is cut, and then understated.
const MAX_LAG: usize = 400;

/// By how much the variance of a mean over these residuals exceeds that of independent ones: `1 + 2
/// Σ ρ_k`, and not below 1. Each row holds neighbouring samples in order, with `None` where there
/// is none. `fitted` is the number of parameters per sample that have been fitted, which makes the
/// residuals look less correlated than the errors are.
///
/// The sum ends at the first lag of five times its own value (Sokal's window): further out there is
/// only noise. The factor of one row scatters: at 260 samples and a true value of 3, its root is
/// below 0.7 times the true one in 4 % of the rows and above 1.5 times in 5 %.
pub(super) fn correlation(rows: &[Vec<Option<f64>>], fitted: f64) -> f64 {
    let product = |lag: usize| {
        let (mut sum, mut n) = (0.0, 0usize);
        for row in rows {
            for (a, b) in row.iter().zip(row.get(lag..).unwrap_or_default()) {
                if let (Some(a), Some(b)) = (a, b) {
                    sum += a * b;
                    n += 1;
                }
            }
        }
        (n > 0).then_some(sum / n as f64)
    };
    let Some(variance) = product(0).filter(|v| *v > 0.0) else {
        return 1.0;
    };
    let mut factor = 1.0;
    let mut window = 0;
    for lag in 1..=MAX_LAG {
        let Some(p) = product(lag) else { break };
        factor += 2.0 * p / variance;
        window = lag;
        if lag as f64 >= 5.0 * factor {
            break;
        }
    }
    let lost = 1.0 + fitted * (2 * window + 1) as f64;
    (factor * lost).max(1.0)
}

/// How many of `n` neighbouring samples count as one when nothing but their own residuals says it: 4
/// for a stripe with speckle up to 250 samples, and less from there on, where the residuals show it
/// themselves. A short piece that shows too little by chance would state too small an error.
pub(super) fn assumed(n: usize) -> f64 {
    (1000.0 / n as f64).clamp(1.0, 4.0)
}

#[cfg(test)]
mod tests {
    use super::correlation;

    /// White noise, and noise with a known sum of correlations. The median of 400 rows: a sum that
    /// follows noise to long lags comes out several times too large now and then, which moves a mean.
    /// How often it does is checked apart.
    #[test]
    fn the_factor_of_an_autoregressive_series() {
        let mut state = 7u64;
        let mut normal = || {
            (0..12)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                })
                .sum::<f64>()
        };
        for (a, most) in [(0.0, [2, 0]), (0.5, [14, 2]), (0.8, [44, 22])] {
            let mut factors = [0.0; 400];
            for factor in &mut factors {
                let mut x = 0.0;
                let row: Vec<_> = (0..500)
                    .map(|_| {
                        x = a * x + normal();
                        Some(x)
                    })
                    .collect();
                *factor = correlation(&[row], 0.0);
            }
            factors.sort_by(f64::total_cmp);
            let (median, want) = (factors[200], (1.0 + a) / (1.0 - a));
            assert!(
                (median / want - 1.0).abs() < 0.12,
                "{a}: {median} for {want}"
            );
            // 1.5 and 2 times the standard deviation, in up to 11 and 5.5 % of the rows.
            let above = |k: f64| factors.iter().filter(|f| **f > k * k * want).count();
            let tail = [above(1.5), above(2.0)];
            assert!(tail[0] <= most[0] && tail[1] <= most[1], "{a}: {tail:?}");
        }
    }

    #[test]
    fn nothing_to_correlate_is_one() {
        assert_eq!(correlation(&[], 0.1), 1.0);
        assert_eq!(correlation(&[vec![], vec![None; 3]], 0.1), 1.0);
        assert_eq!(correlation(&[vec![Some(0.0), None, Some(0.0)]], 0.1), 1.0);
    }
}
