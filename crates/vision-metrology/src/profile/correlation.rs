//! How much neighbouring residuals have in common.

/// Sums of products of residuals at each lag, pooled over any number of rows of samples.
#[derive(Default)]
pub(crate) struct Correlation {
    /// Per lag: the sum of the products and their number.
    lags: Vec<(f64, usize)>,
}

/// The lags looked at. A correlation longer than a fifth of this is cut, and then understated.
const MAX_LAG: usize = 400;

impl Correlation {
    /// Add the residuals of one row, in the order of the samples, with `None` where there is none.
    pub(crate) fn add(&mut self, row: &[Option<f64>]) {
        let lags = row.len().min(MAX_LAG + 1);
        if self.lags.len() < lags {
            self.lags.resize(lags, (0.0, 0));
        }
        for (k, (sum, n)) in self.lags.iter_mut().enumerate().take(lags) {
            for (a, b) in row.iter().zip(&row[k..]) {
                if let (Some(a), Some(b)) = (a, b) {
                    *sum += a * b;
                    *n += 1;
                }
            }
        }
    }

    /// By how much the variance of a mean over these samples exceeds that of independent ones: `1 + 2 Σ ρ_k`, and not
    /// below 1. `fitted` is the number of parameters per sample that have been fitted, which makes the residuals look less
    /// correlated than the errors are.
    ///
    /// The sum ends at the first lag of five times its own value (Sokal's window): further out there is only noise.
    pub(crate) fn factor(&self, fitted: f64) -> f64 {
        let Some(&(square, count)) = self.lags.first() else {
            return 1.0;
        };
        if square <= 0.0 {
            return 1.0;
        }
        let variance = square / count as f64;
        let mut factor = 1.0;
        let mut window = 0;
        for (k, &(sum, pairs)) in self.lags.iter().enumerate().skip(1) {
            if pairs == 0 {
                break;
            }
            factor += 2.0 * sum / pairs as f64 / variance;
            window = k;
            if k as f64 >= 5.0 * factor {
                break;
            }
        }
        let lost = 1.0 + fitted * (2 * window + 1) as f64;
        (factor * lost).max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::Correlation;

    /// White noise, and noise with a known sum of correlations.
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
        for a in [0.0, 0.5, 0.8] {
            let mut sum = 0.0;
            for _ in 0..50 {
                let mut x = 0.0;
                let row: Vec<_> = (0..500)
                    .map(|_| {
                        x = a * x + normal();
                        Some(x)
                    })
                    .collect();
                let mut c = Correlation::default();
                c.add(&row);
                sum += c.factor(0.0) / 50.0;
            }
            let want = (1.0 + a) / (1.0 - a);
            assert!((sum / want - 1.0).abs() < 0.12, "{a}: {sum} for {want}");
        }
    }

    #[test]
    fn nothing_to_correlate_is_one() {
        assert_eq!(Correlation::default().factor(0.1), 1.0);
        let mut c = Correlation::default();
        c.add(&[Some(0.0), None, Some(0.0)]);
        assert_eq!(c.factor(1.0), 1.0);
    }
}
