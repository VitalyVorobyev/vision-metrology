/// 1D Gaussian and first-derivative-of-Gaussian kernels.
///
/// Conventions:
/// - `radius = ceil(3*sigma)`, minimum 1, unless built with [`DoGKernel1D::with_radius`].
/// - `g` is normalized such that `sum(g) ~= 1`.
/// - `dg[i] = -(x/sigma^2) * g[i]` (using normalized `g`).
/// - `dg` is not normalized to unit sum; numerically `sum(dg) ~= 0`.
// For the edge detector and `vision-metrology`'s laser module; not part of the API.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DoGKernel1D {
    sigma: f32,
    radius: usize,
    g: Vec<f32>,
    dg: Vec<f32>,
}

impl DoGKernel1D {
    /// Standard deviation of the Gaussian in pixels.
    pub fn sigma(&self) -> f32 {
        self.sigma
    }

    /// Half-width of both kernels: `ceil(3 * sigma)` (minimum 1) or the explicit radius.
    pub fn radius(&self) -> usize {
        self.radius
    }

    /// Gaussian kernel coefficients, length `2 * radius + 1`, normalised to sum ≈ 1.
    pub fn g(&self) -> &[f32] {
        &self.g
    }

    /// First-derivative-of-Gaussian coefficients; `dg[i] = -(x/σ²) * g[i]`.
    pub fn dg(&self) -> &[f32] {
        &self.dg
    }

    #[cfg(test)]
    pub(crate) fn capacities(&self) -> (usize, usize) {
        (self.g.capacity(), self.dg.capacity())
    }

    /// Construct a kernel pair for the given Gaussian sigma.
    ///
    /// # Panics
    /// Panics when `sigma <= 0` or `sigma` is not finite.
    pub fn new(sigma: f32) -> Self {
        assert!(
            sigma.is_finite() && sigma > 0.0,
            "sigma must be > 0 and finite"
        );
        Self::with_radius(sigma, Self::default_radius(sigma))
    }

    /// Construct a kernel pair with an explicit half-width `radius` (in samples)
    /// instead of `ceil(3·sigma)`.
    ///
    /// # Panics
    /// Panics when `sigma <= 0`, `sigma` is not finite, or `radius == 0`.
    pub fn with_radius(sigma: f32, radius: usize) -> Self {
        let mut k = Self {
            sigma,
            radius,
            g: Vec::new(),
            dg: Vec::new(),
        };
        k.rebuild(sigma, radius);
        k
    }

    /// The half-width [`new`](Self::new) uses: `ceil(3·sigma)`, at least 1.
    pub(crate) fn default_radius(sigma: f32) -> usize {
        ((3.0 * sigma).ceil() as usize).max(1)
    }

    /// Refill both kernels for `sigma` and `radius` in place. The coefficients are the
    /// ones [`with_radius`](Self::with_radius) builds, bit for bit; the buffers keep their
    /// capacity, so a rebuild at the same or a smaller radius does not allocate.
    ///
    /// # Panics
    /// Panics when `sigma <= 0`, `sigma` is not finite, or `radius == 0`.
    pub(crate) fn rebuild(&mut self, sigma: f32, radius: usize) {
        assert!(
            sigma.is_finite() && sigma > 0.0,
            "sigma must be > 0 and finite"
        );
        assert!(radius > 0, "radius must be at least 1");
        let len = 2 * radius + 1;

        let sigma2 = sigma * sigma;
        let g = &mut self.g;
        g.clear();
        g.resize(len, 0.0);
        for (i, gi) in g.iter_mut().enumerate() {
            let x = i as isize - radius as isize;
            let xf = x as f32;
            *gi = (-(xf * xf) / (2.0 * sigma2)).exp();
        }

        let sum_g: f32 = g.iter().sum();
        for gi in g.iter_mut() {
            *gi /= sum_g;
        }

        let dg = &mut self.dg;
        dg.clear();
        dg.resize(len, 0.0);
        for (i, dgi) in dg.iter_mut().enumerate() {
            let x = i as isize - radius as isize;
            let xf = x as f32;
            *dgi = -(xf / sigma2) * g[i];
        }

        self.sigma = sigma;
        self.radius = radius;
    }
}
