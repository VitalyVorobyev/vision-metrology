//! The level-line field: per pixel, the unit direction of the isophote and the gradient
//! magnitude.

/// The level-line field of one image, with buffers reused between images.
///
/// The level line is the gradient turned by 90°, kept as a *directed* unit vector: the
/// two sides of a thin line point opposite ways and so never join one region. A pixel
/// whose gradient is below the floor has the zero vector, which is aligned with nothing.
#[derive(Debug, Default)]
pub(super) struct LevelField {
    pub(super) w: usize,
    pub(super) h: usize,
    /// Unit level-line direction, or zero below the gradient floor.
    pub(super) dir: Vec<[f32; 2]>,
    /// Gradient magnitude in Scharr units: 16 times an ideal step's height.
    pub(super) mag: Vec<f32>,
    /// Intensity sample for the range estimate.
    pub(super) sample: Vec<f32>,
}

/// Scharr response to a ramp of one intensity unit per pixel: the weights of one side sum
/// to 16, over a baseline of two pixels.
const SCHARR_RAMP_GAIN: f32 = 32.0;

/// The gradient's quantisation error as a fraction of the image's intensity range: 2 grey
/// levels of a full-range 8-bit image, the published value.
const QUANTISATION: f32 = 2.0 / 255.0;

/// At most this many pixels are read to estimate the intensity range.
const RANGE_SAMPLES: usize = 1 << 14;

impl LevelField {
    /// Compute the field of the packed `w × h` image `src`. Returns the largest magnitude.
    ///
    /// A gradient that is not finite, next to an infinite pixel, has no direction. It counts
    /// as below the floor: as a magnitude it would put every other pixel in one seed bin.
    ///
    /// The floor is `q / sin(tolerance)`: below it, an error of `q` in the gradient can turn
    /// the level line by more than the tolerance, so its direction says nothing.
    pub(super) fn compute(&mut self, src: &[f32], w: usize, h: usize, tolerance: f32) -> f32 {
        let n = w * h;
        self.w = w;
        self.h = h;
        self.dir.clear();
        self.dir.resize(n, [0.0; 2]);
        self.mag.clear();
        self.mag.resize(n, 0.0);

        let floor = QUANTISATION * self.intensity_range(src) / tolerance.sin() * SCHARR_RAMP_GAIN;
        let mut max_mag = 0.0f32;
        for y in 0..h {
            let up = &src[y.saturating_sub(1) * w..][..w];
            let mid = &src[y * w..][..w];
            let down = &src[(y + 1).min(h - 1) * w..][..w];
            let dirs = &mut self.dir[y * w..][..w];
            let mags = &mut self.mag[y * w..][..w];
            for x in 0..w {
                let (l, r) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let gx =
                    3.0 * (up[r] - up[l]) + 10.0 * (mid[r] - mid[l]) + 3.0 * (down[r] - down[l]);
                let gy =
                    3.0 * (down[l] - up[l]) + 10.0 * (down[x] - up[x]) + 3.0 * (down[r] - up[r]);
                let m = (gx * gx + gy * gy).sqrt();
                if m > floor && m < f32::INFINITY {
                    dirs[x] = [-gy / m, gx / m];
                    mags[x] = m;
                    max_mag = max_mag.max(m);
                }
            }
        }
        max_mag
    }

    /// The spread between the 1st and the 99th intensity percentile, from an even sample.
    /// Percentiles, so that a few hot pixels do not raise the floor for the whole image.
    /// Pixels that are not finite do not count.
    fn intensity_range(&mut self, src: &[f32]) -> f32 {
        let step = src.len().div_ceil(RANGE_SAMPLES).max(1);
        // An odd stride does not stay on one column of an even-width image.
        let step = step | 1;
        self.sample.clear();
        let finite = |v: &f32| v.is_finite();
        self.sample
            .extend(src.iter().step_by(step).copied().filter(finite));
        let Some(last) = self.sample.len().checked_sub(1) else {
            return 0.0;
        };
        let tail = last / 100;
        let (_, &mut lo, _) = self.sample.select_nth_unstable_by(tail, f32::total_cmp);
        let (_, &mut hi, _) = self
            .sample
            .select_nth_unstable_by(last - tail, f32::total_cmp);
        hi - lo
    }

    /// Pixel index to image coordinates.
    #[inline]
    pub(super) fn xy(&self, idx: u32) -> (f64, f64) {
        let i = idx as usize;
        ((i % self.w) as f64, (i / self.w) as f64)
    }
}
