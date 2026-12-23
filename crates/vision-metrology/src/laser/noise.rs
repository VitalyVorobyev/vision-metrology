//! The noise of a scan line's response beside a pair of edges.

use vm_primitives::Pixel;

/// Standard deviation of the rounding to an integer, `1 / √12` grey levels. A line of an
/// integer image is never quieter, though most of its response may be zero.
pub(super) const ROUNDING_NOISE: f32 = 0.288_675;

/// The normal distribution's median and upper quartile of `|z|`. The larger estimate is
/// taken: where more than half of a line is flat its median is zero.
const MEDIAN_ABS: f32 = 0.6745;
const UPPER_QUARTILE_ABS: f32 = 1.1503;

/// With fewer samples than this their median is no estimate of the background's slope.
const MIN_SLOPE_SAMPLES: usize = 16;

/// A line with fewer samples than this shares the estimates of the lines before it.
const ENOUGH_SAMPLES: f32 = 100.0;

/// How much too low an estimate from `n` samples may be: it is raised by this over `n`.
const SHORTAGE: f32 = 20.0;

/// The largest share of lit pixels on a line that is mostly flat.
const MOST_LIT: f32 = 0.6;

/// How many lines the count of lit pixels remembers.
const LIT_MEMORY: f32 = 32.0;

/// Whether `P` holds integers.
pub(super) fn is_integer<P: Pixel>() -> bool {
    // Only `f32` is readable in place as `f32`.
    P::as_f32_slice(&[]).is_none()
}

/// `z` with `P(Z > z) = p` for a standard normal `Z`, to 5e-4 (Abramowitz and Stegun
/// 26.2.23), for `0 < p < 1`.
fn upper_quantile(p: f32) -> f32 {
    if p > 0.5 {
        return -upper_quantile(1.0 - p);
    }
    let t = (-2.0 * p.ln()).sqrt();
    t - (2.515_517 + t * (0.802_853 + t * 0.010_328))
        / (1.0 + t * (1.432_788 + t * (0.189_269 + t * 0.001_308)))
}

/// What the few pixels above a black-clipped background say about its noise.
///
/// Where most of a line is clipped its response is mostly zero, and its quantiles miss the
/// noise. How many pixels are lit, and by how much, still gives the deviation of the normal
/// distribution they are the tail of. Only pixels lit alone are measured: noise lights
/// those, and a reflection or an edge lights runs.
#[derive(Debug, Clone, Copy, Default)]
struct Lit {
    pixels: f32,
    lit: f32,
    alone: f32,
    /// Sum over the pixels lit alone of their height above the clipping level.
    excess: f32,
}

impl Lit {
    /// Count a line outside `own`; the second value is the height of the only pixel lit
    /// within it, if there is just one.
    fn count<P: Pixel>(line: &[P], own: &std::ops::Range<usize>) -> (Self, Option<f32>) {
        let clip = line
            .iter()
            .map(|v| v.to_f32())
            .fold(f32::INFINITY, f32::min);
        let all = line.iter().filter(|v| v.to_f32() > clip).count() as f32;
        let mut sums = Self {
            pixels: line.len() as f32,
            ..Self::default()
        };
        if all > MOST_LIT * sums.pixels {
            // Not clipped: this line adds that, and its response gives the noise.
            sums.lit = all;
            return (sums, None);
        }
        // An integer is lit from half a level up.
        let half = if is_integer::<P>() { 0.5 } else { 0.0 };
        let lit = |i: usize| line.get(i).is_some_and(|v| v.to_f32() > clip);
        let (mut inside, mut height) = (0, 0.0);
        for (i, v) in line.iter().enumerate().filter(|(i, _)| lit(*i)) {
            let excess = v.to_f32() - clip - half;
            if own.contains(&i) {
                (inside, height) = (inside + 1, excess);
                continue;
            }
            sums.lit += 1.0;
            if !lit(i + 1) && !(i > 0 && lit(i - 1)) {
                sums.alone += 1.0;
                sums.excess += excess;
            }
        }
        (sums, (inside == 1).then_some(height))
    }

    fn add(&mut self, more: Self) {
        self.pixels += more.pixels;
        self.lit += more.lit;
        self.alone += more.alone;
        self.excess += more.excess;
    }

    fn fade(&mut self) {
        let keep = 1.0 - 1.0 / LIT_MEMORY;
        for v in [
            &mut self.pixels,
            &mut self.lit,
            &mut self.alone,
            &mut self.excess,
        ] {
            *v *= keep;
        }
    }

    /// Standard deviation of the pixels' noise; 0 where the line is not mostly flat, or
    /// what is lit is not noise.
    fn deviation(&self) -> f32 {
        let p = self.lit / self.pixels;
        // Independent pixels are lit alone in `(1 − p)²` of the cases.
        let expected = self.lit * (1.0 - p) * (1.0 - p);
        if !(p > 0.0 && p < MOST_LIT) || self.alone < 0.5 * expected {
            return 0.0;
        }
        let z = upper_quantile(p);
        let density = (-0.5 * z * z).exp() * 0.398_942;
        // The mean excess of a normal variable of deviation 1 over its quantile `z`.
        self.excess / self.alone / (density / p - z).max(0.05)
    }
}

/// The noise estimate of the lines of one extraction, and its reusable buffer.
#[derive(Debug, Clone, Default)]
pub(super) struct LineNoise {
    lit: Lit,
    /// Height of a pair that is one lit pixel. It is noise unless the next line continues it.
    pub(super) lone: Option<f32>,
    /// Weight and weighted sum of the estimates of short lines.
    short: (f32, f32),
    buffer: Vec<f32>,
}

impl LineNoise {
    /// Forget the lines seen.
    pub(super) fn reset(&mut self) {
        (self.lit, self.lone, self.short) = (Lit::default(), None, (0.0, 0.0));
    }

    /// The median and the standard deviation of the `response` of a whole `line` outside
    /// `own`. The median is the background's slope. `gain` is the deviation of the response
    /// to noise of deviation 1.
    pub(super) fn measure<P: Pixel>(
        &mut self,
        line: &[P],
        response: &[f32],
        own: std::ops::Range<usize>,
        gain: f32,
    ) -> (f32, f32) {
        let (lit, lone) = Lit::count(line, &own);
        if let Some(excess) = std::mem::replace(&mut self.lone, lone) {
            self.lit.add(Lit {
                pixels: 0.0,
                lit: 1.0,
                alone: 1.0,
                excess,
            });
        }
        self.lit.fade();
        self.lit.add(lit);
        let rounding = if is_integer::<P>() {
            ROUNDING_NOISE
        } else {
            0.0
        };
        let floor = gain * rounding.max(self.lit.deviation());

        let beside = response[..own.start].iter().chain(&response[own.end..]);
        let v = &mut self.buffer;
        v.clear();
        v.extend(beside.copied().filter(|r| r.is_finite()));
        if v.is_empty() {
            let (weight, sum) = self.short;
            return (
                0.0,
                floor.max(if weight > 0.0 { sum / weight } else { 0.0 }),
            );
        }
        let mut slope = 0.0;
        if v.len() >= MIN_SLOPE_SAMPLES {
            let mid = v.len() / 2;
            slope = *v.select_nth_unstable_by(mid, f32::total_cmp).1;
        }
        v.iter_mut().for_each(|r| *r = (*r - slope).abs());
        let last = v.len() - 1;
        let (below, &mut quartile, _) = v.select_nth_unstable_by(last * 3 / 4, f32::total_cmp);
        let median = if below.len() > last / 2 {
            *below.select_nth_unstable_by(last / 2, f32::total_cmp).1
        } else {
            quartile
        };
        let mut noise = (median / MEDIAN_ABS).max(quartile / UPPER_QUARTILE_ABS);
        let n = v.len() as f32;
        if n < ENOUGH_SAMPLES {
            let keep = 1.0 - n / ENOUGH_SAMPLES;
            let weight = self.short.0 * keep + n;
            self.short = (weight, self.short.1 * keep + n * noise);
            noise = self.short.1 / weight * (1.0 + SHORTAGE / weight);
        }
        (slope, floor.max(noise))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Normal quantiles at `(i + ½) / n`, in an order that puts no two large ones together.
    fn normal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| upper_quantile(((i * 211) % n) as f32 / n as f32 + 0.5 / n as f32))
            .collect()
    }

    /// The deviation of a normal response comes back whatever its slope, without the part
    /// that the pair shapes, and integer lines have the rounding noise at least.
    #[test]
    fn the_noise_of_a_line_is_estimated() {
        for slope in [0.0f32, 40.0] {
            let mut r: Vec<f32> = normal(640).iter().map(|z| slope + 3.0 * z).collect();
            r[200..231].fill(1e6);
            r[7] = f32::NAN;
            r[9] = f32::INFINITY;
            let line = vec![1.0f32; 640];
            let (s, n) = LineNoise::default().measure(&line, &r, 200..231, 1.0);
            assert!((s - slope).abs() < 0.2, "{s}");
            assert!((2.8..3.2).contains(&n), "{n}");
        }
        let flat = [0.0; 50];
        let of = |own| {
            LineNoise::default()
                .measure(&[7.0f32; 50], &flat, own, 2.0)
                .1
        };
        assert_eq!((of(0..10), of(0..50)), (0.0, 0.0));
        let n = LineNoise::default()
            .measure(&[7u8; 50], &flat, 0..10, 2.0)
            .1;
        assert_eq!(n, 2.0 * ROUNDING_NOISE);
    }

    /// The deviation of a clipped background comes from its few lit pixels, in integers and
    /// floats, and from a line whose response is all zero. A reflection is not noise.
    #[test]
    fn the_noise_of_a_clipped_line_is_estimated() {
        let zero = [0.0; 640];
        for (mean, sigma) in [(0.0f32, 2.0f32), (-2.0, 2.0), (-4.0, 2.0), (-20.0, 10.0)] {
            let line: Vec<f32> = normal(640)
                .iter()
                .map(|z| (mean + sigma * z).max(0.0))
                .collect();
            let n = LineNoise::default().measure(&line, &zero, 0..0, 1.0).1;
            assert!((0.75..1.35).contains(&(n / sigma)), "{mean} {sigma}: {n}");
            let line: Vec<u8> = line.iter().map(|v| v.round() as u8).collect();
            let n = LineNoise::default().measure(&line, &zero, 0..0, 1.0).1;
            assert!((0.75..1.6).contains(&(n / sigma)), "{mean} {sigma}: {n}");
        }
        let mut line = [0u8; 640];
        line[300..304].fill(200);
        let n = LineNoise::default().measure(&line, &zero, 0..0, 1.0).1;
        assert_eq!(n, ROUNDING_NOISE);
    }

    /// A pair that is one lit pixel is noise to the lines after it, unless one continues it.
    #[test]
    fn one_lit_pixel_counts_once_the_next_line_does_not_continue_it() {
        let zero = [0.0; 640];
        let mut line = [0u8; 640];
        line[300] = 9;
        for confirmed in [true, false] {
            let mut noise = LineNoise::default();
            assert_eq!(noise.measure(&line, &zero, 295..306, 1.0).1, ROUNDING_NOISE);
            if confirmed {
                noise.lone = None;
            }
            let n = noise.measure(&[0u8; 640], &zero, 0..0, 1.0).1;
            assert_eq!(n > 9.0, !confirmed, "{n}");
        }
    }
}
