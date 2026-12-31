use std::ops::Range;

use nalgebra::{Matrix4, Vector4};

use super::{
    TranslationTuning,
    plane::{NEAR, Plane, Taps, WIDE, all, any, sum},
    result::TranslationStatus,
};

#[derive(Clone, Copy)]
pub(super) struct Refined {
    pub p: [f64; 2],
    pub gain: f64,
    pub offset: f64,
    pub n: usize,
    pub rms: f64,
    pub max: f64,
    pub covariance: [f32; 3],
}

#[derive(Debug, Default)]
pub(super) struct Workspace {
    residuals: Vec<f32>,
    /// Frozen observations of the current refinement, one flag per previous pixel.
    pub observations: Vec<bool>,
    /// Which of them are sampled with two points along each axis, because four are not valid.
    two: Vec<bool>,
    /// How many residuals start with the same [`COARSE_BITS`].
    counts: Vec<u32>,
    /// Of the previous image, filled by [`Plane::slopes`] before a refinement.
    pub slopes: [Vec<f32>; 2],
}

impl Workspace {
    /// Reserve for images of `n` pixels, so that no refinement allocates.
    pub fn prepare(&mut self, n: usize) {
        self.residuals.clear();
        self.residuals.reserve(n);
        self.observations.clear();
        self.observations.reserve(n);
        self.two.clear();
        self.two.reserve(n);
        self.counts.clear();
        self.counts.reserve(1 << COARSE_BITS);
        for slopes in &mut self.slopes {
            slopes.clear();
            slopes.reserve(n);
        }
    }
}

/// Freeze the observations: previous pixels with a slope, whose current-image taps stay valid
/// for every shift within ±½ px of `centre`. The set then stays fixed while the shift moves, so
/// taps entering or leaving validity cannot make the objective chatter.
///
/// Beside a mask, where the four taps along an axis are not all valid, a pixel is sampled with
/// two. That choice is frozen too. Without these pixels a speckled mask would leave few.
pub(super) fn freeze(
    a: &Plane,
    b: &Plane,
    centre: [f64; 2],
    region: [usize; 4],
    scratch: &mut Workspace,
) -> usize {
    for flags in [&mut scratch.observations, &mut scratch.two] {
        flags.resize(a.w * a.h, false);
    }
    let mut n = 0;
    for y in region[2]..region[3] {
        let row = y * a.w;
        scratch.observations[row + region[0]..row + region[1]].fill(false);
        let (with_slope, slope) = a.window_row(NEAR, [0.0; 2], y, region[0]..region[1]);
        // Four taps have to be in the image, valid or not.
        let (xs, four) = b.window_row(WIDE, centre, y, with_slope.clone());
        let (_, near) = b.window_row(NEAR, centre, y, xs.clone());
        let slope = &slope[xs.start - with_slope.start..][..xs.len()];
        let block = row + xs.start..row + xs.end;
        let on = &mut scratch.observations[block.clone()];
        for ((on, a), b) in on.iter_mut().zip(slope).zip(near) {
            *on = a & b;
        }
        for ((two, on), four) in scratch.two[block].iter_mut().zip(&*on).zip(four) {
            *two = on & !four;
        }
        n += on.iter().filter(|&&v| v).count();
    }
    n
}

/// Pixels that are computed together, in loops that can be vectorised.
const BLOCK: usize = 128;

/// The current image where the pixels of the previous one fall under a shift.
struct Moved<'a> {
    b: &'a Plane,
    /// Pixels of the previous image whose four taps along each axis are in the current one.
    /// No other is frozen.
    xs: Range<usize>,
    ys: Range<usize>,
    /// The whole part of the shift.
    whole: [i64; 2],
    /// Of four taps and of two, along x and y. A shift moves every pixel to the same place between
    /// its taps.
    four: [Taps; 2],
    two: [Taps; 2],
}

impl<'a> Moved<'a> {
    fn new(b: &'a Plane, p: [f64; 2], region: [usize; 4]) -> Self {
        let whole = p.map(f64::floor);
        let f = [0, 1].map(|k| (p[k] - whole[k]) as f32);
        let whole = whole.map(|v| v as i64);
        let clip = |lo: usize, hi: usize, d: i64, size: usize| {
            let lo = (lo as i64).max(1 - d);
            lo as usize..(hi as i64).min(size as i64 - 2 - d).max(lo) as usize
        };
        Self {
            b,
            xs: clip(region[0], region[1], whole[0], b.w),
            ys: clip(region[2], region[3], whole[1], b.h),
            whole,
            four: f.map(Taps::four),
            two: f.map(Taps::two),
        }
    }

    /// Calls `f` with the place of every block of pixels that holds a frozen one: `y`, and `x` of
    /// at most [`BLOCK`] pixels. The width of a row is that of the previous image, `w`.
    fn blocks(&self, frozen: &[bool], w: usize, mut f: impl FnMut(usize, Range<usize>)) {
        for y in self.ys.clone() {
            for start in self.xs.clone().step_by(BLOCK) {
                let xs = start..(start + BLOCK).min(self.xs.end);
                if any(&frozen[y * w + xs.start..y * w + xs.end]) {
                    f(y, xs);
                }
            }
        }
    }

    /// Samples a block, with two taps where `two` says so. `weights` chooses those along x and y.
    fn sample(
        &self,
        y: usize,
        xs: &Range<usize>,
        two: &[bool],
        weights: impl Fn([Taps; 2]) -> [[f32; 4]; 2],
        out: &mut [f32],
    ) {
        self.sums(y, xs, weights(self.four), out);
        if any(two) {
            let mut near = [0.0f32; BLOCK];
            self.sums(y, xs, weights(self.two), &mut near);
            for ((out, two), near) in out.iter_mut().zip(two).zip(near) {
                *out = if *two { near } else { *out };
            }
        }
    }

    /// The sums of the taps of a block with these weights along x and y. An excluded pixel counts
    /// as 0, so the sums of its neighbours are of no use.
    fn sums(&self, y: usize, xs: &Range<usize>, [wx, wy]: [[f32; 4]; 2], out: &mut [f32]) {
        let from = (xs.start as i64 + self.whole[0] - 1) as usize;
        let top = (y as i64 + self.whole[1] - 1) as usize;
        let taps = xs.len() + 3;
        let [t0, t1, t2, t3] =
            [0, 1, 2, 3].map(|k| &self.b.data[(top + k) * self.b.w + from..][..taps]);
        let mut columns = [0.0f32; BLOCK + 3];
        let columns = &mut columns[..taps];
        for i in 0..taps {
            columns[i] = wy[0] * t0[i] + wy[1] * t1[i] + wy[2] * t2[i] + wy[3] * t3[i];
        }
        let out = &mut out[..xs.len()];
        let [t0, t1, t2, t3] = [0, 1, 2, 3].map(|k| &columns[k..][..out.len()]);
        for i in 0..out.len() {
            out[i] = wx[0] * t0[i] + wx[1] * t1[i] + wx[2] * t2[i] + wx[3] * t3[i];
        }
    }
}

/// `Vec::retain` for the values from `start` on, without a branch per value: here a branch
/// is hard to predict.
fn keep(values: &mut Vec<f32>, start: usize, test: impl Fn(usize, f32) -> bool) {
    let tail = &mut values[start..];
    let mut kept = 0;
    for i in 0..tail.len() {
        let v = tail[i];
        tail[kept] = v;
        kept += usize::from(test(i, v));
    }
    values.truncate(start + kept);
}

/// The leading bits of a residual that the first pass of the median counts by.
const COARSE_BITS: u32 = 14;

/// Robust scale of the photometric residuals: 1.4826 × median absolute residual.
pub(super) fn robust_scale(
    a: &Plane,
    b: &Plane,
    p: [f64; 2],
    photometry: [f64; 2],
    region: [usize; 4],
    scratch: &mut Workspace,
) -> f64 {
    let Workspace {
        residuals,
        observations: frozen,
        two,
        counts,
        ..
    } = scratch;
    let [gain, offset] = photometry.map(|v| v as f32);
    let coarse = |r: f32| (r.to_bits() >> (32 - COARSE_BITS)) as usize;
    residuals.clear();
    counts.clear();
    counts.resize(1 << COARSE_BITS, 0);
    let moved = Moved::new(b, p, region);
    let mut v = [0.0f32; BLOCK];
    moved.blocks(frozen, a.w, |row, xs| {
        let v = &mut v[..xs.len()];
        let block = row * a.w + xs.start..row * a.w + xs.end;
        let value = |[x, y]: [Taps; 2]| [x.value, y.value];
        moved.sample(row, &xs, &two[block.clone()], value, v);
        let (on, u) = (&frozen[block.clone()], &a.data[block]);
        let start = residuals.len();
        residuals.extend((v.iter().zip(u)).map(|(v, u)| (gain * v + offset - u).abs()));
        if !all(on) {
            keep(residuals, start, |i, _| on[i]);
        }
    });
    for &r in &*residuals {
        counts[coarse(r)] += 1;
    }
    if residuals.is_empty() {
        return 1.0;
    }
    // Positive floats order like their bits, so the counts tell the leading bits of the
    // median, and only the residuals that share them have to be sorted.
    let mut before = residuals.len() / 2;
    let median_bits = counts.iter().position(|&n| {
        let here = before < n as usize;
        before -= if here { 0 } else { n as usize };
        here
    });
    let median_bits = median_bits.expect("the counts add up to all residuals");
    keep(residuals, 0, |_, r| coarse(r) == median_bits);
    let (_, median, _) = residuals.select_nth_unstable_by(before, f32::total_cmp);
    (f64::from(*median) * 1.4826).max(1e-4)
}

/// Robust Gauss–Newton for `(dx, dy, gain, offset)` over a frozen observation set.
///
/// It solves `Σ w · (sx, sy, v, 1) · (gain · v + offset − u) = 0`, with `u` the previous image,
/// `(sx, sy)` its slopes and `v` the current image at the shifted pixels.
///
/// **The slopes are those of the previous image.** Interpolation smooths the noise of the current
/// image by an amount that depends on the fraction of the shift. A least-squares fit, whose
/// equations hold the slopes of `v`, moves to where that noise is smallest, which is half way
/// between two pixels. The noise of the previous image does not depend on the shift, and a central
/// difference does not hold that of its own pixel.
///
/// The set is frozen about the seed, and re-frozen only if the shift leaves that ±½ px
/// window. The Huber scale is estimated at the seed and once more after the first step,
/// then fixed. Convergence tests the translation step alone.
pub(super) fn refine(
    a: &Plane,
    b: &Plane,
    seed: [f64; 2],
    region: [usize; 4],
    min_support: usize,
    tuning: &TranslationTuning,
    scratch: &mut Workspace,
) -> Result<Refined, TranslationStatus> {
    let (mut p, mut gain, mut offset) = (seed, 1.0, 0.0);
    let mut centre = seed;
    let mut support = freeze(a, b, centre, region, scratch);
    let mut cutoff = 0.0;
    let mut converged = false;
    for iteration in 0..tuning.iterations.get() {
        if (p[0] - centre[0]).abs() >= 0.5 || (p[1] - centre[1]).abs() >= 0.5 {
            centre = p;
            support = freeze(a, b, centre, region, scratch);
        }
        if support < min_support {
            return Err(TranslationStatus::InsufficientSupport);
        }
        if iteration < 2 {
            cutoff = tuning.huber as f64 * robust_scale(a, b, p, [gain, offset], region, scratch);
        }
        let system = system(a, b, p, [gain, offset, cutoff], region, scratch);
        let step = system.step(support, tuning);
        let mut step = step.ok_or(TranslationStatus::LowTexture)?;
        // A bounded step avoids crossing several interpolation cells at once.
        let movement = step[0].hypot(step[1]);
        if movement > 1.0 {
            step /= movement;
        }
        p[0] -= step[0];
        p[1] -= step[1];
        gain -= step[2];
        offset -= step[3];
        if !p.iter().all(|v| v.is_finite())
            || !gain.is_finite()
            || gain <= 0.0
            || !offset.is_finite()
        {
            return Err(TranslationStatus::RefinementFailed);
        }
        if step[0].hypot(step[1]) < tuning.tolerance as f64 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(TranslationStatus::RefinementFailed);
    }
    if (p[0] - centre[0]).abs() >= 0.5 || (p[1] - centre[1]).abs() >= 0.5 {
        support = freeze(a, b, p, region, scratch);
    }
    if support < min_support {
        return Err(TranslationStatus::InsufficientSupport);
    }
    let system = system(a, b, p, [gain, offset, cutoff], region, scratch);
    let (_, spread) = system
        .solve(support, tuning)
        .ok_or(TranslationStatus::LowTexture)?;
    let variance = system.squares / (support.saturating_sub(4).max(1)) as f64;
    let covariance =
        [spread[(0, 0)], spread[(0, 1)], spread[(1, 1)]].map(|v| (v * variance) as f32);
    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(TranslationStatus::RefinementFailed);
    }
    Ok(Refined {
        p,
        gain,
        offset,
        n: support,
        rms: (system.squares / support as f64).sqrt(),
        max: system.max,
        covariance,
    })
}

/// The equations of [`refine`] at one shift.
struct System {
    /// How they answer to `(dx, dy, gain, offset)`: each regressor times each derivative of the
    /// residual.
    response: Matrix4<f64>,
    /// The products of the regressors with each other: the covariance of the equations under
    /// noise of variance 1.
    noise: Matrix4<f64>,
    rhs: Vector4<f64>,
    /// The sum of the squared residuals, and the largest one.
    squares: f64,
    max: f64,
}

impl System {
    /// The step towards the solution. `None` if the previous image has too little texture.
    ///
    /// Half a pixel off, a sharp edge of one image falls on flat ground in the other, and the
    /// response says little. The step is then that for an image that moved by nothing, whose
    /// response is `noise`. It leads to the same solution, because `rhs` is the same.
    fn step(&self, support: usize, tuning: &TranslationTuning) -> Option<Vector4<f64>> {
        let still = self.noise.try_inverse()?;
        let inverse = match self.solve(support, tuning) {
            Some((inverse, _)) => inverse,
            None if fixes(&still, support, tuning) => still,
            None => return None,
        };
        Some(inverse * self.rhs)
    }

    /// The inverse of the response, and the covariance of the solution under noise of variance 1.
    /// `None` if the two images together do not fix the shift.
    fn solve(
        &self,
        support: usize,
        tuning: &TranslationTuning,
    ) -> Option<(Matrix4<f64>, Matrix4<f64>)> {
        let inverse = self.response.try_inverse()?;
        let spread = inverse * self.noise * inverse.transpose();
        // The slopes of the two images agree in every direction, or this is no place where the
        // residuals are smallest.
        let agree = eigenvalue(&inverse, -1.0) > 0.0;
        (agree && fixes(&spread, support, tuning)).then_some((inverse, spread))
    }
}

/// Whether a covariance under noise of variance 1 is small enough along x and y. That block holds
/// what gain and offset leave over, so they cannot masquerade as translation texture.
fn fixes(covariance: &Matrix4<f64>, support: usize, tuning: &TranslationTuning) -> bool {
    let worst = eigenvalue(covariance, 1.0);
    worst.is_finite() && worst > 0.0 && 1.0 / (worst * support as f64) >= tuning.min_texture as f64
}

/// The larger (`sign` 1) or smaller (-1) eigenvalue of the symmetric part of the x and y block.
fn eigenvalue(m: &Matrix4<f64>, sign: f64) -> f64 {
    let mean = 0.5 * (m[(0, 0)] + m[(1, 1)]);
    let half = 0.5 * (m[(0, 0)] - m[(1, 1)]);
    mean + sign * half.hypot(0.5 * (m[(0, 1)] + m[(1, 0)]))
}

fn system(
    a: &Plane,
    b: &Plane,
    p: [f64; 2],
    photometry: [f64; 3],
    region: [usize; 4],
    scratch: &Workspace,
) -> System {
    let [gain, offset, cutoff] = photometry.map(|v| v as f32);
    let mut out = System {
        response: Matrix4::zeros(),
        noise: Matrix4::zeros(),
        rhs: Vector4::zeros(),
        squares: 0.0,
        max: 0.0,
    };
    let System {
        response,
        noise,
        rhs,
        squares,
        ..
    } = &mut out;
    // Residuals without their sign order like their bits.
    let mut max = 0u32;
    let [mut v, mut r, mut weight, mut weighted] = [[0.0f32; BLOCK]; 4];
    // The derivatives of the residual by the shift. That by the gain is `v`, by the offset 1.
    let mut by_shift = [[0.0f32; BLOCK]; 2];
    let product = |a: f32, b: f32| f64::from(a * b);
    let moved = Moved::new(b, p, region);
    moved.blocks(&scratch.observations, a.w, |row, xs| {
        let len = xs.len();
        let block = row * a.w + xs.start..row * a.w + xs.end;
        let (on, u) = (&scratch.observations[block.clone()], &a.data[block.clone()]);
        let v = &mut v[..len];
        let two = &scratch.two[block.clone()];
        let [gx, gy] = &mut by_shift;
        // The gain belongs to the weights, which are the same for all pixels.
        let slope = |taps: Taps| taps.slope.map(|w| gain * w);
        moved.sample(row, &xs, two, |[x, y]| [x.value, y.value], v);
        moved.sample(row, &xs, two, |[x, y]| [slope(x), y.value], gx);
        moved.sample(row, &xs, two, |[x, y]| [x.value, slope(y)], gy);
        for ((r, on), (v, u)) in r.iter_mut().zip(on).zip(v.iter().zip(u)) {
            // 0 for the other pixels, which then count for nothing below.
            *r = f32::from(u8::from(*on)) * (gain * v + offset - u);
            max = max.max(r.abs().to_bits());
        }
        for ((weight, r), on) in weight.iter_mut().zip(&r).zip(on) {
            *weight = f32::from(u8::from(*on)) * (cutoff / r.abs().max(cutoff));
        }
        let (r, weight) = (&r[..len], &weight[..len]);
        *squares += sum(r, r, product);
        let [sx, sy] = &scratch.slopes;
        let regressors = [&sx[block.clone()], &sy[block], &*v, &[1.0; BLOCK][..len]];
        for (i, regressor) in regressors.iter().enumerate() {
            let weighted = &mut weighted[..len];
            for ((out, w), regressor) in weighted.iter_mut().zip(weight).zip(*regressor) {
                *out = w * regressor;
            }
            for (j, by_shift) in by_shift.iter().enumerate() {
                response[(i, j)] += sum(weighted, &by_shift[..len], product);
            }
            for (j, other) in regressors.iter().enumerate().skip(i) {
                noise[(i, j)] += sum(weighted, other, product);
            }
            rhs[i] += sum(weighted, r, product);
        }
    });
    out.noise.fill_lower_triangle_with_upper_triangle();
    let photometry = out.noise.fixed_view::<4, 2>(0, 2).into_owned();
    out.response
        .fixed_view_mut::<4, 2>(0, 2)
        .copy_from(&photometry);
    out.max = f64::from(f32::from_bits(max));
    out
}
