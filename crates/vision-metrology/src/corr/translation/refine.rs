use nalgebra::{Matrix4, Vector4};

use super::{
    TranslationTuning,
    plane::{Plane, all, any, sum},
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
    /// How many residuals start with the same [`COARSE_BITS`].
    counts: Vec<u32>,
}

impl Workspace {
    /// Reserve for images of `n` pixels, so that no refinement allocates.
    pub fn prepare(&mut self, n: usize) {
        self.residuals.clear();
        self.residuals.reserve(n);
        self.observations.clear();
        self.observations.reserve(n);
        self.counts.clear();
        self.counts.reserve(1 << COARSE_BITS);
    }
}

/// Freeze the observations: valid previous pixels whose current-image taps stay valid for
/// every shift within ±½ px of `centre`. The set then stays fixed while the shift moves, so
/// taps entering or leaving validity cannot make the objective chatter.
pub(super) fn freeze(
    a: &Plane,
    b: &Plane,
    centre: [f64; 2],
    region: [usize; 4],
    out: &mut Vec<bool>,
) -> usize {
    out.resize(a.w * a.h, false);
    let mut n = 0;
    for y in region[2]..region[3] {
        let row = y * a.w;
        let out = &mut out[row + region[0]..row + region[1]];
        out.fill(false);
        let (xs, window) = b.window_row(centre, y, region[0]..region[1]);
        let out = &mut out[xs.start - region[0]..][..xs.len()];
        for ((out, a), b) in out.iter_mut().zip(&a.valid[row..][xs]).zip(window) {
            *out = a & b;
        }
        n += out.iter().filter(|&&v| v).count();
    }
    n
}

/// Pixels that are computed together, in loops that can be vectorised.
const BLOCK: usize = 128;

/// The observations of up to [`BLOCK`] pixels of a row.
struct Observed<'a> {
    /// The previous image.
    u: &'a [f32],
    /// Whether to use the pixel. The others have finite values too.
    on: &'a [bool],
    /// The current image at the shifted pixels, and its derivatives.
    v: &'a [f32],
    gx: &'a [f32],
    gy: &'a [f32],
}

/// Calls `f` with every frozen pixel of `region`, for a shift within ±½ px of the centre that
/// the set was frozen about.
fn observations(
    a: &Plane,
    b: &Plane,
    p: [f64; 2],
    frozen: &[bool],
    region: [usize; 4],
    mut f: impl FnMut(Observed),
) {
    // A shift moves every pixel to the same place between its four taps.
    let whole = p.map(f64::floor);
    let [fx, fy] = [p[0] - whole[0], p[1] - whole[1]].map(|v| v as f32);
    let [dx, dy] = whole.map(|v| v as i64);
    // No pixel outside these is frozen: its taps are not in the image.
    let clip = |lo: usize, hi: usize, d: i64, size: usize| {
        let lo = (lo as i64).max(-d);
        lo as usize..(hi as i64).min(size as i64 - 1 - d).max(lo) as usize
    };
    let xs = clip(region[0], region[1], dx, b.w);
    let from = (xs.start as i64 + dx) as usize;
    let [mut v, mut gx, mut gy] = [[0.0f32; BLOCK]; 3];
    for y in clip(region[2], region[3], dy, b.h) {
        let row = y * a.w + xs.start..y * a.w + xs.end;
        let (on, u) = (&frozen[row.clone()], &a.data[row]);
        let top = (y as i64 + dy) as usize * b.w + from;
        let [top, below] = [top, top + b.w].map(|i| &b.data[i..=i + xs.len()]);
        for start in (0..xs.len()).step_by(BLOCK) {
            let block = start..(start + BLOCK).min(xs.len());
            let on = &on[block.clone()];
            if !any(on) {
                continue;
            }
            let right = block.start + 1..block.end + 1;
            let above = top[block.clone()].iter().zip(&top[right.clone()]);
            let under = below[block.clone()].iter().zip(&below[right]);
            let out = v.iter_mut().zip(&mut gx).zip(&mut gy);
            for (((v, gx), gy), ((a, b), (c, d))) in out.zip(above.zip(under)) {
                let (ab, cd) = (b - a, d - c);
                let (upper, lower) = (a + fx * ab, c + fx * cd);
                *v = upper + fy * (lower - upper);
                *gx = ab + fy * (cd - ab);
                *gy = lower - upper;
            }
            let len = on.len();
            f(Observed {
                u: &u[block],
                on,
                v: &v[..len],
                gx: &gx[..len],
                gy: &gy[..len],
            });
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
        counts,
    } = scratch;
    let [gain, offset] = photometry.map(|v| v as f32);
    let coarse = |r: f32| (r.to_bits() >> (32 - COARSE_BITS)) as usize;
    residuals.clear();
    counts.clear();
    counts.resize(1 << COARSE_BITS, 0);
    observations(a, b, p, frozen, region, |o| {
        let start = residuals.len();
        let pixels = o.v.iter().zip(o.u);
        residuals.extend(pixels.map(|(v, u)| (gain * v + offset - u).abs()));
        if !all(o.on) {
            keep(residuals, start, |i, _| o.on[i]);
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
    let mut support = freeze(a, b, centre, region, &mut scratch.observations);
    let mut cutoff = 0.0;
    let mut converged = false;
    for iteration in 0..tuning.iterations.get() {
        if (p[0] - centre[0]).abs() >= 0.5 || (p[1] - centre[1]).abs() >= 0.5 {
            centre = p;
            support = freeze(a, b, centre, region, &mut scratch.observations);
        }
        if support < min_support {
            return Err(TranslationStatus::InsufficientSupport);
        }
        if iteration < 2 {
            cutoff = tuning.huber as f64 * robust_scale(a, b, p, [gain, offset], region, scratch);
        }
        let photometry = [gain, offset, cutoff];
        let (h, rhs, _, _) = system(a, b, p, photometry, region, &scratch.observations);
        let Some(chol) = h.cholesky() else {
            return Err(TranslationStatus::LowTexture);
        };
        let inv = chol.inverse();
        // The top-left block of the full inverse is the inverse Schur complement,
        // so gain/offset degeneracy cannot masquerade as translation texture.
        let worst = 0.5 * (inv[(0, 0)] + inv[(1, 1)])
            + (0.25 * (inv[(0, 0)] - inv[(1, 1)]).powi(2) + inv[(0, 1)].powi(2)).sqrt();
        if !worst.is_finite()
            || worst <= 0.0
            || 1.0 / (worst * support as f64) < tuning.min_texture as f64
        {
            return Err(TranslationStatus::LowTexture);
        }
        let mut step = chol.solve(&rhs);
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
        support = freeze(a, b, p, region, &mut scratch.observations);
    }
    if support < min_support {
        return Err(TranslationStatus::InsufficientSupport);
    }
    let photometry = [gain, offset, cutoff];
    let (h, _, sum, max) = system(a, b, p, photometry, region, &scratch.observations);
    let inv = h.cholesky().ok_or(TranslationStatus::LowTexture)?.inverse();
    let variance = sum / (support.saturating_sub(4).max(1)) as f64;
    let covariance = [inv[(0, 0)], inv[(0, 1)], inv[(1, 1)]].map(|v| (v * variance) as f32);
    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(TranslationStatus::RefinementFailed);
    }
    Ok(Refined {
        p,
        gain,
        offset,
        n: support,
        rms: (sum / support as f64).sqrt(),
        max,
        covariance,
    })
}

/// The normal equations of one Gauss–Newton step for `(dx, dy, gain, offset)`, the sum of the
/// squared residuals and the largest one.
fn system(
    a: &Plane,
    b: &Plane,
    p: [f64; 2],
    photometry: [f64; 3],
    region: [usize; 4],
    frozen: &[bool],
) -> (Matrix4<f64>, Vector4<f64>, f64, f64) {
    let [gain, offset, cutoff] = photometry.map(|v| v as f32);
    let mut h = Matrix4::zeros();
    let mut rhs = Vector4::zeros();
    let mut squares = 0.0;
    // Residuals without their sign order like their bits.
    let mut max = 0u32;
    let [mut r, mut weight, mut weighted] = [[0.0f32; BLOCK]; 3];
    // The derivative of the residual by each parameter; by the offset it is 1.
    let mut j = [[1.0f32; BLOCK]; 4];
    let product = |a: f32, b: f32| f64::from(a * b);
    observations(a, b, p, frozen, region, |o| {
        let len = o.u.len();
        for ((r, on), (v, u)) in r.iter_mut().zip(o.on).zip(o.v.iter().zip(o.u)) {
            // 0 for the other pixels, which then count for nothing below.
            *r = f32::from(u8::from(*on)) * (gain * v + offset - u);
            max = max.max(r.abs().to_bits());
        }
        for ((weight, r), on) in weight.iter_mut().zip(&r).zip(o.on) {
            *weight = f32::from(u8::from(*on)) * (cutoff / r.abs().max(cutoff));
        }
        for (j, (values, scale)) in j.iter_mut().zip([(o.gx, gain), (o.gy, gain), (o.v, 1.0)]) {
            for (j, v) in j.iter_mut().zip(values) {
                *j = scale * v;
            }
        }
        let r = &r[..len];
        squares += sum(r, r, product);
        for row in 0..4 {
            for ((out, w), j) in weighted.iter_mut().zip(&weight[..len]).zip(&j[row]) {
                *out = w * j;
            }
            let weighted = &weighted[..len];
            for column in row..4 {
                h[(row, column)] += sum(weighted, &j[column][..len], product);
            }
            rhs[row] += sum(weighted, r, product);
        }
    });
    h.fill_lower_triangle_with_upper_triangle();
    (h, rhs, squares, f64::from(f32::from_bits(max)))
}
