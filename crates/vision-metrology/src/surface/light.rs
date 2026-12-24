use vm_primitives::{Error, ImageView, Pixel};

/// How the light of an image differs from that of the reference: `image ≈ gain · reference + offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LightFit {
    /// Factor of the grey levels. It is 1 where the reference is too even to tell a gain from an
    /// offset.
    pub gain: f32,
    /// Offset in grey levels of the image.
    pub offset: f32,
    /// Root mean square of what the fit leaves, in grey levels of the image, over the pixels used.
    pub rms: f32,
    /// Pixels used: those of an even grid of up to about 16 000 that agree with the fit.
    pub used: usize,
}

/// Pixels that the fit looks at, at most about this many.
const SAMPLES: usize = 1 << 14;
/// A pixel further from the fit than this many standard deviations is left out.
const CUT: f64 = 2.5;
/// The reference tells a gain where its own contrast is this many times the noise.
const CONTRAST: f64 = 3.0;

/// More of the contrast than this in disagreement, on the dark or the bright side, is no matter of light.
const DISAGREE: f64 = 0.25;

/// Reused from image to image.
#[derive(Debug, Clone, Default)]
pub(super) struct Scratch {
    points: Vec<(f64, f64)>,
    slopes: Vec<(f64, f64)>,
    residuals: Vec<f64>,
}

/// Fits gain and offset over the pixels that `judged` accepts, leaving out those that disagree.
pub(super) fn fit<P: Pixel>(
    image: &ImageView<'_, P>,
    mask: Option<&ImageView<'_, u8>>,
    reference: &[f32],
    judged: &[u8],
    scratch: &mut Scratch,
) -> Result<LightFit, Error> {
    let Scratch {
        points,
        slopes,
        residuals,
    } = scratch;
    let (w, h) = (image.width(), image.height());
    let usable =
        |x: usize, y: usize| judged[y * w + x] != 0 && mask.is_none_or(|m| m.row(y)[x] != 0);
    let total: usize = (0..h)
        .map(|y| (0..w).filter(|&x| usable(x, y)).count())
        .sum();
    // Of the usable pixels in reading order, every `step`-th: also a thin region is covered.
    let step = total.div_ceil(SAMPLES).max(1);
    points.clear();
    points.reserve(total / step + 1);
    let mut k = 0;
    for y in 0..h {
        let row = image.row(y);
        for x in 0..w {
            if usable(x, y) {
                if k % step == 0 {
                    let m = f64::from(reference[y * w + x]);
                    points.push((m, f64::from(row[x].to_f32())));
                }
                k += 1;
            }
        }
    }
    if points.len() < 8 {
        return Err(Error::InsufficientData {
            need: 8,
            got: points.len(),
        });
    }

    let mut gain = first_gain(points, slopes);
    residuals.clear();
    residuals.extend(points.iter().map(|&(m, v)| v - gain * m));
    let mut offset = median(residuals);
    // Refit to what agrees until the choice stands still.
    let mut fit = (0.0, 0);
    let mut limit = 0.0;
    for _ in 0..30 {
        residuals.clear();
        residuals.extend(points.iter().map(|&(m, v)| (v - gain * m - offset).abs()));
        let sigma = 1.4826 * median(residuals);
        // Half the pixels fit exactly on noise-free images.
        limit = (CUT * sigma).max(1e-6 * (gain * points[0].0).abs());
        let mut sums = Sums::default();
        for &(m, v) in points.iter() {
            if (v - gain * m - offset).abs() <= limit {
                sums.add(m, v);
            }
        }
        let next = sums.line();
        let same = (next.0 - gain).abs() <= 1e-9 && (next.1 - offset).abs() <= 1e-9;
        fit = (sums.rms(next.0, next.1), sums.n as usize);
        (gain, offset) = next;
        if same {
            break;
        }
    }
    if !(gain.is_finite() && offset.is_finite() && gain > 0.0) {
        return Err(Error::Degenerate(
            "the image does not brighten where the reference does, so no light fits it",
        ));
    }
    if disagreement(points, |&(m, v)| (v - gain * m - offset).abs() > limit) > DISAGREE {
        return Err(Error::Degenerate(
            "more than a quarter of the dark or of the bright side of the part does not fit one light",
        ));
    }
    Ok(LightFit {
        gain: gain as f32,
        offset: offset as f32,
        rms: fit.0 as f32,
        used: fit.1,
    })
}

/// The share of the pixels that `off` picks, in the darker or in the brighter half of the reference,
/// whichever is larger. A pixel weighs as much as it lies from the middle grey level: where a
/// small bright area alone tells the gain, a stain on half of it is half of the evidence. Takes `points`
/// sorted by the reference.
fn disagreement(points: &[(f64, f64)], off: impl Fn(&(f64, f64)) -> bool) -> f64 {
    let half = points.len() / 2;
    let middle = points[half].0;
    let share = |side: &[(f64, f64)]| {
        let (mut picked, mut all) = (0.0, 0.0);
        for p in side {
            let weight = (p.0 - middle).abs();
            all += weight;
            picked += if off(p) { weight } else { 0.0 };
        }
        if all > 0.0 {
            return picked / all;
        }
        side.iter().filter(|p| off(p)).count() as f64 / side.len() as f64
    };
    let (dark, bright) = points.split_at(half);
    share(dark).max(share(bright))
}

/// The median slope between each dark pixel of the reference and one brighter by half the ranks
/// (Theil), weighted by their distance. It holds while the pairs that a defect touches carry less than
/// half of the weight, which [`disagreement`] checks afterwards. Sorts `points`.
fn first_gain(points: &mut [(f64, f64)], slopes: &mut Vec<(f64, f64)>) -> f64 {
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (dark, bright) = points.split_at(points.len() / 2);
    slopes.clear();
    slopes.extend((dark.iter().zip(bright)).filter_map(|(a, b)| {
        let dm = b.0 - a.0;
        (dm > 0.0).then(|| ((b.1 - a.1) / dm, dm))
    }));
    slopes.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let half = 0.5 * slopes.iter().map(|s| s.1).sum::<f64>();
    let mut sum = 0.0;
    let mid = slopes.iter().find(|s| {
        sum += s.1;
        sum >= half
    });
    mid.map_or(1.0, |s| s.0)
}

fn median(v: &mut [f64]) -> f64 {
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// Moments of `(reference, image)` about their running means.
#[derive(Default)]
struct Sums {
    n: f64,
    m: f64,
    v: f64,
    mm: f64,
    mv: f64,
    vv: f64,
}

impl Sums {
    fn add(&mut self, m: f64, v: f64) {
        self.n += 1.0;
        let (dm, dv) = (m - self.m, v - self.v);
        self.m += dm / self.n;
        self.v += dv / self.n;
        self.mm += dm * (m - self.m);
        self.mv += dm * (v - self.v);
        self.vv += dv * (v - self.v);
    }

    /// Mean square of the residuals of a line through the means.
    fn left(&self, gain: f64) -> f64 {
        ((self.vv - 2.0 * gain * self.mv + gain * gain * self.mm) / self.n).max(0.0)
    }

    /// Gain and offset. The gain is 1 where the reference hardly varies: a slope through noise
    /// would come out near 0 and blow every deviation up.
    fn line(&self) -> (f64, f64) {
        let slope = self.mv / self.mm;
        // False for a flat reference, whose slope is NaN.
        let told = self.mm / self.n > CONTRAST * CONTRAST * self.left(slope);
        let gain = if told { slope } else { 1.0 };
        (gain, self.v - gain * self.m)
    }

    fn rms(&self, gain: f64, offset: f64) -> f64 {
        let bias = self.v - gain * self.m - offset;
        (self.left(gain) + bias * bias).sqrt()
    }
}
