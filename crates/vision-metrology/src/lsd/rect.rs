//! The rectangle fitted to a line-support region, and its validation.

use super::field::LevelField;
use super::nfa::log10_nfa;

/// Half a pixel: a region's extent runs to the outer edges of its pixels, not to their
/// centres.
const FOOTPRINT: f64 = 0.5;

/// A directed rectangle: an axis through `center` and the extents along and across it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rect {
    /// Magnitude-weighted centroid of the region.
    pub(super) center: [f64; 2],
    /// Unit axis, pointing the way the region's level lines do.
    pub(super) axis: [f64; 2],
    /// Range of the pixel centres along the axis, relative to `center`.
    pub(super) along: [f64; 2],
    /// Range across the axis, with the pixel footprints.
    pub(super) across: [f64; 2],
}

impl Rect {
    /// Fit a rectangle to `region`. `direction` is the sum of its level-line vectors.
    pub(super) fn fit(field: &LevelField, region: &[u32], direction: [f64; 2]) -> Self {
        let (mut sx, mut sy, mut total) = (0.0f64, 0.0f64, 0.0f64);
        for &idx in region {
            let m = f64::from(field.mag[idx as usize]);
            let (x, y) = field.xy(idx);
            sx += m * x;
            sy += m * y;
            total += m;
        }
        let center = [sx / total, sy / total];

        let (mut ixx, mut iyy, mut ixy) = (0.0f64, 0.0f64, 0.0f64);
        for &idx in region {
            let m = f64::from(field.mag[idx as usize]);
            let (x, y) = field.xy(idx);
            let (dx, dy) = (x - center[0], y - center[1]);
            ixx += m * dx * dx;
            iyy += m * dy * dy;
            ixy += m * dx * dy;
        }
        // The axis of largest spread.
        let theta = 0.5 * f64::atan2(2.0 * ixy, ixx - iyy);
        let (sin, cos) = theta.sin_cos();
        let axis = if cos * direction[0] + sin * direction[1] < 0.0 {
            [-cos, -sin]
        } else {
            [cos, sin]
        };

        let mut rect = Self {
            center,
            axis,
            along: [f64::INFINITY, f64::NEG_INFINITY],
            across: [f64::INFINITY, f64::NEG_INFINITY],
        };
        for &idx in region {
            let (x, y) = field.xy(idx);
            let (a, c) = rect.project(x, y);
            rect.along = [rect.along[0].min(a), rect.along[1].max(a)];
            rect.across = [rect.across[0].min(c), rect.across[1].max(c)];
        }
        rect.across[0] -= FOOTPRINT;
        rect.across[1] += FOOTPRINT;
        rect
    }

    /// Coordinates of an image point along and across the axis.
    #[inline]
    fn project(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.center[0], y - self.center[1]);
        let [ax, ay] = self.axis;
        (dx * ax + dy * ay, dy * ax - dx * ay)
    }

    /// The point on the axis at `t` from the centre.
    pub(super) fn point(&self, t: f64) -> [f64; 2] {
        [
            self.center[0] + t * self.axis[0],
            self.center[1] + t * self.axis[1],
        ]
    }

    /// Distance between the outermost pixel centres.
    pub(super) fn length(&self) -> f64 {
        self.along[1] - self.along[0]
    }

    pub(super) fn width(&self) -> f64 {
        self.across[1] - self.across[0]
    }

    /// The area the region's pixels would fill if they were the whole rectangle.
    pub(super) fn area(&self) -> f64 {
        (self.length() + 2.0 * FOOTPRINT) * self.width()
    }

    /// Count the image pixels whose centre lies in the rectangle, and those of them whose
    /// level line is within `acos(cos_tol)` of the axis.
    pub(super) fn count(&self, field: &LevelField, cos_tol: f32) -> (u64, u64) {
        let [ax, ay] = self.axis;
        let along = [self.along[0] - FOOTPRINT, self.along[1] + FOOTPRINT];
        let (axis_x, axis_y) = (ax as f32, ay as f32);

        // The rows the rectangle's corners span.
        let corner_y = |a: f64, c: f64| self.center[1] + a * ay + c * ax;
        let mut rows = [f64::INFINITY, f64::NEG_INFINITY];
        for a in along {
            for c in self.across {
                let y = corner_y(a, c);
                rows = [rows[0].min(y), rows[1].max(y)];
            }
        }
        let y0 = rows[0].ceil().max(0.0) as usize;
        let y1 = rows[1].floor().min(field.h as f64 - 1.0);
        if y1 < 0.0 {
            return (0, 0);
        }

        let (mut n, mut k) = (0u64, 0u64);
        for y in y0..=y1 as usize {
            let dy = y as f64 - self.center[1];
            // Both coordinates are linear in x, so each bounds x to an interval.
            let mut xs = [0.0, field.w as f64 - 1.0];
            narrow(&mut xs, ax, dy * ay - self.center[0] * ax, along);
            narrow(&mut xs, -ay, dy * ax + self.center[0] * ay, self.across);
            let (x0, x1) = (xs[0].ceil(), xs[1].floor());
            if x0 > x1 {
                continue;
            }
            let row = &field.dir[y * field.w..][x0 as usize..=x1 as usize];
            n += row.len() as u64;
            k += row
                .iter()
                .filter(|d| d[0] * axis_x + d[1] * axis_y >= cos_tol)
                .count() as u64;
        }
        (n, k)
    }
}

/// Intersect `xs` with the solutions of `range[0] <= slope · x + offset <= range[1]`.
fn narrow(xs: &mut [f64; 2], slope: f64, offset: f64, range: [f64; 2]) {
    if slope.abs() < 1e-12 {
        if offset < range[0] || offset > range[1] {
            *xs = [f64::INFINITY, f64::NEG_INFINITY];
        }
        return;
    }
    let a = (range[0] - offset) / slope;
    let b = (range[1] - offset) / slope;
    xs[0] = xs[0].max(a.min(b));
    xs[1] = xs[1].min(a.max(b));
}

/// The a-contrario test: how many rectangles this well aligned would pure noise give.
#[derive(Debug, Clone, Copy)]
pub(super) struct Validator {
    /// `log10` of the number of rectangles tested.
    pub(super) log10_tests: f64,
    /// Accept below this `log10(NFA)`.
    pub(super) log_eps: f64,
}

/// How often each of the variations below is tried.
const STEPS: usize = 5;
/// Width taken off per step, in pixels.
const TRIM: f64 = 0.5;

impl Validator {
    fn log10_nfa(&self, rect: &Rect, field: &LevelField, p: f64) -> f64 {
        let cos_tol = (p * core::f64::consts::PI).cos() as f32;
        let (n, k) = rect.count(field, cos_tol);
        log10_nfa(self.log10_tests, n, k, p)
    }

    /// The rectangle's `log10(NFA)` at the probability `p` that a random level line is
    /// aligned. A rectangle that is not meaningful as fitted is tried with finer
    /// tolerances, then trimmed on both sides and on either one, and the best variant is
    /// kept. `log10_tests` accounts for the variants.
    pub(super) fn improve(&self, rect: &mut Rect, field: &LevelField, p: f64) -> f64 {
        let mut p = p;
        let mut best = self.log10_nfa(rect, field, p);
        if best < self.log_eps {
            return best;
        }
        best = self.finer(rect, field, &mut p, best);
        for sides in [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]] {
            if best < self.log_eps {
                return best;
            }
            let mut trimmed = *rect;
            for _ in 0..STEPS {
                if trimmed.width() - TRIM < 1.0 {
                    break;
                }
                trimmed.across[0] += TRIM * sides[0];
                trimmed.across[1] -= TRIM * sides[1];
                let v = self.log10_nfa(&trimmed, field, p);
                if v < best {
                    best = v;
                    *rect = trimmed;
                }
            }
        }
        if best < self.log_eps {
            return best;
        }
        self.finer(rect, field, &mut p, best)
    }

    fn finer(&self, rect: &Rect, field: &LevelField, p: &mut f64, mut best: f64) -> f64 {
        let mut finer = *p;
        for _ in 0..STEPS {
            finer *= 0.5;
            let v = self.log10_nfa(rect, field, finer);
            if v < best {
                best = v;
                *p = finer;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `count` walks rows by interval; compare with testing every pixel.
    #[test]
    fn count_matches_a_test_of_every_pixel() {
        let field = LevelField {
            w: 40,
            h: 30,
            dir: vec![[1.0, 0.0]; 1200],
            mag: vec![1.0; 1200],
            ..LevelField::default()
        };
        for step in 0..24 {
            let (sin, cos) = (f64::from(step) * 0.2617).sin_cos();
            for center in [[19.3, 14.1], [2.2, 27.6], [-6.0, 4.0]] {
                let rect = Rect {
                    center,
                    axis: [cos, sin],
                    along: [-11.2, 9.4],
                    across: [-2.3, 1.6],
                };
                let mut expected = 0;
                for y in 0..30 {
                    for x in 0..40 {
                        let (a, c) = rect.project(f64::from(x), f64::from(y));
                        expected +=
                            u64::from((-11.7..=9.9).contains(&a) && (-2.3..=1.6).contains(&c));
                    }
                }
                let (n, k) = rect.count(&field, 0.5);
                assert_eq!(n, expected, "step {step}, centre {center:?}");
                assert_eq!(k, if cos >= 0.5 { n } else { 0 });
            }
        }
    }
}
