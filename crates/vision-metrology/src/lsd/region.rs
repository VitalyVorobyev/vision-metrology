//! Line-support regions: growth from a seed, and refinement of a region that does not
//! fill its rectangle.

use super::field::LevelField;
use super::rect::Rect;

/// Grows regions over a [`LevelField`] and remembers which pixels are taken.
#[derive(Debug, Default)]
pub(super) struct RegionGrower {
    /// Pixels of the current region, in the order they were added.
    pub(super) region: Vec<u32>,
    /// Sum of the region's level-line vectors.
    direction: [f64; 2],
    used: Vec<bool>,
}

/// Part of the radius kept at each step of the refinement by distance.
const SHRINK: f64 = 0.75;

impl RegionGrower {
    pub(super) fn reset(&mut self, n: usize) {
        self.used.clear();
        self.used.resize(n, false);
        self.region.clear();
    }

    pub(super) fn is_used(&self, idx: u32) -> bool {
        self.used[idx as usize]
    }

    /// Grow an 8-connected region from `seed`, breadth first. A pixel joins while its level
    /// line is within the tolerance of the mean direction so far.
    pub(super) fn grow(&mut self, field: &LevelField, seed: u32, cos_tol: f64) {
        let (w, h) = (field.w, field.h);
        self.region.clear();
        self.region.push(seed);
        self.used[seed as usize] = true;
        let d = field.dir[seed as usize];
        let mut sum = [f64::from(d[0]), f64::from(d[1])];
        let mut bound = cos_tol * sum[0].hypot(sum[1]);

        // The region is its own queue.
        let mut head = 0;
        while head < self.region.len() {
            let i = self.region[head] as usize;
            head += 1;
            let (x, y) = (i % w, i / w);
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let j = ny * w + nx;
                    if self.used[j] {
                        continue;
                    }
                    let d = field.dir[j];
                    let (dx, dy) = (f64::from(d[0]), f64::from(d[1]));
                    // A pixel below the gradient floor has a zero vector, and `bound` is
                    // positive, so it never joins.
                    if dx * sum[0] + dy * sum[1] >= bound {
                        self.used[j] = true;
                        self.region.push(j as u32);
                        sum = [sum[0] + dx, sum[1] + dy];
                        bound = cos_tol * (sum[0] * sum[0] + sum[1] * sum[1]).sqrt();
                    }
                }
            }
        }
        self.direction = sum;
    }

    pub(super) fn rect(&self, field: &LevelField) -> Rect {
        Rect::fit(field, &self.region, self.direction)
    }

    fn density(&self, rect: &Rect) -> f64 {
        self.region.len() as f64 / rect.area()
    }

    /// The region's rectangle, once the region fills at least `density_th` of it.
    ///
    /// A region that bends round a corner or along a curve leaves its rectangle partly
    /// empty. It is grown again with a tolerance taken from the spread of the level lines
    /// near the seed, and if that is not enough, cut down to a radius around the seed.
    /// Pixels let go are free for later seeds. `None` when fewer than `min_size` pixels are
    /// left.
    pub(super) fn dense_rect(
        &mut self,
        field: &LevelField,
        density_th: f64,
        min_size: usize,
    ) -> Option<Rect> {
        let mut rect = self.rect(field);
        if self.density(&rect) >= density_th {
            return Some(rect);
        }

        let seed = self.region[0];
        let cos_tol = self.local_tolerance(field, rect.width()).cos();
        for &idx in &self.region {
            self.used[idx as usize] = false;
        }
        self.grow(field, seed, cos_tol);
        if self.region.len() < min_size {
            return None;
        }
        rect = self.rect(field);

        let (sx, sy) = field.xy(seed);
        let distance2 = |[x, y]: [f64; 2]| (x - sx).powi(2) + (y - sy).powi(2);
        let mut radius2 =
            distance2(rect.point(rect.along[0])).max(distance2(rect.point(rect.along[1])));
        while self.density(&rect) < density_th {
            radius2 *= SHRINK * SHRINK;
            let (used, direction) = (&mut self.used, &mut self.direction);
            self.region.retain(|&idx| {
                let (x, y) = field.xy(idx);
                let keep = distance2([x, y]) <= radius2;
                if !keep {
                    used[idx as usize] = false;
                    let d = field.dir[idx as usize];
                    direction[0] -= f64::from(d[0]);
                    direction[1] -= f64::from(d[1]);
                }
                keep
            });
            if self.region.len() < min_size {
                return None;
            }
            rect = self.rect(field);
        }
        Some(rect)
    }

    /// Twice the standard deviation of the level lines within `radius` of the seed.
    fn local_tolerance(&self, field: &LevelField, radius: f64) -> f64 {
        let seed = self.region[0];
        let (sx, sy) = field.xy(seed);
        let s = field.dir[seed as usize];
        let (mut n, mut sum, mut sum2) = (0.0f64, 0.0f64, 0.0f64);
        for &idx in &self.region {
            let (x, y) = field.xy(idx);
            if (x - sx).hypot(y - sy) < radius {
                let d = field.dir[idx as usize];
                let turn = f64::from((s[0] * d[1] - s[1] * d[0]).atan2(s[0] * d[0] + s[1] * d[1]));
                n += 1.0;
                sum += turn;
                sum2 += turn * turn;
            }
        }
        2.0 * (sum2 / n - (sum / n).powi(2)).max(0.0).sqrt()
    }
}
