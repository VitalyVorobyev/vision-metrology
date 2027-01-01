//! Sums over a stretch of points, from which the best line and the best circle follow in
//! constant time. Two neighbouring stretches add up, so no stretch is summed twice.

use vm_primitives::Point2f;

/// Vector from `a` to `b`, exact for `f32` coordinates of similar size.
pub(super) fn between(a: Point2f, b: Point2f) -> [f64; 2] {
    [
        f64::from(b.x) - f64::from(a.x),
        f64::from(b.y) - f64::from(a.y),
    ]
}

/// Sums over points relative to an origin that the caller keeps, `z = x² + y²`.
///
/// The origin is a point of the stretch, so the fourth powers stay as small as the stretch, and
/// where the contour lies in the image does not matter.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Moments {
    pub(super) n: f64,
    x: f64,
    y: f64,
    z: f64,
    xx: f64,
    xy: f64,
    yy: f64,
    xz: f64,
    yz: f64,
    zz: f64,
}

impl Moments {
    pub(super) fn add(&mut self, p: [f64; 2]) {
        self.count(p, 1.0);
    }

    pub(super) fn remove(&mut self, p: [f64; 2]) {
        self.count(p, -1.0);
    }

    fn count(&mut self, [x, y]: [f64; 2], times: f64) {
        let (wx, wy) = (times * x, times * y);
        let z = x * x + y * y;
        self.n += times;
        self.x += wx;
        self.y += wy;
        self.z += times * z;
        self.xx += wx * x;
        self.xy += wx * y;
        self.yy += wy * y;
        self.xz += wx * z;
        self.yz += wy * z;
        self.zz += times * z * z;
    }

    /// The sums of a stretch without the first part of it, about the same origin.
    pub(super) fn without(&self, part: &Self) -> Self {
        let (s, o) = (self, part);
        Self {
            n: s.n - o.n,
            x: s.x - o.x,
            y: s.y - o.y,
            z: s.z - o.z,
            xx: s.xx - o.xx,
            xy: s.xy - o.xy,
            yy: s.yy - o.yy,
            xz: s.xz - o.xz,
            yz: s.yz - o.yz,
            zz: s.zz - o.zz,
        }
    }

    /// The sums of both stretches, about the origin of `self`. The origin of `other` lies at `d`
    /// from it.
    pub(super) fn with(&self, other: &Self, [dx, dy]: [f64; 2]) -> Self {
        let o = other;
        let dd = dx * dx + dy * dy;
        let z = o.z + 2.0 * (dx * o.x + dy * o.y) + o.n * dd;
        let xz = o.xz + 2.0 * (dx * o.xx + dy * o.xy) + dd * o.x + dx * z;
        let yz = o.yz + 2.0 * (dx * o.xy + dy * o.yy) + dd * o.y + dy * z;
        let zz = o.zz
            + 4.0 * (dx * o.xz + dy * o.yz)
            + 4.0 * (dx * dx * o.xx + 2.0 * dx * dy * o.xy + dy * dy * o.yy)
            + 2.0 * dd * o.z
            + 4.0 * dd * (dx * o.x + dy * o.y)
            + o.n * dd * dd;
        Self {
            n: self.n + o.n,
            x: self.x + o.x + o.n * dx,
            y: self.y + o.y + o.n * dy,
            z: self.z + z,
            xx: self.xx + o.xx + 2.0 * dx * o.x + o.n * dx * dx,
            xy: self.xy + o.xy + dx * o.y + dy * o.x + o.n * dx * dy,
            yy: self.yy + o.yy + 2.0 * dy * o.y + o.n * dy * dy,
            xz: self.xz + xz,
            yz: self.yz + yz,
            zz: self.zz + zz,
        }
    }

    /// The same about the centroid, per point.
    pub(super) fn central(&self) -> Central {
        let n = self.n;
        let (mx, my, mz) = (self.x / n, self.y / n, self.z / n);
        let xx = self.xx / n - mx * mx;
        let xy = self.xy / n - mx * my;
        let yy = self.yy / n - my * my;
        let xz = self.xz / n - mx * mz;
        let yz = self.yz / n - my * mz;
        let zz = self.zz / n - mz * mz;
        Central {
            n,
            mean: [mx, my],
            xx,
            xy,
            yy,
            xz: xz - 2.0 * (mx * xx + my * xy),
            yz: yz - 2.0 * (mx * xy + my * yy),
            var_z: zz - 4.0 * (mx * xz + my * yz)
                + 4.0 * (mx * mx * xx + 2.0 * mx * my * xy + my * my * yy),
        }
    }
}

/// Second to fourth moments about the centroid, divided by the number of points.
#[derive(Debug, Clone, Copy)]
pub(super) struct Central {
    pub(super) n: f64,
    pub(super) mean: [f64; 2],
    xx: f64,
    xy: f64,
    yy: f64,
    xz: f64,
    yz: f64,
    /// Variance of the squared distance from the centroid.
    var_z: f64,
}

/// A circle that fits a stretch, about the origin of its [`Moments`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Round {
    pub(super) center: [f64; 2],
    pub(super) radius: f64,
    /// Sum of the squared distances of the points.
    pub(super) ssr: f64,
}

impl Central {
    /// Mean squared distance from the centroid.
    pub(super) fn spread(&self) -> f64 {
        self.xx + self.yy
    }

    /// Sum of the squared distances from the best line.
    pub(super) fn line_ssr(&self) -> f64 {
        let (d, s) = (self.xx - self.yy, 2.0 * self.xy);
        let root = (d * d + s * s).sqrt();
        (0.5 * self.n * (self.spread() - root)).max(0.0)
    }

    /// Unit direction of the best line.
    pub(super) fn direction(&self) -> [f64; 2] {
        let (s, c) = (0.5 * (2.0 * self.xy).atan2(self.xx - self.yy)).sin_cos();
        [c, s]
    }

    /// Taubin's circle. Its smallest eigenvalue is the mean squared distance to first order in
    /// the distances, which stay far below the radius here. `None` for points on a line.
    pub(super) fn circle(&self) -> Option<Round> {
        let mz = self.spread();
        let cov = self.xx * self.yy - self.xy * self.xy;
        let a3 = 4.0 * mz;
        let a2 = -(4.0 * mz * mz + self.var_z);
        let a1 = self.var_z * mz + 4.0 * cov * mz - self.xz * self.xz - self.yz * self.yz;
        let a0 = self.xz * (self.xz * self.yy - self.yz * self.xy)
            + self.yz * (self.yz * self.xx - self.xz * self.xy)
            - self.var_z * cov;
        // Newton from 0 climbs to the smallest root without passing it.
        let mut e = 0.0f64;
        for _ in 0..20 {
            let value = a0 + e * (a1 + e * (a2 + e * a3));
            let slope = a1 + e * (2.0 * a2 + 3.0 * e * a3);
            let next = e - value / slope;
            if !(next > e && next.is_finite()) {
                break;
            }
            let done = next - e <= 1e-9 * next;
            e = next;
            if done {
                break;
            }
        }
        let (xx, yy) = (self.xx - e, self.yy - e);
        let det = 2.0 * (xx * yy - self.xy * self.xy);
        let cx = (self.xz * yy - self.yz * self.xy) / det;
        let cy = (self.yz * xx - self.xz * self.xy) / det;
        let radius = (cx * cx + cy * cy + mz).sqrt();
        radius.is_finite().then_some(Round {
            center: [cx + self.mean[0], cy + self.mean[1]],
            radius,
            ssr: self.n * e,
        })
    }
}
