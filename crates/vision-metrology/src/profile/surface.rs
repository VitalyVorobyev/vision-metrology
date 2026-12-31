//! Plane, flatness and volume of a height map.

use nalgebra::RowVector3;
use vm_primitives::{Error, ImageView, Point3f};

use super::HeightMap;
use super::correlation::correlation;
use super::height::check_size;
use crate::fit::{FitConfig, PlaneFit, fit_plane};
use crate::relate::Measured;

/// How flat a surface is, from [`HeightMap::flatness`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Flatness {
    /// Width of the zone between two planes parallel to the fitted one that holds the cells. **A
    /// drawing limits this one.** Noise only makes it wider, by 6 to 8 times the scatter of a cell
    /// in all, so it has no standard deviation.
    pub zone: f64,
    /// The upper side of the zone over the fitted plane.
    pub highest: f64,
    /// The lower side, negative below the plane.
    pub lowest: f64,
    /// Cells under the mask with a height.
    pub n_cells: usize,
    /// Cells under the mask without one, which may hide a dent.
    pub n_missing: usize,
}

/// A volume over and under a plane, from [`HeightMap::volume`], in cubed units of the map.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Volume {
    /// Between the plane and the surface where that is above it. Noise around the plane adds to it
    /// and to [`below`](Self::below), about 0.4 of the scatter of a cell times the area; not to
    /// [`net`](Self::net).
    pub above: f64,
    /// Between the plane and the surface where that is below it, never negative.
    pub below: f64,
    /// `above` less `below`.
    pub net: Measured,
    /// Area of the cells with a height, laid flat on the `xy` plane.
    pub area: f64,
    /// Area of the cells under the mask without one. **Its volume is not in the result.**
    pub missing_area: f64,
}

/// The step from one plane to another, from [`plane_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlaneStep {
    /// Distance of the middle of the other region from the plane of the datum, positive above it.
    pub height: Measured,
    /// Angle between the planes in radians, 0 or more.
    pub angle: f64,
}

/// The step between two regions of a height map: how far the middle of the region of `other`, the
/// mean of its cells, lies from the plane `datum`, square to it.
///
/// ```
/// use vision_metrology::fit::FitConfig;
/// use vision_metrology::profile::{HeightGrid, HeightMap, plane_step};
/// use vision_metrology::{Image, Point2f, Vec2f};
///
/// // A pad 0.8 mm high on a plate, in cells of 0.1 by 0.5 mm.
/// let grid = HeightGrid { origin: Point2f::new(0.0, 0.0), step: Vec2f::new(0.1, 0.5), width: 80, height: 40 };
/// let pad = |x: usize, y: usize| (30..50).contains(&x) && (10..30).contains(&y);
/// let map = HeightMap::from_image(grid, &Image::from_fn(80, 40, |x, y| if pad(x, y) { 0.8 } else { 0.0 }))?;
///
/// let on_pad = Image::from_fn(80, 40, |x, y| if pad(x, y) { 255 } else { 0 });
/// let beside = Image::from_fn(80, 40, |x, y| if pad(x, y) { 0 } else { 255 });
/// let cfg = FitConfig::default();
/// let plate = map.plane(Some(beside.as_view()), &cfg)?;
/// let top = map.plane(Some(on_pad.as_view()), &cfg)?;
/// assert!((plane_step(&plate, &top).height.value - 0.8).abs() < 1e-6);
///
/// // 20 × 20 cells of 0.1 × 0.5 mm.
/// let volume = map.volume(&plate, Some(on_pad.as_view()))?;
/// assert!((volume.net.value - 0.8 * 2.0 * 10.0).abs() < 1e-4);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn plane_step(datum: &PlaneFit, other: &PlaneFit) -> PlaneStep {
    let [x, y] = other.center;
    let cosine = datum.cosine();
    let variance = |p: &PlaneFit| p.sigma_at(x, y).map(|s| (s * cosine).powi(2));
    PlaneStep {
        height: Measured::new(
            (other.height - datum.at(x, y)) * cosine,
            variance(datum).zip(variance(other)).map(|(a, b)| a + b),
            datum.status.and(other.status),
        ),
        angle: datum.normal().angle(&other.normal()),
    }
}

/// Rows and columns that the correlation is read from: more do not make it more exact.
const SAMPLED: usize = 128;

impl HeightMap {
    /// Calls `f` with the column, the row and the height of every cell under the mask.
    fn visit(
        &self,
        mask: Option<ImageView<'_, u8>>,
        mut f: impl FnMut(usize, usize, Option<f64>),
    ) -> Result<(), Error> {
        if let Some(m) = &mask {
            check_size(&self.grid, m.width(), m.height())?;
        }
        for row in 0..self.grid.height {
            let keep = mask.as_ref().map(|m| m.row(row));
            for (col, z) in self.z.as_view().row(row).iter().enumerate() {
                if keep.is_none_or(|k| k[col] != 0) {
                    f(col, row, Some(f64::from(*z)).filter(|z| z.is_finite()));
                }
            }
        }
        Ok(())
    }

    /// The plane through the cells under `mask`, non-zero inside, or through all.
    ///
    /// Its covariance allows for the correlation of neighbouring cells that their residuals show,
    /// along the rows and along the columns: cells of one profile share speckle, and a jolt of the
    /// feed moves a whole profile. A ripple of the surface counts as such noise too.
    ///
    /// The lengths of `cfg` are in the unit of the map.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] when the mask does not have the size of the map, and those of
    /// [`fit_plane`].
    pub fn plane(
        &self,
        mask: Option<ImageView<'_, u8>>,
        cfg: &FitConfig,
    ) -> Result<PlaneFit, Error> {
        let mut points = Vec::new();
        self.visit(mask, |col, row, z| {
            if let Some(z) = z {
                let p = self.center(col, row);
                points.push(Point3f::new(p.x, p.y, z as f32));
            }
        })?;
        let plane = fit_plane(&points, cfg)?;
        let factor = self.correlation(mask, &plane, cfg)?;
        Ok(plane.correlated(factor))
    }

    /// How many cells count as one: along a row times along a column.
    fn correlation(
        &self,
        mask: Option<ImageView<'_, u8>>,
        plane: &PlaneFit,
        cfg: &FitConfig,
    ) -> Result<f64, Error> {
        let (w, h) = (self.grid.width, self.grid.height);
        let every = |n: usize| n.div_ceil(SAMPLED);
        let (nr, nc) = (every(h), every(w));
        let mut rows = vec![vec![None; w]; h.div_ceil(nr)];
        let mut cols = vec![vec![None; h]; w.div_ceil(nc)];
        let cosine = plane.cosine();
        self.visit(mask, |col, row, z| {
            if row % nr != 0 && col % nc != 0 {
                return;
            }
            let [x, y] = self.place(col, row);
            let r = z.map(|z| (z - plane.at(x, y)) * cosine);
            // What a robust loss dropped took no part in the fit.
            let r = r.filter(|r| cfg.loss.weight(*r as f32) > 0.0);
            if row % nr == 0 {
                rows[row / nr][col] = r;
            }
            if col % nc == 0 {
                cols[col / nc][row] = r;
            }
        })?;
        let fitted = 3.0 / plane.n_used as f64;
        Ok(correlation(&rows, fitted) * correlation(&cols, fitted))
    }

    /// How flat the cells under `mask` are, about `plane`: the narrowest zone parallel to it that
    /// holds the `share` of them.
    ///
    /// With a `share` of 1 it holds all of them, also those that a robust loss dropped from the
    /// plane. One lost sample then makes it wide; 0.999 leaves out one cell in a thousand. The
    /// plane of least squares does not give the narrowest zone possible, as ISO 12781 asks for, so
    /// the value errs to the wide side.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when `share` is not above 0 and at most 1, [`Error::SizeMismatch`]
    /// for a mask of another size, and [`Error::InsufficientData`] when no cell under it has a
    /// height.
    pub fn flatness(
        &self,
        plane: &PlaneFit,
        mask: Option<ImageView<'_, u8>>,
        share: f64,
    ) -> Result<Flatness, Error> {
        if !(share > 0.0 && share <= 1.0) {
            return Err(Error::InvalidConfig(
                "height map: the share of a flatness must be above 0 and at most 1",
            ));
        }
        let cosine = plane.cosine();
        let mut heights = Vec::new();
        let mut n_missing = 0;
        self.visit(mask, |col, row, z| match z {
            Some(z) => {
                let [x, y] = self.place(col, row);
                heights.push((z - plane.at(x, y)) * cosine);
            }
            None => n_missing += 1,
        })?;
        let n = heights.len();
        if n == 0 {
            return Err(Error::InsufficientData { need: 1, got: 0 });
        }
        heights.sort_unstable_by(f64::total_cmp);
        // The cells of the zone are neighbours in this order.
        let held = ((share * n as f64).ceil() as usize).clamp(1, n);
        let (lowest, highest) = (0..=n - held)
            .map(|i| (heights[i], heights[i + held - 1]))
            .min_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
            .expect("at least one zone");
        Ok(Flatness {
            zone: highest - lowest,
            highest,
            lowest,
            n_cells: n,
            n_missing,
        })
    }

    /// Variance of the height of a cell under `mask` with the shape taken out: from the third
    /// differences of four cells in a row, which are 0 on any parabola. The larger of the two
    /// directions, because cells that share their noise differ by less. `None` for a few cells.
    fn scatter(&self, mask: Option<ImageView<'_, u8>>) -> Option<f64> {
        let h = self.grid.height;
        let z = self.z.as_view();
        let along = |right: usize, down: usize| {
            let mut squares = Vec::new();
            for row in 0..h.saturating_sub(3 * down) {
                // The four cells of every place in this row. NaN is a missing one.
                let four = |k: usize| z.row(row + k * down).get(k * right..).unwrap_or(&[]);
                let (a, b, c, d) = (four(0), four(1), four(2), four(3));
                let cells = a.iter().zip(b).zip(c).zip(d);
                let inside = |col: usize| {
                    let on = |k: usize| {
                        mask.as_ref()
                            .is_none_or(|m| m.row(row + k * down)[col + k * right] != 0)
                    };
                    mask.is_none() || (0..4).all(on)
                };
                for (col, (((a, b), c), d)) in cells.enumerate() {
                    let v = f64::from(a - d) + 3.0 * f64::from(c - b);
                    if v.is_finite() && inside(col) {
                        squares.push(v * v);
                    }
                }
            }
            if squares.len() < 20 {
                return None;
            }
            // Without those over an edge, which are beyond 5 standard deviations. The median of the
            // square of a normal number is 0.455 of its variance.
            let middle = squares.len() / 2;
            let median = *squares.select_nth_unstable_by(middle, f64::total_cmp).1;
            let kept = squares.iter().filter(|v| **v <= 25.0 * median / 0.455);
            let (sum, n) = kept.fold((0.0, 0.0), |(sum, n), v| (sum + v, n + 1.0));
            // 1 + 9 + 9 + 1.
            Some(sum / n / 20.0)
        };
        match (along(1, 0), along(0, 1)) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// The volume between the surface and `plane` under `mask`: a sum over the cells of the height
    /// over the plane times the area of a cell.
    ///
    /// Missing cells are not guessed; their area is beside the result. The standard deviation holds
    /// the error of the plane, which grows with the area, and the noise of the cells **under the
    /// mask**, with the shape taken out: on a slope the cells scatter more than on the plate. As many
    /// of them count as one as on the plane.
    ///
    /// On rendered scans it was 0.9 of the real scatter for a level plate, 1.1 for a dome of 0.5 mm
    /// and 1.2 for one of 1.5 mm. The error at the border of the mask, of half a cell times the
    /// height there, is not in it, nor is an error that all cells share.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] for a mask of another size.
    pub fn volume(
        &self,
        plane: &PlaneFit,
        mask: Option<ImageView<'_, u8>>,
    ) -> Result<Volume, Error> {
        let cell = f64::from(self.grid.step.x) * f64::from(self.grid.step.y);
        let (mut above, mut below) = (0.0, 0.0);
        let (mut n, mut missing) = (0.0, 0.0);
        let (mut sx, mut sy) = (0.0, 0.0);
        self.visit(mask, |col, row, z| {
            let Some(z) = z else {
                missing += 1.0;
                return;
            };
            let [x, y] = self.place(col, row);
            let h = z - plane.at(x, y);
            above += h.max(0.0);
            below += (-h).max(0.0);
            n += 1.0;
            sx += x - plane.center[0];
            sy += y - plane.center[1];
        })?;
        let g = RowVector3::new(n, sx, sy);
        // As many cells count as one as on the plane, and they scatter as those under the mask do.
        let of_plane = (plane.rms / plane.cosine()).powi(2);
        let louder = match self.scatter(mask) {
            Some(here) if of_plane > 0.0 => (here / of_plane).max(1.0),
            _ => 1.0,
        };
        let variance = plane.covariance().zip(plane.point_sigma());
        let variance = variance.map(|(c, s)| (g * c * g.transpose())[(0, 0)] + n * s * s * louder);
        Ok(Volume {
            above: above * cell,
            below: below * cell,
            net: Measured::new(
                (above - below) * cell,
                variance.map(|v| v * cell * cell),
                plane.status,
            ),
            area: n * cell,
            missing_area: missing * cell,
        })
    }
}
