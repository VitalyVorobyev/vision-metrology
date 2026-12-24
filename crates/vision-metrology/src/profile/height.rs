//! Height maps: a grid of heights from many profiles.

use nalgebra::Translation3;
use vm_primitives::{Error, Image, Isometry3f, Point2f, Point3f, Vec2f, Vec3f};

use crate::fit::PlaneFit;

/// The cells of a [`HeightMap`]: columns along `x` and rows along `y` of the frame of the map.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightGrid {
    /// Centre of the cell in column 0 and row 0, in the unit of the points, usually millimetres.
    pub origin: Point2f,
    /// Distance between columns and between rows, both positive. They may differ, as when the feed
    /// between two profiles is longer than the distance of two samples.
    pub step: Vec2f,
    /// Number of columns.
    pub width: usize,
    /// Number of rows.
    pub height: usize,
}

/// Heights `z` over a grid in `x` and `y`, from any number of profiles.
///
/// **A cell holds the mean of the samples whose `(x, y)` lies nearest to its centre**, and their
/// [number](Self::counts). At an edge that is a height between the two levels, which no part of the
/// surface has. A cell without a sample is missing: it is NaN in [`image`](Self::image) and 0 in
/// [`mask`](Self::mask), and nothing fills it but [`fill_holes`](Self::fill_holes).
///
/// On a slope a cell can be off by the slope times half a cell, because its samples do not lie at
/// its centre.
#[derive(Debug, Clone)]
pub struct HeightMap {
    pub(super) grid: HeightGrid,
    pub(super) z: Image<f32>,
    counts: Image<u32>,
}

/// Most cells of a map, at 8 bytes each.
const MAX_CELLS: usize = 1 << 28;

impl HeightMap {
    /// A map without samples.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a step that is not positive, a number that is not finite, or a
    /// grid without cells or with more than 2^28 of them, which take 2 GB.
    pub fn new(grid: HeightGrid) -> Result<Self, Error> {
        let numbers = [grid.origin.x, grid.origin.y, grid.step.x, grid.step.y];
        if !(numbers.iter().all(|v| v.is_finite()) && grid.step.x > 0.0 && grid.step.y > 0.0) {
            return Err(Error::InvalidConfig(
                "height map: the steps must be positive and the origin finite",
            ));
        }
        let cells = grid.width.checked_mul(grid.height);
        if !cells.is_some_and(|n| (1..=MAX_CELLS).contains(&n)) {
            return Err(Error::InvalidConfig(
                "height map: the grid has no cells, or more than 2^28",
            ));
        }
        Ok(Self {
            grid,
            z: Image::new_fill(grid.width, grid.height, f32::NAN),
            counts: Image::new_fill(grid.width, grid.height, 0),
        })
    }

    /// A map from heights that exist already, such as those of a scanner's own software. A value
    /// that is not finite is a missing cell; the others count as one sample.
    ///
    /// # Errors
    /// As [`new`](Self::new), and [`Error::SizeMismatch`] when the image does not have the size of
    /// the grid.
    pub fn from_image(grid: HeightGrid, heights: &Image<f32>) -> Result<Self, Error> {
        let mut map = Self::new(grid)?;
        check_size(&grid, heights.width(), heights.height())?;
        let cells = map.z.data_mut().iter_mut().zip(map.counts.data_mut());
        for ((z, n), &v) in cells.zip(heights.data()) {
            if v.is_finite() {
                (*z, *n) = (v, 1);
            }
        }
        Ok(map)
    }

    /// Add samples, mapped by `map_from_points` into the frame of the map, and return how many lie
    /// in the grid. Those outside, and points that are not finite, are left out.
    ///
    /// Points that [`laser_line_to_profile`](crate::metric::laser_line_to_profile) has put into the
    /// frame of the map already take the identity.
    pub fn add(&mut self, points: &[Point3f], map_from_points: &Isometry3f) -> usize {
        let g = self.grid;
        let (x0, y0) = (f64::from(g.origin.x), f64::from(g.origin.y));
        let (sx, sy) = (f64::from(g.step.x), f64::from(g.step.y));
        let pose = map_from_points.cast::<f64>();
        let mut added = 0;
        for p in points {
            let p = pose * p.cast::<f64>();
            let (col, row) = (((p.x - x0) / sx).round(), ((p.y - y0) / sy).round());
            let inside = col >= 0.0 && row >= 0.0 && col < g.width as f64 && row < g.height as f64;
            if !(inside && p.z.is_finite()) {
                continue;
            }
            let i = row as usize * g.width + col as usize;
            let (z, n) = (&mut self.z.data_mut()[i], &mut self.counts.data_mut()[i]);
            *z = if *n == 0 {
                p.z as f32
            } else {
                (f64::from(*z) + (p.z - f64::from(*z)) / f64::from(*n + 1)) as f32
            };
            *n = n.saturating_add(1);
            added += 1;
        }
        added
    }

    /// Add the samples of one profile of a scan at the reading `position` of an encoder, and return
    /// how many lie in the grid.
    ///
    /// `feed` is the way of the head over the part for one unit of the encoder, in the frame of the
    /// map. When the part moves under a fixed head it is the way of the part with the opposite
    /// sign. For a constant feed `position` is the number of the profile.
    pub fn add_at(&mut self, points: &[Point3f], feed: Vec3f, position: f64) -> usize {
        let way = (feed.cast::<f64>() * position).cast::<f32>();
        self.add(points, &Isometry3f::from(Translation3::from(way)))
    }

    /// The cells.
    pub fn grid(&self) -> HeightGrid {
        self.grid
    }

    /// The heights, NaN where a cell is missing.
    ///
    /// **No operator measures over a missing cell**, but they differ in what they do instead:
    ///
    /// - `segment::threshold_binary`, `threshold_band` and `threshold_hysteresis` make it
    ///   background, and `otsu_threshold` leaves it out.
    /// - `segment::threshold_local_contrast`, `gray_features` over a region that holds one,
    ///   `iso_contours` and `corr::find` return an error.
    /// - `Edge2DDetector` and a `measure::Caliper` find no edge at it, and the others as usual.
    /// - `filter::gaussian` spreads it over its window.
    ///
    /// Fill [small holes](Self::fill_holes) first where that is in the way. The labelling and the
    /// morphology take `u8`: use [`between`](Self::between).
    pub fn image(&self) -> &Image<f32> {
        &self.z
    }

    /// Samples in each cell. 0 is a missing cell, or one that was filled.
    pub fn counts(&self) -> &Image<u32> {
        &self.counts
    }

    /// 255 where a cell has a height and 0 where it is missing.
    pub fn mask(&self) -> Image<u8> {
        self.between(f32::NEG_INFINITY, f32::INFINITY)
    }

    /// 255 where the height lies from `low` to `high`, both included, and 0 elsewhere and where it
    /// is missing: a region for `segment::label_connected_components`, `morph` or a mask here.
    pub fn between(&self, low: f32, high: f32) -> Image<u8> {
        let data = self.z.data().iter();
        let data = data.map(|z| if *z >= low && *z <= high { 255 } else { 0 });
        Image::from_vec(self.grid.width, self.grid.height, data.collect())
            .expect("one value per cell")
    }

    /// Height of a cell. `None` where it is missing or outside the grid.
    pub fn get(&self, col: usize, row: usize) -> Option<f32> {
        self.z
            .as_view()
            .get(col, row)
            .copied()
            .filter(|z| z.is_finite())
    }

    /// Centre of a cell in the frame of the map.
    pub fn center(&self, col: usize, row: usize) -> Point2f {
        let [x, y] = self.place(col, row);
        Point2f::new(x as f32, y as f32)
    }

    pub(super) fn place(&self, col: usize, row: usize) -> [f64; 2] {
        let g = &self.grid;
        [
            f64::from(g.origin.x) + f64::from(g.step.x) * col as f64,
            f64::from(g.origin.y) + f64::from(g.step.y) * row as f64,
        ]
    }

    /// The map of the distances from `plane`, square to it and positive above.
    pub fn over(&self, plane: &PlaneFit) -> Self {
        let mut out = self.clone();
        let cosine = plane.cosine();
        for (i, z) in out.z.data_mut().iter_mut().enumerate() {
            let [x, y] = self.place(i % self.grid.width, i / self.grid.width);
            *z = ((f64::from(*z) - plane.at(x, y)) * cosine) as f32;
        }
        out
    }

    /// The map with its small holes filled, for operators that do not allow missing cells.
    ///
    /// A hole is a set of missing cells joined by their sides. One of up to `max_cells` that does
    /// not touch the border of the grid takes the plane through the cells around it. **The filled
    /// heights are not measured**: their [count](Self::counts) stays 0, and [`plane`](Self::plane),
    /// [`flatness`](Self::flatness) and [`volume`](Self::volume) treat them as any other, so call
    /// those before.
    pub fn fill_holes(&self, max_cells: usize) -> Self {
        let (w, h) = (self.grid.width, self.grid.height);
        let mut out = self.clone();
        let missing = |i: usize| self.z.data()[i].is_nan();
        let mut seen = vec![false; w * h];
        let mut hole = Vec::new();
        for start in 0..w * h {
            if seen[start] || !missing(start) {
                continue;
            }
            hole.clear();
            hole.push(start);
            seen[start] = true;
            let mut open = false;
            let mut next = 0;
            while let Some(&i) = hole.get(next) {
                next += 1;
                let (x, y) = (i % w, i / w);
                open |= x == 0 || y == 0 || x + 1 == w || y + 1 == h;
                let sides = [
                    (x > 0).then(|| i - 1),
                    (x + 1 < w).then(|| i + 1),
                    (y > 0).then(|| i - w),
                    (y + 1 < h).then(|| i + w),
                ];
                for j in sides.into_iter().flatten() {
                    if !seen[j] && missing(j) {
                        seen[j] = true;
                        hole.push(j);
                    }
                }
            }
            if open || hole.len() > max_cells {
                continue;
            }
            let ring = self.around(&hole);
            // Cells round a hole are never on one line.
            let Ok(plane) = crate::fit::fit_plane(&ring, &crate::fit::FitConfig::default()) else {
                continue;
            };
            for &i in &hole {
                out.z.data_mut()[i] = plane.at((i % w) as f64, (i / w) as f64) as f32;
            }
        }
        out
    }

    /// The cells with a height beside those of `hole`, corners included, with their column and row
    /// as `x` and `y`.
    fn around(&self, hole: &[usize]) -> Vec<Point3f> {
        let w = self.grid.width;
        let mut ring: Vec<usize> = hole
            .iter()
            .flat_map(|&i| {
                [
                    i - w - 1,
                    i - w,
                    i - w + 1,
                    i - 1,
                    i + 1,
                    i + w - 1,
                    i + w,
                    i + w + 1,
                ]
            })
            .filter(|&i| !self.z.data()[i].is_nan())
            .collect();
        ring.sort_unstable();
        ring.dedup();
        ring.iter()
            .map(|&i| Point3f::new((i % w) as f32, (i / w) as f32, self.z.data()[i]))
            .collect()
    }
}

/// As [`Error::SizeMismatch`] by the number of cells, or by the width when these agree.
pub(super) fn check_size(grid: &HeightGrid, width: usize, height: usize) -> Result<(), Error> {
    if (width, height) == (grid.width, grid.height) {
        return Ok(());
    }
    let (expected, actual) = (grid.width * grid.height, width * height);
    Err(if expected == actual {
        Error::SizeMismatch {
            expected: grid.width,
            actual: width,
        }
    } else {
        Error::SizeMismatch { expected, actual }
    })
}
