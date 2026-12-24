//! Exact Euclidean distance transform.
//!
//! Two passes over exact integers (Meijster, Roerdink and Hesselink 2000; the lower envelope
//! of parabolas is also that of Felzenszwalb and Huttenlocher 2012): the distance to the
//! nearest foreground pixel in each column, then, along each row, the smallest
//! `(x − u)² + g(u)²` over all columns `u`.

use crate::raster::{AsImageView, Image, ImageView};

/// Exact Euclidean distance transform.
///
/// Each pixel of the result is the distance, in pixels, between its centre and that of the
/// nearest foreground (`> 0`) pixel of `src`: 0 on the foreground, 1 beside it, √2 diagonally.
/// It is exact but for the rounding to `f32`. [`chamfer_distance`](super::chamfer_distance)
/// takes less than half the time and is up to 5.7 % off.
///
/// What lies outside the image is unknown and does not count. In an image without foreground
/// every pixel is [`f32::INFINITY`].
///
/// To measure *inside* a region, make its background the foreground of `src`.
///
/// # Example
/// ```
/// use vm_primitives::{Image, euclidean_distance};
///
/// let mut img = Image::<u8>::zeros(9, 9);
/// img.data_mut()[0] = 255;
/// let d = euclidean_distance(&img);
/// assert_eq!(d.data()[3 * 9 + 4], 5.0);
/// ```
pub fn euclidean_distance(src: impl AsImageView<Pixel = u8>) -> Image<f32> {
    let src = src.as_view();
    let mut scratch = DistanceScratch::default();
    scratch.transform(src);
    Image::from_vec(src.width(), src.height(), scratch.distances).expect("one value per pixel")
}

/// [`euclidean_distance`] for many small images, without new memory for each.
#[doc(hidden)]
#[derive(Default)]
pub struct DistanceScratch {
    distances: Vec<f32>,
    /// Rows to the nearest foreground above each pixel.
    gaps: Vec<u32>,
    last: Vec<u32>,
    /// Columns without foreground take no part.
    columns: Vec<usize>,
    envelope: Envelope,
}

impl DistanceScratch {
    /// The distances of `src`, row by row.
    pub fn transform(&mut self, src: ImageView<'_, u8>) -> &[f32] {
        let (w, h) = (src.width(), src.height());
        refill(&mut self.distances, w * h, f32::INFINITY);
        if w * h == 0 {
            return &self.distances;
        }
        // `far` is more than any distance.
        let far = (w + h) as u32;
        refill(&mut self.gaps, w * h, 0);
        refill(&mut self.last, w, far);
        let last = &mut self.last;
        for (y, gaps) in self.gaps.chunks_exact_mut(w).enumerate() {
            for ((last, g), &v) in last.iter_mut().zip(gaps).zip(src.row(y)) {
                *last = if v > 0 { 0 } else { (*last + 1).min(far) };
                *g = *last;
            }
        }
        // In a column with foreground, the last row is nearer to it than `far`.
        self.columns.clear();
        self.columns.extend((0..w).filter(|&x| last[x] < far));
        if self.columns.is_empty() {
            return &self.distances;
        }
        last.fill(far);
        let rows = self.gaps.chunks_exact(w);
        for (gaps, out) in rows.zip(self.distances.chunks_exact_mut(w)).rev() {
            for (last, &g) in last.iter_mut().zip(gaps) {
                *last = (*last + 1).min(g);
            }
            self.envelope.build(&self.columns, last, w);
            self.envelope.read(out);
        }
        &self.distances
    }
}

fn refill<T: Copy>(v: &mut Vec<T>, n: usize, value: T) {
    v.clear();
    v.resize(n, value);
}

/// The parabolas `(x − u)² + g(u)²` that are smallest somewhere along a row, from left to
/// right.
#[derive(Default)]
struct Envelope {
    pieces: Vec<Piece>,
}

struct Piece {
    /// The first pixel where this parabola is the smallest.
    from: i64,
    u: i64,
    /// `g(u)²`.
    height: i64,
}

impl Envelope {
    fn build(&mut self, columns: &[usize], gaps: &[u32], w: usize) {
        self.pieces.clear();
        for &u in columns {
            let g = i64::from(gaps[u]);
            let (u, height) = (u as i64, g * g);
            let from = loop {
                let Some(p) = self.pieces.last() else {
                    break 0;
                };
                // The first pixel where the new parabola is strictly lower. It is lower at
                // the piece's own start too when the piece is hidden from there on.
                let meet = u * u - p.u * p.u + height - p.height;
                let from = meet.div_euclid(2 * (u - p.u)) + 1;
                if from > p.from {
                    break from;
                }
                self.pieces.pop();
            };
            if from < w as i64 {
                self.pieces.push(Piece { from, u, height });
            }
        }
    }

    fn read(&self, out: &mut [f32]) {
        let ends = self.pieces.iter().skip(1).map(|p| p.from as usize);
        for (p, end) in self.pieces.iter().zip(ends.chain([out.len()])) {
            let from = p.from as usize;
            for (x, o) in out[from..end].iter_mut().enumerate() {
                let d = (from + x) as i64 - p.u;
                *o = ((d * d + p.height) as f64).sqrt() as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn by_definition(src: &Image<u8>) -> Image<f32> {
        let (w, h) = (src.width(), src.height());
        let seeds: Vec<(i64, i64)> = (0..w * h)
            .filter(|&i| src.data()[i] > 0)
            .map(|i| ((i % w) as i64, (i / w) as i64))
            .collect();
        Image::from_fn(w, h, |x, y| {
            let squares = seeds
                .iter()
                .map(|(u, v)| (x as i64 - u).pow(2) + (y as i64 - v).pow(2));
            squares
                .min()
                .map_or(f32::INFINITY, |d| (d as f64).sqrt() as f32)
        })
    }

    #[test]
    fn every_distance_is_exact() {
        let mut state = 0x9e37_79b9_u32;
        for (w, h) in [
            (0, 0),
            (0, 3),
            (3, 0),
            (1, 1),
            (1, 40),
            (40, 1),
            (41, 29),
            (120, 3),
        ] {
            for percent in [0, 1, 10, 50, 100] {
                let src = Image::from_fn(w, h, |_, _| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    u8::from((state >> 16) % 100 < percent)
                });
                let got = euclidean_distance(&src);
                assert_eq!(got, by_definition(&src), "{w}x{h}, {percent} %");
            }
        }
    }

    /// Squares beyond 2³² and beyond the whole numbers that `f32` holds.
    #[test]
    fn a_long_distance_does_not_overflow() {
        let mut src = Image::<u8>::zeros(100_000, 3);
        src.data_mut()[0] = 1;
        let d = euclidean_distance(&src);
        assert_eq!(d.data()[99_999], 99_999.0);
        assert_eq!(
            d.data()[3 * 100_000 - 1],
            (99_999f64.powi(2) + 4.0).sqrt() as f32
        );
    }

    #[test]
    fn a_strided_view_is_read_as_its_pixels() {
        let image = Image::from_fn(12, 9, |x, y| u8::from((x * 7 + y * 5) % 11 == 0));
        let part = image.as_view().subview(2, 1, 7, 6).unwrap();
        let copy = Image::from_fn(7, 6, |x, y| *part.get(x, y).unwrap());
        assert_eq!(euclidean_distance(part), by_definition(&copy));
    }
}
