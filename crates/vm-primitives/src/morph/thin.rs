//! Zhang-Suen binary thinning (skeletonization).
//!
//! Iteratively removes border pixels from foreground regions until only a
//! one-pixel-wide skeleton remains. The algorithm preserves connectivity.
//!
//! Reference: Zhang, T.Y. and Suen, C.Y. (1984). "A fast parallel algorithm
//! for thinning digital patterns." *Communications of the ACM*, 27(3), 236–239.
//!
//! # Example
//! ```
//! use vm_primitives::{Image, thin_binary};
//!
//! // A 3-pixel-wide horizontal bar.
//! let mut data = vec![0u8; 5 * 7];
//! for y in 1..=3 {
//!     for x in 0..7 {
//!         data[y * 7 + x] = 255;
//!     }
//! }
//! let img = Image::from_vec(7, 5, data).unwrap();
//! let skeleton = thin_binary(&img.as_view());
//! // The result is at most 1 pixel thick in the vertical direction.
//! for x in 1..6 {
//!     let col_count = (0..5)
//!         .filter(|&y| *skeleton.as_view().get(x, y).unwrap() > 0)
//!         .count();
//!     assert!(col_count <= 1, "column {x} has {col_count} foreground pixels");
//! }
//! ```

use crate::raster::{AsImageView, Image};

/// Zhang-Suen binary thinning.
///
/// Input: binary `u8` image where `> 0` is foreground.
/// Output: thinned skeleton as a binary `u8` image (`255` = foreground, `0` = background).
pub fn thin_binary(src: impl AsImageView<Pixel = u8>) -> Image<u8> {
    let src = src.as_view();
    let w = src.width();
    let h = src.height();

    if w == 0 || h == 0 {
        return Image::new_fill(w, h, 0u8);
    }

    // Working buffer: 1 = foreground, 0 = background (compact, stride-free).
    let mut buf: Vec<u8> = Vec::with_capacity(w * h);
    for y in 0..h {
        buf.extend(src.row(y).iter().map(|&v| u8::from(v > 0)));
    }

    // Only foreground can be removed, and a removed pixel never returns, so each pass
    // visits a shrinking list instead of the frame. Border pixels are never removed.
    let mut foreground: Vec<usize> = (1..h.max(2) - 1)
        .flat_map(|y| y * w + 1..(y + 1) * w - 1)
        .filter(|&i| buf[i] > 0)
        .collect();
    let mut removed = Vec::new();

    loop {
        let before = foreground.len();
        for sub in 0..2 {
            // Every pixel is judged on the state before this sub-iteration, so removals
            // are applied together afterwards.
            foreground.retain(|&i| {
                let keep = !is_removable(&buf, w, i, sub);
                if !keep {
                    removed.push(i);
                }
                keep
            });
            for i in removed.drain(..) {
                buf[i] = 0;
            }
        }
        if foreground.len() == before {
            break;
        }
    }

    for v in &mut buf {
        *v *= 255;
    }
    Image::from_vec(w, h, buf).expect("dimensions unchanged")
}

/// The Zhang-Suen removal test for the interior foreground pixel `i` in sub-iteration
/// `sub` (0 or 1).
#[inline]
fn is_removable(buf: &[u8], w: usize, i: usize, sub: usize) -> bool {
    let row = |start: usize| -> [u8; 3] { [buf[start], buf[start + 1], buf[start + 2]] };
    // Named as in the paper: p2 is north, then clockwise to p9, north-west.
    let [p9, p2, p3] = row(i - w - 1);
    let [p8, _, p4] = row(i - 1);
    let [p7, p6, p5] = row(i + w - 1);
    let neighbors = [p2, p3, p4, p5, p6, p7, p8, p9];

    // Condition A: 2 ≤ B(P1) ≤ 6 set neighbours.
    let b: u8 = neighbors.iter().sum();
    if !(2..=6).contains(&b) {
        return false;
    }
    // Condition B: A(P1) == 1, exactly one 0→1 transition around the pixel.
    if count_01_transitions(&neighbors) != 1 {
        return false;
    }
    if sub == 0 {
        p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0
    } else {
        p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0
    }
}

/// Count 0→1 transitions in the circular sequence of 8 neighbors.
#[inline]
fn count_01_transitions(n: &[u8; 8]) -> u32 {
    let mut count = 0u32;
    for i in 0..8 {
        let a = n[i];
        let b = n[(i + 1) % 8];
        if a == 0 && b != 0 {
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use crate::raster::Image;

    use super::thin_binary;

    fn make_hbar(w: usize, h: usize, y0: usize, y1: usize) -> Image<u8> {
        let mut data = vec![0u8; w * h];
        for y in y0..=y1 {
            for x in 0..w {
                data[y * w + x] = 255;
            }
        }
        Image::from_vec(w, h, data).unwrap()
    }

    #[test]
    fn thin_horizontal_bar_to_one_pixel() {
        // A 3-pixel-wide horizontal bar in a 9×7 image (y rows 2..=4).
        let img = make_hbar(9, 7, 2, 4);
        let skel = thin_binary(img.as_view());
        let v = skel.as_view();

        // Inner columns (x = 1..7) must have at most 1 foreground row.
        for x in 1..8 {
            let count = (0..7).filter(|&y| *v.get(x, y).unwrap() > 0).count();
            assert!(
                count <= 1,
                "column {x} has {count} fg pixels after thinning"
            );
        }
    }

    #[test]
    fn empty_image_returns_empty() {
        let img = Image::from_vec(5, 5, vec![0u8; 25]).unwrap();
        let skel = thin_binary(img.as_view());
        assert!(skel.data().iter().all(|&v| v == 0));
    }

    #[test]
    fn single_pixel_unchanged() {
        let mut data = vec![0u8; 5 * 5];
        data[2 * 5 + 2] = 255;
        let img = Image::from_vec(5, 5, data).unwrap();
        let skel = thin_binary(img.as_view());
        assert_eq!(*skel.as_view().get(2, 2).unwrap(), 255);
    }

    /// The published algorithm in its plainest form: scan the whole frame, mark, then
    /// clear the marks, until neither sub-iteration removes a pixel.
    fn thin_by_rescanning(img: &Image<u8>) -> Vec<u8> {
        let (w, h) = (img.width(), img.height());
        let mut on: Vec<bool> = img.data().iter().map(|&v| v > 0).collect();
        loop {
            let mut changed = false;
            for sub in 0..2 {
                let before = on.clone();
                for i in 0..w * h {
                    let (x, y) = (i % w, i / w);
                    if !before[i] || x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                        continue;
                    }
                    // Clockwise from north, closing the ring on north.
                    let ring = [
                        i - w,
                        i - w + 1,
                        i + 1,
                        i + w + 1,
                        i + w,
                        i + w - 1,
                        i - 1,
                        i - w - 1,
                        i - w,
                    ]
                    .map(|k| before[k]);
                    let set = ring[..8].iter().filter(|&&v| v).count();
                    let rises = ring.windows(2).filter(|p| !p[0] && p[1]).count();
                    let [north, east, south, west] = [ring[0], ring[2], ring[4], ring[6]];
                    let open = if sub == 0 {
                        !(north && east && south) && !(east && south && west)
                    } else {
                        !(north && east && west) && !(north && south && west)
                    };
                    if (2..=6).contains(&set) && rises == 1 && open {
                        on[i] = false;
                        changed = true;
                    }
                }
            }
            if !changed {
                return on.iter().map(|&v| if v { 255 } else { 0 }).collect();
            }
        }
    }

    #[test]
    fn matches_the_frame_rescanning_form() {
        let sizes = [
            (0, 0),
            (0, 4),
            (1, 1),
            (1, 9),
            (9, 1),
            (2, 2),
            (2, 7),
            (3, 3),
            (4, 3),
            (31, 18),
        ];
        let mut state = 11u32;
        for (w, h) in sizes {
            // Foreground share in tenths: empty, sparse, mostly filled and solid frames.
            for tenths in [0, 3, 6, 9, 10] {
                let img = Image::from_fn(w, h, |_, _| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    // Any non-zero value is foreground.
                    if (state >> 16) % 10 < tenths { 7u8 } else { 0 }
                });
                assert_eq!(
                    thin_binary(&img).data(),
                    thin_by_rescanning(&img),
                    "{w}x{h}, {tenths} tenths foreground"
                );
            }
        }
        // Thick shapes take many cycles, where the order of removal shows.
        let disc = Image::from_fn(40, 36, |x, y| {
            let (dx, dy) = (x as i32 - 19, y as i32 - 17);
            u8::from(dx * dx + dy * dy <= 200 && dx * dx + dy * dy >= 20)
        });
        assert_eq!(thin_binary(&disc).data(), thin_by_rescanning(&disc));
    }
}
