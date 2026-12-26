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

    // Working buffer: the bits below, stride-free. Pixels on the border of the image are never
    // removed. They count as queued all the time, so nothing puts them in a list.
    let mut buf: Vec<u8> = Vec::with_capacity(w * h);
    for y in 0..h {
        buf.extend(src.row(y).iter().map(|&v| u8::from(v > 0)));
    }
    let queued = QUEUED[0] | QUEUED[1];
    for row in buf.chunks_exact_mut(w) {
        row[0] |= queued;
        row[w - 1] |= queued;
    }
    for v in buf[..w].iter_mut() {
        *v |= queued;
    }
    for v in &mut buf[(h - 1) * w..] {
        *v |= queued;
    }

    // The test of a pixel reads its 8 neighbours only. So a pixel that stays needs no other
    // test in the same sub-iteration until a neighbour goes, and one inside the shape needs
    // none before that: each sub-iteration has a list of the pixels to test.
    let mut edge = Vec::new();
    for y in 1..h.max(2) - 1 {
        for i in y * w + 1..(y + 1) * w - 1 {
            if buf[i] == ON && ring(&buf, w, i) != u8::MAX {
                buf[i] |= queued;
                edge.push(i);
            }
        }
    }
    let mut pending = [edge.clone(), edge];

    let mut removed = Vec::new();
    while pending.iter().any(|list| !list.is_empty()) {
        for sub in 0..2 {
            // Every pixel is judged on the state before this sub-iteration, so removals
            // are applied together afterwards.
            for i in pending[sub].drain(..) {
                buf[i] &= !QUEUED[sub];
                if buf[i] & ON != 0 && REMOVABLE[usize::from(ring(&buf, w, i))] & (1 << sub) != 0 {
                    removed.push(i);
                }
            }
            for &i in &removed {
                buf[i] &= !ON;
            }
            for i in removed.drain(..) {
                for j in neighbours(w, i) {
                    if buf[j] & ON == 0 {
                        continue;
                    }
                    for (list, bit) in pending.iter_mut().zip(QUEUED) {
                        if buf[j] & bit == 0 {
                            buf[j] |= bit;
                            list.push(j);
                        }
                    }
                }
            }
        }
    }

    for v in &mut buf {
        *v = (*v & ON) * 255;
    }
    Image::from_vec(w, h, buf).expect("dimensions unchanged")
}

/// A foreground pixel of the working buffer.
const ON: u8 = 1;
/// The pixel is in the list of sub-iteration 0 or 1.
const QUEUED: [u8; 2] = [2, 4];

/// The neighbours of the interior pixel `i`, clockwise from north: p2 to p9 of the paper.
#[inline]
fn neighbours(w: usize, i: usize) -> [usize; 8] {
    [
        i - w,
        i - w + 1,
        i + 1,
        i + w + 1,
        i + w,
        i + w - 1,
        i - 1,
        i - w - 1,
    ]
}

/// The foreground neighbours of the interior pixel `i`: bit `k` for [`neighbours`]`[k]`.
#[inline]
fn ring(buf: &[u8], w: usize, i: usize) -> u8 {
    let row = |start: usize| -> [u8; 3] { [buf[start], buf[start + 1], buf[start + 2]] };
    let [p9, p2, p3] = row(i - w - 1);
    let [p8, _, p4] = row(i - 1);
    let [p7, p6, p5] = row(i + w - 1);
    (p2 & ON)
        | (p3 & ON) << 1
        | (p4 & ON) << 2
        | (p5 & ON) << 3
        | (p6 & ON) << 4
        | (p7 & ON) << 5
        | (p8 & ON) << 6
        | (p9 & ON) << 7
}

/// The Zhang-Suen removal test of each [`ring`]: bit `sub` is set when sub-iteration `sub`
/// removes the pixel.
const REMOVABLE: [u8; 256] = {
    let mut table = [0; 256];
    let mut index = 0;
    while index < table.len() {
        let r = index as u8;
        // Condition A: 2 to 6 neighbours are set. Condition B: there is one step from
        // background to foreground around the pixel.
        let steps = (!r & r.rotate_right(1)).count_ones();
        if r.count_ones() >= 2 && r.count_ones() <= 6 && steps == 1 {
            let [north, east, south, west] = [r & 1, r >> 2 & 1, r >> 4 & 1, r >> 6 & 1];
            let first = north & east & south == 0 && east & south & west == 0;
            let second = north & east & west == 0 && north & south & west == 0;
            table[index] = first as u8 | (second as u8) << 1;
        }
        index += 1;
    }
    table
};

#[cfg(test)]
mod tests {
    use crate::raster::Image;

    use super::thin_binary;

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
        // A block with a comb on one side and holes: fronts meet from all directions.
        let block = Image::from_fn(75, 60, |x, y| {
            let hole = x % 23 < 2 && y % 19 < 3;
            let gap = x > 55 && y % 9 < 4;
            u8::from((3..72).contains(&x) && (2..58).contains(&y) && !hole && !gap)
        });
        assert_eq!(thin_binary(&block).data(), thin_by_rescanning(&block));
    }
}
