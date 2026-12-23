//! Marker-based watershed segmentation of a relief: a gradient magnitude, or a negated
//! distance transform.
//!
//! Uses a priority-queue flood-fill (Beucher-Meyer algorithm):
//! 1. Initialise: label each seed and push its unlabelled 4-neighbours.
//! 2. Pop the lowest pixel from the heap.
//!    - If it is a seed or already a boundary, skip it.
//!    - If a *different* label already claimed it, it is where two fronts met:
//!      mark it a boundary and stop.
//!    - If the *same* label already claimed it, the entry is a stale duplicate:
//!      drop it.
//!    - Otherwise label it and push its unlabelled 4-neighbours.
//!
//! Two properties of the ordering matter and are easy to get wrong:
//!
//! - **Ties break FIFO, not by pixel index.** Within a plateau every pixel has
//!   the same priority, so the tiebreak alone decides how the fronts advance.
//!   FIFO advances them in lock-step and partitions the plateau by geodesic
//!   distance from the seeds. Ordering by raster index instead lets the
//!   lowest-index seed run away and swallow the plateau.
//! - **A pixel propagates exactly once**, when it leaves `UNLABELLED`.
//!   Re-propagating on stale pops compounds heap entries along the front and
//!   makes the runtime exponential in the image size.
//!
//! The output is a [`LabelMap`]: a region has the number of its marker, counted from 1, and
//! the ridge between two regions is 0.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use vm_primitives::{AsImageView, Error, Image};

use super::LabelMap;

/// An integer that orders relief values the way they flood: `-inf`, the finite values with
/// `-0.0 == 0.0`, `+inf`, then every NaN alike.
///
/// The bits of an `f32` order like the value only for one sign. Negative values need all bits
/// flipped, and the others the sign bit set to land above them.
#[inline]
fn flood_level(v: f32) -> u32 {
    const SIGN: u32 = 1 << 31;
    if v.is_nan() {
        return u32::MAX;
    }
    // Adding +0.0 turns -0.0 into +0.0 and changes nothing else.
    let bits = (v + 0.0).to_bits();
    if bits & SIGN == 0 { bits | SIGN } else { !bits }
}

/// Heap entry. The lowest [`flood_level`] is popped first.
#[derive(Eq, PartialEq)]
struct Entry {
    priority: Reverse<u32>,
    /// Monotonic insertion counter, used to break priority ties in FIFO order.
    seq: u64,
    idx: usize,
    label: u32,
}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // `BinaryHeap` is a max-heap, so "greater" means "popped sooner".
        //
        // Primary: lower relief first (hence `Reverse`).
        //
        // Secondary: **FIFO** among equal levels, i.e. smaller `seq` is
        // greater. This is what makes plateaus come out right. On a flat
        // region every pixel has the same priority, so the tiebreak alone
        // decides the order the fronts advance in. FIFO advances every front
        // in lock-step, which partitions a plateau by geodesic distance from
        // the seeds -- the defining property of the Beucher-Meyer flood.
        // Breaking ties on `idx` instead would order the frontier by raster
        // position, letting the lowest-index seed run away and swallow the
        // whole plateau.
        //
        // `seq` is unique per push, so this is a total order and the output is
        // deterministic.
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Run marker-based watershed on a relief, flooding from the lowest values up.
///
/// Regions meet along the ridges of `relief`. A gradient magnitude puts the boundaries on
/// edges. A negated distance to the background splits touching parts at their
/// necks (second example).
///
/// Only the order of the values matters, so any finite values work, negative ones included,
/// and `-0.0` equals `0.0`. Negative infinity floods before every finite value, positive
/// infinity after them, and NaN last of all. Such pixels are still labelled: exclude pixels by
/// masking the result. Equal values flood in the order in which they are reached, so on a
/// plateau the boundary may lie elsewhere in a turned or mirrored image.
///
/// `markers` is a list of seed pixel coordinates `(x, y)` in pixel-center convention.
/// Each seed defines a distinct region: `markers[i]` gets label `i + 1`. The ridge between two
/// regions, one pixel wide, is 0. Without markers the whole map is 0.
///
/// # Errors
/// [`Error::InvalidConfig`] when a marker is outside the relief, or two are on the same pixel.
///
/// # Example
/// ```
/// use vision_metrology::Image;
/// use vision_metrology::segment::watershed;
///
/// // One row with a ridge in column 3, and a seed at each end.
/// let relief = Image::from_vec(7, 1, vec![0.0f32, 1.0, 2.0, 9.0, 2.0, 1.0, 0.0]).unwrap();
/// let map = watershed(&relief, &[(0, 0), (6, 0)])?;
/// assert_eq!(map.labels().data(), [1, 1, 1, 0, 2, 2, 2]);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
///
/// Two touching discs, split by the negated distance to the background:
/// ```
/// use vm_primitives::{Image, chamfer_distance};
/// use vision_metrology::segment::watershed;
///
/// let disc = |x: usize, cx: i32, y: usize| (x as i32 - cx).pow(2) + (y as i32 - 16).pow(2) <= 144;
/// // `chamfer_distance` measures to the nearest non-zero pixel, so the background is 255.
/// let background = Image::from_fn(54, 33, |x, y| {
///     if disc(x, 16, y) || disc(x, 36, y) { 0u8 } else { 255 }
/// });
/// let distance = chamfer_distance(&background);
/// let relief = Image::from_fn(54, 33, |x, y| -distance.data()[y * 54 + x]);
///
/// let map = watershed(&relief, &[(16, 16), (36, 16)])?;
/// let row = &map.labels().as_view().row(16)[24..29];
/// assert_eq!(row, [1, 1, 0, 2, 2]);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn watershed(
    relief: impl AsImageView<Pixel = f32>,
    markers: &[(usize, usize)],
) -> Result<LabelMap, Error> {
    let relief = relief.as_view();
    let w = relief.width();
    let h = relief.height();
    let n = w * h;

    const UNLABELLED: u32 = u32::MAX;
    const BOUNDARY: u32 = 0;

    if markers.is_empty() {
        return Ok(LabelMap::new(Image::new_fill(w, h, BOUNDARY)));
    }

    let mut labels = vec![UNLABELLED; n];
    // `is_seed[idx]` prevents seed pixels from being overwritten by competing fronts.
    let mut is_seed = vec![false; n];
    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    // Monotonic push counter backing the FIFO tiebreak in `Entry::cmp`.
    let mut seq: u64 = 0;

    // 4-connected offsets: (dx, dy).
    let offsets: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    // Seed initialisation: label seeds immediately, then push their neighbours.
    for (seed_label, &(sx, sy)) in (1u32..).zip(markers) {
        if sx >= w || sy >= h {
            return Err(Error::InvalidConfig(
                "every watershed marker must be inside the relief",
            ));
        }
        let idx = sy * w + sx;
        if is_seed[idx] {
            return Err(Error::InvalidConfig(
                "two watershed markers are on the same pixel",
            ));
        }
        labels[idx] = seed_label;
        is_seed[idx] = true;

        // Push 4-connected neighbours of each seed.
        let x = sx as isize;
        let y = sy as isize;
        for (dx, dy) in offsets {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let nidx = ny as usize * w + nx as usize;
            if labels[nidx] == UNLABELLED {
                let g = relief.get(nx as usize, ny as usize).expect("in-bounds");
                heap.push(Entry {
                    priority: Reverse(flood_level(*g)),
                    seq,
                    idx: nidx,
                    label: seed_label,
                });
                seq += 1;
            }
            // A neighbour that is already labelled is deliberately left alone.
            // It becomes a watershed pixel only if a competing front pops it
            // with a different label (handled at the top of this loop), which
            // is the Beucher-Meyer rule. Retroactively converting an already
            // claimed neighbour to BOUNDARY here instead would steal a pixel
            // from the front that legitimately reached it first, widening every
            // boundary to 2 px and biasing it toward the lower-numbered seed.
        }
    }

    while let Some(Entry { idx, label, .. }) = heap.pop() {
        let cur = labels[idx];
        // Skip seed pixels (inviolable) and already-resolved pixels.
        if is_seed[idx] || cur == BOUNDARY {
            continue;
        }
        if cur != UNLABELLED {
            // Already claimed. A competing front turns it into a boundary; a
            // stale duplicate entry from our own front is simply dropped.
            //
            // Dropping it is what keeps the algorithm near-linear. A pixel's
            // neighbours are pushed exactly once, at the moment it transitions
            // out of UNLABELLED. Labels only ever move
            // UNLABELLED -> label -> BOUNDARY and never back, so re-scanning on
            // a stale pop can never find a neighbour the first pop missed --
            // it only re-pushes entries, which compounds along the front and
            // makes the runtime exponential on plateaus (see the flat-image
            // regression test below).
            if cur != label {
                labels[idx] = BOUNDARY;
            }
            continue;
        }

        // First time we visit this pixel: label it, then propagate.
        labels[idx] = label;

        // Push unlabelled 4-connected neighbours.
        let x = (idx % w) as isize;
        let y = (idx / w) as isize;
        for (dx, dy) in offsets {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let nidx = ny as usize * w + nx as usize;
            let nlbl = labels[nidx];
            if nlbl == UNLABELLED {
                let g = relief.get(nx as usize, ny as usize).expect("in-bounds");
                heap.push(Entry {
                    priority: Reverse(flood_level(*g)),
                    seq,
                    idx: nidx,
                    label,
                });
                seq += 1;
            }
        }
    }

    // Any still-unlabelled pixels (isolated, unreachable) → boundary.
    for v in &mut labels {
        if *v == UNLABELLED {
            *v = BOUNDARY;
        }
    }

    Ok(LabelMap::new(
        Image::from_vec(w, h, labels).expect("dimensions unchanged"),
    ))
}

#[cfg(test)]
mod tests {
    use vm_primitives::{Image, chamfer_distance};

    use super::watershed as try_watershed;
    use vm_primitives::{AsImageView, Error};

    fn watershed(relief: impl AsImageView<Pixel = f32>, seeds: &[(usize, usize)]) -> Image<u32> {
        try_watershed(relief, seeds)
            .expect("markers inside the relief")
            .into_labels()
    }

    #[test]
    fn two_seeds_split_image() {
        // 11×1 gradient image (single row), all zeros.
        // Seeds at (0, 0) and (10, 0).
        // After flood: pixels 0..5 should be label 1, pixels 6..10 label 2,
        // with a boundary somewhere in the middle.
        let data = vec![0.0f32; 11];
        let grad = Image::from_vec(11, 1, data).unwrap();
        let labels = watershed(grad.as_view(), &[(0, 0), (10, 0)]);

        // On a flat gradient the fronts advance at equal speed, so the split
        // must land exactly on the geodesic midline: 0..=4 | boundary | 6..=10.
        assert_eq!(
            labels.data(),
            &[1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2],
            "flat 11x1 with seeds at both ends must split at the midline"
        );
    }

    /// Renders a label image as one char per pixel: `#` for boundary, else the
    /// label digit. Keeps the plateau expectations below readable.
    fn render(labels: &Image<u32>, w: usize, h: usize) -> Vec<String> {
        (0..h)
            .map(|y| {
                (0..w)
                    .map(|x| match labels.data()[y * w + x] {
                        0 => '#',
                        v => char::from(b'0' + v as u8),
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn flat_plateau_splits_at_geodesic_midline() {
        // Every pixel of a flat image has the same priority, so the tiebreak
        // alone decides how the fronts advance. FIFO order makes them advance
        // in lock-step, putting the boundary exactly halfway between the seeds.
        let grad = Image::from_vec(7, 7, vec![0.0f32; 7 * 7]).unwrap();

        let left_right = watershed(grad.as_view(), &[(0, 3), (6, 3)]);
        assert_eq!(
            render(&left_right, 7, 7),
            vec!["111#222"; 7],
            "seeds left and right of a plateau must give a vertical midline"
        );

        let top_bottom = watershed(grad.as_view(), &[(3, 0), (3, 6)]);
        assert_eq!(
            render(&top_bottom, 7, 7),
            vec![
                "1111111", "1111111", "1111111", "#######", "2222222", "2222222", "2222222"
            ],
            "seeds above and below a plateau must give a horizontal midline"
        );
    }

    #[test]
    fn flat_plateau_four_seeds_form_a_cross() {
        // Four corner seeds on a plateau partition it into four equal quadrants
        // separated by a one-pixel cross.
        let grad = Image::from_vec(9, 9, vec![0.0f32; 9 * 9]).unwrap();
        let labels = watershed(grad.as_view(), &[(0, 0), (8, 0), (0, 8), (8, 8)]);
        assert_eq!(
            render(&labels, 9, 9),
            vec![
                "1111#2222",
                "1111#2222",
                "1111#2222",
                "1111#2222",
                "#########",
                "3333#4444",
                "3333#4444",
                "3333#4444",
                "3333#4444",
            ],
            "four corner seeds must produce four equal quadrants and a 1-px cross"
        );
    }

    #[test]
    fn large_flat_image_is_not_exponential() {
        // Regression guard. A stale heap entry must not re-propagate: a pixel's
        // neighbours are pushed exactly once, when it leaves UNLABELLED.
        // Re-pushing on every stale pop compounds along the front and made this
        // exponential in the image size -- a 14x14 plateau took 1.6 s and
        // 1280x1024 never finished. A regression here manifests as a hang, so
        // this test is deliberately large enough that the old code could not
        // complete it.
        let (w, h) = (128, 128);
        let grad = Image::from_vec(w, h, vec![0.0f32; w * h]).unwrap();
        let labels = watershed(grad.as_view(), &[(0, 64), (127, 64)]);

        // Same midline property as the 7x7 case, at a size the old code could
        // not reach. With an even width the exact midpoint (63.5) falls between
        // pixels, so the front that arrives first claims through column 63 and
        // the collision lands on the single column 64.
        for y in 0..h {
            for x in 0..w {
                let got = labels.data()[y * w + x];
                let want = match x {
                    0..=63 => 1,
                    64 => 0,
                    _ => 2,
                };
                assert_eq!(got, want, "pixel ({x},{y}) on a 128x128 plateau");
            }
        }
    }

    #[test]
    fn output_is_deterministic() {
        // `seq` is unique per push, so `Entry::cmp` is a total order and repeated
        // runs must agree bit for bit.
        let w = 24;
        let grad = Image::from_vec(w, w, vec![0.0f32; w * w]).unwrap();
        let seeds = [(0, 0), (w - 1, 0), (w / 2, w - 1)];
        let a = watershed(grad.as_view(), &seeds);
        let b = watershed(grad.as_view(), &seeds);
        assert_eq!(a.data(), b.data(), "watershed output must be deterministic");
    }

    #[test]
    fn single_seed_labels_all_foreground() {
        // 5×5 image, single seed: all pixels get label 1.
        let data = vec![0.0f32; 5 * 5];
        let grad = Image::from_vec(5, 5, data).unwrap();
        let labels = watershed(grad.as_view(), &[(2, 2)]);
        assert!(
            labels.data().iter().all(|&v| v == 1),
            "single seed: all pixels get label 1"
        );
    }

    #[test]
    fn no_seeds_all_boundary() {
        // No markers: no region.
        let data = vec![0.0f32; 4 * 4];
        let grad = Image::from_vec(4, 4, data).unwrap();
        let labels = watershed(grad.as_view(), &[]);
        assert!(
            labels.data().iter().all(|&v| v == 0),
            "no seeds → all boundary"
        );
    }

    #[test]
    fn two_seeds_on_2d_image() {
        // 11×5 image, seeds at (0, 2) and (10, 2).
        // The seed pixels must retain their labels.
        let data = vec![0.0f32; 11 * 5];
        let grad = Image::from_vec(11, 5, data).unwrap();
        let labels = watershed(grad.as_view(), &[(0, 2), (10, 2)]);

        let seed0_label = *labels.as_view().get(0, 2).unwrap();
        let seed1_label = *labels.as_view().get(10, 2).unwrap();
        assert_eq!(seed0_label, 1, "the first seed is label 1");
        assert_eq!(seed1_label, 2, "the second seed is label 2");
        assert!(labels.data().contains(&0), "boundary must exist");
    }

    #[test]
    fn gradient_barrier_routes_flood() {
        // 9×1 image with high gradient at x=4 (the centre column).
        // Seeds at x=0 and x=8. The barrier should prevent one front from
        // crossing; at minimum a boundary is created near the barrier.
        let mut data = vec![0.0f32; 9];
        data[4] = 1000.0;
        let grad = Image::from_vec(9, 1, data).unwrap();
        let labels = watershed(grad.as_view(), &[(0, 0), (8, 0)]);
        // Seed pixels keep their labels.
        assert_eq!(*labels.as_view().get(0, 0).unwrap(), 1);
        assert_eq!(*labels.as_view().get(8, 0).unwrap(), 2);
    }

    /// A relief of integers in `0..levels`, so that equal values are common.
    fn terrain(w: usize, h: usize, levels: u32) -> Image<f32> {
        let mut state = 0x9e37_79b9_u32;
        Image::from_fn(w, h, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) % levels) as f32
        })
    }

    #[test]
    fn a_shifted_relief_floods_the_same() {
        // Only the order of the values matters, so subtracting a constant that `f32`
        // represents exactly must not move a single label.
        for (w, h) in [(37, 23), (1, 40), (40, 1)] {
            let relief = terrain(w, h, 9);
            let seeds = [(0, 0), (w - 1, h - 1), (w / 2, h / 2)];
            let want = watershed(&relief, &seeds);
            for shift in [4.0, 1000.0] {
                let moved = Image::from_fn(w, h, |x, y| relief.data()[y * w + x] - shift);
                let got = watershed(&moved, &seeds);
                assert!(got.data() == want.data(), "{w}x{h} shifted by -{shift}");
            }
        }
    }

    #[test]
    fn negated_distance_splits_touching_discs() {
        // (centre x, centre y, radius) of the two discs, and the x of the chord they share.
        let cases = [
            ([(20, 20, 12), (40, 20, 12)], 30.0),
            ([(22, 24, 14), (41, 24, 9)], 34.5),
        ];
        for (discs, neck) in cases {
            let (w, h) = (64, 48);
            let inside = |x: usize, y: usize, (cx, cy, r): (i32, i32, i32)| {
                (x as i32 - cx).pow(2) + (y as i32 - cy).pow(2) <= r * r
            };
            let part = |x: usize, y: usize| discs.iter().any(|&d| inside(x, y, d));
            let outside = Image::from_fn(w, h, |x, y| if part(x, y) { 0u8 } else { 255 });
            let depth = chamfer_distance(&outside);
            let relief = Image::from_fn(w, h, |x, y| -depth.data()[y * w + x]);

            let seeds = discs.map(|(cx, cy, _)| (cx as usize, cy as usize));
            let labels = watershed(&relief, &seeds);
            for y in 0..h {
                for x in 0..w {
                    let from_neck = x as f32 - neck;
                    if part(x, y) && from_neck.abs() > 1.5 {
                        let want = 1 + u32::from(from_neck > 0.0);
                        let got = labels.data()[y * w + x];
                        assert_eq!(got, want, "disc pixel ({x},{y}), neck at x = {neck}");
                    }
                }
            }
        }
    }

    #[test]
    fn negative_zero_equals_zero() {
        let row = |v: [f32; 7]| Image::from_vec(7, 1, v.to_vec()).unwrap();
        let mixed = row([0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0]);
        let labels = watershed(&mixed, &[(0, 0), (6, 0)]);
        assert_eq!(labels.data(), &[1, 1, 1, 0, 2, 2, 2]);
    }

    #[test]
    fn non_finite_values_flood_in_the_documented_order() {
        // A barrier on each side of a middle pixel at the lowest level: the front that crosses
        // the lower barrier claims the middle at once.
        let ascending = [
            f32::NEG_INFINITY,
            f32::MIN,
            -1.0,
            0.0,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        for (i, &low) in ascending.iter().enumerate() {
            for &high in &ascending[i + 1..] {
                let run = |left, right| {
                    let v = vec![0.0, left, f32::NEG_INFINITY, right, 0.0];
                    let relief = Image::from_vec(5, 1, v).unwrap();
                    watershed(&relief, &[(0, 0), (4, 0)]).data()[2]
                };
                assert_eq!(run(low, high), 1, "{low} floods before {high}");
                assert_eq!(run(high, low), 2, "{low} floods before {high}");
            }
        }
        // The sign and payload of a NaN do not matter.
        let v = vec![0.0, -f32::NAN, f32::NAN, f32::NAN, 0.0];
        let relief = Image::from_vec(5, 1, v).unwrap();
        let labels = watershed(&relief, &[(0, 0), (4, 0)]);
        assert_eq!(labels.data(), &[1, 1, 0, 2, 2]);
    }

    #[test]
    fn a_non_negative_relief_with_ties_keeps_its_labels() {
        let labels = watershed(terrain(16, 8, 4), &[(1, 1), (14, 2), (7, 7)]);
        assert_eq!(
            render(&labels, 16, 8),
            [
                "111111111111#222",
                "1111111111##2222",
                "11111111#1#22222",
                "1111111#2#222222",
                "1111111#22222222",
                "111111#222222222",
                "111111###2222222",
                "11111#33#2222222",
            ]
        );
    }

    #[test]
    fn empty_relief_gives_an_empty_label_image() {
        for (w, h) in [(0, 0), (0, 5), (5, 0)] {
            let relief = Image::from_vec(w, h, Vec::new()).unwrap();
            let labels = watershed(&relief, &[]);
            assert_eq!((labels.width(), labels.height()), (w, h));
        }
    }
    #[test]
    fn markers_that_cannot_seed_a_region_are_an_error() {
        let relief = Image::new_fill(4, 3, 0.0f32);
        for seeds in [
            &[(4, 0)][..],
            &[(0, 3)],
            &[(0, 0), (usize::MAX, usize::MAX)],
            &[(1, 1), (0, 0), (1, 1)],
        ] {
            let got = try_watershed(&relief, seeds);
            assert!(
                matches!(got, Err(Error::InvalidConfig(_))),
                "{seeds:?}: {got:?}"
            );
        }
        let empty = Image::new_fill(0, 0, 0.0f32);
        assert!(try_watershed(&empty, &[(0, 0)]).is_err());
    }

    #[test]
    fn every_marker_keeps_a_region() {
        // Seeds next to each other: all of them count, whatever their size.
        let relief = Image::new_fill(5, 1, 0.0f32);
        let map = try_watershed(&relief, &[(0, 0), (1, 0), (2, 0)]).unwrap();
        assert_eq!(map.count(), 3);
    }
}
