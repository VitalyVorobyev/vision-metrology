//! Marker-based watershed segmentation of a relief: a gradient magnitude, or a negated
//! distance transform.
//!
//! Priority flood (Beucher-Meyer algorithm):
//! 1. Label each seed and queue its neighbours, 4-connected, with its label.
//! 2. Take the lowest pixel from the queue and queue its neighbours with its label.
//! 3. A pixel that a second front reaches while it is still in the queue is where the two
//!    meet: it becomes a boundary.
//!
//! Two properties of the order matter and are easy to get wrong:
//!
//! - **Ties break FIFO, not by pixel index.** Within a plateau every pixel has
//!   the same priority, so the tiebreak alone decides how the fronts advance.
//!   FIFO advances them in lock-step and partitions the plateau by geodesic
//!   distance from the seeds. Ordering by raster index instead lets the
//!   lowest-index seed run away and swallow the plateau.
//! - **A pixel enters the queue once**, with the label of the front that reaches it first.
//!   Every front finds the same priority there, so that one would leave the queue first too.
//!
//! The output is a [`LabelMap`]: a region has the number of its marker, counted from 1, and
//! the ridge between two regions is 0.

use vm_primitives::{AsImageView, Error, Image, ImageView};

use super::LabelMap;

/// The label of the ridge between two regions.
const BOUNDARY: u32 = 0;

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

/// Set in the rank of a pixel whose level other pixels have too.
const SHARED: u32 = 1 << 31;

/// The rank of every pixel, and the slots of a [`FloodQueue`] before the flood.
///
/// The slots are the pixels sorted by [`flood_level`], and the rank is the slot of the pixel. The
/// pixels of a [`SHARED`] level fill its slots as they come, so all of them have the last one as
/// their rank, and it holds the number of the next free one.
fn flood_order(relief: &ImageView<'_, f32>) -> (Vec<u32>, Vec<u32>) {
    const DIGIT: u32 = 11;
    const DIGITS: [u32; 3] = [32, 32 + DIGIT, 32 + 2 * DIGIT];
    let digit = |key: u64, shift: u32| (key >> shift) as usize & ((1 << DIGIT) - 1);

    // The level above the pixel index, in a radix sort by the level.
    let rows = (0..relief.height()).flat_map(|y| relief.row(y));
    let mut keys: Vec<u64> = (0u64..)
        .zip(rows)
        .map(|(i, &v)| u64::from(flood_level(v)) << 32 | i)
        .collect();
    let mut counts = [[0usize; 1 << DIGIT]; 3];
    for &key in &keys {
        for (count, shift) in counts.iter_mut().zip(DIGITS) {
            count[digit(key, shift)] += 1;
        }
    }
    let mut sorted = Vec::new();
    for (count, shift) in counts.iter_mut().zip(DIGITS) {
        if count.contains(&keys.len()) {
            continue; // the same digit in every key
        }
        let mut start = 0;
        for c in count.iter_mut() {
            start += std::mem::replace(c, start);
        }
        sorted.resize(keys.len(), 0);
        for &key in &keys {
            let slot = &mut count[digit(key, shift)];
            sorted[*slot] = key;
            *slot += 1;
        }
        std::mem::swap(&mut keys, &mut sorted);
    }

    let mut ranks = vec![0; keys.len()];
    let mut slots = vec![0; keys.len()];
    let mut start = 0;
    for level in keys.chunk_by(|a, b| a >> 32 == b >> 32) {
        let last = start + level.len() - 1;
        let (rank, slot) = match level {
            [key] => (last as u32, *key as u32),
            _ => (last as u32 | SHARED, start as u32),
        };
        for &key in level {
            ranks[key as u32 as usize] = rank;
        }
        slots[last] = slot;
        start = last + 1;
    }
    (ranks, slots)
}

/// Pixels in the order in which they flood: the lowest level first, and first in, first out
/// within a level. A pixel can enter once.
///
/// The next pixel is in the lowest occupied slot.
struct FloodQueue {
    /// See [`flood_order`].
    slots: Vec<u32>,
    /// `occupied[0]` has a bit for each slot with a waiting pixel, and `occupied[k + 1]` one for
    /// each word of `occupied[k]` that is not zero. The last has one word.
    occupied: Vec<Vec<u64>>,
}

impl FloodQueue {
    fn new(slots: Vec<u32>) -> Self {
        let mut occupied = vec![vec![0; slots.len().div_ceil(64)]];
        while let Some(below) = occupied.last().filter(|words| words.len() > 1) {
            occupied.push(vec![0; below.len().div_ceil(64)]);
        }
        Self { slots, occupied }
    }

    #[inline]
    fn push(&mut self, rank: u32, pixel: u32) {
        let mut at = rank as usize;
        // The slot of a level of its own has the pixel already. Not to touch it saves a cache
        // miss for most pixels of a photograph.
        if rank & SHARED != 0 {
            let last = (rank & !SHARED) as usize;
            at = self.slots[last] as usize;
            self.slots[last] += 1;
            self.slots[at] = pixel;
        }
        for words in &mut self.occupied {
            let word = &mut words[at / 64];
            let was_empty = *word == 0;
            *word |= 1 << (at % 64);
            if !was_empty {
                break;
            }
            at /= 64;
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<u32> {
        let mut at = 0;
        for words in self.occupied.iter().rev() {
            if words[at] == 0 {
                return None;
            }
            at = at * 64 + words[at].trailing_zeros() as usize;
        }
        let pixel = self.slots[at];
        for words in &mut self.occupied {
            words[at / 64] &= !(1 << (at % 64));
            if words[at / 64] != 0 {
                break;
            }
            at /= 64;
        }
        Some(pixel)
    }
}

/// A pixel of the flood.
#[derive(Clone, Copy)]
struct Cell {
    /// The rank while no front has reached the pixel, then [`QUEUED`], [`MET`] or [`FLOODED`].
    /// The queue needs the rank once, and a small cell keeps more of the flood in the cache.
    state: u32,
    /// The front that reached the pixel first.
    label: u32,
}

/// Every rank is below the three states.
const MAX_PIXELS: usize = (QUEUED - SHARED) as usize;
/// In the queue.
const QUEUED: u32 = u32::MAX - 2;
/// In the queue, and a second front has reached it.
const MET: u32 = u32::MAX - 1;
/// A seed, or out of the queue.
const FLOODED: u32 = u32::MAX;

/// The front of `label` reaches a pixel.
#[inline]
fn reach(cells: &mut [Cell], queue: &mut FloodQueue, pixel: usize, label: u32) {
    let cell = &mut cells[pixel];
    if cell.state < QUEUED {
        queue.push(cell.state, pixel as u32);
        *cell = Cell {
            state: QUEUED,
            label,
        };
    } else if (cell.state == QUEUED) & (cell.label != label) {
        // `&`: which of the two is false is hard to predict, and that one is false is not.
        cell.state = MET;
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
/// [`Error::InvalidConfig`] when a marker is outside the relief, two are on the same pixel, or
/// the relief has more than 2³¹ − 3 pixels.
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
    if n > MAX_PIXELS {
        return Err(Error::InvalidConfig("the relief has too many pixels"));
    }

    if markers.is_empty() {
        return Ok(LabelMap::new(Image::new_fill(w, h, BOUNDARY)));
    }

    let (ranks, slots) = flood_order(&relief);
    let mut cells: Vec<Cell> = ranks
        .into_iter()
        .map(|state| Cell { state, label: 0 })
        .collect();
    // A front never claims a seed, so all of them are labelled before any spreads.
    for (label, &(x, y)) in (1..).zip(markers) {
        if x >= w || y >= h {
            return Err(Error::InvalidConfig(
                "every watershed marker must be inside the relief",
            ));
        }
        let seed = &mut cells[y * w + x];
        if seed.state == FLOODED {
            return Err(Error::InvalidConfig(
                "two watershed markers are on the same pixel",
            ));
        }
        *seed = Cell {
            state: FLOODED,
            label,
        };
    }

    let mut queue = FloodQueue::new(slots);
    let spread = |cells: &mut [Cell], queue: &mut FloodQueue, pixel: usize, label: u32| {
        let (x, y) = (pixel % w, pixel / w);
        // Where neighbours have the same level, this order decides.
        if x > 0 {
            reach(cells, queue, pixel - 1, label);
        }
        if x + 1 < w {
            reach(cells, queue, pixel + 1, label);
        }
        if y > 0 {
            reach(cells, queue, pixel - w, label);
        }
        if y + 1 < h {
            reach(cells, queue, pixel + w, label);
        }
    };
    for (label, &(x, y)) in (1..).zip(markers) {
        spread(&mut cells, &mut queue, y * w + x, label);
    }
    while let Some(pixel) = queue.pop() {
        let pixel = pixel as usize;
        let Cell { state, label } = cells[pixel];
        cells[pixel] = Cell {
            state: FLOODED,
            label: if state == MET { BOUNDARY } else { label },
        };
        spread(&mut cells, &mut queue, pixel, label);
    }

    let labels = cells.iter().map(|cell| cell.label).collect();
    Ok(LabelMap::new(
        Image::from_vec(w, h, labels).expect("dimensions unchanged"),
    ))
}

#[cfg(test)]
mod tests {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    use vm_primitives::{Image, chamfer_distance};

    use super::watershed as try_watershed;
    use vm_primitives::{AsImageView, Error};

    fn watershed(relief: impl AsImageView<Pixel = f32>, seeds: &[(usize, usize)]) -> Image<u32> {
        try_watershed(relief, seeds)
            .expect("markers inside the relief")
            .into_labels()
    }

    /// One character per pixel: `#` for a boundary, else the label.
    fn render(labels: &Image<u32>) -> Vec<String> {
        let digit = |v: &u32| match *v {
            0 => '#',
            v => char::from(b'0' + v as u8),
        };
        let rows = labels.data().chunks(labels.width());
        rows.map(|row| row.iter().map(digit).collect()).collect()
    }

    /// A pixel must spread once: more often made a flat relief exponential in its size, so that a
    /// 14x14 one took 1.6 s. The front that arrives first claims column 63,
    /// and the two meet at 64.
    #[test]
    fn a_large_flat_image_is_not_exponential() {
        let labels = watershed(Image::new_fill(128, 128, 0.0f32), &[(0, 64), (127, 64)]);
        let want = Image::from_fn(128, 128, |x, _| match x {
            0..=63 => 1,
            64 => 0,
            _ => 2,
        });
        assert!(labels == want);
    }

    /// A relief of integers in `0..levels`, so that equal values are common.
    fn terrain(w: usize, h: usize, levels: u32) -> Image<f32> {
        let mut state = 0x9e37_79b9_u32;
        Image::from_fn(w, h, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) % levels) as f32
        })
    }

    /// The published algorithm in its plainest form: every arrival is a heap entry, and the
    /// arrival number breaks ties.
    fn flood_with_a_heap(relief: &Image<f32>, seeds: &[(usize, usize)]) -> Vec<u32> {
        let (w, h) = (relief.width(), relief.height());
        let mut labels = vec![None; w * h];
        for (label, &(x, y)) in (1u32..).zip(seeds) {
            labels[y * w + x] = Some(label);
        }
        let mut heap = BinaryHeap::new();
        let mut arrivals = 0;
        let mut spread = |heap: &mut BinaryHeap<_>, labels: &[Option<u32>], i: usize, label| {
            let (x, y) = (i % w, i / w);
            let sides = [
                (x > 0, i.wrapping_sub(1)),
                (x + 1 < w, i + 1),
                (y > 0, i.wrapping_sub(w)),
                (y + 1 < h, i + w),
            ];
            for (_, j) in sides.into_iter().filter(|s| s.0 && labels[s.1].is_none()) {
                arrivals += 1;
                let level = super::flood_level(relief.data()[j]);
                heap.push(Reverse((level, arrivals, j, label)));
            }
        };
        for (label, &(x, y)) in (1u32..).zip(seeds) {
            spread(&mut heap, &labels, y * w + x, label);
        }
        while let Some(Reverse((_, _, i, label))) = heap.pop() {
            match labels[i] {
                None => {
                    labels[i] = Some(label);
                    spread(&mut heap, &labels, i, label);
                }
                Some(first) if first != label => labels[i] = Some(0),
                Some(_) => {}
            }
        }
        labels.into_iter().map(|v| v.unwrap_or(0)).collect()
    }

    #[test]
    fn matches_the_flood_with_a_heap() {
        const ODD: [f32; 5] = [f32::NEG_INFINITY, -0.0, 0.0, f32::INFINITY, f32::NAN];
        for (w, h) in [(1, 1), (1, 70), (70, 1), (2, 3), (41, 29), (90, 77)] {
            // From one level for all to nearly one level for each pixel.
            for levels in [1, 3, 40, 1 << 16] {
                for odd in [false, true] {
                    let mut relief = terrain(w, h, levels);
                    for (i, v) in relief.data_mut().iter_mut().enumerate() {
                        *v = if odd && i % 7 == 3 {
                            ODD[i % 5]
                        } else {
                            *v * 0.37 - 4.0
                        };
                    }
                    let mut seeds: Vec<_> = (0..9).map(|k| (k * 31 % w, k * 17 % h)).collect();
                    seeds.sort_unstable();
                    seeds.dedup();
                    assert!(
                        watershed(&relief, &seeds).data() == flood_with_a_heap(&relief, &seeds),
                        "{w}x{h}, {levels} levels, non-finite values: {odd}"
                    );
                }
            }
        }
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
            render(&labels),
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
