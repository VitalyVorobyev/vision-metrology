//! Keeping some regions of a label map and numbering them anew.

use vm_primitives::Image;

use super::LabelMap;

/// Keep the regions with the given labels, and number them anew without gaps.
///
/// The kept regions get the numbers from 1 in the order of their old labels; everything else
/// becomes background. Labels that the map does not have, 0 included, are ignored, and one
/// that is given twice counts once.
///
/// Choose the labels from any measurement of the regions, such as
/// [`blob_features`](super::blob_features) or [`gray_features`](super::gray_features). A
/// measurement keeps its old label, so measure again when you need both together.
///
/// To close the gaps in a map from elsewhere, keep all of it:
/// `keep_regions(&map, map.labels().data().iter().copied())`.
///
/// # Example
/// ```
/// use vision_metrology::segment::{blob_features, keep_regions, label_connected_components};
/// use vision_metrology::{Connectivity, Image};
///
/// // A speck, a bar of 1×6 px and a square of 4×4 px.
/// let mask = Image::from_fn(20, 8, |x, y| {
///     let bar = y == 1 && (4..10).contains(&x);
///     let square = (12..16).contains(&x) && (2..6).contains(&y);
///     u8::from(bar || square || (x, y) == (1, 1))
/// });
/// let map = label_connected_components(&mask, Connectivity::C8);
/// let compact = blob_features(&map, 5)
///     .into_iter()
///     .filter(|b| b.elongation < 1.5)
///     .map(|b| b.label);
/// let squares = keep_regions(&map, compact);
/// assert_eq!((map.count(), squares.count()), (3, 1));
/// assert_eq!(squares.labels().data()[3 * 20 + 13], 1);
/// ```
pub fn keep_regions(labels: &LabelMap, keep: impl IntoIterator<Item = u32>) -> LabelMap {
    let keep = sorted(keep);
    select(labels, |label| keep.binary_search(&label).is_ok())
}

/// Remove the regions that touch the border of the image, and number the rest without gaps.
///
/// Such a region may go on outside, so its area and its shape are not known. The rest are
/// numbered as [`keep_regions`] does.
pub fn remove_border_regions(labels: &LabelMap) -> LabelMap {
    let (w, h) = (labels.width(), labels.height());
    if w == 0 || h == 0 {
        return labels.clone();
    }
    let data = labels.labels().data();
    let sides = data.chunks_exact(w).flat_map(|row| [row[0], row[w - 1]]);
    let ends = data[..w].iter().chain(&data[w * (h - 1)..]).copied();
    let cut = sorted(sides.chain(ends));
    select(labels, |label| cut.binary_search(&label).is_err())
}

/// Number the regions that `keep` accepts from 1, in the order of their labels.
///
/// Nothing here has the size of the largest label, so a map with large gaps costs no more.
fn select(labels: &LabelMap, keep: impl Fn(u32) -> bool) -> LabelMap {
    let old = labels.labels().data();
    let runs = old.chunk_by(|a, b| a == b);
    let present = sorted(runs.clone().map(|run| run[0]).filter(|&l| l > 0));
    let mut count = 0;
    let new: Vec<u32> = present
        .iter()
        .map(|&label| {
            let kept = keep(label);
            count += u32::from(kept);
            if kept { count } else { 0 }
        })
        .collect();
    let mut out = Vec::with_capacity(old.len());
    for run in runs {
        // The background is not in the list.
        let label = present.binary_search(&run[0]).map_or(0, |i| new[i]);
        out.resize(out.len() + run.len(), label);
    }
    let out = Image::from_vec(labels.width(), labels.height(), out);
    LabelMap::new(out.expect("one label per pixel"))
}

fn sorted(labels: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut all: Vec<u32> = labels.into_iter().collect();
    all.sort_unstable();
    all.dedup();
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(w: usize, h: usize, labels: &[u32]) -> LabelMap {
        LabelMap::new(Image::from_vec(w, h, labels.to_vec()).unwrap())
    }

    #[test]
    fn kept_regions_are_numbered_in_their_old_order() {
        let all = map(4, 2, &[5, 5, 0, 2, 9, 0, 7, 2]);
        let kept = keep_regions(&all, [9, 2, 2, 0, 5, 6, 100]);
        assert_eq!(kept.labels().data(), [2, 2, 0, 1, 3, 0, 0, 1]);
        assert_eq!(kept.count(), 3);
        assert_eq!(keep_regions(&all, []).count(), 0);
    }

    /// The largest label is `u32::MAX`, as a marker of -1 becomes.
    #[test]
    fn gaps_are_closed_whatever_their_size() {
        let sparse = map(3, 1, &[u32::MAX, 0, 70_000]);
        let all = keep_regions(&sparse, sparse.labels().data().iter().copied());
        assert_eq!(all.labels().data(), [2, 0, 1]);
    }

    #[test]
    fn regions_at_each_side_are_removed() {
        #[rustfmt::skip]
        let all = map(5, 5, &[
            0, 0, 1, 0, 0,
            0, 6, 0, 0, 0,
            2, 0, 5, 0, 3,
            0, 0, 5, 0, 0,
            0, 4, 0, 0, 0,
        ]);
        let inner = remove_border_regions(&all);
        #[rustfmt::skip]
        assert_eq!(inner.labels().data(), [
            0, 0, 0, 0, 0,
            0, 2, 0, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 0, 0, 0,
        ]);
        for (w, h) in [(0, 0), (0, 3), (3, 0), (1, 3), (3, 1)] {
            let full = LabelMap::new(Image::new_fill(w, h, 1));
            let left = remove_border_regions(&full);
            assert_eq!((left.count(), left.width(), left.height()), (0, w, h));
        }
    }
}
