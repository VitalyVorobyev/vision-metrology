//! The label map that labelling makes and that measuring regions takes.

use vm_primitives::Image;

/// Which region each pixel of an image belongs to.
///
/// Pixel value 0 is the background, or the ridge between two regions of a
/// [`watershed`](super::watershed). The regions are numbered from 1 to [`count`](Self::count).
///
/// [`label_connected_components`](super::label_connected_components),
/// [`watershed`](super::watershed) and [`grow_regions`](super::grow_regions) return one;
/// [`component_stats`](super::component_stats), [`blob_features`](super::blob_features) and
/// [`boundaries`](super::boundaries) take one. Labels from elsewhere, such as the instance
/// masks of a network, come in through [`LabelMap::new`].
#[derive(Debug, Clone, PartialEq)]
pub struct LabelMap {
    labels: Image<u32>,
    count: u32,
}

impl LabelMap {
    /// A label map from an image of labels, with 0 for the background.
    ///
    /// [`count`](Self::count) is the largest label. Numbers in between that no pixel has are
    /// regions without pixels, which every function here leaves out. They cost memory,
    /// about 200 bytes each in [`blob_features`](super::blob_features), so close
    /// large gaps with [`keep_regions`](super::keep_regions) first. A marker of -1, cast to
    /// `u32`, is such a label: set it to 0.
    ///
    /// # Example
    /// ```
    /// use vision_metrology::Image;
    /// use vision_metrology::segment::{LabelMap, component_stats};
    ///
    /// let labels = Image::from_vec(4, 1, vec![0u32, 2, 2, 1]).unwrap();
    /// let map = LabelMap::new(labels);
    /// assert_eq!(map.count(), 2);
    /// assert_eq!(component_stats(&map, 1)[1].pixel_count, 2);
    /// ```
    pub fn new(labels: Image<u32>) -> Self {
        let count = labels.data().iter().copied().max().unwrap_or(0);
        Self { labels, count }
    }

    /// The label of every pixel, 0 for the background.
    pub fn labels(&self) -> &Image<u32> {
        &self.labels
    }

    /// The labels, without the map.
    pub fn into_labels(self) -> Image<u32> {
        self.labels
    }

    /// The number of regions, which is also the largest label.
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Width of the image in pixels.
    pub fn width(&self) -> usize {
        self.labels.width()
    }

    /// Height of the image in pixels.
    pub fn height(&self) -> usize {
        self.labels.height()
    }
}

#[cfg(test)]
mod tests {
    use super::LabelMap;
    use crate::segment::{blob_features, boundaries, component_stats};
    use vm_primitives::{Connectivity, Image};

    #[test]
    fn numbers_without_pixels_are_left_out() {
        let map = LabelMap::new(Image::from_vec(3, 2, vec![0u32, 4, 4, 2, 0, 0]).unwrap());
        assert_eq!((map.count(), map.width(), map.height()), (4, 3, 2));
        let stats: Vec<u32> = component_stats(&map, 0).iter().map(|s| s.label).collect();
        let blobs: Vec<u32> = blob_features(&map, 0).iter().map(|b| b.label).collect();
        let loops: Vec<u32> = boundaries(&map, Connectivity::C8)
            .iter()
            .map(|l| l.label)
            .collect();
        assert_eq!((stats, blobs, loops), (vec![2, 4], vec![2, 4], vec![2, 4]));
    }

    #[test]
    fn a_map_without_regions_has_none() {
        for labels in [Image::new_fill(3, 2, 0u32), Image::new_fill(0, 5, 0)] {
            let map = LabelMap::new(labels);
            assert_eq!(map.count(), 0);
            assert!(component_stats(&map, 0).is_empty());
            assert!(blob_features(&map, 0).is_empty());
            assert!(boundaries(&map, Connectivity::C4).is_empty());
        }
    }
}
