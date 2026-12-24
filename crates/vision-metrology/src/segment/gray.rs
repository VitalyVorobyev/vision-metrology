//! Grey values under the regions of a label map.

use vm_primitives::{
    AsImageView, Error, Image, ImageView, Pixel, Point2f, StructuringElement, dilate_binary,
};

use super::window::Window;
use super::{ComponentStats, LabelMap, component_stats};

/// Configuration of [`gray_features`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayFeatureConfig {
    /// Regions with fewer pixels are left out. Default: 1.
    pub min_area: u32,
    /// Pixels up to this distance from any region are not part of a ring: the blur of an edge
    /// makes them neither object nor background. In pixels. Default: 2.
    pub ring_gap: usize,
    /// Width in pixels of the ring that a region is compared with, outside the gap. With 0
    /// there is no ring, and no contrast. Default: 3.
    pub ring_width: usize,
}

impl Default for GrayFeatureConfig {
    fn default() -> Self {
        Self {
            min_area: 1,
            ring_gap: 2,
            ring_width: 3,
        }
    }
}

/// The grey values of one region.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GrayFeatures {
    /// The region's label in the [`LabelMap`], from 1.
    pub label: u32,
    /// Number of pixels in the region.
    pub pixel_count: u32,
    /// Mean grey value.
    pub mean: f32,
    /// Standard deviation of the grey values about their mean, over all pixels of the region
    /// (divided by their number, not by one less).
    pub deviation: f32,
    /// Smallest grey value.
    pub min: f32,
    /// Largest grey value.
    pub max: f32,
    /// The mean position weighted with the grey values, in pixel-centre coordinates. For a
    /// bright spot on a black background it is steadier than the centroid of the pixels.
    /// `None` when a grey value is negative or all are 0. A bright background under the spot
    /// draws it towards the middle of the region: subtract it first.
    pub weighted_centroid: Option<Point2f>,
    /// Mean grey value of the region less that of the ring around it: positive for a region
    /// brighter than its surroundings. `None` when the ring has no pixel.
    pub contrast: Option<f32>,
}

/// The grey values of every region of a label map: mean, deviation, range, weighted centroid
/// and contrast to the surroundings.
///
/// `img` is the image that the labels were made from, or any other of the same size, such as
/// one taken under another light. The result is sorted by label. Labels that no pixel has are
/// left out.
///
/// The ring of a region holds the pixels no more than `ring_gap + ring_width` px from it
/// (between pixel centres) and more than `ring_gap` px from every region, itself included. So
/// a neighbour never counts as background, also when `min_area` leaves it out, and a region
/// between close neighbours may have no ring.
///
/// # Errors
/// [`Error::SizeMismatch`] when the image and the labels differ in size, and
/// [`Error::Degenerate`] when a pixel of a measured region or of its ring is not finite.
///
/// # Example
/// ```
/// use vision_metrology::segment::{GrayFeatureConfig, gray_features, label_connected_components};
/// use vision_metrology::{Connectivity, Image};
///
/// // A spot of level 90 on a background of 40.
/// let spot = |x: usize, y: usize| (8..12).contains(&x) && (6..9).contains(&y);
/// let img = Image::from_fn(20, 16, |x, y| if spot(x, y) { 90u8 } else { 40 });
/// let mask = Image::from_fn(20, 16, |x, y| u8::from(spot(x, y)));
/// let map = label_connected_components(&mask, Connectivity::C8);
/// let found = gray_features(&map, &img, &GrayFeatureConfig::default())?;
/// assert_eq!((found[0].mean, found[0].contrast), (90.0, Some(50.0)));
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn gray_features<P: Pixel>(
    labels: &LabelMap,
    img: impl AsImageView<Pixel = P>,
    cfg: &GrayFeatureConfig,
) -> Result<Vec<GrayFeatures>, Error> {
    let img = img.as_view();
    let (w, h) = (labels.width(), labels.height());
    if (img.width(), img.height()) != (w, h) {
        return Err(Error::SizeMismatch {
            expected: w * h,
            actual: img.width() * img.height(),
        });
    }
    // Farther than any pixel is far enough, and the sum cannot overflow.
    let gap = cfg.ring_gap.min(w + h);
    let reach = gap + cfg.ring_width.min(w + h);
    // Where no ring goes: the regions and the gap around them.
    let taken = (reach > gap).then(|| {
        let all = Window { x: 0, y: 0, w, h };
        dilate_binary(all.mask(labels, |l| l > 0), &StructuringElement::Disk(gap))
    });
    let measure = |region: &ComponentStats| {
        let (mean, mut features) = under(region, labels, &img)?;
        if let Some(taken) = &taken {
            let ring = ring_mean(region, labels, &img, taken, reach)?;
            features.contrast = ring.map(|ring| (mean - ring) as f32);
        }
        Ok(features)
    };
    component_stats(labels, cfg.min_area)
        .iter()
        .map(measure)
        .collect()
}

const NOT_FINITE: Error = Error::Degenerate("a pixel of a region or its ring is not finite");

/// The mean of a region before rounding, and all its features but the contrast.
fn under<P: Pixel>(
    region: &ComponentStats,
    labels: &LabelMap,
    img: &ImageView<'_, P>,
) -> Result<(f64, GrayFeatures), Error> {
    let window = Window::around(&region.bbox, 0);
    let (x0, y0) = (window.x as usize, window.y as usize);
    let own = labels.labels().as_view();
    // The value and the place in the window of each pixel of the region.
    let pixels = || {
        (0..window.h).flat_map(move |y| {
            let labels = &own.row(y0 + y)[x0..][..window.w];
            let values = &img.row(y0 + y)[x0..][..window.w];
            let row = labels.iter().zip(values).enumerate();
            row.filter(|(_, (l, _))| **l == region.label)
                .map(move |(x, (_, v))| (v.to_f32(), x as f64, y as f64))
        })
    };
    let n = f64::from(region.pixel_count);
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    let [mut sum, mut at_x, mut at_y] = [0.0f64; 3];
    for (v, x, y) in pixels() {
        if !v.is_finite() {
            return Err(NOT_FINITE);
        }
        (min, max) = (min.min(v), max.max(v));
        let v = f64::from(v);
        sum += v;
        at_x += v * x;
        at_y += v * y;
    }
    let mean = sum / n;
    let squares: f64 = pixels().map(|(v, ..)| (f64::from(v) - mean).powi(2)).sum();
    let weighted_centroid = (min >= 0.0 && sum > 0.0).then(|| {
        Point2f::new(
            (x0 as f64 + at_x / sum) as f32,
            (y0 as f64 + at_y / sum) as f32,
        )
    });
    let features = GrayFeatures {
        label: region.label,
        pixel_count: region.pixel_count,
        mean: mean as f32,
        deviation: (squares / n).sqrt() as f32,
        min,
        max,
        weighted_centroid,
        contrast: None,
    };
    Ok((mean, features))
}

/// The mean grey value of the pixels at most `reach` from a region and not `taken`.
fn ring_mean<P: Pixel>(
    region: &ComponentStats,
    labels: &LabelMap,
    img: &ImageView<'_, P>,
    taken: &Image<u8>,
    reach: usize,
) -> Result<Option<f64>, Error> {
    let window = Window::around(&region.bbox, reach).inside(img.width(), img.height());
    let own = window.mask(labels, |l| l == region.label);
    let near = dilate_binary(&own, &StructuringElement::Disk(reach));
    let (x0, y0) = (window.x as usize, window.y as usize);
    let (mut sum, mut n) = (0.0f64, 0u32);
    for y in 0..window.h {
        let taken = &taken.as_view().row(y0 + y)[x0..][..window.w];
        let values = &img.row(y0 + y)[x0..][..window.w];
        for ((&near, &taken), v) in near.as_view().row(y).iter().zip(taken).zip(values) {
            if near > 0 && taken == 0 {
                sum += f64::from(v.to_f32());
                n += 1;
            }
        }
    }
    if !sum.is_finite() {
        return Err(NOT_FINITE);
    }
    Ok((n > 0).then(|| sum / f64::from(n)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three regions, two of them close, and one at the border.
    fn scene() -> (LabelMap, Image<f32>) {
        let labels = Image::from_fn(40, 30, |x, y| {
            let disc =
                |cx: i32, cy: i32, r: i32| (x as i32 - cx).pow(2) + (y as i32 - cy).pow(2) <= r * r;
            match () {
                () if disc(10, 12, 4) => 1,
                () if disc(20, 12, 3) => 3,
                () if disc(39, 28, 5) => 2,
                () => 0,
            }
        });
        let img = Image::from_fn(40, 30, |x, y| {
            3.0 + ((x * 13 + y * 29 + x * y) % 97) as f32 * 0.25
        });
        (LabelMap::new(labels), img)
    }

    #[test]
    fn every_number_is_its_definition() {
        let (map, img) = scene();
        let pixels: Vec<(f64, f64)> = (0..40 * 30)
            .map(|i| ((i % 40) as f64, (i / 40) as f64))
            .collect();
        let labels = map.labels().data();
        for (gap, width) in [(2, 3), (0, 1), (3, 0), (1, 60), (60, 3)] {
            let cfg = GrayFeatureConfig {
                min_area: 1,
                ring_gap: gap,
                ring_width: width,
            };
            let found = gray_features(&map, &img, &cfg).unwrap();
            assert_eq!(found.len(), 3);
            for f in found {
                let of = |i: &usize| labels[*i] == f.label;
                let own: Vec<usize> = (0..1200).filter(of).collect();
                let value = |i: usize| f64::from(img.data()[i]);
                let n = own.len() as f64;
                let mean = own.iter().map(|&i| value(i)).sum::<f64>() / n;
                let var = own.iter().map(|&i| (value(i) - mean).powi(2)).sum::<f64>() / n;
                assert!((f64::from(f.mean) - mean).abs() < 1e-6);
                assert!((f64::from(f.deviation) - var.sqrt()).abs() < 1e-6);
                let values = || own.iter().map(|&i| img.data()[i]);
                assert_eq!(f.min, values().fold(f32::MAX, f32::min));
                assert_eq!(f.max, values().fold(f32::MIN, f32::max));
                let c = f.weighted_centroid.unwrap();
                let x = own.iter().map(|&i| value(i) * pixels[i].0).sum::<f64>() / (mean * n);
                let y = own.iter().map(|&i| value(i) * pixels[i].1).sum::<f64>() / (mean * n);
                assert!((f64::from(c.x) - x).abs() < 1e-5 && (f64::from(c.y) - y).abs() < 1e-5);

                let distance = |i: usize, test: &dyn Fn(u32) -> bool| {
                    let all = (0..1200).filter(|&j| test(labels[j]));
                    let far =
                        |j: usize| (pixels[i].0 - pixels[j].0).hypot(pixels[i].1 - pixels[j].1);
                    all.map(far).fold(f64::MAX, f64::min)
                };
                let ring: Vec<f64> = (0..1200)
                    .filter(|&i| distance(i, &|l| l > 0) > gap as f64)
                    .filter(|&i| distance(i, &|l| l == f.label) <= (gap + width) as f64)
                    .map(value)
                    .collect();
                assert_eq!(f.contrast.is_none(), ring.is_empty(), "{gap}, {width}");
                if let Some(contrast) = f.contrast {
                    let want = mean - ring.iter().sum::<f64>() / ring.len() as f64;
                    assert!((f64::from(contrast) - want).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn a_bad_pixel_counts_only_where_it_is_read() {
        let (map, img) = scene();
        let cfg = GrayFeatureConfig::default();
        let with = |x: usize, y: usize, v: f32| {
            let mut img = img.clone();
            img.data_mut()[y * 40 + x] = v;
            gray_features(&map, &img, &cfg)
        };
        // In a region, in the ring, in the gap, and far from all.
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(with(10, 12, v).is_err());
            assert!(with(10, 20, v).is_err());
            assert_eq!(with(10, 18, v), gray_features(&map, &img, &cfg));
            assert_eq!(with(1, 28, v), gray_features(&map, &img, &cfg));
        }
        // The grey values are weights, and a negative one is none.
        assert_eq!(with(10, 12, -1.0).unwrap()[0].weighted_centroid, None);
    }

    #[test]
    fn a_black_region_has_no_weighted_centroid() {
        let map = LabelMap::new(Image::new_fill(3, 3, 1));
        let cfg = GrayFeatureConfig::default();
        let found = gray_features(&map, Image::<u16>::zeros(3, 3), &cfg).unwrap();
        // And nothing around it to compare with.
        let f = &found[0];
        assert_eq!(
            (f.weighted_centroid, f.contrast, f.deviation),
            (None, None, 0.0)
        );
        assert!(gray_features(&map, Image::<u8>::zeros(1, 9), &cfg).is_err());
        let empty = LabelMap::new(Image::new_fill(0, 3, 0));
        let found = gray_features(&empty, Image::<u8>::zeros(0, 3), &cfg);
        assert_eq!(found, Ok(Vec::new()));
    }
}
