//! The largest circle inside a region.

use vm_primitives::{Circle2f, DistanceScratch, ImageView, Point2f};

use super::window::Window;
use super::{LabelMap, component_stats};

/// The largest circle inside one region.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct InscribedCircle {
    /// The region's label in the [`LabelMap`], from 1.
    pub label: u32,
    /// The circle, in pixel-centre coordinates.
    pub circle: Circle2f,
}

/// The largest circle inside every region of a label map: how thick it is at its thickest
/// place, and where that is.
///
/// Regions with fewer than `min_area` pixels are left out, and so are labels that no pixel
/// has. The result is sorted by label.
///
/// The centre is the pixel of the region that is farthest from every pixel outside it, and
/// the radius is that distance less half a pixel, since the region ends midway between the
/// two. Pixels of other regions and everything outside the image count as outside. Of several
/// pixels at the same distance, as along a bar, the first in raster order is the centre.
///
/// The circle is found on whole pixels: a bar of an even number of pixels in width has its
/// middle between two of them, and its circle is half a pixel too small. Against the outline
/// that the mask was drawn from, the radius is up to 1.2 px too small and up to 0.5 px too
/// large. To measure a width, fit its edges in the image, and use this circle to find the
/// place.
///
/// # Example
/// ```
/// use vision_metrology::segment::{inscribed_circles, label_connected_components};
/// use vision_metrology::{Connectivity, Image, Point2f};
///
/// // A square of 7×7 px with a thin arm.
/// let mask = Image::from_fn(20, 12, |x, y| {
///     let square = (2..9).contains(&x) && (3..10).contains(&y);
///     u8::from(square || (y == 6 && (9..18).contains(&x)))
/// });
/// let found = inscribed_circles(&label_connected_components(&mask, Connectivity::C8), 1);
/// assert_eq!(found[0].circle.center, Point2f::new(5.0, 6.0));
/// assert_eq!(found[0].circle.radius, 3.5);
/// ```
pub fn inscribed_circles(labels: &LabelMap, min_area: u32) -> Vec<InscribedCircle> {
    let regions = component_stats(labels, min_area);
    let (mut mask, mut scratch) = (Vec::new(), DistanceScratch::default());
    let circles = regions.iter().map(|region| {
        // One pixel more on each side holds the nearest pixels outside.
        let window = Window::around(&region.bbox, 1);
        window.mask_into(labels, |l| l != region.label, &mut mask);
        let outside = ImageView::from_slice(window.w, window.h, window.w, &mask);
        let depth = scratch.transform(outside.expect("one value per pixel"));
        let mut best = (0, 0.0);
        for (i, &d) in depth.iter().enumerate() {
            if d > best.1 {
                best = (i, d);
            }
        }
        let (x, y) = (best.0 % window.w, best.0 / window.w);
        InscribedCircle {
            label: region.label,
            circle: Circle2f {
                center: Point2f::new(
                    (window.x + x as isize) as f32,
                    (window.y + y as isize) as f32,
                ),
                radius: best.1 - 0.5,
            },
        }
    });
    circles.collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_primitives::Image;

    /// Every pixel against every pixel outside, over regions that touch each other and the
    /// border.
    #[test]
    fn no_pixel_is_farther_from_the_outside() {
        let labels = Image::from_fn(37, 26, |x, y| {
            [1u32, 2, 0, 4][(x / 9 + y / 7) % 4] * u32::from((x * y) % 23 != 5)
        });
        let map = LabelMap::new(labels);
        let at = |x: i64, y: i64| {
            let inside = (0..37).contains(&x) && (0..26).contains(&y);
            if inside {
                map.labels().data()[(y * 37 + x) as usize]
            } else {
                0
            }
        };
        let found = inscribed_circles(&map, 1);
        assert_eq!(found.iter().map(|c| c.label).collect::<Vec<_>>(), [1, 2, 4]);
        for InscribedCircle { label, circle } in found {
            let depth = |x: i64, y: i64| {
                let all = (-1..=26).flat_map(|v| (-1..=37).map(move |u| (u, v)));
                let out = all.filter(|&(u, v)| at(u, v) != label);
                out.map(|(u, v)| (u - x).pow(2) + (v - y).pow(2))
                    .min()
                    .unwrap()
            };
            let pixels = (0..26).flat_map(|y| (0..37).map(move |x| (x, y)));
            let own = pixels.filter(|&(x, y)| at(x, y) == label);
            // The first of the deepest pixels.
            let (d, _, (x, y)) = own
                .enumerate()
                .map(|(i, (x, y))| (depth(x, y), std::cmp::Reverse(i), (x, y)))
                .max()
                .unwrap();
            assert_eq!(circle.center, Point2f::new(x as f32, y as f32));
            assert_eq!(circle.radius, (d as f64).sqrt() as f32 - 0.5);
        }
    }

    #[test]
    fn a_pixel_is_a_circle_of_one_pixel() {
        let map = LabelMap::new(Image::new_fill(1, 1, 1));
        assert_eq!(inscribed_circles(&map, 1)[0].circle.radius, 0.5);
        assert!(inscribed_circles(&map, 2).is_empty());
        assert!(inscribed_circles(&LabelMap::new(Image::new_fill(0, 4, 0)), 0).is_empty());
    }

    /// Discs at many places between the pixels, within the documented limits.
    #[test]
    fn a_disc_is_its_own_circle() {
        for i in 0..400 {
            let (a, b) = ((i % 20) as f64 / 20.0, (i / 20) as f64 / 20.0);
            let radius = 9.0 + (i * 7 % 40) as f64 / 40.0;
            let disc = Image::from_fn(160, 30, |x, y| {
                u32::from((x as f64 - 140.0 - a).hypot(y as f64 - 14.0 - b) < radius)
            });
            let c = inscribed_circles(&LabelMap::new(disc), 1)[0].circle;
            let off = f64::from(c.radius) - radius;
            assert!((-1.21..=0.5).contains(&off), "({a}, {b}), {radius}: {off}");
            let centre = Point2f::new((140.0 + a) as f32, (14.0 + b) as f32);
            assert!(
                (c.center - centre).norm() < 1.6,
                "({a}, {b}), {radius}: {c:?}"
            );
        }
    }
}
