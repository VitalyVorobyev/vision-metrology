use vm_primitives::{AsImageView, Error, Image, ImageView, Pixel};

use super::check_input;

/// What good parts look like: the mean and the spread of every pixel over the images it learned from.
///
/// It takes one image at a time and keeps none, in 20 bytes a pixel. Add 10 or more images, of
/// different parts, that hold every variation a good part may show; more is better. The
/// [`SurfaceInspector`](super::SurfaceInspector) compares an image with it.
///
/// Models learned apart can be [merged](Self::merge), and a model can be [saved](Self::save).
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceModel {
    pub(super) width: usize,
    pub(super) height: usize,
    /// Images added. A pixel's own count is lower where masks left it out.
    pub(super) images: u32,
    pub(super) count: Vec<u32>,
    pub(super) mean: Vec<f64>,
    /// Sum of the squared deviations from the mean.
    pub(super) m2: Vec<f64>,
}

/// More pixels than this are taken for a mistake.
pub(super) const MAX_PIXELS: usize = 1 << 28;

impl ReferenceModel {
    /// An empty model for images of `width` by `height` pixels.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] for a size of 0 or of more than 2²⁸ pixels.
    pub fn new(width: usize, height: usize) -> Result<Self, Error> {
        let n = width
            .checked_mul(height)
            .filter(|n| (1..=MAX_PIXELS).contains(n));
        let n = n.ok_or(Error::InvalidConfig(
            "a reference model needs 1 to 2^28 pixels",
        ))?;
        Ok(Self {
            width,
            height,
            images: 0,
            count: vec![0; n],
            mean: vec![0.0; n],
            m2: vec![0.0; n],
        })
    }

    /// Learns from one image of a good part. With a `mask`, only pixels where it is not 0 are
    /// learned: leave out what moves on the part, and what lies outside it.
    ///
    /// The image must lie on the others to a fraction of a pixel. An error leaves the model as it
    /// was.
    ///
    /// # Errors
    /// - [`Error::SizeMismatch`] when the image or the mask has another size than the model.
    /// - [`Error::Degenerate`] for a NaN or infinite pixel that the mask does not leave out.
    pub fn add<V: AsImageView>(
        &mut self,
        image: V,
        mask: Option<ImageView<'_, u8>>,
    ) -> Result<(), Error>
    where
        V::Pixel: Pixel,
    {
        let image = image.as_view();
        check_input(&image, mask.as_ref(), (self.width, self.height))?;
        // The counts are stored in 32 bits.
        self.images = self.images.checked_add(1).ok_or(Error::OutOfBounds)?;
        for y in 0..self.height {
            let at = y * self.width..(y + 1) * self.width;
            let (n, mean, m2) = (
                &mut self.count[at.clone()],
                &mut self.mean[at.clone()],
                &mut self.m2[at],
            );
            let mask = mask.map(|m| m.row(y));
            for (x, v) in image.row(y).iter().enumerate() {
                if mask.is_none_or(|m| m[x] != 0) {
                    // Welford's update.
                    let d = f64::from(v.to_f32()) - mean[x];
                    let k = f64::from(n[x]);
                    n[x] += 1;
                    mean[x] += d / (k + 1.0);
                    m2[x] += d * d * (k / (k + 1.0));
                }
            }
        }
        Ok(())
    }

    /// Adds what `other` learned, as if its images had been added here.
    ///
    /// # Errors
    /// [`Error::SizeMismatch`] when the two have different sizes.
    pub fn merge(&mut self, other: &Self) -> Result<(), Error> {
        if (self.width, self.height) != (other.width, other.height) {
            return Err(Error::SizeMismatch {
                expected: self.count.len(),
                actual: other.count.len(),
            });
        }
        self.images = (self.images.checked_add(other.images)).ok_or(Error::OutOfBounds)?;
        for i in 0..self.count.len() {
            let (a, b) = (f64::from(self.count[i]), f64::from(other.count[i]));
            if b > 0.0 {
                let (t, d) = (b / (a + b), other.mean[i] - self.mean[i]);
                self.mean[i] += d * t;
                self.m2[i] += other.m2[i] + d * d * a * t;
                self.count[i] += other.count[i];
            }
        }
        Ok(())
    }

    /// Width of the images in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height of the images in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of images learned.
    pub fn images(&self) -> u32 {
        self.images
    }

    /// Number of images that each pixel was learned from.
    pub fn count(&self) -> Image<u32> {
        self.map(|i| self.count[i])
    }

    /// Mean of each pixel in grey levels, NaN where no image was learned.
    pub fn mean(&self) -> Image<f32> {
        self.map(|i| match self.count[i] {
            0 => f32::NAN,
            _ => self.mean[i] as f32,
        })
    }

    /// Standard deviation of each pixel from image to image, in grey levels, with `count − 1` as the
    /// divisor. NaN where fewer than two images were learned.
    pub fn spread(&self) -> Image<f32> {
        self.map(|i| self.spread_at(i).map_or(f32::NAN, |s| s as f32))
    }

    pub(super) fn spread_at(&self, i: usize) -> Option<f64> {
        let n = self.count[i];
        (n >= 2).then(|| (self.m2[i] / f64::from(n - 1)).sqrt())
    }

    fn map<T>(&self, f: impl Fn(usize) -> T) -> Image<T> {
        Image::from_fn(self.width, self.height, |x, y| f(y * self.width + x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(i: usize) -> f32 {
        ((i.wrapping_mul(2_654_435_761) >> 7) % 1000) as f32 * 0.01
    }

    fn image(k: usize, w: usize, h: usize) -> Image<f32> {
        Image::from_fn(w, h, |x, y| {
            1000.0 + (x * y) as f32 + noise(k * 7919 + y * w + x)
        })
    }

    fn mask(k: usize, w: usize, h: usize) -> Image<u8> {
        Image::from_fn(w, h, |x, y| u8::from(!(x + 2 * y + k).is_multiple_of(4)))
    }

    #[test]
    fn mean_and_spread_are_those_of_the_definition() {
        let (w, h) = (13, 7);
        let mut model = ReferenceModel::new(w, h).unwrap();
        for k in 0..9 {
            model
                .add(image(k, w, h), Some(mask(k, w, h).as_view()))
                .unwrap();
        }
        assert_eq!(model.images(), 9);
        for i in 0..w * h {
            let v: Vec<f64> = (0..9)
                .filter(|&k| mask(k, w, h).data()[i] != 0)
                .map(|k| f64::from(image(k, w, h).data()[i]))
                .collect();
            let n = v.len() as f64;
            let mean = v.iter().sum::<f64>() / n;
            let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
            assert_eq!(model.count().data()[i] as usize, v.len());
            assert!((f64::from(model.mean().data()[i]) - mean).abs() < 1e-4);
            assert!((f64::from(model.spread().data()[i]) - var.sqrt()).abs() < 1e-5);
        }
    }

    #[test]
    fn a_merge_is_the_same_as_adding_all_images() {
        let (w, h) = (11, 6);
        let mut all = ReferenceModel::new(w, h).unwrap();
        let mut halves = [all.clone(), all.clone()];
        for k in 0..7 {
            let (i, m) = (image(k, w, h), mask(k, w, h));
            all.add(&i, Some(m.as_view())).unwrap();
            halves[usize::from(k > 2)]
                .add(&i, Some(m.as_view()))
                .unwrap();
        }
        let [mut a, b] = halves;
        a.merge(&b).unwrap();
        assert_eq!((a.images(), a.count()), (7, all.count()));
        for (x, y) in a.spread().data().iter().zip(all.spread().data()) {
            assert!((x - y).abs() < 1e-5 || (x.is_nan() && y.is_nan()));
        }
        for (x, y) in a.mean().data().iter().zip(all.mean().data()) {
            assert!((x - y).abs() < 1e-3);
        }
        // An empty model changes nothing.
        let before = a.clone();
        a.merge(&ReferenceModel::new(w, h).unwrap()).unwrap();
        assert_eq!(a, before);
        assert!(a.merge(&ReferenceModel::new(h, w).unwrap()).is_err());
    }

    #[test]
    fn equal_images_have_no_spread_and_unseen_pixels_no_value() {
        let mut model = ReferenceModel::new(3, 1).unwrap();
        let img = Image::from_vec(3, 1, vec![0.1f32, 1e7, 3.0]).unwrap();
        let m = Image::from_vec(3, 1, vec![1u8, 1, 0]).unwrap();
        for _ in 0..20 {
            model.add(&img, Some(m.as_view())).unwrap();
        }
        assert_eq!(&model.spread().data()[..2], &[0.0, 0.0]);
        assert_eq!(&model.mean().data()[..2], &[0.1, 1e7]);
        assert!(model.mean().data()[2].is_nan() && model.spread().data()[2].is_nan());
    }

    #[test]
    fn a_bad_image_is_refused_and_leaves_the_model_as_it_was() {
        let mut model = ReferenceModel::new(4, 2).unwrap();
        model.add(image(0, 4, 2), None).unwrap();
        let before = model.clone();
        let mut bad = image(1, 4, 2);
        bad.data_mut()[7] = f32::NAN;
        assert!(matches!(model.add(&bad, None), Err(Error::Degenerate(_))));
        assert!(matches!(
            model.add(image(1, 2, 4), None),
            Err(Error::SizeMismatch { .. })
        ));
        let small = Image::new_fill(4, 1, 1u8);
        assert!(model.add(image(1, 4, 2), Some(small.as_view())).is_err());
        assert_eq!(model, before);
        let mut m = Image::new_fill(4, 2, 1u8);
        m.data_mut()[7] = 0;
        model.add(&bad, Some(m.as_view())).unwrap();
        assert_eq!(model.count().data()[6..], [2, 1]);
        for (w, h) in [(0, 5), (5, 0), (usize::MAX, 2), (1 << 15, 1 << 14)] {
            assert!(ReferenceModel::new(w, h).is_err(), "{w} x {h}");
        }
    }
}
