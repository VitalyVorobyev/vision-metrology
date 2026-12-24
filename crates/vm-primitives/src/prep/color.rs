//! Interleaved colour images, reduced to the single planes that everything else reads.

use crate::raster::{Error, Image, Pixel};

/// In which order the three channels of a pixel lie in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChannelOrder {
    /// Red, green, blue.
    Rgb,
    /// Blue, green, red.
    Bgr,
}

/// One channel of a colour image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Channel {
    /// Red.
    Red,
    /// Green.
    Green,
    /// Blue.
    Blue,
}

/// Red, green and blue weights of luma in ITU-R BT.601, the usual conversion to grey.
pub const LUMA_BT601: [f32; 3] = [0.299, 0.587, 0.114];
/// Red, green and blue weights of luma in ITU-R BT.709, the standard of HD video and sRGB.
pub const LUMA_BT709: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// A borrowed image of three interleaved channels.
///
/// Nothing is copied until [`plane`](Self::plane) or [`to_luma`](Self::to_luma) makes the grey image
/// that is measured. A *planar* colour image needs no such step: each plane is an
/// [`ImageView`](crate::ImageView) of its part of the buffer.
///
/// # Example
/// ```
/// use vm_primitives::prep::{Channel, ChannelOrder, ColorView, LUMA_BT601};
///
/// // Two pixels, red and grey, as a camera with BGR output stores them.
/// let data = [0u8, 0, 255, 90, 90, 90];
/// let img = ColorView::from_slice(2, 1, 6, &data, ChannelOrder::Bgr)?;
/// assert_eq!(img.plane(Channel::Red).data(), [255, 90]);
/// assert_eq!(img.to_luma(LUMA_BT601)?.data(), [76, 90]);
/// # Ok::<(), vm_primitives::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ColorView<'a, T> {
    width: usize,
    height: usize,
    stride: usize,
    data: &'a [T],
    order: ChannelOrder,
}

impl<'a, T: Pixel> ColorView<'a, T> {
    /// A view of `width × height` pixels of three channels. `stride` counts the elements, not
    /// pixels or bytes, from the start of one row to the next: `3 · width` without padding.
    ///
    /// # Errors
    /// - [`Error::InvalidStride`] when `stride` is less than `3 · width`.
    /// - [`Error::SizeMismatch`] when `data` is too short.
    pub fn from_slice(
        width: usize,
        height: usize,
        stride: usize,
        data: &'a [T],
        order: ChannelOrder,
    ) -> Result<Self, Error> {
        let row = width.checked_mul(3).ok_or(Error::InvalidStride)?;
        if stride < row {
            return Err(Error::InvalidStride);
        }
        let needed = match height.checked_sub(1) {
            Some(before) if width > 0 => stride
                .checked_mul(before)
                .and_then(|n| n.checked_add(row))
                .unwrap_or(usize::MAX),
            _ => 0,
        };
        if data.len() < needed {
            return Err(Error::SizeMismatch {
                expected: needed,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            stride,
            data,
            order,
        })
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// One channel as an image. The channel with the best contrast between part and background
    /// often serves better than luma.
    pub fn plane(&self, channel: Channel) -> Image<T> {
        let i = match (channel, self.order) {
            (Channel::Green, _) => 1,
            (Channel::Red, ChannelOrder::Rgb) | (Channel::Blue, ChannelOrder::Bgr) => 0,
            (Channel::Red, ChannelOrder::Bgr) | (Channel::Blue, ChannelOrder::Rgb) => 2,
        };
        self.map(|p| p[i])
    }

    /// The weighted sum of the three channels, with `weights` for red, green and blue whatever
    /// the order in memory: [`LUMA_BT601`], [`LUMA_BT709`], or your own.
    ///
    /// Weights that add up to 1 keep the range. A negative one takes a channel away:
    /// `[1.0, -1.0, 0.0]` shows where red exceeds green. Integer results are rounded and
    /// limited to the range of the type.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when a weight is not finite.
    pub fn to_luma(&self, weights: [f32; 3]) -> Result<Image<T>, Error> {
        if !weights.iter().all(|w| w.is_finite()) {
            return Err(Error::InvalidConfig("luma weights must be finite"));
        }
        let [r, g, b] = weights;
        let [first, second, third] = match self.order {
            ChannelOrder::Rgb => [r, g, b],
            ChannelOrder::Bgr => [b, g, r],
        };
        Ok(self.map(|p| {
            // Green in the middle for both orders, so that both round alike.
            let ends = p[0].to_f32() * first + p[2].to_f32() * third;
            T::from_f32_sat(ends + p[1].to_f32() * second)
        }))
    }

    fn map(&self, f: impl Fn(&[T; 3]) -> T) -> Image<T> {
        let mut out = Image::zeros(self.width, self.height);
        let rows = out.data_mut().chunks_exact_mut(self.width.max(1));
        for (dst, y) in rows.zip(0..) {
            let src = &self.data[y * self.stride..][..3 * self.width];
            for (d, p) in dst.iter_mut().zip(src.as_chunks::<3>().0) {
                *d = f(p);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_orders_give_the_same_planes_and_luma() {
        let (w, h, pad) = (7, 5, 4);
        let value = |x: usize, y: usize, c: usize| (x * 31 + y * 57 + c * 101) as u8;
        let store = |channels: [usize; 3]| -> Vec<u8> {
            let row = |y| {
                let pixels = (0..w).flat_map(move |x| channels.map(|c| value(x, y, c)));
                pixels.chain([99; 4])
            };
            (0..h).flat_map(row).collect()
        };
        let (rgb, bgr) = (store([0, 1, 2]), store([2, 1, 0]));
        let stride = 3 * w + pad;
        let rgb = ColorView::from_slice(w, h, stride, &rgb, ChannelOrder::Rgb).unwrap();
        let bgr = ColorView::from_slice(w, h, stride, &bgr, ChannelOrder::Bgr).unwrap();
        for (c, channel) in [Channel::Red, Channel::Green, Channel::Blue]
            .into_iter()
            .enumerate()
        {
            let want = Image::from_fn(w, h, |x, y| value(x, y, c));
            assert_eq!(
                (rgb.plane(channel), bgr.plane(channel)),
                (want.clone(), want)
            );
        }
        for weights in [LUMA_BT601, LUMA_BT709, [1.0, -1.0, 0.0]] {
            let luma = rgb.to_luma(weights).unwrap();
            assert_eq!(luma, bgr.to_luma(weights).unwrap());
            for (i, &got) in luma.data().iter().enumerate() {
                let sum: f64 = (0..3)
                    .map(|c| f64::from(weights[c]) * f64::from(value(i % w, i / w, c)))
                    .sum();
                assert!((f64::from(got) - sum.clamp(0.0, 255.0)).abs() <= 0.5 + 1e-4);
            }
        }
    }

    /// Both sets of weights add up to 1, so a grey pixel keeps its value, for every value.
    #[test]
    fn grey_stays_grey() {
        for weights in [LUMA_BT601, LUMA_BT709] {
            let grey: Vec<u16> = (0..=u16::MAX).flat_map(|v| [v; 3]).collect();
            let img = ColorView::from_slice(65536, 1, 3 * 65536, &grey, ChannelOrder::Rgb);
            let luma = img.unwrap().to_luma(weights).unwrap();
            assert!(
                luma.data()
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| usize::from(v) == i)
            );
        }
    }

    #[test]
    fn sizes_are_checked() {
        let data = [0u8; 20];
        let view = |w, h, s| ColorView::from_slice(w, h, s, &data, ChannelOrder::Rgb);
        assert_eq!(view(3, 2, 8).unwrap_err(), Error::InvalidStride);
        assert!(matches!(view(3, 3, 9), Err(Error::SizeMismatch { .. })));
        // The last row needs no padding.
        assert!(view(3, 2, 11).is_ok());
        assert!(view(usize::MAX, 2, usize::MAX).is_err());
        assert!(view(1, usize::MAX, 3).is_err());
        for (w, h) in [(0, 0), (0, 5), (5, 0)] {
            let out = view(w, h, 15).unwrap().to_luma(LUMA_BT601).unwrap();
            assert_eq!((out.width(), out.height()), (w, h));
        }
        assert!(
            view(1, 1, 3)
                .unwrap()
                .to_luma([f32::NAN, 0.0, 0.0])
                .is_err()
        );
    }
}
