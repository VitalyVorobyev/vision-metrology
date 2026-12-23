//! Thresholds with two fixed levels: a band between them, and hysteresis.

use vm_primitives::{AsImageView, Connectivity, Error, Image, Pixel};

use super::flood::Flood;

/// Mark the pixels whose value lies between two levels, both included.
///
/// The result is 255 where `low <= pixel <= high`, else 0, for any pixel type. An infinite
/// limit leaves that side open. A NaN pixel lies in no band.
///
/// Use it for a material that is neither the darkest nor the brightest in the image, which
/// one threshold cannot separate.
///
/// # Errors
/// [`Error::InvalidConfig`] when a limit is NaN or `low > high`.
///
/// # Example
/// ```
/// use vision_metrology::Image;
/// use vision_metrology::segment::threshold_band;
///
/// let img = Image::from_vec(4, 1, vec![100u16, 900, 1000, 4000])?;
/// assert_eq!(threshold_band(&img, 900.0, 1000.0)?.data(), [0, 255, 255, 0]);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn threshold_band<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    low: f32,
    high: f32,
) -> Result<Image<u8>, Error> {
    check_levels(low, high)?;
    let img = img.as_view();
    let mut out = Image::zeros(img.width(), img.height());
    for (y, dst) in rows(&mut out) {
        for (d, &v) in dst.iter_mut().zip(img.row(y)) {
            let v = v.to_f32();
            *d = if low <= v && v <= high { 255 } else { 0 };
        }
    }
    Ok(out)
}

/// Threshold with hysteresis: keep the regions above `low` that are above `high` somewhere.
///
/// A pixel is 255 when its value is greater than `low` and it is connected, through pixels
/// greater than `low`, to one that is greater than `high`. So `high` decides which objects
/// count, and `low` how far each of them reaches. A faint object and noise need two different
/// answers, which one threshold cannot give.
///
/// With `low == high` it is a plain threshold, the same as
/// [`threshold_binary`](super::threshold_binary). NaN pixels are background.
///
/// For dark objects, turn the image round first, as with
/// [`linear_map(img, -1.0, 255.0)`](vm_primitives::linear_map) in 8 bits.
///
/// # Errors
/// [`Error::InvalidConfig`] when a level is NaN or `low > high`.
///
/// # Example
/// ```
/// use vision_metrology::segment::threshold_hysteresis;
/// use vision_metrology::{Connectivity, Image};
///
/// // A scratch that fades out, and a spot of noise.
/// let img = Image::from_vec(7, 1, vec![40u8, 90, 200, 80, 10, 90, 10])?;
/// let mask = threshold_hysteresis(&img, 50.0, 150.0, Connectivity::C8)?;
/// assert_eq!(mask.data(), [0, 255, 255, 255, 0, 0, 0]);
/// # Ok::<(), vision_metrology::Error>(())
/// ```
pub fn threshold_hysteresis<P: Pixel>(
    img: impl AsImageView<Pixel = P>,
    low: f32,
    high: f32,
    connectivity: Connectivity,
) -> Result<Image<u8>, Error> {
    check_levels(low, high)?;
    let img = img.as_view();
    let (w, h) = (img.width(), img.height());
    // 1 where only the low level is passed, 2 where the high one is too.
    let mut state = Image::zeros(w, h);
    for (y, dst) in rows(&mut state) {
        for (d, &v) in dst.iter_mut().zip(img.row(y)) {
            let v = v.to_f32();
            *d = u8::from(v > low) + u8::from(v > high);
        }
    }
    let mut flood = Flood::new(w, h, connectivity);
    for start in 0..w * h {
        if state.data()[start] == 2 {
            state.data_mut()[start] = 255;
            flood.run(start, |i| {
                let open = matches!(state.data()[i], 1 | 2);
                if open {
                    state.data_mut()[i] = 255;
                }
                open
            });
        }
    }
    for v in state.data_mut() {
        // What no strong pixel reached.
        *v = if *v == 255 { 255 } else { 0 };
    }
    Ok(state)
}

fn check_levels(low: f32, high: f32) -> Result<(), Error> {
    if low <= high {
        Ok(())
    } else {
        Err(Error::InvalidConfig(
            "the low level must not be NaN or above the high one",
        ))
    }
}

/// The rows of `image` with their numbers.
fn rows(image: &mut Image<u8>) -> impl Iterator<Item = (usize, &mut [u8])> {
    let w = image.width().max(1);
    image.data_mut().chunks_exact_mut(w).enumerate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::{label_connected_components, threshold_binary};

    fn noise(w: usize, h: usize, seed: u32) -> Image<u8> {
        let mut state = seed;
        Image::from_fn(w, h, |_, _| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
    }

    #[test]
    fn a_band_holds_both_its_limits_in_every_type() {
        let img = Image::from_vec(5, 1, vec![9u8, 10, 15, 20, 21]).unwrap();
        let want = [0, 255, 255, 255, 0];
        assert_eq!(threshold_band(&img, 10.0, 20.0).unwrap().data(), want);
        let float = Image::from_vec(5, 1, vec![9.99f32, 10.0, 15.0, 20.0, f32::NAN]).unwrap();
        assert_eq!(threshold_band(&float, 10.0, 20.0).unwrap().data(), want);
        let open = threshold_band(&img, f32::NEG_INFINITY, 10.0).unwrap();
        assert_eq!(open.data(), [255, 255, 0, 0, 0]);
    }

    #[test]
    fn levels_in_the_wrong_order_are_refused() {
        let img = noise(3, 3, 1);
        for (low, high) in [(2.0, 1.0), (f32::NAN, 1.0), (1.0, f32::NAN)] {
            for result in [
                threshold_band(&img, low, high),
                threshold_hysteresis(&img, low, high, Connectivity::C4),
            ] {
                assert!(matches!(result, Err(Error::InvalidConfig(_))));
            }
        }
    }

    /// The definition: components above the low level with a pixel above the high one.
    #[test]
    fn hysteresis_is_its_definition() {
        for (w, h) in [(0, 0), (0, 4), (1, 1), (1, 30), (30, 1), (41, 33)] {
            for connectivity in [Connectivity::C4, Connectivity::C8] {
                let img = noise(w, h, 5);
                let map = label_connected_components(threshold_binary(&img, 120), connectivity);
                let labels = map.labels().data();
                let strong: Vec<u32> = (0..w * h)
                    .filter(|&i| img.data()[i] > 230)
                    .map(|i| labels[i])
                    .collect();
                let want = Image::from_fn(w, h, |x, y| {
                    let label = labels[y * w + x];
                    if label > 0 && strong.contains(&label) {
                        255
                    } else {
                        0
                    }
                });
                let got = threshold_hysteresis(&img, 120.0, 230.0, connectivity).unwrap();
                assert_eq!(got, want, "{w}x{h}, {connectivity:?}");
                let float = threshold_hysteresis(img.to_f32(), 120.0, 230.0, connectivity);
                assert_eq!(float.unwrap(), want);
                let equal = threshold_hysteresis(&img, 120.0, 120.0, connectivity);
                assert_eq!(equal.unwrap(), threshold_binary(&img, 120));
            }
        }
    }

    #[test]
    fn a_nan_pixel_does_not_connect() {
        let img = Image::from_vec(5, 1, vec![9.0f32, 5.0, f32::NAN, 5.0, 1.0]).unwrap();
        let mask = threshold_hysteresis(&img, 4.0, 8.0, Connectivity::C8).unwrap();
        assert_eq!(mask.data(), [255, 255, 0, 0, 0]);
    }
}
