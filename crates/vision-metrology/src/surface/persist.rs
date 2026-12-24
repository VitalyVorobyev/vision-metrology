//! The stored reference model: a header and three arrays, little-endian.
//!
//! ```text
//! magic [u8; 8] | version u32 | images u32 | width u64 | height u64
//! count [u32; n] | mean [f64; n] | m2 [f64; n]
//! ```

use std::path::Path;

use vm_primitives::Error;

use super::reference::{MAX_PIXELS, ReferenceModel};

const MAGIC: &[u8; 8] = b"VMREFMDL";
const VERSION: u32 = 1;
const HEADER: usize = 32;
const PIXEL: usize = 4 + 8 + 8;

impl ReferenceModel {
    /// The model as an opaque, versioned byte string of 20 bytes a pixel and a short header.
    ///
    /// The encoding is not part of the API: only [`from_bytes`](Self::from_bytes) reads it.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + PIXEL * self.count.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.images.to_le_bytes());
        out.extend_from_slice(&(self.width as u64).to_le_bytes());
        out.extend_from_slice(&(self.height as u64).to_le_bytes());
        out.extend(self.count.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.mean.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.m2.iter().flat_map(|v| v.to_le_bytes()));
        out
    }

    /// Reads back a model written by [`to_bytes`](Self::to_bytes).
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when the bytes are not such a model, were cut short, come from an
    /// unknown version, or hold a number that no images can give, such as a NaN. There is no
    /// checksum: a changed byte that leaves a possible number is not noticed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        const FOREIGN: Error = Error::InvalidConfig("not a valid reference model");
        let (header, body) = bytes.split_at_checked(HEADER).ok_or(FOREIGN)?;
        let u32_at = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().expect("4 bytes"));
        let u64_at = |i: usize| u64::from_le_bytes(header[i..i + 8].try_into().expect("8 bytes"));
        if &header[..8] != MAGIC {
            return Err(FOREIGN);
        }
        if u32_at(8) != VERSION {
            return Err(Error::InvalidConfig("unsupported reference model version"));
        }
        let images = u32_at(12);
        let size = |v: u64| usize::try_from(v).map_err(|_| FOREIGN);
        let (width, height) = (size(u64_at(16))?, size(u64_at(24))?);
        // The size must match the bytes that are there, so a header cannot ask for more memory.
        let n = (width.checked_mul(height))
            .filter(|n| (1..=MAX_PIXELS).contains(n) && body.len() == n * PIXEL)
            .ok_or(Error::InvalidConfig(
                "the size of the reference model does not match its data",
            ))?;
        let (count, rest) = body.split_at(4 * n);
        let (mean, m2) = rest.split_at(8 * n);
        let floats = |b: &[u8]| -> Vec<f64> {
            (b.as_chunks::<8>().0.iter())
                .map(|&c| f64::from_le_bytes(c))
                .collect()
        };
        let model = Self {
            width,
            height,
            images,
            count: (count.as_chunks::<4>().0.iter())
                .map(|&c| u32::from_le_bytes(c))
                .collect(),
            mean: floats(mean),
            m2: floats(m2),
        };
        // Pixels are `f32`, so their mean is, and no two are further apart than twice the largest.
        let largest = f64::from(f32::MAX);
        let possible = (0..n).all(|i| {
            let (k, mean, m2) = (model.count[i], model.mean[i], model.m2[i]);
            k <= images
                && mean.abs() <= largest
                && (0.0..=f64::from(k) * 4.0 * largest * largest).contains(&m2)
                && (k > 0 || mean == 0.0)
                && (k > 1 || m2 == 0.0)
        });
        if !possible {
            return Err(Error::InvalidConfig(
                "the reference model holds an impossible number",
            ));
        }
        Ok(model)
    }

    /// Writes the model to `path`.
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when the file cannot be written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        std::fs::write(path, self.to_bytes())
            .map_err(|_| Error::InvalidConfig("could not write reference model file"))
    }

    /// Reads a model written by [`save`](Self::save).
    ///
    /// # Errors
    /// [`Error::InvalidConfig`] when the file cannot be read, and as
    /// [`from_bytes`](Self::from_bytes).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let bytes = std::fs::read(path)
            .map_err(|_| Error::InvalidConfig("could not read reference model file"))?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_primitives::Image;

    fn model() -> ReferenceModel {
        let mut m = ReferenceModel::new(3, 2).unwrap();
        for k in 0..4u16 {
            let img = Image::from_fn(3, 2, |x, y| 100 * k + (x + 3 * y) as u16);
            let mask = Image::from_fn(3, 2, |x, _| u8::from(x > 0 || k == 3));
            m.add(&img, Some(mask.as_view())).unwrap();
        }
        m
    }

    #[test]
    fn a_save_and_a_load_change_nothing() {
        let m = model();
        let bytes = m.to_bytes();
        let back = ReferenceModel::from_bytes(&bytes).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.to_bytes(), bytes);
        let path = std::env::temp_dir().join(format!("vm-reference-{}", std::process::id()));
        m.save(&path).unwrap();
        assert_eq!(ReferenceModel::load(&path).unwrap(), m);
        std::fs::remove_file(&path).unwrap();
        assert!(ReferenceModel::load(&path).is_err());
    }

    /// The bytes of format 1. A change here means that stored models no longer load.
    #[test]
    fn the_format_is_frozen() {
        let bytes = model().to_bytes();
        assert_eq!(bytes.len(), 32 + 6 * 20);
        assert_eq!(&bytes[..16], b"VMREFMDL\x01\0\0\0\x04\0\0\0");
        assert_eq!(&bytes[16..32], b"\x03\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0");
        assert_eq!(&bytes[32..40], b"\x01\0\0\0\x04\0\0\0");
        // The mean of 301 alone, then of 1, 101, 201 and 301; the sum of squares of the latter.
        assert_eq!(bytes[56..64], 300f64.to_le_bytes());
        assert_eq!(bytes[64..72], 151f64.to_le_bytes());
        assert_eq!(bytes[112..120], 50_000f64.to_le_bytes());
    }

    #[test]
    fn a_damaged_document_is_refused() {
        let good = model().to_bytes();
        for cut in [0, 7, 31, 32, good.len() - 1] {
            assert!(ReferenceModel::from_bytes(&good[..cut]).is_err(), "{cut}");
        }
        let with = |at: usize, new: &[u8]| {
            let mut b = good.clone();
            b[at..at + new.len()].copy_from_slice(new);
            ReferenceModel::from_bytes(&b)
        };
        assert!(ReferenceModel::from_bytes(&[&good[..], &[0]].concat()).is_err());
        assert!(ReferenceModel::from_bytes(&[&good[..], &[0; PIXEL]].concat()).is_err());
        assert!(with(0, b"X").is_err(), "a foreign file");
        assert!(with(8, &[2]).is_err(), "a newer version");
        assert!(
            with(12, &[3]).is_err(),
            "more images at a pixel than in all"
        );
        for size in [0, 4, u64::MAX, 1 << 62] {
            assert!(with(16, &size.to_le_bytes()).is_err(), "width {size}");
        }
        for bad in [f64::NAN, f64::INFINITY, 1e300] {
            assert!(with(56, &bad.to_le_bytes()).is_err(), "mean {bad}");
            assert!(with(112, &bad.to_le_bytes()).is_err(), "spread {bad}");
        }
        assert!(with(112, &(-1f64).to_le_bytes()).is_err());
        assert!(
            with(104, &1f64.to_le_bytes()).is_err(),
            "spread of one image"
        );
    }
}
