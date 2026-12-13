use anyhow::{Context, Result};
use image::{ImageReader, RgbImage};
use std::path::Path;
use vision_metrology::Image;

/// Loaded RGB photograph paired with BT.601 luma `Image<u8>`.
pub struct Photo {
    pub rgb: RgbImage,
    pub luma: Image<u8>,
}

/// Load a PNG from `docs/assets/sources/<name>` into RGB + `Image<u8>` luma.
pub fn load_source(name: &str) -> Result<Photo> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/assets/sources")
        .join(name);
    load(&path)
}

pub fn load(path: &Path) -> Result<Photo> {
    let dyn_img = ImageReader::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .decode()
        .with_context(|| format!("decoding {}", path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let mut luma_buf = Vec::with_capacity(w * h);
    for p in rgb.pixels() {
        let y = (0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]))
            .round()
            .clamp(0.0, 255.0) as u8;
        luma_buf.push(y);
    }
    let luma = Image::from_vec(w, h, luma_buf).context("building luma Image<u8>")?;
    Ok(Photo { rgb, luma })
}
