//! Loading frames from disk, shared by the examples and the private-data tests.
#![allow(dead_code)] // not every user needs both functions

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use vision_metrology::Image;

/// Decode any supported image file to 8-bit grayscale.
pub fn load_gray(path: &Path) -> Result<Image<u8>> {
    let img = image::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .to_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Image::from_vec(w, h, img.into_raw()).context("image buffer")
}

/// The BMP and PNG files in `dir`, sorted by name.
pub fn frames_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("bmp") || e.eq_ignore_ascii_case("png"))
        })
        .collect();
    out.sort();
    Ok(out)
}
