//! The pixels of an image, and the files of the user that they come from.
//!
//! An image opened by path is a reference to a file that another program may write to: a
//! camera saves the next frame under the same name. So the file is read and hashed again when
//! it is opened again and when a recipe runs on it, and everything kept of other contents is
//! dropped.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sha2::{Digest, Sha256};
use vm_primitives::Image;

use super::{AppState, DECODED_CACHE_CAPACITY, ImageSidecar, images_dir, replace_file, to_grey};
use crate::error::{AppError, AppResult, not_found};
use crate::types::ImageOut;

/// Size and content hash of an image file, without decoding its pixels.
fn header_and_hash(path: &Path) -> AppResult<(usize, usize, String)> {
    let (w, h) = image::ImageReader::open(path)
        .map_err(|e| AppError(format!("opening {}: {e}", path.display())))?
        .into_dimensions()
        .map_err(|e| AppError(format!("reading the header of {}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut file = std::fs::File::open(path)
        .map_err(|e| AppError(format!("reading {}: {e}", path.display())))?;
    std::io::copy(&mut file, &mut hasher)?;
    Ok((w as usize, h as usize, format!("{:x}", hasher.finalize())))
}

impl AppState {
    /// Decoded pixels for `image_id`, from the LRU or from disk.
    ///
    /// See the lock-discipline note of `state`: do **not** call this while holding the
    /// `images` lock.
    pub fn decoded(&self, image_id: &str) -> AppResult<Arc<Image<u8>>> {
        match self.cached(image_id) {
            Some(image) => Ok(image),
            None => self.decoded_now(image_id),
        }
    }

    /// [`decoded`](Self::decoded), but of what the user's file holds now: a verdict must not
    /// be that of the frame before.
    pub fn decoded_now(&self, image_id: &str) -> AppResult<Arc<Image<u8>>> {
        let (source, opened) = {
            let images = self.images.lock().expect("images mutex poisoned");
            let entry = images
                .get(image_id)
                .ok_or_else(|| not_found("image", image_id))?;
            // The app's own copy of an upload does not change.
            let is_users = entry.path.as_ref() == Some(&entry.source);
            (entry.source.clone(), is_users.then(|| entry.sha256.clone()))
        };
        let read = std::fs::read(&source);
        let bytes = read.map_err(|e| {
            self.forget(image_id);
            AppError(format!("reading {}: {e}", source.display()))
        })?;
        let present = opened
            .as_ref()
            .map(|_| format!("{:x}", Sha256::digest(&bytes)));
        if present == opened
            && let Some(image) = self.cached(image_id)
        {
            return Ok(image);
        }
        self.forget(image_id);
        let decoded = image::ImageFormat::from_path(&source)
            .and_then(|format| image::load_from_memory_with_format(&bytes, format))
            .map_err(|e| AppError(format!("decoding {}: {e}", source.display())))?;
        let image = Arc::new(to_grey(decoded)?);
        if let Some(sha256) = present.filter(|sha256| Some(sha256) != opened.as_ref()) {
            self.contents_changed(image_id, sha256, image.width(), image.height())?;
        }

        let mut cache = self.decoded.lock().expect("decoded mutex poisoned");
        cache.retain(|(id, _)| id != image_id);
        cache.push((image_id.to_string(), Arc::clone(&image)));
        while cache.len() > DECODED_CACHE_CAPACITY {
            cache.remove(0);
        }
        Ok(image)
    }

    /// From the LRU, as its most recent entry.
    fn cached(&self, image_id: &str) -> Option<Arc<Image<u8>>> {
        let mut cache = self.decoded.lock().expect("decoded mutex poisoned");
        let i = cache.iter().position(|(id, _)| id == image_id)?;
        let hit = cache.remove(i);
        let image = Arc::clone(&hit.1);
        cache.push(hit);
        Some(image)
    }

    pub(super) fn forget(&self, image_id: &str) {
        let mut cache = self.decoded.lock().expect("decoded mutex poisoned");
        cache.retain(|(id, _)| id != image_id);
    }

    /// The file of an image holds another picture now: say so in its entry and on disk, and
    /// drop the pixels and the tiers of the old one.
    fn contents_changed(&self, id: &str, sha256: String, w: usize, h: usize) -> AppResult<()> {
        let (sidecar, unused) = {
            let mut images = self.images.lock().expect("images mutex poisoned");
            let entry = images.get_mut(id).ok_or_else(|| not_found("image", id))?;
            let old = std::mem::replace(&mut entry.sha256, sha256);
            (entry.width, entry.height) = (w, h);
            let sidecar = ImageSidecar::of(entry);
            let used = images.values().any(|entry| entry.sha256 == old);
            (sidecar, (!used && !old.is_empty()).then_some(old))
        };
        self.forget(id);
        if let Some(old) = unused {
            let _ = std::fs::remove_dir_all(self.tiers_dir(&old));
        }
        let path = images_dir(&self.data_dir).join(format!("{id}.json"));
        replace_file(&path, &serde_json::to_vec(&sidecar)?)
    }

    /// Where the tiers of a picture are kept, by its content hash.
    pub fn tiers_dir(&self, sha256: &str) -> PathBuf {
        self.cache_dir.join("grey-tiers").join(sha256)
    }

    /// Register an image that already exists on disk, by path.
    ///
    /// Nothing is copied and nothing is decoded beyond the header: this is what "open a
    /// folder of 3000 frames" is made of. A path already registered keeps its entry, which
    /// gets the size and the hash of what the file holds now.
    pub fn add_image_from_path(&self, path: &Path) -> AppResult<ImageOut> {
        let path = path
            .canonicalize()
            .map_err(|e| AppError(format!("resolving {}: {e}", path.display())))?;
        let (w, h, sha256) = header_and_hash(&path)?;

        let known = {
            let mut images = self.images.lock().expect("images mutex poisoned");
            let entry = images
                .values_mut()
                .find(|e| e.path.as_deref() == Some(path.as_path()));
            entry.map(|entry| {
                entry.source.clone_from(&path);
                (entry.id.clone(), entry.sha256 != sha256)
            })
        };
        if let Some((id, changed)) = known {
            if changed {
                self.contents_changed(&id, sha256, w, h)?;
            }
            let images = self.images.lock().expect("images mutex poisoned");
            let entry = images.get(&id).ok_or_else(|| not_found("image", &id))?;
            return Ok(entry.out());
        }

        let id = self.next_image_id();
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        self.register_image(id, filename, sha256, w, h, Some(path.clone()), path)
    }
}
