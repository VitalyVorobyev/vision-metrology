//! In-process registries backed by files on disk under the app data directory — a thin
//! Rust port of `lab/backend/src/vm_lab/store.py`'s essentials (images, models,
//! calibrations; counters; rehydrate-from-disk on startup).
//!
//! ## Images are registered eagerly and decoded lazily
//!
//! An [`ImageEntry`] is a *reference* to pixels — a path, a size, a content
//! hash — not the pixels. Decoding happens in [`AppState::decoded`], behind a
//! small LRU. That is what lets "open a folder" mean a directory listing plus
//! a few header reads instead of decoding several thousand frames into memory,
//! and it is why an entry can name a file the user still owns rather than a
//! copy of it under app-data.
//!
//! **Lock discipline**: `decoded` takes the `images` lock itself, briefly, to
//! resolve the entry. A caller must not already be holding it —
//! `std::sync::Mutex` is not reentrant, and the same thread locking twice is a
//! deadlock, not an error (`commands::rectify` has a comment about the one
//! place this bit before).

use std::collections::HashMap;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vision_metrology::matching::ShapeModel;
use vm_primitives::{ChannelOrder, ColorView, Image, LUMA_BT601};

use crate::error::{AppError, AppResult};

mod calibration;
mod recipes;
pub use calibration::CalibrationEntry;
use recipes::recipes_dir;
pub use recipes::{RecipeListOut, RecipeOut, UnreadableRecipeOut};

pub struct ImageEntry {
    pub id: String,
    pub filename: String,
    pub sha256: String,
    pub width: usize,
    pub height: usize,
    /// The file the user opened, when this entry came from a path — `None`
    /// for a byte upload, whose pixels only ever existed inside the app.
    /// Reported to the frontend so a folder view can show provenance.
    pub path: Option<PathBuf>,
    /// The file [`AppState::decoded`] reads pixels from. Equal to `path` for
    /// an opened file; the app's own copy under `images/` for an upload.
    pub source: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct ImageSidecar {
    id: String,
    filename: String,
    width: usize,
    height: usize,
    sha256: String,
    /// The user's own file, for an entry opened by path. `#[serde(default)]`
    /// so a sidecar written before this field existed still loads — such an
    /// entry has its pixels in our own `images/{id}.png` copy.
    #[serde(default)]
    path: Option<String>,
}

pub struct ModelEntry {
    pub id: String,
    pub image_id: String,
    pub roi: [f32; 4],
    pub min_contrast: f32,
    pub max_levels: Option<usize>,
    pub model: ShapeModel,
}

#[derive(Serialize, Deserialize)]
struct ModelSidecar {
    id: String,
    image_id: String,
    roi: [f32; 4],
    min_contrast: f32,
    /// `num_levels` is the name version 0.4 wrote.
    #[serde(alias = "num_levels")]
    max_levels: Option<usize>,
}

#[derive(Default)]
struct Counters {
    next_image: u64,
    next_model: u64,
    next_calibration: u64,
}

/// How many decoded frames stay resident. A workbench walks a folder one
/// frame at a time and occasionally compares two, so a handful covers the real
/// access pattern; the cost of being wrong is one decode, not a failure.
const DECODED_CACHE_CAPACITY: usize = 8;

pub struct AppState {
    pub data_dir: PathBuf,
    /// Where derived, reproducible artefacts live (image tiers). Separate from
    /// `data_dir` because everything here can be deleted and rebuilt, and
    /// should not be backed up with the user's own models.
    pub cache_dir: PathBuf,
    pub images: Mutex<HashMap<String, ImageEntry>>,
    pub models: Mutex<HashMap<String, ModelEntry>>,
    pub calibrations: Mutex<HashMap<String, CalibrationEntry>>,
    /// Recipes are read from their files each time; this orders the changes to them.
    recipes: Mutex<()>,
    counters: Mutex<Counters>,
    /// Decoded pixels, most-recently-used last. `Arc` so a caller can hold a
    /// frame across a long operation without holding this lock.
    decoded: Mutex<Vec<(String, Arc<Image<u8>>)>>,
}

fn images_dir(root: &Path) -> PathBuf {
    root.join("images")
}
fn models_dir(root: &Path) -> PathBuf {
    root.join("models")
}
fn calibrations_dir(root: &Path) -> PathBuf {
    root.join("calibrations")
}

/// A file's pixels as 8-bit grey: a colour one with the library's BT.601 weights, as in the
/// browser server (`store.py`, `_to_gray8`), and a 16-bit one scaled by its full range.
fn to_grey(file: image::DynamicImage) -> AppResult<Image<u8>> {
    let (w, h) = (file.width() as usize, file.height() as usize);
    if !file.color().has_color() {
        return Ok(Image::from_vec(w, h, file.into_luma8().into_raw())?);
    }
    let rgb = file.into_rgb8();
    Ok(ColorView::from_slice(w, h, 3 * w, rgb.as_raw(), ChannelOrder::Rgb)?.to_luma(LUMA_BT601)?)
}

/// Read and parse a JSON sidecar. Errors are per-file and recoverable — see [`skip`].
fn read_sidecar<T: serde::de::DeserializeOwned>(path: &Path) -> AppResult<T> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

/// The highest `N` any file `<prefix>-N.*` in `dir` is named for, whether or not it can be
/// read: ids continue from there, so that no stored file's name is given out again.
fn highest_id(dir: &Path, prefix: &str) -> AppResult<u64> {
    let mut highest = 0;
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name();
        let number = name
            .to_str()
            .and_then(|n| n.strip_prefix(prefix)?.strip_prefix('-')?.split_once('.'))
            .and_then(|(number, _)| number.parse().ok());
        highest = highest.max(number.unwrap_or(0));
    }
    Ok(highest)
}

/// Write a new file. An existing one is never opened, so nothing stored can be overwritten.
fn write_new(path: &Path, bytes: &[u8]) -> AppResult<()> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut file| file.write_all(bytes))
        .map_err(|e| AppError(format!("writing {}: {e}", path.display())))
}

/// One unreadable file must not cost the whole session.
///
/// Rehydration is per file: a sidecar this build cannot parse, or a model
/// written in a format it no longer accepts, is skipped rather than propagated
/// out of `setup`, where it would take the *whole app* down — and, since the
/// window is already on screen by then, look like a black window. A missing
/// model is a missing row in a list the user can see; a dead startup
/// is not something they can act on at all.
fn skip(path: &Path, why: impl std::fmt::Display) {
    eprintln!("vm-lab: ignoring {}: {why}", path.display());
}

impl AppState {
    /// A fresh, empty state rooted at `data_dir` — directories are created but nothing
    /// is loaded. Use [`AppState::rehydrated`] to also load what a previous run left.
    pub fn new(data_dir: PathBuf) -> AppResult<Self> {
        let cache_dir = data_dir.join("cache");
        Self::with_cache_dir(data_dir, cache_dir)
    }

    /// [`AppState::new`] with the derived-artefact cache somewhere else — the
    /// running app puts it in the OS cache directory, tests in a tempdir.
    pub fn with_cache_dir(data_dir: PathBuf, cache_dir: PathBuf) -> AppResult<Self> {
        for dir in [
            images_dir(&data_dir),
            models_dir(&data_dir),
            calibrations_dir(&data_dir),
            recipes_dir(&data_dir),
            cache_dir.clone(),
        ] {
            std::fs::create_dir_all(dir)?;
        }
        // Tiers of a version that turned colour into grey with other weights.
        let _ = std::fs::remove_dir_all(cache_dir.join("tiers"));
        let counters = Counters {
            next_image: highest_id(&images_dir(&data_dir), "img")?,
            next_model: highest_id(&models_dir(&data_dir), "model")?,
            next_calibration: highest_id(&calibrations_dir(&data_dir), "cal")?,
        };
        Ok(Self {
            data_dir,
            cache_dir,
            images: Mutex::new(HashMap::new()),
            models: Mutex::new(HashMap::new()),
            calibrations: Mutex::new(HashMap::new()),
            recipes: Mutex::new(()),
            counters: Mutex::new(counters),
            decoded: Mutex::new(Vec::new()),
        })
    }

    /// Decoded pixels for `image_id`, from the LRU or from disk.
    ///
    /// See the module docs' lock-discipline note: do **not** call this while
    /// holding the `images` lock.
    pub fn decoded(&self, image_id: &str) -> AppResult<Arc<Image<u8>>> {
        let source = {
            let mut cache = self.decoded.lock().expect("decoded mutex poisoned");
            if let Some(i) = cache.iter().position(|(id, _)| id == image_id) {
                // Touch: move to the back, which is the most-recent end.
                let hit = cache.remove(i);
                let img = Arc::clone(&hit.1);
                cache.push(hit);
                return Ok(img);
            }
            let images = self.images.lock().expect("images mutex poisoned");
            images
                .get(image_id)
                .ok_or_else(|| crate::error::not_found("image", image_id))?
                .source
                .clone()
        };

        let decoded = image::open(&source)
            .map_err(|e| AppError(format!("decoding {}: {e}", source.display())))?;
        let img = Arc::new(to_grey(decoded)?);

        let mut cache = self.decoded.lock().expect("decoded mutex poisoned");
        cache.retain(|(id, _)| id != image_id);
        cache.push((image_id.to_string(), Arc::clone(&img)));
        while cache.len() > DECODED_CACHE_CAPACITY {
            cache.remove(0);
        }
        Ok(img)
    }

    /// [`AppState::new`], then load every image/model/calibration whose sidecar and
    /// payload files are both present — mirrors `store.py`'s `rehydrate`.
    pub fn rehydrated(data_dir: PathBuf) -> AppResult<Self> {
        let state = Self::new(data_dir)?;
        state.rehydrate()?;
        Ok(state)
    }

    /// Load what a previous run left behind. Separate from the constructor so
    /// a caller that built the state with its own cache directory can still
    /// rehydrate it.
    pub fn rehydrate(&self) -> AppResult<()> {
        self.rehydrate_images()?;
        self.rehydrate_models()?;
        self.rehydrate_calibrations()
    }

    fn rehydrate_images(&self) -> AppResult<()> {
        let dir = images_dir(&self.data_dir);
        let mut images = self.images.lock().expect("images mutex poisoned");
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let sidecar: ImageSidecar = match read_sidecar(&path) {
                Ok(s) => s,
                Err(e) => {
                    skip(&path, e);
                    continue;
                }
            };
            // Prefer the file the user opened; fall back to our own copy for
            // an entry that came from a byte upload. Neither is decoded here —
            // rehydrating a session must not cost one decode per image.
            let own_copy = dir.join(format!("{}.png", sidecar.id));
            let source = match sidecar.path.as_ref().map(PathBuf::from) {
                Some(p) if p.is_file() => p,
                _ if own_copy.is_file() => own_copy,
                // Both gone: the user moved or deleted the file. Drop the
                // entry rather than keep one that cannot produce pixels.
                _ => continue,
            };
            images.insert(
                sidecar.id.clone(),
                ImageEntry {
                    id: sidecar.id,
                    filename: sidecar.filename,
                    sha256: sidecar.sha256,
                    width: sidecar.width,
                    height: sidecar.height,
                    path: sidecar.path.map(PathBuf::from),
                    source,
                },
            );
        }
        Ok(())
    }

    fn rehydrate_models(&self) -> AppResult<()> {
        let dir = models_dir(&self.data_dir);
        let mut models = self.models.lock().expect("models mutex poisoned");
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let sidecar: ModelSidecar = match read_sidecar(&path) {
                Ok(s) => s,
                Err(e) => {
                    skip(&path, e);
                    continue;
                }
            };
            let bin_path = dir.join(format!("{}.bin", sidecar.id));
            if !bin_path.is_file() {
                continue;
            }
            // A model written by a newer build, or one old enough that its
            // format is no longer supported, is exactly the case this must
            // survive: drop the model, keep the workbench.
            let model = match ShapeModel::load(&bin_path) {
                Ok(m) => m,
                Err(e) => {
                    skip(&bin_path, e);
                    continue;
                }
            };
            models.insert(
                sidecar.id.clone(),
                ModelEntry {
                    id: sidecar.id,
                    image_id: sidecar.image_id,
                    roi: sidecar.roi,
                    min_contrast: sidecar.min_contrast,
                    max_levels: sidecar.max_levels,
                    model,
                },
            );
        }
        Ok(())
    }

    /// Register an image from bytes, keeping our own decoded PNG copy.
    ///
    /// This is the browser shell's shape of "upload", kept for parity and for
    /// drag-and-drop. The desktop path of choice is
    /// [`add_image_from_path`](Self::add_image_from_path), which moves no
    /// pixels at all.
    pub fn add_image_from_bytes(
        &self,
        filename: String,
        raw: &[u8],
    ) -> AppResult<crate::types::ImageOut> {
        let grey = to_grey(image::load_from_memory(raw)?)?;
        let (w, h) = (grey.width(), grey.height());
        let sha256 = format!("{:x}", Sha256::digest(grey.data()));
        let id = self.next_image_id();

        let dir = images_dir(&self.data_dir);
        let own_copy = dir.join(format!("{id}.png"));
        let mut png = Cursor::new(Vec::new());
        image::write_buffer_with_format(
            &mut png,
            grey.data(),
            w as u32,
            h as u32,
            image::ExtendedColorType::L8,
            image::ImageFormat::Png,
        )?;
        write_new(&own_copy, png.get_ref())?;
        self.register_image(id, filename, sha256, w, h, None, own_copy)
    }

    /// Register an image that already exists on disk, by path.
    ///
    /// Nothing is copied and nothing is decoded beyond the header: this is
    /// what "open a folder of 3000 frames" is made of. Re-opening a path
    /// already registered returns the existing entry instead of a duplicate.
    pub fn add_image_from_path(&self, path: &Path) -> AppResult<crate::types::ImageOut> {
        let path = path
            .canonicalize()
            .map_err(|e| AppError(format!("resolving {}: {e}", path.display())))?;

        if let Some(existing) = self
            .images
            .lock()
            .expect("images mutex poisoned")
            .values()
            .find(|e| e.path.as_deref() == Some(path.as_path()))
        {
            return Ok(crate::types::ImageOut {
                id: existing.id.clone(),
                filename: existing.filename.clone(),
                width: existing.width as u32,
                height: existing.height as u32,
                sha256: existing.sha256.clone(),
                path: Some(path.display().to_string()),
            });
        }

        let (w, h) = image::ImageReader::open(&path)
            .map_err(|e| AppError(format!("opening {}: {e}", path.display())))?
            .into_dimensions()
            .map_err(|e| AppError(format!("reading the header of {}: {e}", path.display())))?;

        // Compute content hash from the file stream without decoding pixels: opening a folder
        // reads only directory entries, image headers, and raw file bytes.
        let mut hasher = Sha256::new();
        let mut file = std::fs::File::open(&path)
            .map_err(|e| AppError(format!("reading {}: {e}", path.display())))?;
        std::io::copy(&mut file, &mut hasher)?;
        let sha256 = format!("{:x}", hasher.finalize());

        let id = self.next_image_id();
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        self.register_image(
            id,
            filename,
            sha256,
            w as usize,
            h as usize,
            Some(path.clone()),
            path,
        )
    }

    pub fn delete_image(&self, id: &str) -> AppResult<()> {
        let entry = self
            .images
            .lock()
            .expect("images mutex poisoned")
            .remove(id)
            .ok_or_else(|| crate::error::not_found("image", id))?;
        self.decoded
            .lock()
            .expect("decoded mutex poisoned")
            .retain(|(eid, _)| eid != id);
        let dir = images_dir(&self.data_dir);
        let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
        if entry.path.is_none() {
            let _ = std::fs::remove_file(dir.join(format!("{id}.png")));
        }
        Ok(())
    }

    pub fn delete_model(&self, id: &str) -> AppResult<()> {
        self.models
            .lock()
            .expect("models mutex poisoned")
            .remove(id)
            .ok_or_else(|| crate::error::not_found("model", id))?;
        let dir = models_dir(&self.data_dir);
        let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
        let _ = std::fs::remove_file(dir.join(format!("{id}.bin")));
        Ok(())
    }

    fn next_image_id(&self) -> String {
        let mut counters = self.counters.lock().expect("counters mutex poisoned");
        counters.next_image += 1;
        format!("img-{}", counters.next_image)
    }

    #[allow(clippy::too_many_arguments)]
    fn register_image(
        &self,
        id: String,
        filename: String,
        sha256: String,
        width: usize,
        height: usize,
        path: Option<PathBuf>,
        source: PathBuf,
    ) -> AppResult<crate::types::ImageOut> {
        self.write_image_sidecar(&id, &filename, &sha256, width, height, path.as_deref())?;
        let out = crate::types::ImageOut {
            id: id.clone(),
            filename: filename.clone(),
            width: width as u32,
            height: height as u32,
            sha256: sha256.clone(),
            path: path.as_ref().map(|p| p.display().to_string()),
        };
        self.images.lock().expect("images mutex poisoned").insert(
            id.clone(),
            ImageEntry {
                id,
                filename,
                sha256,
                width,
                height,
                path,
                source,
            },
        );
        Ok(out)
    }

    fn write_image_sidecar(
        &self,
        id: &str,
        filename: &str,
        sha256: &str,
        width: usize,
        height: usize,
        path: Option<&Path>,
    ) -> AppResult<()> {
        let sidecar = ImageSidecar {
            id: id.to_string(),
            filename: filename.to_string(),
            width,
            height,
            sha256: sha256.to_string(),
            path: path.map(|p| p.display().to_string()),
        };
        write_new(
            &images_dir(&self.data_dir).join(format!("{id}.json")),
            &serde_json::to_vec(&sidecar)?,
        )
    }

    pub fn add_model(
        &self,
        image_id: String,
        roi: [f32; 4],
        min_contrast: f32,
        max_levels: Option<usize>,
        model: ShapeModel,
    ) -> AppResult<crate::types::ModelOut> {
        let id = {
            let mut counters = self.counters.lock().expect("counters mutex poisoned");
            counters.next_model += 1;
            format!("model-{}", counters.next_model)
        };

        let dir = models_dir(&self.data_dir);
        let bytes = model
            .to_bytes()
            .map_err(|e| AppError(format!("saving model: {e}")))?;
        write_new(&dir.join(format!("{id}.bin")), &bytes)?;
        let sidecar = ModelSidecar {
            id: id.clone(),
            image_id: image_id.clone(),
            roi,
            min_contrast,
            max_levels,
        };
        write_new(
            &dir.join(format!("{id}.json")),
            &serde_json::to_vec(&sidecar)?,
        )?;

        let origin = model.origin();
        let out = crate::types::ModelOut {
            id: id.clone(),
            image_id: image_id.clone(),
            roi,
            min_contrast,
            max_levels,
            origin: [origin.x, origin.y],
            num_levels_built: model.num_levels(),
            point_counts: (0..model.num_levels())
                .map(|i| model.point_count(i))
                .collect(),
            reference_angle: model.reference_angle(),
        };
        self.models.lock().expect("models mutex poisoned").insert(
            id.clone(),
            ModelEntry {
                id,
                image_id,
                roi,
                min_contrast,
                max_levels,
                model,
            },
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::AppState;

    #[test]
    fn open_path_hashes_without_decoding_pixels() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = AppState::new(dir.path().to_path_buf()).expect("state");
        let img_path = dir.path().join("sample.png");
        image::GrayImage::from_raw(16, 12, vec![128; 16 * 12])
            .expect("buffer")
            .save(&img_path)
            .expect("save png");

        let out = state.add_image_from_path(&img_path).expect("open path");
        assert!(!out.sha256.is_empty());
        assert_eq!(out.width, 16);
        assert_eq!(out.height, 12);
        assert!(
            state.decoded.lock().expect("decoded").is_empty(),
            "add_image_from_path must stay lazy and not populate the decoded LRU"
        );
    }
}
