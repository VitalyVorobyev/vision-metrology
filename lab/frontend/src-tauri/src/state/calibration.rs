//! The calibration registry: stored rigs, and which of their cameras can be used.
//! Mirrors the calibration part of `lab/backend/src/vm_lab/store.py`.

use serde::{Deserialize, Serialize};
use vision_metrology::metric::{CameraModel, Pose3};

use super::{AppState, calibrations_dir, read_sidecar, skip, write_new};
use crate::error::{AppError, AppResult};

/// A camera and its pose, or why it cannot be used.
type Camera = Result<(CameraModel, Pose3), String>;

pub struct CalibrationEntry {
    pub id: String,
    pub filename: String,
    pub format: String,
    pub n_cameras: usize,
    /// The rig, or why its stored file could not be loaded. Such a calibration is still
    /// listed; [`camera`](Self::camera) refuses it with this reason.
    pub cameras: Result<Vec<Camera>, String>,
}

impl CalibrationEntry {
    /// Camera `index` and its pose, refused with the reason if the rig did not load or this
    /// camera cannot be used.
    pub fn camera(&self, index: usize) -> AppResult<(CameraModel, Pose3)> {
        let cameras = self.cameras.as_ref().map_err(|why| AppError(why.clone()))?;
        let camera = cameras.get(index).ok_or_else(|| {
            AppError(format!(
                "camera_index {index} out of range (calibration has {} cameras)",
                cameras.len()
            ))
        })?;
        camera.clone().map_err(AppError)
    }
}

#[derive(Serialize, Deserialize)]
struct CalibrationSidecar {
    id: String,
    filename: String,
    format: String,
    /// What the list shows for a rig that no longer loads. Zero in a sidecar written
    /// before this field existed.
    #[serde(default)]
    n_cameras: usize,
}

impl AppState {
    pub(super) fn rehydrate_calibrations(&self) -> AppResult<()> {
        let dir = calibrations_dir(&self.data_dir);
        let mut calibrations = self
            .calibrations
            .lock()
            .expect("calibrations mutex poisoned");
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("meta") {
                continue;
            }
            let sidecar: CalibrationSidecar = match read_sidecar(&path) {
                Ok(s) => s,
                Err(e) => {
                    skip(&path, e);
                    continue;
                }
            };
            let json_path = dir.join(format!("{}.json", sidecar.id));
            if !json_path.is_file() {
                continue;
            }
            // Listed whether or not it loads: `CalibrationEntry::camera` says why on use.
            let cameras = std::fs::read(&json_path)
                .map_err(|e| format!("calibration {} cannot be read: {e}", sidecar.id))
                .and_then(|raw| load_calibration(&sidecar.format, &raw).map_err(|e| e.0));
            if let Err(why) = &cameras {
                eprintln!("vm-lab: {} cannot be used: {why}", json_path.display());
            }
            calibrations.insert(
                sidecar.id.clone(),
                CalibrationEntry {
                    n_cameras: cameras.as_ref().map_or(sidecar.n_cameras, Vec::len),
                    id: sidecar.id,
                    filename: sidecar.filename,
                    format: sidecar.format,
                    cameras,
                },
            );
        }
        Ok(())
    }

    pub fn add_calibration(
        &self,
        filename: String,
        raw: Vec<u8>,
    ) -> AppResult<crate::types::CalibrationOut> {
        let doc: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| AppError(format!("not valid JSON: {e}")))?;
        let format = detect_calibration_format(&doc)?;
        let cameras = load_calibration(format, &raw)?;
        // A rig with some bad cameras is kept: each is refused when a request names it.
        if let Some(Err(why)) = cameras.first()
            && cameras.iter().all(Result::is_err)
        {
            return Err(AppError(why.clone()));
        }

        let id = {
            let mut counters = self.counters.lock().expect("counters mutex poisoned");
            counters.next_calibration += 1;
            format!("cal-{}", counters.next_calibration)
        };
        let dir = calibrations_dir(&self.data_dir);
        write_new(&dir.join(format!("{id}.json")), &raw)?;
        let sidecar = CalibrationSidecar {
            id: id.clone(),
            filename: filename.clone(),
            format: format.to_string(),
            n_cameras: cameras.len(),
        };
        write_new(
            &dir.join(format!("{id}.meta")),
            &serde_json::to_vec(&sidecar)?,
        )?;

        let out = crate::types::CalibrationOut {
            id: id.clone(),
            filename: filename.clone(),
            format: format.to_string(),
            n_cameras: cameras.len(),
        };
        self.calibrations
            .lock()
            .expect("calibrations mutex poisoned")
            .insert(
                id.clone(),
                CalibrationEntry {
                    id,
                    filename,
                    format: format.to_string(),
                    n_cameras: cameras.len(),
                    cameras: Ok(cameras),
                },
            );
        Ok(out)
    }

    pub fn delete_calibration(&self, id: &str) -> AppResult<()> {
        self.calibrations
            .lock()
            .expect("calibrations mutex poisoned")
            .remove(id)
            .ok_or_else(|| crate::error::not_found("calibration", id))?;
        let dir = calibrations_dir(&self.data_dir);
        let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
        let _ = std::fs::remove_file(dir.join(format!("{id}.meta")));
        Ok(())
    }
}

fn detect_calibration_format(doc: &serde_json::Value) -> AppResult<&'static str> {
    if doc.get("kind").and_then(|v| v.as_str()) == Some("rig_extrinsics") {
        return Ok("rig_extrinsics");
    }
    if doc.get("intrinsic").is_some() && doc.get("extrinsic").is_some() {
        return Ok("table_calibration");
    }
    Err(AppError(
        "unrecognized calibration format: expected a RigExtrinsicsExport document \
         (kind=\"rig_extrinsics\") or a table_calibration calibration.json \
         (top-level \"intrinsic\"/\"extrinsic\")"
            .to_string(),
    ))
}

/// Every camera of a rig, or why that camera cannot be used. The importers refuse a rig with
/// one bad camera; the lab keeps it usable through the others, as the browser server does
/// (`store.py`). An error when the fault is not in single cameras.
fn load_calibration(format: &str, raw: &[u8]) -> AppResult<Vec<Camera>> {
    let load = if format == "rig_extrinsics" {
        vision_metrology::metric::io::import_rig_extrinsics
    } else {
        vision_metrology::metric::io::import_table_calibration
    };
    let whole = match load(raw) {
        Ok(cameras) => return Ok(cameras.into_iter().map(Ok).collect()),
        Err(e) => e.to_string(),
    };
    if camera_fault(&whole).is_none() {
        return Err(AppError(format!("loading calibration: {whole}")));
    }
    let doc: serde_json::Value = serde_json::from_slice(raw)?;
    let mut cameras = Vec::new();
    for (index, one) in one_camera_documents(format, &doc).iter().enumerate() {
        match load(&serde_json::to_vec(one)?) {
            Ok(loaded) => cameras.extend(loaded.into_iter().map(Ok)),
            Err(e) => {
                let text = e.to_string();
                let why = camera_fault(&text).unwrap_or(&text);
                cameras.push(Err(format!("calibration camera {index}: {why}")));
            }
        }
    }
    Ok(cameras)
}

/// What follows `camera<N>: ` in an importer's message, if it names a camera.
fn camera_fault(message: &str) -> Option<&str> {
    message.match_indices("camera").find_map(|(at, name)| {
        let (number, why) = message[at + name.len()..].split_once(": ")?;
        number.parse::<u32>().ok().map(|_| why)
    })
}

/// `doc` split into one document per camera, in the importer's order.
fn one_camera_documents(format: &str, doc: &serde_json::Value) -> Vec<serde_json::Value> {
    if format == "rig_extrinsics" {
        let count = doc["cameras"].as_array().map_or(0, Vec::len);
        return (0..count)
            .map(|i| {
                let mut one = doc.clone();
                for key in ["cameras", "cam_se3_rig", "sensors"] {
                    if let Some(entry) = doc[key].get(i) {
                        one[key] = serde_json::json!([entry]);
                    }
                }
                one
            })
            .collect();
    }
    let mut names: Vec<&String> = doc["intrinsic"]
        .as_object()
        .map_or_else(Vec::new, |cameras| cameras.keys().collect());
    names.sort_by_key(|name| {
        name.strip_prefix("camera")
            .and_then(|n| n.parse::<u32>().ok())
    });
    names
        .into_iter()
        .map(|name| {
            let mut one = doc.clone();
            for part in ["intrinsic", "extrinsic"] {
                one[part] = serde_json::json!({ name: doc[part][name] });
            }
            one
        })
        .collect()
}
