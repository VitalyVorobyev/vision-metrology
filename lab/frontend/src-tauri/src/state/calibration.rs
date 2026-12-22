//! The calibration registry: stored rigs, and which of their cameras can be used.
//! Mirrors the calibration part of `lab/backend/src/vm_lab/store.py`.

use serde::{Deserialize, Serialize};
use vision_metrology::metric::{CameraModel, Pose3};

use super::{AppState, calibrations_dir, read_sidecar, skip, write_new};
use crate::error::{AppError, AppResult};

pub struct CalibrationEntry {
    pub id: String,
    pub filename: String,
    pub format: String,
    pub n_cameras: usize,
    /// The rig, or why its stored file could not be loaded. Such a calibration is still
    /// listed; [`camera`](Self::camera) refuses it with this reason.
    pub cameras: Result<Vec<(CameraModel, Pose3)>, String>,
}

impl CalibrationEntry {
    /// Camera `index` and its pose, refused with the reason if the rig did not load or this
    /// camera cannot project.
    pub fn camera(&self, index: usize) -> AppResult<(CameraModel, Pose3)> {
        let cameras = self.cameras.as_ref().map_err(|why| AppError(why.clone()))?;
        let &(camera, pose) = cameras.get(index).ok_or_else(|| {
            AppError(format!(
                "camera_index {index} out of range (calibration has {} cameras)",
                cameras.len()
            ))
        })?;
        check_camera(index, &camera, &pose)?;
        Ok((camera, pose))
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
        check_usable(&cameras)?;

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

fn load_calibration(format: &str, raw: &[u8]) -> AppResult<Vec<(CameraModel, Pose3)>> {
    let result = if format == "rig_extrinsics" {
        vision_metrology::metric::io::import_rig_extrinsics(raw)
    } else {
        vision_metrology::metric::io::import_table_calibration(raw)
    };
    result.map_err(|e| AppError(format!("loading calibration: {e}")))
}

/// Refuse a camera that loads but cannot project: a parameter or pose that is not finite,
/// or a zero focal length. The browser server checks the same (`store.py`).
fn check_camera(index: usize, camera: &CameraModel, pose: &Pose3) -> AppResult<()> {
    let (k, d) = (camera.intrinsics, camera.distortion);
    let values = [k.fx, k.fy, k.cx, k.cy, k.skew, d.k1, d.k2, d.k3, d.p1, d.p2];
    let finite =
        values.iter().all(|v| v.is_finite()) && pose.to_homogeneous().iter().all(|v| v.is_finite());
    if !finite || k.fx == 0.0 || k.fy == 0.0 {
        return Err(AppError(format!(
            "calibration camera {index} needs finite parameters, a finite pose and non-zero focal lengths"
        )));
    }
    Ok(())
}

/// Refuse a rig none of whose cameras can be used. One with some bad cameras is kept: each
/// is refused when a request names it.
fn check_usable(cameras: &[(CameraModel, Pose3)]) -> AppResult<()> {
    let mut faults: Vec<AppError> = cameras
        .iter()
        .enumerate()
        .filter_map(|(index, (camera, pose))| check_camera(index, camera, pose).err())
        .collect();
    if !cameras.is_empty() && faults.len() == cameras.len() {
        return Err(faults.swap_remove(0));
    }
    Ok(())
}
