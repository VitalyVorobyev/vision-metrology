//! WebAssembly bindings and native self-tests for the interactive playbook.

use wasm_bindgen::prelude::*;

pub mod ops;
pub mod scenes;

fn to_js_err(err: String) -> JsValue {
    JsValue::from_str(&err)
}

fn serialize_json<T: serde::Serialize>(val: &T) -> Result<String, JsValue> {
    serde_json::to_string(val).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn generate_scene_json(kind: &str, noise_dn: f32, grad_dn: f32) -> Result<String, JsValue> {
    serialize_json(&scenes::generate_scene(kind, noise_dn, grad_dn))
}

#[wasm_bindgen]
pub fn run_filter_bytes(
    pixels: &[u8],
    w: usize,
    h: usize,
    op: &str,
    param: f32,
) -> Result<Vec<u8>, JsValue> {
    ops::run_filter(pixels, w, h, op, param).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_edges_contours_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::EdgesParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_edges_contours(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[wasm_bindgen]
pub fn run_segment_blobs_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::BlobsParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_segment_blobs(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[wasm_bindgen]
pub fn run_fit_shape_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::FitParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_fit_shape(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[wasm_bindgen]
pub fn run_caliper_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::CaliperParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_caliper(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[wasm_bindgen]
pub fn run_laser_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::LaserParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_laser(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[wasm_bindgen]
pub fn run_bead_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::BeadParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_bead(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[wasm_bindgen]
pub fn run_shape_match_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::MatchParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_shape_match(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_recipes_run_cleanly_on_synthetic_scenes() {
        let plate = scenes::generate_scene("plate", 2.0, 25.0);
        let filtered = ops::run_filter(&plate.pixels, plate.width, plate.height, "median", 2.0)
            .expect("median filter");
        assert_eq!(filtered.len(), plate.pixels.len());
        assert_eq!(
            ops::run_filter(&plate.pixels, plate.width, plate.height, "binomial", 2.0)
                .expect("binomial filter")
                .len(),
            plate.pixels.len()
        );
        assert_eq!(
            ops::run_filter(&plate.pixels, plate.width, plate.height, "gaussian", 1.5)
                .expect("gaussian filter")
                .len(),
            plate.pixels.len()
        );

        let edges = ops::run_edges_contours(
            &plate.pixels,
            plate.width,
            plate.height,
            &ops::EdgesParams {
                smooth_binomial: true,
                auto_hyst: true,
                low_thresh: 12.0,
                high_thresh: 30.0,
                thin: true,
                min_component_size: 8,
                segment_primitives: true,
                max_line_dev: 0.75,
                max_arc_dev: 0.75,
                corner_angle_deg: 28.0,
            },
        )
        .expect("edges+contours");
        assert!(edges.edgel_count > 100);
        assert!(!edges.primitives.is_empty());

        let blobs_clean = scenes::generate_scene("blobs", 1.0, 0.0);
        let blobs_otsu = ops::run_segment_blobs(
            &blobs_clean.pixels,
            blobs_clean.width,
            blobs_clean.height,
            &ops::BlobsParams {
                mode: "otsu".to_string(),
                adaptive_radius: 45,
                adaptive_offset: 16.0,
                morph_op: "open".to_string(),
                morph_radius: 1,
                min_area: 250,
            },
        )
        .expect("otsu blobs");
        assert_eq!(blobs_otsu.blobs.len(), 4);

        let blobs_ramp = scenes::generate_scene("blobs", 1.5, 45.0);
        let blobs_adapt = ops::run_segment_blobs(
            &blobs_ramp.pixels,
            blobs_ramp.width,
            blobs_ramp.height,
            &ops::BlobsParams {
                mode: "adaptive".to_string(),
                adaptive_radius: 45,
                adaptive_offset: 20.0,
                morph_op: "open".to_string(),
                morph_radius: 1,
                min_area: 250,
            },
        )
        .expect("adaptive blobs");
        assert!(blobs_adapt.blobs.len() >= 4);

        let ellipse_scene = scenes::generate_scene("ellipse", 1.5, 0.0);
        let fit = ops::run_fit_shape(
            &ellipse_scene.pixels,
            ellipse_scene.width,
            ellipse_scene.height,
            &ops::FitParams {
                shape: "ellipse".to_string(),
                loss: "tukey".to_string(),
                loss_param: 1.5,
                use_ransac: true,
                inlier_tol: 1.5,
                ransac_iters: 150,
                low_thresh: 15.0,
                high_thresh: 35.0,
            },
        )
        .expect("ellipse fit");
        match fit.model.expect("fitted ellipse") {
            ops::FitShapeModel::Ellipse { a, b, .. } => {
                assert!((a - 86.0).abs() < 1.5, "semi_major={a}");
                assert!((b - 48.0).abs() < 1.5, "semi_minor={b}");
            }
            other => panic!("unexpected fit model: {other:?}"),
        }

        let cal = ops::run_caliper(
            &plate.pixels,
            plate.width,
            plate.height,
            &ops::CaliperParams {
                cx: plate.caliper[0],
                cy: plate.caliper[1],
                angle_deg: plate.caliper[2],
                half_len: plate.caliper[3],
                half_width: plate.caliper[4],
                sigma: 1.0,
                derivative: "dog".to_string(),
                polarity: "any".to_string(),
                threshold: 10.0,
            },
        )
        .expect("caliper");
        assert!(!cal.hits.is_empty());

        let laser_scene = scenes::generate_scene("laser", 1.5, 0.0);
        let laser = ops::run_laser(
            &laser_scene.pixels,
            laser_scene.width,
            laser_scene.height,
            &ops::LaserParams {
                min_width: 2.0,
                max_width: 12.0,
                sigma: 1.1,
                max_jump_px: 8.0,
                median_half_win: 1,
            },
        )
        .expect("laser");
        assert!(laser.valid_count > 200);

        let bead_scene = scenes::generate_scene("bead", 1.5, 0.0);
        let bead = ops::run_bead(
            &bead_scene.pixels,
            bead_scene.width,
            bead_scene.height,
            &ops::BeadParams {
                prior: bead_scene.prior.clone(),
                light_bead: true,
                min_width: 8.0,
                max_width: 20.0,
                spacing: 6.0,
                clearance: 4.0,
                coupled: true,
            },
        )
        .expect("bead");
        assert!(bead.support > 0.7 && bead.support < 0.99);

        let match_scene = scenes::generate_scene("matching", 2.0, 20.0);
        let m = ops::run_shape_match(
            &match_scene.pixels,
            match_scene.width,
            match_scene.height,
            &ops::MatchParams {
                roi_x: match_scene.roi[0],
                roi_y: match_scene.roi[1],
                roi_w: match_scene.roi[2],
                roi_h: match_scene.roi[3],
                min_score: 0.7,
                polarity: "match".to_string(),
                greediness: 0.8,
            },
        )
        .expect("shape match");
        assert_eq!(
            m.matches.len(),
            2,
            "expected 2 bracket instances, got {}",
            m.matches.len()
        );
    }
}
