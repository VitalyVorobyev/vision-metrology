//! WebAssembly bindings and native self-tests for the interactive playbook.

use wasm_bindgen::prelude::*;

pub mod ops;
pub mod scenes;

// The `shape_match`, `caliper`, `laser_stripe` and `contour_primitives` exports
// of this module come from `vm-wasm`, the crate behind the npm package.
pub use vm_wasm::{caliper, contour_primitives, contrast, laser_stripe, shape_match};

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
    let config = serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_edges_contours(pixels, w, h, &config).map_err(to_js_err)?;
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
pub fn run_ribbon_json(
    pixels: &[u8],
    w: usize,
    h: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    let params: ops::RibbonParams =
        serde_json::from_str(params_json).map_err(|e| to_js_err(e.to_string()))?;
    let res = ops::run_ribbon(pixels, w, h, &params).map_err(to_js_err)?;
    serialize_json(&res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_wasm::contour_primitives::ContourPrimitivesConfig;

    fn view(scene: &scenes::ScenePayload) -> vision_metrology::ImageView<'_, u8> {
        vm_wasm::image_view(&scene.pixels, scene.width as u32, scene.height as u32).expect("scene")
    }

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
            &ContourPrimitivesConfig {
                max_line_dev: 0.75,
                max_arc_dev: 0.75,
                corner_angle: 28f32.to_radians(),
                min_component_size: 8,
                ..Default::default()
            },
        )
        .expect("edges+contours");
        assert!(edges.contours.edgel_count > 100);
        assert!(!edges.contours.primitives.is_empty());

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

        let [cx, cy, angle, half_len, half_width] = plate.caliper;
        let (sin, cos) = angle.to_radians().sin_cos();
        let cal = caliper::run(
            view(&plate),
            [cx - half_len * cos, cy - half_len * sin],
            [cx + half_len * cos, cy + half_len * sin],
            &caliper::CaliperConfig {
                half_width,
                threshold: contrast::ContrastDoc::GrayLevels(10.0),
                ..Default::default()
            },
        )
        .expect("caliper");
        assert!(!cal.edges.is_empty());

        let laser_scene = scenes::generate_scene("laser", 1.5, 0.0);
        let laser = laser_stripe::run(
            view(&laser_scene),
            &laser_stripe::LaserStripeConfig {
                max_width: 12.0,
                sigma: 1.1,
                median_half_window: Some(1),
                ..Default::default()
            },
        )
        .expect("laser");
        assert!(laser.valid_count > 200);

        let ribbon_scene = scenes::generate_scene("ribbon", 1.5, 0.0);
        let ribbon = ops::run_ribbon(
            &ribbon_scene.pixels,
            ribbon_scene.width,
            ribbon_scene.height,
            &ops::RibbonParams {
                prior: ribbon_scene.prior.clone(),
                light_ribbon: true,
                min_width: 8.0,
                max_width: 20.0,
                spacing: 6.0,
                clearance: 4.0,
                coupled: true,
            },
        )
        .expect("ribbon");
        assert!(ribbon.support > 0.7 && ribbon.support < 0.99);

        let match_scene = scenes::generate_scene("matching", 2.0, 20.0);
        let m = shape_match::run(
            view(&match_scene),
            match_scene.roi,
            &shape_match::ShapeMatchConfig {
                min_score: Some(0.7),
                max_matches: std::num::NonZeroUsize::new(8),
                greediness: 0.8,
                model_min_contrast: contrast::ContrastDoc::Raw(12.0),
                ..Default::default()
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
