//! WebAssembly bindings for four `vision-metrology` tools.
//!
//! Each tool has a configuration document ([`serde`] + JSON Schema), a
//! `<tool>_default_config_json` function and a run function that takes a
//! grayscale `u8` image and returns a JSON string. The logic is plain Rust in
//! the tool's module; the `wasm_bindgen` functions here only convert types.
//!
//! Coordinates are pixel centres: the integer coordinate `(i, j)` is the centre
//! of the pixel in column `i`, row `j`.

use serde::Serialize;
use serde::de::DeserializeOwned;
use vision_metrology::ImageView;
use wasm_bindgen::prelude::*;

pub mod caliper;
pub mod contour_primitives;
pub mod contrast;
pub mod laser_stripe;
pub mod shape_match;

/// Borrow `pixels` as a `width × height` image, checking the length.
pub fn image_view(pixels: &[u8], width: u32, height: u32) -> Result<ImageView<'_, u8>, String> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Err(format!("image size must be positive, got {w}x{h}"));
    }
    let expected = w
        .checked_mul(h)
        .ok_or_else(|| format!("image size {w}x{h} overflows"))?;
    if pixels.len() != expected {
        return Err(format!(
            "expected {expected} bytes for a {w}x{h} 8-bit grayscale image, got {}",
            pixels.len()
        ));
    }
    ImageView::from_slice(w, h, w, pixels).map_err(|e| format!("invalid image: {e}"))
}

/// Parse a configuration document; missing fields take their defaults.
pub(crate) fn parse_config<T: DeserializeOwned>(json: &str) -> Result<T, String> {
    serde_json::from_str(json).map_err(|e| format!("invalid config: {e}"))
}

pub(crate) fn to_json<T: Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_string(value).map_err(|e| format!("cannot serialize: {e}"))
}

/// Reject a non-finite or out-of-range number.
pub(crate) fn in_range(name: &str, value: f32, min: f32, max: f32) -> Result<(), String> {
    if value.is_finite() && value >= min && value <= max {
        Ok(())
    } else {
        Err(format!("{name} must be in [{min}, {max}], got {value}"))
    }
}

fn js(result: Result<String, String>) -> Result<String, JsError> {
    result.map_err(|e| JsError::new(&e))
}

/// The default `shape_match` configuration as JSON.
#[wasm_bindgen]
pub fn shape_match_default_config_json() -> Result<String, JsError> {
    js(to_json(&shape_match::ShapeMatchConfig::default()))
}

/// Teach a shape model from the rectangle `(x, y, w, h)` of an image and search
/// the same image for it.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn shape_match(
    pixels: &[u8],
    width: u32,
    height: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    config_json: &str,
) -> Result<String, JsError> {
    js(shape_match::run_json(
        pixels,
        width,
        height,
        [x, y, w, h],
        config_json,
    ))
}

/// The default `caliper` configuration as JSON.
#[wasm_bindgen]
pub fn caliper_default_config_json() -> Result<String, JsError> {
    js(to_json(&caliper::CaliperConfig::default()))
}

/// Measure edges and edge pairs along the segment `(x0, y0) → (x1, y1)`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn caliper(
    pixels: &[u8],
    width: u32,
    height: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    config_json: &str,
) -> Result<String, JsError> {
    js(caliper::run_json(
        pixels,
        width,
        height,
        [x0, y0],
        [x1, y1],
        config_json,
    ))
}

/// The default `laser_stripe` configuration as JSON.
#[wasm_bindgen]
pub fn laser_stripe_default_config_json() -> Result<String, JsError> {
    js(to_json(&laser_stripe::LaserStripeConfig::default()))
}

/// Extract a bright laser stripe, one sample per row or column.
#[wasm_bindgen]
pub fn laser_stripe(
    pixels: &[u8],
    width: u32,
    height: u32,
    config_json: &str,
) -> Result<String, JsError> {
    js(laser_stripe::run_json(pixels, width, height, config_json))
}

/// The default `contour_primitives` configuration as JSON.
#[wasm_bindgen]
pub fn contour_primitives_default_config_json() -> Result<String, JsError> {
    js(to_json(
        &contour_primitives::ContourPrimitivesConfig::default(),
    ))
}

/// Detect edges, link them into contours and fit lines and arcs.
#[wasm_bindgen]
pub fn contour_primitives(
    pixels: &[u8],
    width: u32,
    height: u32,
    config_json: &str,
) -> Result<String, JsError> {
    js(contour_primitives::run_json(
        pixels,
        width,
        height,
        config_json,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default document a caller edits must parse back to the default.
    #[test]
    fn default_documents_round_trip() {
        fn check<T>()
        where
            T: Default + PartialEq + std::fmt::Debug + Serialize + DeserializeOwned,
        {
            let json = to_json(&T::default()).unwrap();
            assert_eq!(parse_config::<T>(&json).unwrap(), T::default(), "{json}");
            assert_eq!(parse_config::<T>("{}").unwrap(), T::default());
        }
        check::<shape_match::ShapeMatchConfig>();
        check::<caliper::CaliperConfig>();
        check::<laser_stripe::LaserStripeConfig>();
        check::<contour_primitives::ContourPrimitivesConfig>();
    }
}
