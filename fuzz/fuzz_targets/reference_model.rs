//! Loading a reference model and saving it gives the same bytes, and an inspector built from
//! it judges without a panic.

#![no_main]

use libfuzzer_sys::fuzz_target;
use vision_metrology::Image;
use vision_metrology::surface::{InspectConfig, ReferenceModel, SurfaceInspector};

fuzz_target!(|bytes: &[u8]| {
    let Ok(model) = ReferenceModel::from_bytes(bytes) else {
        return;
    };
    assert_eq!(model.to_bytes(), bytes, "a load and a save change nothing");
    let config = InspectConfig {
        shift_tolerance: 1.5,
        fit_light: true,
        ..Default::default()
    };
    if let Ok(mut inspector) = SurfaceInspector::new(&model, &config) {
        let image = Image::new_fill(model.width(), model.height(), 7u8);
        if let Ok(found) = inspector.inspect(&image, None) {
            assert!(found.judged > 0);
        }
    }
});
