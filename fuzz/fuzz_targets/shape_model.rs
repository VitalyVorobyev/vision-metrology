//! Loading a shape model, and saving what was loaded.
//!
//! The saved bytes are not loaded again: a number too large for `f32` loads as infinite and
//! is saved as `null`, which the loader refuses.

#![no_main]

use libfuzzer_sys::fuzz_target;
use vision_metrology::matching::ShapeModel;

fuzz_target!(|bytes: &[u8]| {
    let Ok(model) = ShapeModel::from_bytes(bytes) else {
        return;
    };
    model.to_bytes().expect("a loaded model can be saved");
});
