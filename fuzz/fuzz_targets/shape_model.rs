//! Loading a shape model, saving what was loaded, and loading that again: the second model
//! is the first.

#![no_main]

use libfuzzer_sys::fuzz_target;
use vision_metrology::matching::ShapeModel;

fuzz_target!(|bytes: &[u8]| {
    let Ok(model) = ShapeModel::from_bytes(bytes) else {
        return;
    };
    let saved = model.to_bytes().expect("a loaded model can be saved");
    let again = ShapeModel::from_bytes(&saved).expect("a saved model can be loaded");
    let saved_again = again.to_bytes().expect("a loaded model can be saved");
    assert_eq!(saved, saved_again, "a save and a load change nothing");
});
