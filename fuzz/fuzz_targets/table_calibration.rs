//! Importing a table calibration document.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|bytes: &[u8]| {
    let _ = vision_metrology::metric::io::import_table_calibration(bytes);
});
