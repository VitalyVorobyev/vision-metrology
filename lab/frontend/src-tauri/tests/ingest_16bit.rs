//! A 16-bit grayscale upload is scaled to 8 bits, the same as by the browser server
//! (`lab/backend/tests/test_ingest_16bit.py` pins the same values).

use std::io::Cursor;

use image::{ImageBuffer, ImageFormat, Luma};
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;

const VALUES: [u16; 6] = [0, 128, 129, 256, 4095, 65535];
const SCALED: [u8; 6] = [0, 0, 1, 1, 16, 255];

#[test]
fn a_16_bit_grayscale_upload_is_scaled_to_8_bits() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");
    let ramp = ImageBuffer::<Luma<u16>, _>::from_raw(6, 1, VALUES.to_vec()).expect("6 x 1");

    let encoded = |format| {
        let mut bytes = Cursor::new(Vec::new());
        ramp.write_to(&mut bytes, format).expect("encodes");
        bytes.into_inner()
    };
    let mut pgm = b"P5\n6 1\n65535\n".to_vec();
    pgm.extend(VALUES.iter().flat_map(|v| v.to_be_bytes()));

    for (name, bytes) in [
        ("ramp.png", encoded(ImageFormat::Png)),
        ("ramp.tiff", encoded(ImageFormat::Tiff)),
        ("ramp.pgm", pgm),
    ] {
        let id = commands::images::images_upload(&state, name.into(), &bytes)
            .expect("upload")
            .id;
        let stored = state.decoded(&id).expect("decodes");
        assert_eq!(stored.data(), &SCALED, "{name}");
    }
}
