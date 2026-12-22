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

/// The browser server refuses it with a message of its own.
#[test]
fn a_32_bit_integer_tiff_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().to_path_buf()).expect("state");

    // Little-endian, one strip of 4 x 1 signed 32-bit pixels after a 10-entry directory.
    let mut bytes = b"II\x2a\0\x08\0\0\0\x0a\0".to_vec();
    let pixels_at = 8 + 2 + 10 * 12 + 4;
    for (tag, value) in [
        (256u16, 4u32),   // width
        (257, 1),         // height
        (258, 32),        // bits per sample
        (259, 1),         // no compression
        (262, 1),         // black is zero
        (273, pixels_at), // strip offset
        (277, 1),         // samples per pixel
        (278, 1),         // rows per strip
        (279, 16),        // strip bytes
        (339, 2),         // signed integer
    ] {
        bytes.extend(tag.to_le_bytes());
        bytes.extend(4u16.to_le_bytes()); // type LONG
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend([0i32, 100, 256, 65536].iter().flat_map(|v| v.to_le_bytes()));

    let error =
        commands::images::images_upload(&state, "deep.tif".into(), &bytes).expect_err("32-bit");
    let message = error.to_string();
    assert!(message.to_lowercase().contains("tiff"), "{message}");
    println!("{message}");
}
