//! A colour file becomes grey with the library's BT.601 weights, whether it is uploaded or
//! opened where it is, the same as in the browser server
//! (`lab/backend/tests/test_ingest_colour.py` pins the same values).

use std::io::Cursor;

use image::{DynamicImage, ImageFormat, RgbImage};
use vm_lab_desktop::commands;
use vm_lab_desktop::state::AppState;

const COLOURS: [[u8; 3]; 6] = [
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
    [10, 200, 90],
    [255, 255, 255],
    [77, 77, 77],
];
const GREY: [u8; 6] = [76, 150, 29, 131, 255, 77];

#[test]
fn a_colour_file_becomes_grey_with_the_weights_of_the_library() {
    let dir = tempfile::tempdir().expect("tempdir");
    let state = AppState::new(dir.path().join("data")).expect("state");
    let rgb = RgbImage::from_raw(6, 1, COLOURS.concat()).expect("6 x 1");
    let rgb = DynamicImage::ImageRgb8(rgb);

    for (name, format, picture) in [
        ("rgb.png", ImageFormat::Png, rgb.clone()),
        ("rgba.png", ImageFormat::Png, rgb.to_rgba8().into()),
        ("rgb16.png", ImageFormat::Png, rgb.to_rgb16().into()),
        ("rgb.tiff", ImageFormat::Tiff, rgb.clone()),
        ("rgb.bmp", ImageFormat::Bmp, rgb.clone()),
        ("rgb.ppm", ImageFormat::Pnm, rgb.clone()),
    ] {
        let mut bytes = Cursor::new(Vec::new());
        picture.write_to(&mut bytes, format).expect("encodes");
        let path = dir.path().join(name);
        std::fs::write(&path, bytes.get_ref()).expect("writes");

        let uploaded = commands::images::images_upload(&state, name.into(), bytes.get_ref())
            .expect("upload")
            .id;
        let opened = commands::images::images_open_paths(&state, vec![path.display().to_string()])
            .expect("open")[0]
            .id
            .clone();
        for (how, id) in [("uploaded", uploaded), ("opened", opened)] {
            let grey = state.decoded(&id).expect("decodes");
            assert_eq!(grey.data(), &GREY, "{name}, {how}");
        }
    }
}
