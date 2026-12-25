//! Images: what an upload becomes, a folder opened where it is, a curated model over its
//! frames, and what a start survives.

mod common;

use std::io::Cursor;
use std::path::Path;

use common::{Lab, fixtures_dir, read, teach, upload};
use image::{DynamicImage, GrayImage, ImageBuffer, ImageFormat, Luma, RgbImage};
use serde_json::json;
use vm_lab_desktop::commands::{batch, calibration, images, models, teach as teaching};
use vm_lab_desktop::state::AppState;

fn encoded(picture: &DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    picture.write_to(&mut bytes, format).expect("encodes");
    bytes.into_inner()
}

/// 16 bits are scaled, and colours weighted as the library does (BT.601), whether the file is
/// uploaded or opened where it is. `lab/backend/tests/test_library.py` has the same values.
#[test]
fn a_file_becomes_8_bit_grey() {
    let depths: Vec<u16> = vec![0, 128, 129, 256, 4095, 65535];
    let scaled = [0u8, 0, 1, 1, 16, 255];
    let colours: [[u8; 3]; 6] = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [10, 200, 90],
        [255, 255, 255],
        [77, 77, 77],
    ];
    let grey = [76u8, 150, 29, 131, 255, 77];
    let deep = ImageBuffer::<Luma<u16>, _>::from_raw(6, 1, depths.clone()).expect("6 x 1");
    let deep = DynamicImage::ImageLuma16(deep);
    let rgb = RgbImage::from_raw(6, 1, colours.concat()).expect("6 x 1");
    let rgb = DynamicImage::ImageRgb8(rgb);
    let mut pgm = b"P5\n6 1\n65535\n".to_vec();
    pgm.extend(depths.iter().flat_map(|v| v.to_be_bytes()));

    let lab = Lab::new();
    for (name, bytes, stored) in [
        ("deep.png", encoded(&deep, ImageFormat::Png), scaled),
        ("deep.tiff", encoded(&deep, ImageFormat::Tiff), scaled),
        ("deep.pgm", pgm, scaled),
        ("rgb.png", encoded(&rgb, ImageFormat::Png), grey),
        (
            "rgba.png",
            encoded(&rgb.to_rgba8().into(), ImageFormat::Png),
            grey,
        ),
        (
            "rgb16.png",
            encoded(&rgb.to_rgb16().into(), ImageFormat::Png),
            grey,
        ),
        ("rgb.tiff", encoded(&rgb, ImageFormat::Tiff), grey),
        ("rgb.bmp", encoded(&rgb, ImageFormat::Bmp), grey),
        ("rgb.ppm", encoded(&rgb, ImageFormat::Pnm), grey),
    ] {
        let path = lab.dir.path().join(name);
        std::fs::write(&path, &bytes).expect("writes");
        let uploaded = images::images_upload(&lab.state, name.into(), &bytes).expect(name);
        let opened = images::images_open_paths(&lab.state, vec![path.display().to_string()]);
        for id in [&uploaded.id, &opened.expect(name)[0].id] {
            assert_eq!(
                lab.state.decoded(id).expect("decodes").data(),
                &stored,
                "{name}"
            );
        }
    }
    let blank = DynamicImage::ImageLuma8(GrayImage::new(32, 24));
    for format in [ImageFormat::Jpeg, ImageFormat::WebP] {
        let bytes = encoded(&blank, format);
        let image = images::images_upload(&lab.state, "f".into(), &bytes).expect("lossy");
        assert_eq!((image.width, image.height), (32, 24));
    }
}

/// The browser server refuses it with a message of its own.
#[test]
fn a_32_bit_integer_tiff_is_refused() {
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
    let refused = images::images_upload(&Lab::new().state, "deep.tif".into(), &bytes);
    let message = refused.expect_err("32-bit").to_string();
    assert!(message.to_lowercase().contains("tiff"), "{message}");
}

/// A folder of frames, `10.png` written before `2.png`.
fn folder(dir: &Path) {
    std::fs::create_dir(dir).expect("folder");
    for (frame, plate) in [
        ("10.png", "plate_good.png"),
        ("2.png", "plate.png"),
        ("3.png", "plate_empty.png"),
    ] {
        std::fs::copy(fixtures_dir().join(plate), dir.join(frame)).expect("copy");
    }
}

#[test]
fn a_folder_is_opened_where_it_is() {
    let (data, cache) = (Lab::new(), tempfile::tempdir().expect("tempdir"));
    let state = AppState::with_cache_dir(data.dir.path().into(), cache.path().into());
    let state = state.expect("state");
    let frames = data.dir.path().canonicalize().unwrap().join("frames");
    folder(&frames);
    std::fs::write(frames.join("notes.txt"), b"no image").expect("writes");
    let entries = images::images_scan_dir(frames.to_str().unwrap(), false).expect("scan");
    let names: Vec<_> = entries.iter().map(|e| &*e.name).collect();
    assert_eq!(names, ["2.png", "3.png", "10.png"], "in natural order");
    assert!(entries.iter().all(|e| (e.width, e.height) == (320, 240)));

    let paths: Vec<String> = entries.iter().map(|e| e.path.clone()).collect();
    let opened = images::images_open_paths(&state, paths.clone()).expect("open");
    for (image, path) in opened.iter().zip(&paths) {
        assert_eq!(image.path.as_ref(), Some(path));
        assert!(!image.sha256.is_empty());
    }
    // Opened again, it is the same entry.
    let again = images::images_open_paths(&state, paths).expect("open again");
    assert_eq!(again[0].id, opened[0].id);
    assert_eq!(images::images_list(&state).len(), 3);

    // A tier is a file in the cache, rendered once.
    let tier = || images::image_tier_path(&state, &opened[0].id, "preview").expect("tier");
    let path = tier();
    assert!(Path::new(&path).starts_with(cache.path()));
    let written = || {
        std::fs::metadata(&path)
            .expect("a file")
            .modified()
            .unwrap()
    };
    let first = written();
    assert_eq!((tier(), written()), (path.clone(), first));

    // The lab forgets an image; the file is the user's.
    images::images_delete(&state, &opened[0].id).expect("delete");
    assert_eq!(images::images_list(&state).len(), 2);
    assert!(Path::new(&entries[0].path).exists());
}

#[test]
fn a_curated_model_over_the_frames_of_a_folder() {
    let lab = Lab::new();
    let frames = lab.dir.path().join("frames");
    folder(&frames);
    let paths = ["2.png", "3.png", "10.png"].map(|name| frames.join(name).display().to_string());
    let opened = images::images_open_paths(&lab.state, paths.to_vec()).expect("open");
    let ids: Vec<String> = opened.iter().map(|image| image.id.clone()).collect();

    let roi = [90.0_f32, 70.0, 140.0, 100.0];
    let request = json!({"image_id": ids[0], "roi": roi, "min_contrast": 0.2});
    let request = serde_json::from_value(request).expect("request");
    let mut contours = teaching::teach_preview(&lab.state, request)
        .expect("preview")
        .contours;
    contours.sort_by(|a, b| b.length.total_cmp(&a.length));
    let keep: Vec<usize> = contours.iter().take(1).map(|c| c.id).collect();
    let own = json!({"roi": roi, "min_contrast": 0.2, "keep_contours": keep,
                     "origin": [160.0, 120.0], "reference_angle": 0.5});
    let outline = teach(&lab.state, &ids[0], own);
    let whole = teach(
        &lab.state,
        &ids[0],
        json!({"roi": roi, "min_contrast": 0.2}),
    );
    let listed = models::models_list(&lab.state);
    let points = |id: &str| {
        listed
            .iter()
            .find(|m| m.id == id)
            .expect("listed")
            .point_counts[0]
    };

    // What the page draws: four numbers for each point, on the contour that was kept, and
    // turned by the reference angle in the model's own frame.
    let geometry = |frame: &str| {
        let drawn = models::model_geometry(&lab.state, &outline, 0, frame).expect("geometry");
        assert_eq!(drawn.points.len(), 4 * points(&outline));
        drawn.points
    };
    let (sin, cos) = 0.5_f32.sin_cos();
    for (at, own) in geometry("reference")
        .chunks(4)
        .zip(geometry("model").chunks(4))
    {
        let kept = contours[0].points.chunks(2);
        let off = kept.map(|p| (p[0] - at[0]).hypot(p[1] - at[1]));
        assert!(off.fold(f32::MAX, f32::min) < 3.0, "{at:?}");
        let (x, y) = (own[0] - 160.0, own[1] - 120.0);
        let turned = [160.0 + cos * x - sin * y, 120.0 + sin * x + cos * y];
        assert!(
            (turned[0] - at[0]).hypot(turned[1] - at[1]) < 0.01,
            "{at:?}"
        );
    }
    let crop = json!({"model_id": outline, "rect": roi, "px_per_unit": 0.5});
    let crop = serde_json::from_value(crop).expect("request");
    let crop = models::model_crop(&lab.state, &crop).expect("crop");
    let crop = image::load_from_memory(&crop).expect("PNG");
    assert_eq!((crop.width(), crop.height()), (70, 50));

    let request = json!({"model_id": whole, "image_ids": ids, "min_score": 0.6});
    let request = serde_json::from_value(request).expect("request");
    let mut progress = Vec::new();
    let run = batch::batch_find(&lab.state, &request, |p| progress.push(p.total));
    let found: Vec<_> = run
        .expect("batch")
        .items
        .iter()
        .map(|i| i.matches.len())
        .collect();
    assert_eq!((found, progress), (vec![1, 0, 1], vec![3; 3]));
}

#[test]
fn a_record_is_deleted_once() {
    let lab = Lab::new();
    let image = upload(&lab.state, "disc.png");
    let model = teach(&lab.state, &image, json!({}));
    let rig = common::calibrate(&lab.state, read("calibration.json"));
    for again in [false, true] {
        assert_eq!(models::models_delete(&lab.state, &model).is_err(), again);
        assert_eq!(
            calibration::calibration_delete(&lab.state, &rig).is_err(),
            again
        );
        assert_eq!(images::images_delete(&lab.state, &image).is_err(), again);
    }
}

/// `rehydrate` runs in Tauri's `setup` hook, after the window exists: an error there leaves a
/// black window. A model that this build cannot read costs the model, not the session.
#[test]
fn a_start_survives_files_that_cannot_be_read() {
    let lab = Lab::new();
    let image = upload(&lab.state, "disc.png");
    let write = |name: &str, bytes: &[u8]| {
        std::fs::write(lab.dir.path().join("models").join(name), bytes).expect("writes");
    };
    let sidecar = json!({"id": "model-1", "image_id": image, "roi": [0.0, 0.0, 4.0, 4.0],
                         "min_contrast": 0.1, "num_levels": 3});
    write("model-1.json", sidecar.to_string().as_bytes());
    write("model-1.bin", b"not a shape model");
    write("model-2.json", b"{ truncated");
    let state = lab.restarted();
    assert_eq!(images::images_list(&state).len(), 1);
    assert!(models::models_list(&state).is_empty());
}
