//! Which grid a mosaic gets when the image borders say nothing about it, as in the browser
//! server (`lab/backend/tests/test_mosaic.py`).

mod common;

use std::io::Cursor;

use common::{Lab, calibrate, golden, read, upload};
use serde_json::{Value, json};
use vision_metrology::Point2f;
use vision_metrology::metric::{BrownConrady5, CameraModel, PinholeIntrinsics, undistort_pixel};
use vm_lab_desktop::commands;
use vm_lab_desktop::commands::mosaic::MosaicResponse;

const AHEAD: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A mosaic of two flat 320×240 images under two cameras 160 mm apart, `z` mm from the plane.
fn mosaic(f: f64, k1: f64, z: f64, grid: Value) -> Result<MosaicResponse, String> {
    mosaic_of((320, 240), 80.0, f, k1, AHEAD, z, grid)
}

/// The same for images of `w`×`h` and cameras turned by `r`, `apart` mm to either side.
fn mosaic_of(
    (w, h): (u32, u32),
    apart: f64,
    f: f64,
    k1: f64,
    r: [[f64; 3]; 3],
    z: f64,
    grid: Value,
) -> Result<MosaicResponse, String> {
    let Lab { state, .. } = &Lab::new();
    let intrinsic = json!({
        "matrix": [[f, 0.0, f64::from(w) / 2.0], [0.0, f, f64::from(h) / 2.0], [0.0, 0.0, 1.0]],
        "distortion": [k1, 0.0, 0.0, 0.0, 0.0],
    });
    let extrinsic = |x: f64| {
        json!({"sensor2camera": [[r[0][0], r[0][1], r[0][2], x], [r[1][0], r[1][1], r[1][2], 0.0],
                                 [r[2][0], r[2][1], r[2][2], z], [0.0, 0.0, 0.0, 1.0]]})
    };
    let doc = json!({
        "intrinsic": {"camera0": intrinsic, "camera1": intrinsic},
        "extrinsic": {"camera0": extrinsic(apart), "camera1": extrinsic(-apart)},
    });
    let calibration = calibrate(state, doc.to_string().into_bytes());
    let mut png = Vec::new();
    image::GrayImage::from_pixel(w, h, image::Luma([160]))
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("png");
    let image = commands::images::images_upload(state, "raw.png".into(), &png)
        .expect("image")
        .id;
    let request = serde_json::from_value(json!({
        "calibration_id": calibration,
        "cameras": [{"camera_index": 0, "image_id": image}, {"camera_index": 1, "image_id": image}],
        "grid": grid,
    }))
    .expect("request");
    commands::mosaic::mosaic(state, request).map_err(|e| e.to_string())
}

fn grid() -> Value {
    json!({"origin_mm": [-60.0, -40.0], "mm_per_px": 1.0, "width": 120, "height": 80})
}

/// The lens model ends 98 px from the centre, inside every border of the image.
#[test]
fn a_lens_that_sees_no_image_border_gets_a_mosaic() {
    let explicit = mosaic(150.0, -0.35, 500.0, grid()).expect("an explicit grid");
    assert_eq!(explicit.union_coverage_fraction, 1.0);
    assert_eq!(explicit.origin_mm, [-60.0, -40.0]);

    let fitted = mosaic(150.0, -0.35, 500.0, json!({})).expect("a fitted grid");
    // Each view is a disc of 488 mm radius, and the discs are 160 mm apart.
    let span = fitted.width as f32 * fitted.mm_per_px;
    assert!(
        (span - 1.04 * (2.0 * 487.95 + 160.0)).abs() < 1.0,
        "{span} mm"
    );
    assert!(fitted.union_coverage_fraction > 0.6);
}

/// The lens model covers most of the image border, a few samples of it, or none. The grid
/// spans what the two cameras see, 160 mm apart, and 2% more on each side.
#[test]
fn the_fitted_grid_holds_all_that_a_wide_lens_sees() {
    for k1 in [-0.15_f64, -0.2, -0.25] {
        let m = mosaic_of((1280, 1024), 80.0, 600.0, k1, AHEAD, 500.0, json!({}))
            .expect("a fitted grid");
        let camera = CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 600.0,
                fy: 600.0,
                cx: 640.0,
                cy: 512.0,
                skew: 0.0,
            },
            distortion: BrownConrady5 {
                k1: k1 as f32,
                ..BrownConrady5::default()
            },
        };
        let (width, height) = (m.mm_per_px * m.width as f32, m.mm_per_px * m.height as f32);
        let (mut inside, mut seen, mut far) = (0, 0, [0.0_f32; 2]);
        for (u, v) in (0..1024)
            .step_by(4)
            .flat_map(|v| (0..1280).step_by(4).map(move |u| (u, v)))
        {
            // On the plane 500 mm in front of the camera.
            let ray = undistort_pixel(&camera, Point2f::new(u as f32, v as f32));
            if ray.x.is_nan() {
                continue;
            }
            let at = [500.0 * ray.x + 80.0, 500.0 * ray.y];
            far = [far[0].max(at[0].abs()), far[1].max(at[1].abs())];
            let (x, y) = (at[0] - m.origin_mm[0], at[1] - m.origin_mm[1]);
            seen += 1;
            inside += usize::from((0.0..=width).contains(&x) && (0.0..=height).contains(&y));
        }
        assert_eq!(inside, seen, "k1 = {k1}");
        assert!(width < 2.12 * far[0] && height < 2.12 * far[1], "k1 = {k1}");
    }
}

/// The plane ends at the horizon, not at the lens: a sample inside the image can lie
/// arbitrarily far away and must not stretch the grid.
#[test]
fn a_view_across_the_horizon_is_fitted_by_its_border() {
    let ((st, ct), (sr, cr)) = (80_f64.to_radians().sin_cos(), 85_f64.to_radians().sin_cos());
    let turn = [
        [cr, -sr * ct, sr * st],
        [sr, cr * ct, -cr * st],
        [0.0, st, ct],
    ];
    let m = mosaic_of((320, 240), 80.0, 150.0, 0.0, turn, 500.0, json!({})).expect("a fitted grid");
    let span = f64::from(m.mm_per_px) * m.width as f64;
    // 8.808 m from the image borders, margin included; 40×40 samples over the images give 712 m.
    assert!((8_800.0..8_815.0).contains(&span), "{span} mm");
}

/// As in the browser server. An image of one column sees a line, which has no grid.
#[test]
fn a_fitted_grid_is_at_most_2000_px_high() {
    let fit = |size| mosaic_of(size, 0.0, 450.0, 0.0, AHEAD, 500.0, json!({}));
    let m = fit((40, 400)).expect("a fitted grid");
    assert_eq!((m.width, m.height), (800, 2000));
    let error = fit((1, 240)).expect_err("a line");
    assert!(error.contains("pass a full grid"), "{error}");
}

#[test]
fn a_plane_that_no_camera_sees_needs_an_explicit_grid() {
    let mut partial = grid();
    partial.as_object_mut().expect("grid").remove("height");
    for grid in [json!({}), partial] {
        let error = mosaic(450.0, 0.0, -500.0, grid).expect_err("nothing to fit");
        assert!(error.contains("pass a full grid"), "{error}");
    }
    let explicit = mosaic(450.0, 0.0, -500.0, grid()).expect("an explicit grid");
    assert_eq!(explicit.union_coverage_fraction, 0.0);
}

/// The mosaic of the tilted plane, as the browser server makes it, and as it is printed there.
#[test]
fn a_mosaic_of_a_tilted_plane_matches_the_golden() {
    let Lab { state, .. } = &Lab::new();
    let fixture = golden("mosaic");
    let mut request = fixture["request"].clone();
    request["calibration_id"] = json!(calibrate(state, read("mosaic_calibration.json")));
    for i in 0..2 {
        request["cameras"][i]["image_id"] = json!(upload(state, &format!("mosaic_{i}.png")));
    }

    // The normal may have any length.
    for scale in [1.0, 3.0] {
        let mut request = request.clone();
        for name in ["nx", "ny", "nz", "d"] {
            request["plane"][name] =
                json!(scale * request["plane"][name].as_f64().expect("number"));
        }
        let request = serde_json::from_value(request).expect("request");
        let response = commands::mosaic::mosaic(state, request).expect("mosaic");
        let actual = serde_json::to_value(&response).expect("JSON");
        for field in [
            "width",
            "height",
            "origin_mm",
            "mm_per_px",
            "union_coverage_fraction",
            "overlap_fraction",
            "seam_disparity_p50",
            "seam_disparity_p95",
            "overlaps",
        ] {
            common::assert_agrees(&actual[field], &fixture["response"][field], field);
        }
        let grey = |png: &[u8]| image::load_from_memory(png).expect("PNG").into_luma8();
        let picture = grey(&commands::mosaic::mosaic_image(&response.id, false).expect("PNG"));
        let golden = grey(&read("mosaic.png"));
        assert_eq!(picture.dimensions(), golden.dimensions());
        let apart = picture
            .iter()
            .zip(golden.iter())
            .map(|(a, b)| a.abs_diff(*b));
        assert!(apart.max() <= Some(1));
        let feather = commands::mosaic::mosaic_image(&response.id, true).expect("PNG");
        let source = commands::mosaic::mosaic_source_id(&response.id).expect("PNG");
        for png in [feather, source] {
            assert_eq!(grey(&png).dimensions(), golden.dimensions());
        }
    }
}
