//! Each tool against area-sampled synthetic scenes with known subpixel truth.
//!
//! A pixel `(i, j)` holds the average of the scene over the square
//! `[i − ½, i + ½] × [j − ½, j + ½]`, so the truth below is in pixel-centre
//! coordinates. A corner-based convention would be off by half a pixel.

use vm_wasm::caliper::{self, CaliperConfig};
use vm_wasm::contour_primitives::{self, ContourPrimitivesConfig, PrimitiveDto};
use vm_wasm::image_view;
use vm_wasm::laser_stripe::{self, LaserAxis, LaserStripeConfig};
use vm_wasm::shape_match::{self, RefinementDoc, ShapeMatchConfig};

const DARK: f32 = 40.0;
const BRIGHT: f32 = 200.0;

/// Area-sample the region where `inside` is true.
fn render(w: usize, h: usize, inside: impl Fn(f32, f32) -> bool) -> Vec<u8> {
    const N: usize = 16;
    let mut out = Vec::with_capacity(w * h);
    for j in 0..h {
        for i in 0..w {
            let mut hits = 0usize;
            for sj in 0..N {
                let y = j as f32 - 0.5 + (sj as f32 + 0.5) / N as f32;
                for si in 0..N {
                    let x = i as f32 - 0.5 + (si as f32 + 0.5) / N as f32;
                    hits += usize::from(inside(x, y));
                }
            }
            let cover = hits as f32 / (N * N) as f32;
            out.push((DARK + (BRIGHT - DARK) * cover).round() as u8);
        }
    }
    out
}

/// Signed distance to an L-shaped part centred on the origin.
fn part_sdf(x: f32, y: f32) -> f32 {
    let boxed = |cx: f32, cy: f32, hx: f32, hy: f32| {
        let (dx, dy) = ((x - cx).abs() - hx, (y - cy).abs() - hy);
        dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
    };
    let outline = boxed(0.0, 12.0, 34.0, 12.0).min(boxed(-22.0, -10.0, 12.0, 14.0));
    let hole = (x - 16.0).hypot(y - 12.0) - 6.0;
    outline.max(-hole)
}

/// Image point to part frame, for a part at `center` rotated by `angle_deg`.
fn to_part(x: f32, y: f32, center: [f32; 2], angle_deg: f32) -> [f32; 2] {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let (dx, dy) = (x - center[0], y - center[1]);
    [c * dx + s * dy, -s * dx + c * dy]
}

const C0: [f32; 2] = [80.0, 80.0];
const C1: [f32; 2] = [221.3, 148.7];
const ANGLE: f32 = 33.0;
const ROI: [f32; 4] = [38.0, 48.0, 84.0, 64.0];

fn part_scene() -> Vec<u8> {
    render(320, 240, |x, y| {
        let a = to_part(x, y, C0, 0.0);
        let b = to_part(x, y, C1, ANGLE);
        part_sdf(a[0], a[1]) < 0.0 || part_sdf(b[0], b[1]) < 0.0
    })
}

/// Teach the part at `C0` and check both copies against truth.
fn check_both_parts(refinement: RefinementDoc, position_tol: f32) {
    let pixels = part_scene();
    let img = image_view(&pixels, 320, 240).unwrap();
    let cfg = ShapeMatchConfig {
        max_matches: None,
        min_score: Some(0.7),
        refinement,
        ..Default::default()
    };
    let out = shape_match::run(img, ROI, &cfg).unwrap();
    assert_eq!(out.matches.len(), 2, "{:?}", out.matches.len());
    assert!(out.model.points > 100);

    let [ox, oy] = out.model.origin;
    let (s, c) = ANGLE.to_radians().sin_cos();
    let (dx, dy) = (ox - C0[0], oy - C0[1]);
    let truth = [
        ([ox, oy], 0.0, C0),
        (
            [C1[0] + c * dx - s * dy, C1[1] + s * dx + c * dy],
            ANGLE,
            C1,
        ),
    ];
    for (position, angle, center) in truth {
        let m = out
            .matches
            .iter()
            .find(|m| (m.x - position[0]).hypot(m.y - position[1]) < 2.0)
            .expect("a match at the true position");
        let err = (m.x - position[0]).hypot(m.y - position[1]);
        assert!(err < position_tol, "position error {err}");
        assert!(
            (m.angle.to_degrees() - angle).abs() < 0.5,
            "angle {}",
            m.angle
        );
        assert!(m.scale.is_none());
        // Half a pixel in x and y would make it 0.4 or 0.5 px.
        let off = m.contour.iter().map(|&[x, y]| {
            let p = to_part(x, y, center, angle);
            part_sdf(p[0], p[1]).abs()
        });
        let mean = off.sum::<f32>() / m.contour.len() as f32;
        assert!(mean < 0.1, "contour distance {mean}");
    }
}

#[test]
fn shape_match_finds_both_parts_at_pixel_centre_coordinates() {
    // The tolerances are the documented accuracy of each refinement; a
    // half-pixel convention error would be 0.7 px.
    check_both_parts(RefinementDoc::SingleFit, 0.3);
    check_both_parts(RefinementDoc::LeastSquares, 0.05);
}

#[test]
fn shape_match_searches_scale_when_asked() {
    let pixels = render(320, 240, |x, y| {
        let a = to_part(x, y, C0, 0.0);
        let b = to_part(x, y, C1, ANGLE);
        part_sdf(a[0], a[1]) < 0.0 || part_sdf(b[0] / 1.2, b[1] / 1.2) < 0.0
    });
    let cfg = ShapeMatchConfig {
        max_matches: None,
        min_score: Some(0.7),
        scale_range: Some([0.9, 1.3]),
        angle_range: Some([20f32, 45.0].map(f32::to_radians)),
        ..Default::default()
    };
    let out = shape_match::run(image_view(&pixels, 320, 240).unwrap(), ROI, &cfg).unwrap();
    assert_eq!(out.matches.len(), 1, "only the rotated copy is in range");
    let scale = out.matches[0].scale.expect("scale is reported");
    assert!((scale - 1.2).abs() < 0.02, "scale {scale}");
}

#[test]
fn caliper_measures_a_bar_to_subpixel_truth() {
    let (left, right) = (40.3f32, 71.8f32);
    let pixels = render(128, 96, |x, _| x >= left && x < right);
    let img = image_view(&pixels, 128, 96).unwrap();
    let out = caliper::run(img, [20.0, 50.0], [100.0, 50.0], &CaliperConfig::default()).unwrap();
    assert_eq!(out.rejected, None);
    assert_eq!(out.edges.len(), 2);
    for (edge, (truth, polarity)) in out.edges.iter().zip([(left, "rising"), (right, "falling")]) {
        assert!((edge.x - truth).abs() < 0.05, "edge at {}", edge.x);
        assert!((edge.y - 50.0).abs() < 1e-4);
        assert!((edge.distance - (truth - 20.0)).abs() < 0.05);
        assert_eq!(edge.polarity, polarity);
    }
    assert_eq!(out.pairs.len(), 1);
    let width = out.pairs[0].width;
    assert!((width - (right - left)).abs() < 0.05, "width {width}");
    assert_eq!(out.profile.len(), 81);
    assert_eq!(out.response.len(), 81);
}

#[test]
fn a_uniform_image_holds_nothing() {
    let pixels = vec![90u8; 64 * 48];
    let img = || image_view(&pixels, 64, 48).unwrap();
    let roi = [4.0, 4.0, 40.0, 40.0];
    let err = shape_match::run(img(), roi, &ShapeMatchConfig::default()).unwrap_err();
    assert!(err.contains("cannot teach a model"), "{err}");

    let out = caliper::run(img(), [10.0, 30.0], [50.0, 30.0], &CaliperConfig::default()).unwrap();
    assert_eq!(out.rejected.as_deref(), Some("no_edge"));
    assert!(out.edges.is_empty() && out.pairs.is_empty());

    let out = laser_stripe::run(img(), &LaserStripeConfig::default()).unwrap();
    assert_eq!((out.scan_count, out.valid_count), (48, 0));
    assert_eq!(out.mean_width, None);
    assert!(out.samples.iter().all(|s| !s.valid && s.center.is_none()));

    let out = contour_primitives::run(img(), &ContourPrimitivesConfig::default()).unwrap();
    assert_eq!(out.edgel_count, 0);
    assert!(out.polylines.is_empty() && out.primitives.is_empty() && out.junctions.is_empty());
}

#[test]
fn laser_stripe_centres_rows_and_columns() {
    let centre = |t: f32| 40.3 + 0.1 * t;
    for axis in [LaserAxis::Rows, LaserAxis::Columns] {
        let pixels = render(96, 96, |x, y| {
            let (along, across) = match axis {
                LaserAxis::Rows => (y, x),
                LaserAxis::Columns => (x, y),
            };
            (across - centre(along)).abs() < 3.0
        });
        let cfg = LaserStripeConfig {
            axis,
            ..Default::default()
        };
        let out = laser_stripe::run(image_view(&pixels, 96, 96).unwrap(), &cfg).unwrap();
        assert_eq!((out.scan_count, out.valid_count), (96, 96));
        for s in &out.samples {
            let truth = centre(s.scan as f32);
            let c = s.center.unwrap();
            assert!((c - truth).abs() < 0.1, "scan {}: {c} vs {truth}", s.scan);
            assert!((s.left.unwrap() - (truth - 3.0)).abs() < 0.15);
            assert!((s.right.unwrap() - (truth + 3.0)).abs() < 0.15);
        }
        assert!((out.mean_width.unwrap() - 6.0).abs() < 0.1);
        // The stripe is on 20 of the 96 scans, so a longer piece is not found.
        let mut part = vec![0; pixels.len()];
        for scan in 40..60 {
            for along in 0..96 {
                let at = match axis {
                    LaserAxis::Rows => scan * 96 + along,
                    LaserAxis::Columns => along * 96 + scan,
                };
                part[at] = pixels[at];
            }
        }
        for (min_lines, found) in [(12, 20), (30, 0)] {
            let cfg = LaserStripeConfig {
                min_lines,
                ..cfg.clone()
            };
            let out = laser_stripe::run(image_view(&part, 96, 96).unwrap(), &cfg).unwrap();
            assert_eq!(out.valid_count, found);
        }
    }
}

#[test]
fn contour_primitives_fit_a_disc_and_a_rectangle() {
    let (cx, cy, r) = (70.3f32, 80.7f32, 40.25f32);
    let (x0, x1, y0, y1) = (150.25f32, 220.6f32, 40.7f32, 120.3f32);
    let pixels = render(256, 160, |x, y| {
        (x - cx).hypot(y - cy) < r || (x >= x0 && x < x1 && y >= y0 && y < y1)
    });
    let img = image_view(&pixels, 256, 160).unwrap();
    let out = contour_primitives::run(img, &ContourPrimitivesConfig::default()).unwrap();

    let (mut arcs, mut lines) = (0, 0);
    for p in &out.primitives {
        match *p {
            PrimitiveDto::Arc {
                cx: ax,
                cy: ay,
                radius,
                rms,
                ..
            } if ax < 130.0 => {
                arcs += 1;
                assert!((ax - cx).hypot(ay - cy) < 0.1, "centre ({ax}, {ay})");
                assert!((radius - r).abs() < 0.15, "radius {radius}");
                assert!(rms < 0.1, "rms {rms}");
            }
            PrimitiveDto::Line { p0, p1, .. } if p0[0] > 130.0 => {
                lines += 1;
                // Each side lies on one of the four true lines.
                let best = [(0, x0), (0, x1), (1, y0), (1, y1)]
                    .map(|(axis, at)| (p0[axis] - at).abs().max((p1[axis] - at).abs()))
                    .into_iter()
                    .fold(f32::INFINITY, f32::min);
                assert!(best < 0.15, "line {p0:?} {p1:?} is {best} px off");
            }
            _ => panic!("unexpected primitive {p:?}"),
        }
    }
    assert!(arcs >= 1 && lines == 4, "{arcs} arcs, {lines} lines");
    assert!(out.edgel_count > 400 && !out.polylines.is_empty());
}

#[test]
fn degenerate_images_and_arguments_never_panic() {
    let sizes = [(1, 1), (2, 2), (1, 64), (64, 1), (3, 3), (5, 40), (16, 16)];
    for (w, h) in sizes {
        let pixels: Vec<u8> = (0..w * h).map(|i| (i * 97 % 251) as u8).collect();
        let (w, h) = (w as u32, h as u32);
        let roi = [0.0, 0.0, w as f32, h as f32];
        let _ = shape_match::run_json(&pixels, w, h, roi, "{}");
        for (start, end) in [
            ([0.0, 0.0], [w as f32, h as f32]),
            ([0.0, 0.0], [2.0 * w as f32, 0.0]),
        ] {
            for derivative in ["derivative_of_gaussian", "continuous"] {
                let cfg = format!(r#"{{"sigma":20,"half_width":500,"derivative":"{derivative}"}}"#);
                let _ = caliper::run_json(&pixels, w, h, start, end, &cfg);
            }
        }
        for axis in ["rows", "columns"] {
            let cfg = format!(r#"{{"axis":"{axis}","sigma":20,"median_half_window":100}}"#);
            laser_stripe::run_json(&pixels, w, h, &cfg).unwrap();
        }
        let cfg = r#"{"min_segment_points":0,"min_component_size":0,"polyline_tolerance":0}"#;
        contour_primitives::run_json(&pixels, w, h, cfg).unwrap();
    }
}

#[test]
fn bad_input_is_an_error_with_a_reason() {
    let pixels = vec![0u8; 64 * 64];
    let laser = |w, h, cfg: &str| laser_stripe::run_json(&pixels, w, h, cfg);
    let shape = |roi, cfg: &str| shape_match::run_json(&pixels, 64, 64, roi, cfg);
    let caliper = |start, end| caliper::run_json(&pixels, 64, 64, start, end, "{}");
    let roi = [0.0, 0.0, 32.0, 32.0];
    let crossed = r#"{"hysteresis":{"manual":{"low":30,"high":10}}}"#;
    for (result, says) in [
        (laser(64, 63, "{}"), "expected 4032 bytes"),
        (laser(0, 0, "{}"), "must be positive"),
        (laser(u32::MAX, u32::MAX, "{}"), "expected"),
        (laser(64, 64, ""), "invalid config"),
        (laser(64, 64, r#"{"sigmas":1}"#), "sigmas"),
        (laser(64, 64, r#"{"sigma":0}"#), "sigma"),
        (laser(64, 64, r#"{"min_lines":0}"#), "min_lines"),
        (laser(64, 64, r#"{"sigma":1e39}"#), "sigma"),
        (shape([f32::NAN, 0.0, 10.0, 10.0], "{}"), "region"),
        (shape([0.0, 0.0, 65.0, 10.0], "{}"), "region"),
        (shape([0.0, 0.0, -1.0, 10.0], "{}"), "region"),
        (
            shape(roi, r#"{"proposal_min_score":0.9,"min_score":0.5}"#),
            "proposal_min_score",
        ),
        (shape(roi, r#"{"min_score":1.5}"#), "min_score"),
        (shape(roi, r#"{"refinement":"interpolate"}"#), "single_fit"),
        (caliper([f32::NAN, 0.0], [10.0, 0.0]), ""),
        (caliper([0.0, 0.0], [1.0e9, 0.0]), ""),
        (caliper([5.0, 5.0], [5.0, 5.0]), ""),
        (
            contour_primitives::run_json(&pixels, 64, 64, crossed),
            "hysteresis.high",
        ),
    ] {
        let error = result.expect_err(says);
        assert!(error.contains(says), "{error}");
    }
}
