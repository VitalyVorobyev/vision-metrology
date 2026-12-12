//! First five real-image showcase generators (matching, calipers, contours, LSD, morphology).

use crate::pcb;
use anyhow::Result;
use image::{Rgb, RgbImage};
use vision_metrology::contour::NodeKind;
use vision_metrology::prelude::*;

use crate::bench::{TaskBenchmark, bench_median_ms};
use crate::draw::{
    AMBER, BG_DARK, BLUE, CYAN, GREEN, ROSE, WHITE, aa_arc, aa_cross, aa_disc, aa_line,
    aa_polyline, blit_zoom_inset, dimmed, draw_pill, fill_rect_alpha, gray_to_rgb, load_source,
    save_asset,
};

/// 1. 360° Shape Matching on Raspberry Pi Pico 2 castellated pads (`pico2_pcb.png`).
pub fn run_shape_matching() -> Result<TaskBenchmark> {
    let photo = load_source("pico2_pcb.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    let (roi, model) = pcb::pad_model(&photo.luma)?;
    let search_cfg = pcb::pad_search();
    let mut matcher = ShapeMatcher::new();
    let (median_ms, fps) = bench_median_ms(2, 10, || {
        matcher.find(&photo.luma, &model, &search_cfg).len()
    });
    let matches = matcher.find(&photo.luma, &model, &search_cfg);

    let mut canvas = dimmed(&photo.rgb, 0.72);
    // Draw teach ROI in cyan on top row
    let teach_corners = [
        Point2f::new(roi.x, roi.y),
        Point2f::new(roi.x + roi.width, roi.y),
        Point2f::new(roi.x + roi.width, roi.y + roi.height),
        Point2f::new(roi.x, roi.y + roi.height),
    ];
    aa_polyline(&mut canvas, &teach_corners, true, 2.2, CYAN, 0.95);

    for m in &matches {
        for p in model.reference_points() {
            let q = m.pose * nalgebra::Point2::new(p.x, p.y);
            aa_disc(&mut canvas, Point2f::new(q.x, q.y), 1.0, GREEN, 0.90);
        }
        aa_cross(&mut canvas, m.position, 5.0, 1.5, AMBER);
    }

    let truth = pcb::pads();
    let report = pcb::evaluate(&matches, &truth);
    for &p in &report.missed {
        aa_cross(&mut canvas, p, 10., 3., ROSE);
    }
    anyhow::ensure!(
        report.extra == 0 && report.missed.is_empty() && report.worst_deg < 8.,
        "check pad labels: {report:?}"
    );
    let overlay = canvas.clone();
    for (x, src, label, color) in [
        (25, &photo.rgb, "INPUT", WHITE),
        (505, &overlay, "MATCHES", GREEN),
    ] {
        blit_zoom_inset(&mut canvas, src, 155, 441, 206, 64, x, 566, 2, color);
        draw_pill(&mut canvas, x, 530, label, 2, color);
    }
    draw_pill(
        &mut canvas,
        24,
        28,
        &format!(
            "{} / {} PADS   |   {} EXTRA   |   MIN SCORE {:.2}",
            report.hits,
            truth.len(),
            report.extra,
            search_cfg.min_score
        ),
        2,
        GREEN,
    );
    draw_pill(
        &mut canvas,
        24,
        74,
        "TEACH ROI IN CYAN   |   FULL ROTATION SEARCH",
        2,
        CYAN,
    );

    save_asset(&canvas, "showcase-shape-matching.png")?;

    Ok(TaskBenchmark {
        id: "shape-matching".into(),
        title: "360° Shape-Based Matching".into(),
        module: "matching".into(),
        image: "showcase-shape-matching.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Teach one castellated edge pad from an ROI and locate every matching instance across full 360° orientation on a Raspberry Pi Pico 2 board.".into(),
        output_summary: format!("{}/{} labelled pads, {} extra detections, including the teaching location (min score {:.2})",report.hits,truth.len(),report.extra,search_cfg.min_score),
        median_ms,
        fps,
        source_credit: "Raspberry Pi Pico 2 top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// Draw radial calipers, hits, and fitted circle from a `MetrologyResult` onto `canvas`.
fn draw_circle_metrology(
    canvas: &mut RgbImage,
    center_nom: Point2f,
    r_nom: f32,
    n_cal: usize,
    cal_half_len: f32,
    res: &MetrologyResult,
    circle_color: [u8; 3],
) {
    for i in 0..n_cal {
        let ang = (i as f32 / n_cal as f32) * std::f32::consts::TAU;
        let dir = Vec2f::new(ang.cos(), ang.sin());
        let p0 = center_nom + dir * (r_nom - cal_half_len);
        let p1 = center_nom + dir * (r_nom + cal_half_len);
        aa_line(canvas, p0, p1, 1.1, CYAN, 0.45);
    }

    if let MetrologyFit::Circle(fit) = &res.fit {
        let inliers: std::collections::HashSet<u32> = fit.inliers.iter().copied().collect();
        for (idx, hit) in res.hits.iter().enumerate() {
            let is_in = inliers.contains(&(idx as u32));
            aa_disc(
                canvas,
                hit.p,
                if is_in { 3.2 } else { 3.8 },
                if is_in { GREEN } else { ROSE },
                0.95,
            );
        }
        aa_arc(
            canvas,
            fit.model.center,
            fit.model.radius,
            0.0,
            std::f32::consts::TAU,
            2.6,
            circle_color,
            0.95,
        );
        aa_cross(canvas, fit.model.center, 10.0, 2.0, AMBER);
    }
}

/// 2. Radial Calipers & Robust Tukey Circle Fit on FAG 6304 Ball Bearing (`bearing.png`).
pub fn run_calipers_and_fit() -> Result<TaskBenchmark> {
    let photo = load_source("bearing.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    // Measure inner bore (steel -> bright sky) and outer raceway.
    let bore_cfg = MeasureConfig {
        threshold: 4.5,
        select: EdgeSelect::Strongest,
        polarity: PolaritySelect::Any,
        ..Default::default()
    };

    let outer_cfg = MeasureConfig {
        threshold: 4.0,
        select: EdgeSelect::Strongest,
        polarity: PolaritySelect::Falling,
        ..Default::default()
    };

    let build_model = || -> MetrologyModel {
        let mut m = MetrologyModel::new();
        m.add(MetrologyObject {
            shape: MetrologyShape::Circle {
                center: Point2f::new(471.5, 473.0),
                radius: 158.0,
                arc: None,
            },
            n_calipers: 48,
            caliper_len: 26.0,
            caliper_width: 4.0,
            measure: bore_cfg,
            fit: FitConfig {
                loss: RobustLoss::Tukey { c: 2.5 },
                ..Default::default()
            },
        });
        m.add(MetrologyObject {
            shape: MetrologyShape::Circle {
                center: Point2f::new(484.0, 486.0),
                radius: 406.0,
                arc: None,
            },
            n_calipers: 56,
            caliper_len: 34.0,
            caliper_width: 5.0,
            measure: outer_cfg,
            fit: FitConfig {
                loss: RobustLoss::Tukey { c: 3.5 },
                ..Default::default()
            },
        });
        m
    };

    let mut model = build_model();
    let id = Similarity2f::identity();
    let (median_ms, fps) = bench_median_ms(2, 15, || model.apply(&photo.luma, &id).len());
    let results: Vec<MetrologyResult> = model
        .apply(&photo.luma, &id)
        .into_iter()
        .map(|r| r.expect("metrology circle fit"))
        .collect();

    let mut canvas = dimmed(&photo.rgb, 0.72);
    draw_circle_metrology(
        &mut canvas,
        Point2f::new(471.5, 473.0),
        158.0,
        48,
        26.0,
        &results[0],
        GREEN,
    );
    draw_circle_metrology(
        &mut canvas,
        Point2f::new(484.0, 486.0),
        406.0,
        56,
        34.0,
        &results[1],
        AMBER,
    );

    // Measure one radial strip to plot a live 1-D edge profile inset in bottom-right
    let sample_rect = MeasureRect {
        center: Point2f::new(471.5 + 164.0, 473.0),
        angle: 0.0,
        half_len: 26.0,
        half_width: 5.0,
    };
    let mut cal = Caliper::rect(sample_rect, bore_cfg);
    let _ = cal.measure(&photo.luma);
    let profile = cal.profile().to_vec();

    // Inset 1-D profile plot in bottom-right
    let (pw, ph) = (250i32, 110i32);
    let (px0, py0) = (w as i32 - pw - 16, h as i32 - ph - 16);
    fill_rect_alpha(&mut canvas, px0, py0, pw, ph, [8, 14, 28], 0.88);
    let box_pts = [
        Point2f::new(px0 as f32, py0 as f32),
        Point2f::new((px0 + pw) as f32, py0 as f32),
        Point2f::new((px0 + pw) as f32, (py0 + ph) as f32),
        Point2f::new(px0 as f32, (py0 + ph) as f32),
    ];
    aa_polyline(&mut canvas, &box_pts, true, 1.5, CYAN, 0.8);
    if profile.len() >= 2 {
        let prof_pts: Vec<Point2f> = profile
            .iter()
            .enumerate()
            .map(|(i, &val)| {
                let x =
                    px0 as f32 + 8.0 + (i as f32 / (profile.len() - 1) as f32) * (pw as f32 - 16.0);
                let y = py0 as f32 + ph as f32 - 10.0 - (val / 255.0) * (ph as f32 - 32.0);
                Point2f::new(x, y)
            })
            .collect();
        aa_polyline(&mut canvas, &prof_pts, false, 2.0, AMBER, 0.95);
    }
    draw_pill(
        &mut canvas,
        px0 + 6,
        py0 + 4,
        "RADIAL 1D CALIPER PROFILE",
        1,
        CYAN,
    );

    let (r_in, rms_in, in_cnt) = match &results[0].fit {
        MetrologyFit::Circle(f) => (f.model.radius, f.rms, f.inliers.len()),
        _ => (0.0, 0.0, 0),
    };
    let (r_out, rms_out, out_cnt) = match &results[1].fit {
        MetrologyFit::Circle(f) => (f.model.radius, f.rms, f.inliers.len()),
        _ => (0.0, 0.0, 0),
    };

    draw_pill(
        &mut canvas,
        16,
        16,
        &format!(
            "BORE R={:.2} PX (RMS {:.2}, {}/{} INLIERS)",
            r_in,
            rms_in,
            in_cnt,
            results[0].hits.len()
        ),
        2,
        GREEN,
    );
    draw_pill(
        &mut canvas,
        16,
        54,
        &format!(
            "OUTER R={:.2} PX (RMS {:.2}, {}/{} INLIERS)",
            r_out,
            rms_out,
            out_cnt,
            results[1].hits.len()
        ),
        2,
        AMBER,
    );

    anyhow::ensure!(
        (153.0..165.0).contains(&r_in)
            && (390.0..410.0).contains(&r_out)
            && in_cnt >= 30
            && out_cnt >= 20,
        "bearing fit lost support"
    );
    save_asset(&canvas, "showcase-calipers.png")?;

    Ok(TaskBenchmark {
        id: "calipers".into(),
        title: "Fixtured Radial Calipers & Circle Fit".into(),
        module: "measure + fit".into(),
        image: "showcase-calipers.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Measure inner bore and outer raceway circles on a machined steel bearing using 104 radial calipers with Tukey robust outlier rejection.".into(),
        output_summary: format!("bore R={:.2} px (rms {:.2} px), outer R={:.2} px ({} outliers rejected)", r_in, rms_in, r_out, (results[0].hits.len() + results[1].hits.len()).saturating_sub(in_cnt + out_cnt)),
        median_ms,
        fps,
        source_credit: "FAG 6304 RSR ball bearing (Wikimedia Commons, CC-BY-4.0)".into(),
    })
}

/// 3. Subpixel Contours & Line/Arc Primitive Segmentation on PCB traces (`pcb_traces.png`).
pub fn run_contours_and_primitives() -> Result<TaskBenchmark> {
    let photo = load_source("pcb_traces.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    let mut det = Edge2DDetector::new();
    let e_cfg = Edge2DConfig::default();
    let run_once = |det: &mut Edge2DDetector| -> (
        usize,
        usize,
        usize,
        usize,
        Vec<ContourPrimitive>,
        Vec<Point2f>,
    ) {
        let edgels = det.detect(&photo.luma, &e_cfg);
        let graph = pcb::trace_graph(&photo.luma, &edgels);
        let prims = pcb::trace_segments(&graph);
        let n_lines = prims
            .iter()
            .filter(|p| matches!(p, ContourPrimitive::Line(_)))
            .count();
        let n_arcs = prims.len() - n_lines;
        let junctions: Vec<Point2f> = graph
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, NodeKind::Junction))
            .map(|n| n.p)
            .collect();
        (
            edgels.len(),
            graph.edges.len(),
            n_lines,
            n_arcs,
            prims,
            junctions,
        )
    };

    let (median_ms, fps) = bench_median_ms(2, 10, || run_once(&mut det).0);
    let (n_edgels, n_edges, n_lines, n_arcs, prims, junctions) = run_once(&mut det);

    let mut canvas = dimmed(&photo.rgb, 0.45);
    for p in &prims {
        match p {
            ContourPrimitive::Line(l) => aa_line(&mut canvas, l.start, l.end, 1.8, BLUE, 0.92),
            ContourPrimitive::Arc(a) => aa_arc(
                &mut canvas,
                a.circle.center,
                a.circle.radius,
                a.start_angle,
                a.sweep_angle,
                2.2,
                AMBER,
                0.95,
            ),
            _ => {}
        }
    }
    for j in &junctions {
        aa_disc(&mut canvas, *j, 3.0, ROSE, 0.92);
    }

    // Keep the entire output visible. The lower strip compares the same
    // difficult solder joints and straight runs before and after fitting.
    let mut panel = RgbImage::from_pixel(w as u32, h as u32 + 300, BG_DARK);
    image::imageops::replace(&mut panel, &canvas, 0, 0);
    for (x, src, label, color) in [
        (14, &photo.rgb, "INPUT", WHITE),
        (490, &canvas, "FITTED BOUNDARIES", CYAN),
    ] {
        blit_zoom_inset(
            &mut panel,
            src,
            268,
            262,
            226,
            96,
            x,
            h as i32 + 92,
            2,
            color,
        );
        draw_pill(&mut panel, x, h as i32 + 50, label, 2, color);
    }
    draw_pill(
        &mut panel,
        14,
        h as i32 + 8,
        &format!(
            "{n_lines} LINES (BLUE)   {n_arcs} ARCS (AMBER)   {} GRAPH JUNCTIONS (ROSE)",
            junctions.len()
        ),
        2,
        WHITE,
    );
    let canvas = panel;

    save_asset(&canvas, "showcase-contours.png")?;

    Ok(TaskBenchmark {
        id: "contours".into(),
        title: "Contour Graph & Line/Arc Segmentation".into(),
        module: "edge + contour".into(),
        image: "showcase-contours.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Extract 2-D subpixel edgels on macro PCB copper traces, build a junction-aware ContourGraph, and segment edges into fitted straight lines and circular arcs.".into(),
        output_summary: format!("{} lines, {} arcs, {} junctions ({n_edges} graph edges, {} edgels)", n_lines, n_arcs, junctions.len(), n_edgels),
        median_ms,
        fps,
        source_credit: "Labyrinthine PCB macro (quapan, Wikimedia Commons, CC-BY-2.0)".into(),
    })
}

/// 4. Subpixel LSD Line Segments on Arduino Uno PCB (`arduino_uno.png`).
pub fn run_lsd() -> Result<TaskBenchmark> {
    let photo = load_source("arduino_uno.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    let mut det = LsdDetector::new();
    let cfg = LsdConfig {
        downscale_levels: 0,
        ang_th: 15.0,
        density_th: 0.60,
        min_length: 10.0,
        ..Default::default()
    };
    let (median_ms, fps) = bench_median_ms(2, 12, || det.detect(&photo.luma, &cfg).len());
    let segs = det.detect(&photo.luma, &cfg);

    let mut canvas = dimmed(&photo.rgb, 0.50);
    let mut kept = 0usize;
    for s in &segs {
        if s.length >= 10.0 {
            let color = if s.length >= 45.0 { GREEN } else { CYAN };
            aa_line(&mut canvas, s.p1, s.p2, 1.5, color, 0.90);
            kept += 1;
        }
    }

    let annotated = canvas.clone();
    blit_zoom_inset(
        &mut canvas,
        &annotated,
        490,
        290,
        150,
        105,
        w as i32 - 316,
        h as i32 - 226,
        2,
        GREEN,
    );

    draw_pill(
        &mut canvas,
        16,
        16,
        &format!("LSD: {} SEGMENTS (LEN >= 10 PX)", kept),
        2,
        CYAN,
    );
    draw_pill(
        &mut canvas,
        16,
        54,
        &format!("FULL {}X{} FRAME", w, h),
        2,
        GREEN,
    );
    draw_pill(
        &mut canvas,
        w as i32 - 312,
        h as i32 - 256,
        "2X ZOOM: QFP PINS & CRYSTAL",
        1,
        GREEN,
    );

    anyhow::ensure!(
        kept > 0 && segs.iter().all(|s| s.length.is_finite()),
        "invalid segments"
    );
    save_asset(&canvas, "showcase-lsd.png")?;

    Ok(TaskBenchmark {
        id: "lsd".into(),
        title: "LSD Subpixel Line Segments".into(),
        module: "lsd".into(),
        image: "showcase-lsd.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Detect NFA-validated subpixel line segments across an entire microcontroller PCB in one pass with a 10 px minimum length.".into(),
        output_summary: format!("{} segments detected ({} >= 10 px)", segs.len(), kept),
        median_ms,
        fps,
        source_credit: "Arduino Uno top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// 5. Exact Grayscale Morphology & Filtering strip on PCB traces (`pcb_traces.png`).
pub fn run_morphology() -> Result<TaskBenchmark> {
    let photo = load_source("arduino_uno.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    // Measure full-frame pipeline: median(1) -> top_hat(9) -> morph_gradient(1)
    let mut ws = FilterWorkspace::new();
    let mut med = Image::empty();
    let mut tophat = Image::empty();
    let mut grad = Image::empty();

    let (median_ms, fps) = bench_median_ms(2, 12, || {
        ws.median_into(&photo.luma, 1, &mut med).unwrap();
        ws.top_hat_into(&med, 9, &mut tophat).unwrap();
        ws.morph_gradient_into(&med, 1, &mut grad).unwrap();
    });
    ws.median_into(&photo.luma, 1, &mut med)?;
    ws.top_hat_into(&med, 9, &mut tophat)?;
    ws.morph_gradient_into(&med, 1, &mut grad)?;

    // Compose a sharp 3-panel 400x360 ROI crop strip (side by side) for maximum visual clarity
    let (cx0, cy0, cw, ch) = (320u32, 160u32, 380u32, 360u32);
    let gutter = 12u32;
    let total_w = cw * 3 + gutter * 2;
    let mut canvas = RgbImage::from_pixel(total_w, ch + 52, BG_DARK);

    let p1 = gray_to_rgb(&photo.luma);
    let p2 = gray_to_rgb(&tophat);
    let p3 = gray_to_rgb(&grad);

    for (panel_idx, src_rgb) in [&p1, &p2, &p3].iter().enumerate() {
        let ox = panel_idx as u32 * (cw + gutter);
        for y in 0..ch {
            for x in 0..cw {
                let mut px = *src_rgb.get_pixel(cx0 + x, cy0 + y);
                // Slight contrast stretch on top-hat & gradient so isolated silkscreen/features pop cleanly
                if panel_idx == 1 {
                    let v = (f32::from(px[0]) * 1.9).round().clamp(0.0, 255.0) as u8;
                    px = Rgb([v, v, v]);
                } else if panel_idx == 2 {
                    let v = (f32::from(px[0]) * 2.2).round().clamp(0.0, 255.0) as u8;
                    px = Rgb([v / 4, v, (v as u16 * 3 / 4) as u8]);
                }
                canvas.put_pixel(ox + x, y + 44, px);
            }
        }
    }

    draw_pill(&mut canvas, 6, 8, "1. INPUT", 2, WHITE);
    draw_pill(
        &mut canvas,
        (cw + gutter + 6) as i32,
        8,
        "2. MEDIAN + TOP-HAT",
        2,
        AMBER,
    );
    draw_pill(
        &mut canvas,
        (2 * (cw + gutter) + 6) as i32,
        8,
        "3. MEDIAN + GRADIENT",
        2,
        GREEN,
    );

    for y in 0..h {
        let mv = med.as_view();
        let tv = tophat.as_view();
        let gv = grad.as_view();
        anyhow::ensure!(tv.row(y).iter().zip(mv.row(y)).all(|(t, m)| t <= m));
        // A 3x3 gradient is local max minus local min.
        if y > 0 && y + 1 < h {
            for x in (1..w - 1).step_by(23) {
                let mut lo = u8::MAX;
                let mut hi = 0;
                for j in y - 1..=y + 1 {
                    for &v in &mv.row(j)[x - 1..=x + 1] {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                anyhow::ensure!(gv.row(y)[x] == hi - lo);
            }
        }
    }
    save_asset(&canvas, "showcase-morphology.png")?;

    Ok(TaskBenchmark {
        id: "morphology".into(),
        title: "Rank & van Herk Grayscale Morphology".into(),
        module: "vm_primitives::filter".into(),
        image: "showcase-morphology.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Run bit-exact 3×3 median denoising, O(1)-per-radius white top-hat illumination flattening (r=9), and morphological gradient over a full frame.".into(),
        output_summary: "Median followed by separate top-hat and gradient filters".into(),
        median_ms,
        fps,
        source_credit: "Arduino Uno top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}
