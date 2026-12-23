//! Matching, calipers, contours, line segments and filters on board and bearing photos.

use anyhow::Result;
use image::{RgbImage, imageops};
use vision_metrology::contour::NodeKind;
use vision_metrology::prelude::*;

use crate::bench::{TaskBenchmark, bench_median_ms};
use crate::draw::{
    AMBER, BACKGROUND, CYAN, Figure, GREEN, HEIGHT, ROSE, WIDTH, gray_to_rgb, grid, save_asset,
};
use crate::{pcb, photo::load_source};

/// 1. 360° Shape Matching on Raspberry Pi Pico 2 castellated pads (`pico2_pcb.png`).
pub fn run_shape_matching() -> Result<TaskBenchmark> {
    let photo = load_source("pico2_pcb.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    let (roi, model) = pcb::pad_model(&photo.luma)?;
    let search_cfg = pcb::pad_search();
    let mut matcher = ShapeMatcher::new();
    let (median_ms, fps) = bench_median_ms(2, 10, || {
        matcher
            .find(&photo.luma, &model, &search_cfg)
            .expect("a valid config")
            .len()
    });
    let matches = matcher
        .find(&photo.luma, &model, &search_cfg)
        .expect("a valid config");

    let mut fig = Figure::new(&photo.rgb, (120, 112), 4.0 / 3.0, 0.72, (WIDTH, HEIGHT));
    for m in &matches {
        for p in model.reference_points() {
            let q = m.pose * nalgebra::Point2::new(p.x, p.y);
            fig.dot(Point2f::new(q.x, q.y), 1.2, GREEN);
        }
        fig.cross(m.position, 6.0, 1.8, AMBER);
    }
    fig.rect(roi, 3.0, CYAN);

    let truth = pcb::pads();
    let report = pcb::evaluate(&matches, &truth);
    for &p in &report.missed {
        fig.cross(p, 12.0, 3.0, ROSE);
    }
    anyhow::ensure!(
        report.extra == 0 && report.missed.is_empty() && report.worst_deg < 8.,
        "check pad labels: {report:?}"
    );
    save_asset(&fig.canvas, "showcase-shape-matching.png")?;

    Ok(TaskBenchmark {
        id: "shape-matching".into(),
        title: "360° Shape-Based Matching".into(),
        module: "matching".into(),
        image: "showcase-shape-matching.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Teach one castellated edge pad from an ROI and locate every matching instance across full 360° orientation on a Raspberry Pi Pico 2 board.".into(),
        output_summary: format!("{}/{} labelled pads, {} extra detections, including the teaching location (min score {:.2})",report.hits,truth.len(),report.extra,search_cfg.min_score.unwrap_or_default()),
        median_ms,
        fps,
        source_credit: "Raspberry Pi Pico 2 top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// 2. Radial calipers and a robust circle fit on the bore of a ball bearing (`bearing.png`).
pub fn run_calipers_and_fit() -> Result<TaskBenchmark> {
    let photo = load_source("bearing.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    // The opening is brighter than the steel round it, so its edge falls along every
    // outward caliper. The nominal circle is a few pixels off on purpose.
    let nominal = Circle2f {
        center: Point2f::new(463.0, 483.0),
        radius: 119.0,
    };
    let (n_calipers, caliper_half_len) = (48, 36.0);
    let mut model = MetrologyModel::new();
    model.add(MetrologyObject {
        n_calipers,
        caliper_half_len,
        caliper_half_width: 4.0,
        measure: MeasureConfig {
            threshold: 4.5,
            select: EdgeSelect::Strongest,
            polarity: PolaritySelect::Falling,
            ..Default::default()
        },
        fit: FitConfig {
            loss: RobustLoss::Tukey { c: 2.5 },
            ..Default::default()
        },
        ..MetrologyObject::new(MetrologyShape::Circle {
            center: nominal.center,
            radius: nominal.radius,
            arc: None,
        })
    });
    let id = Similarity2f::identity();
    let (median_ms, fps) = bench_median_ms(2, 15, || model.apply(&photo.luma, &id).len());
    let result = model.apply(&photo.luma, &id).remove(0)?;
    let MetrologyFit::Circle(fit) = &result.fit else {
        anyhow::bail!("expected a circle");
    };

    let mut fig = Figure::new(&photo.rgb, (241, 330), 32.0 / 15.0, 0.8, (WIDTH, HEIGHT));
    for i in 0..n_calipers {
        let (sin, cos) = (i as f32 / n_calipers as f32 * std::f32::consts::TAU).sin_cos();
        let dir = Vec2f::new(cos, sin);
        let at = |r: f32| nominal.center + dir * r;
        fig.line(
            at(nominal.radius - 0.5 * caliper_half_len),
            at(nominal.radius + 0.5 * caliper_half_len),
            2.0,
            CYAN,
        );
    }
    fig.arc(&fit.model, 0.0, std::f32::consts::TAU, 3.0, GREEN);
    for (i, hit) in result.hits.iter().enumerate() {
        let used = fit.inliers.contains(&(i as u32));
        fig.dot(hit.p, 4.0, if used { AMBER } else { ROSE });
    }
    fig.cross(fit.model.center, 12.0, 3.0, GREEN);

    // The bore as read from the photo: centre near (466, 480), radius near 117.
    let (hits, used) = (result.hits.len(), fit.inliers.len());
    anyhow::ensure!(
        hits == n_calipers
            && used * 10 >= hits * 9
            && fit.rms < 1.0
            && (fit.model.radius - 117.0).abs() < 1.5
            && (fit.model.center - Point2f::new(466.0, 480.0)).norm() < 2.0,
        "bore fit: {:?}, rms {}, {used}/{hits}",
        fit.model,
        fit.rms
    );
    save_asset(&fig.canvas, "showcase-calipers.png")?;

    Ok(TaskBenchmark {
        id: "calipers".into(),
        title: "Radial Calipers & Circle Fit".into(),
        module: "measure + fit".into(),
        image: "showcase-calipers.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Measure the bore of a ball bearing with 48 radial calipers and a Tukey-weighted circle fit, starting from a nominal circle a few pixels off.".into(),
        output_summary: format!(
            "radius {:.2} px, rms {:.2} px, {used} of {hits} edge points used",
            fit.model.radius, fit.rms
        ),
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
        let edgels = det.detect(&photo.luma, &e_cfg).expect("a valid config");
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

    let mut fig = Figure::new(&photo.rgb, (200, 230), 2.0, 0.5, (WIDTH, HEIGHT));
    for p in &prims {
        match p {
            ContourPrimitive::Line(l) => fig.line(l.start, l.end, 2.4, GREEN),
            ContourPrimitive::Arc(a) => {
                fig.arc(&a.circle, a.start_angle, a.sweep_angle, 2.8, AMBER);
            }
            _ => {}
        }
    }
    for &j in &junctions {
        fig.dot(j, 4.5, ROSE);
    }
    anyhow::ensure!(n_lines > 0 && n_arcs > 0 && !junctions.is_empty());
    save_asset(&fig.canvas, "showcase-contours.png")?;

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

/// 4. Line segments on an Arduino Uno board (`arduino_uno.png`).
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
    let (median_ms, fps) = bench_median_ms(2, 12, || det.detect(&photo.luma, &cfg).unwrap().len());
    let segs = det.detect(&photo.luma, &cfg)?;

    let mut fig = Figure::new(&photo.rgb, (0, 40), 1.0, 0.5, (WIDTH, HEIGHT));
    for s in &segs {
        fig.line(s.p1, s.p2, 1.8, GREEN);
    }
    // `line_segments_follow_the_board` checks the segments against hand-read edges.
    let long = segs.iter().filter(|s| s.length >= 40.0).count();
    anyhow::ensure!(
        long >= 50
            && segs
                .iter()
                .all(|s| s.length >= cfg.min_length && s.nfa < 0.0),
        "{long} long segments"
    );
    save_asset(&fig.canvas, "showcase-lsd.png")?;

    Ok(TaskBenchmark {
        id: "lsd".into(),
        title: "Line Segments (LSD)".into(),
        module: "lsd".into(),
        image: "showcase-lsd.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Detect straight edges of 10 px or more over a whole board photo at full resolution, each validated against a false-alarm rate.".into(),
        output_summary: format!("{} segments, {long} of them 40 px or longer", segs.len()),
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

    // The filters' response is brightened for display.
    let panel = |img: &Image<u8>, gain: f32| {
        Figure::new(
            &gray_to_rgb(img, gain),
            (330, 290),
            2.0,
            1.0,
            (WIDTH / 2, HEIGHT / 2),
        )
    };
    let canvas = grid([
        &panel(&photo.luma, 1.0),
        &panel(&med, 1.0),
        &panel(&tophat, 1.9),
        &panel(&grad, 1.9),
    ]);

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

/// Five levels of a pyramid at their true sizes, with the full resolution on the left.
pub fn pyramid_levels() -> Result<()> {
    let photo = load_source("arduino_uno.png")?;
    let view = photo.luma.as_view();
    let crop = Image::from_fn(640, 640, |x, y| view.row(y + 40)[x + 160]);
    let mut pyramid = Pyramid::new();
    pyramid.build(crop.as_view(), 5);

    let mut canvas = RgbImage::from_pixel(WIDTH, HEIGHT, BACKGROUND);
    let mut below = 0;
    for i in 0..pyramid.num_levels() {
        let level = pyramid.level(i).expect("level exists");
        let gray = Image::from_fn(level.width(), level.height(), |x, y| {
            level.as_view().row(y)[x] as u8
        });
        let x = if i == 0 { 0 } else { 640 };
        imageops::replace(&mut canvas, &gray_to_rgb(&gray, 1.0), x, below);
        if i > 0 {
            below += gray.height() as i64;
        }
    }
    save_asset(&canvas, "pyramid-levels.png")
}
