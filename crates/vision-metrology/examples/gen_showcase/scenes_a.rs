//! Matching, calipers, contours, line segments and filters on photos.

use anyhow::{Context, Result, ensure};
use image::{RgbImage, imageops};
use vision_metrology::Contrast;
use vision_metrology::measure::EdgeSequence;
use vision_metrology::prelude::*;
use vision_metrology::relate::{Measured, Verdict};

use crate::bench::{Clock, TaskBenchmark};
use crate::claim::{claim, moves};

use crate::draw::{
    AMBER, BACKGROUND, CYAN, Figure, GREEN, HEIGHT, ROSE, VIOLET, WIDTH, gray_to_rgb, grid,
    save_asset,
};
use crate::photo::load_source;
use crate::traces::{self, Labels};
use crate::{board, lines, pcb};

/// 360° Shape Matching on Raspberry Pi Pico 2 castellated pads (`pico2_pcb.png`).
pub fn run_shape_matching(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("pico2_pcb.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    let (roi, model) = pcb::pad_model(&photo.luma)?;
    let search_cfg = pcb::pad_search();
    let mut matcher = ShapeMatcher::new();
    let time = clock.time("shape-matching", 2, 10, || {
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
        fig.cross(p, 16.0, 5.0, ROSE);
    }
    // Wrong on purpose: a search that is too strict, and all matches moved.
    let strict = ShapeSearchConfig {
        min_score: Some(0.8),
        ..search_cfg.clone()
    };
    let strict = matcher.find(&photo.luma, &model, &strict)?;
    let mut wrong = vec![("a cutoff of 0.80", pcb::evaluate(&strict, &truth))];
    wrong.extend(moves(2.0).map(|(way, by)| {
        let mut moved = matches.clone();
        moved.iter_mut().for_each(|m| m.position += by);
        (way, pcb::evaluate(&moved, &truth))
    }));
    claim(
        "pads",
        |r: &pcb::PadReport| {
            r.hits == 42 && r.extra == 0 && r.worst_deg < 4.0 && r.offset.norm() < 1.0
        },
        &report,
        &wrong,
    )?;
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
        output_summary: format!(
            "{} of {} labelled pads within 5 px, the taught one included, and {} extra. The labels check the place to 2 px. The score cutoff of {:.2} was chosen on this photo",
            report.hits,
            truth.len(),
            report.extra,
            search_cfg.min_score.unwrap_or_default()
        ),
        time,
        source_credit: "Raspberry Pi Pico 2 top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// A distance over two squares of a printed board, in millimetres (`checker_high.png`, and
/// `checker_low.png` beside it).
pub fn run_length(clock: &Clock) -> Result<TaskBenchmark> {
    let square = board::teach(&load_source("checker_teach.png")?.luma)?;
    let views = board::views();
    let mut model = board::sides();
    let mut matcher = ShapeMatcher::new();
    let mut sides = |image: &Image<u8>| -> Result<(Similarity2f, Vec<Vec<Point2f>>)> {
        let found = matcher.find(image, &square, &board::search())?;
        let pose = found.first().context("no square")?.pose;
        let sides = model.apply(image, &pose).into_iter();
        let sides = sides.map(|side| Ok(side?.hits.iter().map(|e| e.p).collect()));
        Ok((pose, sides.collect::<Result<_>>()?))
    };
    let photos = [load_source(views[0].image)?, load_source(views[1].image)?];
    let time = clock.time("length", 2, 20, || sides(&photos[1].luma).is_ok());
    let found = [sides(&photos[0].luma)?, sides(&photos[1].luma)?];
    // The four lengths, and how far the farthest corner of the square was off its place by OpenCV.
    let measure = |planes: [&Pose3; 2]| {
        let [low, high] = [0, 1].map(|i| views[i].lengths(&found[i].1, planes[i]));
        [low[0], low[1], high[0], high[1]]
    };
    let place = |poses: [&Similarity2f; 2]| {
        let [low, high] = [0, 1].map(|i| views[i].corner_error(poses[i]));
        low.max(high)
    };
    let lengths = measure([&views[0].plane, &views[1].plane]);
    let off = place([&found[0].0, &found[1].0]);
    let taught = Similarity2f::identity();
    claim(
        "printed board",
        |(lengths, off): &([Measured; 4], f32)| {
            let near = |l: &Measured| (l.value - board::NOMINAL).abs() < 0.005;
            let passes =
                |l: &Measured| board::tolerance(board::NOMINAL).check(*l, 2.0) == Ok(Verdict::Pass);
            lengths.iter().all(|l| near(l) && passes(l)) && *off < 1.0
        },
        &(lengths, off),
        &[
            // 10 mm nearer or further is 4 % of a length.
            (
                "the plane of the other image",
                (measure([&views[1].plane, &views[0].plane]), off),
            ),
            (
                "the place in the taught image",
                (lengths, place([&taught, &taught])),
            ),
        ],
    )?;

    let mut fig = Figure::new(
        &photos[1].rgb,
        (0, 105),
        WIDTH as f32 / 437.0,
        0.75,
        (WIDTH, HEIGHT),
    );
    let mut lines = Vec::new();
    for side in &found[1].1 {
        let line = fit_line(side, &FitConfig::default())?.model;
        let across = line.dir.perp() * 6.0;
        for &p in side {
            fig.line(p - across, p + across, 2.0, CYAN);
        }
        fig.line(side[0], side[side.len() - 1], 3.0, GREEN);
        for &p in side {
            fig.dot(p, 4.0, AMBER);
        }
        lines.push((nalgebra::center(&side[0], &side[side.len() - 1]), line.dir));
    }
    // A length runs along the rows of the board, or along its columns, as the other sides do.
    for (from, to, along) in [(0, 1, 2), (2, 3, 0)] {
        let ((a, _), (b, dir), d) = (lines[from], lines[to], lines[along].1);
        let t = (b - a).dot(&dir.perp()) / d.dot(&dir.perp());
        fig.arrow(a, a + d * t, GREEN);
    }
    save_asset(&fig.canvas, "showcase-calipers.png")?;

    let range = lengths.iter().map(|l| l.value);
    Ok(TaskBenchmark {
        id: "length".into(),
        title: "A Length in Millimetres".into(),
        module: "matching + measure + metric + relate".into(),
        image: "showcase-calipers.png".into(),
        width: photos[1].luma.width(),
        height: photos[1].luma.height(),
        pixel_format: "u8".into(),
        task: "Find a taught square of a printed board, measure from its side to the same side of the next white square but one with 7 calipers on each, and convert to millimetres with a calibration from other images.".into(),
        output_summary: format!(
            "2.70 mm in the print, {:.4} to {:.4} mm measured on two images in two directions. The scale comes from the same print",
            range.clone().fold(f64::MAX, f64::min),
            range.fold(0.0, f64::max),
        ),
        time,
        source_credit: "Printed board of the table set, by the maintainer of this repository".into(),
    })
}

/// Radial calipers and a robust circle fit on a ball bearing (`bearing.png`): an illustration of
/// how bad edge points are rejected, with no size to compare.
pub fn run_outliers(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("bearing.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    // What is seen through the bearing is brighter than the steel round it, so the edge falls along
    // every outward caliper. It is the far rim of the bore, not the near one, which is larger in the
    // picture. The nominal circle is a few pixels off on purpose.
    let nominal = Circle2f {
        center: Point2f::new(463.0, 483.0),
        radius: 119.0,
    };
    let (n_calipers, caliper_half_len) = (48, 36.0);
    let mut model = MetrologyModel::new();
    model
        .add(MetrologyObject {
            n_calipers,
            caliper_half_len,
            caliper_half_width: 4.0,
            measure: MeasureConfig {
                threshold: Contrast::Raw(4.5),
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
        })
        .expect("an object that can be measured");
    let id = Similarity2f::identity();
    let time = clock.time("outliers", 2, 15, || model.apply(&photo.luma, &id).len());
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

    // The far rim as read from the photo: centre near (466, 480), radius near 117.
    let (hits, used) = (result.hits.len(), fit.inliers.len());
    anyhow::ensure!(
        hits == n_calipers
            && used * 10 >= hits * 9
            && fit.rms < 1.0
            && (fit.model.radius - 117.0).abs() < 1.5
            && (fit.model.center - Point2f::new(466.0, 480.0)).norm() < 2.0,
        "rim fit: {:?}, rms {}, {used}/{hits}",
        fit.model,
        fit.rms
    );
    save_asset(&fig.canvas, "showcase-outliers.png")?;

    Ok(TaskBenchmark {
        id: "outliers".into(),
        title: "Radial Calipers & Outlier Rejection".into(),
        module: "measure + fit".into(),
        image: "showcase-outliers.png".into(),
        width: w,
        height: h,
        pixel_format: "u8".into(),
        task: "Illustration: fit a circle to the far rim of a bearing's bore with 48 radial calipers and a Tukey loss, from a nominal circle a few pixels off. No size is claimed.".into(),
        output_summary: format!(
            "{used} of {hits} edge points used, the others rejected; rms {:.2} px",
            fit.rms
        ),
        time,
        source_credit: "FAG 6304 RSR ball bearing (Wikimedia Commons, CC-BY-4.0)".into(),
    })
}

/// The outlines of circuit board traces as lines and arcs, and the width of the traces
/// (`pcb_traces.png`). The region has no solder joints.
pub fn run_contours_and_primitives(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("pcb_traces.png")?;
    let labels = Labels::load()?;
    let mut det = Edge2DDetector::new();
    let mut fitted = |image: &Image<u8>| {
        let edgels = det
            .detect(image, &Edge2DConfig::default())
            .expect("a valid config");
        pcb::trace_segments(&pcb::trace_graph(image, &edgels))
    };
    let time = clock.time("contours", 2, 10, || fitted(&photo.luma).fitted.len());
    let found = fitted(&photo.luma);
    let (prims, unexplained) = (found.fitted, found.unexplained);
    let pieces: Vec<Vec<Point2f>> = prims.iter().map(traces::points).collect();
    let report = labels.score(&pieces, 0.0)?;
    let round = labels.score(&pieces, labels.trace_width())?;

    // Wrong on purpose. Taking 1 px off every bright side makes each trace 2 px narrower.
    let narrow = fitted(&FilterWorkspace::new().erode_gray(&photo.luma, 1)?);
    let narrow: Vec<_> = narrow.fitted.iter().map(traces::points).collect();
    let thinned: Vec<_> = pieces.iter().step_by(2).cloned().collect();
    let mut wrong = vec![
        ("traces 2 px narrower", labels.score(&narrow, 0.0)?),
        ("every other piece left out", labels.score(&thinned, 0.0)?),
    ];
    for (way, by) in moves(1.0) {
        let moved = pieces.iter().map(|p| p.iter().map(|q| q + by).collect());
        wrong.push((
            way,
            labels.score(&moved.collect::<Vec<Vec<Point2f>>>(), 0.0)?,
        ));
    }
    claim(
        "traces",
        |r: &traces::Report| {
            let (mean, rms) = r.width_error();
            r.covered >= 0.99
                && r.wrong.len() <= 2
                && r.widths.iter().all(Option::is_some)
                && mean.abs() < 0.35
                && rms < 0.5
        },
        &report,
        &wrong,
    )?;

    // Calipers across the same stations check the fits, but they are no truth: they are ours too.
    let ordered = MeasureConfig {
        select: EdgeSelect::StrongestInOrder(EdgeSequence {
            first: PolaritySelect::Rising,
            second: Some(PolaritySelect::Falling),
        }),
        ..Default::default()
    };
    let mut apart = 0.0;
    for (w, fitted) in labels.widths.iter().zip(&report.widths) {
        let middle = Point2f::new(0.5 * (w.left + w.right), w.row);
        let (sin, cos) = w.angle.to_radians().sin_cos();
        let across = Vec2f::new(cos, -sin) * 8.0;
        let strip = MeasureStrip {
            start: middle - across,
            end: middle + across,
            half_width: 2.0,
            samples: None,
            across: None,
        };
        let mut caliper = Caliper::strip(strip, ordered)?;
        let edges = caliper.measure(&photo.luma);
        let edges = edges.map_err(|why| anyhow::anyhow!("row {}: {why:?}", w.row))?;
        let width = (edges[1].p - edges[0].p).norm() - w.value();
        apart += (width - fitted.context("no width")?).powi(2);
    }
    let apart = (apart / labels.widths.len() as f32).sqrt();
    println!("  calipers and fits differ by {apart:.2} px rms");
    ensure!(apart < 0.3);

    let r = labels.region();
    let corner = (r.x as u32, r.y as u32);
    let scale = WIDTH as f32 / r.width;
    let mut fig = Figure::new(&photo.rgb, corner, scale, 0.6, (WIDTH, HEIGHT));
    for &i in &report.right {
        let line = matches!(prims[i], ContourPrimitive::Line(_));
        fig.polyline(&pieces[i], 2.6, if line { GREEN } else { AMBER });
    }
    for points in &unexplained {
        fig.polyline(points, 2.6, VIOLET);
    }
    for &i in &report.wrong {
        fig.polyline(&pieces[i], 3.4, ROSE);
    }
    for &p in &report.missed {
        fig.dot(p, 2.2, ROSE);
    }
    for w in &labels.widths {
        let (a, b) = (Point2f::new(w.left, w.row), Point2f::new(w.right, w.row));
        fig.line(a, b, 2.0, CYAN);
    }
    save_asset(&fig.canvas, "showcase-contours.png")?;

    let (mean, rms) = report.width_error();
    Ok(TaskBenchmark {
        id: "contours".into(),
        title: "Contour Graph & Line/Arc Segmentation".into(),
        module: "edge + contour".into(),
        image: "showcase-contours.png".into(),
        width: photo.luma.width(),
        height: photo.luma.height(),
        pixel_format: "u8".into(),
        task: "Trace the outlines of copper as fitted lines and arcs, and measure the width of the traces, in a part of the photo without solder joints. The time is for the whole photo.".into(),
        output_summary: format!(
            "{:.1}% of the outlines followed within 2 px, {} points missed, or {} with the corners of the outlines rounded to one trace width. {} right pieces and {} false. {} widths: rms error {rms:.2} px, mean {mean:+.2} px, where two readings differ by 0.37 px. An AI model, not a person, read the outlines and widths from the photo",
            100.0 * report.covered,
            report.missed.len(),
            round.missed.len(),
            report.right.len(),
            report.wrong.len(),
            report.widths.len(),
        ),
        time,
        source_credit: "Labyrinthine PCB macro (quapan, Wikimedia Commons, CC-BY-2.0)".into(),
    })
}

/// Line segments along seven straight edges of an Arduino Uno board (`arduino_uno.png`).
pub fn run_lsd(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("arduino_uno.png")?;
    let mut det = LsdDetector::new();
    let cfg = lines::config();
    let time = clock.time("lsd", 2, 12, || {
        det.detect(&photo.luma, &cfg).unwrap().len()
    });
    let segments = det.detect(&photo.luma, &cfg)?;

    /// The covered points of each edge, of 101, and the mean offset of the segments there, px.
    #[derive(Debug)]
    struct Follow {
        covered: [usize; 7],
        mean: f32,
    }
    let measure = |segments: &[LineSegment2f]| {
        let edges = lines::EDGES.map(|(_, a, b, _)| lines::follow(segments, a, b));
        let offsets: Vec<f32> = edges.iter().flatten().flatten().copied().collect();
        Follow {
            covered: edges.each_ref().map(|e| e.iter().flatten().count()),
            mean: offsets.iter().sum::<f32>() / offsets.len().max(1) as f32,
        }
    };
    let result = measure(&segments);
    let long: Vec<_> = segments
        .iter()
        .filter(|s| s.length > 60.0)
        .cloned()
        .collect();
    let mut wrong = vec![("segments over 60 px only", measure(&long))];
    for (way, by) in [
        ("0.5 px along the normals", 0.5),
        ("0.5 px against them", -0.5),
    ] {
        let mut beside = segments.clone();
        for s in &mut beside {
            let off = s.normal * by;
            (s.p1, s.p2) = (s.p1 + off, s.p2 + off);
        }
        wrong.push((way, measure(&beside)));
    }
    claim(
        "board edges",
        |f: &Follow| {
            let floors = lines::EDGES.map(|e| e.3);
            f.covered.iter().zip(floors).all(|(n, floor)| *n >= floor) && f.mean < 0.3
        },
        &result,
        &wrong,
    )?;

    let mut fig = Figure::new(&photo.rgb, (0, 40), 1.0, 0.6, (WIDTH, HEIGHT));
    for (_, a, b, _) in lines::EDGES {
        let followed = lines::follow(&segments, a, b);
        let (a, b) = (Point2f::from(a), Point2f::from(b));
        let at = |i: usize| a + (b - a) * (i as f32 / 100.0);
        for (i, pair) in followed.windows(2).enumerate() {
            let hit = pair.iter().all(Option::is_some);
            fig.line(at(i), at(i + 1), 2.2, if hit { GREEN } else { ROSE });
        }
    }
    save_asset(&fig.canvas, "showcase-lsd.png")?;

    let covered: usize = result.covered.iter().sum();
    Ok(TaskBenchmark {
        id: "lsd".into(),
        title: "Line Segments (LSD)".into(),
        module: "lsd".into(),
        image: "showcase-lsd.png".into(),
        width: photo.luma.width(),
        height: photo.luma.height(),
        pixel_format: "u8".into(),
        task: "Find seven straight edges of a board as line segments of 10 px or more. The edges were read by eye without looking at the segments.".into(),
        output_summary: format!(
            "{covered} of 707 points on the edges covered, {:.2} px off on average, checked to 0.5 px; from {}% to {}% of an edge. {} segments in the photo, most on traces and print",
            result.mean,
            result.covered.iter().min().unwrap_or(&0) * 100 / 101,
            result.covered.iter().max().unwrap_or(&0) * 100 / 101,
            segments.len(),
        ),
        time,
        source_credit: "Arduino Uno top view (Wikimedia Commons, CC0-1.0)".into(),
    })
}

/// Exact Grayscale Morphology & Filtering strip on PCB traces (`pcb_traces.png`).
pub fn run_morphology(clock: &Clock) -> Result<TaskBenchmark> {
    let photo = load_source("arduino_uno.png")?;
    let (w, h) = (photo.luma.width(), photo.luma.height());

    // Measure full-frame pipeline: median(1) -> top_hat(9) -> morph_gradient(1)
    let mut ws = FilterWorkspace::new();
    let mut med = Image::empty();
    let mut tophat = Image::empty();
    let mut grad = Image::empty();

    let time = clock.time("morphology", 2, 12, || {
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
        task: "Illustration: a 3×3 median, a white top-hat of radius 9 and a morphological gradient over a full frame.".into(),
        output_summary: "The median, then a top-hat and a gradient of it".into(),
        time,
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
