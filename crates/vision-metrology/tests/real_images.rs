//! Offline, deliberately small development fixtures. See docs/evidence/pcb.md.
#[path = "support/alloc.rs"]
mod alloc;
#[path = "../examples/gen_showcase/pcb.rs"]
mod pcb;
#[path = "../examples/gen_showcase/photo.rs"]
mod photo;
#[path = "support/thread_counts.rs"]
mod thread_counts;
use vision_metrology::prelude::*;
use vision_metrology::relate::{GapReference, Measured, Tolerance, Verdict, gap};

#[test]
fn castellations() {
    let board = photo::load_source("pico2_pcb.png").unwrap();
    assert_eq!(board.rgb.dimensions(), (960, 720));
    let (_, model) = pcb::pad_model(&board.luma).unwrap();
    let mut matcher = ShapeMatcher::new();
    let cfg = pcb::pad_search();
    let truth = pcb::pads();
    assert_eq!(truth.len(), 43);
    let disjoint = ShapeSearchConfig {
        scale_range: Some((0.8, 0.9)),
        ..cfg.clone()
    };
    let (requests, empty, _) = alloc::count(|| {
        matcher
            .find(&board.luma, &model, &disjoint)
            .expect("a valid config")
    });
    assert!(empty.is_empty() && !matcher.truncated());
    assert_eq!(
        requests, 0,
        "disjoint search should skip pyramid construction"
    );
    let (n, matches, bytes) = alloc::count(|| {
        matcher
            .find(&board.luma, &model, &cfg)
            .expect("a valid config")
    });
    eprintln!("cold search {n} allocations, {bytes} bytes");
    let (n, warm, bytes) = alloc::count(|| {
        matcher
            .find(&board.luma, &model, &cfg)
            .expect("a valid config")
    });
    eprintln!("warm search {n} allocations, {bytes} bytes");
    assert_eq!(matches, warm);
    assert_eq!(
        (n, bytes),
        (1, std::mem::size_of_val(warm.as_slice())),
        "warm search must allocate only its output"
    );
    let r = pcb::evaluate(&matches, &truth);
    eprintln!("gallery: {r:?}");
    // The pad at (183, 474) scores 0.646 with this model.
    assert!(r.hits == 42 && r.extra == 0 && r.worst_deg < 8., "{r:?}");
    let mut stricter = cfg.clone();
    stricter.min_score = Some(0.70);
    let mut matcher = thread_counts::ShapeMatcher::new();
    let again = matcher.find(&board.luma, &model, &cfg);
    assert_eq!(again.expect("a valid config"), matches);
    let strict = matcher
        .find(&board.luma, &model, &stricter)
        .expect("a valid config");
    eprintln!("truncated at 0.70: {}", matcher.truncated());
    let r = pcb::evaluate(&strict, &truth);
    eprintln!("0.70: {r:?}");
    assert!(r.hits >= 38 && r.extra == 0, "{r:?}");
    for name in ["pcb_traces.png", "bearing.png"] {
        let other = photo::load_source(name).unwrap();
        let false_positives = matcher
            .find(&other.luma, &model, &cfg)
            .expect("a valid config");
        assert!(false_positives.is_empty(), "{name}: {false_positives:?}");
    }
}

/// A part of a photograph is found where it was taught, also with a band of it painted over.
#[test]
fn a_covered_photo_part_stays_in_place() {
    for (name, roi) in [
        ("pcb_traces.png", (300, 250, 160, 140)),
        ("hpatches_objects_1.png", (250, 200, 180, 160)),
    ] {
        let photo = photo::load_source(name).unwrap().luma;
        let (x0, y0, w, h) = roi;
        let model = ShapeModelBuilder::new()
            .build(
                &photo,
                Rect2f {
                    x: x0 as f32,
                    y: y0 as f32,
                    width: w as f32,
                    height: h as f32,
                },
                &ShapeModelConfig {
                    min_contrast: Contrast::Raw(200.0),
                    ..Default::default()
                },
            )
            .unwrap();
        let mut matcher = thread_counts::ShapeMatcher::new();
        for (refinement, limit) in [
            (Refinement::SingleFit, 0.5),
            (Refinement::LeastSquares, 0.1),
        ] {
            let mut worst = 0f32;
            for percent in [0usize, 10, 20] {
                for side in 0..4 {
                    let (bw, bh) = (w * percent / 100, h * percent / 100);
                    let (xs, ys) = match side {
                        0 => (x0..x0 + bw, y0..y0 + h),
                        1 => (x0 + w - bw..x0 + w, y0..y0 + h),
                        2 => (x0..x0 + w, y0..y0 + bh),
                        _ => (x0..x0 + w, y0 + h - bh..y0 + h),
                    };
                    let mut scene = photo.clone();
                    let stride = photo.width();
                    for y in ys {
                        scene.data_mut()[y * stride + xs.start..y * stride + xs.end].fill(128);
                    }
                    let cfg = ShapeSearchConfig {
                        refinement,
                        angle_range: Some((-0.3, 0.3)),
                        ..Default::default()
                    };
                    let found = matcher.find(&scene, &model, &cfg).expect("a valid config");
                    let m = found.first().expect("most of the part is visible");
                    worst = worst.max((m.position - model.origin()).norm());
                }
            }
            eprintln!("{name} {refinement:?}: worst {worst:.3} px");
            assert!(worst < limit, "{name} {refinement:?}: {worst} px");
        }
    }
}

/// Locate, measure, convert to millimetres, decide: the distance over two squares of a printed board,
/// 2.70 mm, on two images that neither taught the shape nor calibrated the camera. The camera and
/// the planes are OpenCV's, from other poses: see docs/evidence/physical.md. `tools/physical/crops.py` cut the
/// images and prints the numbers. The square lies 66 px or more from its place in the taught image, and
/// must be found within 1 px of the corners that OpenCV gives.
#[test]
fn a_printed_length_passes_and_a_wrong_nominal_fails() {
    // The camera, for a crop whose first pixel was at `at` in the full image.
    let camera = |at: (f32, f32)| CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 21796.717,
            fy: 21795.776,
            cx: 904.865 - at.0,
            cy: 726.965 - at.1,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: 1.71958,
            k2: -558.52,
            k3: 0.0,
            p1: 0.00116386,
            p2: 0.00164889,
        },
    };
    let pose = |t: [f32; 3], r: [f32; 3]| Pose3::new(t.into(), r.into());

    let teach = photo::load_source("checker_teach.png").unwrap().luma;
    let roi = Rect2f {
        x: 246.0,
        y: 39.0,
        width: 127.0,
        height: 100.0,
    };
    let square = ShapeModelBuilder::new()
        .build(&teach, roi, &ShapeModelConfig::default())
        .unwrap();
    // One side of that square and the same side of the next white square but one, along both axes
    // of the board: the middle 60 % between the corners.
    let sides = [
        [(366.7, 45.4), (263.2, 47.2)],
        [(346.6, 215.9), (242.5, 217.5)],
        [(366.7, 45.4), (356.7, 130.5)],
        [(159.7, 48.8), (149.2, 133.7)],
    ];
    let mut model = MetrologyModel::new();
    for [a, b] in sides {
        let (a, b) = (Point2f::new(a.0, a.1), Point2f::new(b.0, b.1));
        let place = |t: f32| a + (b - a) * t;
        model.add(MetrologyObject {
            n_calipers: 7,
            caliper_half_len: 6.0,
            caliper_half_width: 2.0,
            ..MetrologyObject::new(MetrologyShape::Line {
                a: place(0.2),
                b: place(0.8),
            })
        });
    }
    // The corners of the square by OpenCV, here and below: they were not used to find it.
    let taught = [(366.7, 45.4), (356.7, 130.5), (252.8, 132.1), (263.2, 47.2)];
    let search = ShapeSearchConfig {
        angle_range: Some((-0.1, 0.1)),
        scale_range: Some((0.95, 1.05)),
        ..Default::default()
    };

    let low = pose([3.3449, 3.5108, 282.1087], [2.491705, -0.06832, -0.205213]);
    let high = pose(
        [1.9585, -3.2576, 274.9948],
        [2.490443, -0.067726, -0.202948],
    );
    let in_low = [(426.6, 73.5), (416.8, 158.3), (314.3, 159.6), (324.3, 75.0)];
    let in_high = [
        (392.9, 116.3),
        (382.6, 202.0),
        (277.2, 203.9),
        (287.8, 118.3),
    ];
    for (name, at, corners, plane, other) in [
        ("checker_low.png", (728.0, 858.0), in_low, low, high),
        ("checker_high.png", (646.0, 350.0), in_high, high, low),
    ] {
        let image = photo::load_source(name).unwrap().luma;
        let found = ShapeMatcher::new().find(&image, &square, &search).unwrap();
        let part = found.first().expect("the square is in view");
        for (from, to) in taught.iter().zip(corners) {
            let off = part.pose * Point2f::new(from.0, from.1) - Point2f::new(to.0, to.1);
            eprintln!("{name}: a corner is {:.2} px off", off.norm());
            assert!(off.norm() < 1.0, "{name}: found at {:?}", part.position);
        }
        let hits = model.apply(&image, &part.pose).into_iter();
        let hits: Vec<_> = hits.map(|side| side.expect("an edge").hits).collect();
        // The two distances with this plane, each with the 0.04 px for each edge of docs/dimensions.md.
        let lengths = |plane: &Pose3| {
            let camera = camera(at);
            let cfg = FitConfig {
                loss: RobustLoss::Tukey { c: 0.006 },
                tol: 1e-6,
                ..FitConfig::default()
            };
            let line = |side: usize| {
                let mm = hits[side].iter();
                let mm = mm.map(|e| pixel_to_plane(&camera, plane, &Plane3::xy(), e.p).unwrap());
                fit_line(&mm.collect::<Vec<_>>(), &cfg).unwrap()
            };
            [(0, 1), (2, 3)].map(|(a, b)| {
                let width = gap(&line(a), &line(b), GapReference::Mean, 0.05)
                    .unwrap()
                    .width;
                let Measured { value, sigma, .. } = width.expect("parallel sides").middle;
                let sigma = Some(sigma.expect("enough points").hypot(0.0008));
                Measured { value, sigma }
            })
        };
        let verdict = |length: Measured, nominal: f64| {
            let limits = Tolerance {
                lower: Some(nominal - 0.02),
                upper: Some(nominal + 0.02),
            };
            limits.check(length, 2.0).unwrap()
        };
        for length in lengths(&plane) {
            eprintln!("{name}: score {:.3}, {length:?}", part.score);
            assert_eq!(verdict(length, 2.70), Verdict::Pass, "{name}: {length:?}");
            for wrong in [2.66, 2.74] {
                assert_eq!(verdict(length, wrong), Verdict::Fail, "{name}: {length:?}");
            }
        }
        // The plane of the other image, 10 mm away, is a wrong scale of 4 %.
        for length in lengths(&other) {
            assert_eq!(verdict(length, 2.70), Verdict::Fail, "{name}: {length:?}");
        }
    }
}

/// A part with more edges than `max_points` scores nearly 1 on the image it was taught from.
#[test]
fn a_detailed_part_scores_full_on_its_own_image() {
    for (name, x, y, size) in [
        ("arduino_uno.png", 100., 100., 120.),
        ("arduino_uno.png", 300., 200., 120.),
        ("arduino_uno.png", 500., 300., 120.),
        ("arduino_uno.png", 200., 400., 140.),
        ("pico2_pcb.png", 150., 150., 100.),
        ("pico2_pcb.png", 400., 300., 120.),
        ("bearing.png", 300., 300., 340.),
    ] {
        let photo = photo::load_source(name).unwrap().luma;
        let roi = Rect2f {
            x,
            y,
            width: size,
            height: size,
        };
        let model = ShapeModelBuilder::new()
            .build(&photo, roi, &ShapeModelConfig::default())
            .unwrap();
        let found = ShapeMatcher::new().find(&photo, &model, &ShapeSearchConfig::default());
        let m = &found.unwrap()[0];
        let off = (m.position - model.origin()).norm();
        assert!(
            m.score >= 0.98 && off < 0.1,
            "{name} ({x}, {y}): score {}, {off} px off",
            m.score
        );
    }
}

// Diagnostic sweep shares the development photo. Keep it out of slow debug CI.
#[test]
#[ignore = "run in release mode to diagnose threshold and refinement sensitivity"]
fn search_sweep() {
    let board = photo::load_source("pico2_pcb.png").unwrap().luma;
    let (_, model) = pcb::pad_model(&board).unwrap();
    let mut matcher = thread_counts::ShapeMatcher::new();
    let truth = pcb::pads();
    let mut cfg = pcb::pad_search();
    for threshold in [0.65, 0.70] {
        cfg.min_score = Some(threshold);
        for refinement in [
            Refinement::None,
            Refinement::SingleFit,
            Refinement::LeastSquares,
        ] {
            cfg.refinement = refinement;
            let mut found = matcher.find(&board, &model, &cfg).expect("a valid config");
            let scores = [20, 22, 37, 41].map(|i| {
                found
                    .iter()
                    .find(|m| (m.position - truth[i].0).norm() < 5.)
                    .map(|m| (m.score, m.scale()))
            });
            eprintln!(
                "{threshold} {refinement:?} cap={} {:?} {scores:?}",
                matcher.truncated(),
                pcb::evaluate(&found, &truth)
            );
            if threshold < 0.70 {
                // NMS consumes descending scores. A lower-scoring pose cannot
                // suppress an accepted one. This changes proposal generation
                // at every level while fixing final acceptance at 0.70.
                found.retain(|m| m.score >= 0.70);
                let mut split = cfg.clone();
                split.min_score = Some(0.70);
                split.tuning.proposal_min_score = Some(threshold);
                let actual = matcher
                    .find(&board, &model, &split)
                    .expect("a valid config");
                assert_eq!(actual, found);
                let r = pcb::evaluate(&actual, &truth);
                eprintln!("proposal {threshold}, final 0.70 {refinement:?}: {r:?}");
                assert_eq!(r.extra, 0);
                assert!(r.hits >= 39 && r.worst_deg < 8., "{r:?}");
            }
        }
    }
    cfg.tuning.greediness = 0.;
    cfg.tuning.max_candidates = 4096;
    let found = matcher.find(&board, &model, &cfg).expect("a valid config");
    eprintln!(
        "expanded search cap={} {:?}",
        matcher.truncated(),
        pcb::evaluate(&found, &truth)
    );

    // Hide three adjacent bottom pads. Any detection in the hidden area
    // must count as an extra, even though the original photo had pads there.
    let occluded = Image::from_fn(960, 720, |x, y| {
        if (200..297).contains(&x) && (445..510).contains(&y) {
            45
        } else {
            board.as_view().row(y)[x]
        }
    });
    let mut visible = truth.clone();
    visible.drain(21..24);
    let r = pcb::evaluate(
        &matcher
            .find(&occluded, &model, &pcb::pad_search())
            .expect("a valid config"),
        &visible,
    );
    eprintln!("occluded: {r:?}");
    assert!(r.hits == 39 && r.extra == 0 && r.worst_deg < 8., "{r:?}");

    let rotated = Image::from_fn(720, 960, |x, y| {
        board.as_view().row(x)[959 - y].saturating_sub(15)
    });
    let rotated_truth: Vec<_> = truth
        .iter()
        .map(|(p, a)| (Point2f::new(p.y, 959. - p.x), a - 90.))
        .collect();
    let r = pcb::evaluate(
        &matcher
            .find(&rotated, &model, &pcb::pad_search())
            .expect("a valid config"),
        &rotated_truth,
    );
    eprintln!("rotated with brightness change: {r:?}");
    assert!(r.hits >= 40 && r.extra == 0 && r.worst_deg < 8.);
}

#[path = "../examples/contour_inspection/support.rs"]
mod support;

fn probes(name: &str, image: &Image<u8>) -> support::Scene {
    let scenes: Vec<support::Scene> =
        serde_json::from_str(include_str!("../../../tools/inspection/contours.json")).unwrap();
    let scene = scenes
        .into_iter()
        .find(|scene| scene.image == name)
        .unwrap();
    assert_eq!(scene.size, [image.width() as u32, image.height() as u32]);
    scene
}

#[test]
fn mounting_hole_boundaries() {
    let img = photo::load_source("arduino_uno.png").unwrap().luma;
    let scene = probes("arduino_uno.png", &img);
    let edgels = Edge2DDetector::new()
        .detect(&img, &Edge2DConfig::default())
        .unwrap();
    let graph = pcb::trace_graph(&img, &edgels);
    let chains = graph.chains(&ChainConfig::default()).unwrap();
    let segments = pcb::trace_segments(&graph);
    let index = support::Stages::new(img.height(), &edgels, &graph, &chains, &segments);
    assert_eq!(scene.probes.len(), 4);
    for probe in &scene.probes {
        let (points, closed) = probe.points(scene.size).unwrap();
        assert!(closed && !probe.empty && points.len() == 72);
        let [raw, chain, joined, fit] = index.score(&points, closed, false);
        assert!(raw.covered >= 70 && chain.covered >= 70, "{}", probe.name);
        assert!(
            fit.covered >= 63 && fit.longest_error <= 7,
            "{}",
            probe.name
        );
        // Preserve the long isolated chain. The other rims meet shadows and copper.
        let min = if probe.name == "southeast" { 68 } else { 36 };
        assert!(chain.best_chain.len() >= min, "{}", probe.name);
        // One chain follows each rim: 72, 66, 72 and 48 of 72. The southwest one stops
        // where the two walls of the bore meet.
        let min = if probe.name == "southwest" { 48 } else { 64 };
        assert!(joined.best_chain.len() >= min, "{}", probe.name);
    }
}

#[test]
fn trace_boundaries() {
    let img = photo::load_source("pcb_traces.png").unwrap().luma;
    assert_eq!((img.width(), img.height()), (960, 699));
    let edgels = Edge2DDetector::new()
        .detect(&img, &Edge2DConfig::default())
        .unwrap();
    let graph = pcb::trace_graph(&img, &edgels);
    check_trace_topology(&graph);
    let (n, segments, bytes) = alloc::count(|| pcb::trace_segments(&graph));
    eprintln!("segment {n} allocations, {bytes} bytes");
    let scene = probes("pcb_traces.png", &img);
    let chains = graph.chains(&ChainConfig::default()).unwrap();
    let index = support::Stages::new(img.height(), &edgels, &graph, &chains, &segments);
    let short = segments
        .iter()
        .filter(|p| {
            let ContourPrimitive::Line(line) = p else {
                return false;
            };
            let (start, end) = line.range;
            end >= start && end - start < 7
        })
        .count();
    let over = segments
        .iter()
        .filter(|p| matches!(p,ContourPrimitive::Line(l) if l.max_dev>0.7501))
        .count();
    eprintln!("non-wrapping lines below 8 points {short}, over tolerance {over}");
    assert_eq!(over, 0);
    assert_eq!(short, 0, "lines with insufficient support");
    assert_eq!(scene.probes.len(), 7);
    for probe in &scene.probes {
        let (points, closed) = probe.points(scene.size).unwrap();
        let stages = index.score(&points, closed, probe.empty);
        let counts = stages.each_ref().map(|stage| stage.covered);
        eprintln!("{}: {counts:?}", probe.name);
        if probe.empty {
            assert_eq!(counts, [0; 4], "bridged clean gap");
        } else {
            if probe.name == "solder" {
                assert!(stages[3].longest_error <= 12);
            } else {
                assert!(
                    stages[1].best_chain.len() * 100 >= points.len() * 90,
                    "{}",
                    probe.name
                );
            }
            let min_pct = match probe.name.as_str() {
                "bend" => 80,
                "solder" => 55,
                _ => 90,
            };
            assert!(
                counts
                    .into_iter()
                    .all(|n| n * 100 >= points.len() * min_pct)
            );
        }
    }
}
// Probe uninterrupted graph chains. No detector-specific edge or node IDs.
fn chain_at(graph: &ContourGraph, x: f32, y: f32) -> &vision_metrology::contour::GraphEdge {
    let point = Point2f::new(x, y);
    let mut chains = graph
        .edges
        .iter()
        .filter(|e| e.points.iter().any(|p| (*p - point).norm() <= 2.5));
    let chain = chains
        .next()
        .unwrap_or_else(|| panic!("no chain at {point:?}"));
    assert!(chains.next().is_none(), "ambiguous chain at {point:?}");
    chain
}

fn check_trace_topology(graph: &ContourGraph) {
    // The upper boundary continues around the bend. Its lower neighbour
    // remains separate. Neither boundary branches along this straight run.
    let upper = chain_at(graph, 355., 172.);
    let lower = chain_at(graph, 355., 180.);
    assert_eq!(upper.id, chain_at(graph, 505., 213.).id);
    assert_eq!(lower.id, chain_at(graph, 445., 180.).id);
    assert_ne!(upper.id, lower.id);
    assert!(
        !graph
            .iter_junctions()
            .any(|n| (355.0..445.0).contains(&n.p.x) && (169.0..183.0).contains(&n.p.y))
    );
    // A bore must be an isolated loop through all four quadrants.
    for (x, y) in [(92., 282.), (654., 360.)] {
        let ring = chain_at(graph, x, y - 10.);
        assert!(ring.is_loop && ring.a == ring.b);
        assert!(
            graph.nodes[ring.a]
                .incident_edges
                .iter()
                .all(|&id| id == ring.id)
        );
        for (dx, dy) in [(10., 0.), (0., 10.), (-10., 0.)] {
            assert_eq!(ring.id, chain_at(graph, x + dx, y + dy).id);
        }
    }
}

#[test]
#[ignore = "allocation profile on the release PCB fixture"]
fn matcher_storage_across_depth_changes() {
    let board = photo::load_source("pico2_pcb.png").unwrap().luma;
    let (roi, deep) = pcb::pad_model(&board).unwrap();
    let mut teach = ShapeModelConfig::default();
    teach.tuning.max_levels = std::num::NonZeroUsize::new(1);
    let shallow = ShapeModelBuilder::new().build(&board, roi, &teach).unwrap();
    assert!(shallow.num_levels() < deep.num_levels());
    let mut matcher = ShapeMatcher::new();
    let mut cfg = pcb::pad_search();
    for model in [&deep, &shallow, &deep] {
        let expected = ShapeMatcher::new()
            .find(&board, model, &cfg)
            .expect("a valid config");
        let (first, actual, bytes) =
            alloc::count(|| matcher.find(&board, model, &cfg).expect("a valid config"));
        assert_eq!(expected, actual);
        let (warm, again, warm_bytes) =
            alloc::count(|| matcher.find(&board, model, &cfg).expect("a valid config"));
        assert_eq!(actual, again);
        assert_eq!(
            (warm, warm_bytes),
            (1, std::mem::size_of_val(again.as_slice()))
        );
        eprintln!(
            "depth {} change {first}/{bytes} warm {warm}/{warm_bytes} output {} capacity {}",
            model.num_levels(),
            actual.len(),
            again.capacity()
        );
    }
    // A coarse stopping level skips the lower tiled field. Its base-space
    // suppression mask must still have the full dimensions on a fresh matcher.
    cfg.tuning.last_level = 1;
    let coarse = ShapeMatcher::new()
        .find(&board, &deep, &cfg)
        .expect("a valid config");
    assert!(!coarse.is_empty());
    assert_eq!(
        matcher.find(&board, &deep, &cfg).expect("a valid config"),
        coarse
    );
    cfg.tuning.last_level = 0;
    for cap in [1, 3] {
        cfg.max_matches = std::num::NonZeroUsize::new(cap);
        let (n, matches, bytes) =
            alloc::count(|| matcher.find(&board, &deep, &cfg).expect("a valid config"));
        assert_eq!(matches.len(), cap);
        assert_eq!((n, bytes), (1, std::mem::size_of_val(matches.as_slice())));
        eprintln!(
            "cap {cap} requests {n}/{bytes} capacity {}",
            matches.capacity()
        );
    }
}

#[cfg(feature = "laser")]
#[test]
fn gathered_column_storage() {
    use vision_metrology::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};
    let img = Image::from_fn(
        512,
        1280,
        |_, y| if (600..606).contains(&y) { 255u8 } else { 0 },
    );
    let transpose = Image::from_fn(1280, 512, |x, y| img.as_view().row(x)[y]);
    let mut ext = LaserExtractor::new();
    let mut cfg = LaserExtractConfig {
        axis: ScanAxis::Cols {
            access: ColAccess::Gather,
        },
        ..Default::default()
    };
    let first = ext.extract_line(&img, 0..512, &cfg, None).unwrap();
    let (n, gather, bytes) = alloc::count(|| ext.extract_line(&img, 0..512, &cfg, None).unwrap());
    assert_eq!(gather, first);
    cfg.axis = ScanAxis::Cols {
        access: ColAccess::Transposed,
    };
    ext.extract_line(&img, 0..512, &cfg, Some(&transpose.as_view()))
        .unwrap();
    let (other, transposed, total) = alloc::count(|| {
        ext.extract_line(&img, 0..512, &cfg, Some(&transpose.as_view()))
            .unwrap()
    });
    eprintln!("laser gather {n}/{bytes}, transposed {other}/{total}");
    assert_eq!(gather.points().len(), 512);
    assert_eq!(gather.points(), transposed.points());
    assert_eq!((n, bytes), (other, total));
    // Selecting another pixel type must not discard the u8 scratch.
    cfg.axis = ScanAxis::Cols {
        access: ColAccess::Gather,
    };
    let word = Image::from_fn(512, 1280, |x, y| u16::from(img.as_view().row(y)[x]));
    let float = Image::from_fn(512, 1280, |x, y| f32::from(img.as_view().row(y)[x]));
    assert_eq!(ext.extract_line(&word, 0..512, &cfg, None).unwrap(), first);
    assert_eq!(ext.extract_line(&float, 0..512, &cfg, None).unwrap(), first);
    let (again, line, size) = alloc::count(|| ext.extract_line(&img, 0..512, &cfg, None).unwrap());
    assert_eq!(line, first);
    assert_eq!((again, size), (other, total));
}

/// Long straight edges a person can trace on the Arduino photo must be covered by
/// segments within 1.5 px that run along them. The probes were read by eye from an
/// enlarged copy of the photo, without looking at the detections. Each floor sits a few
/// points under the measured coverage. The power bar loses a third of its length where
/// diagonal traces run into it: at full resolution the refinement cuts the edge into
/// pieces shorter than 10 px there.
#[test]
fn line_segments_follow_the_board() {
    let photo = photo::load_source("arduino_uno.png").unwrap();
    let cfg = LsdConfig {
        downscale_levels: 0,
        min_length: 10.0,
        ..LsdConfig::default()
    };
    let mut det = LsdDetector::new();
    let first = det.detect(&photo.luma, &cfg).expect("a valid config");
    let (requests, segs, _) =
        alloc::count(|| det.detect(&photo.luma, &cfg).expect("a valid config"));
    assert_eq!(segs, first);
    // Only the output vector grows; the scratch is reused.
    assert!(requests <= 1 + segs.len().ilog2() as usize, "{requests}");

    let probes = [
        ("board, top", (305.0, 70.8), (600.0, 71.3), 80),
        ("board, bottom", (120.0, 648.0), (400.0, 648.0), 85),
        ("board, left", (115.2, 305.0), (115.4, 440.0), 92),
        ("digital bar, top", (420.0, 176.6), (752.0, 178.5), 76),
        ("digital bar, bottom", (420.0, 180.5), (752.0, 181.9), 70),
        ("power bar, top", (412.0, 521.4), (625.0, 520.8), 58),
        ("power bar, bottom", (412.0, 525.4), (625.0, 525.4), 58),
    ];
    let mut lost = Vec::new();
    for (name, a, b, floor) in probes {
        let (a, b) = (Point2f::new(a.0, a.1), Point2f::new(b.0, b.1));
        let dir = (b - a).normalize();
        let covered = (0..=100)
            .filter(|&i| {
                let p = a + (b - a) * (i as f32 / 100.0);
                segs.iter().any(|s| {
                    let axis = (s.p2 - s.p1) / s.length;
                    let t = (p - s.p1).dot(&axis);
                    axis.dot(&dir).abs() > 0.99
                        && (0.0..=s.length).contains(&t)
                        && (p - s.p1).dot(&s.normal).abs() < 1.5
                })
            })
            .count();
        eprintln!("{name}: {covered}/101 covered");
        if covered < floor {
            lost.push(name);
        }
    }
    assert!(lost.is_empty(), "below their floors: {lost:?}");
}
