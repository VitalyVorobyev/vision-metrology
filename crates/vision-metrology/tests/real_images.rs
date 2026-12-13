//! Offline, deliberately small development fixtures. See docs/dev/review.md.
#[path = "support/alloc.rs"]
mod alloc;
#[path = "../examples/gen_showcase/pcb.rs"]
mod pcb;
#[path = "../examples/gen_showcase/photo.rs"]
mod photo;
use vision_metrology::prelude::*;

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
    let (requests, empty, _) = alloc::count(|| matcher.find(&board.luma, &model, &disjoint));
    assert!(empty.is_empty() && !matcher.truncated());
    assert_eq!(
        requests, 0,
        "disjoint search should skip pyramid construction"
    );
    let (n, matches, bytes) = alloc::count(|| matcher.find(&board.luma, &model, &cfg));
    eprintln!("cold search {n} allocations, {bytes} bytes");
    let (n, warm, bytes) = alloc::count(|| matcher.find(&board.luma, &model, &cfg));
    eprintln!("warm search {n} allocations, {bytes} bytes");
    assert_eq!(matches, warm);
    assert_eq!(
        (n, bytes),
        (1, std::mem::size_of_val(warm.as_slice())),
        "warm search must allocate only its output"
    );
    let r = pcb::evaluate(&matches, &truth);
    eprintln!("gallery: {r:?}");
    assert!(
        r.missed.is_empty() && r.extra == 0 && r.worst_deg < 8.,
        "{r:?}"
    );
    let mut stricter = cfg.clone();
    stricter.min_score = 0.70;
    let strict = matcher.find(&board.luma, &model, &stricter);
    eprintln!("truncated at 0.70: {}", matcher.truncated());
    let r = pcb::evaluate(&strict, &truth);
    eprintln!("0.70: {r:?}");
    assert!(r.hits >= 39 && r.extra == 0, "{r:?}");
    for name in ["pcb_traces.png", "bearing.png"] {
        let other = photo::load_source(name).unwrap();
        let false_positives = matcher.find(&other.luma, &model, &cfg);
        assert!(false_positives.is_empty(), "{name}: {false_positives:?}");
    }
}

// Diagnostic sweep shares the development photo. Keep it out of slow debug CI.
#[test]
#[ignore = "run in release mode to diagnose threshold and refinement sensitivity"]
fn search_sweep() {
    let board = photo::load_source("pico2_pcb.png").unwrap().luma;
    let (_, model) = pcb::pad_model(&board).unwrap();
    let mut matcher = ShapeMatcher::new();
    let truth = pcb::pads();
    let mut cfg = pcb::pad_search();
    for threshold in [0.65, 0.70] {
        cfg.min_score = threshold;
        for refinement in [
            Refinement::None,
            Refinement::Interpolate,
            Refinement::LeastSquares,
        ] {
            cfg.refinement = refinement;
            let mut found = matcher.find(&board, &model, &cfg);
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
                split.min_score = 0.70;
                split.tuning.proposal_min_score = Some(threshold);
                let actual = matcher.find(&board, &model, &split);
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
    let found = matcher.find(&board, &model, &cfg);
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
        &matcher.find(&occluded, &model, &pcb::pad_search()),
        &visible,
    );
    eprintln!("occluded: {r:?}");
    assert!(r.hits == 40 && r.extra == 0 && r.worst_deg < 8., "{r:?}");

    let rotated = Image::from_fn(720, 960, |x, y| {
        board.as_view().row(x)[959 - y].saturating_sub(15)
    });
    let rotated_truth: Vec<_> = truth
        .iter()
        .map(|(p, a)| (Point2f::new(p.y, 959. - p.x), a - 90.))
        .collect();
    let r = pcb::evaluate(
        &matcher.find(&rotated, &model, &pcb::pad_search()),
        &rotated_truth,
    );
    eprintln!("rotated with brightness change: {r:?}");
    assert!(r.hits >= 40 && r.extra == 0 && r.worst_deg < 8.);
}

// Sample each fitted primitive at <= 0.5 px intervals, including endpoints.
// Measuring distance to an infinite supporting line or circle hides gaps.
fn samples(p: &ContourPrimitive) -> Vec<Point2f> {
    let length = match p {
        ContourPrimitive::Line(l) => (l.end - l.start).norm(),
        ContourPrimitive::Arc(a) => a.circle.radius * a.sweep_angle.abs(),
        _ => panic!("unhandled primitive"),
    };
    assert!(length.is_finite() && length < 10000.);
    let n = (2. * length).ceil().max(1.) as usize;
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            match p {
                ContourPrimitive::Line(l) => l.start + (l.end - l.start) * t,
                ContourPrimitive::Arc(a) => a.circle.point_at(a.start_angle + t * a.sweep_angle),
                _ => unreachable!(),
            }
        })
        .collect()
}

// Only inspect labelled windows. A neighbouring trace is ~15 px away.
// The index bounds work per query without a full-frame distance transform.
fn coverage(points: impl Iterator<Item = Point2f>, targets: &[Point2f]) -> usize {
    let mut rows = vec![Vec::new(); 699];
    for p in points {
        assert!(p.x.is_finite() && p.y.is_finite());
        rows[(p.y as usize).min(698)].push(p);
    }
    targets
        .iter()
        .filter(|&&q| {
            let y = q.y as usize;
            rows[y - 3..=y + 3]
                .iter()
                .flatten()
                .any(|p| (p.x - q.x).abs() <= 2.5 && (*p - q).norm() <= 2.5)
        })
        .count()
}

#[test]
fn trace_boundaries() {
    let img = photo::load_source("pcb_traces.png").unwrap().luma;
    assert_eq!((img.width(), img.height()), (960, 699));
    let edgels = Edge2DDetector::new().detect(&img, &Edge2DConfig::default());
    let graph = pcb::trace_graph(&img, &edgels);
    check_trace_topology(&graph);
    let (n, segments, bytes) = alloc::count(|| pcb::trace_segments(&graph));
    eprintln!("segment {n} allocations, {bytes} bytes");
    let fitted: Vec<_> = segments.iter().flat_map(samples).collect();
    // Two sides of a horizontal trace and two isolated via bores, marked
    // from the photograph. These are geometric probes, not precision truth.
    let straight: Vec<_> = (355..445)
        .flat_map(|x| [172., 180.].map(|y| Point2f::new(x as f32, y)))
        .collect();
    let bores: Vec<_> = [(92., 282.), (654., 360.)]
        .into_iter()
        .flat_map(|(x, y)| {
            (0..36).map(move |i| {
                let (s, c) = (i as f32 * 10.).to_radians().sin_cos();
                Point2f::new(x + 10. * c, y + 10. * s)
            })
        })
        .collect();
    let bend: Vec<_> = (0..60)
        .map(|d| Point2f::new(464. + d as f32, 172. + d as f32))
        .collect();
    let solder: Vec<_> = (0..72)
        .map(|i| {
            let (s, c) = (i as f32 * 5.).to_radians().sin_cos();
            Point2f::new(295. + 26. * c, 347. + 26. * s)
        })
        .collect();
    // The space between the two runs should remain empty.
    let gap: Vec<_> = (355..445).map(|x| Point2f::new(x as f32, 183.5)).collect();
    assert_eq!(
        coverage(fitted.iter().copied(), &gap),
        0,
        "bridged clean gap"
    );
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
    for (name, targets, min_pct) in [
        ("straight", straight, 90),
        ("bores", bores, 90),
        ("bend", bend, 80),
        ("solder", solder, 55),
    ] {
        let counts = [
            coverage(edgels.iter().map(|e| e.p), &targets),
            coverage(
                graph.edges.iter().flat_map(|e| e.points.iter().copied()),
                &targets,
            ),
            coverage(fitted.iter().copied(), &targets),
        ];
        eprintln!(
            "{name}: edgels, graph, fits = {counts:?} / {}",
            targets.len()
        );
        assert!(
            counts
                .into_iter()
                .all(|n| n * 100 >= targets.len() * min_pct),
            "{name}: {counts:?}"
        );
    }
}

#[test]
fn short_v_must_not_be_a_single_line() {
    let cfg = ContourSegmentConfig {
        min_segment_points: 8,
        max_line_dev: 0.1,
        ..Default::default()
    };
    let pts = [
        Point2f::new(0., 0.),
        Point2f::new(5., 5.),
        Point2f::new(10., 0.),
    ];
    let out = segment_polyline(&pts, false, &cfg);
    assert!(out.is_empty(), "{out:?}");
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
fn topology_distinguishes_cuts_and_bridges_at_equal_probe_coverage() {
    use vision_metrology::contour::Connectivity;
    let build = |cut: bool, bridge: bool| {
        let mut points = Vec::new();
        for y in 4..=20 {
            for x in 4..=40 {
                let ring = (x <= 20 && (y == 4 || y == 20)) || x == 4 || x == 20;
                let pair = x == 32 || x == 36;
                if (ring && !(cut && (x, y) == (12, 4)))
                    || pair
                    || (bridge && y == 12 && (33..36).contains(&x))
                {
                    points.push(Edgel {
                        p: Point2f::new(x as f32, y as f32),
                        idx: (x, y),
                        n: Vec2f::new(1., 0.),
                        strength: 1.,
                    });
                }
            }
        }
        let cfg = ContourBuildConfig {
            connectivity: Connectivity::C4,
            min_component_size: 2,
            ..Default::default()
        };
        build_graph_from_edgels(44, 24, &points, &cfg)
    };
    let intact = build(false, false);
    let probes: Vec<_> = intact
        .edges
        .iter()
        .flat_map(|e| e.points.iter().copied())
        .collect();
    for (cut, bridge) in [(false, false), (true, false), (false, true)] {
        let graph = build(cut, bridge);
        assert_eq!(
            coverage(
                graph.edges.iter().flat_map(|e| e.points.iter().copied()),
                &probes
            ),
            probes.len()
        );
        assert_eq!(chain_at(&graph, 4., 12.).is_loop, !cut);
        assert_eq!(graph.num_junctions(), if bridge { 2 } else { 0 });
        assert_eq!(graph.num_ends(), if cut { 6 } else { 4 });
    }
}

#[test]
fn nearby_targets_compete_for_unique_detections() {
    let point = |x| Point2f::new(x, 30.);
    let detection = |x| ShapeMatch {
        position: point(x),
        pose: Similarity2f::identity(),
        score: 1.,
        support: 20,
        level: 0,
    };
    let labels = [(point(10.), 0.), (point(16.), 0.)];
    // x=12 reaches both labels. The nearer label can instead take x=6.
    let shared = pcb::evaluate(&[detection(12.)], &labels);
    assert_eq!((shared.hits, shared.extra), (1, 0));
    assert_eq!(shared.missed, [point(16.)]);
    for xs in [[12., 6.], [6., 12.]] {
        let r = pcb::evaluate(&xs.map(detection), &labels);
        assert_eq!((r.hits, r.extra, r.worst_px), (2, 0, 4.));
        assert!(r.missed.is_empty());
    }
    let duplicate = pcb::evaluate(&[detection(10.), detection(10.)], &labels);
    assert_eq!((duplicate.hits, duplicate.extra), (1, 1));
    assert_eq!(duplicate.missed, [point(16.)]);
}

#[test]
#[ignore = "allocation profile on the release PCB fixture"]
fn matcher_storage_across_depth_changes() {
    let board = photo::load_source("pico2_pcb.png").unwrap().luma;
    let (roi, deep) = pcb::pad_model(&board).unwrap();
    let mut teach = ShapeModelConfig::default();
    teach.tuning.num_levels = std::num::NonZeroUsize::new(1);
    let shallow = ShapeModelBuilder::new().build(&board, roi, &teach).unwrap();
    assert!(shallow.num_levels() < deep.num_levels());
    let mut matcher = ShapeMatcher::new();
    let mut cfg = pcb::pad_search();
    for model in [&deep, &shallow, &deep] {
        let expected = ShapeMatcher::new().find(&board, model, &cfg);
        let (first, actual, bytes) = alloc::count(|| matcher.find(&board, model, &cfg));
        assert_eq!(expected, actual);
        let (warm, again, warm_bytes) = alloc::count(|| matcher.find(&board, model, &cfg));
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
    let coarse = ShapeMatcher::new().find(&board, &deep, &cfg);
    assert!(!coarse.is_empty());
    assert_eq!(matcher.find(&board, &deep, &cfg), coarse);
    cfg.tuning.last_level = 0;
    for cap in [1, 3] {
        cfg.max_matches = std::num::NonZeroUsize::new(cap);
        let (n, matches, bytes) = alloc::count(|| matcher.find(&board, &deep, &cfg));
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
    assert_eq!(gather.points.len(), 512);
    assert_eq!(gather.points, transposed.points);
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
