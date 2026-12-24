//! `ContourGraph::chains`: joins along a boundary, and joins that leave it.
//!
//! - **Rendered scenes** (`contour/scenes.rs`) with known boundaries: gaps, T, X and Y
//!   junctions, parallel edges, texture that touches a rim. Right and wrong joins are counted.
//! - **Edgels laid by hand** for single rules: the bright side, the angle, the distance.
//! - **Structure**: every edge once, points in order, closed loops, the curve of a chain.

#[path = "contour/scenes.rs"]
mod scenes;

use scenes::{KINDS, Rng, Score, make, score};
use vision_metrology::contour::{
    ChainConfig, ContourBuildConfig, ContourChain, ContourGraph, build_graph_from_edgels,
};
use vision_metrology::{Edge2DConfig, Edge2DDetector, Edgel, Error, Image, Point2f, Vec2f};

type Joined = Vec<(Vec<(usize, bool)>, bool)>;

fn joined(chains: &[ContourChain]) -> Joined {
    chains
        .iter()
        .map(|c| {
            (
                c.edges.iter().map(|e| (e.id, e.reversed)).collect(),
                c.closed,
            )
        })
        .collect()
}

fn run(cfg: &ChainConfig, kind: usize, noise: f32, seeds: std::ops::Range<u64>) -> Score {
    let mut total = Score::default();
    for gap in [1.0, 2.0, 4.0, 7.0, 10.0] {
        for seed in seeds.clone() {
            let mut rng = Rng::new(1 + seed * 131 + kind as u64 * 7919 + (gap * 17.0) as u64);
            let s = make(kind, gap, noise, &mut rng);
            total.add(score(&s, &joined(&s.graph.chains(cfg).unwrap())));
        }
    }
    total
}

fn show(name: &str, s: Score) {
    let pct = |a: usize| 100.0 * a as f32 / s.graph.max(1) as f32;
    println!(
        "{name:20} right {:5} wrong {:4} unknown {:4} edge {:5.1}% chain {:5.1}% closed {}/{}",
        s.right,
        s.wrong,
        s.unknown,
        pct(s.edge),
        pct(s.chain),
        s.closed,
        s.loops
    );
}

#[test]
#[ignore = "prints the evidence table"]
fn table() {
    for noise in [2.0, 8.0] {
        for max_gap in [0.0, 3.0, 6.0, 12.0] {
            println!("noise {noise}, max_gap {max_gap}");
            let cfg = ChainConfig {
                max_gap,
                ..Default::default()
            };
            let mut all = Score::default();
            for (kind, name) in KINDS.iter().enumerate() {
                let s = run(&cfg, kind, noise, 1000..1100);
                show(name, s);
                all.add(s);
            }
            show("all", all);
        }
    }
}

/// The joins lie on the boundaries, and the best chain covers more of each than the best edge.
/// The settings were chosen on seeds 0 to 19, and these are of them. Over seeds 1000 to 1099, which
/// were not, for each kind and gap: 74% to 90%, with 67 wrong joins in 5203, 65 of them
/// where the texture touches a rim.
#[test]
fn chains_follow_the_rendered_boundaries() {
    let cfg = ChainConfig::default();
    let mut all = Score::default();
    for (kind, name) in KINDS.iter().enumerate() {
        let s = run(&cfg, kind, 2.0, 0..10);
        show(name, s);
        if !name.contains("texture") {
            assert!(s.wrong <= 1, "{name}: {s:?}");
        }
        all.add(s);
    }
    show("all", all);
    let share = |a: usize| a as f32 / all.graph as f32;
    assert!(share(all.edge) < 0.77 && share(all.chain) > 0.87, "{all:?}");
    assert!(all.wrong * 50 < all.right, "{all:?}");
}

/// Edgels half a pixel apart along `at(s)`, bright on the side of the turned tangent.
fn lay(edgels: &mut Vec<Edgel>, length: f32, at: impl Fn(f32) -> Point2f) {
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..(2.0 * length) as usize {
        let s = 0.5 * i as f32;
        let p = at(s);
        let t = (at(s + 0.01) - at(s - 0.01)).normalize();
        let idx = (p.x.round() as usize, p.y.round() as usize);
        if seen.insert(idx) {
            edgels.push(Edgel::new(p, Vec2f::new(-t.y, t.x), 1.0, idx));
        }
    }
}

fn line(edgels: &mut Vec<Edgel>, a: (f32, f32), b: (f32, f32)) {
    let length = (b.0 - a.0).hypot(b.1 - a.1);
    lay(edgels, length, |s| {
        let t = s / length;
        Point2f::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
    });
}

fn graph(edgels: &[Edgel], size: usize) -> ContourGraph {
    build_graph_from_edgels(size, size, edgels, &ContourBuildConfig::default())
}

fn chains(edgels: &[Edgel]) -> Vec<ContourChain> {
    graph(edgels, 128).chains(&ChainConfig::default()).unwrap()
}

#[test]
fn a_gap_is_bridged_up_to_the_limit() {
    for (missing, joined) in [(1.0, true), (3.0, true), (8.0, false)] {
        let mut e = Vec::new();
        line(&mut e, (10.0, 20.2), (40.0, 26.2));
        line(&mut e, (41.0 + missing, 26.4 + 0.2 * missing), (80.0, 34.2));
        let found = chains(&e);
        assert_eq!(found.len(), if joined { 1 } else { 2 }, "{missing}");
        if joined {
            assert_eq!(found[0].edges[0].gap, 0.0);
            assert!((found[0].edges[1].gap - missing - 1.0).abs() < 1.2);
            // The points of both, in order, and nothing in the gap.
            assert_eq!(found[0].points.len(), e.len());
            assert!(found[0].points.windows(2).all(|w| w[1].x > w[0].x));
            let next = found[0].points[found[0].edges[1].start];
            assert!((next.x - 41.0 - missing).abs() < 1.0);
        }
    }
}

#[test]
fn the_other_side_a_corner_and_a_neighbour_are_not_a_continuation() {
    // The same two lines, the second bright on the other side.
    let mut e = Vec::new();
    line(&mut e, (10.0, 20.0), (40.0, 20.0));
    line(&mut e, (80.0, 20.0), (43.0, 20.0));
    assert_eq!(chains(&e).len(), 2);
    // Two sides of a square, its corner missing.
    let mut e = Vec::new();
    line(&mut e, (10.0, 20.0), (40.0, 20.0));
    line(&mut e, (42.0, 22.0), (42.0, 60.0));
    assert_eq!(chains(&e).len(), 2);
    // A line that goes on 4 px beside itself.
    let mut e = Vec::new();
    line(&mut e, (10.0, 20.0), (40.0, 20.0));
    line(&mut e, (43.0, 24.0), (80.0, 24.0));
    assert_eq!(chains(&e).len(), 2);
}

#[test]
fn a_cut_circle_closes() {
    let r = 20.0f32;
    for cut in [2.0, 4.0] {
        let mut e = Vec::new();
        for half in 0..2 {
            let from = (half as f32 + 0.1) * std::f32::consts::PI;
            lay(&mut e, std::f32::consts::PI * r - cut, |s| {
                let (y, x) = (from + s / r).sin_cos();
                Point2f::new(60.3 + r * x, 59.8 + r * y)
            });
        }
        let found = chains(&e);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].closed);
        assert_eq!(found[0].edges.len(), 2);
        assert!(found[0].edges.iter().all(|e| e.gap > 1.0), "{found:?}");
        assert_ne!(found[0].points.first(), found[0].points.last());
        #[cfg(feature = "curve")]
        {
            let c = found[0].to_curve().unwrap();
            assert!(c.is_closed());
            assert!((c.length() / (2.0 * std::f32::consts::PI * r) - 1.0).abs() < 0.005);
        }
    }
}

/// The chains of `edgels` as sets of points, each a sorted list, and which are closed.
fn sets(g: &ContourGraph, back: impl Fn(Point2f) -> Point2f) -> Vec<(Vec<(i32, i32)>, bool)> {
    let mut all: Vec<_> = g
        .chains(&ChainConfig::default())
        .unwrap()
        .iter()
        .map(|c| {
            let round = |p: Point2f| ((8.0 * p.x).round() as i32, (8.0 * p.y).round() as i32);
            let mut p: Vec<_> = c.points.iter().map(|&p| round(back(p))).collect();
            p.sort_unstable();
            (p, c.closed)
        })
        .collect();
    all.sort();
    all
}

/// Moved to the far corner of a large image, and with x and y exchanged, the chains are the same.
#[test]
fn chains_move_with_the_edgels() {
    let mut e = Vec::new();
    line(&mut e, (10.0, 20.0), (90.0, 28.0));
    line(&mut e, (50.0, 5.0), (56.0, 60.0));
    line(&mut e, (56.45, 64.0), (60.4, 100.0));
    let edges = |g: &ContourGraph| joined(&g.chains(&ChainConfig::default()).unwrap());
    let plain = edges(&graph(&e, 128));
    assert!(plain.iter().any(|c| c.0.len() > 2), "{plain:?}");
    let far = 3900;
    let moved: Vec<Edgel> = e
        .iter()
        .map(|e| {
            let d = Vec2f::new(far as f32, far as f32);
            Edgel::new(e.p + d, e.n, e.strength, (e.idx.0 + far, e.idx.1 + far))
        })
        .collect();
    assert_eq!(edges(&graph(&moved, 4096)), plain);
    let turned: Vec<Edgel> = e
        .iter()
        .map(|e| {
            Edgel::new(
                Point2f::new(e.p.y, e.p.x),
                Vec2f::new(e.n.y, e.n.x),
                e.strength,
                (e.idx.1, e.idx.0),
            )
        })
        .collect();
    let config = ContourBuildConfig {
        thin: false,
        ..Default::default()
    };
    let swap = |p: Point2f| Point2f::new(p.y, p.x);
    assert_eq!(
        sets(&build_graph_from_edgels(128, 128, &turned, &config), swap),
        sets(&build_graph_from_edgels(128, 128, &e, &config), |p| p)
    );
}

#[test]
fn every_edge_is_in_one_chain_and_the_points_are_its_edges() {
    for kind in 0..KINDS.len() {
        let s = make(kind, 4.0, 8.0, &mut Rng::new(kind as u64 + 5));
        let g = &s.graph;
        let found = g.chains(&ChainConfig::default()).unwrap();
        assert_eq!(found, g.chains(&ChainConfig::default()).unwrap());
        let mut ids: Vec<usize> = found
            .iter()
            .flat_map(|c| c.edges.iter().map(|e| e.id))
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..g.edges.len()).collect::<Vec<_>>());
        for c in &found {
            for e in &c.edges {
                let mut points = g.edges[e.id].points.clone();
                if e.reversed {
                    points.reverse();
                }
                let n = c.points.len();
                for (i, p) in points.iter().enumerate() {
                    assert_eq!(c.points[(e.start + i) % n], *p);
                }
            }
        }
        let firsts: Vec<usize> = found
            .iter()
            .map(|c| c.edges.iter().map(|e| e.id).min().unwrap())
            .collect();
        assert!(firsts.is_sorted(), "{firsts:?}");
    }
}

#[test]
fn bad_settings_and_bad_points() {
    let mut e = Vec::new();
    line(&mut e, (10.0, 20.0), (40.0, 20.0));
    line(&mut e, (43.0, 20.0), (80.0, 20.0));
    let g = graph(&e, 128);
    for bad in [f32::NAN, f32::INFINITY, -1.0] {
        for cfg in [
            ChainConfig {
                max_gap: bad,
                ..Default::default()
            },
            ChainConfig {
                min_radius: bad,
                ..Default::default()
            },
        ] {
            assert!(
                matches!(g.chains(&cfg), Err(Error::InvalidConfig(_))),
                "{cfg:?}"
            );
        }
    }
    assert_eq!(
        ContourGraph::default()
            .chains(&ChainConfig::default())
            .unwrap(),
        []
    );
    // A point that is not finite takes its edge out of the joins, and nothing else.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut dirty = e.clone();
        let last = dirty.iter().position(|e| e.idx.0 == 39).unwrap();
        dirty[last].p.x = bad;
        assert_eq!(chains(&dirty).len(), 2);
    }
    // One pixel wide, and one column of edgels.
    let column: Vec<Edgel> = (0..30)
        .filter(|y| !(14..16).contains(y))
        .map(|y| Edgel::new(Point2f::new(0.0, y as f32), Vec2f::x(), 1.0, (0, y)))
        .collect();
    let g = build_graph_from_edgels(1, 30, &column, &ContourBuildConfig::default());
    assert_eq!(g.chains(&ChainConfig::default()).unwrap().len(), 1);
}

/// The same image as `u8`, `u16` and `f32`, one of them with a stride, gives the same chains.
#[test]
fn every_pixel_type_and_stride() {
    let (w, h) = (80, 60);
    let level = |x: usize, y: usize| {
        let d = (x as f32 - 40.2).hypot(y as f32 - 29.7);
        40.0 + 120.0 * (d - 18.0 + 0.5).clamp(0.0, 1.0)
    };
    let pixels = |w: usize| (0..w * h).map(move |i| level((i % w).min(79), i / w));
    let of = |edgels: Vec<Edgel>| {
        build_graph_from_edgels(w, h, &edgels, &ContourBuildConfig::default())
            .chains(&ChainConfig::default())
            .unwrap()
    };
    let cfg = Edge2DConfig::default();
    let mut det = Edge2DDetector::new();
    let f = Image::from_vec(w, h, pixels(w).map(f32::round).collect()).unwrap();
    let a = of(det.detect(&f, &cfg).unwrap());
    let wide: Vec<u16> = pixels(w + 7).map(|v| v.round() as u16).collect();
    let view = vision_metrology::ImageView::from_slice(w, h, w + 7, &wide).unwrap();
    let b = of(det.detect(view, &cfg).unwrap());
    assert_eq!(a, b);
    assert_eq!(a.len(), 1);
    assert!(a[0].closed);
}
