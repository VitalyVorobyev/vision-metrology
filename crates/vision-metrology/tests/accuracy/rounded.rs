//! Polygons with rounded corners, drawn, detected and cut into lines and arcs: is every side a
//! line, every corner an arc, and nothing else there?

use std::f64::consts::{PI, SQRT_2};

use vision_metrology::contour::{
    ChainConfig, ContourBuildConfig, ContourPrimitive, ContourSegmentConfig, ContourSegments,
    UnexplainedReason, UnexplainedStretch, build_graph_from_edgels, segment_polyline,
};
use vision_metrology::{Edge2DConfig, Edge2DDetector, Image};

use super::strip::quantize;
use super::{Measured, erf, mean_std};

/// Corners that turn by 120°, 90°, 60° and 45°.
const SIDES: [usize; 4] = [3, 4, 6, 8];
const RADII_PX: [f64; 6] = [3.0, 5.0, 8.0, 12.0, 20.0, 40.0];
const STRAIGHT_PX: f64 = 40.0;
const TURNS: u64 = 10;
/// A corner must be an arc when its rounding takes at least this much off the sharp corner.
const LEAST_ROUNDING_PX: f64 = 0.75;

/// The distance from the sharp corner to its arc.
fn rounding_px(sides: usize, r: f64) -> f64 {
    r / (PI / sides as f64).cos() - r
}

/// A regular polygon, 100 grey levels brighter than its surroundings, with a blur of σ 1 px. Its
/// sides are straight for [`STRAIGHT_PX`], and its corners are arcs of radius `r`.
fn polygon(sides: usize, r: f64, turn: f64, noise_dn: f64, seed: u64) -> Image<u8> {
    let half = PI / sides as f64;
    let inner = 0.5 * STRAIGHT_PX;
    let apothem = inner / half.tan();
    let size = (2.0 * (inner / half.sin() + r) + 24.0).ceil() as usize;
    let centre = 0.5 * size as f64 + 0.137;
    let clean: Vec<f64> = (0..size * size)
        .map(|i| {
            let (x, y) = ((i % size) as f64 - centre, (i / size) as f64 - centre);
            let angle = y.atan2(x) - turn;
            let angle = angle - (angle / (2.0 * half)).round() * 2.0 * half;
            let d = x.hypot(y);
            // From the side of the polygon without its rounding, and past its end.
            let (out, past) = (d * angle.cos() - apothem, (d * angle.sin()).abs() - inner);
            let outside = if past > 0.0 {
                out.max(0.0).hypot(past)
            } else {
                out
            };
            60.0 + 50.0 * (1.0 - f64::from(erf(((outside - r) / SQRT_2) as f32)))
        })
        .collect();
    Image::from_vec(size, size, quantize(&clean, noise_dn, seed)).expect("valid image")
}

/// The outline in the image as lines and arcs, `None` when it is not closed.
fn outline(img: &Image<u8>, cfg: &ContourSegmentConfig) -> Option<ContourSegments> {
    let edgels = Edge2DDetector::new()
        .detect(img, &Edge2DConfig::default())
        .unwrap();
    let build = ContourBuildConfig::default();
    let graph = build_graph_from_edgels(img.width(), img.height(), &edgels, &build);
    let chains = graph.chains(&ChainConfig::default()).unwrap();
    let longest = chains.iter().max_by_key(|c| c.points.len()).unwrap();
    longest
        .closed
        .then(|| segment_polyline(&longest.points, true, cfg).unwrap())
}

/// An arc of radius 3 px has 5 to 7 points, below the default minimum.
fn short_arcs() -> ContourSegmentConfig {
    ContourSegmentConfig {
        min_segment_points: 5,
        ..Default::default()
    }
}

fn found(img: &Image<u8>) -> ContourSegments {
    outline(img, &short_arcs()).expect("a closed outline")
}

/// [`mistakes`] of [`TURNS`] polygons.
fn cell(cfg: &ContourSegmentConfig, sides: usize, r: f64, noise_dn: f64) -> Vec<f32> {
    (0..TURNS)
        .map(|k| {
            let turn = (k as f64 + 0.37) * 2.0 * PI / (sides as f64 * TURNS as f64);
            let img = polygon(sides, r, turn, noise_dn, 1000 + k);
            mistakes(&outline(&img, cfg).expect("a closed outline"), sides) as f32
        })
        .collect()
}

/// Lines and arcs too many or too few, and stretches without a piece.
fn mistakes(found: &ContourSegments, sides: usize) -> usize {
    let line = |p: &&ContourPrimitive| matches!(p, ContourPrimitive::Line(_));
    let lines = found.primitives.iter().filter(line).count();
    let arcs = found.primitives.len() - lines;
    lines.abs_diff(sides) + arcs.abs_diff(sides) + found.unexplained.len()
}

/// Every radius with every corner.
fn corners() -> impl Iterator<Item = (usize, f64)> {
    RADII_PX
        .into_iter()
        .flat_map(|r| SIDES.map(|sides| (sides, r)))
}

/// Mistakes per polygon in the worst cell with a corner that must be an arc.
fn worst(noises: &[f64]) -> Measured {
    let must = |&(sides, r): &(usize, f64)| rounding_px(sides, r) >= LEAST_ROUNDING_PX;
    let cells: Vec<_> = corners()
        .filter(must)
        .flat_map(|(sides, r)| noises.iter().map(move |&noise| (sides, r, noise)))
        .map(|(sides, r, noise)| mean_std(&cell(&short_arcs(), sides, r, noise)))
        .collect();
    Measured::worst_of(cells.into_iter())
}

pub(super) fn wrong_pieces() -> Measured {
    worst(&[0.0, 1.0, 2.0])
}

pub(super) fn wrong_pieces_noisy() -> Measured {
    worst(&[5.0])
}

/// A side that is missing, cut in two or left out is a mistake.
#[test]
fn a_wrong_piece_counts() {
    let img = polygon(4, 12.0, 0.3, 1.0, 7);
    let right = found(&img);
    assert_eq!(mistakes(&right, 4), 0, "{right:?}");
    let (mut fewer, mut more) = (right.clone(), right.clone());
    fewer.primitives.pop();
    more.primitives.push(right.primitives[0].clone());
    assert_eq!((mistakes(&fewer, 4), mistakes(&more, 4)), (1, 1));
    assert!(mistakes(&right, 5) > 0);
}

/// The median radius of the arcs in [`TURNS`] polygons without noise, by default.
fn median_radius(sides: usize, r: f64) -> f32 {
    let mut radii: Vec<f32> = (0..TURNS)
        .filter_map(|k| {
            let img = polygon(sides, r, k as f64 * 0.041, 0.0, k);
            outline(&img, &ContourSegmentConfig::default())
        })
        .flat_map(|found| found.primitives)
        .filter_map(|p| match p {
            ContourPrimitive::Arc(a) => Some(a.circle.radius),
            _ => None,
        })
        .collect();
    radii.sort_by(f32::total_cmp);
    radii.get(radii.len() / 2).copied().unwrap_or(f32::NAN)
}

/// Right polygons at noises of 0, 1, 2 and 5 grey levels, and the radius that is found:
/// `-- --ignored --nocapture`.
#[test]
#[ignore = "prints a table"]
fn table() {
    println!("  r  corner  rounding px  right of {TURNS} from 5 points on   by default  radius px");
    for (sides, r) in corners() {
        let right = |cfg: &ContourSegmentConfig| {
            [0.0, 1.0, 2.0, 5.0].map(|noise| {
                let wrong = cell(cfg, sides, r, noise);
                wrong.iter().filter(|&&w| w == 0.0).count()
            })
        };
        let (turn, rounding) = (360 / sides, rounding_px(sides, r));
        let (short, default) = (
            right(&short_arcs()),
            right(&ContourSegmentConfig::default()),
        );
        let radius = median_radius(sides, r);
        println!("{r:3} {turn:6}°  {rounding:11.2}  {short:?}  {default:?}  {radius:.1}");
    }
}

/// A square of `side` px without blur: the grey value of a pixel is how much of it is covered.
fn sharp_square(side: f64, turn: f64) -> Image<u8> {
    const N: usize = 8;
    let (sin, cos) = turn.sin_cos();
    Image::from_fn(90, 90, |x, y| {
        let at = |i: usize, k: usize| (i as f64) + (k as f64 + 0.5) / N as f64 - 0.5;
        let inside = (0..N * N).filter(|k| {
            let (dx, dy) = (at(x, k % N) - 44.7, at(y, k / N) - 45.2);
            (dx * cos + dy * sin).abs().max((dy * cos - dx * sin).abs()) < 0.5 * side
        });
        (40 + 160 * inside.count() / (N * N)) as u8
    })
}

/// The detector rounds a sharp corner over about 5 points, too few for an arc by default.
#[test]
fn a_sharp_corner_is_no_arc() {
    let count = |cfg: &ContourSegmentConfig| {
        let outlines = (0..60).filter_map(|k| {
            let square = sharp_square(30.0 + 0.41 * k as f64, k as f64 * 0.0262);
            outline(&square, cfg)
        });
        let sides = |s: &ContourSegments| {
            let line = |p: &ContourPrimitive| matches!(p, ContourPrimitive::Line(_));
            s.primitives.len() == 4 && s.primitives.iter().all(line) && s.unexplained.is_empty()
        };
        let all: Vec<_> = outlines.collect();
        (all.iter().filter(|s| sides(s)).count(), all.len())
    };
    let (right, all) = count(&ContourSegmentConfig::default());
    assert!(right == all && all >= 50, "{right} of {all}");
    // The check itself: with fewer points some corners are arcs.
    assert!(count(&short_arcs()).0 < all);
}

/// At 90° and 120° a rounding with too few points for a piece makes no arc of a wrong radius, one
/// that hooks into a side, and at 60° neither. At 45° a side and part of its corner can be one arc within the limits.
#[test]
fn a_short_rounding_makes_no_wrong_arc() {
    for (sides, r) in [(4, 3.0), (4, 4.0), (3, 3.0), (6, 8.0)] {
        for k in 0..40 {
            let img = polygon(sides, r, f64::from(k) * 0.041, 1.0, 300 + k as u64);
            let found = outline(&img, &ContourSegmentConfig::default()).expect("closed");
            let arcs = found.primitives.iter().filter_map(|p| match p {
                ContourPrimitive::Arc(a) => Some(f64::from(a.circle.radius)),
                _ => None,
            });
            let arcs: Vec<f64> = arcs.collect();
            let context = format!("{sides} corners of {r} px, {k}: {found:?}");
            assert_eq!(found.primitives.len() - arcs.len(), sides, "{context}");
            assert!(arcs.iter().all(|a| (a - r).abs() < 0.35 * r), "{context}");
            let short = |u: &UnexplainedStretch| u.reason == UnexplainedReason::TooFewPoints;
            assert!(found.unexplained.iter().all(short), "{context}");
        }
    }
}
