//! The shape matcher as its caller sees it, on parts drawn from signed distance functions, whose
//! poses are known exactly. `tests/invariance/matching.rs` holds what a change of the image does to
//! a match, and `tests/accuracy/` how good a pose is.

use std::num::NonZeroUsize;

use vision_metrology::Contrast;
use vision_metrology::matching::{
    ContourOrientation, Polarity, Refinement, ShapeMatch, ShapeModel, ShapeModelBuilder,
    ShapeModelConfig, ShapeModelTuning, ShapeSearchConfig, ShapeSearchTuning,
};
use vision_metrology::{Error, Image, ImageView, Point2f, Polyline2f, Rect2f, Vec2f};
use vm_primitives::wrap_angle;

#[path = "support/shapes.rs"]
mod shapes;
#[path = "support/thread_counts.rs"]
mod thread_counts;
use shapes::{sdf_box, smoothstep};
use thread_counts::ShapeMatcher;

const W: usize = 512;
const H: usize = 512;
/// Where the reference images show their part.
const REF: (f32, f32) = (256.0, 256.0);
type Sdf = fn((f32, f32)) -> f32;

/// An L: no symmetry, straight edges and corners.
fn sdf_bracket(p: (f32, f32)) -> f32 {
    let a = sdf_box((p.0, p.1 + 45.0), (60.0, 15.0));
    let b = sdf_box((p.0 + 45.0, p.1), (15.0, 60.0));
    a.min(b)
}

/// `sdf` at `(x, y)`, turned by `angle` and scaled by `s`, 210 on 40.
fn render(sdf: impl Fn((f32, f32)) -> f32, x: f32, y: f32, angle: f32, s: f32) -> Image<u8> {
    let (sn, cs) = angle.sin_cos();
    Image::from_fn(W, H, |px, py| {
        let (dx, dy) = ((px as f32 - x) / s, (py as f32 - y) / s);
        let t = smoothstep(-1.0, 1.0, -sdf((cs * dx + sn * dy, cs * dy - sn * dx)));
        (40.0 + 170.0 * t).round() as u8
    })
}

fn bracket_at(x: f32, y: f32, angle: f32, s: f32) -> Image<u8> {
    render(sdf_bracket, x, y, angle, s)
}

/// Encloses each of the parts in its reference image.
fn part_roi() -> Rect2f {
    Rect2f {
        x: 170.0,
        y: 170.0,
        width: 172.0,
        height: 172.0,
    }
}

fn teach(sdf: impl Fn((f32, f32)) -> f32, cfg: &ShapeModelConfig) -> ShapeModel {
    ShapeModelBuilder::new()
        .build(render(sdf, REF.0, REF.1, 0.0, 1.0), part_roi(), cfg)
        .expect("the model builds")
}

/// Where the origin of the model lies on a part that is drawn at this pose.
fn expected_position(model: &ShapeModel, x: f32, y: f32, angle: f32, s: f32) -> Point2f {
    let o = Vec2f::new(model.origin().x - REF.0, model.origin().y - REF.1);
    let (sn, cs) = angle.sin_cos();
    Point2f::new(x + s * (cs * o.x - sn * o.y), y + s * (sn * o.x + cs * o.y))
}

fn find_one(scene: &Image<u8>, model: &ShapeModel, cfg: &ShapeSearchConfig) -> Option<ShapeMatch> {
    ShapeMatcher::new()
        .find(scene, model, cfg)
        .expect("a valid config")
        .into_iter()
        .next()
}

/// Without the repetitions on several threads, for the tests of many scenes.
fn find_all(scene: &Image<u8>, model: &ShapeModel, cfg: &ShapeSearchConfig) -> Vec<ShapeMatch> {
    vision_metrology::matching::ShapeMatcher::new()
        .find(scene, model, cfg)
        .expect("a valid config")
}

/// The brighter of two images.
fn both(mut a: Image<u8>, b: &Image<u8>) -> Image<u8> {
    for (a, b) in a.data_mut().iter_mut().zip(b.data()) {
        *a = (*a).max(*b);
    }
    a
}

/// How many of `poses` are among `found`, and how many of `found` are none of them.
fn tally(
    found: &[ShapeMatch],
    model: &ShapeModel,
    poses: &[(f32, f32, f32, f32)],
) -> (usize, usize) {
    let is_at = |m: &ShapeMatch, &(x, y, angle, s): &(f32, f32, f32, f32)| {
        (m.position - expected_position(model, x, y, angle, s)).norm() < 1.5
            && (m.scale() - s).abs() < 0.02
    };
    let hit = |p: &&(f32, f32, f32, f32)| found.iter().any(|m| is_at(m, p));
    let stray = |m: &&ShapeMatch| !poses.iter().any(|p| is_at(m, p));
    (
        poses.iter().filter(hit).count(),
        found.iter().filter(stray).count(),
    )
}

fn every_match() -> ShapeSearchConfig {
    ShapeSearchConfig {
        max_matches: None,
        ..Default::default()
    }
}

/// Paint background over a rectangle.
fn occlude(img: &mut Image<u8>, r: Rect2f) {
    for y in (r.y as usize)..((r.y + r.height) as usize).min(H) {
        for x in (r.x as usize)..((r.x + r.width) as usize).min(W) {
            img.data_mut()[y * W + x] = 40;
        }
    }
}

/// A square to be covered, around a centre.
fn square(x: f32, y: f32, side: f32) -> Rect2f {
    Rect2f {
        x: x - 0.5 * side,
        y: y - 0.5 * side,
        width: side,
        height: side,
    }
}

/// Numbers from 0 to 1, the same for every run.
fn random(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as f32 / (1u64 << 31) as f32
    }
}

fn add_noise(img: &mut Image<u8>, seed: u64, noise: f32) {
    let mut random = random(seed);
    for v in img.data_mut() {
        *v = v.saturating_add((noise * random()) as u8);
    }
}

#[test]
fn the_reference_image_scores_almost_one_at_its_own_pose() {
    let model = teach(sdf_bracket, &ShapeModelConfig::default());
    let scene = bracket_at(256.0, 256.0, 0.0, 1.0);
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let m = find_one(&scene, &model, &cfg).expect("the model must find itself");

    assert!(m.score >= 0.95, "score {}", m.score);
    let want = expected_position(&model, 256.0, 256.0, 0.0, 1.0);
    assert!((m.position.x - want.x).abs() < 0.15, "x {:?}", m.position);
    assert!((m.position.y - want.y).abs() < 0.15, "y {:?}", m.position);
    assert!(m.angle().abs() < 0.01, "angle {}", m.angle());
}

/// A model of a full turn allows every angle, however the search writes its range.
#[test]
fn a_search_range_may_reach_past_the_ends_of_a_full_turn() {
    let model = teach(sdf_bracket, &ShapeModelConfig::default());
    let found = |truth: f32, from: f32, to: f32| {
        let cfg = ShapeSearchConfig {
            angle_range: Some((from.to_radians(), to.to_radians())),
            ..Default::default()
        };
        let truth = truth.to_radians();
        let m = find_one(&bracket_at(256.0, 256.0, truth, 1.0), &model, &cfg);
        m.is_some_and(|m| wrap_angle(m.angle() - truth).abs() < 0.02)
    };
    for (truth, from, to) in [
        (190.0, 160.0, 200.0),
        (-170.0, 160.0, 200.0),
        (170.0, -200.0, -160.0),
        (270.0, 0.0, 360.0),
        (100.0, 0.0, 360.0),
        (300.0, 0.0, f32::INFINITY),
        (100.0, -1e7, 1e7),
        (100.0, f32::NEG_INFINITY, -4.0),
        (45.0, 3640.0, 3650.0),
    ] {
        assert!(found(truth, from, to), "{truth} in {from}..{to}");
    }
    // The range still limits the search, also where one coarse step covers it.
    assert!(!found(120.0, 160.0, 200.0));
    let mut cfg = ShapeSearchConfig {
        angle_range: Some((0.0, 0.0)),
        min_score: Some(0.2),
        refinement: Refinement::None,
        ..Default::default()
    };
    cfg.tuning.angle_step = Some(0.8);
    let turned = bracket_at(256.0, 256.0, 110f32.to_radians(), 1.0);
    if let Some(m) = find_one(&turned, &model, &cfg) {
        assert!(m.angle().abs() <= 0.8, "{}", m.angle());
    }
}

/// A full turn has no ends, so where its grid begins must not decide whether a part is found.
/// A partly hidden part can win its best coarse pose a step off, across that beginning.
#[test]
fn a_part_is_found_wherever_a_full_turn_begins() {
    use std::f32::consts::{PI, TAU};
    let model_from = |start: f32| {
        let cfg = ShapeModelConfig {
            angle_range: (start, start + TAU),
            ..Default::default()
        };
        teach(sdf_bracket, &cfg)
    };
    let models = [model_from(-PI), model_from(0.0)];
    // The angle at which the model from -PI lost the part under one of these covers.
    let truth = 174f32.to_radians();
    for side in 0..16 {
        let (sn, cs) = (side as f32 * TAU / 16.0).sin_cos();
        let mut scene = bracket_at(REF.0, REF.1, truth, 1.0);
        occlude(
            &mut scene,
            square(256.0 + 50.0 * cs, 256.0 + 50.0 * sn, 48.0),
        );
        for model in &models {
            let found = find_all(&scene, model, &ShapeSearchConfig::default());
            let score = found.first().map_or(0.0, |m| m.score);
            assert!(score > 0.7, "cover {side}: {score}");
        }
    }
}

/// A bracket in thin lines that fade on the coarse levels, and a bold mark that stays. Ten points
/// are left on the coarsest level, and they score alike over a ridge of poses.
fn sdf_scribed(p: (f32, f32)) -> f32 {
    let mark = sdf_box((p.0 - 45.0, p.1 + 45.0), (5.0, 8.0));
    (sdf_bracket(p).abs() - 1.0).min(mark)
}

fn teach_scribed() -> ShapeModel {
    let cfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(900.0),
        ..Default::default()
    };
    let model = teach(sdf_scribed, &cfg);
    let coarsest = model.point_count(model.num_levels() - 1);
    assert!((1..24).contains(&coarsest), "{coarsest}");
    model
}

/// The `k`th of `n` poses spread over a full turn and over the pixel grid of the coarsest level.
fn spread_pose(k: usize, n: usize) -> (f32, f32, f32) {
    let angle = k as f32 * std::f32::consts::TAU / n as f32 + 0.01;
    let shift = |step| (k * step % 16) as f32;
    (250.3 + shift(7), 250.6 + shift(5), angle)
}

/// The coarsest level of this model cannot tell the part from its neighbourhood, and its best
/// pose there can lie where the finer levels no longer reach the part.
#[test]
fn a_part_with_few_coarse_points_is_found_at_every_pose() {
    let model = teach_scribed();
    // A search without the second descent loses 5 of these.
    for k in 20..36 {
        let (x, y, angle) = spread_pose(k, 96);
        let scene = render(sdf_scribed, x, y, angle, 1.0);
        let found = find_all(&scene, &model, &ShapeSearchConfig::default());
        let expected = expected_position(&model, x, y, angle, 1.0);
        let hit = found.first().is_some_and(|m| {
            (m.position - expected).norm() < 0.2 && wrap_angle(m.angle() - angle).abs() < 0.004
        });
        assert!(hit, "{k}: {found:?}");
    }
}

/// Two parts whose model has few points on its coarsest level. Finding one must not end the
/// search for the other.
#[test]
fn both_of_two_parts_with_few_coarse_points_are_found() {
    let model = teach_scribed();
    // A search that stops after the first part loses 3 of these.
    for k in 12..20 {
        let (x, y, angle) = spread_pose(k, 48);
        let poses = [
            (x - 125.0, y - 120.0, angle, 1.0),
            (x + 125.0, y + 110.0, 2.4 * angle, 1.0),
        ];
        let [a, b] = poses.map(|(x, y, a, s)| render(sdf_scribed, x, y, a, s));
        let found = find_all(&both(a, &b), &model, &every_match());
        assert_eq!(tally(&found, &model, &poses), (2, 0), "{k}: {found:?}");
    }
}

/// The search that goes on after finding nothing must still find nothing where nothing is.
#[test]
fn a_model_of_few_coarse_points_finds_nothing_in_other_scenes() {
    let model = teach_scribed();
    let ring: Sdf = |p| (p.0.hypot(p.1) - 45.0).abs() - 8.0;
    let comb: Sdf = |p| {
        let k = (p.0 / 8.0).round().clamp(-7.0, 7.0);
        let tooth = sdf_box((p.0 - 8.0 * k, p.1 - 2.0), (2.0, 16.0));
        tooth.min(sdf_box((p.0, p.1 + 20.0), (60.0, 6.0)))
    };
    let cfg = ShapeSearchConfig {
        min_score: Some(0.25),
        ..Default::default()
    };
    for k in 0..3 {
        let (x, y, angle) = spread_pose(k, 3);
        for sdf in [ring, comb] {
            let found = find_all(&render(sdf, x, y, angle, 1.0), &model, &cfg);
            assert!(found.is_empty(), "{k}: {found:?}");
        }
    }
}

/// One part in the image is one match, whole or partly hidden, however many matches are asked for.
/// Turned half around, a thin L still lies along a part of its own edges.
#[test]
fn a_part_is_reported_once() {
    let thin_l: Sdf =
        |p| sdf_box((p.0, p.1 + 18.0), (26.0, 6.0)).min(sdf_box((p.0 + 20.0, p.1), (6.0, 24.0)));
    let tee: Sdf = |p| {
        sdf_box((p.0, p.1 + 30.0), (50.0, 8.0)).min(sdf_box((p.0 + 5.0, p.1 - 10.0), (8.0, 45.0)))
    };
    let cfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(400.0),
        ..Default::default()
    };
    for (name, sdf) in [("thin L", thin_l), ("tee", tee)] {
        let model = teach(sdf, &cfg);
        // Each part is reported twice in several of these without the test of shared edges.
        for k in 10..20 {
            let (x, y, angle) = spread_pose(k, 40);
            let mut scene = render(sdf, x, y, angle, 1.0);
            add_noise(&mut scene, k as u64, 11.0);
            let (sn, cs) = (1.7 * k as f32).sin_cos();
            for cover in [0.0, 30.0] {
                occlude(&mut scene, square(x + 45.0 * cs, y + 45.0 * sn, cover));
                let found = find_all(&scene, &model, &every_match());
                assert_eq!(found.len(), 1, "{name} {k}, {cover} px hidden: {found:?}");
            }
        }
    }
}

/// The facing edges of two packed parts are closer than an edge is wide. They run the same way
/// and have opposite gradients, and neither part must be taken for the other. Nor is a pose turned
/// over two of them a part.
#[test]
fn closely_packed_parts_are_all_found() {
    for (a, b, gap, shift) in [
        (20.0, 20.0, 2.0, 0.42),
        (20.0, 20.0, 3.0, 0.0),
        (20.0, 20.0, 5.0, 0.0),
        (30.0, 18.0, 5.0, 0.21),
    ] {
        let block = |p| sdf_box(p, (a, b));
        let model = teach(block, &ShapeModelConfig::default());
        let poses: Vec<_> = (0..16)
            .map(|i| {
                let (col, row) = ((i % 4) as f32, (i / 4) as f32);
                let x = 130.0 + shift + col * (2.0 * a + gap);
                let y = 150.0 + 0.7 * shift + row * (2.0 * b + gap);
                (x, y, 0.0, 1.0)
            })
            .collect();
        let grid = |p: (f32, f32)| {
            let at = |q: &(f32, f32, f32, f32)| block((p.0 - q.0, p.1 - q.1));
            poses.iter().map(at).fold(f32::INFINITY, f32::min)
        };
        let mut scene = render(grid, 0.0, 0.0, 0.0, 1.0);
        add_noise(&mut scene, 2, 11.0);
        for max_overlap in [0.0, 0.5] {
            let cfg = ShapeSearchConfig {
                max_overlap,
                ..every_match()
            };
            let found = tally(&find_all(&scene, &model, &cfg), &model, &poses);
            assert_eq!(found, (16, 0), "{a}x{b}, gap {gap}, overlap {max_overlap}");
        }
    }
}

/// An outline inside another one of the same shape is a part of its own.
#[test]
fn a_nested_outline_is_a_part_of_its_own() {
    let outline = |p| sdf_box(p, (30.0, 18.0)).abs() - 1.5;
    let cfg = ShapeModelConfig {
        scale_range: (0.5, 1.1),
        ..Default::default()
    };
    let model = teach(outline, &cfg);
    let mut all = 0;
    for k in 0..10 {
        let (x, y, angle) = spread_pose(k, 10);
        let poses = [(x, y, angle, 1.0), (x, y, angle, 0.75)];
        let [a, b] = poses.map(|(x, y, a, s)| render(outline, x, y, a, s));
        let mut scene = both(a, &b);
        add_noise(&mut scene, 1, 11.0);
        let found = find_all(&scene, &model, &every_match());
        all += tally(&found, &model, &poses).0;
    }
    // The others are lost at the coarse levels.
    assert!(all >= 14, "{all} of 20");
}

/// The ends of a bar hold its position along it. The score says how much is hidden, and only
/// the constraint that it was an end.
#[test]
fn a_match_tells_that_a_cover_took_what_holds_it() {
    let sdf = |p| sdf_box(p, (55.0, 6.0));
    // With the scale free, the shift along the bar can pass for a scaling.
    let cfg = ShapeModelConfig {
        scale_range: (0.9, 1.1),
        ..Default::default()
    };
    let reference = render(sdf, REF.0, REF.1, 0.5, 1.0);
    let model = ShapeModelBuilder::new()
        .build(&reference, part_roi(), &cfg)
        .expect("the bar model builds");
    let held = model.constraint();
    assert!((8.0..40.0).contains(&held.position), "{held:?}");
    assert!((held.weakest_direction - 0.5).abs() < 0.02, "{held:?}");

    // The same number of points hidden: at an end, and in the middle.
    let covered = |along: f32| {
        let mut scene = reference.clone();
        let (sn, cs) = 0.5f32.sin_cos();
        occlude(
            &mut scene,
            square(256.0 + along * cs, 256.0 + along * sn, 24.0),
        );
        let m = find_one(&scene, &model, &ShapeSearchConfig::default()).expect("the bar is found");
        (m.score, m.constraint.expect("a found match has one"))
    };
    let ((end_score, end), (middle_score, middle)) = (covered(50.0), covered(0.0));
    assert!(
        (end_score - middle_score).abs() < 0.12,
        "{end_score} {middle_score}"
    );
    assert!(end.position < 0.3 * held.position, "{end:?} of {held:?}");
    assert!(
        middle.position > 0.6 * held.position,
        "{middle:?} of {held:?}"
    );
}

#[test]
fn degenerate_inputs_report_the_right_error() {
    let img = &bracket_at(256.0, 256.0, 0.0, 1.0);
    let mut b = ShapeModelBuilder::new();
    let cfg = ShapeModelConfig::default();

    let empty = Rect2f {
        x: 10.0,
        y: 10.0,
        width: 0.0,
        height: 20.0,
    };
    assert_eq!(
        b.build(img, empty, &cfg),
        Err(Error::InvalidConfig("roi must have positive extent"))
    );

    let outside = Rect2f {
        x: 400.0,
        y: 400.0,
        width: 200.0,
        height: 200.0,
    };
    assert_eq!(b.build(img, outside, &cfg), Err(Error::OutOfBounds));

    let bad_scale = ShapeModelConfig {
        scale_range: (0.0, 2.0),
        ..Default::default()
    };
    assert_eq!(
        b.build(img, part_roi(), &bad_scale),
        Err(Error::InvalidConfig(
            "scale_range must be positive and ordered"
        ))
    );

    let pts = vec![Point2f::default(); 5];
    let dirs = vec![Vec2f::new(1.0, 0.0); 3];
    assert_eq!(
        ShapeModel::from_directed_points(&pts, &dirs, &cfg),
        Err(Error::SizeMismatch {
            expected: 5,
            actual: 3
        })
    );

    // A blank image has no edges at all.
    let flat = Image::from_vec(W, H, vec![90u8; W * H]).unwrap();
    assert!(matches!(
        b.build(flat, part_roi(), &cfg),
        Err(Error::InsufficientData { .. })
    ));
}

/// A pixel that is not finite is no edge and no part of the image's range. One costs the points
/// around it, and an image with nothing else holds no part.
#[test]
fn pixels_that_are_not_finite_hold_no_edges() {
    let model = teach(sdf_bracket, &ShapeModelConfig::default());
    let clear = bracket_at(247.3, 251.6, 0.0, 1.0);
    let clear = Image::from_fn(W, H, |x, y| f32::from(clear.data()[y * W + x]) / 255.0);
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let mut cfg = ShapeSearchConfig {
        min_contrast: Contrast::FractionOfRange(0.005),
        ..Default::default()
    };
    let mut matcher = ShapeMatcher::new();
    for (x, y) in [(5, 5), (187, 192), (250, 191), (217, 311)] {
        let [nan, up, down] = bad.map(|bad| {
            let mut scene = clear.clone();
            scene.data_mut()[y * W + x] = bad;
            matcher.find(&scene, &model, &cfg).expect("a valid config")
        });
        assert_eq!(nan.len(), 1, "({x}, {y})");
        assert!(
            nan == up && nan == down,
            "({x}, {y}): {nan:?} {up:?} {down:?}"
        );
    }
    for bad in bad {
        let blind = Image::new_fill(200, 200, bad);
        for min_score in [None, Some(0.5)] {
            cfg.min_score = min_score;
            let found = matcher.find(&blind, &model, &cfg).expect("a valid config");
            assert!(found.iter().all(|m| m.score == 0.0), "{bad}: {found:?}");
            assert!(min_score.is_none() || found.is_empty(), "{bad}: {found:?}");
        }
    }
}

/// A model of the outline alone finds the part where a model of an image does. The direction
/// that its gradients get does not depend on the order of the points.
#[test]
fn a_contour_model_agrees_with_an_image_model() {
    let corners = [
        (-60, -60),
        (60, -60),
        (60, -30),
        (-30, -30),
        (-30, 60),
        (-60, 60),
    ];
    let mut outline: Vec<_> = (0..6)
        .flat_map(|i| {
            let [a, b] =
                [corners[i], corners[(i + 1) % 6]].map(|(x, y)| Vec2f::new(x as f32, y as f32));
            let n = (b - a).norm() as usize;
            (0..n).map(move |k| Point2f::new(REF.0, REF.1) + a + (b - a) * (k as f32 / n as f32))
        })
        .collect();
    let scene = bracket_at(260.3, 240.6, 0.3, 1.0);
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let image_model = teach(sdf_bracket, &ShapeModelConfig::default());
    let by_image = find_one(&scene, &image_model, &cfg).expect("image model finds it");
    for reversed in [false, true] {
        for orientation in [ContourOrientation::Inward, ContourOrientation::Outward] {
            let lines = [Polyline2f {
                points: outline.clone(),
            }];
            let model =
                ShapeModel::from_polylines(&lines, orientation, &ShapeModelConfig::default());
            let found = find_one(&scene, &model.expect("contour model builds"), &cfg);
            // The part is brighter than its surroundings.
            if orientation == ContourOrientation::Outward {
                assert!(found.is_none(), "{reversed}: {found:?}");
                continue;
            }
            let found = found.expect("contour model finds it");
            assert!(found.score > 0.9, "{reversed}: {}", found.score);
            // The two origins differ, so compare where each puts one point of the part.
            for probe in [Point2f::new(200.0, 200.0), Point2f::new(310.0, 200.0)] {
                let off = (found.pose * probe - by_image.pose * probe).norm();
                assert!(off < 0.1, "{reversed}: {off} px");
            }
        }
        outline.reverse();
    }
}

#[test]
fn the_score_tracks_the_visible_fraction() {
    let model = teach(sdf_bracket, &ShapeModelConfig::default());
    let search = ShapeSearchConfig {
        min_score: Some(0.25),
        tuning: ShapeSearchTuning {
            greediness: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };

    // The bracket's vertical arm sits on the left of the ROI, so a narrow strip
    // already hides a substantial share of the contour.
    let mut last = 2.0f32;
    let mut deepest = 0.0f32;
    for &cut in &[0.0f32, 20.0, 35.0, 50.0] {
        let mut scene = bracket_at(256.0, 256.0, 0.0, 1.0);
        // Occlude a vertical strip on the left of the bracket.
        if cut > 0.0 {
            occlude(
                &mut scene,
                Rect2f {
                    x: 170.0,
                    y: 170.0,
                    width: cut,
                    height: 180.0,
                },
            );
        }

        // Ground truth: the fraction of level-0 model points that the occluder
        // covers. Counting the actual points is exact, where guessing from the
        // occluded *area* would not be.
        let hidden = model
            .reference_points()
            .iter()
            .filter(|p| {
                cut > 0.0 && p.x >= 170.0 && p.x < 170.0 + cut && p.y >= 170.0 && p.y < 350.0
            })
            .count() as f32
            / model.point_count(0) as f32;

        let m = find_one(&scene, &model, &search)
            .unwrap_or_else(|| panic!("lost the object at cut={cut} (hidden {hidden:.2})"));
        assert!(
            (m.score - (1.0 - hidden)).abs() < 0.12,
            "cut={cut}: score {:.3}, 1 - hidden = {:.3}",
            m.score,
            1.0 - hidden
        );
        assert!(m.score <= last + 1e-3, "score must not rise with occlusion");
        last = m.score;
        deepest = deepest.max(hidden);
    }
    assert!(
        deepest > 0.25,
        "the sweep must actually occlude something, deepest was {deepest:.2}"
    );
    assert!(
        last < 0.8,
        "the last case must be visibly degraded, got {last}"
    );
}

#[test]
fn separate_proposal_and_acceptance_scores() {
    let model = teach(sdf_bracket, &ShapeModelConfig::default());
    let scene = bracket_at(247.4, 266.6, 0.37, 1.0);
    let mut matcher = ShapeMatcher::new();
    let mut cfg = ShapeSearchConfig {
        min_score: Some(0.55),
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let expected = matcher.find(&scene, &model, &cfg).expect("a valid config");
    assert_eq!(expected.len(), 1);
    let score = expected[0].score;
    assert!((0.55..1.).contains(&score));
    cfg.tuning.proposal_min_score = cfg.min_score;
    cfg.min_score = Some(score);
    assert_eq!(
        matcher.find(&scene, &model, &cfg).expect("a valid config"),
        expected
    );
    cfg.min_score = Some(score.next_up());
    assert!(
        matcher
            .find(&scene, &model, &cfg)
            .expect("a valid config")
            .is_empty()
    );
    cfg.min_score = Some(0.55);
    for invalid in [-0.1, 0.6, f32::NAN, f32::INFINITY] {
        cfg.tuning.proposal_min_score = Some(invalid);
        let got = matcher.find(&scene, &model, &cfg);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{invalid}");
        assert!(!matcher.truncated());
    }
    cfg.tuning.proposal_min_score = None;
    assert_eq!(
        matcher.find(&scene, &model, &cfg).expect("a valid config"),
        expected
    );
}

/// A setting that means nothing is an error on every scene, and one that nothing in the scene
/// meets is an empty list.
#[test]
fn a_bad_search_config_is_an_error_and_an_unmet_one_is_not() {
    let model = teach(sdf_bracket, &ShapeModelConfig::default());
    let scene = bracket_at(256.0, 256.0, 0.0, 1.0);
    let flat = Image::from_vec(64, 64, vec![90u8; 64 * 64]).expect("valid image");
    let with = |change: &dyn Fn(&mut ShapeSearchConfig)| {
        let mut cfg = ShapeSearchConfig::default();
        change(&mut cfg);
        cfg
    };
    let roi = |x, height| Rect2f {
        x,
        y: 0.0,
        width: 64.0,
        height,
    };
    // `tests/invariance/matching.rs` has the numbers that are not finite.
    let bad = [
        ("score", with(&|c| c.min_score = Some(1.1))),
        ("overlap", with(&|c| c.max_overlap = -1.0)),
        (
            "contrast",
            with(&|c| c.min_contrast = Contrast::Raw(f32::NAN)),
        ),
        ("angles", with(&|c| c.angle_range = Some((0.1, 0.0)))),
        ("scales", with(&|c| c.scale_range = Some((1.1, 1.0)))),
        ("no scale", with(&|c| c.scale_range = Some((0.0, 0.0)))),
        ("roi", with(&|c| c.roi = Some(roi(f32::NAN, 64.0)))),
        ("roi height", with(&|c| c.roi = Some(roi(0.0, -1.0)))),
    ];
    let mut matcher = ShapeMatcher::new();
    for (name, cfg) in &bad {
        for image in [&scene, &flat] {
            let got = matcher.find(image, &model, cfg);
            assert!(matches!(got, Err(Error::InvalidConfig(_))), "{name}");
        }
    }
    let unmet = [
        ShapeSearchConfig::default(),
        with(&|c| c.min_score = None),
        with(&|c| c.min_score = Some(1.0)),
        with(&|c| c.roi = Some(roi(1e6, 64.0))),
        with(&|c| c.scale_range = Some((3.0, 4.0))),
    ];
    for cfg in &unmet {
        assert_eq!(matcher.find(&flat, &model, cfg), Ok(vec![]), "{cfg:?}");
    }

    // One position is a region, and a range from 0 is cut to the model's.
    let there = matcher
        .find(&scene, &model, &ShapeSearchConfig::default())
        .expect("a valid config");
    let near = with(&|c| {
        c.scale_range = Some((0.0, 2.0));
        c.roi = Some(Rect2f {
            x: there[0].position.x,
            y: there[0].position.y,
            width: 0.0,
            height: 0.0,
        });
    });
    assert_eq!(matcher.find(&scene, &model, &near).map(|m| m.len()), Ok(1));

    // No floor is the floor every score passes.
    let mut free = with(&|c| c.min_score = None);
    free.max_matches = None;
    let mut zero = free.clone();
    zero.min_score = Some(0.0);
    let all = matcher.find(&scene, &model, &free).expect("a valid config");
    assert!(!all.is_empty());
    assert_eq!(matcher.find(&scene, &model, &zero), Ok(all));
}

/// A candidate that may double its scale on one level reads the image that far out, and not
/// what other candidates happened to prepare there.
#[test]
fn a_wide_scale_step_reads_all_that_it_scores() {
    let model = teach(
        sdf_bracket,
        &ShapeModelConfig {
            scale_range: (0.5, 2.0),
            tuning: ShapeModelTuning {
                max_levels: NonZeroUsize::new(2),
                max_points: NonZeroUsize::new(120),
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let mut scene = bracket_at(171.0, 150.0, 3.5, 0.8 * 1.07f32.powi(7));
    let other = bracket_at(360.0, 343.0, 9.1, 1.0);
    for (a, b) in scene.data_mut().iter_mut().zip(other.data()) {
        *a = (*a).max(*b);
    }
    let cfg = ShapeSearchConfig {
        max_matches: None,
        min_score: Some(0.35),
        max_overlap: 1.0,
        refinement: Refinement::None,
        angle_range: Some((3.2, 3.8)),
        tuning: ShapeSearchTuning {
            scale_step: Some(0.4),
            ..Default::default()
        },
        ..Default::default()
    };
    // Several threads prepare the image for all candidates first.
    let found = ShapeMatcher::new()
        .find(&scene, &model, &cfg)
        .expect("a valid config");
    assert!(!found.is_empty());
}

/// Scenes of every pixel type and shape, and grids of few angles, on every number of threads.
#[test]
fn any_number_of_threads_finds_the_same() {
    let deep = teach(
        sdf_bracket,
        &ShapeModelConfig {
            scale_range: (0.8, 1.25),
            ..Default::default()
        },
    );
    let flat = teach(
        sdf_bracket,
        &ShapeModelConfig {
            tuning: ShapeModelTuning {
                max_levels: NonZeroUsize::new(1),
                max_points: NonZeroUsize::new(60),
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let mut noise = random(7);
    let noisy: Vec<f32> = bracket_at(256.0, 256.0, 0.7, 1.1)
        .data()
        .iter()
        .map(|&v| f32::from(v) + 90.0 * noise())
        .collect();
    let all = ShapeSearchConfig {
        max_matches: None,
        min_score: Some(0.3),
        ..Default::default()
    };
    let mut matcher = ShapeMatcher::new();
    let mut find = |view: ImageView<f32>, model: &ShapeModel, cfg: &ShapeSearchConfig| {
        matcher.find(view, model, cfg).expect("a valid config")
    };

    let scene = Image::from_vec(W, H, noisy.clone()).unwrap();
    assert!(!find(scene.as_view(), &deep, &all).is_empty());
    let uncapped = ShapeSearchConfig {
        tuning: ShapeSearchTuning {
            max_candidates: 0,
            ..Default::default()
        },
        angle_range: Some((0.6, 0.8)),
        ..all.clone()
    };
    find(scene.as_view(), &deep, &uncapped);

    // Every angle a grid can end on, and positions one pixel wide or high.
    for angles in [0.0, 0.01, 0.03, 0.2] {
        for (width, height) in [(200.0, 200.0), (0.0, 300.0), (300.0, 0.0), (0.0, 0.0)] {
            let cfg = ShapeSearchConfig {
                angle_range: Some((0.7, 0.7 + angles)),
                roi: Some(Rect2f {
                    x: 156.0,
                    y: 156.0,
                    width,
                    height,
                }),
                ..all.clone()
            };
            find(scene.as_view(), &flat, &cfg);
        }
    }

    // A stride, a pixel that is not a number, and images of a few pixels.
    let mut wide = vec![f32::NAN; (W + 5) * H];
    for (row, from) in wide.chunks_mut(W + 5).zip(noisy.chunks(W)) {
        row[..W].copy_from_slice(from);
    }
    wide[(W + 5) * 200 + 250] = f32::NAN;
    find(
        ImageView::from_slice(W, H, W + 5, &wide).unwrap(),
        &deep,
        &uncapped,
    );
    for (w, h) in [(1, 1), (1, 300), (300, 1), (9, 7)] {
        let few = Image::from_vec(w, h, noisy[..w * h].to_vec()).unwrap();
        find(few.as_view(), &deep, &uncapped);
        find(few.as_view(), &flat, &all);
    }

    // `u16`, and a coarsest level so large that its angles are scored one at a time.
    let (w, h) = (2300, 1000);
    let mut data = vec![4000u16; w * h];
    for (row, from) in data.chunks_mut(w).skip(300).zip(noisy.chunks(W)) {
        for (v, from) in row[1700..].iter_mut().zip(from) {
            *v = (from * 100.0) as u16;
        }
    }
    let large = Image::from_vec(w, h, data).unwrap();
    let cfg = ShapeSearchConfig {
        angle_range: Some((0.66, 0.74)),
        min_contrast: Contrast::Raw(1000.0),
        ..Default::default()
    };
    let found = ShapeMatcher::new()
        .find(&large, &flat, &cfg)
        .expect("a valid config");
    assert_eq!(found.len(), 1);
}

#[cfg(feature = "rayon")]
#[test]
fn a_matcher_takes_at_most_256_threads() {
    use vision_metrology::matching::ShapeMatcher;
    for n in [257, usize::MAX] {
        let refused = ShapeMatcher::with_threads(NonZeroUsize::new(n).unwrap());
        assert!(matches!(
            refused,
            Err(vision_metrology::Error::InvalidConfig(_))
        ));
    }
}

/// A part whose contrast is inverted, all of it or its right half, on the terms of each polarity.
#[test]
fn polarity_decides_which_inverted_parts_match() {
    let plain = bracket_at(REF.0, REF.1, 0.0, 1.0);
    let inverted = |from: usize| {
        Image::from_fn(W, H, |x, y| {
            let v = plain.data()[y * W + x];
            if x < from { v } else { 250 - v }
        })
    };
    let (whole, half) = (inverted(0), inverted(W / 2));
    let mut cfg = ShapeSearchConfig {
        min_score: Some(0.2),
        angle_range: Some((-0.4, 0.4)),
        ..Default::default()
    };
    cfg.tuning.greediness = 0.0;
    for (polarity, of_whole, of_half) in [
        (Polarity::Match, 0.0..0.5, 0.2..0.75),
        (Polarity::IgnoreGlobal, 0.9..1.01, 0.2..0.75),
        (Polarity::IgnoreLocal, 0.9..1.01, 0.9..1.01),
    ] {
        let model = teach(
            sdf_bracket,
            &ShapeModelConfig {
                polarity,
                ..Default::default()
            },
        );
        let want = expected_position(&model, REF.0, REF.1, 0.0, 1.0);
        for (scene, expected) in [(&whole, of_whole), (&half, of_half)] {
            let m = find_one(scene, &model, &cfg);
            let score = m.as_ref().map_or(0.0, |m| m.score);
            assert!(expected.contains(&score), "{polarity:?}: {score}");
            if let Some(m) = m.filter(|m| m.score > 0.9) {
                assert!((m.position - want).norm() < 0.5, "{polarity:?}: {m:?}");
            }
        }
    }
}
