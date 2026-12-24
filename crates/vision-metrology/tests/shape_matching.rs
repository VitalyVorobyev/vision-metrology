//! Black-box tests for the shape-based matcher.
//!
//! Every fixture is rendered from a signed distance function through a
//! `smoothstep` band, so the synthetic edges have the same gradual profile a
//! real lens produces — and, more importantly, the ground-truth pose is exact
//! to arbitrary subpixel precision.

use std::num::NonZeroUsize;

use vision_metrology::matching::{
    ContourOrientation, Contrast, Polarity, Refinement, ShapeMatch, ShapeModel, ShapeModelBuilder,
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

// ── fixtures ────────────────────────────────────────────────────────────────

/// F1: an L-bracket — asymmetric, with straight edges and corners, so both
/// translation and rotation are well constrained.
fn sdf_bracket(p: (f32, f32)) -> f32 {
    let a = sdf_box((p.0, p.1 + 45.0), (60.0, 15.0));
    let b = sdf_box((p.0 + 45.0, p.1), (15.0, 60.0));
    a.min(b)
}

/// F2: a ring — rotationally symmetric, so its rotation is unobservable.
fn sdf_ring(p: (f32, f32)) -> f32 {
    let r = (p.0 * p.0 + p.1 * p.1).sqrt();
    (r - 45.0).abs() - 8.0
}

/// F6: a comb — a bar with fine teeth (4 px pitch). The teeth are exactly the
/// high-frequency structure a 2×2 box-mean pyramid aliases away by level 2–3,
/// which is risk R3: the true match can die at the coarse level before the
/// search ever descends.
fn sdf_comb(p: (f32, f32)) -> f32 {
    // Spine: 120×12 bar.
    let spine = sdf_box((p.0, p.1 + 20.0), (60.0, 6.0));
    // Teeth: 2 px half-width, 24 px long, every 8 px along the spine.
    let k = (p.0 / 8.0).round().clamp(-7.0, 7.0);
    let tooth = sdf_box((p.0 - 8.0 * k, p.1 - 2.0), (2.0, 16.0));
    spine.min(tooth)
}

struct Render {
    dark: f32,
    bright: f32,
}

impl Default for Render {
    fn default() -> Self {
        Self {
            dark: 40.0,
            bright: 210.0,
        }
    }
}

/// Rasterise `sdf` placed at `(cx, cy)` with rotation `angle` and scale `s`.
fn render(
    sdf: &dyn Fn((f32, f32)) -> f32,
    cx: f32,
    cy: f32,
    angle: f32,
    s: f32,
    r: &Render,
) -> Image<u8> {
    let (sn, cs) = angle.sin_cos();
    let mut data = vec![0u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let dx = (x as f32 - cx) / s;
            let dy = (y as f32 - cy) / s;
            // Inverse rotation into the model frame.
            let mx = cs * dx + sn * dy;
            let my = -sn * dx + cs * dy;
            let t = smoothstep(-1.0, 1.0, -sdf((mx, my)));
            data[y * W + x] = (r.dark + (r.bright - r.dark) * t).round().clamp(0.0, 255.0) as u8;
        }
    }
    Image::from_vec(W, H, data).expect("valid image")
}

fn bracket_at(cx: f32, cy: f32, angle: f32, s: f32) -> Image<u8> {
    render(&sdf_bracket, cx, cy, angle, s, &Render::default())
}

/// The ROI that encloses the bracket rendered at the image centre.
fn bracket_roi() -> Rect2f {
    Rect2f {
        x: 170.0,
        y: 170.0,
        width: 172.0,
        height: 172.0,
    }
}

fn build_bracket_model(cfg: &ShapeModelConfig) -> ShapeModel {
    let reference = bracket_at(256.0, 256.0, 0.0, 1.0);
    ShapeModelBuilder::new()
        .build(reference.as_view(), bracket_roi(), cfg)
        .expect("bracket model builds")
}

/// Where the model origin lands when the object is rendered at `(cx, cy, angle, s)`.
///
/// The renderer places the shape's own coordinate origin at `(cx, cy)`, and the
/// model's reference point is the point-cloud centroid, at some offset `o` from
/// that origin. Under the pose the centroid moves to `(cx, cy) + s·R·o`.
fn expected_position(model: &ShapeModel, cx: f32, cy: f32, angle: f32, s: f32) -> Point2f {
    let o = Vec2f::new(model.origin().x - 256.0, model.origin().y - 256.0);
    let (sn, cs) = angle.sin_cos();
    Point2f::new(
        cx + s * (cs * o.x - sn * o.y),
        cy + s * (sn * o.x + cs * o.y),
    )
}

fn find_one(scene: &Image<u8>, model: &ShapeModel, cfg: &ShapeSearchConfig) -> Option<ShapeMatch> {
    ShapeMatcher::new()
        .find(scene.as_view(), model, cfg)
        .expect("a valid config")
        .into_iter()
        .next()
}

// ── tests ───────────────────────────────────────────────────────────────────

#[test]
fn t4_the_reference_image_scores_almost_one_at_its_own_pose() {
    let model = build_bracket_model(&ShapeModelConfig::default());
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

#[test]
fn t1_translation_is_recovered_to_subpixel() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };

    for &(cx, cy) in &[(200.0f32, 300.0f32), (300.0, 210.0), (256.5, 256.25)] {
        let scene = bracket_at(cx, cy, 0.0, 1.0);
        let m = find_one(&scene, &model, &cfg).unwrap_or_else(|| panic!("not found at {cx},{cy}"));
        let want = expected_position(&model, cx, cy, 0.0, 1.0);
        assert!(
            (m.position.x - want.x).abs() < 0.2 && (m.position.y - want.y).abs() < 0.2,
            "at ({cx},{cy}): got {:?}, want {want:?}",
            m.position
        );
    }
}

#[test]
fn t2_rotation_is_recovered_over_the_full_circle() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };

    for deg in (0..360).step_by(30) {
        let angle = (deg as f32).to_radians();
        let truth = wrap_angle(angle);
        let scene = bracket_at(256.0, 256.0, angle, 1.0);
        let m = find_one(&scene, &model, &cfg).unwrap_or_else(|| panic!("not found at {deg} deg"));

        let err = wrap_angle(m.angle() - truth).abs().to_degrees();
        assert!(err < 1.0, "{deg} deg: angle error {err:.2} deg");
        let want = expected_position(&model, 256.0, 256.0, angle, 1.0);
        assert!(
            (m.position.x - want.x).abs() < 0.5 && (m.position.y - want.y).abs() < 0.5,
            "{deg} deg: got {:?}, want {want:?}",
            m.position
        );
    }
}

#[test]
fn t21_an_angle_range_may_straddle_pi() {
    // 178 degrees is inside (170, 190) only if the range is used unwrapped.
    let model = build_bracket_model(&ShapeModelConfig {
        angle_range: (170f32.to_radians(), 190f32.to_radians()),
        ..Default::default()
    });
    let truth = 178f32.to_radians();
    let scene = bracket_at(256.0, 256.0, truth, 1.0);
    let m = find_one(&scene, &model, &ShapeSearchConfig::default()).expect("found across pi");

    let err = wrap_angle(m.angle() - wrap_angle(truth)).abs().to_degrees();
    assert!(err < 1.0, "angle error {err:.2} deg, got {}", m.angle());
}

/// A model of a full turn allows every angle, however the search writes its range.
#[test]
fn a_search_range_may_reach_past_the_ends_of_a_full_turn() {
    let model = build_bracket_model(&ShapeModelConfig::default());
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
        build_bracket_model(&ShapeModelConfig {
            angle_range: (start, start + TAU),
            ..Default::default()
        })
    };
    let (near, far) = (model_from(-PI), model_from(0.0));
    let cfg = ShapeSearchConfig::default();
    let mut lost = Vec::new();
    for half_degrees in 4..16 {
        let truth = PI - (0.5 * half_degrees as f32).to_radians();
        for side in 0..16 {
            let (sn, cs) = (side as f32 * TAU / 16.0).sin_cos();
            let mut scene = bracket_at(256.0, 256.0, truth, 1.0);
            let cover = Rect2f {
                x: 232.0 + 50.0 * cs,
                y: 232.0 + 50.0 * sn,
                width: 48.0,
                height: 48.0,
            };
            occlude(&mut scene, cover);
            let score = |model| find_one(&scene, model, &cfg).map_or(0.0, |m| m.score);
            let (here, there) = (score(&near), score(&far));
            assert!(there > 0.7, "{truth} {side}: {there}");
            if here < there - 0.1 {
                lost.push((truth.to_degrees(), side, there, here));
            }
        }
    }
    assert!(lost.is_empty(), "(deg, cover, there, here) {lost:?}");
}

/// F7: the bracket drawn in thin lines that fade on the coarse levels, and a bold mark that
/// stays. Ten points are left on the coarsest level, and they score alike over a ridge of poses.
fn sdf_scribed(p: (f32, f32)) -> f32 {
    let mark = sdf_box((p.0 - 45.0, p.1 + 45.0), (5.0, 8.0));
    (sdf_bracket(p).abs() - 1.0).min(mark)
}

/// Poses that spread over a full turn and over the pixel grid of the coarsest level.
fn spread_poses(n: usize) -> impl Iterator<Item = (f32, f32, f32)> {
    (0..n).map(move |k| {
        let angle = k as f32 * std::f32::consts::TAU / n as f32 + 0.01;
        let shift = |step| (k * step % 16) as f32;
        (250.3 + shift(7), 250.6 + shift(5), angle)
    })
}

/// The coarsest level of this model cannot tell the part from its neighbourhood, and its best
/// pose there can lie where the finer levels no longer reach the part.
#[test]
fn a_part_with_few_coarse_points_is_found_at_every_pose() {
    let scene_at =
        |x: f32, y: f32, angle: f32| render(&sdf_scribed, x, y, angle, 1.0, &Render::default());
    let cfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(900.0),
        ..Default::default()
    };
    let reference = scene_at(256.0, 256.0, 0.0);
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), bracket_roi(), &cfg)
        .expect("the scribed model builds");
    let coarsest = model.point_count(model.num_levels() - 1);
    assert!((1..24).contains(&coarsest), "{coarsest}");

    let mut matcher = ShapeMatcher::new();
    let mut lost = Vec::new();
    for (x, y, angle) in spread_poses(96) {
        let scene = scene_at(x, y, angle);
        let found = matcher
            .find(scene.as_view(), &model, &ShapeSearchConfig::default())
            .expect("a valid config");
        let expected = expected_position(&model, x, y, angle, 1.0);
        let hit = found.first().is_some_and(|m| {
            (m.position - expected).norm() < 0.2 && wrap_angle(m.angle() - angle).abs() < 0.004
        });
        if !hit {
            let got = found.first().map(|m| (m.score, m.position, m.angle()));
            lost.push((angle.to_degrees(), expected, got));
        }
    }
    assert!(lost.is_empty(), "{} lost: {lost:?}", lost.len());
}

/// The search that goes on after finding nothing must still find nothing where nothing is.
#[test]
fn a_model_of_few_coarse_points_finds_nothing_in_other_scenes() {
    let cfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(900.0),
        ..Default::default()
    };
    let reference = render(&sdf_scribed, 256.0, 256.0, 0.0, 1.0, &Render::default());
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), bracket_roi(), &cfg)
        .expect("the scribed model builds");
    let mut matcher = ShapeMatcher::new();
    for (x, y, angle) in spread_poses(12) {
        for sdf in [sdf_ring as fn((f32, f32)) -> f32, sdf_comb] {
            let scene = render(&sdf, x, y, angle, 1.0, &Render::default());
            let found = matcher
                .find(scene.as_view(), &model, &ShapeSearchConfig::default())
                .expect("a valid config");
            assert!(found.is_empty(), "{found:?}");
        }
    }
}

/// Two parts whose model has few points on its coarsest level. Finding one must not end the
/// search for the other.
#[test]
fn both_of_two_parts_with_few_coarse_points_are_found() {
    let cfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(900.0),
        ..Default::default()
    };
    let reference = render(&sdf_scribed, 256.0, 256.0, 0.0, 1.0, &Render::default());
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), bracket_roi(), &cfg)
        .expect("the scribed model builds");
    let search = ShapeSearchConfig {
        max_matches: None,
        ..Default::default()
    };
    let mut matcher = ShapeMatcher::new();
    let mut lost = Vec::new();
    for (k, (x, y, angle)) in spread_poses(48).enumerate() {
        let poses = [
            (x - 125.0, y - 120.0, angle),
            (x + 125.0, y + 110.0, 2.4 * angle),
        ];
        let [a, b] = poses.map(|(x, y, a)| render(&sdf_scribed, x, y, a, 1.0, &Render::default()));
        let scene = Image::from_fn(a.width(), a.height(), |x, y| {
            let at = |i: &Image<u8>| i.data()[y * i.width() + x];
            at(&a).max(at(&b))
        });
        let found = matcher
            .find(scene.as_view(), &model, &search)
            .expect("a valid config");
        for (x, y, angle) in poses {
            let expected = expected_position(&model, x, y, angle, 1.0);
            if !found.iter().any(|m| (m.position - expected).norm() < 0.2) {
                lost.push((k, expected));
            }
        }
        assert!(found.len() <= 2, "{k}: {found:?}");
    }
    // The positions of one part can still crowd out those of the other.
    assert!(lost.len() <= 2, "{} of 96 lost: {lost:?}", lost.len());
}

/// A thin L. Turned half around it still lies along a part of its own edges.
fn sdf_thin_l(p: (f32, f32)) -> f32 {
    sdf_box((p.0, p.1 + 18.0), (26.0, 6.0)).min(sdf_box((p.0 + 20.0, p.1), (6.0, 24.0)))
}

/// F8: a T with an off-centre stem.
fn sdf_tee(p: (f32, f32)) -> f32 {
    sdf_box((p.0, p.1 + 30.0), (50.0, 8.0)).min(sdf_box((p.0 + 5.0, p.1 - 10.0), (8.0, 45.0)))
}

/// One part in the image is one match, whole or partly hidden, however many matches are asked for.
#[test]
fn a_part_is_reported_once() {
    let search = ShapeSearchConfig {
        max_matches: None,
        ..Default::default()
    };
    let cfg = ShapeModelConfig {
        min_contrast: Contrast::Raw(400.0),
        ..Default::default()
    };
    let mut matcher = ShapeMatcher::new();
    let mut wrong = Vec::new();
    for (name, sdf) in [
        ("thin L", sdf_thin_l as fn((f32, f32)) -> f32),
        ("tee", sdf_tee),
    ] {
        let reference = render(&sdf, 256.0, 256.0, 0.0, 1.0, &Render::default());
        let model = ShapeModelBuilder::new()
            .build(reference.as_view(), bracket_roi(), &cfg)
            .expect("the model builds");
        for (k, (x, y, angle)) in spread_poses(40).enumerate() {
            for cover in [0.0, 30.0] {
                let mut scene = render(&sdf, x, y, angle, 1.0, &Render::default());
                let mut seed = k as u32;
                for v in scene.data_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = v.saturating_add((seed >> 24) as u8 / 25);
                }
                let (sn, cs) = (1.7 * k as f32).sin_cos();
                occlude(
                    &mut scene,
                    Rect2f {
                        x: x + 45.0 * cs - 0.5 * cover,
                        y: y + 45.0 * sn - 0.5 * cover,
                        width: cover,
                        height: cover,
                    },
                );
                let found = matcher
                    .find(scene.as_view(), &model, &search)
                    .expect("a valid config");
                if found.len() != 1 {
                    let poses: Vec<_> = found.iter().map(|m| (m.position, m.score)).collect();
                    wrong.push((name, k, cover, poses));
                }
            }
        }
    }
    // Poses of the thin L that lie half on its edges and half on the noise beside them stay.
    assert!(wrong.len() <= 8, "{} of 160: {wrong:?}", wrong.len());
}

/// Adds `noise` in `0..=noise`, the same for every run.
fn add_noise(img: &mut Image<u8>, mut seed: u32, noise: u8) {
    for v in img.data_mut() {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = v.saturating_add(((seed >> 24) * (u32::from(noise) + 1) / 256) as u8);
    }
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

/// The facing edges of two packed parts are closer than an edge is wide. They run the same way
/// and have opposite gradients, and neither part must be taken for the other.
#[test]
fn closely_packed_parts_are_all_found() {
    let square = |p| sdf_box(p, (20.0, 20.0));
    let block = |p| sdf_box(p, (30.0, 18.0));
    let mut matcher = ShapeMatcher::new();
    let mut got = Vec::new();
    for (sdf, size) in [
        (&square as &dyn Fn((f32, f32)) -> f32, (40.0, 40.0)),
        (&block, (60.0, 36.0)),
    ] {
        let reference = render(sdf, 256.0, 256.0, 0.0, 1.0, &Render::default());
        let model = ShapeModelBuilder::new()
            .build(
                reference.as_view(),
                bracket_roi(),
                &ShapeModelConfig::default(),
            )
            .expect("the model builds");
        for gap in [2.0f32, 3.0, 5.0] {
            for max_overlap in [0.0, 0.5] {
                let search = ShapeSearchConfig {
                    max_matches: None,
                    max_overlap,
                    ..Default::default()
                };
                let (mut parts, mut strays) = (0, 0);
                for k in 0..5u32 {
                    let shift = k as f32 * 0.21;
                    let poses: Vec<_> = (0..16)
                        .map(|i| {
                            let (col, row) = ((i % 4) as f32, (i / 4) as f32);
                            let x = 130.0 + shift + col * (size.0 + gap);
                            let y = 150.0 + 0.7 * shift + row * (size.1 + gap);
                            (x, y, 0.0, 1.0)
                        })
                        .collect();
                    let grid = |p: (f32, f32)| {
                        let at = |q: &(f32, f32, f32, f32)| sdf((p.0 - q.0, p.1 - q.1));
                        poses.iter().map(at).fold(f32::INFINITY, f32::min)
                    };
                    let mut scene = render(&grid, 0.0, 0.0, 0.0, 1.0, &Render::default());
                    add_noise(&mut scene, k, 10);
                    let found = matcher
                        .find(scene.as_view(), &model, &search)
                        .expect("a valid config");
                    let (hit, stray) = tally(&found, &model, &poses);
                    (parts, strays) = (parts + hit, strays + stray);
                }
                got.push((size, gap, max_overlap, parts, strays));
            }
        }
    }
    // Of 80. A search that drops nothing finds no more: at 2 and 3 px a rotated pose across two
    // parts can score better than the part. The strays are such poses.
    let expected = [
        (71, 8),
        (71, 8),
        (80, 2),
        (80, 2),
        (80, 2),
        (80, 2),
        (61, 11),
        (61, 21),
        (64, 2),
        (64, 12),
        (80, 2),
        (80, 2),
    ];
    for (row, (parts, strays)) in got.iter().zip(expected) {
        assert!(row.3 >= parts && row.4 <= strays, "{row:?}");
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
    let reference = render(&outline, 256.0, 256.0, 0.0, 1.0, &Render::default());
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), bracket_roi(), &cfg)
        .expect("the model builds");
    let search = ShapeSearchConfig {
        max_matches: None,
        ..Default::default()
    };
    let mut parts = 0;
    for (x, y, angle) in spread_poses(10) {
        let poses = [(x, y, angle, 1.0), (x, y, angle, 0.75)];
        let [a, b] = poses.map(|(x, y, a, s)| render(&outline, x, y, a, s, &Render::default()));
        let mut scene = Image::from_fn(W, H, |x, y| a.data()[y * W + x].max(b.data()[y * W + x]));
        add_noise(&mut scene, 1, 10);
        let found = ShapeMatcher::new()
            .find(scene.as_view(), &model, &search)
            .expect("a valid config");
        parts += tally(&found, &model, &poses).0;
    }
    // The others are lost before the overlap is tested.
    assert!(parts >= 13, "{parts} of 20");
}

/// A model of edges in one direction is built, and says that its position is loose along them.
#[test]
fn a_model_of_one_straight_edge_says_that_it_is_loose() {
    let edge = Image::from_fn(200, 160, |x, y| {
        let across = x as f32 - 100.0 - 0.3 * (y as f32 - 80.0);
        (60.0 + 120.0 * smoothstep(-1.0, 1.0, across)) as u8
    });
    let roi = Rect2f {
        x: 40.0,
        y: 40.0,
        width: 120.0,
        height: 80.0,
    };
    let model = ShapeModelBuilder::new()
        .build(edge.as_view(), roi, &ShapeModelConfig::default())
        .expect("a loose model is a model");
    let held = model.constraint();
    assert!(held.position < 0.1, "{held:?}");
    let along = (1.0f32).atan2(0.3);
    assert!((held.weakest_direction - along).abs() < 0.02, "{held:?}");
}

/// The two arms of a corner hold it when it has one size, and not when the scale is searched too.
#[test]
fn a_corner_is_held_unless_its_scale_is_searched() {
    let corner = |p: (f32, f32)| p.0.max(p.1);
    let reference = render(&corner, 256.0, 256.0, 0.0, 1.0, &Render::default());
    let roi = Rect2f {
        x: 56.0,
        y: 56.0,
        width: 220.0,
        height: 220.0,
    };
    let [one_size, any_size] = [(1.0, 1.0), (0.9, 1.1)].map(|scale_range| {
        let cfg = ShapeModelConfig {
            scale_range,
            ..Default::default()
        };
        let model = ShapeModelBuilder::new().build(reference.as_view(), roi, &cfg);
        let model = model.expect("the corner model builds");
        // Neither match can say more than its search left free.
        let m = find_one(&reference, &model, &ShapeSearchConfig::default()).expect("it is found");
        let of_match = m.constraint.expect("a found match has one");
        assert!((of_match.position - model.constraint().position).abs() < 1.0);
        model.constraint().position
    });
    assert!(one_size > 50.0 && any_size < 0.2, "{one_size} {any_size}");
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
    let reference = render(&sdf, 256.0, 256.0, 0.5, 1.0, &Render::default());
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), bracket_roi(), &cfg)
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
            Rect2f {
                x: 256.0 + along * cs - 12.0,
                y: 256.0 + along * sn - 12.0,
                width: 24.0,
                height: 24.0,
            },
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
fn t19_a_uniform_scene_yields_nothing() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let flat = Image::from_vec(W, H, vec![128u8; W * H]).unwrap();
    let out = ShapeMatcher::new()
        .find(flat.as_view(), &model, &ShapeSearchConfig::default())
        .expect("a valid config");
    assert!(out.is_empty(), "{out:?}");
}

#[test]
fn t22_output_is_reproducible() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let scene = bracket_at(230.0, 280.0, 0.6, 1.0);
    let cfg = ShapeSearchConfig {
        max_matches: None,
        ..Default::default()
    };
    let a = ShapeMatcher::new()
        .find(scene.as_view(), &model, &cfg)
        .expect("a valid config");
    let b = ShapeMatcher::new()
        .find(scene.as_view(), &model, &cfg)
        .expect("a valid config");
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x, y);
    }
}

#[test]
fn t18_degenerate_inputs_report_the_right_error() {
    let img = bracket_at(256.0, 256.0, 0.0, 1.0);
    let mut b = ShapeModelBuilder::new();
    let cfg = ShapeModelConfig::default();

    let empty = Rect2f {
        x: 10.0,
        y: 10.0,
        width: 0.0,
        height: 20.0,
    };
    assert_eq!(
        b.build(img.as_view(), empty, &cfg),
        Err(Error::InvalidConfig("roi must have positive extent"))
    );

    let outside = Rect2f {
        x: 400.0,
        y: 400.0,
        width: 200.0,
        height: 200.0,
    };
    assert_eq!(
        b.build(img.as_view(), outside, &cfg),
        Err(Error::OutOfBounds)
    );

    let bad_scale = ShapeModelConfig {
        scale_range: (0.0, 2.0),
        ..Default::default()
    };
    assert_eq!(
        b.build(img.as_view(), bracket_roi(), &bad_scale),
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
        b.build(flat.as_view(), bracket_roi(), &cfg),
        Err(Error::InsufficientData { .. })
    ));
}

#[test]
fn t17_auto_level_count_shrinks_with_the_model() {
    // Radius drives the level count: below ~6 px a level cannot be searched.
    let big = build_bracket_model(&ShapeModelConfig::default());
    // The bracket's model radius is ~90 px, so level 4 would be 5.6 px — below
    // the 6 px floor at which one angle step sweeps the whole model past
    // itself. Four levels is the honest answer, not five.
    assert_eq!(big.num_levels(), 4, "levels: {:?}", level_radii(&big));
    assert!(big.level_info(3).expect("level 3").radius >= 6.0);

    let small = render(
        &|p| sdf_box(p, (12.0, 12.0)),
        256.0,
        256.0,
        0.0,
        1.0,
        &Render::default(),
    );
    let roi = Rect2f {
        x: 236.0,
        y: 236.0,
        width: 40.0,
        height: 40.0,
    };
    let m = ShapeModelBuilder::new()
        .build(small.as_view(), roi, &ShapeModelConfig::default())
        .expect("small model builds");
    assert!(
        m.num_levels() >= 2 && m.num_levels() <= 3,
        "a 24 px box gave {} levels",
        m.num_levels()
    );
    assert!(m.num_levels() < big.num_levels());
}

fn level_radii(m: &ShapeModel) -> Vec<f32> {
    (0..m.num_levels())
        .filter_map(|i| m.level_info(i))
        .map(|l| l.radius)
        .collect()
}

#[test]
fn t7_t8_polarity_decides_whether_inverted_contrast_matches() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let inverted = render(
        &sdf_bracket,
        256.0,
        256.0,
        0.0,
        1.0,
        &Render {
            dark: 210.0,
            bright: 40.0,
        },
    );

    let strict = ShapeSearchConfig::default();
    assert!(
        find_one(&inverted, &model, &strict).is_none(),
        "Polarity::Match must reject inverted contrast"
    );

    let lenient_model = build_bracket_model(&ShapeModelConfig {
        polarity: Polarity::IgnoreGlobal,
        ..Default::default()
    });
    let m = find_one(&inverted, &lenient_model, &strict).expect("IgnoreGlobal accepts inversion");
    assert!(m.score >= 0.9, "score {}", m.score);
    let want = expected_position(&lenient_model, 256.0, 256.0, 0.0, 1.0);
    assert!((m.position.x - want.x).abs() < 0.5 && (m.position.y - want.y).abs() < 0.5);
}

#[test]
fn t15_a_symmetric_model_does_not_blow_up() {
    // A ring has no observable rotation. The refinement must degrade to fewer
    // degrees of freedom rather than divide by a singular matrix.
    let reference = render(&sdf_ring, 256.0, 256.0, 0.0, 1.0, &Render::default());
    let roi = Rect2f {
        x: 190.0,
        y: 190.0,
        width: 132.0,
        height: 132.0,
    };
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), roi, &ShapeModelConfig::default())
        .expect("ring model builds");

    let scene = render(&sdf_ring, 240.0, 270.0, 0.0, 1.0, &Render::default());
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let m = find_one(&scene, &model, &cfg).expect("ring found");

    assert!(m.angle().is_finite(), "angle must stay finite");
    assert!(m.scale().is_finite() && (m.scale() - 1.0).abs() < 0.05);
    let want = expected_position(&model, 240.0, 270.0, 0.0, 1.0);
    assert!(
        (m.position.x - want.x).abs() < 0.5 && (m.position.y - want.y).abs() < 0.5,
        "got {:?} want {want:?}",
        m.position
    );
}

/// A circle has no orientation, and its measured normals are never exactly radial, so the
/// noise in them must not pass for a rotation that throws the scale away.
#[test]
fn a_disc_keeps_the_scale_it_was_taught_at() {
    let disc = |r: f32, (cx, cy): (f32, f32), seed: u64| {
        let mut state = seed;
        Image::from_fn(160, 150, |x, y| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 33) & 0x7) as f32 - 3.5;
            let d = (x as f32 - cx).hypot(y as f32 - cy) - r;
            (40.0 + 160.0 * smoothstep(-2.0, 2.0, -d) + noise).round() as u8
        })
    };
    for r in [8.0f32, 20.0, 30.0] {
        let roi = Rect2f {
            x: 80.0 - r - 10.0,
            y: 75.0 - r - 10.0,
            width: 2.0 * r + 20.0,
            height: 2.0 * r + 20.0,
        };
        let cfg = ShapeModelConfig {
            min_contrast: Contrast::Raw(200.0),
            ..Default::default()
        };
        let model = ShapeModelBuilder::new()
            .build(disc(r, (80.0, 75.0), 1), roi, &cfg)
            .expect("disc model builds");
        let mut matcher = ShapeMatcher::new();
        for k in 0..60u8 {
            let c = (77.0 + 0.137 * f32::from(k), 78.0 - 0.073 * f32::from(k));
            let scene = disc(r, c, 2 + u64::from(k));
            for refinement in [Refinement::SingleFit, Refinement::LeastSquares] {
                let cfg = ShapeSearchConfig {
                    refinement,
                    ..Default::default()
                };
                let found = matcher.find(&scene, &model, &cfg).expect("a valid config");
                let scale = found.first().expect("disc found").scale();
                assert!(
                    r * (scale - 1.0).abs() < 0.05,
                    "{refinement:?} r={r} frame {k}: scale {scale}"
                );
            }
        }
    }
}

/// A pixel that is not finite is no edge, here as in the edge detectors: an image with nothing
/// else in it holds no part.
#[test]
fn an_image_of_nothing_finite_holds_no_part() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    for bad in [f32::NAN, f32::INFINITY] {
        let blind = Image::from_vec(200, 200, vec![bad; 200 * 200]).expect("valid image");
        for min_contrast in [Contrast::Raw(10.0), Contrast::FractionOfRange(0.01)] {
            let cfg = ShapeSearchConfig {
                min_contrast,
                min_score: None,
                ..Default::default()
            };
            let found = ShapeMatcher::new().find(&blind, &model, &cfg);
            let found = found.expect("a valid config");
            assert!(found.iter().all(|m| m.score == 0.0), "{bad}: {found:?}");
        }
        let floor = ShapeSearchConfig::default();
        assert_eq!(ShapeMatcher::new().find(&blind, &model, &floor), Ok(vec![]));
    }
}

/// One saturated `f32` pixel costs the points around it, as a NaN pixel does.
#[test]
fn an_infinite_pixel_does_no_more_harm_than_a_nan() {
    let render = |cx: f32, cy: f32| {
        Image::from_fn(220, 210, |x, y| {
            let p = (x as f32 - cx, y as f32 - cy);
            0.2 + 0.6 * smoothstep(-1.0, 1.0, -sdf_bracket(p))
        })
    };
    let roi = Rect2f {
        x: 25.0,
        y: 20.0,
        width: 170.0,
        height: 170.0,
    };
    for contrast in [Contrast::Raw(0.05), Contrast::FractionOfRange(0.005)] {
        let model = ShapeModelBuilder::new()
            .build(
                render(110.0, 105.0),
                roi,
                &ShapeModelConfig {
                    min_contrast: Contrast::Raw(1.0),
                    angle_range: (-0.2, 0.2),
                    ..Default::default()
                },
            )
            .expect("model builds");
        let cfg = ShapeSearchConfig {
            min_contrast: contrast,
            refinement: Refinement::LeastSquares,
            ..Default::default()
        };
        let clear = render(112.3, 103.6);
        let mut matcher = ShapeMatcher::new();
        for y in (30..180).step_by(15) {
            for x in (40..190).step_by(15) {
                let mut found = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(|bad| {
                    let mut scene = clear.clone();
                    scene.data_mut()[y * 220 + x] = bad;
                    matcher.find(&scene, &model, &cfg).expect("a valid config")
                });
                assert_eq!(found[0].len(), 1, "NaN at ({x}, {y}), {contrast:?}");
                let nan = found[0].remove(0);
                for m in &found[1..] {
                    assert_eq!(
                        m.as_slice(),
                        std::slice::from_ref(&nan),
                        "at ({x}, {y}), {contrast:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn t16_a_contour_model_agrees_with_an_image_model() {
    // Same geometry, two very different construction paths.
    let image_model = build_bracket_model(&ShapeModelConfig::default());

    // Sample the bracket outline analytically, walking the SDF's zero set.
    let mut pts = Vec::new();
    let n = 400;
    for i in 0..n {
        let t = i as f32 / n as f32 * core::f32::consts::TAU;
        // Ray-march outward from the centroid until the SDF crosses zero.
        let (sn, cs) = t.sin_cos();
        let mut r = 1.0f32;
        let mut prev = sdf_bracket((-30.0 + cs, -30.0 + sn));
        while r < 200.0 {
            let v = sdf_bracket((-30.0 + r * cs, -30.0 + r * sn));
            if prev < 0.0 && v >= 0.0 {
                break;
            }
            prev = v;
            r += 0.25;
        }
        pts.push(Point2f::new(256.0 - 30.0 + r * cs, 256.0 - 30.0 + r * sn));
    }
    let contour_model = ShapeModel::from_polylines(
        &[Polyline2f { points: pts }],
        ContourOrientation::Outward,
        &ShapeModelConfig {
            polarity: Polarity::IgnoreLocal,
            ..Default::default()
        },
    )
    .expect("contour model builds");

    let scene = bracket_at(260.0, 240.0, 0.3, 1.0);
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        min_score: Some(0.4),
        ..Default::default()
    };
    let a = find_one(&scene, &image_model, &cfg).expect("image model finds it");
    let b = find_one(&scene, &contour_model, &cfg).expect("contour model finds it");

    // Both report where their own origin landed, and the two origins differ,
    // so compare where each maps the same reference-image point.
    let probe = nalgebra::Point2::new(256.0f32, 256.0);
    let pa = a.pose * probe;
    let pb = b.pose * probe;
    assert!(
        (pa.x - pb.x).abs() < 1.5 && (pa.y - pb.y).abs() < 1.5,
        "image model maps to {pa}, contour model to {pb}"
    );
    let da = wrap_angle(a.angle() - b.angle()).abs().to_degrees();
    assert!(da < 1.5, "angle disagreement {da:.2} deg");
}

#[test]
fn t3_uniform_scale_is_recovered() {
    let cfg = ShapeModelConfig {
        scale_range: (0.7, 1.4),
        ..Default::default()
    };
    let model = build_bracket_model(&cfg);
    let search = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        min_score: Some(0.4),
        ..Default::default()
    };

    for &s in &[0.75f32, 0.9, 1.0, 1.2, 1.35] {
        let scene = bracket_at(256.0, 256.0, 0.0, s);
        let m = find_one(&scene, &model, &search).unwrap_or_else(|| panic!("not found at s={s}"));
        let rel = (m.scale() - s).abs() / s;
        assert!(rel < 0.02, "s={s}: recovered {} (rel {rel:.4})", m.scale());
        let want = expected_position(&model, 256.0, 256.0, 0.0, s);
        assert!(
            (m.position.x - want.x).abs() < 1.0 && (m.position.y - want.y).abs() < 1.0,
            "s={s}: got {:?}, want {want:?}",
            m.position
        );
    }
}

/// Paint a background-coloured rectangle over part of the object.
fn occlude(img: &mut Image<u8>, r: Rect2f) {
    for y in (r.y as usize)..((r.y + r.height) as usize).min(H) {
        for x in (r.x as usize)..((r.x + r.width) as usize).min(W) {
            img.data_mut()[y * W + x] = 40;
        }
    }
}

#[test]
fn t5_the_score_tracks_the_visible_fraction() {
    let model = build_bracket_model(&ShapeModelConfig::default());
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
fn t6_clutter_does_not_produce_a_false_positive() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let mut scene = bracket_at(180.0, 200.0, 0.5, 1.0);

    // Bars and a disc that share edge orientations with the bracket but not its
    // shape. Drawn straight into the buffer so they have hard, high-contrast
    // edges — the least forgiving kind of clutter.
    for (x0, y0, w, h) in [(300usize, 60usize, 150usize, 20usize), (380, 300, 20, 160)] {
        for y in y0..(y0 + h) {
            for x in x0..(x0 + w) {
                scene.data_mut()[y * W + x] = 210;
            }
        }
    }
    for y in 330..430 {
        for x in 60..160 {
            let (dx, dy) = (x as f32 - 110.0, y as f32 - 380.0);
            if dx * dx + dy * dy < 45.0 * 45.0 {
                scene.data_mut()[y * W + x] = 210;
            }
        }
    }

    let cfg = ShapeSearchConfig {
        max_matches: None,
        min_score: Some(0.6),
        ..Default::default()
    };
    let out = ShapeMatcher::new()
        .find(scene.as_view(), &model, &cfg)
        .expect("a valid config");
    assert_eq!(
        out.len(),
        1,
        "clutter produced {} matches: {out:?}",
        out.len()
    );
    let want = expected_position(&model, 180.0, 200.0, 0.5, 1.0);
    assert!(
        (out[0].position.x - want.x).abs() < 1.0 && (out[0].position.y - want.y).abs() < 1.0,
        "got {:?} want {want:?}",
        out[0].position
    );
}

#[test]
fn t9_ignore_local_accepts_a_half_inverted_object() {
    // Left half of the image keeps the model's contrast, right half is
    // inverted. `Match` sees the two halves cancel; `IgnoreLocal` does not.
    let normal = bracket_at(256.0, 256.0, 0.0, 1.0);
    let inverted = render(
        &sdf_bracket,
        256.0,
        256.0,
        0.0,
        1.0,
        &Render {
            dark: 210.0,
            bright: 40.0,
        },
    );
    let mut mixed = normal.clone();
    for y in 0..H {
        for x in 256..W {
            mixed.data_mut()[y * W + x] = inverted.data()[y * W + x];
        }
    }

    let strict = build_bracket_model(&ShapeModelConfig::default());
    let lenient = build_bracket_model(&ShapeModelConfig {
        polarity: Polarity::IgnoreLocal,
        ..Default::default()
    });
    let cfg = ShapeSearchConfig {
        min_score: Some(0.2),
        tuning: ShapeSearchTuning {
            greediness: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };

    let a = find_one(&mixed, &strict, &cfg).expect("Match still finds a partial signal");
    let b = find_one(&mixed, &lenient, &cfg).expect("IgnoreLocal finds it");
    assert!(
        a.score < 0.75,
        "Match scored {:.3}, expected roughly half",
        a.score
    );
    assert!(b.score > 0.9, "IgnoreLocal scored {:.3}", b.score);
}

#[test]
fn t10_t11_two_instances_are_reported_and_duplicates_are_not() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let a = bracket_at(150.0, 150.0, 0.0, 1.0);
    let b = bracket_at(360.0, 350.0, 1.2, 1.0);
    let mut scene = a.clone();
    for i in 0..W * H {
        scene.data_mut()[i] = a.data()[i].max(b.data()[i]);
    }

    let cfg = ShapeSearchConfig {
        max_matches: None,
        min_score: Some(0.7),
        ..Default::default()
    };
    let out = ShapeMatcher::new()
        .find(scene.as_view(), &model, &cfg)
        .expect("a valid config");
    assert_eq!(out.len(), 2, "{out:?}");

    for &(cx, cy, angle) in &[(150.0f32, 150.0f32, 0.0f32), (360.0, 350.0, 1.2)] {
        let want = expected_position(&model, cx, cy, angle, 1.0);
        let hit = out.iter().any(|m| {
            (m.position.x - want.x).abs() < 1.0
                && (m.position.y - want.y).abs() < 1.0
                && wrap_angle(m.angle() - angle).abs() < 0.03
        });
        assert!(hit, "no instance at ({cx}, {cy}, {angle}): {out:?}");
    }

    // The same scene with the overlap rule tightened to zero still yields two
    // instances, because they genuinely share no model points.
    let tight = ShapeSearchConfig {
        max_overlap: 0.0,
        ..cfg.clone()
    };
    assert_eq!(
        ShapeMatcher::new()
            .find(scene.as_view(), &model, &tight)
            .expect("a valid config")
            .len(),
        2
    );
}

#[test]
fn t12_greediness_does_not_move_the_answer() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let scene = bracket_at(210.0, 290.0, -0.8, 1.0);
    let exhaustive = ShapeSearchConfig {
        tuning: ShapeSearchTuning {
            greediness: 0.0,
            ..Default::default()
        },
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    let greedy = ShapeSearchConfig {
        tuning: ShapeSearchTuning {
            greediness: 0.9,
            ..Default::default()
        },
        ..exhaustive.clone()
    };

    let a = find_one(&scene, &model, &exhaustive).expect("exhaustive finds it");
    let b = find_one(&scene, &model, &greedy).expect("greedy finds it");
    assert!((a.position.x - b.position.x).abs() < 1e-3);
    assert!((a.position.y - b.position.y).abs() < 1e-3);
    assert!((a.angle() - b.angle()).abs() < 1e-4);
    assert!((a.score - b.score).abs() < 1e-4);
}

#[test]
fn t14_subpixel_translation_is_tracked_across_the_pixel_grid() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };

    let mut errors = Vec::new();
    for k in 0..8 {
        let tx = 200.0 + k as f32 / 8.0;
        let scene = bracket_at(tx, 256.0, 0.0, 1.0);
        let m = find_one(&scene, &model, &cfg).unwrap_or_else(|| panic!("not found at tx={tx}"));
        let want = expected_position(&model, tx, 256.0, 0.0, 1.0);
        errors.push((m.position.x - want.x).abs());
    }
    let mean = errors.iter().sum::<f32>() / errors.len() as f32;
    let max = errors.iter().copied().fold(0.0f32, f32::max);
    assert!(mean < 0.06, "mean subpixel error {mean:.4} px: {errors:?}");
    assert!(max < 0.12, "max subpixel error {max:.4} px: {errors:?}");
}

#[test]
fn t20_the_score_survives_a_change_of_illumination() {
    // The measure compares gradient *directions*, so any monotonic intensity
    // change leaves it alone as long as the edges stay above the contrast floor.
    let model = build_bracket_model(&ShapeModelConfig::default());
    let cfg = ShapeSearchConfig::default();

    let normal = bracket_at(256.0, 256.0, 0.0, 1.0);
    let base = find_one(&normal, &model, &cfg).expect("found").score;

    let dimmed = render(
        &sdf_bracket,
        256.0,
        256.0,
        0.0,
        1.0,
        &Render {
            dark: 40.0 * 0.4 + 40.0,
            bright: 210.0 * 0.4 + 40.0,
        },
    );
    let m = find_one(&dimmed, &model, &cfg).expect("found under 40% contrast");
    assert!(
        base - m.score < 0.05,
        "score fell from {base:.3} to {:.3}",
        m.score
    );
}

#[test]
fn r3_fine_toothed_model_survives_the_pyramid() {
    // R3 probe: the comb's 8 px tooth pitch is 2 px at level 2 and 1 px at
    // level 3 — right at the box-mean pyramid's aliasing limit. The model
    // build drops aliased-away points level by level (that part is safe by
    // construction); the risk is the *scene* side losing the teeth so the
    // coarse score falls under the descent threshold and the object is never
    // found.
    //
    // Verdict encoded by this test: detection survives because the auto level
    // count stops where the model runs out of stable coarse points, and the
    // spine still anchors the coarse levels. If a future pyramid or model
    // change breaks this, the failure is THIS test, not a customer part.
    let reference = render(&sdf_comb, 256.0, 256.0, 0.0, 1.0, &Render::default());
    let roi = Rect2f {
        x: 180.0,
        y: 220.0,
        width: 152.0,
        height: 72.0,
    };
    let model = ShapeModelBuilder::new()
        .build(reference.as_view(), roi, &ShapeModelConfig::default())
        .expect("comb model builds");

    // The comb must yield a genuinely multi-level model for the probe to mean
    // anything.
    assert!(
        model.num_levels() >= 3,
        "comb model collapsed to {} levels — fixture no longer probes R3",
        model.num_levels()
    );

    let angle = 25f32.to_radians();
    let scene = render(&sdf_comb, 310.0, 240.0, angle, 1.0, &Render::default());
    let m = find_one(&scene, &model, &ShapeSearchConfig::default())
        .expect("R3: comb lost at coarse level — box-mean aliasing killed the descent");

    assert!(m.score > 0.8, "score {}", m.score);
    let expected = expected_position(&model, 310.0, 240.0, angle, 1.0);
    assert!(
        (m.position.x - expected.x).abs() < 0.5 && (m.position.y - expected.y).abs() < 0.5,
        "position ({}, {}) vs expected ({}, {})",
        m.position.x,
        m.position.y,
        expected.x,
        expected.y
    );
    assert!((wrap_angle(m.angle() - angle)).abs() < 0.02);
}

/// Serialization round-trip: a persisted model must find the object at the
/// identical pose and score as the original (`serde` feature).
#[cfg(feature = "serde")]
#[test]
fn a_persisted_model_matches_identically() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    let bytes = model.to_bytes().expect("serializes");
    let restored = ShapeModel::from_bytes(&bytes).expect("deserializes");

    let scene = bracket_at(300.0, 220.0, 0.6, 1.0);
    let a = find_one(&scene, &model, &ShapeSearchConfig::default()).expect("original finds");
    let b = find_one(&scene, &restored, &ShapeSearchConfig::default()).expect("restored finds");
    assert_eq!(a.score, b.score);
    assert_eq!(a.position, b.position);
    assert_eq!(a.angle(), b.angle());

    // Version gate: a document from another format version must be refused,
    // not mis-read. The encoding is opaque, so this pokes at the *only* thing
    // the format promises — that a version mismatch is an error — by finding
    // whatever version number the writer emitted and changing it.
    let text = String::from_utf8(bytes.clone()).expect("the encoding is text today");
    let needle = text
        .split_once("\"format_version\":")
        .map(|(_, tail)| {
            let n: String = tail.chars().take_while(char::is_ascii_digit).collect();
            format!("\"format_version\":{n}")
        })
        .expect("envelope carries a version");
    let bad = text.replacen(&needle, "\"format_version\":999", 1);
    assert_ne!(bad, text, "version substitution did not fire");
    assert!(ShapeModel::from_bytes(bad.as_bytes()).is_err());
    assert!(ShapeModel::from_bytes(b"{}").is_err());
    assert!(ShapeModel::from_bytes(b"not a model at all").is_err());
}

/// Format 4 added `teach_points` — the pre-decimation level-0
/// edge set `resample_at` needs. A format-3 document (no such field) must
/// still load, bit-identically for everything `resample_at` does not touch,
/// with `resample_at` itself reporting a clear error rather than resampling
/// from already-decimated (scale-1.0-shaped) points.
#[cfg(feature = "serde")]
#[test]
fn a_format_3_document_loads_without_teach_data_and_resample_at_errors() {
    let model = build_bracket_model(&ShapeModelConfig::default());
    assert!(
        model.teach_point_count() > 0,
        "a fresh build carries teach data"
    );
    let bytes = model.to_bytes().expect("serializes");

    let mut doc: serde_json::Value = serde_json::from_slice(&bytes).expect("valid json");
    doc["format_version"] = serde_json::json!(3);
    doc["model"]
        .as_object_mut()
        .expect("model is a json object")
        .remove("teach_points");
    let v3_bytes = serde_json::to_vec(&doc).expect("re-serializes");

    let restored = ShapeModel::from_bytes(&v3_bytes).expect("a format-3 document still loads");
    assert_eq!(restored.teach_point_count(), 0);
    assert!(restored.resample_at(1.2).is_err());

    let scene = bracket_at(300.0, 220.0, 0.6, 1.0);
    let a = find_one(&scene, &model, &ShapeSearchConfig::default()).expect("original finds");
    let b = find_one(&scene, &restored, &ShapeSearchConfig::default())
        .expect("restored (format-3) finds");
    assert_eq!(a.score, b.score);
    assert_eq!(a.position, b.position);
    assert_eq!(a.angle(), b.angle());
}

/// The pyramid pre-filter travels with the model, because invariant 3 says the
/// scene must be decimated with the same kernel. A model taught with
/// `Binomial121` and searched by a matcher that knows nothing about it would
/// otherwise score against a differently band-limited scene.
#[cfg(feature = "serde")]
#[test]
fn the_pyramid_kernel_survives_persistence() {
    use vm_primitives::PreSmooth;

    let cfg = ShapeModelConfig {
        tuning: vision_metrology::matching::ShapeModelTuning {
            pre_smooth: PreSmooth::Binomial121,
            ..Default::default()
        },
        ..Default::default()
    };
    let model = build_bracket_model(&cfg);
    let plain = build_bracket_model(&ShapeModelConfig::default());
    assert_ne!(model, plain, "the kernel is part of the model");

    let restored =
        ShapeModel::from_bytes(&model.to_bytes().expect("serializes")).expect("deserializes");
    assert_eq!(restored, model);

    let scene = bracket_at(300.0, 220.0, 0.6, 1.0);
    let a = find_one(&scene, &model, &ShapeSearchConfig::default()).expect("original finds");
    let b = find_one(&scene, &restored, &ShapeSearchConfig::default()).expect("restored finds");
    assert_eq!(a.score, b.score);
}

#[test]
fn search_requires_a_shared_pose_grid_even_when_the_scene_matches() {
    let model = build_bracket_model(&ShapeModelConfig {
        angle_range: (0.0, 0.1),
        ..Default::default()
    });
    let scene = bracket_at(256.0, 256.0, 0.0, 1.0);
    let mut matcher = ShapeMatcher::new();
    let mut cfg = ShapeSearchConfig {
        angle_range: Some((-0.1, 0.0)),
        scale_range: Some((0.9, 1.0)),
        ..Default::default()
    };
    // Each interval touches the model at just one endpoint.
    assert_eq!(
        matcher
            .find(&scene, &model, &cfg)
            .expect("a valid config")
            .len(),
        1
    );
    for (angle, scale) in [
        ((-0.2, -0.1), (1.0, 1.0)),
        ((0.2, 0.3), (1.0, 1.0)),
        ((0.0, 0.0), (0.8, 0.9)),
        ((0.0, 0.0), (1.1, 1.2)),
    ] {
        cfg.angle_range = Some(angle);
        cfg.scale_range = Some(scale);
        assert!(
            matcher
                .find(&scene, &model, &cfg)
                .expect("a valid config")
                .is_empty(),
            "{angle:?} {scale:?}"
        );
        assert!(!matcher.truncated());
    }
    assert_eq!(
        matcher
            .find(&scene, &model, &ShapeSearchConfig::default())
            .expect("a valid config")
            .len(),
        1
    );
}

#[test]
fn separate_proposal_and_acceptance_scores() {
    let model = build_bracket_model(&ShapeModelConfig::default());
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
    let model = build_bracket_model(&ShapeModelConfig::default());
    let scene = bracket_at(256.0, 256.0, 0.0, 1.0);
    let flat = Image::from_vec(64, 64, vec![90u8; 64 * 64]).expect("valid image");
    let with = |change: &dyn Fn(&mut ShapeSearchConfig)| {
        let mut cfg = ShapeSearchConfig::default();
        change(&mut cfg);
        cfg
    };
    let nan = f32::NAN;
    let roi = |x| Rect2f {
        x,
        y: 0.0,
        width: 64.0,
        height: 64.0,
    };
    let sized = |width, height| Rect2f {
        width,
        height,
        ..roi(0.0)
    };
    let bad: [(&str, ShapeSearchConfig); 17] = [
        ("min_score NaN", with(&|c| c.min_score = Some(nan))),
        ("min_score 1.1", with(&|c| c.min_score = Some(1.1))),
        ("min_score -0.1", with(&|c| c.min_score = Some(-0.1))),
        ("max_overlap NaN", with(&|c| c.max_overlap = nan)),
        ("max_overlap -1", with(&|c| c.max_overlap = -1.0)),
        (
            "min_contrast NaN",
            with(&|c| c.min_contrast = Contrast::Raw(nan)),
        ),
        ("angles NaN", with(&|c| c.angle_range = Some((0.0, nan)))),
        (
            "angles reversed",
            with(&|c| c.angle_range = Some((0.1, 0.0))),
        ),
        (
            "scales reversed",
            with(&|c| c.scale_range = Some((1.1, 1.0))),
        ),
        (
            "scales below 0",
            with(&|c| c.scale_range = Some((-2.0, -1.0))),
        ),
        ("scale 0", with(&|c| c.scale_range = Some((0.0, 0.0)))),
        ("roi NaN", with(&|c| c.roi = Some(roi(nan)))),
        ("roi width -1", with(&|c| c.roi = Some(sized(-1.0, 64.0)))),
        ("roi height -1", with(&|c| c.roi = Some(sized(64.0, -1.0)))),
        ("greediness NaN", with(&|c| c.tuning.greediness = nan)),
        ("angle_step NaN", with(&|c| c.tuning.angle_step = Some(nan))),
        (
            "coarse_score_factor NaN",
            with(&|c| c.tuning.coarse_score_factor = nan),
        ),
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
        with(&|c| c.roi = Some(roi(1e6))),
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
    let model = build_bracket_model(&ShapeModelConfig {
        scale_range: (0.5, 2.0),
        tuning: ShapeModelTuning {
            max_levels: NonZeroUsize::new(2),
            max_points: NonZeroUsize::new(120),
            ..Default::default()
        },
        ..Default::default()
    });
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
    let deep = build_bracket_model(&ShapeModelConfig {
        scale_range: (0.8, 1.25),
        ..Default::default()
    });
    let flat = build_bracket_model(&ShapeModelConfig {
        tuning: ShapeModelTuning {
            max_levels: NonZeroUsize::new(1),
            max_points: NonZeroUsize::new(60),
            ..Default::default()
        },
        ..Default::default()
    });
    let mut state = 7u64;
    let mut noise = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as f32 / (1u64 << 31) as f32
    };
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
    let mut find = |view: ImageView<'_, f32>, model: &ShapeModel, cfg: &ShapeSearchConfig| {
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
    for angles in [0.0, 0.01, 0.02, 0.03, 0.2] {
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
