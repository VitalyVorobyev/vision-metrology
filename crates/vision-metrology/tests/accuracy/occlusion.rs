//! The matcher on a part that is partly covered, cut by the frame or crowded by other edges.
//!
//! The score only reads gradient directions, so it is flat over the whole flank of an edge.
//! These scenes tilt that plateau; the pose has to come from the edges and not from the peak.
use super::{
    BRIGHT, DARK, Lcg, Measured, SM_SIZE, expected_position, gaussian_cdf, l_shape_roi, mean_std,
    sdf_box, sdf_l_shape,
};
use vision_metrology::prelude::*;
use vm_primitives::wrap_angle;

use super::ShapeMatcher;

/// Position of the shape's own origin, and its rotation.
type Place = (f32, f32, f32);

/// A bar 80 px long and 5 px wide.
fn sdf_bar(p: (f32, f32)) -> f32 {
    sdf_box(p, (40.0, 2.5))
}

/// Grey value to draw at `(u, v)` of the shape's own frame, given the shape's grey there.
type Cover<'a> = dyn Fn(f32, f32, f32) -> f32 + 'a;

/// `sdf` at `place`, blurred by a Gaussian of `blur` px, changed by `cover`, with 2 LSB of noise.
fn draw(
    sdf: fn((f32, f32)) -> f32,
    (cx, cy, angle): Place,
    blur: f32,
    cover: impl Fn(f32, f32, f32) -> f32,
) -> Image<u8> {
    let (sn, cs) = angle.sin_cos();
    let mut rng = Lcg(0x5EED ^ u64::from(cx.to_bits()));
    Image::from_fn(SM_SIZE, SM_SIZE, |x, y| {
        let (dx, dy) = (x as f32 - cx, y as f32 - cy);
        let (u, v) = (cs * dx + sn * dy, -sn * dx + cs * dy);
        let grey = DARK + (BRIGHT - DARK) * gaussian_cdf(-sdf((u, v)) / blur);
        (cover(u, v, grey) + rng.signed(2.0))
            .round()
            .clamp(0.0, 255.0) as u8
    })
}

fn clear(_: f32, _: f32, grey: f32) -> f32 {
    grey
}

fn teach(sdf: fn((f32, f32)) -> f32, blur: f32) -> ShapeModel {
    ShapeModelBuilder::new()
        .build(
            draw(sdf, (160.0, 160.0, 0.0), blur, clear),
            l_shape_roi(),
            &ShapeModelConfig {
                min_contrast: Contrast::Raw(200.0),
                ..Default::default()
            },
        )
        .expect("model builds")
}

/// Position error in pixels, and angle error in degrees.
fn errors(
    model: &ShapeModel,
    scene: &Image<u8>,
    (cx, cy, angle): Place,
    refinement: Refinement,
) -> (f32, f32) {
    let found = ShapeMatcher::new()
        .find(
            scene,
            model,
            &ShapeSearchConfig {
                refinement,
                ..Default::default()
            },
        )
        .expect("a valid config");
    let m = found.first().expect("the visible part is over half");
    (
        (m.position - expected_position(model, cx, cy, angle)).norm(),
        wrap_angle(m.angle() - angle).abs().to_degrees(),
    )
}

/// Eight positions and rotations of the shape.
fn places() -> impl Iterator<Item = Place> {
    (0..8).map(|k| {
        let k = k as f32;
        (158.0 + 0.37 * k, 161.0 - 0.23 * k, 0.79 * k + 0.1)
    })
}

fn hidden_part_sweep(refinement: Refinement) -> Measured {
    let mut cells = Vec::new();
    for blur in [0.8f32, 1.5] {
        let model = teach(sdf_l_shape, blur);
        for hidden in [0.0f32, 5.0, 10.0, 20.0] {
            let errs: Vec<_> = places()
                .map(|place| {
                    let covered = |u, _, grey| {
                        if hidden > 0.0 && u > 35.0 - hidden {
                            DARK
                        } else {
                            grey
                        }
                    };
                    errors(
                        &model,
                        &draw(sdf_l_shape, place, blur, covered),
                        place,
                        refinement,
                    )
                    .0
                })
                .collect();
            eprintln!("{refinement:?} blur {blur} covered {hidden}: {errs:.3?}");
            cells.push(mean_std(&errs));
        }
        // The left side of the part lies this far outside the frame.
        for outside in [0.0f32, 1.0, 5.0] {
            let errs: Vec<_> = (0..8)
                .map(|k| {
                    let place = (
                        35.0 - outside + 0.03 * k as f32,
                        160.3 + 0.11 * k as f32,
                        0.0,
                    );
                    errors(
                        &model,
                        &draw(sdf_l_shape, place, blur, clear),
                        place,
                        refinement,
                    )
                    .0
                })
                .collect();
            eprintln!("{refinement:?} blur {blur} outside {outside}: {errs:.3?}");
            cells.push(mean_std(&errs));
        }
    }
    Measured::worst_of(cells.into_iter())
}

pub(crate) fn hidden_part_least_squares() -> Measured {
    hidden_part_sweep(Refinement::LeastSquares)
}

pub(crate) fn hidden_part_interpolate() -> Measured {
    hidden_part_sweep(Refinement::SingleFit)
}

/// The search for the edge must stop at the nearest one, however strong the next is.
#[test]
fn neighbouring_edges_do_not_capture_the_pose() {
    let blur = 0.8;
    let model = teach(sdf_l_shape, blur);
    // A bright line parallel to the two long outer sides, `gap` px outside them.
    let line = |gap: f32| {
        move |u: f32, v: f32, grey: f32| {
            let d = (u + 35.0 + gap).abs().min((v + 35.0 + gap).abs()) - 1.5;
            grey.max(DARK + 230.0 * gaussian_cdf(-d / blur))
        }
    };
    // A dim step of the same polarity, 5 px outside every side.
    let plinth = |u: f32, v: f32, grey: f32| {
        let outer = gaussian_cdf((5.0 - sdf_l_shape((u, v))) / blur);
        DARK + 50.0 * outer + 0.7 * (grey - DARK)
    };
    // Bright and dark squares over both arms.
    let clutter = |u: f32, v: f32, grey: f32| {
        let cell = ((u / 9.0).floor(), (v / 9.0).floor());
        match (cell.0 + 2.0 * cell.1).rem_euclid(11.0) as u8 {
            0 => 235.0,
            5 => 90.0,
            _ => grey,
        }
    };
    let covers: [(&str, Box<Cover>); 4] = [
        ("line 6 px outside", Box::new(line(6.0))),
        ("line 9 px outside", Box::new(line(9.0))),
        ("plinth", Box::new(plinth)),
        ("clutter", Box::new(clutter)),
    ];
    for (name, cover) in &covers {
        for (refinement, limit) in [
            (Refinement::SingleFit, 0.5),
            (Refinement::LeastSquares, 0.1),
        ] {
            let worst = places()
                .map(|p| errors(&model, &draw(sdf_l_shape, p, blur, cover), p, refinement).0)
                .fold(0.0, f32::max);
            eprintln!("{name} {refinement:?}: {worst:.3} px");
            assert!(worst < limit, "{name} {refinement:?}: {worst} px");
        }
    }

    // A bar 5 px wide: the opposite side is closer than the search reaches.
    let bar = teach(sdf_bar, blur);
    for polarity_blur in [0.8f32, 1.2] {
        for (cx, cy, angle) in places() {
            let place = (cx, cy, angle / 3.0);
            let scene = draw(sdf_bar, place, polarity_blur, clear);
            let (px, deg) = errors(&bar, &scene, place, Refinement::LeastSquares);
            assert!(
                px < 0.1 && deg.min(180.0 - deg) < 0.1,
                "bar at {place:?}: {px} px, {deg} deg"
            );
        }
    }
}

/// The default search has a fixed scale. Its pose comes from the edges, with their scale.
#[test]
fn the_default_pose_comes_from_the_edges() {
    let model = teach(sdf_l_shape, 0.8);
    for size in [1.0f32, 1.005, 1.01] {
        for (cx, cy, angle) in places() {
            let (sn, cs) = angle.sin_cos();
            let scene: Image<u8> = Image::from_fn(SM_SIZE, SM_SIZE, |x, y| {
                let (dx, dy) = (x as f32 - cx, y as f32 - cy);
                let (u, v) = ((cs * dx + sn * dy) / size, (-sn * dx + cs * dy) / size);
                let inside = gaussian_cdf(-sdf_l_shape((u, v)) * size / 0.8);
                (DARK + (BRIGHT - DARK) * inside).round() as u8
            });
            let found = ShapeMatcher::new()
                .find(&scene, &model, &ShapeSearchConfig::default())
                .expect("a valid config");
            let m = found.first().expect("the part is found");
            let truth = Similarity2f::new(Vec2f::new(cx, cy), angle, size)
                * Point2f::new(model.origin().x - 160.0, model.origin().y - 160.0);
            let off = (m.position - truth).norm();
            let scale = (m.scale() - size).abs();
            assert!(off < 0.04, "size {size} at ({cx}, {cy}): {off} px");
            assert!(
                scale < 0.001,
                "size {size} at ({cx}, {cy}): scale off by {scale}"
            );
        }
    }
}

/// The sides of a bar do not show where it is along its length, so a covered end can pass for a
/// smaller bar. The scale must stay near the range that was searched.
#[test]
fn a_bar_with_a_covered_end_keeps_its_scale_near_the_range() {
    let sdf = |p| sdf_box(p, (40.0, 3.0));
    // Edge blur, length covered, and grey of the cover.
    for (blur, covered, ground) in [(1.5f32, 32.0f32, 120.0f32), (2.5, 14.0, DARK)] {
        let model = teach(sdf, blur);
        let cover = |u: f32, _: f32, grey: f32| {
            grey + (ground - grey) * gaussian_cdf((u - 40.0 + covered) / blur)
        };
        for refinement in [Refinement::SingleFit, Refinement::LeastSquares] {
            let cfg = ShapeSearchConfig {
                refinement,
                ..Default::default()
            };
            let scales: Vec<f32> = (0..60)
                .map(|k| {
                    let k = k as f32;
                    let place = (155.0 + 0.17 * k, 164.0 - 0.13 * k, 0.105 * k);
                    let found = ShapeMatcher::new()
                        .find(draw(sdf, place, blur, cover), &model, &cfg)
                        .expect("a valid config");
                    found.first().expect("the bar is found").scale()
                })
                .collect();
            let worst = scales.iter().map(|s| (s - 1.0).abs()).fold(0.0, f32::max);
            eprintln!("bar blur {blur} {refinement:?}: scale off by {worst:.3}");
            assert!(worst < 0.11, "blur {blur} {refinement:?}: {worst}");
        }
    }
}
