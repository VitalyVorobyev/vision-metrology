//! Shape models, the search for them, and the scale of a part against its model.

use vision_metrology::matching::*;
use vision_metrology::scale::*;
use vision_metrology::{Image, Point2f, Polyline2f, Rect2f, Similarity2f, Vec2f};

use crate::relations::*;
use crate::scenes::PART;

/// The reference point: the scene's turning centre.
const ORIGIN: (f32, f32) = (52.0, 48.0);

/// A model of the part as the frame turns it, taught at the frame's base size and light.
/// The search ranges are narrow: they are the caller's, not a relation.
fn taught(f: &Frame, scales: (f32, f32)) -> (ShapeModel, Point2f) {
    let turned = f.turn != Turn::None;
    let (w, h) = if turned {
        (PART.h, PART.w)
    } else {
        (PART.w, PART.h)
    };
    let shift = if f.turn == Turn::Quarter {
        [PART.h as f64 - 1.0, 0.0]
    } else {
        [0.0, 0.0]
    };
    let base = Frame {
        turn: f.turn,
        shift,
        ..STILL
    };
    let image = Raster::new(&PART.render(&base, w, h), Depth::U8, 0);
    let origin = base.at(ORIGIN.0, ORIGIN.1);
    let cfg = ShapeModelConfig {
        origin: Some(origin),
        angle_range: (-0.2, 0.2),
        scale_range: scales,
        ..Default::default()
    };
    let roi = Rect2f {
        x: 8.0,
        y: 8.0,
        width: w as f32 - 16.0,
        height: h as f32 - 16.0,
    };
    (
        ShapeModelBuilder::new()
            .build(image.u8(), roi, &cfg)
            .expect("a part with edges"),
        origin,
    )
}

fn search(f: &Frame, refinement: Refinement) -> ShapeSearchConfig {
    ShapeSearchConfig {
        min_contrast: Contrast::Raw(f.contrast(10.0)),
        refinement,
        ..Default::default()
    }
}

/// Where the match puts the reference point and a point 30 px from it.
fn placed(m: &ShapeMatch, origin: Point2f, f: &Frame) -> Feature {
    Feature::at(m.pose * origin).and(m.pose * (origin + f.dir(30.0, 0.0)))
}

fn find(i: &Raster, f: &Frame, refinement: Refinement) -> Reading {
    let (model, origin) = taught(f, (1.0, 1.0));
    let found = on_any_depth!(i, |v| ShapeMatcher::new().find(
        v,
        &model,
        &search(f, refinement)
    ));
    Reading::of(found.iter().map(|m| placed(m, origin, f)))
}

/// The mean of the point scores is the match's score.
fn point_scores(i: &Raster, f: &Frame) -> Reading {
    let (model, origin) = taught(f, (1.0, 1.0));
    let still = ShapeMatch {
        pose: Similarity2f::from_isometry(
            vision_metrology::Isometry2f::translation(f.at(0.0, 0.0).x, f.at(0.0, 0.0).y),
            1.0,
        ),
        position: f.at(ORIGIN.0, ORIGIN.1),
        score: 1.0,
        support: 0,
        level: 0,
    };
    let _ = origin;
    let terms = on_any_depth!(i, |v| diagnostics::match_point_scores(
        v,
        &model,
        &still,
        Contrast::Raw(f.contrast(10.0))
    ));
    let points = model.model_geometry(0);
    Reading::of(
        points
            .iter()
            .zip(terms)
            .map(|(&(p, _), t)| Feature::at(still.pose * p).with(Unit::Plain, t))
            .filter(|_| i.w > 64),
    )
}

/// The scale is a length: a scene drawn at twice the size reads twice as much.
fn scale_only(e: Result<ScaleEstimate, vision_metrology::Error>) -> Reading {
    e.map_or_else(Reading::refused, |e| {
        Reading::of([Feature::default().with(Unit::Length, e.scale)])
    })
}
fn moments(i: &Raster, f: &Frame) -> Reading {
    let c = f.at(ORIGIN.0, ORIGIN.1);
    let (r, w, h) = (f.len(40.0), i.w as f32, i.h as f32);
    let (x, y) = ((c.x - r).max(0.0), (c.y - r).max(0.0));
    let roi = Rect2f {
        x,
        y,
        width: (c.x + r).min(w) - x,
        height: (c.y + r).min(h) - y,
    };
    scale_only(estimate_scale_moments(
        &taught(f, (1.0, 1.0)).0,
        i.u8(),
        roi,
        &MomentScaleConfig {
            polarity: BlobPolarity::BrightOnDark,
            ..Default::default()
        },
    ))
}
fn logpolar(i: &Raster, f: &Frame) -> Reading {
    let c = f.at(ORIGIN.0, ORIGIN.1);
    scale_only(estimate_scale_logpolar(
        &taught(f, (1.0, 1.0)).0,
        i.u8(),
        c,
        &LogPolarScaleConfig::default(),
    ))
}
fn any_scale(i: &Raster, f: &Frame) -> Reading {
    let (model, origin) = taught(f, (1.0, 1.0));
    let cfg = ScaleInvariantConfig {
        search: search(f, Refinement::LeastSquares),
        ..Default::default()
    };
    let hint = ScaleHint::Center(f.at(ORIGIN.0, ORIGIN.1));
    find_scale_invariant(&model, i.u8(), hint, &cfg).map_or_else(Reading::refused, |all| {
        Reading::of(all.iter().map(|m| placed(m, origin, f)))
    })
}

#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                                     scene  reach run                                              shift     scale   turn      gain   offset depth    stride tiny   poison
    OnImage("matching::ShapeMatcher::find",               &PART, 12, |i, f| find(i, f, Refinement::LeastSquares),       [Px(0.05), RANGE, Px(0.05), Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::ShapeMatcher (interpolated)",      &PART, 12, |i, f| find(i, f, Refinement::Interpolate),        [Px(0.3),  RANGE, Px(0.3),  Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::ShapeModelBuilder::build",         &PART, 12, |i, f| find(i, f, Refinement::None),               [Px(1.0),  RANGE, Px(1.0),  Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::diagnostics::match_point_scores",  &PART, 12, point_scores,                                      [Ulps(2),  RANGE, THINNED,  Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("scale::estimate_scale_moments",              &PART, 14, moments,                                           [Ulps(1),  Px(0.03), Px(0.03), Exact, Exact, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("scale::estimate_scale_logpolar",             &PART, 6,  logpolar,                                          [Ulps(1),  Px(0.03), Px(0.03), Exact, Exact, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("scale::find_scale_invariant",                &PART, 6,  any_scale,                                         [Px(0.05), Px(0.5), Px(0.05), Exact, Exact, U8_ONLY, Exact, Exact, U8_ONLY]),
];
const RANGE: Claim = No("the model states its range of scales: `find_scale_invariant` has none");
const THINNED: Claim = No("the points left after thinning are not the same");

/// The part's outline as a polygon with a point per pixel or so.
fn outline() -> Vec<Point2f> {
    let corners = [
        (0.0, 0.0),
        (60.0, 0.0),
        (60.0, 24.0),
        (24.0, 24.0),
        (24.0, 70.0),
        (0.0, 70.0),
    ];
    let sides = (0..6).flat_map(|i| {
        let (a, b): ((f32, f32), (f32, f32)) = (corners[i], corners[(i + 1) % 6]);
        let n = (b.0 - a.0).hypot(b.1 - a.1) as usize;
        (0..n)
            .map(move |k| k as f32 / n as f32)
            .map(move |t| Point2f::new(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t))
    });
    sides.collect()
}

fn geometry(model: Result<ShapeModel, vision_metrology::Error>) -> Reading {
    model.map_or_else(Reading::refused, |m| {
        Reading::of(m.model_geometry(0).iter().map(|&(p, _)| Feature::at(p)))
    })
}
fn from_polylines(p: &[Point2f], _unit: f32) -> Reading {
    geometry(ShapeModel::from_polylines(
        &[Polyline2f { points: p.to_vec() }],
        ContourOrientation::Outward,
        &ShapeModelConfig::default(),
    ))
}
fn from_points(p: &[Point2f], _unit: f32) -> Reading {
    let dirs = vec![Vec2f::new(1.0, 0.0); p.len()];
    geometry(ShapeModel::from_directed_points(
        p,
        &dirs,
        &ShapeModelConfig::default(),
    ))
}
fn resampled(p: &[Point2f], _unit: f32) -> Reading {
    let dirs = vec![Vec2f::new(1.0, 0.0); p.len()];
    let model = ShapeModel::from_directed_points(p, &dirs, &ShapeModelConfig::default());
    geometry(model.and_then(|m| m.resample_at(1.0)))
}

/// A model keeps its points relative to its origin: each is rounded there and back.
#[rustfmt::skip]
pub const MODELS: &[OnPoints] = &[
    //        operator                                       points   run             shift    unit    size    turn     reverse  poison
    OnPoints("matching::ShapeModel::from_polylines",         outline, from_polylines, [Ulps(2), PIXELS, PIXELS, Ulps(2), Ulps(2), ALL_NAN]),
    OnPoints("matching::ShapeModel::from_directed_points",   outline, from_points,    [Ulps(2), PIXELS, PIXELS, Ulps(2), Ulps(2), ALL_NAN]),
    OnPoints("matching::ShapeModel::resample_at",            outline, resampled,      [GRID,    PIXELS, PIXELS, GRID,    GRID,    ALL_NAN]),
];
const PIXELS: Claim = No("a model is in pixels: how many levels it gets depends on its size");
const ALL_NAN: Claim = Defect("one point that is not finite makes every point of the model NaN");
const GRID: Claim = No("resampling keeps one point per cell of a grid about the origin");

#[test]
fn the_table_holds() {
    image_table(TABLE);
    point_table(MODELS);
}

#[test]
#[ignore = "defect: one NaN or infinite point makes every point of the model NaN, and the model is Ok"]
fn models_of_points_that_are_not_finite() {
    for op in MODELS {
        point_defect(MODELS, op.0, P::Poison, Exact);
    }
}

/// A disc says nothing about its rotation, and everything about its size.
#[test]
fn a_disc_keeps_its_scale() {
    let disc = |r: f32| {
        Image::from_fn(120, 120, |x, y| {
            let d = (x as f32 - 60.0).hypot(y as f32 - 60.0) - r;
            (120.0 - 100.0 * (d / 2.4 + 0.5).clamp(0.0, 1.0)).round() as u8
        })
    };
    let cfg = ShapeModelConfig {
        angle_range: (-0.2, 0.2),
        scale_range: (0.9, 1.1),
        ..Default::default()
    };
    let roi = Rect2f {
        x: 20.0,
        y: 20.0,
        width: 80.0,
        height: 80.0,
    };
    let model = ShapeModelBuilder::new()
        .build(disc(25.0), roi, &cfg)
        .expect("a circle");
    for refinement in [Refinement::Interpolate, Refinement::LeastSquares] {
        for scale in [0.94f32, 0.97, 1.0, 1.03, 1.06] {
            let found =
                ShapeMatcher::new().find(disc(25.0 * scale), &model, &search(&STILL, refinement));
            let got = found.first().expect("a disc").scale();
            // 0.3 px on the radius for the quadratic, 0.05 for the edges.
            let tol = if refinement == Refinement::Interpolate {
                0.3 / 25.0
            } else {
                0.05 / 25.0
            };
            assert!(
                (got - scale).abs() < tol,
                "{refinement:?}: {got} instead of {scale}"
            );
        }
    }
}

/// The covered side of a part does not pull the pose: the edges in sight are where they were.
#[test]
fn a_partly_covered_part_stays_in_place() {
    let (model, origin) = taught(&STILL, (1.0, 1.0));
    for (dx, dy) in [(0.0, 0.0), (0.4, 0.3), (-0.3, 0.45)] {
        let f = Frame {
            shift: [dx, dy],
            ..STILL
        };
        let mut image = PART.render(&f, PART.w, PART.h);
        for (k, v) in image.data_mut().iter_mut().enumerate() {
            if k / PART.w > 64 {
                *v = 20.0;
            }
        }
        let cfg = ShapeSearchConfig {
            min_score: 0.4,
            ..search(&f, Refinement::LeastSquares)
        };
        let found = ShapeMatcher::new().find(&image, &model, &cfg);
        let m = found.first().expect("two thirds of a part");
        let off = (m.pose * origin - f.at(ORIGIN.0, ORIGIN.1)).norm();
        assert!(off < 0.1, "moved by ({dx}, {dy}): {off} px off");
    }
}

fn found_with(cfg: ShapeSearchConfig) -> Reading {
    // A range of scales, or the scale settings are not read.
    let (model, origin) = taught(&STILL, (0.95, 1.05));
    let found = ShapeMatcher::new().find(PART.render(&STILL, PART.w, PART.h), &model, &cfg);
    Reading::of(found.iter().map(|m| placed(m, origin, &STILL)))
}
fn tuned(tuning: ShapeSearchTuning) -> Reading {
    found_with(ShapeSearchConfig {
        tuning,
        ..Default::default()
    })
}
fn built_with(cfg: ShapeModelConfig) -> Reading {
    let roi = Rect2f {
        x: 8.0,
        y: 8.0,
        width: 88.0,
        height: 80.0,
    };
    geometry(ShapeModelBuilder::new().build(PART.render(&STILL, PART.w, PART.h), roi, &cfg))
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                                    run                                                                               NaN    +inf   −1
    Setting("ShapeSearchConfig::min_score",             |v| found_with(ShapeSearchConfig { min_score: v, ..Default::default() }),           [Exact, Exact, FLOOR]),
    Setting("ShapeSearchConfig::max_overlap",           |v| found_with(ShapeSearchConfig { max_overlap: v, ..Default::default() }),         [ONE, ONE, ONE]),
    Setting("ShapeSearchConfig::min_contrast",          |v| found_with(ShapeSearchConfig { min_contrast: Contrast::Raw(v), ..Default::default() }), [Exact, Exact, FLOOR]),
    Setting("ShapeSearchConfig::angle_range",           |v| found_with(ShapeSearchConfig { angle_range: Some((-0.1, v)), ..Default::default() }), [Exact, WIDE, Exact]),
    Setting("ShapeSearchConfig::scale_range",           |v| found_with(ShapeSearchConfig { scale_range: Some((1.0, v)), ..Default::default() }), [Exact, WIDE, Exact]),
    Setting("ShapeSearchConfig::roi",                   |v| found_with(ShapeSearchConfig { roi: Some(Rect2f { x: 0.0, y: 0.0, width: v, height: 90.0 }), ..Default::default() }), [Exact, WIDE, Exact]),
    Setting("ShapeSearchTuning::greediness",            |v| tuned(ShapeSearchTuning { greediness: v, ..Default::default() }),               [EFFORT, EFFORT, EFFORT]),
    Setting("ShapeSearchTuning::angle_step",            |v| tuned(ShapeSearchTuning { angle_step: Some(v), ..Default::default() }),         [EFFORT, Exact, EFFORT]),
    Setting("ShapeSearchTuning::scale_step",            |v| tuned(ShapeSearchTuning { scale_step: Some(v), ..Default::default() }),         [EFFORT, OVERFLOW, EFFORT]),
    Setting("ShapeSearchTuning::coarse_score_factor",   |v| tuned(ShapeSearchTuning { coarse_score_factor: v, ..Default::default() }),      [Exact, Exact, FLOOR]),
    Setting("ShapeModelConfig::min_contrast",           |v| built_with(ShapeModelConfig { min_contrast: Contrast::Raw(v), ..Default::default() }), [GATE, Exact, FLOOR]),
    Setting("ShapeModelConfig::origin",                 |v| built_with(ShapeModelConfig { origin: Some(Point2f::new(v, 3.0)), ..Default::default() }), [LOST, LOST, No("a coordinate has a sign")]),
    Setting("ShapeModelConfig::reference_angle",        |v| built_with(ShapeModelConfig { reference_angle: v, ..Default::default() }),      [LOST, LOST, No("an angle has a sign")]),
    Setting("ShapeModelConfig::angle_range",            |v| built_with(ShapeModelConfig { angle_range: (0.0, v), ..Default::default() }),   [ENDLESS, ENDLESS, Exact]),
    Setting("ShapeModelConfig::scale_range",            |v| built_with(ShapeModelConfig { scale_range: (1.0, v), ..Default::default() }),   [Exact, ENDLESS, Exact]),
    Setting("ShapeModel::resample_at",                  |v| geometry(taught(&STILL, (1.0, 1.0)).0.resample_at(v)),                          [Exact, Exact, Exact]),
    Setting("LogPolarScaleConfig::scale_search",        |v| with_search((0.5, v)),                                                          [Exact, Exact, Exact]),
    Setting("estimate_scale_logpolar centre",           centred,                                                                            [Exact, Exact, No("a coordinate has a sign")]),
];
const WIDE: Claim = No("cut to the model's range, or to the image");
const ONE: Claim = No("one match has nothing to overlap");
const EFFORT: Claim =
    No("search effort: a value that makes no sense falls back to a slower search");
const OVERFLOW: Claim = Defect("the number of steps overflows: a panic in a debug build");
const GATE: Claim = Defect("a NaN gate lets everything pass");
const LOST: Claim = Defect("the model is built, and all its points are NaN");
const ENDLESS: Claim = Defect("the model is built with a range that no search can cover");
const FLOOR: Claim = No("a floor that every edge passes");

fn with_search(scale_search: (f32, f32)) -> Reading {
    let image = Raster::new(&PART.render(&STILL, PART.w, PART.h), Depth::U8, 0);
    let cfg = LogPolarScaleConfig {
        scale_search,
        ..Default::default()
    };
    scale_only(estimate_scale_logpolar(
        &taught(&STILL, (1.0, 1.0)).0,
        image.u8(),
        Point2f::new(52.0, 48.0),
        &cfg,
    ))
}
fn centred(v: f32) -> Reading {
    let image = Raster::new(&PART.render(&STILL, PART.w, PART.h), Depth::U8, 0);
    scale_only(estimate_scale_logpolar(
        &taught(&STILL, (1.0, 1.0)).0,
        image.u8(),
        Point2f::new(v, 48.0),
        &LogPolarScaleConfig::default(),
    ))
}

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

#[test]
#[ignore = "defect: origins, angles, ranges and steps that are not finite are accepted, or panic"]
fn settings_that_are_not_finite() {
    setting_defects(SETTINGS);
}
