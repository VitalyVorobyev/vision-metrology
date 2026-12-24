//! Shape models, the search for them, and the scale of a part against its model.

use vision_metrology::matching::*;
use vision_metrology::scale::*;
use vision_metrology::warp::Interp;
use vision_metrology::{Edgel, Image, Point2f, Polyline2f, Rect2f, Similarity2f, Vec2f};

use crate::relations::*;
use crate::scenes::PART;

/// The reference point: the scene's turning centre.
const ORIGIN: (f32, f32) = (52.0, 48.0);

/// A model of the part as the frame turns it, taught at the frame's base size and light.
/// The ranges are narrow: they are the caller's, not a relation. Angle 0 is a step of the
/// search on every pyramid level, so no two steps tie, and all frames start from one pose.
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
        angle_range: (-0.16, 0.16),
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
        tuning: ShapeSearchTuning {
            angle_step: Some(0.01),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Where the match puts the reference point and a point 30 px from it.
fn placed(m: &ShapeMatch, origin: Point2f, f: &Frame) -> Feature {
    Feature::at(m.pose * origin).and(m.pose * (origin + f.dir(30.0, 0.0)))
}

fn find(i: &Raster, f: &Frame, refinement: Refinement) -> Reading {
    let (model, origin) = taught(f, (1.0, 1.0));
    let found = on_any_depth!(i, |v| ShapeMatcher::new()
        .find(v, &model, &search(f, refinement))
        .expect("a valid config"));
    Reading::of(found.iter().map(|m| placed(m, origin, f)))
}

/// The points of a model taught in the image itself, with the part or half of it unmasked.
fn built(i: &Raster, f: &Frame, half: bool) -> Reading {
    let (a, b) = (f.at(22.0, 16.0), f.at(82.0, 80.0));
    let roi = Rect2f {
        x: a.x.min(b.x),
        y: a.y.min(b.y),
        width: (a.x - b.x).abs(),
        height: (a.y - b.y).abs(),
    };
    let cfg = ShapeModelConfig {
        origin: Some(f.at(ORIGIN.0, ORIGIN.1)),
        min_contrast: Contrast::Raw(f.contrast(10.0)),
        tuning: ShapeModelTuning {
            max_points: None,
            ..Default::default()
        },
        ..Default::default()
    };
    let mask = Image::from_fn(i.w, i.h, |x, y| {
        u8::from(f.unmap([x as f64, y as f64])[1] < 50.0)
    });
    let mask = mask.as_view();
    let mask = half.then_some(&mask);
    on_any_depth!(i, |v| geometry(
        ShapeModelBuilder::new().build_with_mask(v, roi, mask, &cfg)
    ))
}

/// A crop of a match, each pixel placed where the base part has it.
fn cropped(i: &Raster, f: &Frame) -> Reading {
    let rect = Rect2f {
        x: 30.0,
        y: 20.0,
        width: 32.0,
        height: 40.0,
    };
    let spec = CropSpec::new(rect, 1.0);
    let map = still_match(f).model_frame_map(&spec).expect("a valid spec");
    let values: Vec<f32> = on_any_depth!(i, |v| {
        let mut dst = vec![Default::default(); map.width() * map.height()];
        let mut mask = vec![0u8; dst.len()];
        let border = vision_metrology::BorderMode::Constant(Default::default());
        map.apply_with_mask(v, &mut dst, &mut mask, Interp::Bilinear, border)
            .expect("its size");
        let seen = dst.iter().zip(&mask).filter(|(_, m)| **m > 0);
        // The part is always seen whole, or the image is one of the tiny ones.
        seen.map(|(v, _)| vision_metrology::Pixel::to_f32(*v))
            .collect()
    });
    if values.len() < map.width() * map.height() {
        return Reading::refused("the crop leaves the image");
    }
    Reading::of(values.iter().enumerate().map(|(k, &v)| {
        let (x, y) = ((k % map.width()) as f32, (k / map.width()) as f32);
        Feature::at(f.at(30.0 + x, 20.0 + y)).with(Unit::Level, v)
    }))
}

/// A match of the base part, where a shift took it.
fn still_match(f: &Frame) -> ShapeMatch {
    let t = f.at(0.0, 0.0);
    let pose =
        Similarity2f::from_isometry(vision_metrology::Isometry2f::translation(t.x, t.y), 1.0);
    ShapeMatch::new(pose, f.at(ORIGIN.0, ORIGIN.1), 1.0, 0, 0)
}

/// The mean of the point scores is the match's score.
fn point_scores(i: &Raster, f: &Frame) -> Reading {
    let model = taught(f, (1.0, 1.0)).0;
    let still = still_match(f);
    let terms = on_any_depth!(i, |v| diagnostics::match_point_scores(
        v,
        &model,
        &still,
        Contrast::Raw(f.contrast(10.0))
    ))
    .expect("a finite pose");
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
fn scale_only(e: Result<Option<ScaleEstimate>, vision_metrology::Error>) -> Reading {
    e.map_or_else(Reading::refused, |e| {
        Reading::of(e.map(|e| Feature::default().with(Unit::Length, e.scale)))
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

/// The search and both refinements work relative to the pixel grid, so whole pixels and
/// quarter turns change only roundings: of the position, the angle and the transform that
/// places a point, four at the coordinate's size. `SingleFit` is an exception: a turned part
/// starts from another angle of the grid, and the fit stops once a step moves the outline by less
/// than 0.02 px. What the start leaves is up to 0.0036 px here, under the documented 0.01 px. At
/// another size the part is drawn on other pixels, and what limits a cell is stated in the
/// operator's documentation:
/// - `find_scale_invariant` ends with `LeastSquares`, good to 0.05 px: 0.1 px for two results.
/// - `estimate_scale_moments` compares the farthest pixels from the centre. Each is up to half
///   a pixel off, and the model's radius is 32 px: (0.5 + 2·0.5) / 32 at twice the size.
/// - `estimate_scale_logpolar` finds a peak between rows that are ln(1.15 / 0.25) / 96 = 1.6%
///   apart. Its tolerance is 0.0032 at a scale of 2, a tenth of a row: an assumption about how
///   well a peak is interpolated, not a bound derived from the method.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                                     scene  reach run                                              shift     scale   turn      gain   offset depth    stride tiny   poison
    OnImage("matching::ShapeMatcher::find",               &PART, 12, |i, f| find(i, f, Refinement::LeastSquares),       [Ulps(4), RANGE, Ulps(4), Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::ShapeMatcher (interpolated)",      &PART, 12, |i, f| find(i, f, Refinement::SingleFit),        [Ulps(4), RANGE, Px(0.004), Exact, Exact, Exact,  Exact, Exact, Exact]),
    OnImage("matching::ShapeMatcher (unrefined)",         &PART, 12, |i, f| find(i, f, Refinement::None),               [Ulps(4), RANGE, Ulps(4), Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::ShapeModelBuilder::build",         &PART, 8,  |i, f| built(i, f, false),                         [LEVELS,  RANGE, Ulps(8), Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::ShapeModelBuilder::build_with_mask", &PART, 8, |i, f| built(i, f, true),                         [LEVELS,  RANGE, Ulps(8), Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("matching::ShapeMatch::model_frame_map",      &PART, 18, cropped,                                           [Exact,   RANGE, AXES,    Exact, Exact, Exact,   Exact, Exact, BLENDED]),
    OnImage("matching::diagnostics::match_point_scores",  &PART, 12, point_scores,                                      [Ulps(2), RANGE, THINNED, Exact, Exact, Exact,   Exact, Exact, Exact]),
    OnImage("scale::estimate_scale_moments",              &PART, 14, moments,                                           [Ulps(1), Px(0.047), Ulps(1), Exact, Exact, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("scale::estimate_scale_logpolar",             &PART, 6,  logpolar,                                          [Ulps(1), Px(0.0032), Ulps(1), Exact, Exact, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("scale::find_scale_invariant",                &PART, 6,  any_scale,                                         [Ulps(4), Px(0.1), Ulps(4), Exact, Exact, U8_ONLY, Exact, Exact, U8_ONLY]),
];
const RANGE: Claim = No("the model states its range of scales: `find_scale_invariant` has none");
const THINNED: Claim = No("the points left after thinning are not the same");
const LEVELS: Claim = Ulps(4);
const AXES: Claim = No("the crop has the model's axes, and the row does not turn the model");
const BLENDED: Claim = No("a crop copies what the image holds");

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
/// Two directions in turn: edges in one direction only make no model.
fn crossed(p: &[Point2f]) -> Vec<Vec2f> {
    let along = [Vec2f::new(1.0, 0.0), Vec2f::new(0.0, 1.0)];
    along.into_iter().cycle().take(p.len()).collect()
}
fn from_points(p: &[Point2f], _unit: f32) -> Reading {
    let dirs = crossed(p);
    geometry(ShapeModel::from_directed_points(
        p,
        &dirs,
        &ShapeModelConfig::default(),
    ))
}
fn from_edgels(p: &[Point2f], _unit: f32) -> Reading {
    let edgels: Vec<Edgel> = p
        .iter()
        .zip(crossed(p))
        .map(|(&p, n)| Edgel::new(p, n, 100.0, (0, 0)))
        .collect();
    geometry(ShapeModel::from_edgels(
        &edgels,
        &ShapeModelConfig::default(),
    ))
}
fn resampled(p: &[Point2f], _unit: f32) -> Reading {
    let dirs = crossed(p);
    let model = ShapeModel::from_directed_points(p, &dirs, &ShapeModelConfig::default());
    geometry(model.and_then(|m| m.resample_at(1.0)))
}

/// A model keeps its points relative to its origin: each is rounded there and back.
#[rustfmt::skip]
pub const MODELS: &[OnPoints] = &[
    //        operator                                       points   run             shift    unit    size    turn     reverse  poison
    OnPoints("matching::ShapeModel::from_polylines",         outline, from_polylines, [Ulps(2), PIXELS, PIXELS, Ulps(2), Ulps(2), Exact]),
    OnPoints("matching::ShapeModel::from_directed_points",   outline, from_points,    [Ulps(2), PIXELS, PIXELS, Ulps(2), Ulps(2), Exact]),
    OnPoints("matching::ShapeModel::from_edgels",            outline, from_edgels,    [Ulps(2), PIXELS, PIXELS, Ulps(2), Ulps(2), Exact]),
    OnPoints("matching::ShapeModel::resample_at",            outline, resampled,      [GRID,    PIXELS, PIXELS, GRID,    GRID,    Exact]),
];
const PIXELS: Claim = No("a model is in pixels: how many levels it gets depends on its size");
const GRID: Claim = No("resampling keeps one point per cell of a grid about the origin");

#[test]
fn the_table_holds() {
    image_table(TABLE);
    point_table(MODELS);
}

/// An infinite end of a model's range is no limit. A search that cuts it to a finite one finds
/// the part, and a search that is left without a smallest angle or a largest scale finds none.
#[test]
fn a_model_may_have_open_ranges() {
    const INF: f32 = f32::INFINITY;
    let image = PART.render(&STILL, PART.w, PART.h);
    let roi = Rect2f {
        x: 8.0,
        y: 8.0,
        width: 88.0,
        height: 80.0,
    };
    let near = (Some((-0.1, 0.1)), Some((0.95, 1.05)));
    for (angle_range, scale_range, open_finds) in [
        ((-INF, INF), (1.0, 1.0), false),
        ((-INF, 0.0), (1.0, 1.0), false),
        // One turn from its smallest angle.
        ((0.0, INF), (1.0, 1.0), true),
        ((0.0, 0.0), (1.0, INF), false),
        ((INF, INF), (1.0, 1.0), false),
        ((0.0, 0.0), (INF, INF), false),
    ] {
        let cfg = ShapeModelConfig {
            angle_range,
            scale_range,
            ..Default::default()
        };
        let model = ShapeModelBuilder::new()
            .build(&image, roi, &cfg)
            .expect("an open range");
        let find = |angle_range, scale_range, step| {
            let cfg = ShapeSearchConfig {
                angle_range,
                scale_range,
                tuning: ShapeSearchTuning {
                    angle_step: step,
                    scale_step: step,
                    ..Default::default()
                },
                ..Default::default()
            };
            ShapeMatcher::new()
                .find(&image, &model, &cfg)
                .map(|found| found.len())
        };
        let case = format!("angles {angle_range:?}, scales {scale_range:?}");
        // Without a smallest angle or a largest scale there is no grid to search, and only a
        // search range makes one.
        let open = find(None, None, None);
        if open_finds {
            assert_eq!(open, Ok(1), "{case}");
        } else {
            let refused = matches!(open, Err(vision_metrology::Error::InvalidConfig(_)));
            assert!(refused, "{case}: {open:?}");
        }
        let overlap = angle_range.0 < INF && scale_range.0 < INF;
        assert_eq!(
            find(near.0, near.1, None),
            Ok(usize::from(overlap)),
            "{case}, cut"
        );
        // An infinite step takes the ends of a range, and the only value of a single one.
        let single = (Some((0.0, 0.0)), Some((1.0, 1.0)));
        assert_eq!(
            find(single.0, single.1, Some(INF)),
            Ok(usize::from(overlap)),
            "{case}, one pose"
        );
    }
    let nan = |angle_range, scale_range| {
        let cfg = ShapeModelConfig {
            angle_range,
            scale_range,
            ..Default::default()
        };
        ShapeModelBuilder::new().build(&image, roi, &cfg).err()
    };
    for ends in [(f32::NAN, 1.0), (1.0, f32::NAN), (f32::NAN, f32::NAN)] {
        for error in [nan(ends, (1.0, 1.0)), nan((0.0, 0.0), ends)] {
            assert!(
                matches!(error, Some(vision_metrology::Error::InvalidConfig(_))),
                "{ends:?}: {error:?}"
            );
        }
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
    for refinement in [Refinement::SingleFit, Refinement::LeastSquares] {
        for scale in [0.94f32, 0.97, 1.0, 1.03, 1.06] {
            let cfg = ShapeSearchConfig {
                tuning: ShapeSearchTuning::default(),
                ..search(&STILL, refinement)
            };
            let found = ShapeMatcher::new()
                .find(disc(25.0 * scale), &model, &cfg)
                .expect("a valid config");
            let got = found.first().expect("a disc").scale();
            // On the radius, as documented: 0.3 px for the quadratic, 0.05 px for the edges.
            let tol = if refinement == Refinement::SingleFit {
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
            min_score: Some(0.4),
            ..search(&f, Refinement::LeastSquares)
        };
        let found = ShapeMatcher::new()
            .find(&image, &model, &cfg)
            .expect("a valid config");
        let m = found.first().expect("two thirds of a part");
        let off = (m.pose * origin - f.at(ORIGIN.0, ORIGIN.1)).norm();
        assert!(off < 0.1, "moved by ({dx}, {dy}): {off} px off");
    }
}

fn found_with(cfg: ShapeSearchConfig) -> Reading {
    // A range of scales, or the scale settings are not read.
    let (model, origin) = taught(&STILL, (0.95, 1.05));
    let found = ShapeMatcher::new().find(PART.render(&STILL, PART.w, PART.h), &model, &cfg);
    found.map_or_else(Reading::refused, |found| {
        Reading::of(found.iter().map(|m| placed(m, origin, &STILL)))
    })
}
fn tuned(tuning: ShapeSearchTuning) -> Reading {
    found_with(ShapeSearchConfig {
        tuning,
        ..Default::default()
    })
}
/// Five bars, 16 px apart: a pose one bar further on lies on four of them.
fn bars(max_overlap: f32) -> Reading {
    let image = Image::from_fn(240, 130, |x, y| {
        let inside = (80..160).contains(&x) && (35..95).contains(&y);
        if inside && x % 16 < 8 { 120u8 } else { 20 }
    });
    let roi = Rect2f {
        x: 74.0,
        y: 29.0,
        width: 84.0,
        height: 72.0,
    };
    let cfg = ShapeModelConfig {
        angle_range: (0.0, 0.0),
        ..Default::default()
    };
    let model = ShapeModelBuilder::new()
        .build(&image, roi, &cfg)
        .expect("bars");
    let cfg = ShapeSearchConfig {
        max_overlap,
        max_matches: None,
        ..Default::default()
    };
    let found = ShapeMatcher::new().find(&image, &model, &cfg);
    found.map_or_else(Reading::refused, |found| {
        Reading::of(found.iter().map(|m| Feature::at(m.position)))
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
    Setting("ShapeSearchConfig::min_score",             |v| found_with(ShapeSearchConfig { min_score: Some(v), ..Default::default() }),           [Exact, Exact, FLOOR]),
    Setting("ShapeSearchConfig::max_overlap",           bars,                                                                             [Exact, APART, Exact]),
    Setting("ShapeSearchConfig::min_contrast",          |v| found_with(ShapeSearchConfig { min_contrast: Contrast::Raw(v), ..Default::default() }), [Exact, Exact, FLOOR]),
    Setting("ShapeSearchConfig::angle_range",           |v| found_with(ShapeSearchConfig { angle_range: Some((-0.1, v)), ..Default::default() }), [Exact, WIDE, Exact]),
    Setting("ShapeSearchConfig::scale_range",           |v| found_with(ShapeSearchConfig { scale_range: Some((1.0, v)), ..Default::default() }), [Exact, WIDE, Exact]),
    Setting("ShapeSearchConfig::roi",                   |v| found_with(ShapeSearchConfig { roi: Some(Rect2f { x: 0.0, y: 0.0, width: v, height: 90.0 }), ..Default::default() }), [Exact, WIDE, Exact]),
    Setting("ShapeSearchTuning::greediness",            |v| tuned(ShapeSearchTuning { greediness: v, ..Default::default() }),               [Exact, CLAMPED, CLAMPED]),
    Setting("ShapeSearchTuning::angle_step",            |v| tuned(ShapeSearchTuning { angle_step: Some(v), ..Default::default() }),         [Exact, ONE_STEP, DERIVED]),
    Setting("ShapeSearchTuning::scale_step",            |v| tuned(ShapeSearchTuning { scale_step: Some(v), ..Default::default() }),         [Exact, ONE_STEP, DERIVED]),
    Setting("ShapeSearchTuning::coarse_score_factor",   |v| tuned(ShapeSearchTuning { coarse_score_factor: v, ..Default::default() }),      [Exact, Exact, FLOOR]),
    Setting("match_point_scores min_contrast",          scored_at,                                                                        [Exact, NOTHING, FLOOR]),
    Setting("ShapeModelConfig::min_contrast",           |v| built_with(ShapeModelConfig { min_contrast: Contrast::Raw(v), ..Default::default() }), [Exact, Exact, FLOOR]),
    Setting("ShapeModelConfig::origin",                 |v| built_with(ShapeModelConfig { origin: Some(Point2f::new(v, 3.0)), ..Default::default() }), [Exact, Exact, No("a coordinate has a sign")]),
    Setting("ShapeModelConfig::reference_angle",        |v| built_with(ShapeModelConfig { reference_angle: v, ..Default::default() }),      [Exact, Exact, No("an angle has a sign")]),
    Setting("ShapeModelConfig::angle_range",            |v| built_with(ShapeModelConfig { angle_range: (0.0, v), ..Default::default() }),   [Exact, OPEN, Exact]),
    Setting("ShapeModelConfig::scale_range",            |v| built_with(ShapeModelConfig { scale_range: (1.0, v), ..Default::default() }),   [Exact, OPEN, Exact]),
    Setting("ShapeModel::resample_at",                  |v| geometry(taught(&STILL, (1.0, 1.0)).0.resample_at(v)),                          [Exact, Exact, Exact]),
    Setting("LogPolarScaleConfig::scale_search",        |v| with_search((0.5, v)),                                                          [Exact, Exact, Exact]),
    Setting("estimate_scale_logpolar centre",           centred,                                                                            [Exact, Exact, No("a coordinate has a sign")]),
];
const WIDE: Claim = No("cut to the model's range, or to the image");
const NOTHING: Claim = No("no edge is that strong");
const APART: Claim = No("the largest share allowed: every pose is reported, however close");
const CLAMPED: Claim = No("clamped to 0 to 1, as documented");
const OPEN: Claim = No("no limit, as documented: see `a_model_may_have_open_ranges`");
const ONE_STEP: Claim = No("one step across the range, which is what a step that wide means");
const DERIVED: Claim = No("a step that is not positive is derived from the model, as documented");
/// The point scores of the base part, whose pose the caller may spoil too.
fn scores_of(m: &ShapeMatch, min_contrast: Contrast) -> Result<Vec<f32>, vision_metrology::Error> {
    let model = taught(&STILL, (1.0, 1.0)).0;
    let scene = Raster::new(&PART.render(&STILL, PART.w, PART.h), Depth::U8, 0);
    on_any_depth!(&scene, |v| diagnostics::match_point_scores(
        v,
        &model,
        m,
        min_contrast
    ))
}

fn scored_at(min_contrast: f32) -> Reading {
    match scores_of(&still_match(&STILL), Contrast::Raw(min_contrast)) {
        Err(e) => Reading::refused(e),
        Ok(terms) => Reading::of(
            terms
                .into_iter()
                .filter(|&t| t != 0.0)
                .map(|t| Feature::default().with(Unit::Plain, t)),
        ),
    }
}

/// A pose that is not finite puts the points nowhere, which is not a score of 0.
#[test]
fn point_scores_need_a_finite_pose() {
    for bad in [f32::NAN, f32::INFINITY] {
        for (x, scale) in [(bad, 1.0), (0.0, bad)] {
            let shift = vision_metrology::Isometry2f::translation(x, 0.0);
            let m = ShapeMatch::new(
                Similarity2f::from_isometry(shift, scale),
                Point2f::new(x, 0.0),
                1.0,
                0,
                0,
            );
            let got = scores_of(&m, Contrast::Raw(10.0));
            assert!(
                matches!(got, Err(vision_metrology::Error::Degenerate(_))),
                "{x}, {scale}: {got:?}"
            );
        }
    }
}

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

/// The gate that the settings above ask about does run: by default one pose of the bars is
/// reported, and with every overlap allowed there are more.
#[test]
fn overlapping_poses_are_one_match() {
    let count = |max_overlap| bars(max_overlap).features.len();
    let default = ShapeSearchConfig::default().max_overlap;
    assert_eq!(count(default), 1);
    assert!(count(1.0) > 1);
}

/// The log-polar estimate is as good for a small model as for a large one.
#[test]
fn a_scale_is_read_at_any_size_of_the_model() {
    let at = |size: f64| {
        let f = Frame {
            scale: size,
            ..STILL
        };
        let side = |n: usize| (n as f64 * size) as usize;
        let image = Raster::new(&PART.render(&f, side(PART.w), side(PART.h)), Depth::U8, 0);
        (image, f.at(ORIGIN.0, ORIGIN.1))
    };
    let mut report = Report::default();
    for size in [0.4, 0.6, 0.9, 1.5, 4.0, 9.0] {
        let (image, origin) = at(size);
        let cfg = ShapeModelConfig {
            origin: Some(origin),
            ..Default::default()
        };
        let whole = Rect2f {
            x: 0.0,
            y: 0.0,
            width: image.w as f32,
            height: image.h as f32,
        };
        let model = ShapeModelBuilder::new()
            .build(image.u8(), whole, &cfg)
            .expect("a part with edges");
        let radius = model.level_info(0).expect("a level").radius;
        for scale in [0.7, 1.0, 1.4] {
            let (scene, centre) = at(size * scale);
            let cfg = LogPolarScaleConfig::default();
            let got = estimate_scale_logpolar(&model, scene.u8(), centre, &cfg)
                .expect("a valid config")
                .expect("edges")
                .scale;
            // Assumed, not derived: a tenth of a row, and an edge found to 0.1 px in each image.
            let tol = 0.0016 + 0.2 / f64::from(radius);
            let off = f64::from(got) / scale - 1.0;
            let case = format!("radius {radius}, scale {scale}");
            let result = if off.abs() <= tol {
                Ok(())
            } else {
                Err(format!("read {got}: {off:.4} off, allowed {tol:.4}"))
            };
            report.note("estimate_scale_logpolar", &case, result);
        }
    }
    report.finish();
}

#[test]
fn bad_settings() {
    settings(SETTINGS);
}
