//! Correlation matching, and the shift between two images.

use vision_metrology::corr::*;
use vision_metrology::{ImageView, Pixel, Point2f, Rect2f, Vec2f};

use crate::relations::*;
use crate::scenes::TEXTURE;

const FIXED: Claim = No("it has no scale search");

/// The window the operators look for, and how far the content moved since `before`.
const CENTRE: (f32, f32) = (48.0, 44.0);
const MOVED: (f32, f32) = (2.25, -1.5);

/// A window of `2r + 1` pixels about the content's centre.
fn window(f: &Frame, r: f32) -> Rect2f {
    let c = f.at(CENTRE.0, CENTRE.1);
    Rect2f {
        x: c.x - r,
        y: c.y - r,
        width: 2.0 * r + 1.0,
        height: 2.0 * r + 1.0,
    }
}

/// The image before the content moved, under the base light, in the pixels of `i`.
fn before(i: &Raster, f: &Frame) -> Raster {
    let d = f.dir(MOVED.0, MOVED.1);
    let still = Frame {
        shift: [f.shift[0] - f64::from(d.x), f.shift[1] - f64::from(d.y)],
        ..f.unlit()
    };
    Raster::new(&TEXTURE.render(&still, i.w, i.h), depth_of(i), 0)
}

fn depth_of(i: &Raster) -> Depth {
    match i.pixels {
        Pixels::U8(_) => Depth::U8,
        Pixels::U16(_) => Depth::U16,
        Pixels::F32(_) => Depth::F32,
    }
}

fn moved_by(f: &Frame, d: Vec2f) -> Feature {
    let c = f.at(CENTRE.0, CENTRE.1);
    Feature::at(c + d)
}

/// A displacement that found the window; any other status is a refusal.
fn shifted(f: &Frame, d: &Displacement) -> Reading {
    match d.status {
        DisplacementStatus::Accepted => Reading::of(d.shift.map(|v| moved_by(f, v))),
        refused => Reading::refused(refused),
    }
}

fn shift_of(i: &Raster, f: &Frame, refine: Refine) -> Reading {
    let cfg = DisplacementConfig {
        window: window(f, 14.0),
        search: (6, 6),
        refine,
        ..Default::default()
    };
    match displacement(before(i, f).u8(), i.u8(), &cfg) {
        Err(e) => Reading::refused(e),
        Ok(d) => shifted(f, &d),
    }
}

/// The scene content without the scene's light, in the pixels of `i`.
fn unlit(i: &Raster, f: &Frame) -> Raster {
    Raster::new(&TEXTURE.render(&f.unlit(), i.w, i.h), depth_of(i), 0)
}

fn matches(i: &Raster, f: &Frame, k: Option<usize>) -> Reading {
    let taught = unlit(i, f);
    match (&taught.pixels, &i.pixels) {
        (Pixels::U8(a), Pixels::U8(b)) => matched(taught.view(a), i.view(b), f, k),
        (Pixels::U16(a), Pixels::U16(b)) => matched(taught.view(a), i.view(b), f, k),
        (Pixels::F32(a), Pixels::F32(b)) => matched(taught.view(a), i.view(b), f, k),
        _ => unreachable!("both have one type"),
    }
}

fn matched<P: CorrPixel>(
    taught: ImageView<'_, P>,
    scene: ImageView<'_, P>,
    f: &Frame,
    k: Option<usize>,
) -> Reading {
    let cfg = CorrTemplateConfig {
        rotation: false,
        ..Default::default()
    };
    let template = match CorrTemplate::from_image(taught, window(f, 14.0), &cfg) {
        Err(e) => return Reading::refused(e),
        Ok(t) => t,
    };
    let found = match k {
        None => find(&template, scene, &CorrConfig::default()).map(|m| m.into_iter().collect()),
        Some(k) => find_topk(
            &template,
            scene,
            k,
            &CorrConfig {
                min_score: Some(0.5),
                ..Default::default()
            },
        ),
    };
    found.map_or_else(Reading::refused, |all| {
        Reading::of(all.iter().map(|m| Feature::at(m.position)))
    })
}

fn registered<P: Pixel>(before: ImageView<'_, P>, now: ImageView<'_, P>, f: &Frame) -> Reading {
    match TranslationEstimator::new().estimate(
        before,
        now,
        None,
        None,
        None,
        &TranslationConfig::default(),
    ) {
        Err(e) => Reading::refused(e),
        Ok(t) if t.status != TranslationStatus::Accepted => Reading::refused(t.status),
        Ok(t) => Reading::of(t.shift.map(|d| moved_by(f, d))),
    }
}

fn translation(i: &Raster, f: &Frame) -> Reading {
    let p = before(i, f);
    match (&p.pixels, &i.pixels) {
        (Pixels::U8(a), Pixels::U8(b)) => registered(p.view(a), i.view(b), f),
        (Pixels::U16(a), Pixels::U16(b)) => registered(p.view(a), i.view(b), f),
        (Pixels::F32(a), Pixels::F32(b)) => registered(p.view(a), i.view(b), f),
        _ => unreachable!("both have one type"),
    }
}

/// How well the image agrees with the one before it, about the content's centre.
fn agreement(i: &Raster, f: &Frame) -> Reading {
    let r = window(f, 14.0);
    let on = vision_metrology::Image::from_fn(i.w, i.h, |x, y| {
        let inside = |v: usize, from: f32, size: f32| (from..from + size).contains(&(v as f32));
        u8::from(inside(x, r.x, r.width) && inside(y, r.y, r.height))
    });
    let (a, mask) = (before(i, f), on.as_view());
    let got = match (&a.pixels, &i.pixels) {
        (Pixels::U8(p), Pixels::U8(q)) => masked_zncc(a.view(p), i.view(q), Some(&mask), None),
        (Pixels::U16(p), Pixels::U16(q)) => masked_zncc(a.view(p), i.view(q), Some(&mask), None),
        (Pixels::F32(p), Pixels::F32(q)) => masked_zncc(a.view(p), i.view(q), Some(&mask), None),
        _ => unreachable!("both have one type"),
    };
    match got {
        Err(e) => Reading::refused(e),
        Ok(m) => Reading::of(m.zncc.map(|v| {
            let centre = Feature::at(f.at(CENTRE.0, CENTRE.1));
            centre
                .with(Unit::Plain, v)
                .with(Unit::Plain, m.pixels as f64)
        })),
    }
}

/// The shift is the same to the bit, and placing it at the window rounds it once. The
/// estimator stops at an update of 0.005 px, wherever its last step came from.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                              scene     reach run                                                              shift    scale  turn     gain     offset   depth    stride tiny   poison
    OnImage("corr::displacement",                  &TEXTURE, 18, |i, f| shift_of(i, f, Refine::default()),                          [Ulps(1), FIXED, Ulps(1), Ulps(1), Ulps(1), U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("corr::displacement (peak)",           &TEXTURE, 18, |i, f| shift_of(i, f, Refine::None),                               [Ulps(1), FIXED, Ulps(1), Ulps(1), Ulps(1), U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("corr::find",                          &TEXTURE, 18, |i, f| matches(i, f, None),                                        [Ulps(1), FIXED, Ulps(1), Ulps(1), Ulps(1), Exact,   Exact, Exact, Exact]),
    OnImage("corr::find_topk",                     &TEXTURE, 18, |i, f| matches(i, f, Some(1)),                                     [Ulps(1), FIXED, Ulps(1), Ulps(1), Ulps(1), Exact,   Exact, Exact, Exact]),
    OnImage("corr::masked_zncc",                   &TEXTURE, 18, agreement,                                                         [Exact,   REDRAWN, Ulps(1), Ulps(1), Ulps(1), Exact,  Exact, Exact, Exact]),
    OnImage("corr::TranslationEstimator",          &TEXTURE, 18, translation,                                                       [WHOLE,   FIXED, Px(0.005), Ulps(1), Ulps(1), Exact,   Exact, Exact, Exact]),
];
const REDRAWN: Claim = No("it reads pixels, and the scene is drawn anew at each size");
const WHOLE: Claim = No("it registers whole images, so a larger one brings other evidence");

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// A shift points from where the content was to where it is. The table cannot tell: a shift of
/// the opposite sign turns and moves with the image as well.
#[test]
fn a_shift_is_where_the_content_went() {
    // The content moves by a quarter and half a pixel beyond whole ones, and each operator
    // interpolates its peak: none may be off by a quarter of a pixel.
    let want = Point2f::new(CENTRE.0 + MOVED.0, CENTRE.1 + MOVED.1);
    let cfg = DisplacementConfig {
        window: window(&STILL, 14.0),
        ..Default::default()
    };
    let readings = [
        ("displacement", tracked(cfg)),
        (
            "TranslationEstimator",
            estimated(TranslationConfig::default()),
        ),
    ];
    for (name, got) in readings {
        let [feature] = &got.features[..] else {
            panic!("{name}: {got:?}");
        };
        let [x, y] = feature.points[0];
        let off = (x - f64::from(want.x)).hypot(y - f64::from(want.y));
        assert!(off < 0.25, "{name}: at ({x}, {y}), not {want}");
    }
}

fn tracked(cfg: DisplacementConfig) -> Reading {
    let now = Raster::new(&TEXTURE.render(&STILL, TEXTURE.w, TEXTURE.h), Depth::U8, 0);
    displacement(before(&now, &STILL).u8(), now.u8(), &cfg)
        .map_or_else(Reading::refused, |d| shifted(&STILL, &d))
}
fn estimated(cfg: TranslationConfig) -> Reading {
    let now = Raster::new(&TEXTURE.render(&STILL, TEXTURE.w, TEXTURE.h), Depth::U8, 0);
    match TranslationEstimator::new().estimate(
        before(&now, &STILL).u8(),
        now.u8(),
        None,
        None,
        None,
        &cfg,
    ) {
        Ok(t) if t.status == TranslationStatus::Accepted => {
            Reading::of(t.shift.map(|d| moved_by(&STILL, d)))
        }
        other => Reading::refused(other),
    }
}
fn floored(v: f32) -> Reading {
    let image = Raster::new(&TEXTURE.render(&STILL, TEXTURE.w, TEXTURE.h), Depth::U8, 0);
    let cfg = CorrTemplateConfig {
        rotation: false,
        ..Default::default()
    };
    let template =
        CorrTemplate::from_image(image.u8(), window(&STILL, 14.0), &cfg).expect("textured");
    find(
        &template,
        image.u8(),
        &CorrConfig {
            min_score: Some(v),
            ..Default::default()
        },
    )
    .map_or_else(Reading::refused, |m| {
        Reading::of(m.map(|m| Feature::at(m.position)))
    })
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                            run                                                                                       NaN    +inf   −1
    Setting("DisplacementConfig::window",       |v| tracked(DisplacementConfig { window: Rect2f { width: v, ..window(&STILL, 14.0) }, ..Default::default() }), [Exact, WHOLE_ROW, Exact]),
    Setting("DisplacementConfig::min_score",    |v| tracked(DisplacementConfig { window: window(&STILL, 14.0), min_score: Some(v), ..Default::default() }), [Exact, Exact, LOWEST]),
    Setting("CorrConfig::min_score",            floored,                                                                                  [Exact, Exact, LOWEST]),
    Setting("TranslationConfig::min_score",     |v| estimated(TranslationConfig { min_score: Some(v), ..Default::default() }),                  [Exact, Exact, LOWEST]),
    Setting("TranslationConfig::min_margin",    |v| estimated(TranslationConfig { min_margin: v, ..Default::default() }),                 [Exact, Exact, Exact]),
];
const WHOLE_ROW: Claim =
    No("cut to the image, and a window as wide as the image cannot move sideways");
const LOWEST: Claim = No("the lowest correlation there is");

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

#[cfg(feature = "corr-experimental")]
#[rustfmt::skip]
const EXPERIMENTAL: &[OnImage] = &[
    //       operator                              scene     reach run                shift  scale  turn       gain     offset   depth    stride tiny   poison
    OnImage("corr::SimilarityEstimator",           &TEXTURE, 18, similarity,          [WHOLE, FIXED, Px(0.005), U8_ONLY, U8_ONLY, U8_ONLY, Exact, Exact, U8_ONLY]),
];

#[cfg(feature = "corr-experimental")]
fn similarity(i: &Raster, f: &Frame) -> Reading {
    match SimilarityEstimator::new().estimate(
        before(i, f).u8(),
        i.u8(),
        None,
        None,
        None,
        &SimilarityConfig::default(),
    ) {
        Ok(s) if s.status == TranslationStatus::Accepted => Reading::of(s.transform.map(|t| {
            let c = f.at(CENTRE.0, CENTRE.1);
            Feature::at(t * c)
        })),
        other => Reading::refused(other),
    }
}

#[cfg(feature = "corr-experimental")]
#[test]
fn the_experimental_table_holds() {
    image_table(EXPERIMENTAL);
}
