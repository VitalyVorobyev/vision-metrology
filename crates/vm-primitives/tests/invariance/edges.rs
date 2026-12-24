//! Edge detection along a line and in an image, gradients and profiles.

use std::num::NonZeroUsize;

use vm_primitives::edge::*;
use vm_primitives::{Image, Pixel, Point2f, Vec2f};

use crate::relations::*;
use crate::scenes::PART;

const KERNEL: Claim = No("its kernel is a number of pixels, whatever the scene's size");

/// Positions come from a sample index plus a fraction. The fraction is a quotient of
/// differences that `f32` holds to a few parts in 10⁷ of the values (13 products in the
/// kernel), so relighting and reordering move it by under 13 steps of the values divided by
/// the response's curvature: for the scene's edges, under 2⁻¹⁴ px, 8 steps at 100 px.
/// A shift adds only the rounding of the sum, once more for a point one normal further on.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                                  scene  reach run          shift    scale   turn     gain     offset   depth  stride tiny   poison
    OnImage("edge::Edge1DDetector::detect",         &PART, 5, edges_1d,       [Ulps(1), KERNEL, Exact,   Exact,   Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("edge::Edge1DDetector (central)",          &PART, 6, central_1d,     [Ulps(1), KERNEL, Exact,   Exact,   Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("edge::LevelCrossing1D::half_contrast",    &PART, 9, half_contrast,  [Ulps(1), KERNEL, Exact,   Exact,   Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("edge::DoGKernel1D",                       &PART, 5, edges_1d,       [Ulps(1), KERNEL, Exact,   Exact,   Ulps(8), Exact, Exact, Exact, Exact]),
    OnImage("edge::Edge2DDetector::detect",            &PART, 3, edgels,         [Ulps(2), KERNEL, Ulps(8), Exact,   Exact,   Exact, Exact, Exact, Exact]),
    OnImage("edge::DirectionField::build",             &PART, 2, magnitude,      [Exact,   KERNEL, Exact,   Exact,   Exact,   Exact, Exact, Exact, Exact]),
    OnImage("edge::DirectionField (directions)",       &PART, 2, directions,     [Ulps(1), KERNEL, Ulps(1), Exact,   Exact,   Exact, Exact, Exact, Exact]),
    OnImage("edge::DirectionField::begin_tiled_f32",   &PART, 2, tiled,          [Exact,   KERNEL, Exact,   Exact,   Exact,   Exact, Exact, Exact, Exact]),
    OnImage("edge::ProfileSampler::sample",            &PART, 5, profile,        [Ulps(2), KERNEL, Ulps(2), Exact,   Ulps(2), Exact, Exact, Exact, Exact]),
];

/// The row of the image that crosses the part, as its frame has it, and where sample `t` is.
fn line<P: Pixel>(
    v: &vm_primitives::ImageView<'_, P>,
    f: &Frame,
) -> (Vec<P>, impl Fn(f32) -> Point2f + use<P>) {
    let turned = f.turn != Turn::None;
    let fixed = if turned {
        f.at(0.0, 60.0).x
    } else {
        f.at(0.0, 60.0).y
    };
    let k = fixed as usize;
    let signal = if turned {
        (0..v.height())
            .filter_map(|y| v.get(k, y).copied())
            .collect()
    } else if k < v.height() {
        v.row(k).to_vec()
    } else {
        Vec::new()
    };
    (signal, move |t| {
        if turned {
            Point2f::new(fixed, t)
        } else {
            Point2f::new(t, fixed)
        }
    })
}

fn cfg_1d(f: &Frame, derivative: Derivative1D) -> Edge1DConfig {
    Edge1DConfig {
        derivative,
        pos_thresh: f.contrast(5.0),
        neg_thresh: f.contrast(5.0),
        ..Default::default()
    }
}

fn peak(p: Point2f, e: &EdgePeak) -> Feature {
    Feature::at(p).with(Unit::Contrast, e.value)
}

fn edges_1d(i: &Raster, f: &Frame) -> Reading {
    on_any_depth!(i, |v| {
        let (signal, at) = line(&v, f);
        let peaks = Edge1DDetector::new()
            .detect(&signal, &cfg_1d(f, Derivative1D::default()))
            .expect("a valid config");
        Reading::of(peaks.iter().map(|e| Feature::at(at(e.x))))
    })
}

fn central_1d(i: &Raster, f: &Frame) -> Reading {
    let radius = NonZeroUsize::new(4).expect("not zero");
    on_any_depth!(i, |v| {
        let (signal, at) = line(&v, f);
        let peaks = Edge1DDetector::new()
            .detect(
                &signal,
                &cfg_1d(f, Derivative1D::SmoothThenCentral { radius }),
            )
            .expect("a valid config");
        Reading::of(peaks.iter().map(|e| Feature::at(at(e.x))))
    })
}

/// Seeds at the detected edges, then each moved to its half-contrast crossing.
fn half_contrast(i: &Raster, f: &Frame) -> Reading {
    on_any_depth!(i, |v| {
        let (signal, at) = line(&v, f);
        let peaks = Edge1DDetector::new()
            .detect(&signal, &cfg_1d(f, Derivative1D::default()))
            .expect("a valid config");
        let signal: Vec<f32> = signal.iter().map(|&s| s.to_f32()).collect();
        let mut levels = LevelCrossing1D::new();
        let cfg = HalfContrastConfig {
            flank_near: 2.0,
            flank_far: 4.0,
            ..Default::default()
        };
        Reading::of(
            peaks
                .iter()
                .filter_map(|e| match levels.half_contrast(&signal, e.x, &cfg) {
                    Ok(LevelOutcome::Found(l)) => {
                        Some(Feature::at(at(l.x)).with(Unit::Level, l.level))
                    }
                    _ => None,
                }),
        )
    })
}

fn edgels(i: &Raster, _: &Frame) -> Reading {
    let found = on_any_depth!(i, |v| Edge2DDetector::new()
        .detect(v, &Edge2DConfig::default())
        .expect("a valid config"));
    Reading::of(found.iter().map(|e| Feature::at(e.p).and(e.p + e.n)))
}

fn field(i: &Raster, f: &Frame) -> DirectionField {
    let mut out = DirectionField::new();
    on_any_depth!(i, |v| out.build(v, SmoothKind::Binomial3, f.contrast(30.0)))
        .expect("a valid gate");
    out
}

fn magnitude(i: &Raster, f: &Frame) -> Reading {
    let field = field(i, f);
    let img =
        Image::from_vec(field.width(), field.height(), field.mag().to_vec()).expect("its own size");
    Reading::field(&img, Unit::Contrast)
}

fn directions(i: &Raster, f: &Frame) -> Reading {
    let field = field(i, f);
    let gated = (0..field.width() * field.height()).filter_map(|k| {
        let (x, y) = (k % field.width(), k / field.width());
        let (nx, ny) = field.dir_at(x, y);
        let p = Point2f::new(x as f32, y as f32);
        ((nx, ny) != (0.0, 0.0)).then(|| Feature::at(p).and(p + Vec2f::new(nx, ny)))
    });
    Reading::of(gated)
}

fn tiled(i: &Raster, f: &Frame) -> Reading {
    let img = on_any_depth!(i, |v| Image::from_fn(v.width(), v.height(), |x, y| v
        .get(x, y)
        .expect("inside")
        .to_f32()));
    let mut field = DirectionField::new();
    let mut tiles = field.begin_tiled_f32(&img, SmoothKind::Binomial3, f.contrast(30.0));
    tiles.ensure_rect(0, 0, img.width() as i32, img.height() as i32);
    let out =
        Image::from_vec(img.width(), img.height(), tiles.mag().to_vec()).expect("its own size");
    Reading::field(&out, Unit::Contrast)
}

/// Profiles across the part's outline at three places and an angle.
fn profile(i: &Raster, f: &Frame) -> Reading {
    let base = [
        ((30.0, 50.0), (0.8, 0.6)),
        ((60.0, 48.0), (0.6, -0.8)),
        ((52.0, 70.0), (0.0, 1.0)),
    ];
    let stations = base.map(|(p, n)| ProfileStation {
        p: f.at(p.0, p.1),
        n: f.dir(n.0, n.1),
    });
    let offsets = [-3.5, -1.0, 0.0, 0.25, 2.0];
    let mut out = [None; 15];
    let done = on_any_depth!(i, |v| ProfileSampler::new().sample(
        v,
        None,
        &stations,
        &offsets,
        &ProfileSamplerConfig::default(),
        &mut out
    ));
    if let Err(e) = done {
        return Reading::refused(e);
    }
    Reading::of(out.iter().enumerate().filter_map(|(k, s)| {
        let s = s.as_ref()?;
        let station = stations[k / 5];
        Some(Feature::at(station.p + station.n * offsets[k % 5]).with(Unit::Level, s.value))
    }))
}

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// An edge that runs out of the image is as strong in the border pixels as elsewhere: the
/// scene of the table is flat there, and says nothing about them.
#[test]
fn an_edge_reaches_the_border() {
    let step = |along: usize| if along < 9 { 20.0f32 } else { 120.0 };
    let columns = Image::from_fn(20, 14, |x, _| step(x));
    let rows = Image::from_fn(14, 20, |_, y| step(y));
    // As documented for a step along a row or a column.
    for (smooth, response) in [(SmoothKind::None, 16.0), (SmoothKind::Binomial3, 12.0)] {
        for (img, name) in [(&columns, "columns"), (&rows, "rows")] {
            let (w, h) = (img.width(), img.height());
            let mut full = DirectionField::new();
            full.build(img, smooth, 0.0).expect("a valid gate");
            let mut lazy = DirectionField::new();
            let mut tiles = lazy.begin_tiled_f32(img, smooth, 0.0);
            tiles.ensure_rect(0, 0, w as i32, h as i32);
            for (mag, how) in [(full.mag(), "full"), (tiles.mag(), "tiled")] {
                for y in 0..h {
                    for x in 0..w {
                        let along = if w > h { x } else { y };
                        // The same in every row, or column, and on the step the full response.
                        let same = if w > h { mag[x] } else { mag[y * w] };
                        let case = format!("{name}, {how}, {smooth:?}, ({x}, {y})");
                        assert_eq!(mag[y * w + x], same, "{case}");
                        if along == 8 || along == 9 {
                            assert_eq!(mag[y * w + x], response * 100.0, "{case}");
                        }
                    }
                }
            }
        }
    }
    for smooth in [SmoothKind::None, SmoothKind::Binomial3] {
        let cfg = Edge2DConfig {
            smooth_kind: smooth,
            ..Default::default()
        };
        for (img, turned) in [(&columns, false), (&rows, true)] {
            let found = Edge2DDetector::new()
                .detect(img, &cfg)
                .expect("a valid config");
            // One for each row but the two at the border.
            assert_eq!(found.len(), 12, "{smooth:?}");
            for e in &found {
                let along = if turned { e.p.y } else { e.p.x };
                assert_eq!(along, 8.5, "{smooth:?}: {e:?}");
            }
        }
    }
}

fn detect_with(cfg: Edge1DConfig) -> Reading {
    let signal: Vec<f32> = (0..40).map(|i| if i < 20 { 20.0 } else { 120.0 }).collect();
    Edge1DDetector::new()
        .detect(&signal, &cfg)
        .map_or_else(Reading::refused, |peaks| {
            Reading::of(peaks.iter().map(|e| peak(Point2f::new(e.x, 0.0), e)))
        })
}

fn sample_with(sigma: f32, offset: f32, n: f32) -> Reading {
    let img = PART.render(&STILL, PART.w, PART.h);
    let station = ProfileStation {
        p: Point2f::new(40.0, 40.0),
        n: Vec2f::new(n, 0.0),
    };
    let mut out = [None];
    match ProfileSampler::new().sample(
        &img,
        None,
        &[station],
        &[offset],
        &ProfileSamplerConfig { sigma },
        &mut out,
    ) {
        Err(e) => Reading::refused(e),
        Ok(()) => Reading::of(out[0].map(|s| Feature::default().with(Unit::Level, s.value))),
    }
}

/// The pixels that a direction field gives a direction.
fn gated(min_mag: f32) -> Reading {
    let img = Image::from_fn(20, 14, |x, _| if x < 9 { 20.0f32 } else { 120.0 });
    let mut field = DirectionField::new();
    match field.build(&img, SmoothKind::None, min_mag) {
        Err(e) => Reading::refused(e),
        Ok(()) => Reading::of((0..20 * 14).filter_map(|k| {
            let (x, y) = (k % 20, k / 20);
            let p = Point2f::new(x as f32, y as f32);
            (field.dir_at(x, y) != (0.0, 0.0)).then(|| Feature::at(p))
        })),
    }
}

const NO_EDGE: Claim = No("no edge is that strong");
const FLOOR: Claim = No("a floor below every response lets them all pass");

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                          run                                                                          NaN    +inf   −1
    Setting("Edge1DConfig::sigma",            |v| detect_with(Edge1DConfig { sigma: v, ..Default::default() }),            [Exact, Exact, Exact]),
    Setting("Edge1DConfig::pos_thresh",       |v| detect_with(Edge1DConfig { pos_thresh: v, neg_thresh: 1e3, ..Default::default() }), [Exact, Exact, FLOOR]),
    Setting("DirectionField min_mag",         gated,                                                                      [Exact, NO_EDGE, FLOOR]),
    Setting("ProfileSamplerConfig::sigma",    |v| sample_with(v, 0.0, 1.0),                                                [Exact, Exact, Exact]),
    Setting("ProfileSampler offset",          |v| sample_with(1.0, v, 1.0),                                                [Exact, Exact, No("an offset has a sign")]),
    Setting("ProfileStation::n",              |v| sample_with(1.0, 1.0, v),                                                [Exact, Exact, No("a direction has a sign")]),
];

#[test]
fn bad_settings() {
    settings(SETTINGS);
}
