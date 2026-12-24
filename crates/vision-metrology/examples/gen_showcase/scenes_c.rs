//! The figures of the guides on dimensions, regions, surfaces and profiles.

use anyhow::{Context, Result, ensure};
use image::{Rgb, RgbImage, imageops};
use vision_metrology::Vec3f;
use vision_metrology::fit::Fit;
use vision_metrology::laser::LaserExtractor;
use vision_metrology::metric::{LaserProfileConfig, laser_line_to_profile};
use vision_metrology::prelude::*;
use vision_metrology::profile::{
    FaceEnd, HeightGrid, HeightMap, PieceConfig, Profile, ProfileFrame, Sheet, SheetEdge, seam,
};
use vision_metrology::relate::{
    MeasuredPoint, diameter, point_line_distance, point_point_distance,
};

use crate::draw::{
    AMBER, BACKGROUND, CYAN, Figure, GREEN, HEIGHT, ROSE, WIDTH, gray_to_rgb, grid, save_asset,
};
use crate::photo::load_source;

#[path = "../common/plate.rs"]
mod plate;
#[path = "../common/scanner.rs"]
mod scanner;

const HALF: (u32, u32) = (WIDTH / 2, HEIGHT / 2);

/// Two mounting holes and one side of an Arduino board: diameters, pitch, distance to the edge.
pub fn dimensions() -> Result<()> {
    let photo = load_source("arduino_uno.png")?;
    let measure = |polarity| MeasureConfig {
        threshold: 8.0,
        select: EdgeSelect::Strongest,
        polarity,
        ..Default::default()
    };
    let fit = FitConfig {
        loss: RobustLoss::Tukey { c: 1.5 },
        ..Default::default()
    };
    let holes = [Point2f::new(829.0, 264.5), Point2f::new(832.0, 568.0)];
    let mut model = MetrologyModel::new();
    for center in holes {
        model.add(MetrologyObject {
            n_calipers: 32,
            caliper_half_len: 9.0,
            caliper_half_width: 1.5,
            measure: measure(PolaritySelect::Falling),
            fit: fit.clone(),
            ..MetrologyObject::new(MetrologyShape::Circle {
                center,
                radius: 19.0,
                arc: None,
            })
        });
    }
    let side = (Point2f::new(854.0, 584.0), Point2f::new(854.0, 396.0));
    model.add(MetrologyObject {
        n_calipers: 20,
        caliper_half_len: 9.0,
        caliper_half_width: 3.0,
        measure: measure(PolaritySelect::Any),
        fit,
        ..MetrologyObject::new(MetrologyShape::Line {
            a: side.0,
            b: side.1,
        })
    });
    let found = model
        .apply(&photo.luma, &Similarity2f::identity())
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let [
        MetrologyFit::Circle(upper),
        MetrologyFit::Circle(lower),
        MetrologyFit::Line(edge),
    ] = [&found[0].fit, &found[1].fit, &found[2].fit]
    else {
        anyhow::bail!("expected two circles and a line");
    };

    let mut fig = Figure::new(&photo.rgb, (350, 206), 1.6, 0.72, (WIDTH, HEIGHT));
    let along = edge.model.dir.normalize();
    let foot = |p: Point2f| edge.model.p + along * (p - edge.model.p).dot(&along);
    for (hole, nominal) in [(upper, holes[0]), (lower, holes[1])] {
        for i in 0..32 {
            let (sin, cos) = (i as f32 / 32.0 * std::f32::consts::TAU).sin_cos();
            let dir = Vec2f::new(cos, sin);
            fig.line(nominal + dir * 14.5, nominal + dir * 23.5, 1.2, CYAN);
        }
        fig.arc(&hole.model, 0.0, std::f32::consts::TAU, 3.0, GREEN);
    }
    for i in 0..20 {
        let at = side.0 + (side.1 - side.0) * ((i as f32 + 0.5) / 20.0);
        fig.line(
            at - Vec2f::new(4.5, 0.0),
            at + Vec2f::new(4.5, 0.0),
            1.2,
            CYAN,
        );
    }
    let (a, b) = (
        foot(Point2f::new(854.0, 222.0)),
        foot(Point2f::new(854.0, 598.0)),
    );
    fig.line(a, b, 3.0, GREEN);
    for object in &found {
        let inliers = match &object.fit {
            MetrologyFit::Circle(f) => &f.inliers,
            MetrologyFit::Line(f) => &f.inliers,
            _ => unreachable!("two circles and a line"),
        };
        for (i, hit) in object.hits.iter().enumerate() {
            let used = inliers.contains(&(i as u32));
            fig.dot(hit.p, 2.6, if used { AMBER } else { ROSE });
        }
    }
    arrow(&mut fig, upper.model.center, lower.model.center);
    arrow(&mut fig, lower.model.center, foot(lower.model.center));

    let pitch = point_point_distance(upper, lower);
    let to_edge = point_line_distance(lower, edge);
    let sizes = [diameter(upper), diameter(lower)];
    println!("  holes {sizes:?}, pitch {pitch:?}, to the side {to_edge:?}");
    ensure!(
        sizes.iter().all(|d| (d.value - 35.0).abs() < 2.0),
        "{sizes:?}"
    );
    ensure!((pitch.value - 303.5).abs() < 2.0 && (to_edge.value - 25.0).abs() < 2.0);
    ensure!(found.iter().all(|o| o.hits.len() >= 18));
    save_asset(&fig.canvas, "showcase-dimensions.png")
}

/// A line with an arrow head at both ends.
fn arrow(fig: &mut Figure, a: Point2f, b: Point2f) {
    fig.line(a, b, 2.4, GREEN);
    let along = (b - a).normalize() * 6.0;
    let across = Vec2f::new(-along.y, along.x) * 0.45;
    for (tip, back) in [(a, along), (b, -along)] {
        for side in [across, -across] {
            fig.line(tip, tip + back + side, 2.4, GREEN);
        }
    }
}

/// The washers of the regions guide: the image, its light taken out, the mask, and the result.
pub fn regions() -> Result<()> {
    let light = |x: usize| 1.0 - 0.5 * x as f32 / 320.0;
    let washers = [
        (70.0, 70.0, 180.0),
        (170.0, 70.0, 180.0),
        (250.0, 160.0, 110.0),
        (70.0, 235.0, 180.0),
    ];
    let mut noise = scanner::Noise::new(1);
    let image = Image::from_fn(320, 240, |x, y| {
        let level = washers.iter().find_map(|&(cx, cy, level)| {
            let r = (x as f32 - cx).hypot(y as f32 - cy);
            (r > 8.0 && r < 30.0).then_some(level)
        });
        (level.unwrap_or(60.0) * light(x) + 3.0 * noise.normal() as f32).round() as u8
    });
    let flat = Image::from_fn(320, 240, |x, _| (200.0 * light(x)).round() as u8);
    let even = ShadingCorrection::from_flat(&flat, None, 10.0)?.apply(&image)?;
    let mask = threshold_hysteresis(&even, 65.0, 75.0, Connectivity::C8)?;
    let mask = open_binary(&mask, &StructuringElement::Disk(2));
    let all = label_components(&mask, Connectivity::C8);
    let whole = remove_border_regions(&all);
    let gray = gray_features(&whole, &even, &GrayFeatureConfig::default())?;
    let clean = gray
        .iter()
        .filter(|g| g.contrast.is_some_and(|c| c > 60.0))
        .map(|g| g.label);
    let clean = keep_regions(&whole, clean);
    ensure!((all.count(), whole.count(), clean.count()) == (4, 3, 2));

    // The lower rows, so that the washer at the border is in the picture.
    let panel =
        |img: &Image<u8>, gain| Figure::new(&gray_to_rgb(img, 1.0), (0, 27), 1.5, gain, HALF);
    let mut result = panel(&even, 0.6);
    for blob in blob_features(&all, 1) {
        result.cross(blob.centroid, 9.0, 3.0, ROSE);
    }
    for circle in inscribed_circles(&clean, 1) {
        result.arc(&circle.circle, 0.0, std::f32::consts::TAU, 2.5, AMBER);
    }
    for contour in outlines(&clean) {
        result.polygon(&contour, 2.5, GREEN);
    }
    for blob in blob_features(&clean, 1) {
        result.cross(blob.centroid, 9.0, 3.0, GREEN);
    }
    let canvas = grid([
        &panel(&image, 1.0),
        &panel(&even, 1.0),
        &panel(&mask, 0.8),
        &result,
    ]);
    save_asset(&canvas, "showcase-regions.png")
}

/// The outlines of all regions, halfway between the pixels.
fn outlines(labels: &LabelMap) -> Vec<Vec<Point2f>> {
    let labels = labels.labels().as_view();
    let mask = Image::from_fn(labels.width(), labels.height(), |x, y| {
        u8::from(labels.row(y)[x] > 0)
    });
    let contours = iso_contours(&mask, 0.5).expect("a finite image");
    contours.into_iter().map(|c| c.points).collect()
}

/// A learned part: a good image, its spread, a bad image, and what differs.
pub fn surface() -> Result<()> {
    const PART: Rect2f = Rect2f {
        x: 60.0,
        y: 60.0,
        width: 200.0,
        height: 140.0,
    };
    let first = plate::photo(0, (160.0, 130.0), 0.0, false);
    let model = ShapeModelBuilder::new().build(&first, PART, &ShapeModelConfig::default())?;
    let crop = CropSpec::new(PART, 1.0);
    let (w, h) = crop.output_size()?;
    let mut matcher = ShapeMatcher::new();
    let mut cut = |k: u32, bad: bool| -> Result<(Image<u8>, Image<u8>)> {
        let t = k as f32;
        let at = (160.0 + 9.0 * (t * 1.7).sin(), 130.0 + 7.0 * (t * 2.3).cos());
        let image = plate::photo(k, at, 0.2 * (t * 0.9).sin(), bad);
        let found = matcher.find(&image, &model, &ShapeSearchConfig::default())?;
        let map = found.first().context("no part")?.model_frame_map(&crop)?;
        let (mut out, mut valid) = (Image::zeros(w, h), Image::zeros(w, h));
        map.apply_with_mask(
            image.as_view(),
            out.data_mut(),
            valid.data_mut(),
            Interp::Bilinear,
            BorderMode::Constant(0),
        )?;
        Ok((out, valid))
    };
    let mut reference = ReferenceModel::new(w, h)?;
    for k in 0..20 {
        let (part, valid) = cut(k, false)?;
        reference.add(&part, Some(valid.as_view()))?;
    }
    let limit = Some(Limit {
        absolute: 6.0,
        relative: 3.0,
    });
    let config = InspectConfig {
        bright: limit,
        dark: limit,
        ..Default::default()
    };
    let inspector = SurfaceInspector::new(&reference, &config)?;
    let defects = |part: &(Image<u8>, Image<u8>)| -> Result<(LabelMap, Vec<BlobFeatures>)> {
        let found = inspector.inspect(&part.0, Some(part.1.as_view()))?;
        let labels = label_components(&found.mask(), Connectivity::C8);
        let list = blob_features(&labels, 8);
        Ok((labels, list))
    };
    let (good, bad) = (cut(101, false)?, cut(102, true)?);
    ensure!(defects(&good)?.1.is_empty(), "a good part raised an alarm");
    let (labels, list) = defects(&bad)?;
    ensure!(list.len() == 2, "expected a scratch and a stain: {list:?}");

    let spread = reference.spread();
    let bright = Image::from_fn(w, h, |x, y| {
        (spread.as_view().row(y)[x] * 16.0).min(255.0) as u8
    });
    let panel =
        |img: &Image<u8>, gain| Figure::new(&gray_to_rgb(img, 1.0), (0, 3), 2.4, gain, HALF);
    let mut marked = panel(&bad.0, 0.6);
    let kept = keep_regions(&labels, list.iter().map(|d| d.label));
    for contour in outlines(&kept) {
        marked.polygon(&contour, 2.5, GREEN);
    }
    let canvas = grid([
        &panel(&good.0, 1.0),
        &panel(&bright, 1.0),
        &panel(&bad.0, 1.0),
        &marked,
    ]);
    save_asset(&canvas, "showcase-surface.png")
}

/// One laser image, its section with a gap and a step, and the height map of the scan.
pub fn profiles() -> Result<()> {
    const GAP: f64 = 1.0;
    const FLUSH: f64 = 0.3;
    const SPOT: (f64, f64) = (-8.5, 5.0);
    /// Output pixels for a millimetre along the profile, the same in all three panels.
    const SCALE: f32 = 30.0;
    let part = |x: f64, y: f64| {
        let d = (x - SPOT.0).hypot(y - SPOT.1) / 2.0;
        match x {
            _ if x < -0.5 * GAP => Some(0.8 * (1.0 - d * d).max(0.0)),
            _ if x > 0.5 * GAP => Some(FLUSH),
            _ => None,
        }
    };
    let head = scanner::Scanner {
        shadows: true,
        ..Default::default()
    };
    let (camera, sheet, pose) = (head.camera(), head.plane(), head.pose());
    let mut extractor = LaserExtractor::new();
    let mut map = HeightMap::new(HeightGrid {
        origin: Point2f::new(-16.0, 0.0),
        step: Vec2f::new(0.1, 0.2),
        width: 320,
        height: 50,
    })?;
    let mut middle = None;
    for k in 0..50 {
        let y = 0.2 * k as f64;
        let image = head.render(&|x, dy| part(x, y + dy), k + 1);
        let line = extractor.extract_line(image.as_view(), 0..head.w, &head.extraction(), None)?;
        let cfg = LaserProfileConfig::default();
        let points = laser_line_to_profile(&camera, &sheet, &line, Some(&pose), &cfg)?;
        map.add_at(points.points(), Vec3f::new(0.0, 0.2, 0.0), k as f64);
        if k == 25 {
            middle = Some((image, line.points(), points));
        }
    }
    let (image, stripe, points) = middle.context("50 images")?;

    // The image, with the stripe that was found.
    let plain = gray_to_rgb(&image, 1.0);
    let top = stripe.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let row = (top - 38.0).max(0.0) as u32;
    let mut photo = Figure::new(&plain, (0, row), 1.5, 1.0, (WIDTH, 150));
    for p in &stripe {
        photo.dot(*p, 1.0, GREEN);
    }

    // The section, heights enlarged four times.
    let profile = Profile::from_laser(&points, &ProfileFrame::xz());
    let cfg = PieceConfig::default();
    let lower = profile.line(-6.0..-1.0, &cfg)?.fit?;
    let upper = profile.line(1.0..13.0, &cfg)?.fit?;
    let end = |face: &Fit<Line2f>, end| -> Result<MeasuredPoint> {
        Ok(profile
            .end_of_face(face, end, 0.1)?
            .context("a face without an end")?)
    };
    let (left, right) = (end(&lower, FaceEnd::Right)?, end(&upper, FaceEnd::Left)?);
    let sheet_at = |face: &Fit<Line2f>, p| Sheet {
        edge: SheetEdge::Point(p),
        face: face.clone(),
    };
    let s = seam(&sheet_at(&lower, left), &sheet_at(&upper, right), 0.05)?;
    let gap = s.gap.map_err(|why| anyhow::anyhow!(why.as_str()))?;
    let flush = s
        .flush
        .height
        .map_err(|why| anyhow::anyhow!(why.as_str()))?;
    println!("  gap {gap:?}, flush {flush:?}");
    ensure!((gap.value - GAP).abs() < 0.1 && (flush.value - FLUSH).abs() < 0.05);
    let blank = RgbImage::from_pixel(WIDTH, 190, BACKGROUND);
    let mut section = Figure::new(&blank, (0, 0), 1.0, 1.0, (WIDTH, 190));
    let at = |p: Point2f| Point2f::new((p.x + 16.0) * SCALE, 145.0 - p.y * 4.0 * SCALE);
    for p in profile.points().iter().flatten() {
        section.dot(at(*p), 1.6, AMBER);
    }
    for (face, from, to) in [(&lower, -6.0, -1.0), (&upper, 1.0, 13.0)] {
        let on = |x: f32| {
            let (p, d) = (face.model.p, face.model.dir);
            at(Point2f::new(x, p.y + (x - p.x) * d.y / d.x))
        };
        section.line(on(from), on(to), 3.0, GREEN);
    }
    for p in [left, right] {
        let x = at(Point2f::new(p.x as f32, p.y as f32)).x;
        section.dashed(
            Point2f::new(x, 20.0),
            Point2f::new(x, 180.0),
            5.0,
            1.5,
            CYAN,
        );
    }

    if std::env::var("DEG").is_ok() {
        for r in 0..50 {
            let c = 75;
            let q = map.center(c, r);
            println!("row {r} y {:.1} z {:?} truth {:?}", q.y, map.get(c, r), part(q.x as f64, q.y as f64));
        }
        for r in 0..50 { for c in 152..168 { if let Some(z) = map.get(c, r) { if z > 0.6 { println!("speck {c} {r} {z}"); } } } }
        return Ok(());
    }
    // The map: brighter is higher, and nothing where no height was measured.
    let mut cells = RgbImage::from_pixel(320, 50, BACKGROUND);
    for (x, y, px) in cells.enumerate_pixels_mut() {
        if let Some(z) = map.get(x as usize, y as usize) {
            let v = (60.0 + 200.0 * z).clamp(0.0, 255.0) as u8;
            *px = Rgb([v, v, v]);
        }
    }
    let map = imageops::resize(&cells, WIDTH, 300, imageops::FilterType::Nearest);

    let mut canvas = RgbImage::from_pixel(WIDTH, HEIGHT, BACKGROUND);
    imageops::replace(&mut canvas, &photo.canvas, 0, 0);
    imageops::replace(&mut canvas, &section.canvas, 0, 150);
    imageops::replace(&mut canvas, &map, 0, 340);
    save_asset(&canvas, "showcase-profiles.png")
}
