//! The figures of the guides on dimensions, regions, surfaces and profiles.

use anyhow::{Context, Result};
use image::{Rgb, RgbImage, imageops};
use vision_metrology::Vec3f;
use vision_metrology::fit::{Fit, fit_rect};
use vision_metrology::laser::LaserExtractor;
use vision_metrology::metric::{LaserProfileConfig, laser_line_to_profile};
use vision_metrology::prelude::*;
use vision_metrology::profile::{
    FaceEnd, HeightGrid, HeightMap, PieceConfig, Profile, ProfileFrame, Sheet, SheetEdge, seam,
};
use vision_metrology::relate::{GapReference, MeasuredPoint, diameter, gap};

use crate::claim::claim;
use crate::draw::{
    AMBER, BACKGROUND, CYAN, Figure, GREEN, HEIGHT, ROSE, WIDTH, gray_to_rgb, grid, save_asset,
};

#[path = "../common/plate.rs"]
mod plate;
#[path = "../common/scanner.rs"]
mod scanner;
#[path = "../common/station.rs"]
mod station;

const HALF: (u32, u32) = (WIDTH / 2, HEIGHT / 2);

/// The plate of the example `part_dimensions`: its length and height pass, and its hole is too large.
pub fn dimensions() -> Result<()> {
    let station = station::Station::new();
    let reference = station.photograph(&station::DRAWING, (0.0, 0.0), 0.0, 1);
    let (a, b) = (
        station.to_pixel((-40.0, -27.0)),
        station.to_pixel((40.0, 27.0)),
    );
    let roi = Rect2f {
        x: a.x,
        y: a.y,
        width: b.x - a.x,
        height: b.y - a.y,
    };
    let shape = ShapeModelBuilder::new().build(&reference, roi, &ShapeModelConfig::default())?;
    let image = station.photograph(&station::MADE, (3.0, -2.0), 8f32.to_radians(), 2);
    let found = ShapeMatcher::new().find(&image, &shape, &ShapeSearchConfig::default())?;
    let pose = found.first().context("no plate")?.pose;
    let mut model = station::nominal_features(&station);
    let measured = model
        .apply(&image, &pose)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;

    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.06 },
        tol: 2e-5,
        ..FitConfig::default()
    };
    let points: Vec<Vec<Point2f>> = measured
        .iter()
        .map(|m| m.hits.iter().filter_map(|e| station.to_mm(e.p)).collect())
        .collect();
    let plate = fit_rect([&points[0], &points[1], &points[2], &points[3]], &cfg)?;
    let hole = fit_circle(&points[4], &cfg)?;
    let [right, top, left, bottom] = plate.sides;
    let sides = [right?, top?, left?, bottom?];
    let width = |a: &Fit<Line2f>, b: &Fit<Line2f>| -> Result<f64> {
        let gap = gap(a, b, GapReference::Mean, 0.05)?;
        match gap.width {
            Ok(width) => Ok(width.middle.value),
            Err(why) => anyhow::bail!("no width: {why:?}"),
        }
    };
    let (length, height) = (width(&sides[0], &sides[2])?, width(&sides[1], &sides[3])?);
    let size = diameter(&hole).value;
    // The plate was drawn 70.02 by 43.98 mm, with a hole of 12.10 mm. A hole of the size in the
    // drawing, 12 mm, and one 0.2 mm too large are wrong.
    let holds = |s: &[f64; 3]| {
        let drawn = [70.02, 43.98, 12.10];
        s.iter()
            .zip(drawn)
            .all(|(s, drawn)| (s - drawn).abs() < 0.03)
    };
    let wrong = |hole: f64| [length, height, hole];
    claim(
        "drawn plate",
        holds,
        &[length, height, size],
        &[
            ("a hole of 12.0", wrong(12.0)),
            ("a hole of 12.2", wrong(12.2)),
        ],
    )?;

    // The image without its lowest rows, 640 by 427 px.
    let mut fig = Figure::new(
        &gray_to_rgb(&image, 1.0),
        (0, 20),
        1.5,
        0.8,
        (WIDTH, HEIGHT),
    );
    let px = |mm: Point2f| station.to_pixel((mm.x, mm.y));
    let corner = |a: &Fit<Line2f>, b: &Fit<Line2f>| -> Result<Point2f> {
        let (p, d, q, e) = (a.model.p, a.model.dir, b.model.p, b.model.dir);
        Ok(p + d * ((q - p).perp().dot(&e) / d.perp().dot(&e)))
    };
    let corners = [
        corner(&sides[0], &sides[1])?,
        corner(&sides[1], &sides[2])?,
        corner(&sides[2], &sides[3])?,
        corner(&sides[3], &sides[0])?,
    ];
    let rim = |angle: f32| {
        let (sin, cos) = angle.sin_cos();
        px(hole.model.center + Vec2f::new(cos, sin) * hole.model.radius)
    };
    let circle: Vec<_> = (0..90).map(|i| rim(i as f32 * 4f32.to_radians())).collect();
    // Each caliper crosses its side, or points at the middle of the hole.
    let middle = px(hole.model.center);
    for (i, object) in measured.iter().enumerate() {
        for hit in &object.hits {
            let across = match sides.get(i) {
                Some(side) => (px(side.model.p + side.model.dir) - px(side.model.p)).perp(),
                None => hit.p - middle,
            };
            let reach = across.normalize() * 8.0;
            fig.line(hit.p - reach, hit.p + reach, 1.5, CYAN);
        }
    }
    fig.polygon(&corners.map(px), 2.5, GREEN);
    fig.polygon(&circle, 2.5, ROSE);
    for hit in measured.iter().flat_map(|m| &m.hits) {
        fig.dot(hit.p, 3.0, AMBER);
    }
    // The dimensions run through the plate, clear of the hole.
    let on = |k: usize, l: usize, t: f32| corners[k] + (corners[l] - corners[k]) * t;
    fig.arrow(px(on(0, 3, 0.75)), px(on(1, 2, 0.75)), GREEN);
    fig.arrow(px(on(0, 1, 0.25)), px(on(3, 2, 0.25)), GREEN);
    let turn = pose.isometry.rotation.angle();
    fig.arrow(rim(turn), rim(turn + std::f32::consts::PI), ROSE);
    save_asset(&fig.canvas, "showcase-dimensions.png")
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
    /// The mask, all regions in it, and the bright washers that the border does not cut.
    struct Chosen {
        mask: Image<u8>,
        all: LabelMap,
        clean: LabelMap,
    }
    let choose = |image: &Image<u8>| -> Result<Chosen> {
        let mask = threshold_hysteresis(image, 65.0, 75.0, Connectivity::C8)?;
        let mask = open_binary(&mask, &StructuringElement::Disk(2));
        let all = label_components(&mask, Connectivity::C8);
        let whole = remove_border_regions(&all);
        let gray = gray_features(&whole, image, &GrayFeatureConfig::default())?;
        let clean = gray
            .iter()
            .filter(|g| g.contrast.is_some_and(|c| c > 60.0))
            .map(|g| g.label);
        let clean = keep_regions(&whole, clean);
        Ok(Chosen { mask, all, clean })
    };
    let Chosen { mask, all, clean } = choose(&even)?;
    let raw = choose(&image)?;
    // Four washers were drawn: one is dark, and one goes on outside the picture.
    claim(
        "drawn washers",
        |counts| *counts == (4, 2),
        &(all.count(), clean.count()),
        &[(
            "the light left uneven",
            (raw.all.count(), raw.clean.count()),
        )],
    )?;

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
        let labels = label_components(found.mask(), Connectivity::C8);
        let list = blob_features(&labels, 8);
        Ok((labels, list))
    };
    let (good, bad) = (cut(101, false)?, cut(102, true)?);
    let (labels, list) = defects(&bad)?;
    let beside = |part: &(Image<u8>, Image<u8>)| {
        let moved =
            |img: &Image<u8>| Image::from_fn(w, h, |x, y| img.as_view().row(y)[(x + 2).min(w - 1)]);
        (moved(&part.0), moved(&part.1))
    };
    claim(
        "drawn defects",
        |counts| *counts == (0, 2),
        &(defects(&good)?.1.len(), list.len()),
        &[(
            "the parts 2 px beside",
            (
                defects(&beside(&good))?.1.len(),
                defects(&beside(&bad))?.1.len(),
            ),
        )],
    )?;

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
        profile
            .end_of_face(face, end, 0.1)?
            .context("a face without an end")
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
    claim(
        "simulated scan",
        |(gap, flush): &(f64, f64)| (gap - GAP).abs() < 0.03 && (flush - FLUSH).abs() < 0.03,
        &(gap.value, flush.value),
        &[("gap and step swapped", (flush.value, gap.value))],
    )?;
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
