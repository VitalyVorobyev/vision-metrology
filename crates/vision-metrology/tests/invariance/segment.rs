//! Thresholds, regions, their boundaries and features, iso-contours and watersheds.

use vision_metrology::contour::{ContourBuildConfig, build_graph_from_edgels};
use vision_metrology::segment::*;
use vision_metrology::{Connectivity, Edge2DConfig, Edge2DDetector, Image};

use crate::relations::*;
use crate::scenes::{PART, REGIONS};

const DRAWN: Claim = No("it counts pixels, and the scene is drawn anew at each size");
const MASKED: Claim = No("it takes a mask, and an offset leaves no background");

/// Centroids and moments are summed in `f64` and rounded once. A hull is made of integers,
/// and its perimeter and smallest rectangle take three or four more `f32` operations. An
/// iso-contour's vertex is a pixel plus a fraction, taken from the other side after a turn.
/// At half and twice the size it is drawn on other pixels, each a sample of the same edge.
#[rustfmt::skip]
pub const TABLE: &[OnImage] = &[
    //       operator                                 scene     reach run            shift    scale  turn     gain   offset  depth    stride tiny   poison
    OnImage("segment::otsu_threshold",                &PART,    0, otsu,             [CROWD,  CROWD, Exact,   Exact, Exact,  U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::threshold_binary",              &PART,    0, fixed,            [Exact,  DRAWN, Exact,   Exact, Exact,  U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::adaptive_threshold",            &PART,    5, adaptive,         [Exact,  DRAWN, Exact,   Exact, Exact,  U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::threshold_band",                &PART,    0, band,             [Exact,  DRAWN, Exact,   Exact, Exact,  Exact,   Exact, Exact, Exact]),
    OnImage("segment::threshold_hysteresis",          &PART,    1, hysteresis,       [Exact,  DRAWN, Exact,   Exact, Exact,  Exact,   Exact, Exact, BRIDGE]),
    OnImage("segment::threshold_local_contrast",      &PART,    5, local_contrast,   [Exact,  DRAWN, Exact,   Exact, Exact,  Exact,   Exact, Exact, FINITE]),
    OnImage("segment::combine_masks",                 &REGIONS, 0, joined,           [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::invert_mask",                   &REGIONS, 0, inverted,         [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::fill_holes",                    &REGIONS, 1, filled,           [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::keep_regions",                  &REGIONS, 1, kept,             [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::remove_border_regions",         &REGIONS, 1, inner,            [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::gray_features",                 &PART,    6, gray,             [Ulps(4), DRAWN, Ulps(4), Ulps(4), WEIGHTS, Ulps(4), Exact, Exact, FINITE]),
    OnImage("segment::inscribed_circles",             &REGIONS, 1, inscribed,        [Exact,  DRAWN, FIRST,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::inscribed_circles (radius)",    &REGIONS, 1, inscribed_radius, [Ulps(1), DRAWN, Ulps(1), Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::label_connected_components",    &REGIONS, 1, labels,           [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::component_stats",               &REGIONS, 1, stats,            [Ulps(1), DRAWN, Ulps(1), Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::blob_features",                 &REGIONS, 1, features,         [Ulps(4), DRAWN, Ulps(4), Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::boundaries",                    &REGIONS, 1, outlines,         [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::boundaries_of_mask",            &REGIONS, 1, mask_outlines,    [Exact,  DRAWN, Exact,   Exact, MASKED, U8_ONLY, Exact, Exact, U8_ONLY]),
    OnImage("segment::iso_contours",                  &PART,    1, iso,              [Ulps(1), VERTICES, Ulps(2), Exact, Exact, Exact,  Exact, Exact, HEIGHT]),
    OnImage("segment::iso_contours (extent)",         &PART,    1, iso_extent,       [Ulps(1), Px(0.4), Ulps(2), Exact, Exact, Exact,  Exact, Exact, HEIGHT]),
    OnImage("segment::watershed",                     &PART,    1, basins,           [Exact,  DRAWN, TIES,    Exact, Exact,  Exact,   Exact, NO_SEED, LABELLED]),
    OnImage("segment::grow_regions",                  &PART,    3, grown,            [Exact,  DRAWN, THINNED, Exact, Exact,  Exact,   Exact, Exact, GAP]),
];
const BRIDGE: Claim = No("f32::MAX is above every level, and may join two regions: see below");
const FINITE: Claim =
    No("f32::MAX is a grey value like any other, and what is not finite is refused");
const WEIGHTS: Claim = No("an offset draws the weighted centroid to the middle, as documented");
const FIRST: Claim = No("of several deepest pixels it takes the first in raster order");
const VERTICES: Claim = No("a vertex per pixel crossed: another number at another size");
const HEIGHT: Claim =
    No("f32::MAX is a height like any other; NaN and infinities are refused: see below");
const CROWD: Claim = No("it weighs the background, and a larger image has more of it");
const TIES: Claim = No("equal heights flood in scan order, and the ridge between them moves");
const THINNED: Claim =
    No("thinning peels the south-east side first, so a tie leaves another pixel");
const GAP: Claim =
    No("a bad pixel on an edge leaves a gap, as documented for the detector: see below");
const NO_SEED: Claim = No("a seed outside the image is refused, as documented");
const LABELLED: Claim = No("infinities flood last or first and NaN last of all, as documented");

fn otsu(i: &Raster, _: &Frame) -> Reading {
    Reading::of([Feature::default().with(Unit::Level, otsu_threshold(i.u8()))])
}
fn fixed(i: &Raster, f: &Frame) -> Reading {
    let level = (60.0 * f.gain + f.offset) as u8;
    Reading::field(&threshold_binary(i.u8(), level), Unit::Plain)
}
fn adaptive(i: &Raster, f: &Frame) -> Reading {
    let cfg = AdaptiveThreshConfig {
        radius: 5,
        offset: f.contrast(2.0),
    };
    adaptive_threshold(i.u8(), &cfg)
        .map_or_else(Reading::refused, |mask| Reading::field(&mask, Unit::Plain))
}
fn mask(found: Result<Image<u8>, vision_metrology::Error>) -> Reading {
    found.map_or_else(Reading::refused, |mask| Reading::field(&mask, Unit::Plain))
}
fn band(i: &Raster, f: &Frame) -> Reading {
    let [low, high] = [50.0, 90.0].map(|v| (v * f.gain + f.offset) as f32);
    on_any_depth!(i, |v| mask(threshold_band(v, low, high)))
}
fn hysteresis(i: &Raster, f: &Frame) -> Reading {
    let [low, high] = [50.0, 90.0].map(|v| (v * f.gain + f.offset) as f32);
    on_any_depth!(i, |v| mask(threshold_hysteresis(
        v,
        low,
        high,
        Connectivity::C4
    )))
}
fn local_contrast(i: &Raster, f: &Frame) -> Reading {
    let cfg = LocalContrastConfig {
        radius: 5,
        min_contrast: f.contrast(3.3),
        ..Default::default()
    };
    on_any_depth!(i, |v| mask(threshold_local_contrast(v, &cfg)))
}
/// The holes alone: the filled mask without the mask.
fn joined(i: &Raster, _: &Frame) -> Reading {
    let filled = fill_holes(i.u8(), None, Connectivity::C8);
    mask(combine_masks(&filled, MaskOp::Subtract, i.u8()))
}
fn inverted(i: &Raster, _: &Frame) -> Reading {
    mask(Ok(invert_mask(i.u8())))
}
fn filled(i: &Raster, _: &Frame) -> Reading {
    mask(Ok(fill_holes(i.u8(), Some(60), Connectivity::C8)))
}
fn kept(i: &Raster, _: &Frame) -> Reading {
    let all = label_connected_components(i.u8(), Connectivity::C4);
    let large = component_stats(&all, 30).into_iter().map(|s| s.label);
    regions(Ok(keep_regions(&all, large)))
}
fn inner(i: &Raster, _: &Frame) -> Reading {
    let all = label_connected_components(i.u8(), Connectivity::C4);
    regions(Ok(remove_border_regions(&all)))
}
fn gray(i: &Raster, f: &Frame) -> Reading {
    let level = (69.5 * f.gain + f.offset) as f32;
    on_any_depth!(i, |v| {
        let part = threshold_band(v, level, f32::INFINITY).expect("an ordered band");
        let map = label_connected_components(&part, Connectivity::C8);
        gray_features(&map, v, &GrayFeatureConfig::default()).map_or_else(Reading::refused, |all| {
            Reading::of(all.iter().map(|g| {
                Feature::at(g.weighted_centroid.expect("a bright region"))
                    .with(Unit::Level, g.mean)
                    .with(Unit::Level, g.min)
                    .with(Unit::Level, g.max)
                    .with(Unit::Contrast, g.deviation)
                    .with(Unit::Contrast, g.contrast.unwrap_or(0.0))
            }))
        })
    })
}
fn inscribed(i: &Raster, _: &Frame) -> Reading {
    let map = label_connected_components(i.u8(), Connectivity::C8);
    let found = inscribed_circles(&map, 1);
    let circles = found
        .iter()
        .map(|c| Feature::at(c.circle.center).with(Unit::Length, c.circle.radius));
    Reading::of(circles)
}
/// The radius at the centroid of the region: every deepest pixel has the same.
fn inscribed_radius(i: &Raster, _: &Frame) -> Reading {
    let map = label_connected_components(i.u8(), Connectivity::C8);
    let (found, places) = (inscribed_circles(&map, 1), component_stats(&map, 1));
    let radii = found
        .iter()
        .zip(&places)
        .map(|(c, s)| Feature::at(s.centroid).with(Unit::Length, c.circle.radius));
    Reading::of(radii)
}
fn regions(found: Result<LabelMap, vision_metrology::Error>) -> Reading {
    found.map_or_else(Reading::refused, |map| {
        Reading::field(map.labels(), Unit::Label)
    })
}
fn labels(i: &Raster, _: &Frame) -> Reading {
    regions(Ok(label_connected_components(i.u8(), Connectivity::C4)))
}
fn stats(i: &Raster, _: &Frame) -> Reading {
    let all = component_stats(&label_connected_components(i.u8(), Connectivity::C4), 1);
    Reading::of(
        all.iter()
            .map(|s| Feature::at(s.centroid).with(Unit::Plain, s.pixel_count)),
    )
}

/// Of every region the centroid, the hull and the smallest rectangle, and the ends of the
/// long axis of those that have one: an axis has no direction, so the ends are two features.
fn features(i: &Raster, _: &Frame) -> Reading {
    let all = blob_features(&label_connected_components(i.u8(), Connectivity::C8), 1);
    Reading::of(all.iter().flat_map(|b| {
        let r = &b.min_area_rect;
        let whole = Feature::at(b.centroid)
            .with(Unit::Length, b.semi_major)
            .with(Unit::Length, b.semi_minor)
            .with(Unit::Length, b.perimeter)
            .with(Unit::Length, r.width)
            .with(Unit::Length, r.height);
        let axis =
            vision_metrology::Vec2f::new(b.orientation.cos(), b.orientation.sin()) * b.semi_major;
        let ends = [b.centroid + axis, b.centroid - axis]
            .into_iter()
            .filter(|_| b.elongation > 1.01);
        let points = ends.chain(b.convex_hull.iter().copied()).map(Feature::at);
        points.chain([whole]).collect::<Vec<_>>()
    }))
}
/// Every vertex with the signed root of its loop's area: a boundary's direction is fixed on
/// screen, so a mirror image does not change the sign.
fn loops(all: &[BoundaryLoop]) -> Reading {
    Reading::of(all.iter().flat_map(|l| {
        let area = l.signed_area();
        l.points
            .iter()
            .map(move |&p| Feature::at(p).with(Unit::Length, area.abs().sqrt().copysign(area)))
    }))
}
fn outlines(i: &Raster, _: &Frame) -> Reading {
    loops(&boundaries(
        &label_connected_components(i.u8(), Connectivity::C8),
        Connectivity::C8,
    ))
}
fn mask_outlines(i: &Raster, _: &Frame) -> Reading {
    loops(&boundaries_of_mask(i.u8(), Connectivity::C4))
}
fn iso(i: &Raster, f: &Frame) -> Reading {
    let level = (69.5 * f.gain + f.offset) as f32;
    let found = on_any_depth!(i, |v| iso_contours(v, level));
    found.map_or_else(Reading::refused, |all| {
        Reading::of(
            all.iter()
                .flat_map(|c| c.points.iter().map(|&p| Feature::at(p))),
        )
    })
}
/// The corners of the contours' bounding box: their vertices change with the resolution. A
/// vertex lies on every grid line, and the part's edges have a slope of tan 0.2 = 0.2, so the
/// box is up to 0.2 px too small in each image, and 0.4 px in the base image at twice the size.
fn iso_extent(i: &Raster, f: &Frame) -> Reading {
    let points: Vec<[f64; 2]> = iso(i, f).features.iter().map(|p| p.points[0]).collect();
    let range = |k: usize| {
        let values = points.iter().map(|p| p[k]);
        Some([values.clone().reduce(f64::min)?, values.reduce(f64::max)?])
    };
    let corners = range(0)
        .zip(range(1))
        .map(|(x, y)| [[x[0], y[0]], [x[1], y[0]], [x[0], y[1]], [x[1], y[1]]]);
    Reading::of(corners.into_iter().flatten().map(|p| Feature {
        points: vec![p],
        numbers: vec![],
    }))
}
fn basins(i: &Raster, f: &Frame) -> Reading {
    // The part, its hole and the background.
    let seeds = [(42.0, 56.0), (61.0, 62.0), (22.0, 22.0)].map(|(x, y)| {
        let p = f.at(x, y);
        (p.x as usize, p.y as usize)
    });
    let relief = on_any_depth!(i, |v| Image::from_fn(v.width(), v.height(), |x, y| {
        vision_metrology::Pixel::to_f32(*v.get(x, y).expect("inside"))
    }));
    watershed(&relief, &seeds).map_or_else(Reading::refused, |map| {
        Reading::field(map.labels(), Unit::Plain)
    })
}
fn grown(i: &Raster, _: &Frame) -> Reading {
    let edgels = on_any_depth!(i, |v| Edge2DDetector::new()
        .detect(v, &Edge2DConfig::default())
        .expect("a valid config"));
    let graph = build_graph_from_edgels(i.w, i.h, &edgels, &ContourBuildConfig::default());
    regions(grow_regions(&graph, &RegionGrowConfig::default()))
}

#[test]
fn the_table_holds() {
    image_table(TABLE);
}

/// A pixel at the level is background. No scene of the table has one on both sides of it.
#[test]
fn a_pixel_at_the_level_is_background() {
    let all = Image::from_fn(256, 1, |x, _| x as u8);
    for level in [0u8, 1, 60, 128, 254, 255] {
        let mask = threshold_binary(&all, level);
        for (value, &m) in mask.data().iter().enumerate() {
            let want = if value > usize::from(level) { 255 } else { 0 };
            assert_eq!(m, want, "{value} at level {level}");
        }
    }
}

/// A bad pixel away from the edges changes no region.
#[test]
fn regions_with_a_bad_pixel_elsewhere() {
    let clean = PART.render(&STILL, PART.w, PART.h);
    let regions = |image: &Image<f32>| {
        let found = grown(&Raster::new(image, Depth::F32, 0), &STILL);
        found.field.expect("a label image").values
    };
    let want = regions(&clean);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut image = clean.clone();
        image.data_mut()[5 * PART.w + 5] = bad;
        assert_eq!(regions(&image), want, "{bad}");
    }
}

/// A bad pixel away from the part changes the region it lies in at most.
#[test]
fn hysteresis_with_a_bad_pixel_elsewhere() {
    let clean = PART.render(&STILL, PART.w, PART.h);
    let part = |image: &Image<f32>| {
        let mask = threshold_hysteresis(image, 50.0, 90.0, Connectivity::C8);
        mask.expect("ordered levels")
    };
    let want = part(&clean);
    for (bad, own) in [(f32::NAN, 0), (f32::NEG_INFINITY, 0), (f32::INFINITY, 255)] {
        let mut image = clean.clone();
        image.data_mut()[5 * PART.w + 5] = bad;
        let mut want = want.clone();
        want.data_mut()[5 * PART.w + 5] = own;
        assert_eq!(part(&image), want, "{bad}");
    }
}

/// Every number of a region is that of its pixels, also for a large one far from the origin.
/// The relations above cannot tell a width from a height that is swapped with it everywhere.
#[test]
fn a_region_is_its_pixels() {
    // A tilted bar of 300 by 90 px, and a small one.
    let mask = Image::from_fn(2300, 340, |x, y| {
        let (dx, dy) = (x as f32 - 2100.0, y as f32 - 160.0);
        let (u, v) = (0.8 * dx + 0.6 * dy, -0.6 * dx + 0.8 * dy);
        u8::from((u.abs() < 150.0 && v.abs() < 45.0) || (x / 9 == 30 && y / 4 == 60))
    });
    let regions = label_connected_components(&mask, Connectivity::C8);
    let (stats, blobs) = (component_stats(&regions, 1), blob_features(&regions, 1));
    assert_eq!((stats.len(), blobs.len()), (2, 2));
    for (s, b) in stats.iter().zip(&blobs) {
        let of_region = |k: &usize| regions.labels().data()[*k] == s.label;
        let pixels: Vec<[f64; 2]> = (0..mask.data().len())
            .filter(of_region)
            .map(|k| [(k % 2300) as f64, (k / 2300) as f64])
            .collect();
        let n = pixels.len() as f64;
        let mean = [0, 1].map(|i| pixels.iter().map(|p| p[i]).sum::<f64>() / n);
        let least = [0, 1].map(|i| pixels.iter().map(|p| p[i]).fold(f64::MAX, f64::min));
        let most = [0, 1].map(|i| pixels.iter().map(|p| p[i]).fold(0.0, f64::max));
        let spread = |i: usize, j: usize| {
            let terms = pixels.iter().map(|p| (p[i] - mean[i]) * (p[j] - mean[j]));
            terms.sum::<f64>() / n
        };
        assert_eq!((s.label, s.pixel_count), (b.label, b.pixel_count));
        assert_eq!(f64::from(s.pixel_count), n);
        for (centroid, r) in [(s.centroid, s.bbox), (b.centroid, b.bbox)] {
            assert_eq!([centroid.x, centroid.y], mean.map(|v| v as f32));
            assert_eq!([r.x, r.y].map(f64::from), least);
            // The last column and row are inside the box.
            assert_eq!(
                [r.x + r.width - 1.0, r.y + r.height - 1.0].map(f64::from),
                most
            );
        }
        // The rectangle about the pixel centres, half a pixel wider on each side, lies along
        // its angle: its sides are rounded once, and an angle rounded at 1 rad moves the far
        // end of 300 px by 300 roundings.
        let rect = &b.min_area_rect;
        let (sn, cs) = f64::from(rect.angle).sin_cos();
        for (axis, size) in [([cs, sn], rect.width), ([-sn, cs], rect.height)] {
            let at = pixels.iter().map(|p| p[0] * axis[0] + p[1] * axis[1]);
            let extent = at.clone().fold(f64::MIN, f64::max) - at.fold(f64::MAX, f64::min) + 1.0;
            assert!(
                (extent - f64::from(size)).abs() <= 301.0 * ulp(1.0),
                "{extent} px along {axis:?}, not {size}"
            );
        }
        // The long axis is the direction in which the pixels spread most, a unit pixel's own
        // spread of 1/12 included.
        let (sn, cs) = f64::from(b.orientation).sin_cos();
        let along = cs * cs * spread(0, 0) + 2.0 * sn * cs * spread(0, 1) + sn * sn * spread(1, 1);
        let axis = 2.0 * (along + 1.0 / 12.0).sqrt();
        // The angle and the axis are rounded once each, and the spread is flat at its maximum.
        assert!(
            (axis - f64::from(b.semi_major)).abs() <= 2.0 * ulp(axis),
            "{axis} px along {} rad, not {}",
            b.orientation,
            b.semi_major
        );
    }
}

const ALL: Claim = No("no pixel is that far under the mean, so all are foreground");
const STRICTER: Claim = No("a negative offset raises the threshold, as documented");
const EMPTY_BAND: Claim = No("no pixel is above infinity: an empty mask, as documented");
const WIDER: Claim = No("every pixel is above -1, as documented");
const NONE_LEFT: Claim = No("every pixel is that near to an edge, so no region is left");

fn adaptive_offset(offset: f32) -> Reading {
    let cfg = AdaptiveThreshConfig { radius: 5, offset };
    let image = Raster::new(&PART.render(&STILL, PART.w, PART.h), Depth::U8, 0);
    adaptive_threshold(image.u8(), &cfg)
        .map_or_else(Reading::refused, |mask| Reading::field(&mask, Unit::Plain))
}
fn local(cfg: LocalContrastConfig) -> Reading {
    mask(threshold_local_contrast(
        PART.render(&STILL, PART.w, PART.h),
        &cfg,
    ))
}
fn gap(max_gap: f32) -> Reading {
    let image = PART.render(&STILL, PART.w, PART.h);
    let edgels = Edge2DDetector::new()
        .detect(&image, &Edge2DConfig::default())
        .expect("a valid config");
    let graph = build_graph_from_edgels(PART.w, PART.h, &edgels, &ContourBuildConfig::default());
    regions(grow_regions(
        &graph,
        &RegionGrowConfig {
            max_gap,
            ..Default::default()
        },
    ))
}

#[rustfmt::skip]
const SETTINGS: &[Setting] = &[
    //       setting                          run                                                                    NaN    +inf   −1
    Setting("iso_contours level",             |v| iso_contours(PART.render(&STILL, PART.w, PART.h), v).map_or_else(Reading::refused, |c| Reading::of(c.iter().map(|c| Feature::at(c.points[0])))), [Exact, Exact, Exact]),
    Setting("AdaptiveThreshConfig::offset",   adaptive_offset,                                                       [Exact, ALL, STRICTER]),
    Setting("RegionGrowConfig::max_gap",      gap,                                                                   [Exact, NONE_LEFT, Exact]),
    Setting("threshold_band low",             |v| mask(threshold_band(PART.render(&STILL, PART.w, PART.h), v, f32::INFINITY)), [Exact, EMPTY_BAND, WIDER]),
    Setting("threshold_hysteresis low",       |v| mask(threshold_hysteresis(PART.render(&STILL, PART.w, PART.h), v, 90.0, Connectivity::C8)), [Exact, Exact, WIDER]),
    Setting("LocalContrastConfig::deviations", |v| local(LocalContrastConfig { deviations: v, ..Default::default() }), [Exact, Exact, Exact]),
    Setting("LocalContrastConfig::min_contrast", |v| local(LocalContrastConfig { min_contrast: v, ..Default::default() }), [Exact, Exact, Exact]),
];

#[test]
fn bad_settings() {
    settings(SETTINGS);
}

#[test]
fn an_iso_contour_refuses_what_is_not_a_height() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut image = PART.render(&STILL, PART.w, PART.h);
        image.data_mut()[3] = bad;
        assert!(iso_contours(&image, 70.0).is_err(), "{bad}");
    }
}

/// Every pixel of the mask is in the boundary's area and in one component, and on both
/// sides of every image border.
#[test]
fn areas_add_up_for_any_mask() {
    for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 2), (23, 17)] {
        for seed in 0..6usize {
            let mask = Image::from_fn(w, h, |x, y| {
                u8::from((x * 7 + y * 13 + x * y * seed + seed) % 5 < 3)
            });
            let pixels: usize = mask.data().iter().filter(|&&v| v > 0).count();
            for connectivity in [Connectivity::C4, Connectivity::C8] {
                let area: f64 = boundaries_of_mask(&mask, connectivity)
                    .iter()
                    .map(BoundaryLoop::signed_area)
                    .sum();
                let counted: u32 =
                    component_stats(&label_connected_components(&mask, connectivity), 1)
                        .iter()
                        .map(|s| s.pixel_count)
                        .sum();
                assert_eq!(
                    (area, counted as usize),
                    (pixels as f64, pixels),
                    "{w}x{h}, seed {seed}, {connectivity:?}"
                );
            }
        }
    }
}
