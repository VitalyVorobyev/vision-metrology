//! `profile::HeightMap` and `fit::fit_plane` on heights with exact truth. Maps from rendered scans
//! are in `tests/accuracy/laser_features.rs`.

use vision_metrology::corr::{CorrConfig, CorrTemplate, CorrTemplateConfig, find};
use vision_metrology::fit::{FitConfig, FitStatus, RobustLoss, fit_plane};
use vision_metrology::measure::{Caliper, MeasureConfig, MeasureRect, RejectReason};
use vision_metrology::profile::*;
use vision_metrology::segment::{
    GrayFeatureConfig, LocalContrastConfig, component_stats, gray_features, iso_contours,
    label_components, otsu_threshold, threshold_band, threshold_binary, threshold_hysteresis,
    threshold_local_contrast,
};
use vision_metrology::vm_primitives::edge::Hysteresis;
use vision_metrology::vm_primitives::filter::gaussian;
use vision_metrology::{
    Connectivity, Edge2DConfig, Edge2DDetector, Error, Image, Isometry3f, Point2f, Point3f, Rect2f,
    Vec2f, Vec3f,
};

fn grid(width: usize, height: usize) -> HeightGrid {
    HeightGrid {
        origin: Point2f::new(-4.0, 10.0),
        step: Vec2f::new(0.1, 0.4),
        width,
        height,
    }
}

fn map_of(width: usize, height: usize, z: impl Fn(f64, f64) -> Option<f64>) -> HeightMap {
    let g = grid(width, height);
    let image = Image::from_fn(width, height, |c, r| {
        let (x, y) = (-4.0 + 0.1 * c as f64, 10.0 + 0.4 * r as f64);
        z(x, y).map_or(f32::NAN, |z| z as f32)
    });
    HeightMap::from_image(g, &image).unwrap()
}

/// Seeded normal noise by index.
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            (0..12)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                })
                .sum()
        })
        .collect()
}

#[test]
fn samples_go_to_the_nearest_cell_and_average() {
    let mut m = HeightMap::new(grid(5, 3)).unwrap();
    let points = [
        Point3f::new(-3.96, 10.1, 1.0),
        Point3f::new(-4.04, 9.9, 2.0),
        Point3f::new(-3.6, 10.8, 5.0),
        Point3f::new(-4.06, 10.0, 7.0),
        Point3f::new(-3.54, 10.0, 7.0),
        Point3f::new(-4.0, 11.01, 7.0),
        Point3f::new(f32::NAN, 10.0, 7.0),
        Point3f::new(-4.0, 10.0, f32::INFINITY),
    ];
    assert_eq!(m.add(&points, &Isometry3f::identity()), 3);
    assert_eq!((m.get(0, 0), m.counts().data()[0]), (Some(1.5), 2));
    assert_eq!(m.get(4, 2), Some(5.0));
    assert_eq!((m.get(1, 0), m.get(5, 0), m.get(0, 3)), (None, None, None));
    assert_eq!(m.mask().data().iter().filter(|v| **v == 255).count(), 2);
    assert_eq!(m.center(4, 2), Point2f::new(-3.6, 10.8));
    // The same through a pose and through a feed.
    let shift = Vec3f::new(0.0, 0.2, 0.0);
    let back: Vec<_> = points.iter().map(|p| p - shift * 3.0).collect();
    let mut by_pose = HeightMap::new(grid(5, 3)).unwrap();
    by_pose.add(&back, &Isometry3f::translation(0.0, 0.6, 0.0));
    let mut by_feed = HeightMap::new(grid(5, 3)).unwrap();
    by_feed.add_at(&back, shift, 3.0);
    for other in [by_pose, by_feed] {
        assert_eq!(other.counts().data(), m.counts().data());
        assert_eq!(other.get(0, 0), Some(1.5));
    }
}

#[test]
fn a_plane_and_its_covariance() {
    let (a, b) = (0.12, -0.03);
    let e = noise(80 * 40 * 200, 3);
    let (mut spread, mut stated) = ([0.0; 3], [0.0; 3]);
    let cfg = FitConfig {
        loss: RobustLoss::Tukey { c: 0.05 },
        ..FitConfig::default()
    };
    for t in 0..200 {
        let mut k = t * 3200;
        let points: Vec<_> = (0..3200)
            .map(|i| {
                let (x, y) = (0.1 * (i % 80) as f64, 0.4 * (i / 80) as f64);
                k += 1;
                let out = if i % 20 == 7 { 3.0 } else { 0.0 };
                Point3f::new(
                    x as f32,
                    y as f32,
                    (2.0 + a * x + b * y + 0.01 * e[k - 1] + out) as f32,
                )
            })
            .collect();
        let p = fit_plane(&points, &cfg).unwrap();
        assert_eq!((p.status, p.n_used), (FitStatus::Converged, 3040));
        let c = p.covariance().unwrap();
        let d = [
            p.height - 2.0 - a * p.center[0] - b * p.center[1],
            p.slope[0] - a,
            p.slope[1] - b,
        ];
        for i in 0..3 {
            spread[i] += d[i] * d[i];
            stated[i] += c[(i, i)];
        }
    }
    for i in 0..3 {
        let ratio = (stated[i] / spread[i]).sqrt();
        assert!((ratio - 1.0).abs() < 0.15, "{i}: {ratio}");
    }
}

#[test]
fn a_plane_that_is_not_determined_is_an_error() {
    let cfg = FitConfig::default();
    let line: Vec<_> = (0..9)
        .map(|i| Point3f::new(i as f32, 2.0 * i as f32, 0.0))
        .collect();
    assert!(matches!(fit_plane(&line, &cfg), Err(Error::Degenerate(_))));
    assert!(matches!(
        fit_plane(&line[..2], &cfg),
        Err(Error::InsufficientData { need: 3, got: 2 })
    ));
    let mut bad = line.clone();
    bad[3] = Point3f::new(0.0, 1.0, f32::NAN);
    assert!(matches!(fit_plane(&bad, &cfg), Err(Error::Degenerate(_))));
    let ransac = FitConfig {
        ransac: Some(Default::default()),
        ..cfg
    };
    assert!(matches!(
        fit_plane(&line, &ransac),
        Err(Error::InvalidConfig(_))
    ));
    // Three points: a plane without a covariance.
    let three = [
        Point3f::new(0.0, 0.0, 1.0),
        Point3f::new(1.0, 0.0, 2.0),
        Point3f::new(0.0, 1.0, 1.0),
    ];
    let p = fit_plane(&three, &cfg).unwrap();
    assert!((p.at(1.0, 1.0) - 2.0).abs() < 1e-9 && p.covariance().is_none());
    // One row of cells has no plane.
    assert!(map_of(50, 1, |_, _| Some(0.0)).plane(None, &cfg).is_err());
    assert!(map_of(5, 5, |_, _| None).plane(None, &cfg).is_err());
}

/// Flatness, volume and step of a surface on a tilted plate, far from the origin and in another
/// unit.
#[test]
fn surface_dimensions_do_not_depend_on_place_tilt_or_unit() {
    let shape = |x: f64, y: f64| {
        let pad = x.abs() < 1.01 && (y - 17.0).abs() < 2.1;
        if pad { 0.5 } else { 0.0 }
    };
    for (tilt, lift, scale) in [
        (0.0, 0.0, 1.0),
        (0.1, 0.0, 1.0),
        (0.1, -400.0, 1.0),
        (0.0, 0.0, 1e-3),
    ] {
        let g = grid(81, 41);
        let g = HeightGrid {
            origin: g.origin * scale as f32,
            step: g.step * scale as f32,
            ..g
        };
        let place = |c: usize, r: usize| (-4.0 + 0.1 * c as f64, 10.0 + 0.4 * r as f64);
        let z = Image::from_fn(81, 41, |c, r| {
            let (x, y) = place(c, r);
            (scale * (lift + tilt * x + shape(x, y))) as f32
        });
        let on = Image::from_fn(81, 41, |c, r| {
            u8::from(shape(place(c, r).0, place(c, r).1) > 0.0)
        });
        let off = Image::from_fn(81, 41, |c, r| 1 - on.data()[r * 81 + c]);
        let map = HeightMap::from_image(g, &z).unwrap();
        let cfg = FitConfig::default();
        let plate = map.plane(Some(off.as_view()), &cfg).unwrap();
        let top = map.plane(Some(on.as_view()), &cfg).unwrap();
        let cosine = 1.0 / f64::hypot(1.0, tilt);
        let near = |v: f64, want: f64, tol: f64| assert!((v - want).abs() < tol, "{v} for {want}");
        let step = plane_step(&plate, &top);
        near(step.height.value / scale, 0.5 * cosine, 1e-4);
        near(step.angle, 0.0, 1e-4);
        // 21 × 10 cells of 0.04 mm².
        let cells = 21.0 * 10.0 * 0.04;
        let v = map.volume(&plate, None).unwrap();
        near(v.net.value / scale.powi(3), 0.5 * cells, 5e-3);
        near(v.above / scale.powi(3), 0.5 * cells, 5e-3);
        near(v.area / scale.powi(2), 81.0 * 41.0 * 0.04, 1e-3);
        let f = map.flatness(&plate, None, 1.0).unwrap();
        near(f.zone / scale, 0.5 * cosine, 1e-4);
        assert_eq!((f.n_cells, f.n_missing), (81 * 41, 0));
        // The pad is 7 % of the cells.
        near(
            map.flatness(&plate, None, 0.9).unwrap().zone / scale,
            0.0,
            1e-4,
        );
        let over = map.over(&plate);
        near(
            f64::from(over.get(40, 17).unwrap()) / scale,
            0.5 * cosine,
            1e-4,
        );
    }
}

#[test]
fn missing_cells_are_counted_and_never_guessed() {
    let hole = |x: f64, y: f64| x.abs() < 0.51 && (y - 14.0).abs() < 0.5;
    let map = map_of(80, 40, |x, y| (!hole(x, y)).then_some(1.0 + 0.05 * x));
    let zero = fit_plane(
        &[
            Point3f::new(0.0, 0.0, 0.0),
            Point3f::new(1.0, 0.0, 0.0),
            Point3f::new(0.0, 1.0, 0.0),
        ],
        &FitConfig::default(),
    )
    .unwrap();
    let v = map.volume(&zero, None).unwrap();
    // 11 columns by 3 rows.
    assert!(
        (v.missing_area - 33.0 * 0.04).abs() < 1e-6,
        "{}",
        v.missing_area
    );
    assert!((v.area - (3200.0 - 33.0) * 0.04).abs() < 1e-3);
    assert_eq!(map.flatness(&zero, None, 1.0).unwrap().n_missing, 33);
    assert_eq!(map.over(&zero).mask(), map.mask());

    assert_eq!(map.fill_holes(32).mask(), map.mask());
    let filled = map.fill_holes(33);
    assert!(filled.mask().data().iter().all(|m| *m == 255));
    let (c, r) = (40, 10);
    assert!(
        (filled.get(c, r).unwrap() - 1.0).abs() < 1e-5 && filled.counts().data()[r * 80 + c] == 0
    );
    // One at the border stays, however small.
    let open = map_of(10, 10, |x, y| (!(x < -3.95 && y < 10.1)).then_some(0.0));
    assert_eq!(open.fill_holes(100).mask(), open.mask());
    let empty = map_of(10, 10, |_, _| None);
    assert_eq!(empty.fill_holes(100).mask(), empty.mask());
    assert!(matches!(
        empty.flatness(&zero, None, 1.0),
        Err(Error::InsufficientData { .. })
    ));
    let v = empty.volume(&zero, None).unwrap();
    assert_eq!((v.net.value, v.area), (0.0, 0.0));
}

#[test]
fn a_bad_grid_mask_or_share_is_an_error() {
    let g = grid(4, 4);
    for bad in [
        HeightGrid {
            step: Vec2f::new(0.0, 1.0),
            ..g
        },
        HeightGrid {
            step: Vec2f::new(1.0, f32::NAN),
            ..g
        },
        HeightGrid {
            origin: Point2f::new(f32::INFINITY, 0.0),
            ..g
        },
        HeightGrid { width: 0, ..g },
        HeightGrid {
            width: usize::MAX,
            height: 2,
            ..g
        },
    ] {
        assert!(matches!(HeightMap::new(bad), Err(Error::InvalidConfig(_))));
    }
    assert!(HeightMap::from_image(g, &Image::new_fill(2, 8, 0.0)).is_err());
    let map = map_of(8, 4, |x, y| Some(x * y));
    let cfg = FitConfig::default();
    let plane = map.plane(None, &cfg).unwrap();
    let turned = Image::new_fill(4, 8, 255u8);
    assert!(matches!(
        map.plane(Some(turned.as_view()), &cfg),
        Err(Error::SizeMismatch {
            expected: 8,
            actual: 4
        })
    ));
    assert!(map.volume(&plane, Some(turned.as_view())).is_err());
    for share in [0.0, -1.0, 1.1, f64::NAN] {
        assert!(matches!(
            map.flatness(&plane, None, share),
            Err(Error::InvalidConfig(_))
        ));
    }
    // A strided mask: every second row of a larger image is not touched.
    let wide = Image::from_fn(20, 4, |x, _| u8::from(x < 4));
    let view = wide.as_view().subview(0, 0, 8, 4).unwrap();
    assert_eq!(map.flatness(&plane, Some(view), 1.0).unwrap().n_cells, 16);
}

/// Labels and their statistics on a mask of the map.
#[test]
fn a_map_goes_into_the_operators_of_images() {
    // A pad with a missing cell in its middle and a missing column beside it.
    let pad = |x: f64, y: f64| (-2.0..0.0).contains(&x) && (14.0..20.0).contains(&y);
    let lost =
        |x: f64, y: f64| (x + 1.0).abs() < 0.05 && (y - 16.4).abs() < 0.1 || (x - 2.0).abs() < 0.05;
    let map = map_of(80, 40, |x, y| {
        (!lost(x, y)).then_some(if pad(x, y) { 0.8 } else { 0.0 })
    });
    let regions = map.between(0.4, f32::INFINITY);
    let labels = label_components(&regions, Connectivity::C8);
    let stats = component_stats(&labels, 1);
    assert_eq!(stats.len(), 1);
    assert_eq!(stats[0].pixel_count, 20 * 15 - 1);
}

/// The heights of a pad of 0.8 mm, columns 20 to 39 and rows 10 to 24, with noise, a missing cell in
/// the pad and column 60 missing.
fn holed() -> HeightMap {
    let e = noise(80 * 40, 9);
    let image = Image::from_fn(80, 40, |c, r| {
        let pad = (20..40).contains(&c) && (10..25).contains(&r);
        if (c, r) == (30, 16) || c == 60 {
            f32::NAN
        } else {
            (if pad { 0.8 } else { 0.0 }) + 0.005 * e[r * 80 + c] as f32
        }
    });
    HeightMap::from_image(grid(80, 40), &image).unwrap()
}

/// Whether `mask` is the pad without its missing cell.
fn is_the_pad(mask: &Image<u8>) -> bool {
    let want = holed().between(0.4, f32::INFINITY);
    want.data().iter().filter(|v| **v > 0).count() == 20 * 15 - 1 && mask.data() == want.data()
}

// What each operator named at `HeightMap::image` does with a missing cell.

#[test]
fn threshold_binary_takes_a_missing_cell_as_background() {
    assert!(is_the_pad(&threshold_binary(holed().image(), 0.4)));
}

#[test]
fn threshold_band_takes_a_missing_cell_as_background() {
    let band = threshold_band(holed().image(), 0.4, f32::INFINITY).unwrap();
    assert!(is_the_pad(&band));
}

#[test]
fn threshold_hysteresis_takes_a_missing_cell_as_background() {
    let mask = threshold_hysteresis(holed().image(), 0.3, 0.7, Connectivity::C8).unwrap();
    assert!(is_the_pad(&mask));
}

#[test]
fn otsu_threshold_leaves_a_missing_cell_out() {
    let level = otsu_threshold(holed().image());
    assert!(
        is_the_pad(&threshold_binary(holed().image(), level)),
        "{level}"
    );
}

#[test]
fn threshold_local_contrast_refuses_a_missing_cell() {
    assert!(matches!(
        threshold_local_contrast(holed().image(), &LocalContrastConfig::default()),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn gray_features_refuse_a_region_with_a_missing_cell() {
    let all = Image::from_fn(80, 40, |_, _| 1u8);
    let labels = label_components(&all, Connectivity::C8);
    assert!(matches!(
        gray_features(&labels, holed().image(), &GrayFeatureConfig::default()),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn iso_contours_refuse_a_missing_cell() {
    assert!(matches!(
        iso_contours(holed().image(), 0.4),
        Err(Error::InvalidConfig(_))
    ));
}

#[test]
fn corr_find_refuses_a_missing_cell() {
    let corner = |x: usize, y: usize| {
        if x > 6 && y > 6 {
            9.0f32
        } else {
            x as f32 * 0.1
        }
    };
    let whole = Rect2f {
        x: 0.0,
        y: 0.0,
        width: 12.0,
        height: 12.0,
    };
    let template = Image::from_fn(12, 12, corner);
    let template = CorrTemplate::from_image(&template, whole, &CorrTemplateConfig::default());
    assert!(matches!(
        find(&template.unwrap(), holed().image(), &CorrConfig::default()),
        Err(Error::Degenerate(_))
    ));
}

#[test]
fn gaussian_spreads_a_missing_cell_over_its_window() {
    let map = holed();
    let soft = gaussian(map.image(), 1.0).unwrap();
    let nan = |i: &Image<f32>| i.data().iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan(map.image()), 41);
    assert!(nan(&soft) > 5 * 40, "{}", nan(&soft));
}

#[test]
fn edge2d_finds_no_edge_beside_a_missing_cell() {
    let map = holed();
    let cfg = Edge2DConfig {
        hysteresis: Hysteresis::Manual {
            low: 0.1,
            high: 0.2,
        },
        ..Edge2DConfig::default()
    };
    let edges = |m: &HeightMap| Edge2DDetector::new().detect(m.image(), &cfg).unwrap();
    let (found, all) = (edges(&map), edges(&map.fill_holes(1)));
    assert!(all.len() >= 60, "{}", all.len());
    let near = |e: &vision_metrology::Edgel| {
        (e.p.x - 60.0).abs() < 2.0 || (e.p - Point2f::new(30.0, 16.0)).norm() < 2.0
    };
    assert!(!found.iter().any(near));
    // The outline of the pad is there.
    assert!(found.len() >= 60, "{}", found.len());
}

#[test]
fn a_caliper_finds_no_edge_at_a_missing_cell() {
    let mut image = holed().image().clone();
    let across = |image: &Image<f32>, x: f32| {
        let rect = MeasureRect {
            center: Point2f::new(x, 15.0),
            angle: 0.0,
            half_len: 6.0,
            half_width: 1.0,
        };
        let cfg = MeasureConfig {
            threshold: 0.05,
            ..MeasureConfig::default()
        };
        let mut caliper = Caliper::rect(rect, cfg).unwrap();
        caliper.measure(image).map(|e| e[0].p.x)
    };
    // The missing cell in the pad lies in this scan, 9 columns from the edge.
    let edge = across(&image, 34.0).unwrap();
    assert!((edge - 39.5).abs() < 0.1, "{edge}");
    image.data_mut()[15 * 80 + 39] = f32::NAN;
    assert_eq!(across(&image, 34.0).unwrap_err(), RejectReason::NoEdge);
}

/// The noise of a volume is that of the cells under the mask, not that of the plate.
#[test]
fn a_volume_states_the_noise_under_its_mask() {
    let cone = |x: f64, y: f64| (x.hypot((y - 18.0) / 4.0) < 1.5).then_some(());
    let mut errors = Vec::new();
    let mut stated = 0.0;
    for seed in 1..=60 {
        let e = noise(80 * 40, seed);
        let at = |x: f64, y: f64| {
            (((x + 4.0) / 0.1).round() + 80.0 * ((y - 10.0) / 0.4).round()) as usize
        };
        let map = map_of(80, 40, |x, y| {
            let r2 = x * x + ((y - 18.0) / 4.0).powi(2);
            let dome = (1.0 - r2 / 2.25).max(0.0);
            let loud = if cone(x, y).is_some() { 0.03 } else { 0.01 };
            Some(dome + loud * e[at(x, y)])
        });
        let on = |inside: bool| {
            Image::from_fn(80, 40, |c, r| {
                let p = map.center(c, r);
                u8::from(cone(f64::from(p.x), f64::from(p.y)).is_some() == inside)
            })
        };
        let plate = map
            .plane(Some(on(false).as_view()), &FitConfig::default())
            .unwrap();
        let net = map.volume(&plate, Some(on(true).as_view())).unwrap().net;
        errors.push(net.value);
        stated += net.sigma.unwrap().powi(2) / 60.0;
    }
    let mean = errors.iter().sum::<f64>() / 60.0;
    let spread = (errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 59.0).sqrt();
    let ratio = stated.sqrt() / spread;
    assert!((0.8..1.35).contains(&ratio), "{ratio}");
}

#[test]
fn a_grid_of_billions_of_cells_is_refused() {
    assert!(matches!(
        HeightMap::new(grid(1 << 16, (1 << 12) + 1)),
        Err(Error::InvalidConfig(_))
    ));
}

/// A map or a mask too narrow to show its own noise takes that of the plane.
#[test]
fn a_volume_of_a_narrow_map() {
    let plane = map_of(80, 40, |_, _| Some(0.0));
    let plane = plane.plane(None, &FitConfig::default()).unwrap();
    for (w, h) in [(1, 1), (1, 40), (2, 30), (3, 3), (40, 1), (4, 4)] {
        let volume = map_of(w, h, |_, _| Some(0.5)).volume(&plane, None).unwrap();
        let want = 0.5 * volume.area;
        assert!((volume.net.value - want).abs() < 1e-6, "{w} by {h}");
        assert!(volume.net.sigma.is_some(), "{w} by {h}");
    }
}
