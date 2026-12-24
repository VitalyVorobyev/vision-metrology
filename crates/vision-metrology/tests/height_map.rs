//! `profile::HeightMap` and `fit::fit_plane` on heights with exact truth. Maps from rendered scans
//! are in `tests/accuracy/laser_features.rs`.

use vision_metrology::corr::{CorrConfig, CorrTemplate, CorrTemplateConfig, find};
use vision_metrology::fit::{FitConfig, FitStatus, RobustLoss, fit_plane};
use vision_metrology::profile::*;
use vision_metrology::segment::{component_stats, iso_contours, label_connected_components};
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

/// What the rest of the library does with a missing cell.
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
    let labels = label_connected_components(&regions, Connectivity::C8);
    let stats = component_stats(&labels, 1);
    assert_eq!(stats.len(), 1);
    assert_eq!(stats[0].pixel_count, 20 * 15 - 1);

    // An image with a missing cell is refused, or gives an answer without that cell: nothing makes
    // a height of it.
    let holed = map.image();
    assert!(matches!(
        iso_contours(holed, 0.4),
        Err(Error::InvalidConfig(_))
    ));
    let square = |x: usize, y: usize| {
        if x > 6 && y > 6 {
            9.0f32
        } else {
            x as f32 * 0.1
        }
    };
    let template = Image::from_fn(12, 12, square);
    let template = CorrTemplate::from_image(
        &template,
        Rect2f {
            x: 0.0,
            y: 0.0,
            width: 12.0,
            height: 12.0,
        },
        &CorrTemplateConfig::default(),
    )
    .unwrap();
    assert!(matches!(
        find(&template, holed, &CorrConfig::default()),
        Err(Error::Degenerate(_))
    ));
    // A Gaussian spreads it over its window.
    let soft = gaussian(holed, 1.0).unwrap();
    let nan = |i: &Image<f32>| i.data().iter().filter(|v| v.is_nan()).count();
    println!(
        "NaN before and after a Gaussian: {} {}",
        nan(holed),
        nan(&soft)
    );
    assert!(nan(&soft) > nan(holed));
    // The gradients around it are NaN and give no edge.
    let cfg = Edge2DConfig::default();
    let mut detector = Edge2DDetector::new();
    let edges = detector.detect(holed, &cfg).unwrap();
    let filled = map.fill_holes(9);
    let all = detector.detect(filled.image(), &cfg).unwrap();
    println!(
        "{} edges, {} with the hole in the pad filled",
        edges.len(),
        all.len()
    );
    assert!(edges.iter().all(|e| e.p.x.is_finite() && e.p.y.is_finite()));
}
