//! A bird's-eye mosaic of three cameras puts every mark where it is on a tilted plane, and takes
//! each pixel from the camera that ADR 0012 names. `examples/birdseye_mosaic.rs` does the same
//! with a real calibration.
#![cfg(feature = "metric")]

use vision_metrology::metric::{
    BrownConrady5, CameraModel, ImageToPlane, PinholeIntrinsics, Plane3, PlaneGrid, Pose3, mosaic,
    plane_to_pixel,
};
use vision_metrology::{Error, Image, Point2f, Point3f, Vec2f, Vec3f};

#[path = "support/shapes.rs"]
mod shapes;
use shapes::smoothstep;

const DARK: f32 = 40.0;
const BRIGHT: f32 = 220.0;
const RADIUS_MM: f32 = 10.0;
/// Dark discs on the plane, mm, seen by the first camera alone, by all three, by the last two
/// and by the last alone.
const DISCS: [(f32, f32); 7] = [
    (-220.0, -60.0),
    (-220.0, 60.0),
    (-30.0, -60.0),
    (30.0, 60.0),
    (140.0, -60.0),
    (220.0, -60.0),
    (220.0, 60.0),
];

fn pattern(p: Point2f) -> f32 {
    let outside = |&(x, y): &(f32, f32)| (p.x - x).hypot(p.y - y) - RADIUS_MM;
    let d = DISCS.iter().map(outside).fold(f32::INFINITY, f32::min);
    BRIGHT + (DARK - BRIGHT) * smoothstep(-1.0, 1.0, -d)
}

const SIZE: (usize, usize) = (640, 480);
const CENTRE: Point2f = Point2f::new(320.0, 240.0);

fn camera(k1: f32, k2: f32) -> CameraModel {
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 900.0,
            fy: 900.0,
            cx: CENTRE.x,
            cy: CENTRE.y,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1,
            k2,
            k3: 0.0,
            p1: 0.0004,
            p2: -0.0002,
        },
    }
}

/// Every pixel of an image of `SIZE`.
fn pixels() -> impl Iterator<Item = Point2f> {
    (0..SIZE.1).flat_map(|y| (0..SIZE.0).map(move |x| Point2f::new(x as f32, y as f32)))
}

fn mm(grid: &PlaneGrid, i: usize) -> Point2f {
    let at = Vec2f::new((i % grid.w) as f32, (i / grid.w) as f32);
    grid.origin_mm + at * grid.mm_per_px
}

#[test]
fn a_mosaic_locates_every_mark_and_takes_the_nearest_camera() {
    // A plane that is tilted in the reference frame and passes 40 mm from its origin.
    let plane = Plane3 {
        n: Vec3f::new(0.2, -0.3, 0.933).normalize(),
        d: 40.0,
    };
    let on_plane = plane.reference_from_plane();
    let camera = camera(-0.06, 0.008);
    // The cameras look at the plane from 500 mm, the outer two at an angle.
    let poses = [(-80.0, 0.05), (0.0, 0.0), (80.0, -0.05)].map(|(x, tilt)| {
        let from_plane = Pose3::new(Vec3f::new(-x, 0.0, 500.0), Vec3f::new(0.0, tilt, 0.0));
        from_plane * on_plane.inverse()
    });
    // `ImageToPlane` is asked about the tilted plane, and `mosaic` about z = 0.
    let images = poses.map(|pose| {
        let to_mm = ImageToPlane::calibrated(&camera, &pose, &plane);
        Image::from_fn(SIZE.0, SIZE.1, |x, y| {
            let pixel = Point2f::new(x as f32, y as f32);
            let seen = to_mm.map(pixel).expect("the plane");
            pattern(seen).round() as u8
        })
    });
    let cameras = poses.map(|pose| (camera, pose * on_plane));
    let grid = PlaneGrid::covering(&cameras, &[SIZE; 3], 0.01, 560).expect("a grid");
    let out = mosaic(&cameras, &images, &grid, 7).expect("a mosaic");
    assert_eq!(out.views.len(), 3);

    let (mut covered, mut wrong) = (0, 0);
    for (i, (&value, &source)) in out.image.data().iter().zip(out.source.data()).enumerate() {
        // Which cameras show the point, and how far from the centre of the image.
        let away = cameras.map(|(camera, pose)| {
            plane_to_pixel(&camera, &pose, mm(&grid, i))
                .filter(|p| {
                    (0.0..=(SIZE.0 - 1) as f32).contains(&p.x)
                        && (0.0..=(SIZE.1 - 1) as f32).contains(&p.y)
                })
                .map_or(f32::INFINITY, |p| (p - CENTRE).norm())
        });
        let nearest = away.iter().copied().fold(f32::INFINITY, f32::min);
        match cameras.get(usize::from(source)) {
            Some(_) => {
                covered += 1;
                wrong += usize::from(away[usize::from(source)] > nearest + 1e-3);
                assert_eq!(value, out.views[usize::from(source)].image.data()[i]);
            }
            None => {
                assert_eq!((source, value), (255, 7));
                // Up to rounding at the border of an image.
                wrong += usize::from(nearest.is_finite());
            }
        }
    }
    assert!(covered > grid.w * grid.h * 8 / 10, "{covered} covered");
    assert!(wrong <= 2, "{wrong} pixels from another camera");

    for (x, y) in DISCS {
        let (mut sum, mut at) = (0.0, [0.0, 0.0]);
        for (i, &v) in out.image.data().iter().enumerate() {
            let p = mm(&grid, i);
            if (p.x - x).abs() < 16.0 && (p.y - y).abs() < 16.0 {
                let w = f64::from(BRIGHT - f32::from(v));
                sum += w;
                at[0] += w * f64::from(p.x - x);
                at[1] += w * f64::from(p.y - y);
            }
        }
        let off = (at[0] / sum).hypot(at[1] / sum);
        println!("disc ({x}, {y}): {off:.4} mm off");
        assert!(off < 0.02, "({x}, {y}): {off} mm");
    }
}

/// Two cameras that see the same thing: every pixel is a tie.
#[test]
fn the_first_of_equal_cameras_wins() {
    let both = [(camera(0.0, 0.0), Pose3::translation(0.0, 0.0, 500.0)); 2];
    let images = [1u16, 2].map(|v| Image::new_fill(SIZE.0, SIZE.1, v));
    let grid = PlaneGrid::covering(&both, &[SIZE; 2], 0.0, 40).expect("a grid");
    let out = mosaic(&both, &images, &grid, 0).expect("a mosaic");
    assert!(out.source.data().contains(&0) && !out.source.data().contains(&1));

    let missing = mosaic(&both, &images[..1], &grid, 0);
    assert!(matches!(missing, Err(Error::SizeMismatch { .. })));
    let none = mosaic(&[], &images[..0], &grid, 0);
    assert!(matches!(none, Err(Error::InsufficientData { .. })));
    let empty = mosaic(&both, &images, &PlaneGrid { h: 0, ..grid }, 0);
    assert!(matches!(empty, Err(Error::InvalidConfig(_))));
}

/// `source` has a number for 255 cameras: 0 to 254.
#[test]
fn a_mosaic_takes_255_cameras() {
    // Only the last one sees the plane.
    let mut cameras = vec![(camera(0.0, 0.0), Pose3::translation(0.0, 0.0, -500.0)); 256];
    cameras[254].1 = Pose3::translation(0.0, 0.0, 500.0);
    let images = vec![Image::new_fill(8, 8, 1u8); 256];
    let grid = PlaneGrid {
        origin_mm: Point2f::new(-177.0, -132.0),
        mm_per_px: 0.5,
        w: 4,
        h: 4,
    };
    let out = mosaic(&cameras[..255], &images[..255], &grid, 0).expect("a mosaic");
    assert!(out.source.data().contains(&254));
    let more = mosaic(&cameras, &images, &grid, 0);
    assert!(matches!(more, Err(Error::InvalidConfig(_))));
}

/// The frame of a plane is that of `ImageToPlane`: the same place, by the other way.
#[test]
fn a_plane_has_the_frame_of_image_to_plane() {
    let (camera, pose) = (camera(-0.06, 0.008), Pose3::translation(10.0, -20.0, 500.0));
    assert_eq!(Plane3::xy().reference_from_plane(), Pose3::identity());
    for (n, d) in [
        ([0.3, -0.2, 0.9], 60.0),
        ([0.0, 0.0, -1.0], 30.0),
        // Nearly along x, where the frame takes y instead.
        ([0.95, 0.0, 0.4], 100.0),
    ] {
        let plane = Plane3 {
            n: Vec3f::from(n).normalize(),
            d,
        };
        let frame = plane.reference_from_plane();
        let to_mm = ImageToPlane::calibrated(&camera, &pose, &plane);
        for pixel in [(50.0, 60.0), (600.0, 100.0), (320.0, 240.0), (200.0, 450.0)] {
            let pixel = Point2f::new(pixel.0, pixel.1);
            let at = to_mm.map(pixel).expect("the plane");
            let on = frame * Point3f::new(at.x, at.y, 0.0);
            let off = plane.n.dot(&on.coords) + plane.d;
            assert!(off.abs() < 1e-3, "{n:?}: {off} mm off the plane");
            let back = plane_to_pixel(&camera, &(pose * frame), at).expect("in view");
            assert!((back - pixel).norm() < 2e-3, "{n:?}: {back} != {pixel}");
        }
    }
}

/// The grid spans what all pixels of all images see, no less and no more than the margin.
#[test]
fn a_grid_covers_what_the_cameras_see() {
    let tilted =
        |x: f32, tilt: f32| Pose3::new(Vec3f::new(x, 0.0, 500.0), Vec3f::new(0.0, tilt, 0.1));
    for (name, cameras, margin) in [
        (
            "two views",
            vec![
                (camera(-0.06, 0.008), tilted(-60.0, 0.3)),
                (camera(0.0, 0.0), tilted(90.0, -0.4)),
            ],
            0.0,
        ),
        ("margin", vec![(camera(0.0, 0.0), tilted(0.0, 0.0))], 0.15),
        (
            "one looks away",
            vec![
                (camera(0.0, 0.0), tilted(0.0, 0.2)),
                (camera(0.0, 0.0), Pose3::translation(0.0, 0.0, -500.0)),
            ],
            0.02,
        ),
    ] {
        let (mut low, mut high) = (Point2f::new(1e9, 1e9), Point2f::new(-1e9, -1e9));
        for (camera, pose) in &cameras {
            let to_mm = ImageToPlane::calibrated(camera, pose, &Plane3::xy());
            for p in pixels().filter_map(|p| to_mm.map(p)) {
                low = low.inf(&p);
                high = high.sup(&p);
            }
        }
        let extent = high - low;
        let sizes = vec![SIZE; cameras.len()];
        let grid = PlaneGrid::covering(&cameras, &sizes, margin, 400).expect("a grid");
        assert_eq!(grid.w, 400);
        let got = Vec2f::new(grid.w as f32, grid.h as f32) * grid.mm_per_px;
        // The height is a whole number of pixels.
        for axis in 0..2 {
            let within = [0.05, 0.05 + 0.5 * grid.mm_per_px][axis];
            let start = low[axis] - margin * extent[axis];
            let off = grid.origin_mm[axis] - start;
            let size = got[axis] - (1.0 + 2.0 * margin) * extent[axis];
            println!("{name}, axis {axis}: starts {off:+.3} mm off, {size:+.3} mm larger");
            assert!(
                off.abs() < within && size.abs() < within,
                "{name}, axis {axis}"
            );
        }
    }
    // This lens folds back 245 px from its centre, so the ends of the image have no ray. It sees
    // up to 1 / √−3k₁ off its axis.
    let mut short = camera(-2.0, 0.0);
    (short.distortion.p1, short.distortion.p2) = (0.0, 0.0);
    let grid = PlaneGrid::covering(&[(short, tilted(0.0, 0.0))], &[SIZE], 0.0, 400);
    let grid = grid.expect("a grid");
    let reach = 500.0 / 6f32.sqrt();
    println!("short lens: from {} mm, not {}", grid.origin_mm.x, -reach);
    assert!((grid.origin_mm.x + reach).abs() < 0.5);
    assert!((400.0 * grid.mm_per_px - 2.0 * reach).abs() < 1.0);

    let one = [(camera(0.0, 0.0), Pose3::translation(0.0, 0.0, 500.0))];
    let away = [(camera(0.0, 0.0), Pose3::translation(0.0, 0.0, -500.0))];
    let covering = |c: &[(CameraModel, Pose3)], n: usize, margin: f32, w: usize| {
        PlaneGrid::covering(c, &vec![SIZE; n], margin, w)
    };
    assert!(matches!(
        covering(&away, 1, 0.0, 9),
        Err(Error::Degenerate(_))
    ));
    // A line or a point of the plane, with the rounding of a coordinate across it. The lens has no
    // distortion, which would bend the line.
    let mut straight = camera(0.0, 0.0);
    straight.distortion = BrownConrady5::default();
    for z in [90.0, 500.0, 7000.0] {
        for (size, at) in [
            ((1, 961), 0.0),
            ((961, 1), 3000.0),
            ((1, 2), 0.0),
            ((1, 1), 70.0),
        ] {
            let two = [0.0, 1e-5].map(|x| (straight, Pose3::translation(at + x, at, z)));
            let got = PlaneGrid::covering(&two, &[size; 2], 0.02, 800);
            assert!(
                matches!(got, Err(Error::Degenerate(_))),
                "{size:?}, {z} mm: {got:?}"
            );
        }
        let few = PlaneGrid::covering(&one, &[(2, 3)], 0.0, 2).expect("an area");
        assert_eq!((few.w, few.h), (2, 4));
    }
    assert!(matches!(
        covering(&one, 2, 0.0, 9),
        Err(Error::SizeMismatch { .. })
    ));
    for (margin, w) in [(0.0, 0), (-0.1, 9), (f32::NAN, 9)] {
        let got = covering(&one, 1, margin, w);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{margin}, {w}");
    }
}
