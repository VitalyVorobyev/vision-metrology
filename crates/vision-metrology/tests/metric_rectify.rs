//! Matching on a tilted plane: the image of a calibrated camera is rectified to the plane first,
//! and the model of the frontal view is found at every tilt, at the same place.
//!
//! The scene is drawn through `ImageToPlane`, not through the `plane_grid_map` under test.

#![cfg(all(feature = "matching", feature = "metric"))]

use nalgebra::{Translation3, UnitQuaternion, Vector3};

use vision_metrology::matching::{
    Refinement, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::metric::{
    CameraModel, ImageToPlane, Plane3, PlaneGrid, Pose3, plane_grid_map,
};
use vision_metrology::warp::Interp;
use vision_metrology::{BorderMode, Image, Point2f, Rect2f};

#[path = "support/shapes.rs"]
mod shapes;
use shapes::{sdf_box, smoothstep};
#[path = "support/thread_counts.rs"]
mod thread_counts;
use thread_counts::ShapeMatcher;

const DARK: f32 = 40.0;
const BRIGHT: f32 = 220.0;

fn sdf_l_shape_mm(p: (f32, f32)) -> f32 {
    let a = sdf_box((p.0, p.1 + 25.0), (35.0, 10.0));
    let b = sdf_box((p.0 + 25.0, p.1), (10.0, 35.0));
    a.min(b)
}

/// An L of light at the plane's origin.
fn pattern_mm(x_mm: f32, y_mm: f32) -> f32 {
    let d = sdf_l_shape_mm((x_mm, y_mm));
    let t = smoothstep(-1.0, 1.0, -d);
    DARK + (BRIGHT - DARK) * t
}

fn camera() -> CameraModel {
    use vision_metrology::metric::{BrownConrady5, PinholeIntrinsics};
    CameraModel {
        intrinsics: PinholeIntrinsics {
            fx: 1200.0,
            fy: 1200.0,
            cx: 320.0,
            cy: 240.0,
            skew: 0.0,
        },
        distortion: BrownConrady5 {
            k1: -0.08,
            k2: 0.01,
            k3: 0.0,
            p1: 0.0005,
            p2: -0.0003,
        },
    }
}

const RAW_W: usize = 640;
const RAW_H: usize = 480;
const STANDOFF_MM: f32 = 700.0;

/// The camera before the plane, which is turned about its x axis.
fn tilted_pose(tilt_deg: f32) -> Pose3 {
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), tilt_deg.to_radians());
    Pose3::from_parts(Translation3::new(0.0, 0.0, STANDOFF_MM), rotation)
}

fn render_raw(camera: &CameraModel, pose: &Pose3) -> Image<u8> {
    let to_mm = ImageToPlane::calibrated(camera, pose, &Plane3::xy());
    Image::from_fn(RAW_W, RAW_H, |x, y| {
        let pixel = Point2f::new(x as f32, y as f32);
        let seen = to_mm.map(pixel);
        seen.map_or(DARK, |p| pattern_mm(p.x, p.y)).round() as u8
    })
}

fn grid() -> PlaneGrid {
    PlaneGrid {
        origin_mm: Point2f::new(-80.0, -80.0),
        mm_per_px: 1.0,
        w: 160,
        h: 160,
    }
}

fn rectify(camera: &CameraModel, pose: &Pose3) -> Image<u8> {
    let raw = render_raw(camera, pose);
    plane_grid_map(camera, pose, &grid()).apply_image(
        &raw,
        Interp::Bilinear,
        BorderMode::Constant(DARK as u8),
    )
}

#[test]
fn rectify_first_finds_the_model_at_every_tilt() {
    let cam = camera();
    let roi = Rect2f {
        x: 15.0,
        y: 15.0,
        width: 130.0,
        height: 130.0,
    };
    let frontal = rectify(&cam, &tilted_pose(0.0));
    let model = ShapeModelBuilder::new()
        .build(&frontal, roi, &ShapeModelConfig::default())
        .expect("a model");
    let cfg = ShapeSearchConfig {
        refinement: Refinement::LeastSquares,
        ..Default::default()
    };
    for tilt in [0.0f32, 10.0, 20.0, 30.0, 40.0] {
        let rectified = rectify(&cam, &tilted_pose(tilt));
        let found = ShapeMatcher::new()
            .find(rectified.as_view(), &model, &cfg)
            .expect("a valid config");
        let best = found.first().expect("the model at every tilt");
        let off = (best.position - model.origin()).norm();
        assert!(best.score > 0.95 && off < 0.05, "{tilt} deg: {best:?}");
    }
}
