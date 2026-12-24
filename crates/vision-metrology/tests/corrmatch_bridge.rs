//! Pins the coordinate and angle conventions of the corrmatch bridge that `examples/pose_audit`
//! uses. A mismatch, such as an anchor at the corner or the other sign of the angle, runs
//! without an error and gives numbers that look small.

#[path = "../examples/common/corr.rs"]
mod corr;

use corrmatch::{
    CompileConfig, MatchConfig as CorrMatchConfig, Matcher as CorrMatcher, RotationSearch,
    Template as CorrTemplate,
};
use vision_metrology::matching::{ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig};
use vision_metrology::{Image, Point2f, Rect2f};

#[path = "support/shapes.rs"]
mod shapes;
use shapes::{sdf_box, smoothstep};
#[path = "support/thread_counts.rs"]
mod thread_counts;
use thread_counts::ShapeMatcher;

const W: usize = 480;
const H: usize = 360;

/// Anti-aliased L-bracket (same construction as the shape-matching tests).
fn bracket(cx: f32, cy: f32, angle: f32) -> Image<u8> {
    let (sn, cs) = angle.sin_cos();
    let mut data = vec![0u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let mx = cs * dx + sn * dy;
            let my = -sn * dx + cs * dy;
            let sdf =
                sdf_box((mx, my + 22.0), (30.0, 8.0)).min(sdf_box((mx + 22.0, my), (8.0, 30.0)));
            let t = smoothstep(-1.0, 1.0, -sdf);
            data[y * W + x] = (40.0 + 170.0 * t).round() as u8;
        }
    }
    Image::from_vec(W, H, data).expect("valid image")
}

const REF_C: (f32, f32) = (140.0, 120.0);
const ROI: Rect2f = Rect2f {
    x: 96.0,
    y: 76.0,
    width: 88.0,
    height: 88.0,
};

fn corr_search(scene: &Image<u8>, reference: &Image<u8>) -> corrmatch::Match {
    let (tpl, tw, th) = corr::roi_patch(reference, ROI);
    let template = CorrTemplate::new(tpl, tw, th).expect("template");
    let poses = CompileConfig::default().with_rotation(RotationSearch::default());
    let compiled = template.compile(&poses).expect("compile");
    let matcher = CorrMatcher::new(compiled, CorrMatchConfig::default()).expect("valid config");
    let view = corrmatch::ImageView::from_slice(scene.data(), scene.width(), scene.height())
        .expect("scene view");
    let found = matcher.best_match(view).expect("valid image");
    found.expect("corrmatch finds")
}

/// The bridge maps both matchers onto each other and onto the truth, and scores the pose they
/// agree on far above a wrong one.
#[test]
fn the_two_matchers_agree_through_the_bridge() {
    let reference = bracket(REF_C.0, REF_C.1, 0.0);
    let roi_center = corr::roi_center(&reference, ROI);
    let (tw, th) = (ROI.width as usize, ROI.height as usize);
    let truth_angle = 18f32.to_radians();
    let scene = bracket(261.0, 173.0, truth_angle);

    let model = ShapeModelBuilder::new()
        .build(&reference, ROI, &ShapeModelConfig::default())
        .expect("model");
    let found = ShapeMatcher::new()
        .find(&scene, &model, &ShapeSearchConfig::default())
        .expect("a valid config");
    let m = found.first().expect("shape match");
    let shape_center = m.pose * roi_center;
    assert!((m.angle() - truth_angle).abs() < 0.02);

    let cm = corr_search(&scene, &reference);
    let corr_center = corr::corr_to_center(cm.x, cm.y, tw, th);
    let apart = (shape_center - corr_center).norm();
    assert!(apart < 0.4, "{shape_center} and {corr_center}");
    // corrmatch reports degrees.
    let turned = cm.angle_deg - truth_angle.to_degrees();
    assert!(turned.abs() < 3.0, "corrmatch is {turned} deg off");
    let tl = corr::center_to_corr_topleft(corr_center, tw, th);
    assert!((tl.x - cm.x).abs() < 1e-4 && (tl.y - cm.y).abs() < 1e-4);

    let zncc = |dx: f32, turn: f32| {
        let at = Point2f::new(shape_center.x + dx, shape_center.y);
        let angle = m.angle().to_degrees() + turn;
        corr::zncc_at_pose(&scene, &reference, ROI, at, angle).expect("inside")
    };
    let good = zncc(0.0, 0.0);
    assert!(good > 0.9, "{good}");
    for (dx, turn) in [(0.0, 90.0), (25.0, 0.0)] {
        let bad = zncc(dx, turn);
        assert!(
            bad < good - 0.3,
            "{dx} px, {turn} deg: {bad} against {good}"
        );
    }
}
