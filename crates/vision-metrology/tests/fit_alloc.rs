//! Allocation gate for the plain line and circle fits: contour segmentation runs them per
//! candidate span, so each allocates only the index list it returns (invariant 6).
#[path = "support/alloc.rs"]
mod alloc;

use vision_metrology::fit::{FitConfig, fit_circle, fit_line};
use vision_metrology::{Circle2f, Point2f};

#[test]
fn plain_fits_allocate_only_their_output() {
    let circle = Circle2f {
        center: Point2f::new(80.0, 60.0),
        radius: 30.0,
    };
    let arc: Vec<Point2f> = (0..200).map(|i| circle.point_at(i as f32 * 0.02)).collect();
    let cfg = FitConfig::default();
    let output_bytes = arc.len() * size_of::<u32>();

    let (n, fit, bytes) = alloc::count(|| fit_circle(&arc, &cfg));
    assert_eq!((n, bytes), (1, output_bytes), "circle fit");
    assert_eq!(fit.expect("fits").n_used, arc.len());

    let (n, fit, bytes) = alloc::count(|| fit_line(&arc, &cfg));
    assert_eq!((n, bytes), (1, output_bytes), "line fit");
    assert_eq!(fit.expect("fits").n_used, arc.len());
}
