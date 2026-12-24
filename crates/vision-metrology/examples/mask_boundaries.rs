//! Example: from a mask to ordered boundary geometry.
//!
//! ## Pipeline
//! 1. Render a 96×96 anti-aliased washer (outer radius 30, bore radius 12) and threshold
//!    it into a mask.
//! 2. `boundaries` traces the outer loop and the bore along pixel-cell boundaries:
//!    half-pixel vertices, the hole linked to its outer loop, the area equal to the pixel
//!    count exactly.
//! 3. `simplify_polyline_rdp` thins the staircase into a short polygon: a prior for an
//!    edge tracker to refine on the native image.
//! 4. `iso_contours` on the grey image, where a soft edge is available, places the same
//!    two boundaries by interpolation.
//!
//! Both outputs are priors: they say where to look, and a measurement is then taken on
//! the image itself.
//!
//! ## Run
//! ```text
//! cargo run -p vision-metrology --example mask_boundaries
//! ```

use vision_metrology::prelude::*;

const CENTRE: (f32, f32) = (47.3, 48.6);
const R_OUTER: f32 = 30.0;
const R_BORE: f32 = 12.0;

/// Worst distance from a set of points to a circle around `CENTRE`.
fn worst_radial_error(points: &[Point2f], radius: f32) -> f32 {
    points
        .iter()
        .map(|p| ((p.x - CENTRE.0).hypot(p.y - CENTRE.1) - radius).abs())
        .fold(0.0, f32::max)
}

fn main() {
    // --- Step 1: an anti-aliased washer, bright on dark ---
    let grey = Image::from_fn(96, 96, |x, y| {
        let d = (x as f32 - CENTRE.0).hypot(y as f32 - CENTRE.1);
        let cover = (R_OUTER - d + 0.5).clamp(0.0, 1.0) * (d - R_BORE + 0.5).clamp(0.0, 1.0);
        (20.0 + 200.0 * cover).round() as u8
    });
    let mask = threshold_binary(&grey, 120);

    // --- Step 2: ordered boundaries on cell boundaries ---
    let labels = label_components(&mask, Connectivity::C8);
    let loops = boundaries(&labels, Connectivity::C8);
    println!("{} loops:", loops.len());
    for l in &loops {
        println!(
            "  label {} {:?} parent {:?}: {} corners, signed area {}, clipped {}",
            l.label,
            l.kind,
            l.parent,
            l.points.len(),
            l.signed_area(),
            l.is_clipped()
        );
    }
    assert_eq!(loops.len(), 2, "one outer loop and one hole");
    let (outer, bore) = (&loops[0], &loops[1]);
    assert_eq!(outer.kind, LoopKind::Outer);
    assert_eq!((bore.kind, bore.parent), (LoopKind::Hole, Some(0)));
    assert!(!outer.is_clipped(), "the washer is inside the image");

    let pixels = f64::from(component_stats(&labels, 1)[0].pixel_count);
    assert_eq!(
        outer.signed_area() + bore.signed_area(),
        pixels,
        "outer area minus the hole is the pixel count, exactly"
    );

    // A crack vertex is a pixel corner: up to a pixel diagonal from the true edge.
    let crack_err = worst_radial_error(&outer.points, R_OUTER);
    println!("outer loop, worst distance to the true circle: {crack_err:.3} px");
    assert!(crack_err < 1.0, "crack vertices within a pixel of the edge");

    // --- Step 3: a short polygon as a tracker prior ---
    let kept = simplify_polyline_rdp(&outer.points, 0.75).expect("a valid epsilon");
    let prior: Vec<Point2f> = kept.iter().map(|&i| outer.points[i]).collect();
    println!(
        "RDP (0.75 px): {} corners -> {} vertices",
        outer.points.len(),
        prior.len()
    );
    assert!(prior.len() * 2 < outer.points.len());

    // --- Step 4: iso-contours where a soft edge exists ---
    let contours = iso_contours(&grey, 120.0).expect("finite pixels");
    assert_eq!(contours.len(), 2);
    assert!(contours.iter().all(|c| c.closed));
    // Sorted by first point: the outer contour starts higher up than the bore.
    let iso_err = worst_radial_error(&contours[0].points, R_OUTER)
        .max(worst_radial_error(&contours[1].points, R_BORE));
    println!("iso-contours, worst distance to the true circles: {iso_err:.3} px");
    assert!(iso_err < 0.15, "interpolated contours follow the soft edge");

    println!("ok");
}
