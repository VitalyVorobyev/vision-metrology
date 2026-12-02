//! `segment::boundaries` and `segment::iso_contours`: topology, conventions and exact
//! geometry on small masks whose answers can be read off the picture.

use vision_metrology::contour::Connectivity;
use vision_metrology::segment::{
    BoundaryLoop, CcLabel, IsoContour, LoopKind, boundaries, boundaries_of_mask, component_stats,
    iso_contours, label_connected_components,
};
use vision_metrology::{Error, Image, Point2f};

/// A mask from rows of text: `#` is foreground.
fn mask(rows: &[&str]) -> Image<u8> {
    let w = rows[0].len();
    Image::from_fn(w, rows.len(), |x, y| {
        if rows[y].as_bytes()[x] == b'#' {
            255
        } else {
            0
        }
    })
}

/// A label map from rows of digits.
fn labels(rows: &[&str]) -> CcLabel {
    let w = rows[0].len();
    let label_map = Image::from_fn(w, rows.len(), |x, y| {
        u32::from(rows[y].as_bytes()[x] - b'0')
    });
    let num_labels = label_map.data().iter().copied().max().unwrap_or(0);
    CcLabel {
        label_map,
        num_labels,
    }
}

fn xy(l: &BoundaryLoop) -> Vec<(f32, f32)> {
    l.points.iter().map(|p| (p.x, p.y)).collect()
}

fn pts(c: &IsoContour) -> Vec<(f32, f32)> {
    c.points.iter().map(|p| (p.x, p.y)).collect()
}

/// Interpolated vertices, to rounding.
fn assert_pts(c: &IsoContour, expected: &[(f32, f32)]) {
    assert_eq!(c.points.len(), expected.len());
    for (p, e) in c.points.iter().zip(expected) {
        assert!(
            (p.x - e.0).abs() < 1e-6 && (p.y - e.1).abs() < 1e-6,
            "expected {expected:?}, got {:?}",
            pts(c)
        );
    }
}

/// The structural promises every loop keeps.
fn check_loop(l: &BoundaryLoop) {
    let n = l.points.len();
    assert!(n >= 4 && n.is_multiple_of(2), "a rectilinear loop, got {n}");
    assert_eq!(l.on_border.len(), n);
    for i in 0..n {
        let (a, b) = (l.points[i], l.points[(i + 1) % n]);
        assert_eq!(a.x.fract().abs(), 0.5, "half-pixel x, got {}", a.x);
        assert_eq!(a.y.fract().abs(), 0.5, "half-pixel y, got {}", a.y);
        assert!(
            (a.x == b.x) != (a.y == b.y),
            "axis-aligned, non-degenerate segment {a:?} -> {b:?}"
        );
        // Start vertex: top-most, then left-most.
        assert!((a.y, a.x) >= (l.points[0].y, l.points[0].x));
    }
    match l.kind {
        LoopKind::Outer => assert!(l.signed_area() > 0.0 && l.parent.is_none()),
        LoopKind::Hole => assert!(l.signed_area() < 0.0 && l.parent.is_some()),
        _ => unreachable!(),
    }
}

#[test]
fn single_pixel_is_its_cell() {
    let loops = boundaries_of_mask(mask(&["....", "..#.", "...."]), Connectivity::C8);
    assert_eq!(loops.len(), 1);
    let l = &loops[0];
    check_loop(l);
    assert_eq!((l.label, l.kind, l.parent), (1, LoopKind::Outer, None));
    // Clockwise on screen from the top-left corner of pixel (2, 1).
    assert_eq!(xy(l), [(1.5, 0.5), (2.5, 0.5), (2.5, 1.5), (1.5, 1.5)]);
    assert_eq!(l.signed_area(), 1.0);
    assert!(!l.is_clipped());
}

#[test]
fn rectangle_keeps_only_its_corners() {
    let img = Image::from_fn(12, 9, |x, y| {
        u8::from((2..9).contains(&x) && (3..7).contains(&y))
    });
    let loops = boundaries_of_mask(&img, Connectivity::C4);
    assert_eq!(loops.len(), 1);
    check_loop(&loops[0]);
    assert_eq!(
        xy(&loops[0]),
        [(1.5, 2.5), (8.5, 2.5), (8.5, 6.5), (1.5, 6.5)]
    );
    assert_eq!(loops[0].signed_area(), 28.0, "7 x 4 pixels");
}

#[test]
fn concave_polygon() {
    let img = mask(&[
        ".......", //
        ".###...", //
        ".###...", //
        ".#####.", //
        ".#####.", //
        ".......",
    ]);
    for c in [Connectivity::C4, Connectivity::C8] {
        let loops = boundaries_of_mask(&img, c);
        assert_eq!(loops.len(), 1);
        check_loop(&loops[0]);
        assert_eq!(
            xy(&loops[0]),
            [
                (0.5, 0.5),
                (3.5, 0.5),
                (3.5, 2.5),
                (5.5, 2.5),
                (5.5, 4.5),
                (0.5, 4.5)
            ]
        );
        assert_eq!(loops[0].signed_area(), 16.0);
    }
}

#[test]
fn nested_holes_and_island() {
    // A ring, an island in its hole, and a hole in the island.
    let img = mask(&[
        ".........", //
        ".#######.", //
        ".#.....#.", //
        ".#.###.#.", //
        ".#.#.#.#.", //
        ".#.###.#.", //
        ".#.....#.", //
        ".#######.", //
        ".........",
    ]);
    let loops = boundaries_of_mask(&img, Connectivity::C8);
    loops.iter().for_each(check_loop);
    let summary: Vec<_> = loops
        .iter()
        .map(|l| (l.label, l.kind, l.parent, l.signed_area()))
        .collect();
    assert_eq!(
        summary,
        [
            (1, LoopKind::Outer, None, 49.0),
            (1, LoopKind::Hole, Some(0), -25.0),
            (2, LoopKind::Outer, None, 9.0),
            (2, LoopKind::Hole, Some(2), -1.0),
        ]
    );
    // A hole starts at its top-left vertex too, and runs counter-clockwise on screen.
    assert_eq!(
        xy(&loops[1]),
        [(1.5, 1.5), (1.5, 6.5), (6.5, 6.5), (6.5, 1.5)]
    );
}

#[test]
fn one_label_with_several_outer_loops_links_holes_to_the_innermost() {
    // The same picture with ring and island sharing a label, as an external model or a
    // merged labelling may give. The inner hole belongs to the island, not to the ring.
    let cl = labels(&[
        "000000000",
        "011111110",
        "010000010",
        "010111010",
        "010101010",
        "010111010",
        "010000010",
        "011111110",
        "000000000",
    ]);
    let loops = boundaries(&cl, Connectivity::C8);
    loops.iter().for_each(check_loop);
    let summary: Vec<_> = loops
        .iter()
        .map(|l| (l.kind, l.parent, l.signed_area()))
        .collect();
    assert_eq!(
        summary,
        [
            (LoopKind::Outer, None, 49.0),
            (LoopKind::Hole, Some(0), -25.0),
            (LoopKind::Outer, None, 9.0),
            (LoopKind::Hole, Some(2), -1.0),
        ]
    );
}

#[test]
fn adjacent_labels_each_get_their_own_boundary() {
    // Two regions sharing an edge, as a watershed gives: the shared edge is in both.
    let cl = labels(&["1122", "1122"]);
    let loops = boundaries(&cl, Connectivity::C4);
    assert_eq!(loops.len(), 2);
    assert_eq!(
        xy(&loops[0]),
        [(-0.5, -0.5), (1.5, -0.5), (1.5, 1.5), (-0.5, 1.5)]
    );
    assert_eq!(loops[0].on_border, [true, false, true, true]);
    assert_eq!(
        xy(&loops[1]),
        [(1.5, -0.5), (3.5, -0.5), (3.5, 1.5), (1.5, 1.5)]
    );
    assert_eq!(loops[1].on_border, [true, true, true, false]);
}

#[test]
fn diagonal_contact_c8_is_one_loop_through_the_vertex_twice() {
    let img = mask(&["....", ".#..", "..#.", "...."]);
    let loops = boundaries_of_mask(&img, Connectivity::C8);
    assert_eq!(loops.len(), 1);
    check_loop(&loops[0]);
    assert_eq!(
        xy(&loops[0]),
        [
            (0.5, 0.5),
            (1.5, 0.5),
            (1.5, 1.5),
            (2.5, 1.5),
            (2.5, 2.5),
            (1.5, 2.5),
            (1.5, 1.5),
            (0.5, 1.5)
        ]
    );
    assert_eq!(loops[0].signed_area(), 2.0);
}

#[test]
fn diagonal_contact_c4_is_two_loops() {
    let img = mask(&["....", ".#..", "..#.", "...."]);
    let loops = boundaries_of_mask(&img, Connectivity::C4);
    assert_eq!(loops.len(), 2);
    loops.iter().for_each(check_loop);
    assert_eq!((loops[0].label, loops[1].label), (1, 2));
    assert_eq!(
        xy(&loops[0]),
        [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    );
    assert_eq!(
        xy(&loops[1]),
        [(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]
    );
}

#[test]
fn diagonal_holes_take_the_complementary_connectivity() {
    let img = mask(&[
        "######", //
        "######", //
        "##.###", //
        "###.##", //
        "######", //
        "######",
    ]);
    // C8 foreground, C4 background: two separate holes.
    let c8 = boundaries_of_mask(&img, Connectivity::C8);
    c8.iter().for_each(check_loop);
    assert_eq!(c8.len(), 3);
    assert_eq!(c8[1].signed_area(), -1.0);
    assert_eq!(c8[2].signed_area(), -1.0);
    assert_eq!((c8[1].parent, c8[2].parent), (Some(0), Some(0)));
    assert_eq!(xy(&c8[1])[0], (1.5, 1.5));
    assert_eq!(xy(&c8[2])[0], (2.5, 2.5));

    // C4 foreground, C8 background: one hole, its loop through the vertex twice.
    let c4 = boundaries_of_mask(&img, Connectivity::C4);
    c4.iter().for_each(check_loop);
    assert_eq!(c4.len(), 2);
    assert_eq!(c4[1].signed_area(), -2.0);
    assert_eq!(c4[1].points.len(), 8);
    let twice = c4[1]
        .points
        .iter()
        .filter(|p| **p == Point2f::new(2.5, 2.5))
        .count();
    assert_eq!(twice, 2);
}

/// A `w x h` rectangle of foreground at `(x0, y0)` in an 8 x 6 image.
fn rect(x0: usize, y0: usize, w: usize, h: usize) -> Vec<BoundaryLoop> {
    let img = Image::from_fn(8, 6, |x, y| {
        u8::from((x0..x0 + w).contains(&x) && (y0..y0 + h).contains(&y))
    });
    boundaries_of_mask(&img, Connectivity::C8)
}

#[test]
fn clipped_by_each_border_and_by_a_corner() {
    // Segments run top, right, bottom, left from the top-left vertex.
    let cases: [(_, [bool; 4]); 6] = [
        (rect(2, 0, 3, 2), [true, false, false, false]),
        (rect(6, 2, 2, 2), [false, true, false, false]),
        (rect(2, 4, 3, 2), [false, false, true, false]),
        (rect(0, 2, 2, 2), [false, false, false, true]),
        (rect(0, 0, 3, 2), [true, false, false, true]),
        (rect(5, 3, 3, 3), [false, true, true, false]),
    ];
    for (loops, expected) in cases {
        assert_eq!(loops.len(), 1);
        check_loop(&loops[0]);
        assert_eq!(loops[0].on_border, expected);
        assert!(loops[0].is_clipped());
    }
    // The border run is on the outer cell edge of the border pixels.
    assert_eq!(rect(0, 0, 3, 2)[0].points[0], Point2f::new(-0.5, -0.5));
    assert!(!rect(1, 1, 3, 2)[0].is_clipped());
}

#[test]
fn a_notch_in_a_border_run_splits_the_flags() {
    // The top border run is interrupted by a background pixel on the border.
    let loops = boundaries_of_mask(mask(&["##.##", "#####"]), Connectivity::C8);
    assert_eq!(loops.len(), 1);
    check_loop(&loops[0]);
    assert_eq!(
        xy(&loops[0]),
        [
            (-0.5, -0.5),
            (1.5, -0.5),
            (1.5, 0.5),
            (2.5, 0.5),
            (2.5, -0.5),
            (4.5, -0.5),
            (4.5, 1.5),
            (-0.5, 1.5)
        ]
    );
    assert_eq!(
        loops[0].on_border,
        [true, false, false, false, true, true, true, true]
    );
    assert_eq!(loops[0].signed_area(), 9.0);
}

#[test]
fn all_foreground_is_the_image_rectangle_all_on_the_border() {
    let loops = boundaries_of_mask(Image::new_fill(7, 5, 1u8), Connectivity::C4);
    assert_eq!(loops.len(), 1);
    assert_eq!(
        xy(&loops[0]),
        [(-0.5, -0.5), (6.5, -0.5), (6.5, 4.5), (-0.5, 4.5)]
    );
    assert_eq!(loops[0].on_border, [true; 4]);
    assert_eq!(loops[0].signed_area(), 35.0);
}

#[test]
fn empty_and_background_images_have_no_loops() {
    let empty = Image::<u8>::from_vec(0, 0, vec![]).unwrap();
    assert!(boundaries_of_mask(&empty, Connectivity::C8).is_empty());
    assert!(boundaries_of_mask(Image::new_fill(6, 4, 0u8), Connectivity::C8).is_empty());
}

/// A seeded blotchy mask with holes, islands and diagonal contacts (invariant 12).
fn blotches(w: usize, h: usize, seed: u64) -> Image<u8> {
    Image::from_fn(w, h, |x, y| {
        let mut s = seed
            ^ (x as u64 / 2).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64 / 2).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ ((x as u64 * 7 + y as u64 * 13) % 5);
        s ^= s >> 31;
        s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s ^= s >> 29;
        u8::from(s % 100 < 58)
    })
}

#[test]
fn area_is_the_pixel_count_and_each_component_has_one_outer_loop() {
    for seed in 0..6 {
        let img = blotches(61, 47, seed);
        for c in [Connectivity::C4, Connectivity::C8] {
            let cl = label_connected_components(&img, c);
            let loops = boundaries(&cl, c);
            loops.iter().for_each(check_loop);
            let stats = component_stats(&cl, 1);
            let mut holes = 0;
            for s in &stats {
                let own: Vec<_> = loops.iter().filter(|l| l.label == s.label).collect();
                let outers = own.iter().filter(|l| l.kind == LoopKind::Outer).count();
                assert_eq!(outers, 1, "label {} under {c:?}", s.label);
                let area: f64 = own.iter().map(|l| l.signed_area()).sum();
                assert_eq!(area, f64::from(s.pixel_count), "label {}", s.label);
                holes += own.len() - 1;
            }
            assert!(holes > 5, "the fixture has holes, got {holes}");
            // Order: by label, outer first, holes by start vertex; parents point back.
            for (i, l) in loops.iter().enumerate() {
                if let Some(p) = l.parent {
                    assert!(p < i && loops[p].kind == LoopKind::Outer);
                    assert_eq!(loops[p].label, l.label);
                }
                if i > 0 {
                    let prev = &loops[i - 1];
                    assert!(prev.label <= l.label);
                    if prev.kind == LoopKind::Hole && l.kind == LoopKind::Hole {
                        let (a, b) = (prev.points[0], l.points[0]);
                        assert!((a.y, a.x) < (b.y, b.x), "holes in raster order");
                    }
                }
            }
            assert_eq!(boundaries(&cl, c), loops, "deterministic");
        }
    }
}

#[test]
fn mismatched_connectivity_still_gives_exact_area() {
    // C8 labels traced as C4: the component splits into two outer loops of one label.
    let img = mask(&["....", ".#..", "..#.", "...."]);
    let cl = label_connected_components(&img, Connectivity::C8);
    let loops = boundaries(&cl, Connectivity::C4);
    assert_eq!(loops.len(), 2);
    assert!(loops.iter().all(|l| l.label == 1 && l.signed_area() == 1.0));
}

// ── iso-contours ─────────────────────────────────────────────────────────

fn shoelace(c: &IsoContour) -> f64 {
    let n = c.points.len();
    (0..n)
        .map(|i| {
            let (a, b) = (c.points[i], c.points[(i + 1) % n]);
            f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y)
        })
        .sum::<f64>()
        * 0.5
}

/// A disc whose value falls linearly through 0.5 at the radius, over one pixel.
fn soft_disc(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Image<f32> {
    Image::from_fn(w, h, |x, y| {
        let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
        (r - d + 0.5).clamp(0.0, 1.0)
    })
}

#[test]
fn analytic_disc_is_one_clockwise_loop_on_the_circle() {
    let (cx, cy, r) = (20.3f32, 18.7f32, 11.4f32);
    let contours = iso_contours(soft_disc(40, 40, cx, cy, r), 0.5).unwrap();
    assert_eq!(contours.len(), 1);
    let c = &contours[0];
    assert!(c.closed);
    let worst = c
        .points
        .iter()
        .map(|p| (((p.x - cx).powi(2) + (p.y - cy).powi(2)).sqrt() - r).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 0.1, "vertices on the circle, worst {worst} px");
    let area = shoelace(c);
    let truth = std::f64::consts::PI * f64::from(r * r);
    assert!(area > 0.0, "inside on the right: clockwise on screen");
    assert!((area / truth - 1.0).abs() < 0.01, "area {area} vs {truth}");
    // Starts at the top-most vertex.
    assert!(c.points.iter().all(|p| p.y >= c.points[0].y));
    // Every vertex is on a cell edge.
    assert!(
        c.points
            .iter()
            .all(|p| p.x.fract() == 0.0 || p.y.fract() == 0.0)
    );
}

#[test]
fn saddle_cell_follows_the_centre_average() {
    // Inside corners on the main diagonal; the centre average is 0.5.
    let img = Image::from_vec(2, 2, vec![1.0f32, 0.0, 0.0, 1.0]).unwrap();

    // Level below the average: the inside corners are joined through the centre, and each
    // contour cuts off one outside corner.
    let joined = iso_contours(&img, 0.4).unwrap();
    assert_eq!(joined.len(), 2);
    assert!(joined.iter().all(|c| !c.closed));
    assert_pts(&joined[0], &[(0.6, 0.0), (1.0, 0.4)]);
    assert_pts(&joined[1], &[(0.4, 1.0), (0.0, 0.6)]);

    // Level above the average: each contour cuts off one inside corner.
    let split = iso_contours(&img, 0.6).unwrap();
    assert_eq!(split.len(), 2);
    assert_pts(&split[0], &[(0.4, 0.0), (0.0, 0.4)]);
    assert_pts(&split[1], &[(0.6, 1.0), (1.0, 0.6)]);
}

#[test]
fn contour_leaving_the_image_is_an_open_chain() {
    // A disc cut by the left border.
    let (w, h) = (30usize, 30usize);
    let contours = iso_contours(soft_disc(w, h, 2.0, 15.0, 9.0), 0.5).unwrap();
    assert_eq!(contours.len(), 1);
    let c = &contours[0];
    assert!(!c.closed);
    let (first, last) = (c.points[0], *c.points.last().unwrap());
    assert_eq!(
        (first.x, last.x),
        (0.0, 0.0),
        "both ends on the left border"
    );
    // Inside on the right: clockwise on screen, from the top end round to the bottom.
    assert!(first.y < last.y, "{first:?} -> {last:?}");
    for p in &c.points {
        let err = (((p.x - 2.0).powi(2) + (p.y - 15.0).powi(2)).sqrt() - 9.0).abs();
        assert!(err < 0.1, "on the circle, got {err}");
    }
}

#[test]
fn step_edge_runs_with_the_bright_side_on_the_right() {
    // Dark left, bright right: travelling up the screen keeps bright on the right.
    let img = Image::from_fn(6, 4, |x, _| if x >= 3 { 200u8 } else { 100 });
    let contours = iso_contours(&img, 150.0).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(
        pts(&contours[0]),
        [(2.5, 3.0), (2.5, 2.0), (2.5, 1.0), (2.5, 0.0)]
    );
    assert!(!contours[0].closed);
}

#[test]
fn iso_contours_match_the_boundary_winding_and_order() {
    // Two blobs: sorted by first point, both clockwise like outer boundary loops.
    let img = Image::from_fn(20, 12, |x, y| {
        let a = (3..7).contains(&x) && (5..9).contains(&y);
        let b = (12..16).contains(&x) && (2..6).contains(&y);
        u8::from(a || b)
    });
    let contours = iso_contours(&img, 0.5).unwrap();
    assert_eq!(contours.len(), 2);
    assert!(contours.iter().all(|c| c.closed && shoelace(c) > 0.0));
    assert_eq!(pts(&contours[0])[0], (12.0, 1.5));
    assert_eq!(pts(&contours[1])[0], (3.0, 4.5));
}

#[test]
fn degenerate_inputs() {
    // A pixel exactly at the level in a darker image: the level set is one point.
    let dot = Image::from_fn(5, 5, |x, y| if (x, y) == (2, 2) { 1.0f32 } else { 0.0 });
    assert!(iso_contours(&dot, 1.0).unwrap().is_empty());
    // No cells.
    assert!(
        iso_contours(Image::new_fill(1, 9, 1.0f32), 0.5)
            .unwrap()
            .is_empty()
    );
    assert!(iso_contours(Image::<f32>::empty(), 0.5).unwrap().is_empty());
    // A flat image never crosses.
    assert!(
        iso_contours(Image::new_fill(8, 8, 0.5f32), 0.5)
            .unwrap()
            .is_empty()
    );

    let mut bad = Image::new_fill(4, 4, 0.0f32);
    bad.data_mut()[5] = f32::NAN;
    assert!(matches!(
        iso_contours(&bad, 0.5),
        Err(Error::InvalidConfig(_))
    ));
    bad.data_mut()[5] = f32::INFINITY;
    assert!(matches!(
        iso_contours(&bad, 0.5),
        Err(Error::InvalidConfig(_))
    ));
    let ok = Image::new_fill(4, 4, 0.0f32);
    assert!(matches!(
        iso_contours(&ok, f32::NAN),
        Err(Error::InvalidConfig(_))
    ));
}
