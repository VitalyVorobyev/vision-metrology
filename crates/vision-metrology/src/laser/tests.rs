//! What `LaserExtractor` refuses, and images too small for a stripe. `input_tests.rs` runs it on
//! scenes, in every scan mode and pixel type.

use vm_primitives::Image;

use crate::Error;
use crate::laser::{ColAccess, LaserExtractConfig, LaserExtractor, ScanAxis};

#[test]
fn transposed_access_needs_the_transposed_image() {
    let img = Image::new_fill(8, 4, 0u8);
    let cfg = LaserExtractConfig {
        axis: ScanAxis::Cols {
            access: ColAccess::Transposed,
        },
        ..Default::default()
    };
    // Not given, or not 4 x 8.
    for transposed in [None, Some(&img.as_view())] {
        let got = LaserExtractor::new().extract_line(&img, 0..8, &cfg, transposed);
        assert!(matches!(got, Err(Error::InvalidConfig(_))), "{got:?}");
    }
}

/// The three access modes over the same 8 x 4 image, with the number of scan
/// lines each has.
fn access_modes() -> [(ScanAxis, usize); 3] {
    [
        (ScanAxis::Rows, 4),
        (
            ScanAxis::Cols {
                access: ColAccess::Gather,
            },
            8,
        ),
        (
            ScanAxis::Cols {
                access: ColAccess::Transposed,
            },
            8,
        ),
    ]
}

#[test]
fn a_scan_range_past_the_image_is_an_error() {
    let img = Image::from_vec(8, 4, vec![0u8; 32]).expect("valid image");
    let img_t = Image::from_vec(4, 8, vec![0u8; 32]).expect("valid image");
    let mut ext = LaserExtractor::new();
    for (axis, lines) in access_modes() {
        let cfg = LaserExtractConfig {
            axis,
            ..Default::default()
        };
        for range in [
            0..lines + 1,
            lines..lines + 1,
            0..usize::MAX,
            // Empty, but not a position in the image.
            lines + 1..lines + 1,
        ] {
            let got = ext.extract_line(img.as_view(), range.clone(), &cfg, Some(&img_t.as_view()));
            assert_eq!(got, Err(Error::OutOfBounds), "{axis:?} {range:?}");
        }
    }
}

#[test]
#[allow(clippy::reversed_empty_ranges)]
fn an_empty_or_reversed_scan_range_gives_an_empty_line() {
    let img = Image::from_vec(8, 4, vec![0u8; 32]).expect("valid image");
    let img_t = Image::from_vec(4, 8, vec![0u8; 32]).expect("valid image");
    let mut ext = LaserExtractor::new();
    for (axis, lines) in access_modes() {
        let cfg = LaserExtractConfig {
            axis,
            ..Default::default()
        };
        for range in [0..0, 2..2, lines..lines, 3..1, usize::MAX..0] {
            let line = ext
                .extract_line(img.as_view(), range.clone(), &cfg, Some(&img_t.as_view()))
                .unwrap_or_else(|e| panic!("{axis:?} {range:?}: {e}"));
            assert!(
                line.samples.is_empty() && line.points().is_empty(),
                "{axis:?} {range:?}"
            );
        }
    }
}

#[test]
fn degenerate_images_give_invalid_samples_not_panics() {
    let mut ext = LaserExtractor::new();
    for (w, h) in [(0usize, 0usize), (1, 5), (5, 1), (1, 1), (2, 2)] {
        let img = Image::from_vec(w, h, vec![7.0f32; w * h]).expect("valid image");
        let img_t = Image::from_vec(h, w, vec![7.0f32; w * h]).expect("valid image");
        for (axis, _) in access_modes() {
            let lines = if axis == ScanAxis::Rows { h } else { w };
            let cfg = LaserExtractConfig {
                axis,
                ..Default::default()
            };
            let line = ext
                .extract_line(img.as_view(), 0..lines, &cfg, Some(&img_t.as_view()))
                .expect("the range is inside the image");
            assert_eq!(line.samples.len(), lines);
            assert!(
                line.samples.iter().all(|s| s.stripe.is_none()),
                "{w}x{h} {axis:?}"
            );
        }
    }
}
