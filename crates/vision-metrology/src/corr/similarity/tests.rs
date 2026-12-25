use super::*;
use crate::corr::fixtures::{bandpass, speckle};
use vm_primitives::{Image, Point2f};

/// The texture as `map` moves it.
fn render(w: usize, h: usize, map: Similarity2f, gain: f32, offset: f32) -> Image<f32> {
    let inverse = map.inverse();
    Image::from_fn(w, h, |x, y| {
        let p = inverse * Point2f::new(x as f32, y as f32);
        gain * texture(p.x.into(), p.y.into()) + offset
    })
}

fn texture(x: f64, y: f64) -> f32 {
    (100.0
        + 25.0 * (x * 0.17 + y * 0.13).sin()
        + 20.0 * (x * 0.08 - y * 0.21).cos()
        + 15.0 * (x * 0.31 + y * 0.07).sin()
        + 10.0 * (x * 0.03 + y * 0.39).cos()) as f32
}

type Masks<'a> = (Option<&'a Image<u8>>, Option<&'a Image<u8>>);

fn estimate(a: &Image<f32>, b: &Image<f32>, masks: Masks, cfg: &SimilarityConfig) -> Similarity {
    let views = (masks.0.map(Image::as_view), masks.1.map(Image::as_view));
    SimilarityEstimator::new()
        .estimate(a, b, views.0.as_ref(), views.1.as_ref(), None, cfg)
        .unwrap()
}

/// A turn and a scale about the centre of the image, and a shift.
fn centered(w: usize, h: usize, t: [f32; 2], angle: f32, scale: f32) -> Similarity2f {
    let c = Point2f::new((w - 1) as f32 * 0.5, (h - 1) as f32 * 0.5);
    let linear = Similarity2f::new(Vec2f::zeros(), angle, scale);
    let q = linear * c;
    Similarity2f::new(c - q + Vec2f::new(t[0], t[1]), angle, scale)
}

/// The largest distance between what `a` and `b` make of a corner.
fn error(a: Similarity2f, b: Similarity2f, w: usize, h: usize) -> f32 {
    [
        (0., 0.),
        ((w - 1) as f32, 0.),
        (0., (h - 1) as f32),
        ((w - 1) as f32, (h - 1) as f32),
    ]
    .into_iter()
    .map(|(x, y)| {
        let p = Point2f::new(x, y);
        (a * p - b * p).norm()
    })
    .fold(0., f32::max)
}

#[test]
fn known_similarity_photometry_and_inverse_closure() {
    let (w, h) = (161, 97);
    let a = render(w, h, Similarity2f::identity(), 1., 0.);
    for (angle, scale) in [(-0.02, 0.985), (0.01, 1.01), (0.03, 1.02)] {
        let map = centered(w, h, [0.7, -0.3], angle, scale);
        let b = render(w, h, map, 1.3, 17.);
        let f = estimate(&a, &b, (None, None), &SimilarityConfig::default());
        assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
        assert!(error(f.transform.unwrap(), map, w, h) < 0.1, "{f:?}");
        assert!((f.gain.unwrap() - 1. / 1.3).abs() < 0.02);
        assert!((f.offset.unwrap() + 17. / 1.3).abs() < 1.);
        let reverse = estimate(&b, &a, (None, None), &SimilarityConfig::default());
        assert_eq!(reverse.status, TranslationStatus::Accepted, "{reverse:?}");
        assert!(
            error(
                reverse.transform.unwrap() * f.transform.unwrap(),
                Similarity2f::identity(),
                w,
                h
            ) < 0.1
        );
        let covariance = f.covariance.unwrap();
        for (i, row) in covariance.iter().enumerate() {
            assert!(row[i] >= 0.);
            for (j, value) in row.iter().enumerate() {
                assert!((*value - covariance[j][i]).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn a_bound_a_rank_and_no_regional_check() {
    let (w, h) = (161, 97);
    let a = render(w, h, Similarity2f::identity(), 1., 0.);
    let b = render(w, h, centered(w, h, [0.7, -0.3], 0.02, 1.01), 1., 0.);
    let mut cfg = SimilarityConfig {
        max_angle: 0.005,
        ..Default::default()
    };
    let f = estimate(&a, &b, (None, None), &cfg);
    assert_eq!(f.status, TranslationStatus::SearchBoundary);
    cfg = SimilarityConfig::default();
    cfg.translation.region_check = None;
    let f = estimate(&a, &b, (None, None), &cfg);
    assert_eq!(f.status, TranslationStatus::Accepted);
    assert_eq!((f.region_error, f.regions), (None, 0));
    let line = Image::from_fn(w, h, |x, _| x as f32);
    let f = estimate(&line, &line, (None, None), &cfg);
    assert_ne!(f.status, TranslationStatus::Accepted);
    cfg.max_log_scale = f32::NAN;
    let got = SimilarityEstimator::new().estimate(&a, &b, None, None, None, &cfg);
    assert!(got.is_err());
}

#[test]
fn recentring_keeps_the_map() {
    let pose = Pose {
        center: [80., 48.],
        radius: 94.,
        p: SVector::<f64, 6>::new(0.7, -0.3, 94.5, 1.2, 1.1, 0.2),
    };
    let moved = pose.recentred([30., 20.], 25.);
    for (x, y) in [(0., 0.), (160., 96.), (31., 7.)] {
        let (p, q) = (pose.map(x, y), moved.map(x, y));
        assert!((p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9);
    }
    assert!((pose.angle() - moved.angle()).abs() < 1e-12);
    assert!((pose.scale() - moved.scale()).abs() < 1e-12);
}

#[test]
fn a_mild_affine_is_rejected_and_the_similarity_is_not() {
    let (w, h) = (320, 97);
    let a = render(w, h, Similarity2f::identity(), 1., 0.);
    let truth = centered(w, h, [0.7, -0.3], 0.002, 1.001);
    let b = render(w, h, truth, 1., 0.);
    let cfg = SimilarityConfig::default();
    let f = estimate(&a, &b, (None, None), &cfg);
    assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
    assert!(f.region_chi2.unwrap() <= cfg.translation.region_check.unwrap().max_chi2);
    // ±0.5% anisotropic scale about the centre: no similarity represents it.
    let c = [(w - 1) as f64 * 0.5, (h - 1) as f64 * 0.5];
    let stretched = Image::from_fn(w, h, |x, y| {
        let (x, y) = (x as f64 - 0.7, y as f64 + 0.3);
        texture(c[0] + (x - c[0]) / 1.005, c[1] + (y - c[1]) / 0.995)
    });
    let f = estimate(&a, &stretched, (None, None), &cfg);
    assert_eq!(f.status, TranslationStatus::ModelMismatch, "{f:?}");
}

#[test]
fn speckled_masks_converge() {
    let (w, h) = (320, 97);
    let a = render(w, h, Similarity2f::identity(), 1., 0.);
    let mut cfg = SimilarityConfig::default();
    cfg.translation.region_check = None;
    for k in 0..6u64 {
        let truth = centered(
            w,
            h,
            [(k % 3) as f32 - 1. + 0.003, 1. - (k % 2) as f32 - 0.004],
            0.0005 * (k as f32 - 2.5),
            1. + 0.0002 * (k as f32 - 2.5),
        );
        let [ma, mb] = [40, 41].map(|seed| speckle(w, h, 0.1, seed + 2 * k));
        let (pa, pb) = (
            bandpass(&a, &ma),
            bandpass(&render(w, h, truth, 1., 0.), &mb),
        );
        let f = estimate(&pa, &pb, (Some(&ma), Some(&mb)), &cfg);
        assert_eq!(f.status, TranslationStatus::Accepted, "{k}: {f:?}");
        assert!(
            error(f.transform.unwrap(), truth, w, h) < 0.15,
            "{k}: {f:?}"
        );
    }
}

/// One region has nothing to be compared with.
#[test]
fn a_single_region_has_no_error() {
    let (w, h) = (161, 97);
    let a = render(w, h, Similarity2f::identity(), 1., 0.);
    let b = render(w, h, centered(w, h, [0.7, -0.3], 0.01, 1.01), 1., 0.);
    let mask = Image::from_fn(w, h, |x, y| {
        u8::from((4..75).contains(&x) && (4..44).contains(&y))
    });
    let f = estimate(
        &a,
        &b,
        (Some(&mask), Some(&mask)),
        &SimilarityConfig::default(),
    );
    assert_eq!(f.status, TranslationStatus::Accepted, "{f:?}");
    assert_eq!((f.regions, f.region_error), (1, None));
}
