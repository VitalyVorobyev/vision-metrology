//! `EdgeTracker` and `contour_deviation` on drawn parts whose outline is known.
//!
//! The part is a plate of 320 × 200 px with three corners of radius 24 and one sharp one,
//! 130 grey levels above its background. Every pixel is the exact share of its area that the part
//! covers, along x, over 16 lines; then a blur of σ 0.7 px and a Gaussian noise of σ 2 grey levels.
//! The nominal contour is the plate without a defect at its nominal pose, and it is also the
//! prior. Stations lie 2 px apart unless a row says otherwise.
use std::f64::consts::TAU;

use vision_metrology::Contrast;
use vision_metrology::curve::Curve;

use vision_metrology::measure::{EdgeTrackConfig, EdgeTracker, PolaritySelect, TrackedEdge};
use vision_metrology::relate::{
    ContourAlignment, ContourDeviation, ContourDeviationConfig, Tolerance, Verdict,
    contour_deviation,
};
use vision_metrology::segment::{boundaries_of_mask, threshold_binary};
use vision_metrology::vm_primitives::{Connectivity, gaussian};
use vision_metrology::{Image, Point2f};

use super::uncertainty::Normal;
use super::{Measured, mean_std};

type P = (f64, f64);

const SIZE: (usize, usize) = (480, 400);
/// Rotation in degrees and centre of the nominal contour.
const POSE: (f64, P) = (12.3, (239.37, 199.81));
const SEEDS: u64 = 20;
/// The longest stretch that may stay unseen, in station spacings: one station without an edge is
/// accepted, and two in a row are not.
const MAX_UNSEEN: f64 = 2.5;

/// What is wrong with a part.
#[derive(Clone, Copy)]
enum Defect {
    None,
    /// A raised cosine on the top side: its centre, its height outwards and its full width.
    Bump(f64, f64, f64),
    /// A square tab on the top side: its centre, height and width.
    Tab(f64, f64, f64),
    /// The sharp corner made with a radius.
    Radius(f64),
}

/// The outline about the plate's centre, clockwise on screen, with a point every `step`.
fn outline(defect: Defect, step: f64) -> Vec<P> {
    let (a, b, r) = (160.0, 100.0, 24.0);
    let sharp = if let Defect::Radius(r) = defect {
        r
    } else {
        0.0
    };
    let mut out: Vec<P> = Vec::new();
    let line = |out: &mut Vec<P>, p: P, q: P| {
        let n = ((q.0 - p.0).hypot(q.1 - p.1) / step).ceil();
        out.extend((0..n as usize).map(|i| {
            let f = i as f64 / n;
            (p.0 + f * (q.0 - p.0), p.1 + f * (q.1 - p.1))
        }));
    };
    let arc = |out: &mut Vec<P>, c: P, r: f64, from: f64| {
        let n = (r * TAU / 4.0 / step).ceil();
        out.extend((0..n as usize).map(|i| {
            let (s, co) = (TAU * (from + i as f64 / n / 4.0)).sin_cos();
            (c.0 + r * co, c.1 + r * s)
        }));
    };
    if let Defect::Tab(at, height, width) = defect {
        let (x0, x1, y) = (at - width / 2.0, at + width / 2.0, -b - height);
        line(&mut out, (-a + r, -b), (x0, -b));
        line(&mut out, (x0, -b), (x0, y));
        line(&mut out, (x0, y), (x1, y));
        line(&mut out, (x1, y), (x1, -b));
        line(&mut out, (x1, -b), (a - r, -b));
    } else {
        line(&mut out, (-a + r, -b), (a - r, -b));
    }
    if let Defect::Bump(at, height, width) = defect {
        for p in &mut out {
            if (p.0 - at).abs() < width / 2.0 {
                p.1 -= height * 0.5 * (1.0 + (TAU * (p.0 - at) / width).cos());
            }
        }
    }
    arc(&mut out, (a - r, -b + r), r, -0.25);
    line(&mut out, (a, -b + r), (a, b - sharp));
    arc(&mut out, (a - sharp, b - sharp), sharp, 0.0);
    line(&mut out, (a - sharp, b), (-a + r, b));
    arc(&mut out, (-a + r, b - r), r, 0.25);
    line(&mut out, (-a, b - r), (-a, -b + r));
    arc(&mut out, (-a + r, -b + r), r, 0.5);
    out
}

fn place(points: &[P], (degrees, centre): (f64, P)) -> Vec<P> {
    let (s, c) = degrees.to_radians().sin_cos();
    let turn = |&(x, y): &P| (centre.0 + c * x - s * y, centre.1 + s * x + c * y);
    points.iter().map(turn).collect()
}

/// The part without noise. `hidden` is a disc of background: its centre and radius.
fn draw(points: &[P], hidden: Option<(P, f64)>) -> Image<f32> {
    const LINES: usize = 16;
    let (w, h) = SIZE;
    let mut cover = vec![0.0f64; w * h];
    let mut cuts = Vec::new();
    for line in 0..h * LINES {
        let y = (line as f64 + 0.5) / LINES as f64 - 0.5;
        cuts.clear();
        for (i, p) in points.iter().enumerate() {
            let q = points[(i + 1) % points.len()];
            if (p.1 <= y) != (q.1 <= y) {
                cuts.push(p.0 + (y - p.1) * (q.0 - p.0) / (q.1 - p.1));
            }
        }
        cuts.sort_by(f64::total_cmp);
        let row = &mut cover[line / LINES * w..][..w];
        for cut in cuts.as_chunks::<2>().0 {
            for (x, c) in row.iter_mut().enumerate() {
                let (left, right) = (x as f64 - 0.5, x as f64 + 0.5);
                *c += (right.min(cut[1]) - left.max(cut[0])).clamp(0.0, 1.0) / LINES as f64;
            }
        }
    }
    let sharp = Image::from_fn(w, h, |x, y| {
        let covered = hidden.is_some_and(|((cx, cy), r)| (x as f64 - cx).hypot(y as f64 - cy) < r);
        (50.0
            + if covered {
                0.0
            } else {
                130.0 * cover[y * w + x]
            }) as f32
    });
    gaussian(&sharp, 0.7).expect("a blur")
}

fn noisy(clean: &Image<f32>, seed: u64) -> Image<u8> {
    let mut rng = Normal::new(seed);
    let level = |v: &f32| (f64::from(*v) + 2.0 * rng.next()).round().clamp(0.0, 255.0) as u8;
    let data = clean.data().iter().map(level).collect();
    Image::from_vec(SIZE.0, SIZE.1, data).expect("the same size")
}

fn nominal(pose: (f64, P)) -> Curve {
    drawing(Defect::None, pose)
}

fn drawing(defect: Defect, pose: (f64, P)) -> Curve {
    let points = place(&outline(defect, 1.0), pose);
    let points = points.iter().map(|p| Point2f::new(p.0 as f32, p.1 as f32));
    Curve::closed(points.collect()).expect("a closed contour")
}

fn track(image: &Image<u8>, prior: &Curve, spacing: f32) -> TrackedEdge {
    let cfg = EdgeTrackConfig {
        spacing,
        ..EdgeTrackConfig::new(PolaritySelect::Rising)
    };
    let mut tracker = EdgeTracker::new(cfg).expect("a config");
    tracker.track(image, prior, None).expect("a prior")
}

fn deviation(edge: &TrackedEdge, prior: &Curve, alignment: ContourAlignment) -> ContourDeviation {
    let stations: Vec<_> = edge.stations.iter().map(|s| s.point).collect();
    let edges: Vec<_> = edge
        .stations
        .iter()
        .map(|s| Some(s.hit.ok()?.edge.p))
        .collect();
    // The scatter, and 0.04 px for where an edge lies between two pixels.
    let sigma = f64::from(edge.summary.residual_rms).hypot(0.04);
    let cfg = ContourDeviationConfig {
        point_sigma: Some(sigma),
        alignment,
        ..ContourDeviationConfig::new(MAX_UNSEEN * f64::from(edge.spacing))
    };
    contour_deviation(prior, &stations, &edges, &cfg).expect("edges")
}

/// The peak of a bump, of a dent and of a corner made with a radius, less the drawn one.
pub(crate) fn peak() -> Measured {
    let prior = nominal(POSE);
    let defects = [
        (Defect::Bump(10.0, 3.0, 30.0), 3.0),
        (Defect::Bump(10.0, -3.0, 30.0), 3.0),
        (
            Defect::Radius(10.0),
            10.0 * (2f64.sqrt() - 1.0) / 2f64.sqrt(),
        ),
    ];
    Measured::worst_of(defects.into_iter().map(|(defect, drawn)| {
        let clean = draw(&place(&outline(defect, 0.25), POSE), None);
        let errors: Vec<f32> = (0..SEEDS)
            .map(|seed| {
                let edge = track(&noisy(&clean, seed), &prior, 2.0);
                let got = deviation(&edge, &prior, ContourAlignment::AsPlaced);
                (0.5 * got.zone.value - drawn) as f32
            })
            .collect();
        mean_std(&errors)
    }))
}

/// Lowest and highest of some values.
fn span(values: impl IntoIterator<Item = f64>) -> (f64, f64) {
    (values.into_iter()).fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)))
}

/// One drawn part: its name, its defect, its pose, the radius of what hides the defect, the largest
/// deviation drawn, how far the measured one may be from it, and the verdict at ±2 px and 2 σ.
struct Part(&'static str, Defect, (f64, P), f64, f64, f64, Verdict);

#[test]
fn drawn_parts_deviate_as_drawn() {
    use Defect::{Bump, None as Good, Radius, Tab};
    let shifted = (POSE.0, (POSE.1.0 + 1.6, POSE.1.1 + 1.2));
    let turned = (POSE.0 + 0.6, POSE.1);
    let limits = Tolerance {
        lower: Some(-2.0),
        upper: Some(2.0),
    };
    let prior = nominal(POSE);
    for Part(name, defect, pose, hidden, drawn, off, want) in [
        Part("good", Good, POSE, 0.0, 0.0, 0.7, Verdict::Pass),
        Part(
            "bump",
            Bump(10.0, 3.0, 30.0),
            POSE,
            0.0,
            -3.0,
            0.15,
            Verdict::Fail,
        ),
        Part(
            "dent",
            Bump(10.0, -3.0, 30.0),
            POSE,
            0.0,
            3.0,
            0.15,
            Verdict::Fail,
        ),
        Part(
            "radius of 10",
            Radius(10.0),
            POSE,
            0.0,
            2.929,
            0.1,
            Verdict::Fail,
        ),
        Part("shifted", Good, shifted, 0.0, 2.0, 0.1, Verdict::Uncertain),
        Part("turned", Good, turned, 0.0, -1.67, 0.1, Verdict::Pass),
        // Beyond the search range, and hidden: not seen.
        Part(
            "square tab",
            Tab(10.0, 14.0, 20.0),
            POSE,
            0.0,
            0.0,
            0.7,
            Verdict::Uncertain,
        ),
        Part(
            "hidden dent",
            Bump(10.0, -3.0, 30.0),
            POSE,
            40.0,
            0.0,
            0.7,
            Verdict::Uncertain,
        ),
    ] {
        let hide = place(&[(10.0, -100.0)], POSE)[0];
        let clean = draw(
            &place(&outline(defect, 0.25), pose),
            (hidden > 0.0).then_some((hide, hidden)),
        );
        let mut peaks = Vec::new();
        let mut fitted = Vec::new();
        for seed in 0..SEEDS {
            let edge = track(&noisy(&clean, seed), &prior, 2.0);
            let got = deviation(&edge, &prior, ContourAlignment::AsPlaced);
            let (low, high) = (got.smallest.value, got.largest.value);
            peaks.push(if high > -low { high } else { low });
            assert_eq!(got.check(&limits, 2.0), Ok(want), "{name}, seed {seed}");

            let unseen = match name {
                "square tab" => 18.0..=24.0,
                "hidden dent" => 74.0..=84.0,
                _ => 1.9..=4.1,
            };
            assert!(
                unseen.contains(&got.longest_unseen),
                "{name}: {}",
                got.longest_unseen
            );
            if matches!(name, "bump" | "dent") {
                // The cosine is above 1 px over 18.2 px about its centre, 146.0 along the contour.
                let limits = Tolerance {
                    lower: Some(-1.0),
                    upper: Some(1.0),
                };
                let ranges = got.outside(&limits).expect("limits");
                assert_eq!(ranges.len(), 1, "{name}: {ranges:?}");
                let ends = [ranges[0].s_start - 136.9, ranges[0].s_end - 155.1];
                assert!(ends.iter().all(|e| e.abs() < 4.0), "{name}: {ranges:?}");
            }
            let fit = deviation(&edge, &prior, ContourAlignment::BestFit);
            fitted.push((fit.motion.expect("a motion").largest, 0.5 * fit.zone.value));
        }
        let (lo, hi) = span(peaks);
        let (moved, left) = (
            span(fitted.iter().map(|f| f.0)),
            span(fitted.iter().map(|f| f.1)),
        );
        println!(
            "{name:13} drawn {drawn:6.2}: {lo:.2} to {hi:.2}; best fit moves {:.3} to {:.3}, leaves {:.2} to {:.2}",
            moved.0, moved.1, left.0, left.1
        );
        assert!(
            (lo - drawn).abs() < off && (hi - drawn).abs() < off,
            "{name}: {lo} to {hi}, not {drawn}"
        );
        // The best fit takes the motion out, and says so.
        let motion = match name {
            "shifted" => 2.0,
            "turned" => 1.976, // 0.6° at the sharp corner, the farthest point
            _ => continue,
        };
        assert!(
            moved.0 > motion - 0.03 && moved.1 < motion + 0.03,
            "{name}: {moved:?}"
        );
        assert!(left.1 < 0.7, "{name}: {left:?}");
    }
}

/// How far a perfect part is off, at its sharp corner and elsewhere, over its place and angle.
#[test]
fn a_perfect_part_deviates_at_its_sharp_corner_only() {
    let (mut corner, mut rest) = (0.0f64, 0.0f64);
    for i in 0..12 {
        let k = f64::from(i);
        let pose = (
            k * 7.7 - 40.0,
            (239.0 + 0.37 * k % 1.0, 200.0 + 0.61 * k % 1.0),
        );
        let prior = nominal(pose);
        let clean = draw(&place(&outline(Defect::None, 0.25), pose), None);
        let sharp = place(&[(160.0, 100.0)], pose)[0];
        for spacing in [1.0, 2.0, 4.0] {
            let edge = track(&noisy(&clean, i as u64), &prior, spacing);
            let got = deviation(&edge, &prior, ContourAlignment::AsPlaced);
            for (station, d) in edge.stations.iter().zip(&got.stations) {
                let d = d.deviation.unwrap_or(0.0).abs();
                let p = station.point;
                let near = (f64::from(p.x) - sharp.0).hypot(f64::from(p.y) - sharp.1) < 8.0;
                let worst = if near { &mut corner } else { &mut rest };
                *worst = worst.max(d);
            }
        }
    }
    println!("a perfect part: {corner:.3} px at the sharp corner, {rest:.3} elsewhere");
    assert!(corner < 0.9, "{corner} at the corner");
    assert!(rest < 0.2, "{rest} elsewhere");
}

/// On a perfect disc the edge reads inside, by the smoothing of the blur and of the strip: about
/// 1 / R px with the default strip.
#[test]
fn a_perfect_small_radius_reads_inside() {
    for (radius, drawn) in [(24.0, 0.04), (10.0, 0.10), (5.0, 0.18), (3.0, 0.26)] {
        let mut mean = 0.0;
        for i in 0..8 {
            let (x, y) = (200.0 + 0.37 * f64::from(i), 200.0 + 0.61 * f64::from(i));
            let n = (20.0 * radius) as u32;
            let at = |k| (TAU * f64::from(k) / f64::from(n)).sin_cos();
            let disc: Vec<P> = (0..n)
                .map(|k| (x + radius * at(k).1, y + radius * at(k).0))
                .collect();
            let prior = disc.iter().map(|p| Point2f::new(p.0 as f32, p.1 as f32));
            let prior = Curve::closed(prior.collect()).expect("a closed contour");
            let edge = track(&noisy(&draw(&disc, None), i as u64), &prior, 1.0);
            let got = deviation(&edge, &prior, ContourAlignment::AsPlaced);
            let all: Vec<f64> = got.stations.iter().filter_map(|s| s.deviation).collect();
            mean += all.iter().sum::<f64>() / all.len() as f64 / 8.0;
        }
        println!("a perfect radius of {radius} px reads {mean:.3} px inside");
        assert!((mean - drawn).abs() < 0.04, "{radius}: {mean}");
    }
}

/// A nominal contour that is taken from an image of a good part, and a second image of that part.
/// The boundary of a mask goes in steps, and a curve that was tracked from it keeps some of them.
/// The edge points do not.
#[test]
fn a_nominal_from_an_image_is_its_edge_points() {
    let clean = draw(&place(&outline(Defect::None, 0.25), POSE), None);
    let (first, second) = (noisy(&clean, 1), noisy(&clean, 2));
    let mask = threshold_binary(&first, 115);
    let loops = boundaries_of_mask(&mask, Connectivity::C8);
    let steps = (loops.iter().max_by_key(|l| l.points.len())).expect("the plate");
    let steps = Curve::closed(steps.points.clone()).expect("a closed contour");

    let once = track(&first, &steps, 2.0);
    let mut follow = EdgeTrackConfig::new(PolaritySelect::Rising);
    follow.spacing = 2.0;
    follow.tuning.bending_px = 1.0;
    let mut follow = EdgeTracker::new(follow).expect("a config");
    let rough = follow.track(&first, &steps, None).expect("a prior");
    let twice = track(&first, &rough.curve, 2.0);
    let edges = once
        .stations
        .iter()
        .filter_map(|s| Some(s.hit.ok()?.edge.p));
    let edges = Curve::closed(edges.collect()).expect("a closed contour");
    for (name, nominal, low, high) in [
        ("boundary of the mask", &steps, 0.3, 1.0),
        ("tracked once", &once.curve, 0.3, 1.0),
        ("tracked twice", &twice.curve, 0.0, 0.4),
        ("edge points", &edges, 0.0, 0.2),
    ] {
        let edge = track(&second, nominal, 2.0);
        let got = deviation(&edge, nominal, ContourAlignment::AsPlaced);
        let worst = 0.5 * got.zone.value;
        println!(
            "nominal from an image, {name}: {worst:.3} px, rms {:.3}",
            got.rms
        );
        assert!(low < worst && worst < high, "{name}: {worst}");
    }
}

/// How a defect rises from the side, at `t` of 0 to 1 along its width.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Rectangle,
    Triangle,
    Cosine,
}

impl Shape {
    const ALL: [Self; 3] = [Self::Rectangle, Self::Triangle, Self::Cosine];

    /// The share of its width over which a defect of height `h` is beyond the limit of 1 px.
    fn share_beyond(self, h: f64) -> f64 {
        match self {
            Self::Rectangle => 1.0,
            Self::Triangle => 1.0 - 1.0 / h.abs(),
            Self::Cosine => 1.0 - (1.0 - 2.0 / h.abs()).acos() / (TAU / 2.0),
        }
    }

    fn profile(self, width: f64) -> Vec<P> {
        match self {
            Self::Rectangle => vec![(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)],
            Self::Triangle => vec![(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)],
            Self::Cosine => {
                let n = (4.0 * width).ceil();
                let at = |i: u32| f64::from(i) / n;
                let wave = |t: f64| (t, 0.5 * (1.0 - (TAU * t).cos()));
                (0..=n as u32).map(|i| wave(at(i))).collect()
            }
        }
    }
}

/// Strips of the tracker: station spacing and `half_width`, and the threshold as a share of the
/// response of the edge where it is not the default. `sigma` is 1 px.
#[derive(Clone, Copy, Debug)]
struct Strip(f64, f64, Option<f64>);

const DEFAULT: Strip = Strip(1.0, 1.0, None);
const WIDER: Strip = Strip(2.0, 1.0, None);
const THIN: Strip = Strip(0.5, 0.0, Some(0.25));

impl Strip {
    /// The rule: the width, at the limit, from which a defect cannot hide, at the blur of `draw`.
    fn narrowest(self) -> f64 {
        let Strip(spacing, half_width, threshold) = self;
        let sideways = if threshold.is_some() { 2.0 } else { 4.0 };
        MAX_UNSEEN * spacing + 2.0 * half_width + sideways * 1f64.hypot(0.7)
    }

    fn tracker(self) -> EdgeTracker {
        let Strip(spacing, half_width, threshold) = self;
        let mut cfg = EdgeTrackConfig::new(PolaritySelect::Rising);
        cfg.spacing = spacing as f32;
        cfg.caliper.half_width = half_width as f32;
        if let Some(share) = threshold {
            // The slope of a blurred step of 130 grey levels.
            let strength = 130.0 / (TAU.sqrt() * 1f64.hypot(0.7));
            cfg.caliper.threshold = Contrast::gray_levels((share * strength) as f32);
        }
        EdgeTracker::new(cfg).expect("a config")
    }
}

/// Of ten defects of one kind, in ten positions between the pixels and the stations, how many pass
/// limits of ±1 px at 2 σ. `width` is that beyond the limit.
fn hidden(strip: Strip, shape: Shape, width: f64, height: f64, prior: &Curve) -> usize {
    let (spacing, mut tracker) = (strip.0, strip.tracker());
    let full = width / shape.share_beyond(height);
    let mut passed = 0;
    for image in 0..2 {
        let centre = |i: i32| f64::from(48 * i) + 2.0 * f64::from(5 * image + i) / 10.0;
        let mut part = vec![(-136.0, -100.0)];
        for i in -2..=2 {
            let rise = shape.profile(full).into_iter();
            part.extend(rise.map(|(t, y)| (centre(i) + full * (t - 0.5), -100.0 - height * y)));
        }
        let rest = outline(Defect::None, 1.0).into_iter();
        part.extend(rest.filter(|p| !(p.1 == -100.0 && p.0 < 136.0)));
        let clean = draw(&place(&part, POSE), None);
        let edge = (tracker.track(noisy(&clean, image as u64), prior, None)).expect("a prior");
        for i in -2..=2 {
            let middle = place(&[(centre(i), -100.0)], POSE)[0];
            let near =
                |p: Point2f| (f64::from(p.x) - middle.0).hypot(f64::from(p.y) - middle.1) < 24.0;
            // Everything but this defect is perfect.
            let found = edge.stations.iter().map(|s| match s.hit {
                _ if !near(s.point) => Some(s.point),
                hit => Some(hit.ok()?.edge.p),
            });
            let stations: Vec<_> = edge.stations.iter().map(|s| s.point).collect();
            let cfg = ContourDeviationConfig {
                point_sigma: Some(0.05),
                ..ContourDeviationConfig::new(MAX_UNSEEN * spacing)
            };
            let got = contour_deviation(prior, &stations, &found.collect::<Vec<_>>(), &cfg);
            let limits = Tolerance {
                lower: Some(-1.0),
                upper: Some(1.0),
            };
            let verdict = got.expect("edges").check(&limits, 2.0);
            passed += usize::from(verdict == Ok(Verdict::Pass));
        }
    }
    passed
}

/// A defect at least as wide as the rule says never passes, however high it is. Beside a flank a
/// strip still sees the nominal edge, so the stretch without an edge is shorter than the defect.
#[test]
fn a_defect_of_the_stated_width_never_passes() {
    let prior = nominal(POSE);
    for strip in [DEFAULT, WIDER, THIN] {
        let width = strip.narrowest();
        for shape in Shape::ALL {
            for height in [2.0, 5.0, 25.0, -2.0, -5.0, -25.0] {
                let passed = hidden(strip, shape, width, height, &prior);
                assert_eq!(passed, 0, "{strip:?}, {shape:?}, {width:.1} x {height} px");
            }
        }
    }
    // A good part is seen with the thin strip too.
    let good = noisy(&draw(&place(&outline(Defect::None, 0.25), POSE), None), 1);
    let edge = THIN.tracker().track(&good, &prior, None).expect("a prior");
    let edges: Vec<_> = (edge.stations.iter())
        .map(|s| Some(s.hit.ok()?.edge.p))
        .collect();
    let stations: Vec<_> = edge.stations.iter().map(|s| s.point).collect();
    let cfg = ContourDeviationConfig::new(MAX_UNSEEN * 0.5);
    let got = contour_deviation(&prior, &stations, &edges, &cfg).expect("edges");
    assert!(got.longest_unseen < 1.25 && got.zone.value < 1.4, "{got:?}");

    // The rule is there for a reason: this burr is gone.
    assert!(hidden(DEFAULT, Shape::Rectangle, 4.0, 25.0, &prior) > 0);
}

/// A tab of 4 × 6 px on the drawing that the part does not have. The nearest nominal point of its
/// base is on its own side, so it reads at most half its width: it fails ±1 px and passes ±2.
#[test]
fn a_missing_tab_reads_at_most_half_its_width() {
    let limits = |d: f64| Tolerance {
        lower: Some(-d),
        upper: Some(d),
    };
    let clean = draw(&place(&outline(Defect::None, 0.25), POSE), None);
    for i in 0..10 {
        let drawn = drawing(Defect::Tab(0.37 * f64::from(i), 6.0, 4.0), POSE);
        let edge = track(&noisy(&clean, i as u64), &drawn, 1.0);
        let got = deviation(&edge, &drawn, ContourAlignment::AsPlaced);
        println!("a missing tab of 4 px reads {:.2} px", got.largest.value);
        assert_eq!(got.check(&limits(1.0), 2.0), Ok(Verdict::Fail), "{got:?}");
        assert_eq!(got.check(&limits(2.0), 0.0), Ok(Verdict::Pass), "{got:?}");
    }
}

/// The table of the evidence: for every width, how many defects pass.
#[test]
#[ignore = "a table"]
fn defects_that_hide_by_width() {
    let prior = nominal(POSE);
    for strip in [DEFAULT, WIDER, THIN] {
        println!("{strip:?}: none from {:.1} px", strip.narrowest());
        for width in 3..=16 {
            let width = f64::from(width);
            let counts = Shape::ALL.map(|shape| {
                let heights = [2.0, 3.0, 5.0, 10.0, 25.0, 40.0];
                let both = heights.into_iter().flat_map(|h| [h, -h]);
                both.map(|h| hidden(strip, shape, width, h, &prior))
                    .sum::<usize>()
            });
            println!("  {width} px: {counts:?} of 120 each");
            assert!(width < strip.narrowest() || counts == [0; 3]);
        }
    }
}

/// The largest `|d|` of a perfect contour, in standard deviations of a point, as the documentation
/// states it: the mean over 2000 contours.
#[test]
fn the_extreme_of_many_points_lies_above_their_noise() {
    let line = Curve::open(vec![Point2f::new(0.0, 0.0), Point2f::new(1e3, 0.0)]).expect("a line");
    let mut rng = Normal::new(3);
    for (n, mean, most) in [(100, 2.75, 3.89), (1000, 3.44, 4.42)] {
        let mut largest: Vec<f64> = (0..2000)
            .map(|_| {
                let at = |i: usize| (i as f32 + 0.5) * 1e3 / n as f32;
                let stations: Vec<_> = (0..n).map(|i| Point2f::new(at(i), 0.0)).collect();
                let edges: Vec<_> = (stations.iter())
                    .map(|p| Some(Point2f::new(p.x, rng.next() as f32)))
                    .collect();
                let cfg = ContourDeviationConfig::new(1e3);
                let got = contour_deviation(&line, &stations, &edges, &cfg).expect("points");
                0.5 * got.zone.value
            })
            .collect();
        largest.sort_by(f64::total_cmp);
        let got = largest.iter().sum::<f64>() / 2000.0;
        let high = largest[1980];
        println!("{n} stations: {got:.2} on average, 1 in 100 above {high:.2}");
        assert!((got - mean).abs() < 0.05, "{n}: {got}");
        assert!((high - most).abs() < 0.15, "{n}: {high}");
    }
}
