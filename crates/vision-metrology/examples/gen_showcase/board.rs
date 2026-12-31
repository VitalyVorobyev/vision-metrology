//! Distances on a printed board of coded squares, in millimetres, on two images that neither
//! taught the shape nor calibrated the camera. The camera and the planes are OpenCV's, from other
//! poses: see `docs/evidence/physical.md`. `tools/physical/crops.py` cut the images and prints the numbers.

use vision_metrology::prelude::*;
use vision_metrology::relate::{GapReference, Measured, Tolerance, gap};

/// Two squares of the print, mm.
pub const NOMINAL: f64 = 2.70;
/// Half the tolerance, mm.
const HALF_TOLERANCE: f64 = 0.02;

pub struct View {
    pub image: &'static str,
    /// The first pixel of the crop in the full image.
    at: [f32; 2],
    /// The corners of the taught square by OpenCV. They were not used to find it.
    corners: [[f32; 2]; 4],
    /// The board in front of the camera, mm.
    pub plane: Pose3,
}

/// The board 5 mm under its middle height, and 5 mm above it.
pub fn views() -> [View; 2] {
    let pose = |t: [f32; 3], r: [f32; 3]| Pose3::new(t.into(), r.into());
    [
        View {
            image: "checker_low.png",
            at: [728.0, 858.0],
            corners: [[426.6, 73.5], [416.8, 158.3], [314.3, 159.6], [324.3, 75.0]],
            plane: pose([3.3449, 3.5108, 282.1087], [2.491705, -0.06832, -0.205213]),
        },
        View {
            image: "checker_high.png",
            at: [646.0, 350.0],
            corners: [
                [392.9, 116.3],
                [382.6, 202.0],
                [277.2, 203.9],
                [287.8, 118.3],
            ],
            plane: pose(
                [1.9585, -3.2576, 274.9948],
                [2.490443, -0.067726, -0.202948],
            ),
        },
    ]
}

/// The same corners in `checker_teach.png`.
const TAUGHT: [[f32; 2]; 4] = [[366.7, 45.4], [356.7, 130.5], [252.8, 132.1], [263.2, 47.2]];

pub fn teach(image: &Image<u8>) -> Result<ShapeModel, Error> {
    let roi = Rect2f {
        x: 246.0,
        y: 39.0,
        width: 127.0,
        height: 100.0,
    };
    ShapeModelBuilder::new().build(image, roi, &ShapeModelConfig::default())
}

pub fn search() -> ShapeSearchConfig {
    ShapeSearchConfig {
        angle_range: Some((-0.1, 0.1)),
        scale_range: Some((0.95, 1.05)),
        ..Default::default()
    }
}

/// One side of the taught square and the same side of the next white square but one, along both axes
/// of the board: the middle 60 % between the corners. Sides 0 and 1 are one distance, 2 and 3 the
/// other.
pub fn sides() -> MetrologyModel {
    let mut model = MetrologyModel::new();
    for [a, b] in [
        [[366.7, 45.4], [263.2, 47.2]],
        [[346.6, 215.9], [242.5, 217.5]],
        [[366.7, 45.4], [356.7, 130.5]],
        [[159.7, 48.8], [149.2, 133.7]],
    ] {
        let (a, b) = (Point2f::new(a[0], a[1]), Point2f::new(b[0], b[1]));
        let place = |t: f32| a + (b - a) * t;
        model
            .add(MetrologyObject {
                n_calipers: 7,
                caliper_half_len: 6.0,
                caliper_half_width: 2.0,
                ..MetrologyObject::new(MetrologyShape::Line {
                    a: place(0.2),
                    b: place(0.8),
                })
            })
            .expect("an object that can be measured");
    }
    model
}

impl View {
    fn camera(&self) -> CameraModel {
        CameraModel {
            intrinsics: PinholeIntrinsics {
                fx: 21796.717,
                fy: 21795.776,
                cx: 904.865 - self.at[0],
                cy: 726.965 - self.at[1],
                skew: 0.0,
            },
            distortion: BrownConrady5 {
                k1: 1.71958,
                k2: -558.52,
                k3: 0.0,
                p1: 0.00116386,
                p2: 0.00164889,
            },
        }
    }

    /// How far `pose` puts the farthest corner of the taught square from where OpenCV finds it, px.
    pub fn corner_error(&self, pose: &Similarity2f) -> f32 {
        let corners = TAUGHT.iter().zip(self.corners);
        let off = corners.map(|(&from, to)| *pose * Point2f::from(from) - Point2f::from(to));
        off.map(|d| d.norm()).fold(0.0, f32::max)
    }

    /// The two distances if the board lies in `plane`, from the edge points on the four sides. The
    /// deviation includes 0.04 px for each edge, as `docs/dimensions.md` asks for.
    pub fn lengths(&self, sides: &[Vec<Point2f>], plane: &Pose3) -> [Measured; 2] {
        let camera = self.camera();
        let cfg = FitConfig {
            loss: RobustLoss::Tukey { c: 0.006 },
            tol: 1e-6,
            ..FitConfig::default()
        };
        let line = |side: usize| {
            let mm = sides[side].iter();
            let mm =
                mm.map(|&p| pixel_to_plane(&camera, plane, &Plane3::xy(), p).expect("in view"));
            fit_line(&mm.collect::<Vec<_>>(), &cfg).expect("a line")
        };
        [(0, 1), (2, 3)].map(|(a, b)| {
            let width = gap(&line(a), &line(b), GapReference::Mean, 0.05);
            let width = width.expect("a gap").width.expect("parallel sides");
            let Measured { value, sigma, .. } = width.middle;
            let sigma = Some(sigma.expect("enough points").hypot(0.0008));
            Measured { value, sigma }
        })
    }
}

pub fn tolerance(nominal: f64) -> Tolerance {
    Tolerance {
        lower: Some(nominal - HALF_TOLERANCE),
        upper: Some(nominal + HALF_TOLERANCE),
    }
}
