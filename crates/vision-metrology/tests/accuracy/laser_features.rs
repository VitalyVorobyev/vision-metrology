//! Features of laser profiles and height maps on the images of a synthetic scanner
//! (`examples/common/scanner.rs`): rendered, extracted, lifted to millimetres and measured.
//!
//! The part lies at another place for every trial, so that the edges and the stripe take every
//! phase to the pixels. The tables are ignored tests, `cargo test --release --test accuracy --
//! laser_features --include-ignored --nocapture`; the rows of the accuracy suite are smaller cells
//! of them.

use vision_metrology::fit::{FitConfig, RobustLoss};
use vision_metrology::laser::LaserExtractor;
use vision_metrology::metric::{LaserPlane, LaserProfileConfig, laser_line_to_profile};
use vision_metrology::profile::*;
use vision_metrology::relate::{Measured, MeasuredPoint, point_line_distance};
use vision_metrology::{Image, Point2f, Vec2f, Vec3f};

#[path = "../../examples/common/scanner.rs"]
mod scanner;

#[path = "laser_features/tables.rs"]
mod tables;

use scanner::{Noise, Scanner};

/// A level and a tilted surface come back where they are, at every angle of triangulation.
#[test]
fn a_plane_comes_back_where_it_is() {
    for angle in [15.0, 30.0, 45.0] {
        let head = Scanner {
            angle,
            ..Scanner::default()
        };
        for (level, slope) in [(0.0, 0.0), (1.3, 0.05), (-1.1, -0.1)] {
            let start = std::time::Instant::now();
            let profile = head.scan(&|x, _| Some(level + slope * x), 3);
            let errors: Vec<f64> = (profile.points().iter())
                .map(|p| f64::from(p.z) - level - slope * f64::from(p.x))
                .collect();
            let n = errors.len() as f64;
            let mean = errors.iter().sum::<f64>() / n;
            let sd = (errors.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / n).sqrt();
            println!(
                "{angle} deg, level {level}, slope {slope}: {n} points, mean {mean:.5}, sd {sd:.4}, {:?}",
                start.elapsed()
            );
            assert!(n >= 0.99 * head.w as f64, "{n} points");
            assert!(mean.abs() < 0.01, "{mean}");
            assert!(sd < 0.03, "{sd}");
        }
    }
}

/// Repeated measurements of one dimension.
#[derive(Default)]
struct Cell {
    errors: Vec<f64>,
    stated: Vec<f64>,
    lost: usize,
    no_sigma: usize,
}

/// Seed of the first trial: 1, or `PROFILE_SEED` for trials that nothing was chosen on.
fn first_seed() -> u64 {
    let given = std::env::var("PROFILE_SEED");
    given.map_or(1, |s| s.parse().expect("a number"))
}

impl Cell {
    /// Runs `one` for each trial on a few threads. It returns the measured and the true value.
    fn run(trials: u64, one: impl Fn(u64) -> Option<(Measured, f64)> + Sync) -> Self {
        const THREADS: u64 = 4;
        let first = first_seed();
        let mut results: Vec<(u64, Option<(Measured, f64)>)> = std::thread::scope(|scope| {
            let hands: Vec<_> = (0..THREADS)
                .map(|t| {
                    let one = &one;
                    scope.spawn(move || {
                        (t..trials)
                            .step_by(THREADS as usize)
                            .map(|i| (i, one(first + i)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hands
                .into_iter()
                .flat_map(|h| h.join().expect("a trial"))
                .collect()
        });
        results.sort_by_key(|r| r.0);
        let mut cell = Self::default();
        for (_, r) in results {
            match r {
                None => cell.lost += 1,
                Some((m, truth)) => match m.sigma {
                    None => cell.no_sigma += 1,
                    Some(s) => {
                        cell.errors.push(m.value - truth);
                        cell.stated.push(s);
                    }
                },
            }
        }
        cell
    }

    fn bias(&self) -> f64 {
        self.errors.iter().sum::<f64>() / self.errors.len() as f64
    }

    fn spread(&self) -> f64 {
        let b = self.bias();
        let n = self.errors.len() as f64;
        (self.errors.iter().map(|e| (e - b) * (e - b)).sum::<f64>() / (n - 1.0)).sqrt()
    }

    fn sigma(&self) -> f64 {
        let n = self.stated.len() as f64;
        (self.stated.iter().map(|s| s * s).sum::<f64>() / n).sqrt()
    }

    fn ratio(&self) -> f64 {
        self.sigma() / self.spread()
    }

    /// Share of all trials whose error exceeds `k` stated standard deviations.
    fn beyond(&self, k: f64) -> f64 {
        let n = self.errors.len() + self.lost + self.no_sigma;
        let bad = self.errors.iter().zip(&self.stated);
        bad.filter(|(e, s)| e.abs() > k * **s).count() as f64 / n as f64
    }

    /// Bias and spread, as a cell of an accuracy row.
    fn row(&self) -> (f32, f32) {
        assert_eq!(self.lost + self.no_sigma, 0, "a lost trial");
        (self.bias() as f32, self.spread() as f32)
    }

    fn print(&self, name: &str) {
        self.print_with(name, 0.0);
    }

    /// `allowance` is what a user would add to the stated standard deviation.
    fn print_with(&self, name: &str, allowance: f64) {
        let n = self.errors.len() + self.lost + self.no_sigma;
        let worst = self.errors.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        let allowed = Self {
            stated: self.stated.iter().map(|s| s.hypot(allowance)).collect(),
            errors: self.errors.clone(),
            ..Self::default()
        };
        println!(
            "| {name:48} | {:+.4} | {:.4} | {:.4} | {:.2} | {:.3} | {:.1} | {:.1} | {:.1} | {:.1} |",
            self.bias(),
            self.spread(),
            self.sigma(),
            self.ratio(),
            worst,
            100.0 * self.beyond(3.0),
            100.0 * self.beyond(6.0),
            if allowance > 0.0 {
                100.0 * allowed.beyond(3.0)
            } else {
                f64::NAN
            },
            100.0 * (self.lost + self.no_sigma) as f64 / n as f64,
        );
    }
}

/// Error of the stripe centre that all samples of a level piece share, px.
const PHASE: f64 = 0.04;

const TRIALS: u64 = 300;

fn flat(laser: &vision_metrology::metric::LaserProfile) -> Profile {
    Profile::from_laser(laser, &ProfileFrame::xz())
}

fn line(
    p: &Profile,
    from: f32,
    to: f32,
    cfg: &PieceConfig,
) -> Option<Piece<vision_metrology::Line2f>> {
    Some(p.line(from..to, cfg).expect("a config")).filter(|p| p.fit.is_ok())
}

/// The largest angle that still makes a step or a gap here, radians.
const OBLIQUE: f64 = 0.1;

fn robust(c: f32) -> PieceConfig {
    PieceConfig {
        fit: FitConfig {
            loss: RobustLoss::Tukey { c },
            ..FitConfig::default()
        },
        ..PieceConfig::default()
    }
}

// ── steps ────────────────────────────────────────────────────────────────

/// Two levels, each measured over 13 mm that end 1 mm before the step.
fn step_cell(trials: u64, head: &Scanner, rise: f64, cfg: &PieceConfig) -> Cell {
    Cell::run(trials, |seed| {
        let mut r = Noise::new(seed ^ 0xABCD);
        let (x0, tilt) = (r.unit() * 0.2 - 0.1, 0.02 * (r.unit() - 0.5));
        let z0 = r.unit() * 0.4 - 0.2 - rise / 2.0;
        let surface = |x: f64, _: f64| Some(z0 + tilt * x + if x > x0 { rise } else { 0.0 });
        let p = flat(&head.scan(&surface, seed));
        let (a, b) = (line(&p, -14.0, -1.0, cfg)?, line(&p, 1.0, 14.0, cfg)?);
        let h = step(&a.fit.ok()?, &b.fit.ok()?, OBLIQUE).unwrap().height;
        Some((h.ok()?, rise * tilt.atan().cos()))
    })
}

fn at(angle: f64) -> Scanner {
    Scanner {
        angle,
        h: 260,
        ..Scanner::default()
    }
}

// ── gap and flush ────────────────────────────────────────────────────────

/// Two sheets with a gap around `x = 0`. `radius` 0 is a sharp edge.
#[derive(Clone, Copy, Default)]
struct Joint {
    gap: f64,
    flush: f64,
    radius: f64,
    /// Depth of the floor of the gap below the first sheet. 0 is a gap without one.
    floor: f64,
    /// Share of the floor, from the left, that is dark.
    dark: f64,
}

impl Joint {
    fn surface(self, x0: f64, z0: f64, tilt: f64) -> impl Fn(f64, f64) -> Option<f64> {
        move |x, _| {
            let x = x - x0;
            let r = self.radius;
            let (inside, level) = if x < 0.0 {
                (-0.5 * self.gap - x, 0.0)
            } else {
                (x - 0.5 * self.gap, self.flush)
            };
            if inside < 0.0 && self.floor > 0.0 && x > (self.dark - 0.5) * self.gap {
                return Some(z0 + tilt * x - self.floor);
            }
            let d = (r - inside).max(0.0);
            (inside >= 0.0).then(|| z0 + tilt * x + level - r + (r * r - d * d).max(0.0).sqrt())
        }
    }
}

/// How the edge of a sheet is taken.
#[derive(Clone, Copy, PartialEq)]
enum Take {
    Circle,
    End,
}

/// The gap and the flush of `j`.
fn seam_cells(trials: u64, head: &Scanner, j: Joint, take: Take) -> [Cell; 2] {
    let one = |seed: u64| {
        let mut r = Noise::new(seed ^ 0x77);
        let (x0, z0) = (0.2 * r.unit() - 0.1, 0.4 * r.unit() - 0.2 - 0.5 * j.flush);
        let tilt = 0.02 * (r.unit() - 0.5);
        let p = flat(&head.scan(&j.surface(x0, z0, tilt), seed));
        let (half, r, x0) = ((0.5 * j.gap) as f32, j.radius as f32, x0 as f32);
        let cfg = PieceConfig::default();
        let left = line(&p, -14.0, x0 - half - r - 0.3, &cfg)?;
        let right = line(&p, x0 + half + r + 0.3, 14.0, &cfg)?;
        let sheet = |face: Piece<vision_metrology::Line2f>, side: f32, end: FaceEnd| {
            let known = PieceConfig {
                correlation: face.correlation,
                ..PieceConfig::default()
            };
            let face = face.fit.ok()?;
            let edge = match take {
                Take::Circle => {
                    let (a, b) = (x0 + side * (half + 0.1 * r), x0 + side * (half + r));
                    let round = p.circle(a.min(b)..a.max(b), &known).unwrap();
                    // Too few points to show their own noise, so they take that of the face.
                    let noise = face.point_sigma()?;
                    SheetEdge::Round(round.fit.ok()?.with_point_sigma(noise).ok()?)
                }
                Take::End => SheetEdge::Point(p.end_of_face(&face, end, 0.1).unwrap()?),
            };
            Some(Sheet { face, edge })
        };
        let (a, b) = (
            sheet(left, -1.0, FaceEnd::Right)?,
            sheet(right, 1.0, FaceEnd::Left)?,
        );
        let s = seam(&a, &b, OBLIQUE).unwrap();
        let cosine = tilt.atan().cos();
        // Along the datum, which is tilted.
        let along = j.gap / cosine + j.flush * tilt.atan().sin();
        Some((
            (s.gap.ok()?, along),
            (s.flush.height.ok()?, j.flush * cosine),
        ))
    };
    [
        Cell::run(trials, |s| one(s).map(|m| m.0)),
        Cell::run(trials, |s| one(s).map(|m| m.1)),
    ]
}

// ── corners, bends and beads ─────────────────────────────────────────────

/// Angle, height and place of the corner, and radius, of a bend of `open` degrees.
fn bend_cells(trials: u64, open: f64, r: f64) -> [Cell; 4] {
    let half = (0.5 * open).to_radians();
    let (k, t) = (1.0 / half.tan(), r * half.cos());
    // A roof with its sharp corner at the origin, rounded by a circle that touches both flanks.
    let roof = move |x: f64| {
        if x.abs() < t {
            (r * r - x * x).sqrt() - r / half.sin()
        } else {
            -k * x.abs()
        }
    };
    let head = Scanner {
        h: 480,
        ..Scanner::default()
    };
    let one = |seed: u64| {
        let mut n = Noise::new(seed ^ 0x99);
        let (x0, z0) = (0.2 * n.unit() - 0.1, 3.0 + 0.4 * n.unit());
        let p = flat(&head.scan(&|x, _| Some(z0 + roof(x - x0)), seed));
        let (cfg, reach) = (PieceConfig::default(), t as f32);
        let (a, b) = (
            line(&p, -8.0, -reach - 0.4, &cfg)?,
            line(&p, reach + 0.4, 8.0, &cfg)?,
        );
        let known = PieceConfig {
            correlation: a.correlation,
            ..cfg
        };
        let x = x0 as f32;
        let a = a.fit.ok()?;
        let c = p.circle(x - reach..x + reach, &known).unwrap().fit.ok()?;
        let c = c.with_point_sigma(a.point_sigma()?).ok()?;
        let k = corner(&a, &b.fit.ok()?)?;
        let sigma = |i: usize| k.point.covariance.map(|c| c[(i, i)].sqrt());
        let radius = c.covariance().map(|c| c[(2, 2)].sqrt());
        Some([
            (k.angle, 2.0 * half),
            (
                Measured {
                    value: k.point.y,
                    sigma: sigma(1),
                },
                z0,
            ),
            (
                Measured {
                    value: k.point.x,
                    sigma: sigma(0),
                },
                x0,
            ),
            (
                Measured {
                    value: f64::from(c.model.radius),
                    sigma: radius,
                },
                r,
            ),
        ])
    };
    [0, 1, 2, 3].map(|i| Cell::run(trials, |s| one(s).map(|m| m[i])))
}

/// The line through the level parts of a profile, further than `e` from its middle.
fn beside(p: &Profile, e: f32) -> Option<vision_metrology::fit::Fit<vision_metrology::Line2f>> {
    let mut sides = p.points().to_vec();
    sides
        .iter_mut()
        .for_each(|q| *q = q.filter(|q| q.x.abs() > e));
    let wide = PieceConfig {
        max_hole: 0.6,
        ..PieceConfig::default()
    };
    line(&Profile::new(sides), -14.0, 14.0, &wide)?.fit.ok()
}

/// Area and crown of a bead `w` wide and `c` high, a segment of a circle, on a sheet.
fn bead_cells(trials: u64, w: f64, c: f64) -> [Cell; 2] {
    let r = (w * w / 4.0 + c * c) / (2.0 * c);
    let bead = move |x: f64| {
        if x.abs() < w / 2.0 {
            (r * r - x * x).sqrt() - (r - c)
        } else {
            0.0
        }
    };
    let half = (w / 2.0 / r).asin();
    let area = r * r * (half - half.sin() * half.cos());
    let head = at(30.0);
    let one = |seed: u64| {
        let mut n = Noise::new(seed ^ 0x55);
        let (x0, z0) = (0.2 * n.unit() - 0.1, 0.4 * n.unit() - 0.8);
        let p = flat(&head.scan(&|x, _| Some(z0 + bead(x - x0)), seed));
        let e = (w / 2.0 + 0.5) as f32;
        let sheet = beside(&p, e)?;
        let a = p.area(-e..e, &sheet, 0.3).unwrap();
        let top = p
            .extremum(-e..e, Extreme::Highest, Some(&sheet), 1.5)
            .unwrap()
            .ok()?;
        Some(((a.net, area), (top.height, c)))
    };
    [
        Cell::run(trials, |s| one(s).map(|m| m.0)),
        Cell::run(trials, |s| one(s).map(|m| m.1)),
    ]
}

// ── height maps ──────────────────────────────────────────────────────────

/// A scan of 50 profiles, 0.2 mm apart, as a map with cells of 0.1 mm, which is two samples, by one
/// feed. `jolt` is the standard deviation of the feed and of the height of the head.
fn scan(
    head: &Scanner,
    surface: &(dyn Fn(f64, f64) -> Option<f64> + Sync),
    jolt: [f64; 2],
    seed: u64,
) -> HeightMap {
    let mut r = Noise::new(seed ^ 0x1234);
    let mut map = HeightMap::new(HeightGrid {
        origin: Point2f::new(0.5 - head.w as f32 * 0.025, 0.0),
        step: Vec2f::new(0.1, 0.2),
        width: head.w / 2 - 10,
        height: 50,
    })
    .unwrap();
    for k in 0..50u32 {
        let (at, dz) = (
            0.2 * f64::from(k) + jolt[0] * r.normal(),
            jolt[1] * r.normal(),
        );
        let shifted = |x: f64, y: f64| surface(x, y + at).map(|z| z + dz);
        let laser = head.scan(&shifted, seed * 1000 + u64::from(k));
        map.add_at(laser.points(), Vec3f::new(0.0, 0.2, 0.0), f64::from(k));
    }
    map
}

fn small(speckle: f64) -> Scanner {
    Scanner {
        w: 240,
        h: 120,
        speckle,
        ..Scanner::default()
    }
}

fn mask(map: &HeightMap, f: impl Fn(f64, f64) -> bool) -> Image<u8> {
    let g = map.grid();
    Image::from_fn(g.width, g.height, |c, r| {
        let p = map.center(c, r);
        u8::from(f(f64::from(p.x), f64::from(p.y)))
    })
}

/// The volume of a dome `high` mm high and 4 mm wide on a plate, the height of the plate under it, and
/// the flatness of the plate.
fn dome_cells(
    trials: u64,
    high: f64,
    speckle: f64,
    wave: f64,
    jolt: [f64; 2],
) -> ([Cell; 2], [f64; 4]) {
    let truth = high * std::f64::consts::PI * 4.0 / 2.0;
    let head = small(speckle);
    let from = |x: f64, y: f64| (x - 1.0).hypot(y - 5.0);
    let one = |seed: u64| {
        let mut r = Noise::new(seed ^ 0x99);
        let z0 = 0.4 * r.unit() - 0.8;
        let (tx, ty, phase) = (0.02 * r.normal(), 0.01 * r.normal(), 6.3 * r.unit());
        let surface = |x: f64, y: f64| {
            let plate = z0 + tx * x + ty * (y - 5.0) + wave * (1.5 * x + phase).sin();
            Some(plate + high * (1.0 - from(x, y).powi(2) / 4.0).max(0.0))
        };
        let map = scan(&head, &surface, jolt, seed);
        let plate = mask(&map, |x, y| from(x, y) > 2.4);
        let plate = Some(plate.as_view());
        let p = map.plane(plate, &FitConfig::default()).unwrap();
        let dome = mask(&map, |x, y| from(x, y) < 2.3);
        let v = map.volume(&p, Some(dome.as_view())).unwrap();
        assert!(v.missing_area < 0.1, "{}", v.missing_area);
        let zone = |share| map.flatness(&p, plate, share).unwrap().zone;
        let under = Measured {
            value: p.at(1.0, 5.0),
            sigma: p.sigma_at(1.0, 5.0),
        };
        (
            (v.net, truth),
            (under, z0 + tx),
            [zone(1.0), zone(0.999), zone(0.99), p.rms],
        )
    };
    let form = std::sync::Mutex::new([0.0; 4]);
    let volume = Cell::run(trials, |s| {
        let m = one(s);
        let mut f = form.lock().unwrap();
        (0..4).for_each(|i| f[i] += m.2[i] / trials as f64);
        Some(m.0)
    });
    let under = Cell::run(trials, |s| Some(one(s).1));
    ([volume, under], form.into_inner().unwrap())
}

/// The step from a plate to a pad on it.
fn pad_cell(trials: u64, rise: f64) -> Cell {
    let head = small(0.1);
    Cell::run(trials, |seed| {
        let z0 = -0.4 * Noise::new(seed).unit();
        let surface = |x: f64, y: f64| Some(z0 + if x > 0.513 && y > 4.13 { rise } else { 0.0 });
        let map = scan(&head, &surface, [0.0; 2], seed);
        let region = |f: &dyn Fn(f64, f64) -> bool| {
            map.plane(Some(mask(&map, f).as_view()), &FitConfig::default())
                .unwrap()
        };
        let plate = region(&|x, y| x < 0.0 || y < 3.7);
        let top = region(&|x, y| x > 1.0 && y > 4.6);
        Some((plane_step(&plate, &top).height, rise))
    })
}

// ── rows of the accuracy suite ───────────────────────────────────────────

fn worst(cells: impl IntoIterator<Item = Cell>) -> super::Measured {
    super::Measured::worst_of(cells.into_iter().map(|c| c.row()))
}

/// Steps of 0.1 to 10 mm at 15° to 45°, and with speckle of 0.3, mm.
pub(super) fn step_height() -> super::Measured {
    let cfg = PieceConfig::default();
    let speckled = Scanner {
        speckle: 0.3,
        ..at(30.0)
    };
    worst([
        step_cell(40, &at(15.0), 0.1, &cfg),
        step_cell(40, &at(30.0), 2.0, &cfg),
        step_cell(40, &at(45.0), 10.0, &cfg),
        step_cell(40, &speckled, 0.5, &cfg),
    ])
}

fn joints(flush: usize) -> Vec<Cell> {
    let head = Scanner {
        shadows: true,
        ..at(30.0)
    };
    [
        (
            Joint {
                gap: 0.2,
                ..Joint::default()
            },
            Take::End,
        ),
        (
            Joint {
                gap: 2.0,
                flush: 1.0,
                ..Joint::default()
            },
            Take::End,
        ),
        (
            Joint {
                gap: 1.0,
                floor: 1.0,
                ..Joint::default()
            },
            Take::End,
        ),
        (
            Joint {
                gap: 1.0,
                flush: 0.3,
                radius: 1.0,
                ..Joint::default()
            },
            Take::Circle,
        ),
        (
            Joint {
                gap: 5.0,
                flush: 0.3,
                radius: 2.0,
                ..Joint::default()
            },
            Take::Circle,
        ),
    ]
    .into_iter()
    .map(|(j, take)| {
        let [gap, height] = seam_cells(24, &head, j, take);
        if flush == 1 { height } else { gap }
    })
    .collect()
}

/// Gaps of 0.2 to 5 mm between sharp and round edges, mm.
pub(super) fn gap() -> super::Measured {
    worst(joints(0))
}

/// The flush at the same gaps, mm.
pub(super) fn flush() -> super::Measured {
    worst(joints(1))
}

/// Angle of bends of 90° and 150°, radians.
pub(super) fn bend_angle() -> super::Measured {
    worst([(90.0, 2.0), (150.0, 3.0)].map(|(open, r)| {
        let [angle, ..] = bend_cells(24, open, r);
        angle
    }))
}

/// Radius of 2 mm of a bend of 90°, mm.
pub(super) fn bend_radius() -> super::Measured {
    let [.., radius] = bend_cells(40, 90.0, 2.0);
    worst([radius])
}

/// Section of beads of 0.8 and 14 mm², mm².
pub(super) fn bead_section() -> super::Measured {
    worst([(4.0, 0.3), (8.0, 2.5)].map(|(w, c)| {
        let [area, _] = bead_cells(24, w, c);
        area
    }))
}

/// Crown of the same beads, mm.
pub(super) fn bead_crown() -> super::Measured {
    worst([(4.0, 0.3), (8.0, 2.5)].map(|(w, c)| {
        let [_, crown] = bead_cells(24, w, c);
        crown
    }))
}

/// Volume of a dome of 9.4 mm³ in a height map, mm³.
pub(super) fn dome_volume() -> super::Measured {
    let ([volume, _], _) = dome_cells(12, 1.5, 0.1, 0.0, [0.0; 2]);
    worst([volume])
}

/// Step of 0.8 mm between two regions of a height map, mm.
pub(super) fn pad_height() -> super::Measured {
    worst([pad_cell(12, 0.8)])
}

/// The stated standard deviation is that of the errors, as far as a hundred trials show it, and no
/// error is above 5 of them.
#[test]
fn the_stated_sigma_is_the_spread() {
    let check = |name: &str, c: Cell| {
        assert!((0.75..1.4).contains(&c.ratio()), "{name}: {:.2}", c.ratio());
        assert_eq!(c.beyond(5.0), 0.0, "{name}");
    };
    let cfg = PieceConfig::default();
    check("step", step_cell(100, &at(30.0), 0.5, &cfg));
    check(
        "step, speckle",
        step_cell(
            100,
            &Scanner {
                speckle: 0.3,
                ..at(30.0)
            },
            0.5,
            &cfg,
        ),
    );
    let head = Scanner {
        shadows: true,
        ..at(30.0)
    };
    let [gap, flush] = seam_cells(
        100,
        &head,
        Joint {
            gap: 1.0,
            flush: 0.3,
            ..Joint::default()
        },
        Take::End,
    );
    check("gap", gap);
    check("flush", flush);
    let [angle, height, across, _] = bend_cells(100, 120.0, 3.0);
    check("bend", angle);
    check("corner height", height);
    check("corner across", across);
    let [area, crown] = bead_cells(100, 6.0, 1.0);
    check("section", area);
    check("crown", crown);
}

/// A gap with a floor in it is the usual one. Without a test for it the ends of the faces lay up to half
/// a sample too far inside.
#[test]
fn a_floor_in_the_gap_does_not_widen_it() {
    let head = Scanner {
        shadows: true,
        ..at(30.0)
    };
    for floor in [0.5, 3.0] {
        let j = Joint {
            gap: 1.0,
            floor,
            ..Joint::default()
        };
        let [gap, _] = seam_cells(60, &head, j, Take::End);
        let (bias, wrong) = (gap.bias(), gap.beyond(3.0));
        assert!(bias.abs() < 0.01 && wrong < 0.02, "{floor}: {bias} {wrong}");
    }
}

/// A piece that reaches over the edge, or holds a reflection, states an error of the size it has.
#[test]
fn a_wrong_range_widens_the_sigma() {
    let head = at(30.0);
    let cell = Cell::run(40, |seed| {
        let p = flat(&head.scan(&|x, _| Some(if x > 0.0 { 0.5 } else { 0.0 }), seed));
        let piece = line(&p, -1.0, 14.0, &PieceConfig::default())?;
        let far = MeasuredPoint {
            x: 6.5,
            y: -50.0,
            covariance: Some(nalgebra::Matrix2::zeros()),
        };
        Some((point_line_distance(far, &piece.fit.ok()?), 50.5))
    });
    assert!(
        cell.bias().abs() > 0.02 && cell.beyond(3.0) == 0.0,
        "{} {}",
        cell.bias(),
        cell.sigma()
    );
}

/// A wall beside the middle of the lit band hides the band from the camera, though the surface is
/// level in the plane of the sheet itself.
#[test]
fn the_scanner_sees_an_obstacle_beside_the_sheet() {
    let head = Scanner {
        shadows: true,
        noise: 0.0,
        speckle: 0.0,
        ..small(0.0)
    };
    let lit = |wall: f64| {
        let img = head.render(&|_, y| Some(if y < -0.02 { wall } else { 0.0 }), 1);
        // The row of the level surface.
        let row = img.as_view().row(head.h / 2).to_vec();
        row.iter().map(|&v| f64::from(v)).sum::<f64>() / row.len() as f64
    };
    let (open, hidden) = (lit(0.0), lit(3.0));
    assert!(open > 100.0 && hidden < 0.5 * open, "{open} {hidden}");
}
