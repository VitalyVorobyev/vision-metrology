//! The synthetic scanner of `examples/common/scanner.rs`, checked against its own truth.

#[path = "../examples/common/scanner.rs"]
mod scanner;

use scanner::Scanner;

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

use scanner::{Ghost, Noise};
use vision_metrology::profile::*;
use vision_metrology::relate::{Measured, MeasuredPoint, point_line_distance};
use vision_metrology::{Image, Point2f, Vec2f, Vec3f};

/// Repeated measurements of one dimension.
#[derive(Default)]
struct Cell {
    errors: Vec<f64>,
    stated: Vec<f64>,
    lost: usize,
    no_sigma: usize,
}

impl Cell {
    /// Runs `one` for each trial on a few threads. It returns the measured and the true value.
    fn run(trials: u64, one: impl Fn(u64) -> Option<(Measured, f64)> + Sync) -> Self {
        const THREADS: u64 = 4;
        let mut results: Vec<(u64, Option<(Measured, f64)>)> = std::thread::scope(|scope| {
            let hands: Vec<_> = (0..THREADS)
                .map(|t| {
                    let one = &one;
                    scope.spawn(move || {
                        (t..trials)
                            .step_by(THREADS as usize)
                            .map(|i| (i, one(i + 1)))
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

    fn print(&self, name: &str) {
        let worst = self.errors.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        println!(
            "{name:52} bias {:+.4} spread {:.4} sigma {:.4} ratio {:.2} worst {:.3} >3s {:4.1}% >5s {:4.1}% lost {} nosigma {}",
            self.bias(),
            self.spread(),
            self.sigma(),
            self.ratio(),
            worst,
            100.0 * self.beyond(3.0),
            100.0 * self.beyond(5.0),
            self.lost,
            self.no_sigma
        );
    }
}

const TRIALS: u64 = 120;

fn flat(head: &Scanner, laser: &vision_metrology::metric::LaserProfile) -> Profile {
    let _ = head;
    Profile::from_laser(laser, &ProfileFrame::xz())
}

fn step_cell(head: &Scanner, rise: f64, robust: bool) -> Cell {
    Cell::run(TRIALS, |seed| {
        let mut r = Noise::new(seed ^ 0xABCD);
        let (x0, z0, tilt) = (
            r.unit() * 0.2 - 0.1,
            r.unit() * 0.4 - 0.2 - rise / 2.0,
            0.02 * (r.unit() - 0.5),
        );
        let surface = |x: f64, _: f64| Some(z0 + tilt * x + if x > x0 { rise } else { 0.0 });
        let p = flat(head, &head.scan(&surface, seed));
        let mut cfg = PieceConfig::default();
        if robust {
            cfg.fit.loss = vision_metrology::fit::RobustLoss::Tukey { c: 0.15 };
        }
        let a = p.line(-14.0..-1.0, &cfg).unwrap().fit.ok()?;
        let b = p.line(1.0..14.0, &cfg).unwrap().fit.ok()?;
        let h = step(&a, &b, 0.05).unwrap().height.ok()?;
        Some((h, rise * tilt.atan().cos()))
    })
}

#[test]
#[ignore = "a table"]
fn steps() {
    for angle in [15.0, 30.0, 45.0] {
        for rise in [0.1, 0.5, 2.0, 10.0] {
            let head = Scanner {
                angle,
                h: 260,
                shadows: rise > 1.0,
                ..Scanner::default()
            };
            step_cell(&head, rise, false).print(&format!("step {rise} angle {angle}"));
        }
    }
    for sheet in [0.05, 0.1, 0.2] {
        for speckle in [0.0, 0.1, 0.3] {
            let head = Scanner {
                sheet,
                speckle,
                ..Scanner::default()
            };
            step_cell(&head, 0.5, false)
                .print(&format!("step 0.5 sheet {sheet} speckle {speckle}"));
        }
    }
    let head = Scanner {
        peak: 600.0,
        ..Scanner::default()
    };
    step_cell(&head, 0.5, false).print("saturated");
    let head = Scanner {
        peak: 25.0,
        ..Scanner::default()
    };
    step_cell(&head, 0.5, false).print("faint");
    let ghost = Some(Ghost {
        from: 3.0,
        to: 6.0,
        rise: 1.5,
        strength: 0.6,
    });
    let head = Scanner {
        ghost,
        ..Scanner::default()
    };
    step_cell(&head, 0.5, false).print("reflection 0.6");
    step_cell(&head, 0.5, true).print("reflection 0.6, robust");
}

/// Two sheets with a gap around `x = 0`. `radius` 0 is a sharp edge.
#[derive(Clone, Copy)]
struct Joint {
    gap: f64,
    flush: f64,
    radius: f64,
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
            if inside < 0.0 {
                return None;
            }
            let sag = if inside < r {
                r - (r * r - (r - inside) * (r - inside)).max(0.0).sqrt()
            } else {
                0.0
            };
            Some(z0 + tilt * x + level - sag)
        }
    }
}

fn seam_cell(head: &Scanner, j: Joint, cfg: &PieceConfig) -> [Cell; 2] {
    let one = |seed: u64| {
        let mut r = Noise::new(seed ^ 0x77);
        let (x0, z0, tilt) = (0.2 * r.unit() - 0.1, 0.4 * r.unit() - 0.2, 0.0);
        let p = flat(head, &head.scan(&j.surface(x0, z0, tilt), seed));
        let (half, r) = ((0.5 * j.gap) as f32, j.radius as f32);
        let x0 = x0 as f32;
        let left = p.line(-14.0..x0 - half - r - 0.3, cfg).unwrap().fit.ok()?;
        let right = p.line(x0 + half + r + 0.3..14.0, cfg).unwrap().fit.ok()?;
        let cfg = &PieceConfig {
            correlation: p.line(-14.0..x0 - half - r - 0.3, cfg).unwrap().correlation,
            ..cfg.clone()
        };
        let (a, b) = if r > 0.0 {
            let a = p
                .circle(x0 - half - r..x0 - half - 0.1 * r, cfg)
                .unwrap()
                .fit
                .ok()?;
            let b = p
                .circle(x0 + half + 0.1 * r..x0 + half + r, cfg)
                .unwrap()
                .fit
                .ok()?;
            (SheetEdge::Round(a), SheetEdge::Round(b))
        } else {
            let a = p.end_of_face(&left, FaceEnd::Right, 0.1).unwrap()?;
            let b = p.end_of_face(&right, FaceEnd::Left, 0.1).unwrap()?;
            (SheetEdge::Point(a), SheetEdge::Point(b))
        };
        let s = seam(
            &Sheet {
                face: left,
                edge: a,
            },
            &Sheet {
                face: right,
                edge: b,
            },
            0.1,
        )
        .unwrap();
        Some((s.gap.ok()?, s.flush.height.ok()?))
    };
    [
        Cell::run(TRIALS, |s| one(s).map(|m| (m.0, j.gap))),
        Cell::run(TRIALS, |s| one(s).map(|m| (m.1, j.flush))),
    ]
}

#[test]
#[ignore = "a table"]
fn gaps() {
    let cfg = PieceConfig::default();
    for (gap, flush, radius) in [
        (0.2, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.3, 0.0),
        (5.0, 0.0, 0.0),
        (0.2, 0.0, 0.5),
        (0.5, 0.3, 0.5),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (3.0, 0.3, 1.0),
        (5.0, 0.3, 2.0),
    ] {
        for shadows in [true] {
            let head = Scanner {
                shadows,
                ..Scanner::default()
            };
            let [g, f] = seam_cell(&head, Joint { gap, flush, radius }, &cfg);
            g.print(&format!("gap {gap} flush {flush} r {radius}"));
            f.print("   flush");
        }
    }
}

#[test]
#[ignore = "a table"]
fn shapes() {
    let cfg = PieceConfig::default();
    // A bend: two flanks at an angle joined by a radius on the outside.
    for (open, r) in [(90.0f64, 2.0), (120.0, 1.0), (120.0, 3.0), (150.0, 3.0)] {
        let half = (0.5 * open).to_radians();
        let k = 1.0 / half.tan();
        let bend = move |x: f64| {
            // A roof with its sharp corner at the origin, rounded by a circle that touches both flanks.
            let cz = -r / half.sin();
            let t = r * half.cos();
            if x.abs() < t {
                cz + (r * r - x * x).sqrt()
            } else {
                -k * x.abs()
            }
        };
        let t = (r * half.cos()) as f32;
        let head = Scanner {
            h: 480,
            ..Scanner::default()
        };
        let one = |seed: u64| {
            let mut n = Noise::new(seed ^ 0x99);
            let (x0, z0) = (0.2 * n.unit() - 0.1, 3.0 + 0.4 * n.unit());
            let p = flat(&head, &head.scan(&|x, _| Some(z0 + bend(x - x0)), seed));
            let a = p.line(-8.0..-t - 0.4, &cfg).unwrap().fit.ok()?;
            let b = p.line(t + 0.4..8.0, &cfg).unwrap().fit.ok()?;
            let c = p
                .circle(x0 as f32 - t..x0 as f32 + t, &cfg)
                .unwrap()
                .fit
                .ok()?;
            let k = corner(&a, &b)?;
            let var = c.covariance().map(|c| c[(2, 2)].sqrt());
            Some((
                k,
                (x0, z0),
                Measured {
                    value: f64::from(c.model.radius),
                    sigma: var,
                },
            ))
        };
        Cell::run(TRIALS, |s| one(s).map(|m| (m.0.angle, 2.0 * half)))
            .print(&format!("bend {open} r {r}: angle"));
        let y = |s| {
            one(s).map(|m| {
                (
                    Measured {
                        value: m.0.point.y,
                        sigma: m.0.point.covariance.map(|c| c[(1, 1)].sqrt()),
                    },
                    m.1.1,
                )
            })
        };
        Cell::run(TRIALS, y).print("   corner height");
        let x = |s| {
            one(s).map(|m| {
                (
                    Measured {
                        value: m.0.point.x,
                        sigma: m.0.point.covariance.map(|c| c[(0, 0)].sqrt()),
                    },
                    m.1.0,
                )
            })
        };
        Cell::run(TRIALS, x).print("   corner across");
        Cell::run(TRIALS, |s| one(s).map(|m| (m.2, r))).print("   radius");
    }
    // A bead on a sheet: the cap of a circle of width w and height c.
    for (w, c) in [(6.0f64, 1.0f64), (4.0, 0.3), (8.0, 2.5)] {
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
        let head = Scanner {
            h: 260,
            ..Scanner::default()
        };
        let one = |seed: u64| {
            let mut n = Noise::new(seed ^ 0x55);
            let (x0, z0) = (0.2 * n.unit() - 0.1, 0.4 * n.unit() - 0.8);
            let p = flat(&head, &head.scan(&|x, _| Some(z0 + bead(x - x0)), seed));
            let e = (w / 2.0 + 0.5) as f32;
            // The sheet on both sides of the bead.
            let mut sides = p.points().to_vec();
            sides
                .iter_mut()
                .for_each(|q| *q = q.filter(|q| q.x.abs() > e));
            let sheet = Profile::new(sides)
                .line(
                    -14.0..14.0,
                    &PieceConfig {
                        max_hole: 0.6,
                        ..cfg.clone()
                    },
                )
                .unwrap()
                .fit
                .ok()?;
            let a = p.area(-e..e, &sheet, 0.3).unwrap();
            let top = p
                .extremum(-e..e, Extreme::Highest, Some(&sheet), 1.5)
                .unwrap()
                .ok()?;
            Some((a.net, top.height))
        };
        Cell::run(TRIALS, |s| one(s).map(|m| (m.0, area)))
            .print(&format!("bead {w} x {c}: area {area:.3}"));
        Cell::run(TRIALS, |s| one(s).map(|m| (m.1, c))).print("   crown");
    }
}

#[test]
#[ignore = "a table"]
fn short_pieces() {
    for speckle in [0.05, 0.1, 0.3] {
        let head = Scanner {
            speckle,
            ..Scanner::default()
        };
        for length in [1.0f32, 2.0, 3.0, 5.0, 12.0] {
            for known in [false, true] {
                let sum = std::sync::Mutex::new((0.0, 0.0));
                let cell = Cell::run(TRIALS, |seed| {
                    let mut r = Noise::new(seed ^ 0xABCD);
                    let z0 = 0.4 * r.unit();
                    let p = flat(&head, &head.scan(&|x, _| Some(z0 + 0.01 * x), seed));
                    let mut cfg = PieceConfig::default();
                    if known {
                        cfg.correlation = p.line(-15.0..-2.0, &cfg).unwrap().correlation;
                    }
                    let l = p.line(0.0..length, &cfg).unwrap();
                    let f = l.correlation.unwrap();
                    let mut s = sum.lock().unwrap();
                    s.0 += f;
                    s.1 += 1.0;
                    let truth = MeasuredPoint {
                        x: f64::from(length) / 2.0,
                        y: z0 + 0.005 * f64::from(length),
                        covariance: Some(nalgebra::Matrix2::zeros()),
                    };
                    let l = l.fit.ok()?;
                    let mut d = point_line_distance(truth, &l);
                    // Signed.
                    let e = (f64::from(l.model.p.y) - z0 - 0.01 * f64::from(l.model.p.x)).signum();
                    d.value *= e;
                    Some((d, 0.0))
                });
                let s = sum.lock().unwrap();
                cell.print(&format!(
                    "speckle {speckle} line of {length} mm, known {known}, factor {:.2}",
                    s.0 / s.1
                ));
            }
        }
    }
}

#[test]
#[ignore = "a table"]
fn wrong_steps() {
    let base = Scanner::default();
    let ghost = |strength, rise| Scanner {
        ghost: Some(Ghost {
            from: 3.0,
            to: 6.0,
            rise,
            strength,
        }),
        ..Scanner::default()
    };
    let cases: [(&str, Scanner, f64, f64, f64); 9] = [
        ("clean", base.clone(), 0.0, 0.0, 0.0),
        ("range over the edge by 0.5", base.clone(), 0.5, 0.0, 0.0),
        ("range over the edge by 1", base.clone(), 1.0, 0.0, 0.0),
        ("range over the edge by 2", base.clone(), 2.0, 0.0, 0.0),
        (
            "reflection x2 at 1.5 mm over 3 of 13",
            ghost(2.0, 1.5),
            0.0,
            0.0,
            0.0,
        ),
        (
            "reflection x2 at 0.3 mm over 3 of 13",
            ghost(2.0, 0.3),
            0.0,
            0.0,
            0.0,
        ),
        (
            "reflection x0.6 at 0.15 mm (merged)",
            ghost(0.6, 0.15),
            0.0,
            0.0,
            0.0,
        ),
        ("wave of 0.02 mm, 8 mm long", base.clone(), 0.0, 0.02, 0.0),
        ("no light over 2 of 13 mm", base, 0.0, 0.0, 2.0),
    ];
    for (name, head, over, wave, hole) in cases {
        for robust in [false, true] {
            let cell = Cell::run(TRIALS, |seed| {
                let mut r = Noise::new(seed ^ 0xABCD);
                let (z0, phase) = (r.unit() * 0.4 - 0.5, 6.3 * r.unit());
                let surface = |x: f64, _: f64| {
                    (!(5.0..5.0 + hole).contains(&x)).then(|| {
                        z0 + wave * (x * 0.785 + phase).sin() + if x > 0.0 { 0.5 } else { 0.0 }
                    })
                };
                let p = flat(&head, &head.scan(&surface, seed));
                let mut cfg = PieceConfig::default();
                if robust {
                    cfg.fit.loss = vision_metrology::fit::RobustLoss::Tukey { c: 0.1 };
                }
                let a = p.line(-14.0..-1.0, &cfg).unwrap().fit.ok()?;
                let b = p
                    .line(if over > 0.0 { -over as f32 } else { 1.0 }..14.0, &cfg)
                    .unwrap()
                    .fit
                    .ok()?;
                Some((step(&a, &b, 0.2).unwrap().height.ok()?, 0.5))
            });
            cell.print(&format!("{name}{}", if robust { ", robust" } else { "" }));
        }
    }
}

/// A scan of `n` profiles, `feed` mm apart, of a surface given over the table, as a map of 0.1 mm, two samples, by one feed. The errors of the feed
/// and of the height of the head have the standard deviations `jitter`.
fn scan(
    head: &Scanner,
    surface: &(dyn Fn(f64, f64) -> Option<f64> + Sync),
    n: usize,
    feed: f64,
    jitter: [f64; 2],
    seed: u64,
) -> HeightMap {
    let mut r = Noise::new(seed ^ 0x1234);
    let grid = HeightGrid {
        origin: Point2f::new(-(head.w as f32) * 0.025 + 0.5, 0.0),
        step: Vec2f::new(0.1, feed as f32),
        width: head.w / 2 - 10,
        height: n,
    };
    let mut map = HeightMap::new(grid).unwrap();
    for k in 0..n {
        let (dy, dz) = (jitter[0] * r.normal(), jitter[1] * r.normal());
        let at = k as f64 * feed + dy;
        let laser = head.scan(
            &|x, y| surface(x, y + at).map(|z| z + dz),
            seed * 1000 + k as u64,
        );
        map.add_at(laser.points(), Vec3f::new(0.0, feed as f32, 0.0), k as f64);
    }
    map
}

#[test]
#[ignore = "a table"]
fn maps() {
    // A pad 0.8 mm high with its edge round, a groove, on a plate that is tilted and has a wave.
    let dome = |x: f64, y: f64| {
        let d = 1.0 - ((x - 1.0).powi(2) + (y - 5.0).powi(2)) / 4.0;
        1.5 * d.max(0.0)
    };
    let truth_volume = 1.5 * std::f64::consts::PI * 4.0 / 2.0;
    for (name, wave, jitter, speckle) in [
        ("plain", 0.0, [0.0, 0.0], 0.1),
        ("speckle 0.3", 0.0, [0.0, 0.0], 0.3),
        ("wave 0.02 mm", 0.02, [0.0, 0.0], 0.1),
        ("jolts 0.005 mm up, 0.02 along", 0.0, [0.02, 0.005], 0.1),
    ] {
        let head = Scanner {
            w: 240,
            h: 120,
            speckle,
            ..Scanner::default()
        };
        let (n, feed) = (50, 0.2);
        let one = |seed: u64| {
            let mut r = Noise::new(seed ^ 0x99);
            let (z0, tx, ty, phase) = (
                0.4 * r.unit() - 0.8,
                0.02 * r.normal(),
                0.01 * r.normal(),
                6.3 * r.unit(),
            );
            let plate =
                move |x: f64, y: f64| z0 + tx * x + ty * (y - 5.0) + wave * (1.5 * x + phase).sin();
            let map = scan(
                &head,
                &|x, y| Some(plate(x, y) + dome(x, y)),
                n,
                feed,
                jitter,
                seed,
            );
            let near = |c: usize, r: usize| {
                let p = map.center(c, r);
                f64::from(p.x - 1.0).hypot(f64::from(p.y - 5.0))
            };
            let mask = |f: &dyn Fn(f64) -> bool| {
                Image::from_fn(map.grid().width, n, |c, r| u8::from(f(near(c, r))))
            };
            let off = mask(&|d| d > 2.4);
            let cfg = vision_metrology::fit::FitConfig::default();
            let p = map.plane(Some(off.as_view()), &cfg).unwrap();
            let v = map.volume(&p, Some(mask(&|d| d < 2.3).as_view())).unwrap();
            assert!(v.missing_area < 0.5, "{}", v.missing_area);
            let flat = map.flatness(&p, Some(off.as_view()), 1.0).unwrap().zone;
            let most = map.flatness(&p, Some(off.as_view()), 0.999).unwrap().zone;
            // The plate at the middle of the points.
            let e = p.at(1.0, 5.0) - (z0 + tx);
            (
                v.net,
                Measured {
                    value: e,
                    sigma: p.sigma_at(1.0, 5.0),
                },
                flat,
                most,
                p.rms,
            )
        };
        let trials = 40;
        let start = std::time::Instant::now();
        let forms = std::sync::Mutex::new((0.0, 0.0, 0.0));
        let volume = Cell::run(trials, |s| {
            let m = one(s);
            let mut f = forms.lock().unwrap();
            (f.0, f.1, f.2) = (
                f.0 + m.2 / trials as f64,
                f.1 + m.3 / trials as f64,
                f.2 + m.4 / trials as f64,
            );
            Some((m.0, truth_volume))
        });
        volume.print(&format!("{name}: volume {truth_volume:.3}"));
        Cell::run(trials, |s| Some((one(s).1, 0.0))).print("   plate under the dome");
        let f = forms.lock().unwrap();
        println!(
            "   flatness {:.4}, of 99.9 % {:.4}, rms {:.4}, true {:.4}, {:?}",
            f.0,
            f.1,
            f.2,
            2.0 * wave,
            start.elapsed()
        );
    }
    // A pad: the step between two regions.
    for rise in [0.1, 0.8] {
        let head = Scanner {
            w: 240,
            h: 120,
            ..Scanner::default()
        };
        let pad = |x: f64, y: f64| x > 0.513 && y > 4.13;
        let one = |seed: u64| {
            let z0 = -0.4 * Noise::new(seed).unit();
            let map = scan(
                &head,
                &|x, y| Some(z0 + if pad(x, y) { rise } else { 0.0 }),
                50,
                0.2,
                [0.0, 0.0],
                seed,
            );
            let mask = |f: &dyn Fn(f64, f64) -> bool| {
                Image::from_fn(map.grid().width, 50, |c, r| {
                    u8::from(f(
                        f64::from(map.center(c, r).x),
                        f64::from(map.center(c, r).y),
                    ))
                })
            };
            let cfg = vision_metrology::fit::FitConfig::default();
            let top = mask(&|x, y| x > 1.0 && y > 4.6);
            let low = mask(&|x, y| x < 0.0 || y < 3.7);
            let a = map.plane(Some(low.as_view()), &cfg).unwrap();
            let b = map.plane(Some(top.as_view()), &cfg).unwrap();
            Some((plane_step(&a, &b).height, rise))
        };
        Cell::run(40, one).print(&format!("pad {rise}"));
    }
}
