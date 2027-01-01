//! The tables of `docs/evidence/profiles.md`, as ignored tests.

use super::scanner::{Ghost, Streak};
use super::*;

/// Trials of a map, each of 50 images.
const MAPS: u64 = 100;

fn header(title: &str) {
    println!(
        "\n{title}\n| case | bias | spread | sigma | ratio | worst | >3s % | >6s % | >3s allowed % | none % |"
    );
}

#[test]
#[ignore = "a table"]
fn steps() {
    let cfg = PieceConfig::default();
    let print = |head: &Scanner, rise: f64, name: String| {
        let allowance = PHASE * head.height_per_px();
        step_cell(TRIALS, head, rise, &cfg).print_with(&name, allowance);
    };
    header("Steps, mm: size and angle of triangulation");
    for angle in [15.0, 30.0, 45.0] {
        for rise in [0.1, 0.5, 2.0, 10.0] {
            let head = Scanner {
                shadows: rise > 1.0,
                ..at(angle)
            };
            print(&head, rise, format!("{rise} mm, {angle} deg"));
        }
    }
    header("A step of 0.5 mm, mm: thickness of the sheet, one sigma, and contrast of the speckle");
    for sheet in [0.05, 0.1, 0.2] {
        for speckle in [0.0, 0.1, 0.3] {
            print(
                &Scanner {
                    sheet,
                    speckle,
                    ..at(30.0)
                },
                0.5,
                format!("{sheet} mm, {speckle}"),
            );
        }
    }
    header("A step of 0.5 mm, mm: exposure");
    for peak in [25.0, 160.0, 600.0, 2000.0] {
        print(
            &Scanner { peak, ..at(30.0) },
            0.5,
            format!("peak of {peak}"),
        );
    }
}

/// Lines on one level surface: the height at the middle of the piece.
#[test]
#[ignore = "a table"]
fn short_pieces() {
    header("The height of a level piece, mm, by its length at 0.05 mm per sample");
    let head = at(30.0);
    for length in [1.0f32, 2.0, 2.9, 3.1, 6.0, 9.0, 12.0] {
        for given in [false, true] {
            let cell = Cell::run(TRIALS, |seed| {
                let z0 = 0.4 * Noise::new(seed ^ 0xABCD).unit();
                let p = flat(&head.scan(&|x, _| Some(z0 + 0.01 * x), seed));
                let long = line(&p, -15.0, -2.0, &PieceConfig::default())?;
                let cfg = PieceConfig {
                    correlation: long.correlation.filter(|_| given),
                    ..PieceConfig::default()
                };
                let l = line(&p, 0.0, length, &cfg)?.fit.ok()?;
                let truth = MeasuredPoint {
                    x: f64::from(length) / 2.0,
                    y: z0 + 0.005 * f64::from(length),
                    covariance: Some(nalgebra::Matrix2::zeros()),
                    status: FitStatus::Converged,
                };
                let mut d = point_line_distance(truth, &l);
                let over = f64::from(l.model.p.y) - z0 - 0.01 * f64::from(l.model.p.x);
                d.value = d.value.copysign(over);
                Some((d, 0.0))
            });
            let how = if given {
                "correlation of a longer piece"
            } else {
                "default"
            };
            cell.print_with(&format!("{length} mm, {how}"), PHASE * head.height_per_px());
        }
    }
}

/// What can go wrong with a step of 0.5 mm.
#[test]
#[ignore = "a table"]
fn wrong_steps() {
    header("A step of 0.5 mm, mm, under conditions that nobody noticed");
    let base = at(30.0);
    let ghost = |strength, rise, from, to| Scanner {
        ghost: Some(Ghost {
            from,
            to,
            rise,
            strength,
        }),
        ..at(30.0)
    };
    let cases: [(&str, Scanner, f64, f64, f64); 12] = [
        ("nothing", base.clone(), 0.0, 0.0, 0.0),
        (
            "range 0.5 of 13 mm over the edge",
            base.clone(),
            0.5,
            0.0,
            0.0,
        ),
        ("range 1 mm over the edge", base.clone(), 1.0, 0.0, 0.0),
        ("range 2 mm over the edge", base.clone(), 2.0, 0.0, 0.0),
        ("range 4 mm over the edge", base.clone(), 4.0, 0.0, 0.0),
        (
            "reflection 2x as bright, 1.5 mm up, over 3 mm",
            ghost(2.0, 1.5, 3.0, 6.0),
            0.0,
            0.0,
            0.0,
        ),
        (
            "reflection 2x as bright, 0.3 mm up, over 3 mm",
            ghost(2.0, 0.3, 3.0, 6.0),
            0.0,
            0.0,
            0.0,
        ),
        (
            "reflection 0.6x, 0.15 mm up, over 3 mm",
            ghost(0.6, 0.15, 3.0, 6.0),
            0.0,
            0.0,
            0.0,
        ),
        (
            "reflection 0.6x, 0.15 mm up, over the piece",
            ghost(0.6, 0.15, 0.5, 20.0),
            0.0,
            0.0,
            0.0,
        ),
        (
            "reflection 2x, 1.5 mm up, over the piece",
            ghost(2.0, 1.5, 0.5, 20.0),
            0.0,
            0.0,
            0.0,
        ),
        ("a wave of 0.02 mm, 8 mm long", base.clone(), 0.0, 0.02, 0.0),
        ("no light over 2 of 13 mm", base, 0.0, 0.0, 2.0),
    ];
    for (name, head, over, wave, hole) in cases {
        for cfg in [PieceConfig::default(), robust(0.1)] {
            let cell = Cell::run(TRIALS, |seed| {
                let mut r = Noise::new(seed ^ 0xABCD);
                let (z0, phase) = (r.unit() * 0.4 - 0.5, 6.3 * r.unit());
                let surface = |x: f64, _: f64| {
                    let z = z0 + wave * (x * 0.785 + phase).sin() + if x > 0.0 { 0.5 } else { 0.0 };
                    (!(5.0..5.0 + hole).contains(&x)).then_some(z)
                };
                let p = flat(&head.scan(&surface, seed));
                let from = if over > 0.0 { -over as f32 } else { 1.0 };
                let (a, b) = (line(&p, -14.0, -1.0, &cfg)?, line(&p, from, 14.0, &cfg)?);
                let (a, b) = (a.fit.ok()?, b.fit.ok()?);
                // The pieces overlap where the range is wrong, so the step is taken at the edge.
                let at = |l: &vision_metrology::fit::Fit<vision_metrology::Line2f>| {
                    let origin = MeasuredPoint {
                        x: 0.0,
                        y: -50.0,
                        covariance: Some(nalgebra::Matrix2::zeros()),
                        status: FitStatus::Converged,
                    };
                    point_line_distance(origin, l)
                };
                let (a, b) = (at(&a), at(&b));
                let sigma = a.sigma.zip(b.sigma).map(|(a, b)| a.hypot(b));
                Some((
                    Measured {
                        value: b.value - a.value,
                        sigma,
                        status: FitStatus::Converged,
                    },
                    0.5,
                ))
            });
            let how = if cfg.fit.loss == RobustLoss::None {
                ""
            } else {
                ", robust"
            };
            cell.print_with(&format!("{name}{how}"), PHASE * head.height_per_px());
        }
    }
}

#[test]
#[ignore = "a table"]
fn gaps() {
    let head = Scanner {
        shadows: true,
        ..at(30.0)
    };
    let joint = |gap, flush, radius| Joint {
        gap,
        flush,
        radius,
        ..Joint::default()
    };
    let print = |name: String, head: &Scanner, j: Joint, take: Take| {
        let [gap, flush] = seam_cells(TRIALS, head, j, take);
        gap.print_with(&name, 0.02);
        flush.print_with("  its flush", PHASE * head.height_per_px());
    };
    header("Gaps between sharp edges, mm, by the end of the face");
    for (gap, flush) in [(0.2, 0.0), (0.5, 0.0), (1.0, 0.3), (2.0, 1.0), (5.0, 0.0)] {
        print(
            format!("gap {gap}, flush {flush}"),
            &head,
            joint(gap, flush, 0.0),
            Take::End,
        );
    }
    header("Gaps with a floor, between sharp edges, mm");
    for (gap, flush, floor, dark) in [
        (1.0, 0.0, 0.3, 0.0),
        (1.0, 0.0, 0.5, 0.0),
        (1.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 3.0, 0.0),
        (3.0, 0.0, 3.0, 0.0),
        (0.4, 0.0, 1.0, 0.0),
        (1.0, 0.5, 1.0, 0.0),
        (1.0, 0.0, 1.0, 0.5),
        (2.0, 0.3, 2.0, 0.5),
    ] {
        let j = Joint {
            floor,
            dark,
            ..joint(gap, flush, 0.0)
        };
        let name = format!("gap {gap}, flush {flush}, floor {floor}, {dark} of it dark");
        print(name, &head, j, Take::End);
    }
    let speckled = Scanner {
        speckle: 0.3,
        ..head.clone()
    };
    let j = Joint {
        floor: 1.0,
        ..joint(1.0, 0.0, 0.0)
    };
    print("floor 1, speckle 0.3".into(), &speckled, j, Take::End);
    header("Gaps between round edges, mm, by the circle");
    for (gap, flush, r) in [
        (0.2, 0.0, 1.0),
        (0.5, 0.3, 1.0),
        (1.0, 1.0, 1.0),
        (3.0, 0.3, 1.5),
        (5.0, 0.3, 2.0),
        (1.0, 0.0, 0.5),
    ] {
        print(
            format!("gap {gap}, flush {flush}, radius {r}"),
            &head,
            joint(gap, flush, r),
            Take::Circle,
        );
    }
    header("A gap of 1 mm, mm, under other conditions");
    let sharp = joint(1.0, 0.0, 0.0);
    let round = joint(1.0, 0.0, 1.0);
    for speckle in [0.0, 0.3] {
        let head = Scanner {
            speckle,
            ..head.clone()
        };
        print(format!("sharp, speckle {speckle}"), &head, sharp, Take::End);
        print(
            format!("radius 1, speckle {speckle}"),
            &head,
            round,
            Take::Circle,
        );
    }
    let head600 = Scanner {
        peak: 600.0,
        ..head.clone()
    };
    print("sharp, saturated".into(), &head600, sharp, Take::End);
    print(
        "radius 0.3 taken for sharp".into(),
        &head,
        joint(1.0, 0.0, 0.3),
        Take::End,
    );
    print("radius 1 taken for sharp".into(), &head, round, Take::End);
    let dark = |light| Scanner {
        streak: Some(Streak {
            from: -0.75,
            to: -0.6,
            light,
        }),
        ..head.clone()
    };
    // The faces end 0.3 mm before the edge.
    print(
        "streak of 0.15 mm, 0.6x as bright, at the edge".into(),
        &dark(0.6),
        sharp,
        Take::End,
    );
    print(
        "streak of 0.15 mm, 0.2x as bright, at the edge".into(),
        &dark(0.2),
        sharp,
        Take::End,
    );
}

#[test]
#[ignore = "a table"]
fn shapes() {
    let phase = PHASE * at(30.0).height_per_px();
    header("Bends: angle (rad), corner (mm) and radius (mm)");
    for (open, r) in [(90.0, 2.0), (120.0, 1.0), (120.0, 3.0), (150.0, 3.0)] {
        let [angle, height, across, radius] = bend_cells(TRIALS, open, r);
        angle.print(&format!("{open} deg, radius {r}: angle"));
        height.print_with("  height of the corner", phase);
        across.print_with("  place of the corner along the profile", phase);
        radius.print("  radius");
    }
    header("Ribbons: section (mm2) and crown (mm)");
    for (w, c) in [(4.0, 0.3), (6.0, 1.0), (8.0, 2.5)] {
        let [area, crown] = ribbon_cells(TRIALS, w, c);
        area.print_with(&format!("{w} mm wide, {c} mm high: section"), phase * w);
        crown.print_with("  crown", phase);
    }
}

/// What `extremum` has to refuse, and what still passes.
#[test]
#[ignore = "a table"]
fn crowns() {
    let ribbon = |x: f64| (25.0 - x * x).max(16.0).sqrt() - 4.0;
    let rib = |x: f64, w: f64, c: f64| if x.abs() < w / 2.0 { c } else { 0.0 };
    type Shape = Box<dyn Fn(f64) -> Option<f64> + Sync>;
    let hole = |h: f64| -> Shape { Box::new(move |x| (x.abs() > h).then(|| ribbon(x))) };
    // Name, shape, half the width of the range, height, width of the smoothing.
    let cases: [(&str, Shape, f32, f64, f32); 13] = [
        ("ribbon of 6 by 1 mm", hole(-1.0), 3.5, 1.0, 1.0),
        (
            "no samples over 0.2 mm at the crown",
            hole(0.1),
            3.5,
            1.0,
            1.0,
        ),
        ("over 0.6 mm", hole(0.3), 3.5, 1.0, 1.0),
        ("over 1.6 mm", hole(0.8), 3.5, 1.0, 1.0),
        ("over 4 mm", hole(2.0), 3.5, 1.0, 1.0),
        (
            "flat rib, 4 by 1 mm",
            Box::new(move |x| Some(rib(x, 4.0, 1.0))),
            2.5,
            1.0,
            1.0,
        ),
        (
            "flat rib, 2 by 0.3 mm",
            Box::new(move |x| Some(rib(x, 2.0, 0.3))),
            1.5,
            0.3,
            1.0,
        ),
        (
            "flat rib, 4 by 0.1 mm",
            Box::new(move |x| Some(rib(x, 4.0, 0.1))),
            2.5,
            0.1,
            1.0,
        ),
        (
            "ridge, flanks of 45 deg",
            Box::new(|x| Some((2.0 - x.abs()).max(0.0))),
            2.5,
            2.0,
            1.0,
        ),
        (
            "ridge, flanks of 17 deg",
            Box::new(|x| Some((2.0 - 0.3 * x.abs()).max(0.0))),
            7.2,
            2.0,
            1.0,
        ),
        (
            "shallow ribbon, 3 by 0.15 mm",
            Box::new(|x| Some(((7.575f64).powi(2) - x * x).max(7.425 * 7.425).sqrt() - 7.425)),
            2.0,
            0.15,
            1.0,
        ),
        (
            "shallow ribbon, 10 by 0.3 mm",
            Box::new(|x| {
                Some((41.8167f64.powi(2) - x * x).max(41.5167 * 41.5167).sqrt() - 41.5167)
            }),
            5.5,
            0.3,
            2.0,
        ),
        ("ramp of 0.02", Box::new(|x| Some(0.02 * x)), 3.0, 0.06, 1.0),
    ];
    header("The highest point, mm");
    for (name, shape, e, truth, width) in cases {
        let cell = Cell::run(TRIALS, |seed| {
            let mut n = Noise::new(seed ^ 0x55);
            let (x0, z0) = (0.2 * n.unit() - 0.1, 0.4 * n.unit() - 0.8);
            let p = flat(&at(30.0).scan(&|x, _| shape(x - x0).map(|z| z + z0), seed));
            if name.starts_with("ramp") {
                let top = p.extremum(-e..e, Extreme::Highest, None, width).unwrap();
                return Some((top.ok()?.height, truth + z0 - 0.02 * x0));
            }
            let sheet = beside(&p, e)?;
            let top = p.extremum(-e..e, Extreme::Highest, Some(&sheet), width);
            Some((top.unwrap().ok()?.height, truth))
        });
        cell.print_with(name, PHASE * at(30.0).height_per_px());
    }
}

#[test]
#[ignore = "a table"]
fn maps() {
    let phase = PHASE * at(30.0).height_per_px();
    header(
        "Maps of 110 by 50 cells: volume (mm3) of a dome 4 mm wide, and the plate under it (mm)",
    );
    let mut flat = Vec::new();
    for (name, high, speckle, wave, jolt) in [
        ("no dome", 0.0, 0.1, 0.0, [0.0; 2]),
        ("0.5 mm high", 0.5, 0.1, 0.0, [0.0; 2]),
        ("1.5 mm high", 1.5, 0.1, 0.0, [0.0; 2]),
        ("1.5 mm high, speckle 0.3", 1.5, 0.3, 0.0, [0.0; 2]),
        ("a wave of 0.02 mm, 4 mm long", 1.5, 0.1, 0.02, [0.0; 2]),
        (
            "jolts of 0.02 mm along and 0.005 mm up",
            1.5,
            0.1,
            0.0,
            [0.02, 0.005],
        ),
    ] {
        let ([volume, under], form) = dome_cells(MAPS, high, speckle, wave, jolt);
        volume.print_with(name, phase * 16.6);
        under.print_with("  the plate under the dome", phase);
        flat.push((name, form, 2.0 * wave));
    }
    println!(
        "\nFlatness of the plate, mm: mean zone of all, 99.9 % and 99 % of the cells, rms, true"
    );
    for (name, f, truth) in flat {
        println!(
            "| {name} | {:.3} | {:.3} | {:.3} | {:.4} | {truth} |",
            f[0], f[1], f[2], f[3]
        );
    }
    header("A pad on a plate, mm");
    for rise in [0.1, 0.8] {
        pad_cell(MAPS, rise).print_with(&format!("{rise} mm"), phase);
    }
}

/// What an error of the light sheet does to one image: a step of 2 mm, its lower level and its
/// tilt.
/// What single pieces state for a point, on series whose correlation is known.
#[test]
#[ignore = "a table"]
fn one_sigma() {
    println!("\n| samples | factor | median, stated / true | < 0.7 % | > 1.5 % | > 2 % | none % |");
    for (n, a) in [
        (260, 0.0),
        (120, 0.5),
        (260, 0.5),
        (500, 0.5),
        (260, 0.8),
        (500, 0.8),
    ] {
        let factor: f64 = (1.0 + a) / (1.0 - a);
        let mut stated: Vec<f64> = (0..3000)
            .filter_map(|i| {
                let mut noise = Noise::new((first_seed() + i) * 1000);
                let mut e = 0.0;
                let points: Vec<_> = (0..n + 60)
                    .map(|k| {
                        e = a * e + noise.normal();
                        let x = 0.05 * f64::from(k - 60);
                        (k >= 60).then(|| Point2f::new(x as f32, (0.01 * e) as f32))
                    })
                    .collect();
                let all = -0.01..0.05 * n as f32;
                let piece = Profile::new(points).line(all, &PieceConfig::default());
                let sigma = piece.unwrap().fit.unwrap().point_sigma()?;
                Some(sigma / (0.01 * (factor / (1.0 - a * a)).sqrt()))
            })
            .collect();
        stated.sort_by(f64::total_cmp);
        let share = |f: &dyn Fn(f64) -> bool| {
            100.0 * stated.iter().filter(|v| f(**v)).count() as f64 / stated.len() as f64
        };
        println!(
            "| {n} | {factor:.0} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} |",
            stated[stated.len() / 2],
            share(&|v| v < 0.7),
            share(&|v| v > 1.5),
            share(&|v| v > 2.0),
            100.0 * (1.0 - stated.len() as f64 / 3000.0)
        );
    }
}

#[test]
#[ignore = "a table"]
fn wrong_sheet() {
    println!(
        "\nError of the sheet, and of a level, of a step of 2 mm (both mm) and of the slope (mm per mm)"
    );
    for angle in [15.0, 30.0, 45.0] {
        let head = Scanner {
            speckle: 0.0,
            noise: 0.0,
            ..at(angle)
        };
        let surface = |x: f64, _: f64| Some(if x > 0.0 { 1.0 } else { -1.0 });
        let img = head.render(&surface, 1);
        let extracted = LaserExtractor::new()
            .extract_line(img.as_view(), 0..head.w, &head.extraction(), None)
            .unwrap();
        let measure = |sheet: &LaserPlane| {
            let lifted = laser_line_to_profile(
                &head.camera(),
                sheet,
                &extracted,
                Some(&head.pose()),
                &LaserProfileConfig::default(),
            );
            let p = flat(&lifted.unwrap());
            let cfg = PieceConfig::default();
            let (a, b) = (
                line(&p, -14.0, -1.0, &cfg).unwrap().fit.unwrap(),
                line(&p, 1.0, 14.0, &cfg).unwrap().fit.unwrap(),
            );
            let h = step(&a, &b, OBLIQUE).unwrap().height.unwrap().value;
            let slope = f64::from(a.model.dir.y / a.model.dir.x);
            [f64::from(a.model.p.y), h, slope]
        };
        let (n, d) = (
            head.plane().normal().cast::<f64>(),
            f64::from(head.plane().offset()),
        );
        let right = measure(&head.plane());
        // The point of the sheet at the origin of the table.
        let pivot = nalgebra::Vector3::new(0.0, 0.0, 300.0);
        let turned = |axis: nalgebra::Vector3<f64>| {
            let n = nalgebra::Rotation3::from_axis_angle(
                &nalgebra::Unit::new_normalize(axis),
                0.1f64.to_radians(),
            ) * n;
            LaserPlane::new(n.cast(), -n.dot(&pivot) as f32).unwrap()
        };
        let feed = n;
        let along = nalgebra::Vector3::x();
        let up = along.cross(&feed);
        for (name, sheet) in [
            (
                "0.05 mm along its normal",
                LaserPlane::new(n.cast(), (d + 0.05) as f32).unwrap(),
            ),
            ("0.1 deg about the profile", turned(along)),
            ("0.1 deg about the vertical", turned(up)),
        ] {
            let e = measure(&sheet);
            println!(
                "| {angle} deg | {name} | {:+.4} | {:+.4} | {:+.5} |",
                e[0] - right[0],
                e[1] - right[1],
                e[2] - right[2]
            );
        }
    }
}
