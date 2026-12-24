//! The tables of `docs/evidence/profiles.md`, as ignored tests.

use super::scanner::{Ghost, Streak};
use super::*;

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
    for length in [1.0f32, 2.0, 3.0, 5.0, 12.0] {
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
                    };
                    point_line_distance(origin, l)
                };
                let (a, b) = (at(&a), at(&b));
                let sigma = a.sigma.zip(b.sigma).map(|(a, b)| a.hypot(b));
                Some((
                    Measured {
                        value: b.value - a.value,
                        sigma,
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
    let joint = |gap, flush, radius| Joint { gap, flush, radius };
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
    header("Beads: section (mm2) and crown (mm)");
    for (w, c) in [(4.0, 0.3), (6.0, 1.0), (8.0, 2.5)] {
        let [area, crown] = bead_cells(TRIALS, w, c);
        area.print_with(&format!("{w} mm wide, {c} mm high: section"), phase * w);
        crown.print_with("  crown", phase);
    }
}

#[test]
#[ignore = "a table"]
fn maps() {
    let phase = PHASE * at(30.0).height_per_px();
    header("Maps of 110 by 50 cells: volume (mm3) of a dome of 9.425, and the plate under it (mm)");
    let mut flat = Vec::new();
    for (name, speckle, wave, jolt) in [
        ("speckle 0.1", 0.1, 0.0, [0.0; 2]),
        ("speckle 0.3", 0.3, 0.0, [0.0; 2]),
        ("a wave of 0.02 mm, 4 mm long", 0.1, 0.02, [0.0; 2]),
        (
            "jolts of 0.02 mm along and 0.005 mm up",
            0.1,
            0.0,
            [0.02, 0.005],
        ),
    ] {
        let ([volume, under], form) = dome_cells(40, speckle, wave, jolt);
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
        pad_cell(40, rise).print_with(&format!("{rise} mm"), phase);
    }
}

/// What an error of the light sheet does to one image: a step of 2 mm, its lower level and its
/// tilt.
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
                "0.05 mm along the feed",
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
