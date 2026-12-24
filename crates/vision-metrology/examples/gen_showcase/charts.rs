//! Line and dot charts for the guides, as SVG files that hold their own text.
//!
//! [`phase_bias`] measures what it draws. The other two read the numbers from the table in
//! `docs/evidence/` that they stand beside, so a chart cannot disagree with its table.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use vision_metrology::measure::{Derivative, ProfileConfig};
use vision_metrology::prelude::*;

/// Series colours in order: told apart by readers with any colour vision.
const SERIES: [&str; 3] = ["#257de0", "#f47230", "#00b894"];
const INK: &str = "#191919";
const MUTED: &str = "#666666";
const GRID: &str = "#e6e6e6";
/// Size of a chart, and the edges of its plot.
const W: f32 = 760.0;
const LEFT: f32 = 64.0;
const RIGHT: f32 = 730.0;

/// An axis: its limits, the ticks with their labels, and whether distances are ratios.
struct Axis<'a> {
    range: (f32, f32),
    ticks: Vec<(f32, String)>,
    title: &'a str,
    log: bool,
}

impl Axis<'_> {
    /// `value` between the two ends of the plot.
    fn at(&self, value: f32, from: f32, to: f32) -> f32 {
        let f = |v: f32| if self.log { v.ln() } else { v };
        let (lo, hi) = (f(self.range.0), f(self.range.1));
        from + (f(value) - lo) / (hi - lo) * (to - from)
    }
}

struct Svg {
    body: String,
    height: f32,
}

impl Svg {
    /// An empty chart that says in `title` what is seen and in `subtitle` what is plotted.
    fn new(height: f32, title: &str, subtitle: &str) -> Self {
        let mut s = Self {
            body: String::new(),
            height,
        };
        s.text(
            (20.0, 30.0),
            "start",
            17,
            INK,
            &format!("<tspan font-weight=\"600\">{title}</tspan>"),
        );
        s.text((20.0, 51.0), "start", 13, MUTED, subtitle);
        s
    }

    fn text(&mut self, (x, y): (f32, f32), anchor: &str, size: u32, ink: &str, text: &str) {
        let _ = writeln!(
            self.body,
            r#"<text x="{x:.1}" y="{y:.1}" text-anchor="{anchor}" font-size="{size}" fill="{ink}">{text}</text>"#
        );
    }

    fn line(&mut self, a: (f32, f32), b: (f32, f32), style: &str) {
        let _ = writeln!(
            self.body,
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" {style}/>"#,
            a.0, a.1, b.0, b.1
        );
    }

    fn dot(&mut self, (x, y): (f32, f32), color: &str) {
        let _ = writeln!(
            self.body,
            r##"<circle cx="{x:.1}" cy="{y:.1}" r="5" fill="{color}" stroke="#ffffff" stroke-width="2"/>"##
        );
    }

    fn polyline(&mut self, points: &[(f32, f32)], color: &str) {
        let list: Vec<String> = points
            .iter()
            .map(|p| format!("{:.1},{:.1}", p.0, p.1))
            .collect();
        let _ = writeln!(
            self.body,
            r#"<polyline points="{}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>"#,
            list.join(" ")
        );
    }

    /// One row of colour keys with their names.
    fn legend(&mut self, y: f32, names: &[&str]) {
        let mut x = 20.0;
        for (name, color) in names.iter().zip(SERIES) {
            self.dot((x + 6.0, y - 4.5), color);
            self.text((x + 17.0, y), "start", 13, INK, name);
            x += 40.0 + 7.0 * name.chars().count() as f32;
        }
    }

    /// Grid lines, tick labels and titles of a plot between `top` and `bottom`.
    fn axes(&mut self, x: &Axis, y: &Axis, (top, bottom): (f32, f32)) {
        for (v, label) in &y.ticks {
            let at = y.at(*v, bottom, top);
            self.line((LEFT, at), (RIGHT, at), &format!(r#"stroke="{GRID}""#));
            self.text((LEFT - 8.0, at + 4.0), "end", 12, MUTED, label);
        }
        for (v, label) in &x.ticks {
            self.text(
                (x.at(*v, LEFT, RIGHT), bottom + 19.0),
                "middle",
                12,
                MUTED,
                label,
            );
        }
        self.text(
            (0.5 * (LEFT + RIGHT), bottom + 40.0),
            "middle",
            13,
            MUTED,
            x.title,
        );
        self.text((20.0, top - 14.0), "start", 13, MUTED, y.title);
    }

    fn save(&self, name: &str, description: &str) -> Result<()> {
        let path = Path::new("docs/assets").join(name);
        let h = self.height;
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {W} {h}\" width=\"{W}\" height=\"{h}\" role=\"img\" \
             font-family=\"system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif\">\n<title>{description}</title>\n\
             <rect width=\"{W}\" height=\"{h}\" rx=\"8\" fill=\"#ffffff\"/>\n{}</svg>\n",
            self.body
        );
        std::fs::write(&path, svg).with_context(|| format!("saving {}", path.display()))?;
        println!("  wrote {}", path.display());
        Ok(())
    }
}

/// The cells of the table in `docs/evidence/<page>` whose header row starts with `header`.
fn table(page: &str, header: &str) -> Result<Vec<Vec<String>>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/evidence")
        .join(page);
    let text = std::fs::read_to_string(&path).with_context(|| format!("{}", path.display()))?;
    let mut lines = text.lines().skip_while(|l| !l.starts_with(header));
    ensure!(lines.next().is_some(), "{page} has no table {header:?}");
    Ok(lines
        .skip(1)
        .take_while(|l| l.starts_with('|'))
        .map(|l| {
            let cells = l.trim_matches('|').split('|');
            cells.map(|c| c.trim().replace("**", "")).collect()
        })
        .collect())
}

/// The image of a sharp edge through `(32 + phase, 32)` with its normal at `degrees`. Each pixel
/// holds the mean of the step over its square.
fn sharp_edge(phase: f32, degrees: f32) -> Image<u8> {
    const SUB: usize = 32;
    let (sin, cos) = degrees.to_radians().sin_cos();
    Image::from_fn(64, 64, |x, y| {
        let (dx, dy) = (x as f32 - 32.0 - phase, y as f32 - 32.0);
        let offset = |k: usize| (k as f32 + 0.5) / SUB as f32 - 0.5;
        let covered = if (cos * dx + sin * dy).abs() > 1.0 {
            f32::from(cos * dx + sin * dy > 0.0)
        } else {
            let inside = (0..SUB * SUB)
                .filter(|s| cos * (dx + offset(s % SUB)) + sin * (dy + offset(s / SUB)) > 0.0)
                .count();
            inside as f32 / (SUB * SUB) as f32
        };
        (40.0 + 160.0 * covered).round() as u8
    })
}

/// The error of three calipers while a sharp edge moves over one pixel.
pub fn phase_bias() -> Result<()> {
    const STEPS: usize = 100;
    #[allow(non_snake_case)]
    let DEGREES: f32 = std::env::var("DEG").map_or(15.0, |d| d.parse().unwrap());
    let calipers = [
        ("Default, σ 1 px", 1.0, Derivative::DerivativeOfGaussian),
        ("Continuous, σ 1.5 px", 1.5, Derivative::Continuous),
        ("Continuous, σ 2.5 px", 2.5, Derivative::Continuous),
    ];
    let mut svg = Svg::new(
        400.0,
        "The error of a caliper repeats with every pixel",
        "Error along the edge's normal, for a vertical edge without blur or noise",
    );
    let x = Axis {
        range: (0.0, 1.0),
        ticks: [0.0, 0.25, 0.5, 0.75, 1.0]
            .map(|v| (v, format!("{v}")))
            .to_vec(),
        title: "Place of the edge between two pixel centres (px)",
        log: false,
    };
    let y = Axis {
        range: (-0.08, 0.08),
        ticks: [-0.08, -0.04, 0.0, 0.04, 0.08]
            .map(|v| (v, format!("{v}")))
            .to_vec(),
        title: "Error (px)",
        log: false,
    };
    let plot = (120.0, 340.0);
    svg.legend(80.0, &calipers.map(|c| c.0));
    svg.axes(&x, &y, plot);
    let mut worst = Vec::new();
    for ((_, sigma, derivative), color) in calipers.into_iter().zip(SERIES) {
        let cfg = MeasureConfig {
            select: EdgeSelect::Strongest,
            profile: ProfileConfig {
                sigma,
                derivative,
                ..Default::default()
            },
            ..Default::default()
        };
        let rect = MeasureRect {
            center: Point2f::new(32.0, 32.0),
            angle: DEGREES.to_radians(),
            half_len: 15.0,
            half_width: 2.5,
        };
        let mut caliper = Caliper::rect(rect, cfg)?;
        let mut errors = Vec::new();
        for i in 0..=STEPS {
            let phase = i as f32 / STEPS as f32;
            let hits = caliper
                .measure(sharp_edge(phase, DEGREES).as_view())
                .map_err(|why| anyhow::anyhow!("no edge at {phase}: {why:?}"))?;
            let normal = Vec2f::new(DEGREES.to_radians().cos(), DEGREES.to_radians().sin());
            errors.push((phase, (hits[0].p - Point2f::new(32.0 + phase, 32.0)).dot(&normal)));
        }
        worst.push(errors.iter().map(|e| e.1.abs()).fold(0.0, f32::max));
        let line: Vec<_> = errors
            .iter()
            .map(|&(p, e)| (x.at(p, LEFT, RIGHT), y.at(e, plot.1, plot.0)))
            .collect();
        svg.polyline(&line, color);
    }
    println!("  worst error over the phase: {worst:?}");
    if std::env::var("DEG").is_ok() { return Ok(()); }
    ensure!(worst[0] < 0.075 && worst[1] < 0.035 && worst[2] < 0.015 && worst[0] > 3.0 * worst[2]);
    svg.save(
        "chart-phase-bias.svg",
        "Caliper error over the place of the edge within a pixel",
    )
}

/// How the stated standard deviation compares with the error that was observed on real parts.
pub fn stated_sigma() -> Result<()> {
    let rows = table("repeatability.md", "| Dimension | Error between lights")?;
    let mut dims = Vec::new();
    for row in &rows {
        let (a, b) = row[4].split_once('[').context("two groups")?;
        let ratio = |s: &str| s.trim().trim_end_matches(']').parse::<f32>();
        dims.push((row[0].as_str(), ratio(a)?, ratio(b)?));
    }
    dims.sort_by(|a, b| b.1.total_cmp(&a.1));
    ensure!(dims.len() == 12);
    let small = dims.iter().filter(|d| d.1 < 0.8).count();
    ensure!(small == 6, "{small} of 12 are too small");

    let (top, step) = (128.0, 25.0);
    let bottom = top + step * dims.len() as f32;
    let mut svg = Svg::new(
        bottom + 58.0,
        "On real parts the stated error is too small for half of the dimensions",
        "Stated standard deviation over the error seen between three lights",
    );
    svg.legend(80.0, &["35 good parts", "42 defective parts"]);
    let x = Axis {
        range: (0.25, 2.0),
        ticks: [0.25, 0.5, 1.0, 2.0].map(|v| (v, format!("{v}×"))).to_vec(),
        title: "Stated / observed",
        log: true,
    };
    let left = 210.0;
    for (v, label) in &x.ticks {
        let at = x.at(*v, left, RIGHT);
        svg.line(
            (at, top - 8.0),
            (at, bottom),
            &format!(r#"stroke="{GRID}""#),
        );
        svg.text((at, bottom + 19.0), "middle", 12, MUTED, label);
    }
    svg.text(
        (0.5 * (left + RIGHT), bottom + 42.0),
        "middle",
        13,
        MUTED,
        x.title,
    );
    let one = x.at(1.0, left, RIGHT);
    svg.line(
        (one, top - 8.0),
        (one, bottom),
        &format!(r#"stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="6 4""#),
    );
    svg.text((one + 6.0, top - 14.0), "start", 12, MUTED, "safe side →");
    svg.text(
        (one - 6.0, top - 14.0),
        "end",
        12,
        MUTED,
        "← claims too much",
    );
    for (i, (name, good, bad)) in dims.iter().enumerate() {
        let y = top + step * (i as f32 + 0.5);
        svg.text((left - 14.0, y + 4.0), "end", 13, INK, name);
        let at = [*good, *bad].map(|v| (x.at(v, left, RIGHT), y));
        svg.line(
            at[0],
            at[1],
            &format!(r##"stroke="#c4c4c4" stroke-width="2""##),
        );
        svg.dot(at[1], SERIES[1]);
        svg.dot(at[0], SERIES[0]);
    }
    svg.save(
        "chart-stated-sigma.svg",
        "Stated standard deviation over observed error, for twelve dimensions",
    )
}

/// The share of defects found over their size, for three pairs of limits.
pub fn defects_found() -> Result<()> {
    let rows = table("surface.md", "| Absolute / relative | 5 px")?;
    let mut svg = Svg::new(
        400.0,
        "Limits that are too high hide a defect of any size",
        "Drawn part, 20 good images, defects of three times the noise. No limit here marked any of 100 good images",
    );
    let sizes = [5.0, 10.0, 20.0, 40.0];
    let x = Axis {
        range: (4.6, 43.0),
        ticks: sizes.map(|v| (v, format!("{v}"))).to_vec(),
        title: "Diameter of the defect (px)",
        log: true,
    };
    let y = Axis {
        range: (0.0, 1.0),
        ticks: [0.0, 0.25, 0.5, 0.75, 1.0]
            .map(|v| (v, format!("{}%", v * 100.0)))
            .to_vec(),
        title: "Images in which it was found",
        log: false,
    };
    let plot = (120.0, 340.0);
    svg.legend(80.0, &["Limits 6 / 3", "Limits 8 / 4", "Limits 10 / 5"]);
    svg.axes(&x, &y, plot);
    for (name, color) in ["6 / 3", "8 / 4", "10 / 5"].into_iter().zip(SERIES) {
        let row = rows.iter().find(|r| r[0] == name).context("a row")?;
        ensure!(row[5] == "0/100", "{name} marks good images");
        let mut line = Vec::new();
        for (size, cell) in sizes.iter().zip(&row[1..5]) {
            let (found, of) = cell.split_once('/').context("a share")?;
            let share = found.parse::<f32>()? / of.parse::<f32>()?;
            line.push((x.at(*size, LEFT, RIGHT), y.at(share, plot.1, plot.0)));
        }
        svg.polyline(&line, color);
        for p in line {
            svg.dot(p, color);
        }
    }
    svg.save(
        "chart-defects-found.svg",
        "Share of defects found over their diameter, for three limits",
    )
}
