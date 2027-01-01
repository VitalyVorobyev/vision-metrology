//! Traces of a circuit board as fitted lines and arcs, against outlines and widths that were read
//! by eye: `tools/inspection/traces.json`.

use anyhow::{Context, Result};
use serde::Deserialize;
use vision_metrology::prelude::*;

/// A fitted piece and an outline agree when they are this close, px, which is more than the worst
/// error of the outlines and less than half a trace,
const REACH: f32 = 2.0;
/// and when they run in the same direction to 25°.
const ALONG: f32 = 0.906;

#[derive(Deserialize)]
pub struct Labels {
    /// Left, top, width and height of the part of the photo that was read.
    region: [f32; 4],
    outlines: Vec<Outline>,
    pub widths: Vec<Width>,
}

#[derive(Deserialize)]
struct Outline {
    line: Option<Vec<[f32; 2]>>,
    circle: Option<([f32; 2], f32)>,
    /// Degrees, for a circle.
    #[serde(default)]
    from: f32,
    #[serde(default)]
    sweep: f32,
}

/// Where one row of pixels crosses a trace that leaves the column by `angle` degrees.
#[derive(Deserialize)]
pub struct Width {
    pub row: f32,
    pub left: f32,
    pub right: f32,
    pub angle: f32,
}

impl Width {
    /// Across the trace, px.
    pub fn value(&self) -> f32 {
        self.across(self.left, self.right)
    }

    fn across(&self, left: f32, right: f32) -> f32 {
        (right - left) * self.angle.to_radians().cos()
    }
}

/// Points at most `step` px apart, each with the direction there.
fn walk(points: &[Point2f], step: f32) -> Vec<(Point2f, Vec2f)> {
    let mut out = Vec::new();
    for pair in points.windows(2) {
        let d = pair[1] - pair[0];
        if d.norm() > 0.0 {
            let n = (d.norm() / step).ceil();
            out.extend(
                (0..n as usize).map(|i| (pair[0] + d * ((i as f32 + 0.5) / n), d.normalize())),
            );
        }
    }
    out
}

fn arc(center: Point2f, radius: f32, from: f32, sweep: f32) -> Vec<Point2f> {
    let n = (radius * sweep.abs()).ceil().max(2.0) as usize;
    let at = |i| from + sweep * i as f32 / n as f32;
    let on = |a: f32| center + Vec2f::new(a.cos(), a.sin()) * radius;
    (0..=n).map(|i| on(at(i))).collect()
}

/// The polyline with an arc in place of each inner corner, tangent to both sides. The arc takes
/// at most half of the shorter side.
fn rounded(line: &[Point2f], radius: f32) -> Vec<Point2f> {
    let Some((&first, &last)) = line.first().zip(line.last()) else {
        return Vec::new();
    };
    let mut out = vec![first];
    for c in line.windows(3) {
        let (back, on) = (c[0] - c[1], c[2] - c[1]);
        let half = 0.5 * back.angle(&on);
        let cut = (radius / half.tan()).min(0.5 * back.norm().min(on.norm()));
        let (u, v) = (back.normalize(), on.normalize());
        let centre = c[1] + (u + v).normalize() * (cut / half.cos());
        let (a, b) = (c[1] + u * cut - centre, c[1] + v * cut - centre);
        let sweep = (a.x * b.y - a.y * b.x).atan2(a.dot(&b));
        out.extend(arc(centre, a.norm(), a.y.atan2(a.x), sweep));
    }
    out.push(last);
    out
}

impl Outline {
    fn points(&self, corner: f32) -> Result<Vec<Point2f>> {
        if let Some(line) = &self.line {
            let line: Vec<_> = line.iter().map(|p| Point2f::new(p[0], p[1])).collect();
            return Ok(if corner > 0.0 {
                rounded(&line, corner)
            } else {
                line
            });
        }
        let ([x, y], r) = self.circle.context("an outline is a line or a circle")?;
        let (from, sweep) = (self.from.to_radians(), self.sweep.to_radians());
        Ok(arc(Point2f::new(x, y), r, from, sweep))
    }
}

/// The points of a fitted line or arc.
pub fn points(piece: &ContourPrimitive) -> Vec<Point2f> {
    match piece {
        ContourPrimitive::Line(l) => vec![l.start, l.end],
        ContourPrimitive::Arc(a) => arc(
            a.circle.center,
            a.circle.radius,
            a.start_angle,
            a.sweep_angle,
        ),
        _ => Vec::new(),
    }
}

pub struct Report {
    /// Share of the outlines that a fitted piece follows.
    pub covered: f32,
    /// The fitted pieces of the region that follow an outline over most of their length.
    pub right: Vec<usize>,
    /// The others.
    pub wrong: Vec<usize>,
    /// Points on the outlines, 1 px apart, that no piece follows.
    pub missed: Vec<Point2f>,
    /// Fitted minus read width at each station, px, where both edges were found.
    pub widths: Vec<Option<f32>>,
}

impl std::fmt::Debug for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let (mean, rms) = self.width_error();
        let found = self.widths.iter().flatten().count();
        write!(
            f,
            "covered {:.3}, {} pieces and {} false, ",
            self.covered,
            self.right.len(),
            self.wrong.len()
        )?;
        write!(
            f,
            "{found} of {} widths, {mean:+.2} px off, rms {rms:.2}",
            self.widths.len()
        )
    }
}

impl Report {
    pub fn width_error(&self) -> (f32, f32) {
        let found: Vec<f32> = self.widths.iter().flatten().copied().collect();
        let n = found.len().max(1) as f32;
        let mean = found.iter().sum::<f32>() / n;
        (mean, (found.iter().map(|e| e * e).sum::<f32>() / n).sqrt())
    }
}

impl Labels {
    pub fn load() -> Result<Self> {
        let text = include_str!("../../../../tools/inspection/traces.json");
        Ok(serde_json::from_str(text)?)
    }

    pub fn region(&self) -> Rect2f {
        let [x, y, width, height] = self.region;
        Rect2f {
            x,
            y,
            width,
            height,
        }
    }

    /// The median of the read widths, px.
    pub fn trace_width(&self) -> f32 {
        let mut all: Vec<f32> = self.widths.iter().map(Width::value).collect();
        all.sort_by(f32::total_cmp);
        all[all.len() / 2]
    }

    fn inside(&self, p: Point2f) -> bool {
        let r = self.region();
        (r.x..r.x + r.width).contains(&p.x) && (r.y..r.y + r.height).contains(&p.y)
    }

    /// `corner` is the radius of the corners of the outlines, 0 for sharp ones as they were read. A
    /// real corner is round: the reading, not the piece, is wrong there.
    pub fn score(&self, pieces: &[Vec<Point2f>], corner: f32) -> Result<Report> {
        let mut truth = Vec::new();
        for outline in &self.outlines {
            truth.extend(walk(&outline.points(corner)?, 1.0));
        }
        let near = |list: &[(Point2f, Vec2f)], (p, d): (Point2f, Vec2f)| {
            list.iter()
                .any(|(q, e)| (q - p).norm() <= REACH && d.dot(e).abs() >= ALONG)
        };
        let (mut right, mut wrong, mut fitted) = (Vec::new(), Vec::new(), Vec::new());
        for (i, piece) in pieces.iter().enumerate() {
            let samples = walk(piece, 0.5);
            let inside: Vec<_> = samples.iter().filter(|s| self.inside(s.0)).collect();
            // At the border of the region, less than 2 px cannot be judged.
            if inside.len() < 4 {
                continue;
            }
            let hits = inside.iter().filter(|s| near(&truth, ***s)).count();
            let list = if 2 * hits >= inside.len() {
                &mut right
            } else {
                &mut wrong
            };
            list.push(i);
            fitted.extend(samples);
        }
        let missed = truth.iter().filter(|&&s| !near(&fitted, s));
        let missed: Vec<Point2f> = missed.map(|s| s.0).collect();
        // Where a fitted piece crosses the row, next to where the edge was read.
        let crossing = |row: f32, x: f32| {
            pieces
                .iter()
                .flat_map(|p| p.windows(2))
                .filter_map(|p| {
                    let t = (row - p[0].y) / (p[1].y - p[0].y);
                    ((0.0..=1.0).contains(&t)).then(|| p[0].x + t * (p[1].x - p[0].x))
                })
                .filter(|at| (at - x).abs() <= REACH)
                .min_by(|a, b| (a - x).abs().total_cmp(&(b - x).abs()))
        };
        let widths = self.widths.iter();
        let widths = widths.map(|w| {
            let (left, right) = (crossing(w.row, w.left)?, crossing(w.row, w.right)?);
            Some(w.across(left, right) - w.value())
        });
        Ok(Report {
            covered: 1.0 - missed.len() as f32 / truth.len() as f32,
            missed,
            right,
            wrong,
            widths: widths.collect(),
        })
    }
}
