use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use vision_metrology::prelude::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub image: String,
    pub size: [u32; 2],
    pub probes: Vec<Probe>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    pub name: String,
    path: Path,
    samples: usize,
    #[serde(default)]
    pub empty: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Path {
    Line([[f32; 2]; 2]),
    Circle([f32; 2], f32),
}

impl Probe {
    pub fn points(&self, size: [u32; 2]) -> Result<(Vec<Point2f>, bool)> {
        let n = self.samples;
        ensure!((2..=65536).contains(&n), "invalid probe length");
        let closed = matches!(self.path, Path::Circle(..));
        let mut points = Vec::with_capacity(n);
        for i in 0..n {
            let p = match self.path {
                Path::Line([[x, y], [u, v]]) => {
                    ensure!(x != u || y != v, "zero length line");
                    let t = i as f32 / (n - 1) as f32;
                    Point2f::new(x + (u - x) * t, y + (v - y) * t)
                }
                Path::Circle([x, y], r) => {
                    ensure!(r > 0. && n >= 3, "invalid circle");
                    let (s, c) = (360. * i as f32 / n as f32).to_radians().sin_cos();
                    Point2f::new(x + r * c, y + r * s)
                }
            };
            ensure!(
                (0.0..size[0] as f32).contains(&p.x) && (0.0..size[1] as f32).contains(&p.y),
                "probe {} outside image",
                self.name
            );
            points.push(p);
        }
        Ok((points, closed))
    }
}

// Sample each fitted primitive at <= 0.5 px intervals, including endpoints.
// Measuring distance to an infinite supporting line or circle hides gaps.
fn samples(p: &ContourPrimitive) -> Vec<Point2f> {
    let length = match p {
        ContourPrimitive::Line(l) => (l.end - l.start).norm(),
        ContourPrimitive::Arc(a) => a.circle.radius * a.sweep_angle.abs(),
        _ => panic!("unhandled primitive"),
    };
    assert!(length.is_finite() && length < 10_000.);
    let n = (2. * length).ceil().max(1.) as usize;
    (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            match p {
                ContourPrimitive::Line(l) => l.start + (l.end - l.start) * t,
                ContourPrimitive::Arc(a) => a.circle.point_at(a.start_angle + t * a.sweep_angle),
                _ => unreachable!(),
            }
        })
        .collect()
}

/// Index by row. Group identifiers are local to one graph and never enter the report.
pub struct Index(Vec<Vec<(Point2f, Option<usize>)>>);

impl Index {
    fn new(height: usize, points: impl Iterator<Item = (Point2f, Option<usize>)>) -> Self {
        let mut rows = vec![Vec::new(); height];
        for (p, id) in points {
            assert!(p.x.is_finite() && p.y.is_finite());
            rows[(p.y as usize).min(height - 1)].push((p, id));
        }
        Self(rows)
    }

    pub fn graph(height: usize, g: &ContourGraph) -> Self {
        Self::new(
            height,
            g.edges
                .iter()
                .enumerate()
                .flat_map(|(id, e)| e.points.iter().map(move |&p| (p, Some(id)))),
        )
    }

    pub fn score(&self, points: &[Point2f], closed: bool, empty: bool) -> Score {
        let mut chains = BTreeMap::new();
        let mut hits = Vec::with_capacity(points.len());
        for (i, &q) in points.iter().enumerate() {
            let y = q.y as usize;
            let mut found = false;
            for &(p, group) in self.0[y.saturating_sub(3)..(y + 4).min(self.0.len())]
                .iter()
                .flatten()
            {
                if (p.x - q.x).abs() <= 2.5 && (p - q).norm() <= 2.5 {
                    found = true;
                    let Some(id) = group else { break };
                    // Each graph edge earns at most one vote at each probe position.
                    let positions = chains.entry(id).or_insert_with(Vec::new);
                    if positions.last() != Some(&i) {
                        positions.push(i);
                    }
                }
            }
            hits.push(found);
        }
        Score {
            covered: hits.iter().filter(|&&b| b).count(),
            longest_error: longest_run(&hits, empty, closed),
            best_chain: chains
                .into_values()
                .max_by_key(Vec::len)
                .unwrap_or_default(),
            hits,
        }
    }
}

fn longest_run(hits: &[bool], error: bool, closed: bool) -> usize {
    let mut best = 0;
    let mut run = 0;
    for &hit in hits.iter().chain(if closed { hits } else { &[] }) {
        run = if hit == error { run + 1 } else { 0 };
        best = best.max(run);
    }
    best.min(hits.len())
}

#[derive(serde::Serialize)]
pub struct Score {
    pub covered: usize,
    pub longest_error: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub best_chain: Vec<usize>,
    pub hits: Vec<bool>,
}

/// The points of a chain, its joins sampled at <= 0.5 px as well: a gap that it bridges counts.
fn chain_samples(chain: &ContourChain) -> Vec<Point2f> {
    let p = &chain.points;
    let segments = if chain.closed { p.len() } else { p.len() - 1 };
    (0..segments)
        .flat_map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            let n = (2. * (b - a).norm()).ceil().max(1.) as usize;
            (0..=n).map(move |k| a + (b - a) * (k as f32 / n as f32))
        })
        .collect()
}

/// Edgels, graph edges, chains of edges, fitted lines and arcs.
pub struct Stages([Index; 4]);
impl Stages {
    pub fn new(
        height: usize,
        edgels: &[Edgel],
        graph: &ContourGraph,
        chains: &[ContourChain],
        segments: &[ContourPrimitive],
    ) -> Self {
        Self([
            Index::new(height, edgels.iter().map(|e| (e.p, None))),
            Index::graph(height, graph),
            Index::new(
                height,
                chains
                    .iter()
                    .enumerate()
                    .flat_map(|(id, c)| chain_samples(c).into_iter().map(move |p| (p, Some(id)))),
            ),
            Index::new(height, segments.iter().flat_map(samples).map(|p| (p, None))),
        ])
    }
    pub fn score(&self, points: &[Point2f], closed: bool, empty: bool) -> [Score; 4] {
        self.0
            .each_ref()
            .map(|stage| stage.score(points, closed, empty))
    }
}

#[test]
fn a_blind_arc_can_cross_the_first_sample() {
    let samples = [false, true, true, false, false];
    assert_eq!(longest_run(&samples, false, true), 3);
    assert_eq!(longest_run(&samples, false, false), 2);
    assert_eq!(longest_run(&[false; 5], false, true), 5);
    assert_eq!(longest_run(&samples, true, true), 2);
}

#[test]
fn repeated_points_do_not_hide_fragmentation() {
    let p = Point2f::new(0., 0.);
    let q = Point2f::new(9., 1.);
    let index = Index::new(2, [(p, Some(0)), (p, Some(0)), (q, Some(1))].into_iter());
    let score = index.score(&[p, q], false, false);
    assert_eq!(score.covered, 2);
    assert_eq!(score.best_chain.len(), 1);
    assert_eq!(score.longest_error, 0);
}
