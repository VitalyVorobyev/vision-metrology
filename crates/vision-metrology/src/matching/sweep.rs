//! The exhaustive sweep of the coarsest level at one scale.

use vm_primitives::DirectionField;

use super::config::Polarity;
use super::model::ModelPoint;
use super::score::{Bound, RotPoint, rotate_into, score_span};
use super::search::{Candidate, Grid, Span, collect_local_maxima};

/// Score maps for a rolling three-angle window.
#[derive(Debug, Default)]
pub(super) struct MapBuffers {
    prev: Vec<f32>,
    cur: Vec<f32>,
    next: Vec<f32>,
    first: Vec<f32>,
}

impl MapBuffers {
    fn resize(&mut self, n: usize) {
        for b in [
            &mut self.prev,
            &mut self.cur,
            &mut self.next,
            &mut self.first,
        ] {
            b.resize(n, f32::NEG_INFINITY);
        }
    }
}

/// The best positions over `(x, y, angle)`, and those of one angle that a neighbouring one beats.
pub(super) type Found<'a> = (&'a mut Vec<Candidate>, &'a mut Vec<Candidate>);

/// What the poses of one scale are scored against.
#[derive(Clone, Copy)]
pub(super) struct Sweep<'a> {
    pub field: &'a DirectionField,
    pub points: &'a [ModelPoint],
    pub span: Span,
    pub angles: Grid,
    pub scale: f32,
    pub polarity: Polarity,
    pub bound: Bound,
    pub threshold: f32,
}

impl Sweep<'_> {
    /// The number of positions in a score map.
    pub(super) fn map_len(&self) -> usize {
        self.span.width() * self.span.height()
    }

    /// Whether the last angle is a neighbour of the first.
    pub(super) fn is_ring(&self) -> bool {
        self.angles.cyclic && self.angles.len() > 2
    }

    /// Sweep all angles on this thread.
    pub(super) fn run(
        &self,
        rot: &mut Vec<RotPoint>,
        maps: &mut MapBuffers,
        (peaks, shoulders): Found<'_>,
    ) {
        maps.resize(self.map_len());
        let n = self.angles.len();
        // The angle dimension of the local-maximum test needs the map before and
        // after the one being tested. For a full circle the ring is closed by
        // evaluating the last angle up front and keeping a copy of the first.
        if self.is_ring() {
            self.fill_map(n - 1, rot, &mut maps.prev);
        } else {
            maps.prev.fill(f32::NEG_INFINITY);
        }
        self.fill_map(0, rot, &mut maps.cur);
        if self.is_ring() {
            maps.first.copy_from_slice(&maps.cur);
        }

        for ai in 0..n {
            if ai + 1 < n {
                self.fill_map(ai + 1, rot, &mut maps.next);
            } else if self.is_ring() {
                maps.next.copy_from_slice(&maps.first);
            } else {
                maps.next.fill(f32::NEG_INFINITY);
            }
            let window = [&maps.prev[..], &maps.cur, &maps.next];
            self.collect(ai, window, (&mut *peaks, &mut *shoulders));

            core::mem::swap(&mut maps.prev, &mut maps.cur);
            core::mem::swap(&mut maps.cur, &mut maps.next);
        }
    }

    /// Score every position at angle `ai`.
    fn fill_map(&self, ai: usize, rot: &mut Vec<RotPoint>, map: &mut [f32]) {
        self.rotate(ai, rot);
        for (iy, row) in map.chunks_exact_mut(self.span.width()).enumerate() {
            self.fill_row(rot, iy, row);
        }
    }

    pub(super) fn rotate(&self, ai: usize, rot: &mut Vec<RotPoint>) {
        rotate_into(self.points, self.angles.angle_at(ai), self.scale, rot);
    }

    pub(super) fn fill_row(&self, rot: &[RotPoint], iy: usize, row: &mut [f32]) {
        let (x0, y) = (self.span.x0, self.span.y0 + iy as i32);
        score_span(self.field, rot, y, x0, self.polarity, self.bound, row);
    }

    /// Add the local maxima of angle `ai`, given its map between those of its neighbours.
    pub(super) fn collect(&self, ai: usize, window: [&[f32]; 3], (peaks, shoulders): Found<'_>) {
        let [prev, cur, next] = window;
        let angle = self.angles.angle_at(ai);
        let (span, scale, threshold) = (self.span, self.scale, self.threshold);
        collect_local_maxima(
            prev, cur, next, span, angle, scale, threshold, peaks, shoulders,
        );
    }
}
