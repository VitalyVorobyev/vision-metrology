//! Stands in for `threads` without the feature `rayon`: no matcher has threads.

use super::score::RotPoint;
use super::search::Candidate;
use super::sweep::{Found, Sweep};

#[derive(Debug)]
pub(super) enum Threads {}

pub(super) struct Pool;

impl Pool {
    pub(super) fn install<T>(&self, search: impl FnOnce() -> T) -> T {
        search()
    }
}

impl Threads {
    pub(super) fn pool(&self) -> Pool {
        match *self {}
    }

    pub(super) fn sweep(&mut self, _: &Sweep<'_>, _: Found<'_>) {
        match *self {}
    }

    pub(super) fn descend(
        &mut self,
        _: &[Candidate],
        _: impl Fn(Candidate, &mut Vec<RotPoint>) -> Option<Candidate>,
        _: &mut Vec<Candidate>,
    ) {
        match *self {}
    }
}
