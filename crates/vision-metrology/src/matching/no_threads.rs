//! Stands in for `threads` without the feature `rayon`: no matcher has threads.

use vm_primitives::Error;

use super::score::RotPoint;
use super::search::Candidate;
use super::sweep::{Found, Sweep};

#[derive(Debug)]
pub(super) enum Threads {}

pub(super) struct Entry;

impl Entry {
    pub(super) fn run<T>(&self, search: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
        search()
    }
}

impl Threads {
    pub(super) fn entry(&self) -> Entry {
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
