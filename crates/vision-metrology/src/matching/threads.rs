//! The search on several threads.
//!
//! Every task writes to its own slot, and the slots are read in the order of the sequential
//! search. The result is therefore the same to the last bit, for any number of threads.

use std::num::NonZeroUsize;
use std::panic::{RefUnwindSafe, UnwindSafe, resume_unwind};
use std::sync::Arc;
use std::thread;

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use vm_primitives::Error;

use super::score::RotPoint;
use super::search::Candidate;
use super::sweep::{Found, Sweep};

const MAX_THREADS: usize = 256;
/// Tasks per thread. The greedy bound ends some long before others.
const TASKS: usize = 4;
/// Score maps held at once have at most this many positions together, or are three.
const MAX_CELLS: usize = 1 << 22;
/// A row of a score map is shared out with others until they have this many positions.
const MIN_CELLS: usize = 1 << 12;

/// The threads of one matcher and what each task needs to itself.
#[derive(Debug)]
pub(super) struct Threads {
    pool: Arc<ThreadPool>,
    /// The process that started the threads.
    process: u32,
    lanes: Vec<Lane>,
    maps: Vec<Vec<f32>>,
}

// A panic on a thread of the pool reaches the caller, and the pool goes on working. The buffers
// are filled anew by every search.
impl UnwindSafe for Threads {}
impl RefUnwindSafe for Threads {}

impl Drop for Threads {
    fn drop(&mut self) {
        // A fork copies the pool without its threads, in whatever state they were. To end them
        // could then wait for ever, so the copy is left as it is.
        if self.process != std::process::id() {
            std::mem::forget(Arc::clone(&self.pool));
        }
    }
}

/// The way into the pool.
pub(super) struct Entry(Arc<ThreadPool>);

impl Entry {
    /// Run `search` on the pool while this thread waits and does nothing else.
    pub(super) fn run<T: Send>(
        &self,
        search: impl FnOnce() -> Result<T, Error> + Send,
    ) -> Result<T, Error> {
        if rayon::current_thread_index().is_none() {
            return self.0.install(search);
        }
        // On a thread of another pool, `install` would start other tasks of that pool while it
        // waits. They may want the matcher, or a lock, that the caller holds. A plain thread
        // has no such tasks.
        thread::scope(|scope| {
            thread::Builder::new()
                .spawn_scoped(scope, || self.0.install(search))
                .map_err(|_| Error::InvalidConfig("the system could not start a thread"))?
                .join()
                .unwrap_or_else(|panic| resume_unwind(panic))
        })
    }
}

#[derive(Debug, Default)]
struct Lane {
    rot: Vec<RotPoint>,
    peaks: Vec<Candidate>,
    shoulders: Vec<Candidate>,
}

impl Threads {
    /// `None` for one thread, which is the caller's.
    pub(super) fn start(threads: NonZeroUsize) -> Result<Option<Self>, Error> {
        if threads.get() == 1 {
            return Ok(None);
        }
        if threads.get() > MAX_THREADS {
            return Err(Error::InvalidConfig("a matcher takes at most 256 threads"));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .thread_name(|i| format!("shape-matcher-{i}"))
            .build()
            .map_err(|_| Error::InvalidConfig("the system could not start the threads"))?;
        Ok(Some(Self {
            pool: Arc::new(pool),
            process: std::process::id(),
            lanes: Vec::new(),
            maps: Vec::new(),
        }))
    }

    pub(super) fn entry(&self) -> Entry {
        Entry(Arc::clone(&self.pool))
    }

    fn tasks(&self) -> usize {
        TASKS * self.pool.current_num_threads()
    }

    /// [`Sweep::run`], several angles at a time. Call it on a thread of the pool.
    pub(super) fn sweep(&mut self, sweep: &Sweep<'_>, (peaks, shoulders): Found<'_>) {
        let (n, len) = (sweep.angles.len(), sweep.map_len());
        let most = self.tasks().min(MAX_CELLS / len).clamp(1, n);
        // Batches of nearly one size: a short last one would leave threads idle.
        let batch = n.div_ceil(n.div_ceil(most));
        // Map `i` belongs to the angle before the batch, to its angles, then to the one after.
        if self.maps.len() < batch + 2 {
            self.maps.resize_with(batch + 2, Vec::new);
        }
        if self.lanes.len() < batch + 2 {
            self.lanes.resize_with(batch + 2, Lane::default);
        }
        let Self { lanes, maps, .. } = self;
        for map in &mut maps[..batch + 2] {
            map.resize(len, f32::NEG_INFINITY);
        }

        let width = sweep.span.width();
        let rows = MIN_CELLS.div_ceil(width);
        let mut start = 0;
        while start < n {
            let count = batch.min(n - start);
            // The last two maps of a batch are the first two of the next.
            let known = if start == 0 {
                0
            } else {
                maps.swap(0, batch);
                maps.swap(1, batch + 1);
                2
            };
            maps[known..count + 2]
                .par_iter_mut()
                .zip(&mut lanes[known..count + 2])
                .enumerate()
                .for_each(|(i, (map, lane))| {
                    // One past the angle, so that the one before the first is not negative.
                    let ai = match start + known + i {
                        0 if sweep.is_ring() => n - 1,
                        i if i == n + 1 && sweep.is_ring() => 0,
                        i if i == 0 || i == n + 1 => {
                            map.fill(f32::NEG_INFINITY);
                            return;
                        }
                        i => i - 1,
                    };
                    sweep.rotate(ai, &mut lane.rot);
                    map.par_chunks_exact_mut(width)
                        .with_min_len(rows)
                        .enumerate()
                        .for_each(|(iy, row)| sweep.fill_row(&lane.rot, iy, row));
                });
            let maps = &maps[..];
            lanes[..count]
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, lane)| {
                    lane.peaks.clear();
                    lane.shoulders.clear();
                    let window = [&maps[i][..], &maps[i + 1], &maps[i + 2]];
                    let found = (&mut lane.peaks, &mut lane.shoulders);
                    sweep.collect(start + i, window, found);
                });
            for lane in &lanes[..count] {
                peaks.extend_from_slice(&lane.peaks);
                shoulders.extend_from_slice(&lane.shoulders);
            }
            start += count;
        }
    }

    /// Take each candidate one level down with `step`, and append those that stay to `next`.
    /// Call it on a thread of the pool.
    pub(super) fn descend(
        &mut self,
        cands: &[Candidate],
        step: impl Fn(Candidate, &mut Vec<RotPoint>) -> Option<Candidate> + Sync,
        next: &mut Vec<Candidate>,
    ) {
        let share = cands.len().div_ceil(self.tasks()).max(1);
        let used = cands.len().div_ceil(share);
        if self.lanes.len() < used {
            self.lanes.resize_with(used, Lane::default);
        }
        let lanes = &mut self.lanes[..used];
        lanes.par_iter_mut().zip(cands.par_chunks(share)).for_each(
            |(Lane { rot, peaks, .. }, cands)| {
                peaks.clear();
                peaks.extend(cands.iter().filter_map(|cand| step(*cand, rot)));
            },
        );
        for lane in lanes {
            next.extend_from_slice(&lane.peaks);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From a plain thread and from one of a rayon pool.
    #[test]
    fn a_panic_reaches_the_caller_and_the_threads_live_on() {
        let two = NonZeroUsize::new(2).expect("not zero");
        let threads = Threads::start(two).expect("threads").expect("a pool");
        let check = || {
            let caught = std::panic::catch_unwind(|| {
                threads.entry().run(|| -> Result<(), Error> {
                    (0..8)
                        .into_par_iter()
                        .for_each(|i| assert!(i < 5, "at {i}"));
                    Ok(())
                })
            });
            let message = caught.expect_err("a panic");
            let message = message.downcast_ref::<String>().expect("its message");
            assert!(message.starts_with("at "), "{message}");
            let on = threads.entry().run(|| Ok(rayon::current_num_threads()));
            assert_eq!(on, Ok(2));
        };
        check();
        let callers = ThreadPoolBuilder::new().num_threads(3).build();
        callers.expect("a pool").install(check);
    }
}
