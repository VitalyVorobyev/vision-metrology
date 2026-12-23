//! A native object's mutable state, shared between Python threads.
//!
//! Calls release the GIL while they work, so a second thread can reach an object that is
//! busy. A class that held its state directly would then fail with PyO3's "already
//! borrowed" error. Instead the state is behind a lock and every method takes `&self`:
//! calls on one object run one at a time, and calls on different objects run in parallel.
//!
//! The lock is taken only with the GIL released, and it is let go before the GIL is taken
//! back: a thread that holds it never waits for the GIL, so the two cannot deadlock. The
//! closure cannot touch a Python object, which `Python::detach` enforces.
//!
//! A fork copies the lock as it is: if another thread holds it at that moment, nobody in the
//! child lets it go. The README tells users how to avoid that.

use std::sync::{Mutex, PoisonError};

use pyo3::prelude::*;

#[derive(Default)]
pub(crate) struct Shared<T>(Mutex<T>);

impl<T: Send> Shared<T> {
    pub fn new(state: T) -> Self {
        Self(Mutex::new(state))
    }

    /// Run `f` on the state with the GIL released, after any call that holds it.
    pub fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut T) -> R + Send) -> R {
        // A panic in an earlier call poisons the lock. The object stays usable: the state is
        // plain data, so at worst its last results come from the call that failed.
        py.detach(|| f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner)))
    }
}
