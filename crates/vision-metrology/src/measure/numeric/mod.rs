//! Numerical cores shared inside `measure`: an exact layered min-path with max-marginals,
//! and a robust Whittaker smoother (ADR-0020).
//!
//! Both are crate-private. The ribbon tracker's regularised solve (ADR-0018) runs on the
//! smoother, its coupled pairing (ADR-0019) on the min-path, and its measured ends on the
//! min-path with soft pins.

// Some accessors are read only by the tests, the bench and the allocation gate.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "accessors that only the tests, the bench and the allocation gate read"
    )
)]
pub(crate) mod minpath;
pub(crate) mod whittaker;

#[cfg(test)]
pub(crate) mod tests;
