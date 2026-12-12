use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountAllocator;
// SAFETY: every operation delegates the identical layout/pointer to System.
unsafe impl GlobalAlloc for CountAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            record(layout.size());
        }
        // SAFETY: caller guarantees the allocation layout is valid.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: caller guarantees pointer and layout came from this allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            record(size);
        }
        // SAFETY: caller guarantees the pointer, layout and requested size are valid.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountAllocator = CountAllocator;

fn record(size: usize) {
    let _ = COUNT.try_with(|n| n.set(n.get().wrapping_add(1)));
    let _ = BYTES.try_with(|n| n.set(n.get().wrapping_add(size)));
}

/// Count allocation and reallocation requests on this thread. Bytes are
/// cumulative requests, including outputs, not live or peak heap size.
pub fn count<T>(f: impl FnOnce() -> T) -> (usize, T, usize) {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|a| a.set(false));
        }
    }
    assert!(
        !ACTIVE.with(|a| a.replace(true)),
        "nested allocation counter"
    );
    let stop = Stop;
    COUNT.with(|n| n.set(0));
    BYTES.with(|n| n.set(0));
    let value = f();
    drop(stop);
    (COUNT.with(Cell::get), value, BYTES.with(Cell::get))
}
