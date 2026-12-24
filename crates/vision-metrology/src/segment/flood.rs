//! Flood fill over the pixels of an image.

use vm_primitives::Connectivity;

/// A flood fill that keeps its stack from one start to the next.
pub(super) struct Flood {
    w: usize,
    h: usize,
    diagonal: bool,
    stack: Vec<usize>,
}

impl Flood {
    pub(super) fn new(w: usize, h: usize, connectivity: Connectivity) -> Self {
        Self {
            w,
            h,
            diagonal: connectivity == Connectivity::C8,
            stack: Vec::new(),
        }
    }

    /// Visit the pixels connected to index `start`. `enter` is asked about each neighbour: it
    /// returns whether the flood goes on from there, and must refuse a pixel it took before.
    pub(super) fn run(&mut self, start: usize, mut enter: impl FnMut(usize) -> bool) {
        self.stack.push(start);
        while let Some(i) = self.stack.pop() {
            let (x, y) = (i % self.w, i / self.w);
            let [left, right] = [x > 0, x + 1 < self.w];
            let mut visit = |open: bool, j: usize| {
                if open && enter(j) {
                    self.stack.push(j);
                }
            };
            visit(left, i.wrapping_sub(1));
            visit(right, i + 1);
            for (inside, row) in [
                (y > 0, i.wrapping_sub(self.w)),
                (y + 1 < self.h, i + self.w),
            ] {
                visit(inside, row);
                visit(inside && left && self.diagonal, row.wrapping_sub(1));
                visit(inside && right && self.diagonal, row.wrapping_add(1));
            }
        }
    }
}
