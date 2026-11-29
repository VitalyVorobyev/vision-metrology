//! Allocation gate for `vm_primitives::filter::FilterWorkspace`: warmed `*_into` calls
//! allocate nothing on contiguous or strided views (invariant 6).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use vm_primitives::{BorderMode, FilterWorkspace, Image, ImageView, ImageViewMut};

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountAllocator;
// SAFETY: delegates identically to System allocator.
unsafe impl GlobalAlloc for CountAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            let _ = COUNT.try_with(|n| n.set(n.get() + 1));
        }
        // SAFETY: caller upholds layout validity.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: caller upholds pointer/layout origin.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            let _ = COUNT.try_with(|n| n.set(n.get() + 1));
        }
        // SAFETY: caller upholds pointer/layout/size validity.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountAllocator = CountAllocator;

fn allocations(f: impl FnOnce()) -> usize {
    COUNT.with(|n| n.set(0));
    ACTIVE.with(|a| a.set(true));
    f();
    ACTIVE.with(|a| a.set(false));
    COUNT.with(Cell::get)
}

#[test]
fn warmed_filter_workspace_into_allocates_nothing() {
    let (w, h) = (64usize, 48usize);
    let src_u8 = Image::from_vec(w, h, (0..w * h).map(|i| (i * 19 % 251) as u8).collect()).unwrap();
    let mut dst_u8 = Image::new_fill(w, h, 0u8);
    let src_f32 = Image::from_vec(w, h, (0..w * h).map(|i| (i % 100) as f32).collect()).unwrap();
    let mut dst_f32 = Image::new_fill(w, h, 0.0f32);

    // Strided views (stride > width).
    let strided_src_u8_buf: Vec<u8> = (0..(w + 8) * h).map(|i| (i % 251) as u8).collect();
    let strided_src_u8 = ImageView::from_slice(w, h, w + 8, &strided_src_u8_buf).unwrap();
    let mut strided_dst_u8_buf = vec![0u8; (w + 8) * h];
    let mut strided_dst_u8 =
        ImageViewMut::from_slice_mut(w, h, w + 8, &mut strided_dst_u8_buf).unwrap();

    let strided_src_f32_buf: Vec<f32> = (0..(w + 8) * h).map(|i| (i % 251) as f32).collect();
    let strided_src_f32 = ImageView::from_slice(w, h, w + 8, &strided_src_f32_buf).unwrap();
    let mut strided_dst_f32_buf = vec![0.0f32; (w + 8) * h];
    let mut strided_dst_f32 =
        ImageViewMut::from_slice_mut(w, h, w + 8, &mut strided_dst_f32_buf).unwrap();

    let mut ws = FilterWorkspace::new();
    // Warm up with the widest parameters and both contiguous and strided paths.
    ws.box_mean_into(&strided_src_u8, 3, BorderMode::Clamp, &mut strided_dst_u8)
        .unwrap();
    ws.binomial_into(
        &strided_src_u8,
        6,
        BorderMode::Reflect101,
        &mut strided_dst_u8,
    )
    .unwrap();
    ws.gaussian_into(
        &strided_src_f32,
        12.0,
        BorderMode::Clamp,
        &mut strided_dst_f32,
    )
    .unwrap();
    ws.gaussian_into(
        &strided_src_f32,
        4.0,
        BorderMode::Constant(1.0),
        &mut strided_dst_f32,
    )
    .unwrap();
    ws.median_into(
        &strided_src_u8,
        5,
        BorderMode::Reflect101,
        &mut strided_dst_u8,
    )
    .unwrap();
    ws.open_gray_into(&strided_src_u8, 5, BorderMode::Clamp, &mut strided_dst_u8)
        .unwrap();

    let n = allocations(|| {
        for r in [3, 1, 2] {
            ws.box_mean_into(
                &src_u8.as_view(),
                r,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            ws.box_mean_into(
                &strided_src_u8,
                r,
                BorderMode::Constant(5),
                &mut strided_dst_u8,
            )
            .unwrap();
        }
        for order in [6, 2, 4] {
            ws.binomial_into(
                &src_u8.as_view(),
                order,
                BorderMode::Reflect101,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            ws.binomial_into(
                &strided_src_u8,
                order,
                BorderMode::Clamp,
                &mut strided_dst_u8,
            )
            .unwrap();
        }
        for sigma in [4.0, 2.0, 1.5, 12.0, 10.0, 8.0] {
            ws.gaussian_into(
                &src_f32.as_view(),
                sigma,
                BorderMode::Clamp,
                &mut dst_f32.as_view_mut(),
            )
            .unwrap();
            ws.gaussian_into(
                &strided_src_f32,
                sigma,
                BorderMode::Constant(0.0),
                &mut strided_dst_f32,
            )
            .unwrap();
        }
        for r in [5, 0, 1, 3] {
            ws.median_into(
                &src_u8.as_view(),
                r,
                BorderMode::Clamp,
                &mut dst_u8.as_view_mut(),
            )
            .unwrap();
            ws.median_into(
                &strided_src_u8,
                r,
                BorderMode::Constant(42),
                &mut strided_dst_u8,
            )
            .unwrap();
        }
        for r in [5, 0, 2] {
            for op in [
                FilterWorkspace::erode_gray_into,
                FilterWorkspace::dilate_gray_into,
                FilterWorkspace::open_gray_into,
                FilterWorkspace::close_gray_into,
                FilterWorkspace::morph_gradient_into,
                FilterWorkspace::top_hat_into,
                FilterWorkspace::black_hat_into,
            ] {
                op(
                    &mut ws,
                    &src_u8.as_view(),
                    r,
                    BorderMode::Clamp,
                    &mut dst_u8.as_view_mut(),
                )
                .unwrap();
                op(
                    &mut ws,
                    &strided_src_u8,
                    r,
                    BorderMode::Constant(128),
                    &mut strided_dst_u8,
                )
                .unwrap();
            }
        }
    });

    assert_eq!(n, 0, "warmed FilterWorkspace::*_into allocated {n} times");
}
