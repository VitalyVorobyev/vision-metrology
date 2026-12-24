//! A matcher with threads of its own behaves for its caller like one without.

use std::cell::RefCell;
use std::num::NonZeroUsize;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use rayon::prelude::*;
use vision_metrology::matching::{
    ShapeMatcher, ShapeModel, ShapeModelBuilder, ShapeModelConfig, ShapeSearchConfig,
};
use vision_metrology::{Image, Rect2f};

const SEARCHES: usize = 200;

fn with_two_threads() -> ShapeMatcher {
    ShapeMatcher::with_threads(NonZeroUsize::new(2).expect("not zero")).expect("threads")
}

/// An L on a background with a little texture, and its model.
fn part() -> (Image<u8>, ShapeModel) {
    let image = Image::from_fn(300, 260, |x, y| {
        let long = (100..180).contains(&x) && (90..110).contains(&y);
        let short = (100..120).contains(&x) && (90..160).contains(&y);
        if long || short {
            200
        } else {
            40 + ((x * 7 + y * 13) % 11) as u8
        }
    });
    let roi = Rect2f {
        x: 85.0,
        y: 75.0,
        width: 110.0,
        height: 100.0,
    };
    let model = ShapeModelBuilder::new()
        .build(&image, roi, &ShapeModelConfig::default())
        .expect("a part with edges");
    (image, model)
}

/// Run `searches` on a rayon pool of four threads, and fail when they do not end.
fn on_a_pool_of_the_caller(searches: impl FnOnce() + Send + 'static) {
    let (done, ended) = mpsc::channel();
    let caller = std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build();
        pool.expect("a pool").install(searches);
        let _ = done.send(());
    });
    match ended.recv_timeout(Duration::from_secs(60)) {
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("the searches wait for each other"),
        _ => caller.join().expect("no search panics"),
    }
}

/// While a search waits for its threads, the caller's thread must not start another task of the
/// caller, which would find the matcher in use.
#[test]
fn a_matcher_for_each_rayon_thread_is_never_entered_twice() {
    thread_local! {
        static MATCHER: RefCell<ShapeMatcher> = RefCell::new(with_two_threads());
    }
    let (image, model) = part();
    let cfg = ShapeSearchConfig::default();
    on_a_pool_of_the_caller(move || {
        (0..SEARCHES).into_par_iter().for_each(|_| {
            let found = MATCHER.with_borrow_mut(|m| m.find(&image, &model, &cfg));
            assert_eq!(found.expect("a valid config").len(), 1);
        });
    });
}

#[test]
fn rayon_threads_can_share_a_matcher_behind_a_lock() {
    let (image, model) = part();
    let cfg = ShapeSearchConfig::default();
    let matcher = Mutex::new(with_two_threads());
    on_a_pool_of_the_caller(move || {
        (0..SEARCHES).into_par_iter().for_each(|_| {
            let found = matcher.lock().unwrap().find(&image, &model, &cfg);
            assert_eq!(found.expect("a valid config").len(), 1);
        });
    });
}

#[test]
fn a_matcher_keeps_its_auto_traits() {
    fn check<T: Send + Sync + UnwindSafe + RefUnwindSafe + Unpin>() {}
    check::<ShapeMatcher>();
}
