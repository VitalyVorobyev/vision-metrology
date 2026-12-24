//! A `ShapeMatcher` that repeats every search on several threads (feature `rayon`) and demands
//! the same result to the last bit. Import it in place of the real one.
#![allow(dead_code)] // not every test asks for `truncated`

use vision_metrology::matching::{ShapeMatch, ShapeModel, ShapeSearchConfig};
use vision_metrology::{AsImageView, Error, Pixel};

#[derive(Default)]
pub struct ShapeMatcher(vision_metrology::matching::ShapeMatcher);

impl ShapeMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn truncated(&self) -> bool {
        self.0.truncated()
    }

    pub fn find<P: Pixel>(
        &mut self,
        img: impl AsImageView<Pixel = P>,
        model: &ShapeModel,
        cfg: &ShapeSearchConfig,
    ) -> Result<Vec<ShapeMatch>, Error> {
        let img = img.as_view();
        let found = self.0.find(img, model, cfg);
        #[cfg(feature = "rayon")]
        threaded::compare(img, model, cfg, &found, self.0.truncated());
        found
    }
}

#[cfg(feature = "rayon")]
mod threaded {
    use std::cell::RefCell;
    use std::num::NonZeroUsize;

    use vision_metrology::ImageView;
    use vision_metrology::matching::ShapeMatcher;

    use super::*;

    thread_local! {
        /// Kept for all searches of a test, so that what one leaves behind meets the next.
        static MATCHERS: RefCell<Vec<(usize, ShapeMatcher)>> = RefCell::new(
            [1, 2, 3, 8]
                .map(|n| {
                    let threads = NonZeroUsize::new(n).expect("not zero");
                    (n, ShapeMatcher::with_threads(threads).expect("threads"))
                })
                .into(),
        );
    }

    pub fn compare<P: Pixel>(
        img: ImageView<'_, P>,
        model: &ShapeModel,
        cfg: &ShapeSearchConfig,
        found: &Result<Vec<ShapeMatch>, Error>,
        truncated: bool,
    ) {
        // `{:?}` prints the shortest digits that give the same bits back, and the sign of a zero.
        let bits = |found: &Result<Vec<ShapeMatch>, Error>| format!("{found:?}");
        MATCHERS.with_borrow_mut(|matchers| {
            for (n, matcher) in matchers {
                let threaded = matcher.find(img, model, cfg);
                assert_eq!(bits(&threaded), bits(found), "on {n} threads");
                assert_eq!(matcher.truncated(), truncated, "truncated on {n} threads");
            }
        });
    }
}
